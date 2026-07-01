#!/usr/bin/env python3
"""agent_engine.py — the personal assistant's agent, on LangGraph + a local vLLM backend.

A port of `agentic_patterns/src/agent_desktop/desktop_agent.py`, with two deliberate changes:

  1. BACKEND. desktop_agent runs on Google Cloud against Gemini 3.0 (Vertex/genai). This runs
     against the **local vLLM** server (OpenAI-compatible API, serving `openai/gpt-oss-20b`),
     reusing the `ReasoningChatOpenAI` subclass that recovers gpt-oss/qwen3's out-of-band
     reasoning. The model factory (`_build_model`) is the ONLY swapped seam; every graph below
     is backend-agnostic.

  2. LONG-TERM MEMORY. desktop_agent used a *managed* Vertex AI RAG Engine. This uses the local
     **ragu** service (Qdrant + fastembed on k3s) via `RaguMemory` — same
     store/recall/invalidate/query_valid interface as the in-process `BiTemporalMemory`, with an
     automatic fallback to in-process memory when ragu is unreachable.

The default entry point is `assist()` — a bounded-window ReAct assistant with the full toolset
(file/shell + Brave web search + memory recall). `adaptive_think()` is the reason-only router.
The convergent coding team / spec layer from desktop_agent is intentionally omitted.

Config is all env vars (see CONFIG). Used by `streamlit_app.py` (UI) and `agent_cli.py` (CLI).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import glob as _glob
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import httpx
from pydantic import BaseModel, Field

from langchain_core.messages import (AIMessage, BaseMessage, HumanMessage,
                                     SystemMessage, ToolMessage)
from langchain_core.tools import tool, StructuredTool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition, create_react_agent
from langgraph.checkpoint.memory import InMemorySaver


# ════════════════════════════════════════════════════════════════════════════
# Phase 0 — logging, config, the model factory (the one backend seam)
# ════════════════════════════════════════════════════════════════════════════

AGENT_LOG_LEVEL = os.environ.get("AGENT_LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=AGENT_LOG_LEVEL,
                    format="[%(levelname)s] %(name)s | %(message)s")
log = logging.getLogger("pa")
log_llm = logging.getLogger("pa.llm")
log_tool = logging.getLogger("pa.tool")
log_graph = logging.getLogger("pa.graph")
log_sub = logging.getLogger("pa.subagent")

# --- vLLM backend (OpenAI-compatible) ---------------------------------------
# Local `streamlit run`: set VLLM_BASE_URL=http://localhost:8000/v1.
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://host.docker.internal:8000/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "openai/gpt-oss-20b")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")  # unused by vLLM, but the client needs a value

# All roles map to the single served model by default; override per-role to mix in another
# served model. (Kept so the ported graphs read identically to desktop_agent.)
MODELS = {
    "reasoning":  os.environ.get("PA_REASONING_MODEL",  VLLM_MODEL),
    "fast":       os.environ.get("PA_FAST_MODEL",       VLLM_MODEL),
    "summarizer": os.environ.get("PA_SUMMARIZER_MODEL", VLLM_MODEL),
}

# --- long-term memory (ragu) -------------------------------------------------
RAGU_URL = os.getenv("RAGU_URL", "http://host.docker.internal:8600")
RAGU_NAMESPACE = os.getenv("RAGU_NAMESPACE", "personal_assistant")
RAGU_TOKEN = os.getenv("RAGU_TOKEN") or None
MEMORY_BACKEND = os.getenv("PA_MEMORY", "ragu").lower()  # "ragu" | "memory"

# --- sandbox workspace -------------------------------------------------------
WORKSPACE = Path(os.environ.get("PA_WORKSPACE",
                                str(Path.cwd() / "assistant_workspace"))).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

# --- limits ------------------------------------------------------------------
MAX_TOOL_OUTPUT = 12_000
BASH_TIMEOUT_S = 60
REQUEST_TIMEOUT_S = 600
MAX_ITERATIONS = 20
BASH_BLOCKLIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "> /dev/", ":(){ :|:& };:"]


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that recovers gpt-oss/qwen3's out-of-band reasoning.

    vLLM's reasoning parser delivers thinking in a separate `reasoning`/`reasoning_content`
    field that langchain-openai drops. This subclass folds it into
    additional_kwargs['reasoning'] (only fires on the NON-streaming path — hence
    disable_streaming=True below). Same logic as the original streamlit_app.py.
    """

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        choices = getattr(response, "choices", None)
        if choices is None and isinstance(response, dict):
            choices = response.get("choices", [])
        for gen, choice in zip(result.generations, choices or []):
            msg = getattr(choice, "message", None)
            if msg is None and isinstance(choice, dict):
                msg = choice.get("message", {})
            reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
            if reasoning is None and hasattr(msg, "model_extra"):
                extra = msg.model_extra or {}
                reasoning = extra.get("reasoning") or extra.get("reasoning_content")
            if reasoning is None and isinstance(msg, dict):
                reasoning = msg.get("reasoning") or msg.get("reasoning_content")
            if reasoning:
                gen.message.additional_kwargs["reasoning"] = reasoning
        return result


def _build_model(model: str, temperature: float, max_tokens: Optional[int]):
    """Construct one chat model — the ONLY place a vLLM/OpenAI client is built."""
    kw: Dict[str, Any] = dict(
        model=model, base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY,
        temperature=temperature, timeout=REQUEST_TIMEOUT_S,
        # vLLM ships reasoning out-of-band only on the non-streaming path; see the subclass.
        disable_streaming=True,
    )
    if max_tokens:
        kw["max_tokens"] = max_tokens
    return ReasoningChatOpenAI(**kw)


@lru_cache(maxsize=32)
def _client(model: str, temperature: float, max_tokens: Optional[int]):
    return _build_model(model, temperature, max_tokens)


def llm(role: str = "fast", *, reasoning: Optional[bool] = True,
        temperature: float = 0.2, max_tokens: Optional[int] = None):
    """Get a chat model by ROLE ('reasoning' | 'fast' | 'summarizer') or an explicit model id.

    `reasoning` is kept in the signature so the ported graphs read identically, but it's a no-op
    here: gpt-oss/qwen3 emit reasoning out-of-band regardless of any thinking-budget knob.
    """
    model = MODELS.get(role, role)
    return _client(model, temperature, max_tokens)


def backend_healthcheck() -> bool:
    """Cheap probe: a 1-token round-trip so a down/misconfigured vLLM fails fast."""
    log_llm.info(f"vLLM base={VLLM_BASE_URL} model={VLLM_MODEL}")
    try:
        m = llm("fast", reasoning=False, temperature=0.0, max_tokens=8)
        r = m.invoke([HumanMessage("reply with the single word: ok")])
        log_llm.info(f"healthcheck OK — got {content_text(r)[:40]!r}")
        return True
    except Exception as e:  # noqa: BLE001
        log_llm.error(f"healthcheck FAILED: {e}")
        return False


# ════════════════════════════════════════════════════════════════════════════
# Phase 0.5 — light tracing (counts + events; logs, no rich dependency)
# ════════════════════════════════════════════════════════════════════════════

class Tracer(BaseCallbackHandler):
    """Minimal callback handler: counts model/tool calls and surfaces graph events to the log."""

    def __init__(self):
        self._lock = threading.Lock()
        self.calls = 0
        self.tool_calls = 0
        self.tokens = 0

    def on_chat_model_start(self, serialized, messages, **kw):
        with self._lock:
            self.calls += 1

    def on_llm_end(self, response, **kw):
        try:
            usage = (response.llm_output or {}).get("token_usage", {})
            with self._lock:
                self.tokens += usage.get("completion_tokens", 0) or 0
        except Exception:  # noqa: BLE001
            pass

    def on_tool_start(self, serialized, input_str, **kw):
        with self._lock:
            self.tool_calls += 1
        log_tool.info(f"[tool] {(serialized or {}).get('name', 'tool')}({_clip(input_str, 120)})")

    def event(self, title, body=""):
        log.info(f"[event] {title}" + (f" — {_clip(body, 200)}" if body else ""))

    def summary(self):
        log.info(f"TRACE: {self.calls} calls, {self.tokens} tok, {self.tool_calls} tools")


tracer = Tracer()
CB = {"callbacks": [tracer]}


def run_config(label: str = "run", **extra) -> dict:
    cfg = {"callbacks": [tracer], "configurable": {"thread_id": f"{label}-{uuid.uuid4().hex[:6]}"}}
    cfg.update(extra)
    return cfg


def _clip(s, n=400):
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + f"… [+{len(s) - n} chars]"


# ════════════════════════════════════════════════════════════════════════════
# Phase 1 — cognitive substrate: thinking, structured routing, test-time compute
# ════════════════════════════════════════════════════════════════════════════

GENERAL_SYSTEM_PROMPT = (
    "You are a capable, careful personal assistant — like Claude Code, but not limited to code. "
    "You help with engineering, analysis, writing, research and planning, and you can search the "
    "web for current information. You think before you act, and you name your assumptions before "
    "committing to them.\n\n"
    "PRINCIPLES:\n"
    "1. Prefer evidence over assertion: when a claim is checkable, check it (search the web, run "
    "code, read the file) rather than guessing.\n"
    "2. For anything time-sensitive, recent, or that you are unsure about, use the web search "
    "tool rather than relying on memory.\n"
    "3. Many tasks are open-ended. For divergent (designs, recommendations) or exploratory "
    "(research, trade-offs) requests, give a well-reasoned answer and surface the genuine "
    "alternatives — do not pretend there is one right answer.\n"
    "4. If you do not know something and cannot find out with your tools, say so plainly.\n"
    "5. Be concise and direct. Lead with the answer, then the reasoning."
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def content_text(msg) -> str:
    """Flatten a message's content to plain answer text (OpenAI content is a str)."""
    c = msg.content if isinstance(msg, BaseMessage) else msg
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for b in c:
            if isinstance(b, str):
                out.append(b)
            elif isinstance(b, dict):
                if b.get("type") in ("thinking", "reasoning") or b.get("thought"):
                    continue
                out.append(b.get("text", "") or "")
        return "".join(out)
    return str(c or "")


def thinking_of(msg: BaseMessage) -> str:
    """The reasoning channel, recovered by ReasoningChatOpenAI into additional_kwargs."""
    ak = getattr(msg, "additional_kwargs", {}) or {}
    return ak.get("reasoning") or ak.get("reasoning_content") or ak.get("thinking") or ""


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def split_think(msg) -> tuple[str, str]:
    """Return (thinking, answer) for an AIMessage or a raw string."""
    if isinstance(msg, BaseMessage):
        think = thinking_of(msg)
        content = content_text(msg)
        if think:
            return think, strip_think(content)
        m = _THINK_RE.search(content)
        return (m.group(1).strip() if m else ""), strip_think(content)
    text = msg or ""
    m = _THINK_RE.search(text)
    return (m.group(1).strip() if m else ""), strip_think(text)


@dataclass
class ThoughtfulResponse:
    thinking: str
    answer: str
    output_tokens: int


def think_then_answer(query: str, role: str = "fast", temperature: float = 0.3,
                      max_tokens: int = 2048,
                      system: str = GENERAL_SYSTEM_PROMPT) -> ThoughtfulResponse:
    model = llm(role, reasoning=True, temperature=temperature, max_tokens=max_tokens)
    msg = model.invoke([SystemMessage(system), HumanMessage(query)], config=CB)
    thinking, answer = split_think(msg)
    usage = getattr(msg, "usage_metadata", None) or {}
    return ThoughtfulResponse(thinking=thinking, answer=answer,
                              output_tokens=usage.get("output_tokens", 0))


# --- structured routing ------------------------------------------------------
THINKING_BUDGETS = {"trivial": 256, "easy": 512, "medium": 1500, "hard": 3000, "extreme": 6000}
TYPE_STRATEGY = {"convergent": "self_consistency", "divergent": "asymmetric_solve",
                 "exploratory": "wide_pass", "structural": "decompose"}


class Difficulty(BaseModel):
    difficulty: Literal["trivial", "easy", "medium", "hard", "extreme"]


class ProblemKind(BaseModel):
    type: Literal["convergent", "divergent", "exploratory", "structural"]
    reason: str = Field(description="one sentence")


def estimate_difficulty(query: str) -> str:
    model = llm("fast", reasoning=False, temperature=0.0).with_structured_output(Difficulty)
    try:
        return model.invoke([SystemMessage("Classify the difficulty of the task."),
                             HumanMessage(query)], config=CB).difficulty
    except Exception:  # noqa: BLE001
        return "medium"


def classify_problem(query: str) -> dict:
    sys_p = ("Classify the KIND of problem (not its difficulty).\n"
             "convergent  = one correct/defensible answer (a fact, a calculation, a fix).\n"
             "divergent   = many valid answers (designs, strategies, recommendations).\n"
             "exploratory = open-ended / under-specified (research, implications).\n"
             "structural  = needs decomposition into parts before answering (multi-step builds).")
    model = llm("fast", reasoning=False, temperature=0.0).with_structured_output(ProblemKind)
    try:
        r = model.invoke([SystemMessage(sys_p), HumanMessage(query)], config=CB)
        return {"type": r.type, "reason": r.reason}
    except Exception:  # noqa: BLE001
        return {"type": "exploratory", "reason": "fallback (classifier failed)"}


# --- test-time compute -------------------------------------------------------
class Verdict(BaseModel):
    score: int = Field(ge=1, le=10)
    reason: str


class Ranking(BaseModel):
    best_index: int
    reason: str


def self_consistency(query: str, k: int = 3, role: str = "fast") -> dict:
    """For CONVERGENT problems only: sample k times, take the modal answer."""
    model = llm(role, reasoning=True, temperature=0.7, max_tokens=1500)
    batch = [[SystemMessage(GENERAL_SYSTEM_PROMPT), HumanMessage(query)] for _ in range(k)]
    outs = model.batch(batch, config=CB)
    samples = [strip_think(content_text(m)) for m in outs]
    keys = [s[:60].lower() for s in samples]
    winner_key, votes = Counter(keys).most_common(1)[0]
    winner = next(s for s in samples if s[:60].lower() == winner_key)
    tracer.event(f"self-consistency: {votes}/{k} agree", winner[:200])
    return {"winner": winner, "votes": votes, "k": k, "agreement": votes / k, "all_samples": samples}


def verifier_score(question: str, candidate: str, role: str = "reasoning") -> dict:
    model = llm(role, reasoning=False, temperature=0.0).with_structured_output(Verdict)
    try:
        v = model.invoke([SystemMessage("You are a careful verifier. Score correctness and "
                                        "soundness, not style, 1-10."),
                          HumanMessage(f"QUESTION:\n{question}\n\nCANDIDATE:\n{candidate}")],
                         config=CB)
        out = {"score": v.score, "reason": v.reason}
    except Exception as e:  # noqa: BLE001
        out = {"score": 0, "reason": f"verifier error: {e}"}
    tracer.event(f"verifier score: {out['score']}/10", out["reason"])
    return out


def asymmetric_solve(query: str, n_candidates: int = 3) -> dict:
    """For DIVERGENT problems: generate diverse candidates, then a stronger model ranks them."""
    gen = llm("fast", reasoning=True, temperature=0.7, max_tokens=1500)
    cands = [strip_think(content_text(m)) for m in
             gen.batch([[HumanMessage(query)] for _ in range(n_candidates)], config=CB)]
    ranker = llm("reasoning", reasoning=False).with_structured_output(Ranking)
    listing = "\n\n".join(f"CANDIDATE {i}:\n{c}" for i, c in enumerate(cands))
    try:
        r = ranker.invoke([HumanMessage("Pick the single best candidate.\n\n" + listing)], config=CB)
        idx = max(0, min(r.best_index, n_candidates - 1))
        tracer.event(f"asymmetry: picked #{idx} of {n_candidates}", r.reason)
        return {"winner": cands[idx], "winner_reason": r.reason, "candidates": cands}
    except Exception:  # noqa: BLE001
        return {"winner": cands[0], "winner_reason": "fallback", "candidates": cands}


def adaptive_think(query: str, route: bool = True) -> dict:
    """Route difficulty->thinking budget and problem-kind->strategy, then answer (no tools)."""
    difficulty = estimate_difficulty(query)
    budget = THINKING_BUDGETS.get(difficulty, 1500)
    problem = classify_problem(query) if route else {"type": "exploratory", "reason": "routing off"}
    strategy = TYPE_STRATEGY.get(problem["type"], "wide_pass") if route else "single_pass"
    log.info(f"[adaptive] difficulty={difficulty} type={problem['type']} -> budget {budget}, {strategy}")
    tracer.event(f"adaptive route: {difficulty} / {problem['type']} -> {strategy}",
                 f"budget={budget}; {problem['reason']}")
    if strategy == "self_consistency":
        r = self_consistency(query, k=3)
        answer, extra = r["winner"], {"agreement": r["agreement"]}
    elif strategy == "asymmetric_solve":
        r = asymmetric_solve(query, 3)
        answer, extra = r["winner"], {"winner_reason": r["winner_reason"]}
    elif strategy == "decompose":
        r = think_then_answer("Break this into parts, solve each, then assemble:\n\n" + query,
                              max_tokens=budget)
        answer, extra = r.answer, {"tokens": r.output_tokens}
    elif strategy == "wide_pass":
        r = think_then_answer(query, temperature=0.7, max_tokens=max(budget, 3000))
        answer, extra = r.answer, {"tokens": r.output_tokens}
    else:
        r = think_then_answer(query, max_tokens=budget)
        answer, extra = r.answer, {"tokens": r.output_tokens}
    return {"difficulty": difficulty, "type": problem["type"], "budget": budget,
            "strategy": strategy, "answer": answer, **extra}


# ════════════════════════════════════════════════════════════════════════════
# Phase 2 — tools: @tool-decorated, sandboxed to the workspace
# ════════════════════════════════════════════════════════════════════════════

SNAPSHOTS: Dict[str, Optional[str]] = {}


def _safe_path(path: str) -> Path:
    p = (WORKSPACE / path).resolve() if not os.path.isabs(path) else Path(path).resolve()
    try:
        p.relative_to(WORKSPACE)
    except ValueError:
        raise ValueError(f"path escapes WORKSPACE: {p}")
    return p


def _truncate(s: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    return s if len(s) <= limit else s[:limit] + f"\n... [truncated {len(s) - limit} chars]"


@tool
def read_file(path: str, start_line: Optional[int] = None, end_line: Optional[int] = None) -> str:
    """Read a text file (relative to the workspace). Optional 1-indexed line range."""
    try:
        lines = _safe_path(path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        i0 = max(0, (start_line or 1) - 1)
        i1 = end_line if end_line is not None else len(lines)
        return _truncate("".join(f"{i0 + 1 + i:5d}\t{ln}" for i, ln in enumerate(lines[i0:i1])) or "(empty)")
    except FileNotFoundError:
        return f"Error: file not found: {path}"
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file in the workspace (snapshotted first; use revert_file to undo)."""
    try:
        p = _safe_path(path)
        SNAPSHOTS[str(p)] = p.read_text(encoding="utf-8", errors="replace") if p.exists() else None
        action = "updated" if SNAPSHOTS[str(p)] is not None else "created"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"{action}: {p} (snapshot saved -- use revert_file to undo)"
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


@tool
def revert_file(path: str) -> str:
    """Undo the last write to a file from its snapshot."""
    try:
        p = _safe_path(path)
        key = str(p)
        if key not in SNAPSHOTS:
            return f"Error: no snapshot for {p}"
        prev = SNAPSHOTS.pop(key)
        if prev is None:
            p.unlink(missing_ok=True)
            return f"reverted: deleted {p} (was new)"
        p.write_text(prev, encoding="utf-8")
        return f"reverted: {p}"
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


@tool
def grep(pattern: str, path: str = ".", recursive: bool = True) -> str:
    """Regex search across files under a path (relative to the workspace)."""
    try:
        p = _safe_path(path)
        flags = ["-rn"] if recursive else ["-n"]
        proc = subprocess.run(["grep", *flags, pattern, str(p)],
                              capture_output=True, text=True, timeout=30)
        return _truncate((proc.stdout + proc.stderr).strip() or "(no matches)", 8000)
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


@tool
def glob_files(pattern: str) -> str:
    """Find files matching a glob pattern, e.g. '**/*.py' (scoped to the workspace)."""
    full = str(WORKSPACE / pattern) if not os.path.isabs(pattern) else pattern
    matches = [m for m in sorted(_glob.glob(full, recursive=True))[:200]
               if Path(m).resolve().is_relative_to(WORKSPACE)]
    return "\n".join(matches) if matches else "(no matches)"


@tool
def bash(command: str) -> str:
    """Run a shell command in the workspace (blocklisted destructive commands are refused)."""
    log_tool.info(f"[bash] {command[:100]}")
    for bad in BASH_BLOCKLIST:
        if bad in command:
            return f"Error: blocked by safety policy (matched {bad!r})"
    try:
        p = subprocess.run(command, shell=True, cwd=str(WORKSPACE),
                           capture_output=True, text=True, timeout=BASH_TIMEOUT_S)
        return _truncate((p.stdout + p.stderr).strip() or "(no output)")
    except subprocess.TimeoutExpired:
        return f"Error: timeout after {BASH_TIMEOUT_S}s"
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


# --- web search (Brave) ------------------------------------------------------
@lru_cache(maxsize=1)
def _brave_wrapper():
    from langchain_community.utilities import BraveSearchWrapper
    api_key = os.environ.get("BRAVE_API_KEY")
    if not api_key:
        raise RuntimeError("BRAVE_API_KEY not set")
    return BraveSearchWrapper(api_key=api_key)


@tool
def brave_search(query: str) -> str:
    """Search the web using Brave Search for current/live information. Returns JSON results."""
    try:
        return _brave_wrapper().run(query)
    except Exception as e:  # noqa: BLE001
        return f"Error: web search unavailable ({e})"


# --- memory recall tool (ragu) ----------------------------------------------
# Bound lazily to the process memory store by build_memory(); see recall_memory below.
_MEMORY: "MemoryStore | None" = None


@tool
def recall_memory(query: str) -> str:
    """Recall durable facts the assistant has remembered about the user/past conversations."""
    if _MEMORY is None:
        return "(no memory configured)"
    # Recall across all conversations (thread_id=None): a personal assistant should remember the
    # user durably, not just within the current chat. Facts still record their origin thread.
    facts = _MEMORY.recall(query, k=5, thread_id=None)
    return "\n".join(f"- {f}" for f in facts) if facts else "(nothing relevant remembered)"


TOOLS_BASE = [read_file, write_file, revert_file, grep, glob_files, bash,
              brave_search, recall_memory]
TOOLS_BY_NAME = {t.name: t for t in TOOLS_BASE}


# ════════════════════════════════════════════════════════════════════════════
# Phase 3 — the tool loop as a graph + the agent-as-tool subagent pattern
# ════════════════════════════════════════════════════════════════════════════

def build_agent_graph(tools, system: str = GENERAL_SYSTEM_PROMPT, role: str = "fast",
                      reasoning: bool = True, checkpointer=None):
    """START -> agent -> (tools_condition) -> tools -> agent -> ... -> END."""
    model = llm(role, reasoning=reasoning).bind_tools(tools)

    def agent_node(state: MessagesState):
        msgs = list(state["messages"])
        if not msgs or not isinstance(msgs[0], SystemMessage):
            msgs = [SystemMessage(system)] + msgs
        return {"messages": [model.invoke(msgs, config=CB)]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or InMemorySaver())


SUBAGENT_SYSTEM = (
    f"You are a focused subagent working in a sandbox at {WORKSPACE}. You have a single subtask. "
    "Use tools to investigate or act. When confident, reply with a concise, self-contained "
    "summary and STOP calling tools -- that final message is the ONLY thing the parent agent "
    "sees. Do not ask clarifying questions; make a reasonable assumption and proceed."
)


def spawn_subagent(prompt: str, tools=TOOLS_BASE, system: str = SUBAGENT_SYSTEM,
                   role: str = "fast") -> str:
    sub_id = uuid.uuid4().hex[:6]
    log_sub.info(f"[sub:{sub_id}] spawn -- {prompt[:80]!r}")
    graph = build_agent_graph(tools, system=system, role=role)
    out = graph.invoke({"messages": [HumanMessage(prompt)]},
                       config=run_config(f"sub:{sub_id}", recursion_limit=2 * MAX_ITERATIONS))
    for m in reversed(out["messages"]):
        if isinstance(m, AIMessage) and content_text(m).strip():
            return strip_think(content_text(m))
    return "(subagent produced no output)"


def make_subagent_tool(name: str, description: str, system: str,
                       tools=TOOLS_BASE, role: str = "fast") -> StructuredTool:
    def _run(prompt: str) -> str:
        return spawn_subagent(prompt, tools=tools, system=system, role=role)
    return StructuredTool.from_function(_run, name=name, description=description)


delegate_tool = make_subagent_tool(
    "delegate",
    "Delegate a focused, self-contained subtask to a fresh subagent with the same tools. "
    "Pass a complete instruction; you get back only its final summary. Use for investigations "
    "or chunks of work you want isolated from the main thread.",
    SUBAGENT_SYSTEM)


# ════════════════════════════════════════════════════════════════════════════
# Phase 4 — long-term memory (in-process fallback + ragu) and the context hook
# ════════════════════════════════════════════════════════════════════════════

class BiTemporalMemory:
    """In-process facts with validity intervals; superseded facts are invalidated, not deleted."""

    def __init__(self):
        self.records: List[dict] = []

    def store(self, fact, kind="observation", source="agent", thread_id=None):
        rec_id = uuid.uuid4().hex[:8]
        self.records.append({"id": rec_id, "fact": fact, "kind": kind, "source": source,
                             "thread_id": thread_id, "valid_from": time.time(), "valid_to": None})
        return rec_id

    def invalidate(self, fact_id, reason=""):
        for r in self.records:
            if r["id"] == fact_id and r["valid_to"] is None:
                r["valid_to"] = time.time()
                r["invalidated_reason"] = reason

    def query_valid(self, kind=None, thread_id=None):
        return [r for r in self.records
                if r["valid_to"] is None and (kind is None or r["kind"] == kind)
                and (thread_id is None or r.get("thread_id") == thread_id)]

    def recall(self, query, k=3, thread_id=None):
        q = set(re.findall(r"\w+", query.lower()))
        scored = []
        for r in self.query_valid(thread_id=thread_id):
            overlap = len(q & set(re.findall(r"\w+", r["fact"].lower())))
            if overlap:
                scored.append((overlap, r["fact"]))
        scored.sort(reverse=True)
        return [f for _, f in scored[:k]]


class RaguMemory:
    """Long-term semantic memory backed by the local ragu service (Qdrant + fastembed on k3s).

    Same interface as BiTemporalMemory, so the context hook and assist() are unchanged. Fail-soft:
    transport errors are logged, never raised — a memory hiccup must not abort a turn.
    """

    def __init__(self, url=RAGU_URL, namespace=RAGU_NAMESPACE, token=RAGU_TOKEN, timeout=30.0):
        self.url = url.rstrip("/")
        self.namespace = namespace
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(base_url=self.url, headers=headers, timeout=timeout)

    def healthcheck(self) -> bool:
        try:
            r = self._client.get("/healthz")
            r.raise_for_status()
            return r.json().get("status") == "ok"
        except Exception as e:  # noqa: BLE001
            log_tool.warning(f"[ragu] healthcheck failed: {e}")
            return False

    def store(self, fact, kind="observation", source="agent", thread_id=None):
        try:
            r = self._client.post(f"/memory/{self.namespace}/store",
                                  json={"fact": fact, "kind": kind, "source": source,
                                        "thread_id": thread_id})
            r.raise_for_status()
            return r.json()["id"]
        except Exception as e:  # noqa: BLE001
            log_tool.warning(f"[ragu] store failed: {e}")
            return ""

    def recall(self, query, k=3, thread_id=None):
        try:
            r = self._client.post(f"/memory/{self.namespace}/recall",
                                  json={"query": query, "k": k, "thread_id": thread_id})
            r.raise_for_status()
            return [f["fact"] for f in r.json()["facts"]]
        except Exception as e:  # noqa: BLE001
            log_tool.warning(f"[ragu] recall failed: {e}")
            return []

    def invalidate(self, fact_id, reason=""):
        try:
            self._client.post(f"/memory/{self.namespace}/invalidate",
                              json={"id": fact_id, "reason": reason}).raise_for_status()
        except Exception as e:  # noqa: BLE001
            log_tool.warning(f"[ragu] invalidate failed: {e}")

    def query_valid(self, kind=None, thread_id=None):
        params = {}
        if kind is not None:
            params["kind"] = kind
        if thread_id is not None:
            params["thread_id"] = thread_id
        try:
            r = self._client.get(f"/memory/{self.namespace}/valid", params=params)
            r.raise_for_status()
            return r.json()["facts"]
        except Exception as e:  # noqa: BLE001
            log_tool.warning(f"[ragu] query_valid failed: {e}")
            return []


MemoryStore = "BiTemporalMemory | RaguMemory"


def make_context_hook(max_recent: int = 8, memory=None):
    def hook(state: MessagesState) -> dict:
        msgs = list(state["messages"])
        if len(msgs) <= max_recent + 2:
            return {}
        head = msgs[:1]
        anchor = [m for m in msgs[1:3] if isinstance(m, HumanMessage)][:1]
        recent = msgs[-max_recent:]
        dropped = msgs[len(head) + len(anchor):-max_recent]
        recall = ""
        if memory is not None:
            anchor_text = content_text(anchor[0]) if anchor else ""
            facts = memory.recall(anchor_text, k=4, thread_id=None)  # durable, cross-conversation
            if facts:
                recall = "\n".join(f"- {f}" for f in facts)
        note = SystemMessage(
            f"[context note] {len(dropped)} earlier step(s) were elided to bound the window."
            + (f"\n<durable_memory>\n{recall}\n</durable_memory>" if recall else ""))
        tracer.event(f"context trim: {len(dropped)} step(s) elided")
        return {"llm_input_messages": head + anchor + [note] + recent}
    return hook


def build_managed_agent(tools=None, system: str = GENERAL_SYSTEM_PROMPT, role: str = "fast",
                        max_recent: int = 8, memory=None, checkpointer=None):
    """create_react_agent + the context hook = a bounded-window general assistant."""
    if tools is None:
        tools = TOOLS_BASE + [delegate_tool]
    return create_react_agent(
        llm(role, reasoning=True), tools, prompt=system,
        pre_model_hook=make_context_hook(max_recent, memory),
        checkpointer=checkpointer or InMemorySaver())


# ════════════════════════════════════════════════════════════════════════════
# Top-level entry points
# ════════════════════════════════════════════════════════════════════════════

_ASSISTANT = None
_THREAD_ID = f"pa-{uuid.uuid4().hex[:6]}"


def build_memory():
    """Construct the long-term memory store from PA_MEMORY ('ragu' | 'memory')."""
    if MEMORY_BACKEND == "ragu":
        m = RaguMemory()
        if m.healthcheck():
            log.info(f"long-term memory: ragu ({m.url}, ns={m.namespace})")
            return m
        log.warning("ragu unreachable; falling back to in-process memory.")
    log.info("long-term memory: in-process (BiTemporalMemory)")
    return BiTemporalMemory()


def _ensure_memory():
    global _MEMORY
    if _MEMORY is None:
        _MEMORY = build_memory()
    return _MEMORY


def remember(fact: str, *, kind: str = "observation", thread_id: Optional[str] = None,
             source: str = "agent") -> None:
    """Persist one fact to the long-term store. Never raises — memory must not break a turn."""
    try:
        _ensure_memory().store(fact, kind=kind, source=source, thread_id=thread_id or _THREAD_ID)
    except Exception as e:  # noqa: BLE001
        log_tool.warning(f"[memory] store failed: {e}")


def get_assistant():
    global _ASSISTANT
    if _ASSISTANT is None:
        _ASSISTANT = build_managed_agent(memory=_ensure_memory())
    return _ASSISTANT


def extract_turn(messages: List[BaseMessage]) -> dict:
    """Pull the user-facing answer, the final reasoning trace, and web-search sources from a run."""
    answer, thinking = "(no answer)", ""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and content_text(m).strip():
            answer = strip_think(content_text(m))
            thinking = thinking_of(m)
            break
    sources, seen = [], set()
    for m in messages:
        if not (isinstance(m, ToolMessage) and getattr(m, "name", "") == "brave_search"):
            continue
        try:
            for item in json.loads(m.content):
                link = item.get("link")
                if link and link not in seen:
                    seen.add(link)
                    sources.append({"title": item.get("title") or link, "link": link})
        except (json.JSONDecodeError, TypeError):
            continue
    return {"answer": answer, "thinking": thinking, "sources": sources}


def assist_turn(query: str, *, thread_id: Optional[str] = None) -> dict:
    """Run the managed assistant on one request; return {answer, thinking, sources}.

    Long-term memory is written for the whole interaction (request before, answer after); the
    context hook recalls from that same store on later turns.
    """
    app = get_assistant()
    tid = thread_id or _THREAD_ID
    remember(f"User request: {query}", kind="user", thread_id=tid)
    cfg = {"callbacks": [tracer], "configurable": {"thread_id": tid},
           "recursion_limit": 2 * MAX_ITERATIONS}
    msgs = app.invoke({"messages": [HumanMessage(query)]}, config=cfg)["messages"]
    turn = extract_turn(msgs)
    remember(f"Assistant answer: {turn['answer'][:600]}", kind="assistant", thread_id=tid)
    return turn


def assist(query: str, *, thread_id: Optional[str] = None) -> str:
    """Convenience wrapper: run the assistant and return just the answer string."""
    return assist_turn(query, thread_id=thread_id)["answer"]


def repl():
    print(f"personal_assistant REPL — vLLM={VLLM_MODEL} @ {VLLM_BASE_URL}, workspace={WORKSPACE}")
    print("Type your request; 'exit' or Ctrl-D to quit.\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        print(f"\nassistant> {assist(q)}\n")
    tracer.summary()


def main(argv=None):
    p = argparse.ArgumentParser(description="Personal assistant agent (LangGraph + local vLLM).")
    p.add_argument("query", nargs="*", help="one-shot request for the assistant")
    p.add_argument("-i", "--interactive", action="store_true", help="interactive REPL")
    p.add_argument("--think", action="store_true",
                   help="reason-only (adaptive router, no tools) instead of the tool loop")
    p.add_argument("--health", action="store_true", help="probe the vLLM backend and exit")
    args = p.parse_args(argv)

    if args.health:
        sys.exit(0 if backend_healthcheck() else 1)
    if args.interactive:
        repl()
        return
    query = " ".join(args.query).strip()
    if not query:
        p.error("provide a request, or use -i for the REPL / --health to probe the backend")
    if args.think:
        r = adaptive_think(query)
        print(f"\n[{r['difficulty']}/{r['type']} -> {r['strategy']}]\n")
        print(r["answer"])
    else:
        print(f"\nassistant> {assist(query)}")
    tracer.summary()


if __name__ == "__main__":
    main()
