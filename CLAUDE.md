# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

A Streamlit chat interface for a personal AI assistant. The agent is a **LangGraph**
bounded-window ReAct loop (`src/agent_engine.py`) — ported from
`agentic_patterns/src/agent_desktop/desktop_agent.py` — backed by a local **vLLM** server
exposing an OpenAI-compatible API (serving **`openai/gpt-oss-20b`**). It has file/shell tools,
a **Brave** web-search tool, and **durable long-term memory** via the local **ragu** RAG
service (Qdrant + fastembed on k3s). Packaged to run always-on in a Podman container,
mirroring the `quest_portfolio` deployment pattern.

## Running the App

**CLI (from `src/`):**
```bash
python agent_cli.py "what changed in python 3.13?"   # one-shot (tools + web search)
python agent_cli.py -i                                 # REPL
python agent_cli.py --think "postgres or sqlite here?" # reason-only (adaptive router, no tools)
python agent_cli.py --health                           # probe the vLLM backend
```

**Streamlit (from `src/`):**
```bash
streamlit run streamlit_app.py
```

**Build and run with Podman:**
```bash
podman build -f deploy/Containerfile -t localhost/personal-assistant:latest .
bash src/start_container.sh
```

The container runs on port **8502** (quest_portfolio uses 8501). It reaches the host's vLLM
(`:8000`) and the ragu service (`:8600`) via `host.docker.internal`, mapped with
`--add-host=host.docker.internal:host-gateway` in `start_container.sh`.

## Environment Variables (`.env`)

Loaded from the project-root `.env`, passed via `--env-file` (secrets come from podman secrets):
- `BRAVE_API_KEY` — Brave Search API key for the web-search tool (podman secret `pa_brave_api_key`)
- `ADMIN_USERNAME` / `ADMIN_PASSWORD_HASH` (bcrypt) / `COOKIE_KEY` — auth (latter two are secrets)
- `VLLM_BASE_URL` — vLLM endpoint (default `http://host.docker.internal:8000/v1`)
- `VLLM_MODEL` — served model id (default `openai/gpt-oss-20b`; must match `--served-model-name`)
- `VLLM_API_KEY` — unused by vLLM, but the protocol needs a non-empty token
- `RAGU_URL` — ragu service (default `http://host.docker.internal:8600`)
- `RAGU_NAMESPACE` — memory namespace in ragu (default `personal_assistant`)
- `PA_MEMORY` — `ragu` (default) or `memory` (in-process fallback)

## Architecture

### Source files (`src/`)

**`agent_engine.py`** — the agent, a port of `desktop_agent.py` (phases 0/1/2/3/6):
- **Phase 0 — model factory (the one backend seam):** `_build_model` builds a
  `ReasoningChatOpenAI` (a `ChatOpenAI` subclass) pointed at vLLM with
  `disable_streaming=True`, recovering gpt-oss/qwen3's out-of-band reasoning into
  `additional_kwargs['reasoning']`. `llm(role, ...)` returns models by role; the `reasoning`
  knob is a no-op (vLLM emits reasoning out-of-band, not via a thinking budget).
- **Phase 1 — cognitive substrate:** `adaptive_think` routes difficulty→budget and
  problem-kind→strategy (`self_consistency` / `asymmetric_solve` / `wide_pass` / `decompose`).
- **Phase 2 — tools:** sandboxed `read_file/write_file/revert_file/grep/glob_files/bash`
  (scoped to `PA_WORKSPACE`), `brave_search`, and `recall_memory` (durable memory).
- **Phase 3 — subagents:** `build_agent_graph`, `spawn_subagent`, `delegate_tool`.
- **Phase 4 — memory:** `RaguMemory` (HTTP client to ragu, bi-temporal
  store/recall/invalidate/query_valid) with an in-process `BiTemporalMemory` fallback when
  ragu is unreachable; `make_context_hook` recalls facts into a bounded window.
- **Entry points:** `assist_turn()` → `{answer, thinking, sources}` (used by the UI),
  `assist()` → answer string, `adaptive_think()`, `backend_healthcheck()`, `main()` (CLI).
- Memory recall is **cross-conversation** (thread_id=None) so the assistant remembers the user
  across chats/restarts; facts still record their origin thread.

**`streamlit_app.py`** — UI only: auth gate, chat loop, and the answer/thinking/sources panels.
Caches the managed agent via `@st.cache_resource` and calls `agent_engine.assist_turn()`. A new
`thread_id` per "Clear Conversation" starts a fresh checkpointer thread (durable memory persists).

**`auth_config.py`** — `streamlit-authenticator` wrapper (cookie `personal_assistant_cookie`);
reads credentials from env vars. Unchanged.

**`.streamlit/config.toml`** — Dark theme.

**`agent_cli.py`** — thin CLI wrapper around `agent_engine.main()`.

**`start_container.sh`** — stops/removes any existing container, runs the image detached on 8502
with `--restart unless-stopped`, the host-gateway mapping, and the `pa_*` podman secrets.

### Deploy (`deploy/`)

- `Containerfile` — Python 3.13-slim; installs `requirements.txt`, copies `src/`, runs Streamlit
  on 8502 with a `/_stcore/health` healthcheck.
- `requirements.txt` — Streamlit, streamlit-authenticator, `langchain-core/community/openai`,
  `langgraph`, `httpx`.

### External dependencies

- **vLLM** (`:8000`, OpenAI-compatible) serving `openai/gpt-oss-20b` — launch with
  `--served-model-name openai/gpt-oss-20b` + a gpt-oss reasoning parser and tool-call parser.
  Not bundled in the image. NOTE: vLLM 0.22's `openai_gptoss` reasoning parser leaves
  `reasoning_content` empty, so the "Thinking" panel may be blank under gpt-oss (qwen3 surfaces
  it). See the `vllm-server-container` project memory.
- **ragu** (`:8600`) — local RAG/memory service on k3s (`~/dev/ragu`), shared across projects.
  PA is its first consumer (long-term memory). Falls back to in-process memory if down.

> **Legacy:** `src/agent_assistant.py` is an older, unused entry point (references Ollama).
> The live app is `streamlit_app.py` → `agent_engine.py`.
