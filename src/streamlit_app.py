"""Personal Assistant — a Streamlit chat interface backed by a local vLLM server
(openai/gpt-oss-20b) with Brave web-search tool use, via LangChain."""
import json
import os
import re

import streamlit as st
from dotenv import load_dotenv
try:
    # LangChain < 1.0
    from langchain.agents import AgentExecutor, create_tool_calling_agent
except ImportError:
    # LangChain >= 1.0 moved the legacy agent API to langchain-classic
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_community.utilities import BraveSearchWrapper
from langchain_openai import ChatOpenAI

from auth_config import require_authentication

load_dotenv()

# vLLM exposes an OpenAI-compatible API; point ChatOpenAI at it. Default assumes
# vLLM runs on the host (container -> host.docker.internal:8000). For a local
# `streamlit run`, set VLLM_BASE_URL=http://localhost:8000/v1.
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://host.docker.internal:8000/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "openai/gpt-oss-20b")

SYSTEM_PROMPT = "You are a helpful AI assistant with web search capabilities."

# Matches a <think>...</think> block (reasoning), across newlines.
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def init_page() -> None:
    st.set_page_config(
        page_title="Personal Assistant",
        page_icon="🤖",
        layout="wide",
    )
    st.header("🤖 Personal Assistant")
    st.sidebar.title("Options")
    st.sidebar.caption(f"Model: `{VLLM_MODEL}`")


def init_messages() -> None:
    clear_button = st.sidebar.button("Clear Conversation", key="clear")
    if clear_button or "history" not in st.session_state:
        # Display history: list of dicts with role/content/thinking/sources.
        st.session_state.history = []
        # Agent chat history: LangChain messages (clean answers only).
        st.session_state.chat_history = []


@st.cache_resource(show_spinner="Connecting to model …")
def build_agent_executor() -> AgentExecutor:
    """Build the tool-calling agent once and reuse it across reruns."""

    # Create Brave Search wrapper + tool
    search_wrapper = BraveSearchWrapper(api_key=os.environ["BRAVE_API_KEY"])

    @tool
    def brave_search(query: str) -> str:
        """Search the web using Brave Search for current information."""
        return search_wrapper.run(query)

    tools = [brave_search]

    # vLLM's OpenAI-compatible endpoint. api_key is unused by vLLM but the OpenAI
    # client requires a non-empty value. The server runs with a gpt-oss reasoning
    # parser, so the model's thinking arrives in a separate `reasoning`/
    # `reasoning_content` field and `content` is clean (no <think> tags).
    # langchain-openai drops that Chat-Completions field, so this subclass recovers
    # it into additional_kwargs['reasoning'] — see _ReasoningCollector / get_answer.
    class ReasoningChatOpenAI(ChatOpenAI):
        def _create_chat_result(self, response, generation_info=None):
            result = super()._create_chat_result(response, generation_info)
            choices = getattr(response, "choices", None)
            if choices is None and isinstance(response, dict):
                choices = response.get("choices", [])
            for gen, choice in zip(result.generations, choices or []):
                msg = getattr(choice, "message", None)
                if msg is None and isinstance(choice, dict):
                    msg = choice.get("message", {})
                # gpt-oss uses `reasoning_content`; some vLLM versions use `reasoning`.
                reasoning = getattr(msg, "reasoning", None) or \
                    getattr(msg, "reasoning_content", None)
                if reasoning is None and hasattr(msg, "model_extra"):
                    extra = msg.model_extra or {}
                    reasoning = extra.get("reasoning") or extra.get("reasoning_content")
                if reasoning is None and isinstance(msg, dict):
                    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
                if reasoning:
                    gen.message.additional_kwargs["reasoning"] = reasoning
            return result

    model = ReasoningChatOpenAI(
        model=VLLM_MODEL,
        base_url=VLLM_BASE_URL,
        api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
        temperature=0,
        # Force non-streaming: vLLM delivers the thinking in a `reasoning` field
        # that langchain-openai drops in the *streaming* path (the chunk converter
        # ignores it and _create_chat_result never runs). AgentExecutor would
        # otherwise stream the final turn, losing the trace. Non-streaming routes
        # through _create_chat_result so the reasoning is recovered.
        disable_streaming=True,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(model, tools, prompt)
    # return_intermediate_steps lets us recover the tool outputs (Brave results)
    # so we can list the sources behind an answer.
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        return_intermediate_steps=True,
    )


def split_thinking(text: str) -> tuple[str, str]:
    """Separate any inline <think> reasoning from the user-facing answer.

    Returns (clean_answer, thinking_text). thinking_text is "" if absent.
    """
    thinking = "\n\n".join(m.strip() for m in _THINK_RE.findall(text)).strip()
    answer = _THINK_RE.sub("", text).strip()
    return answer, thinking


def extract_sources(intermediate_steps: list) -> list[dict]:
    """Pull {title, link} from brave_search tool observations, de-duplicated."""
    sources: list[dict] = []
    seen: set[str] = set()
    for action, observation in intermediate_steps:
        if getattr(action, "tool", None) != "brave_search":
            continue
        try:
            results = json.loads(observation)
        except (json.JSONDecodeError, TypeError):
            continue
        for item in results:
            link = item.get("link")
            if not link or link in seen:
                continue
            seen.add(link)
            sources.append({"title": item.get("title") or link, "link": link})
    return sources


class _ReasoningCollector(BaseCallbackHandler):
    """Capture the reasoning trace from the final LLM turn of an agent run.

    With vLLM's reasoning parser, gpt-oss's thinking is delivered out-of-band in the
    message's `reasoning` field (surfaced into additional_kwargs by
    ReasoningChatOpenAI) instead of inline in the answer. AgentExecutor only returns
    the final answer string, so we recover the trace here. The last LLM call in the
    agent loop is the final-answer turn, so its reasoning is what we keep.
    """

    def __init__(self) -> None:
        self.reasoning = ""

    def on_llm_end(self, response, **kwargs) -> None:
        for generations in response.generations:
            for gen in generations:
                message = getattr(gen, "message", None)
                trace = (getattr(message, "additional_kwargs", {}) or {}).get("reasoning")
                if trace:
                    self.reasoning = trace


def get_answer(agent_executor: AgentExecutor, user_input: str, chat_history: list) -> dict:
    """Run the agent and return a display entry: answer, thinking, sources."""
    collector = _ReasoningCollector()
    result = agent_executor.invoke(
        {"input": user_input, "chat_history": chat_history},
        config={"callbacks": [collector]},
    )
    # Two possible thinking sources:
    #   - vLLM with the reasoning parser (normal): arrives via the collector; answer is clean.
    #   - fallback (no parser): <think> is inline in the answer.
    answer, inline_thinking = split_thinking(result["output"])
    thinking = collector.reasoning or inline_thinking
    sources = extract_sources(result.get("intermediate_steps", []))
    return {"role": "assistant", "content": answer, "thinking": thinking, "sources": sources}


def render_message(entry: dict) -> None:
    """Render one history entry as a chat message."""
    if entry["role"] == "user":
        with st.chat_message("user"):
            st.markdown(entry["content"])
        return

    with st.chat_message("assistant"):
        # Answer + sources on the left; thinking off to the side on the right.
        main_col, side_col = st.columns([3, 1])
        with main_col:
            st.markdown(entry["content"])
            if entry.get("sources"):
                st.markdown("**Sources**")
                for s in entry["sources"]:
                    st.markdown(f"- [{s['title']}]({s['link']})")
        with side_col:
            if entry.get("thinking"):
                with st.expander("🧠 Thinking", expanded=False):
                    st.markdown(entry["thinking"])


def main() -> None:
    init_page()

    # Authentication gate — must come after set_page_config.
    if not require_authentication():
        st.stop()

    init_messages()
    agent_executor = build_agent_executor()

    if user_input := st.chat_input("Input your question!"):
        with st.spinner("typing ..."):
            entry = get_answer(
                agent_executor, user_input, st.session_state.chat_history
            )
        # Record display history (user turn + assistant turn).
        st.session_state.history.append({"role": "user", "content": user_input})
        st.session_state.history.append(entry)
        # Record agent chat history with the clean answer only (keep <think> and
        # source dumps out of the model's context window).
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        st.session_state.chat_history.append(AIMessage(content=entry["content"]))

    for entry in st.session_state.get("history", []):
        render_message(entry)


if __name__ == "__main__":
    main()
