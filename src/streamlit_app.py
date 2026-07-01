"""Personal Assistant — a Streamlit chat UI over the LangGraph agent in agent_engine.py.

The agent (bounded-window ReAct loop, adaptive router, subagents, durable ragu-backed memory)
lives in agent_engine.py; this file is just the UI: auth gate, chat loop, and the
answer/thinking/sources panels. Backed by the local vLLM server (openai/gpt-oss-20b).
"""
import uuid

import streamlit as st
from dotenv import load_dotenv

import agent_engine as eng
from auth_config import require_authentication

load_dotenv()


def init_page() -> None:
    st.set_page_config(page_title="Personal Assistant", page_icon="🤖", layout="wide")
    st.header("🤖 Personal Assistant")
    st.sidebar.title("Options")
    st.sidebar.caption(f"Model: `{eng.VLLM_MODEL}`")
    st.sidebar.caption(f"Memory: `{eng.MEMORY_BACKEND}`")


def init_messages() -> None:
    clear = st.sidebar.button("Clear Conversation", key="clear")
    if clear or "history" not in st.session_state:
        st.session_state.history = []
        # A fresh thread id starts a new checkpointer conversation. Durable memory (ragu) is
        # recalled across conversations, so the assistant still remembers past facts.
        st.session_state.thread_id = f"pa-ui-{uuid.uuid4().hex[:8]}"


@st.cache_resource(show_spinner="Connecting to model …")
def get_assistant():
    """Build the managed agent (+ memory) once and reuse it across reruns."""
    return eng.get_assistant()


def render_message(entry: dict) -> None:
    if entry["role"] == "user":
        with st.chat_message("user"):
            st.markdown(entry["content"])
        return
    with st.chat_message("assistant"):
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
    get_assistant()  # warm the cache (and surface connection errors early)

    if user_input := st.chat_input("Input your question!"):
        with st.spinner("thinking ..."):
            turn = eng.assist_turn(user_input, thread_id=st.session_state.thread_id)
        st.session_state.history.append({"role": "user", "content": user_input})
        st.session_state.history.append({
            "role": "assistant",
            "content": turn["answer"],
            "thinking": turn["thinking"],
            "sources": turn["sources"],
        })

    for entry in st.session_state.get("history", []):
        render_message(entry)


if __name__ == "__main__":
    main()
