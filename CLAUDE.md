# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

A Streamlit chat interface for a personal AI assistant. It runs a tool-calling
LangChain agent backed by a local **vLLM** server exposing an OpenAI-compatible
API (serving **`openai/gpt-oss-20b`**) with a Brave Search tool for live web
lookups. It is packaged to run always-on in a Podman container, mirroring the
`quest_portfolio` deployment pattern.

## Running the App

**Locally (from `src/`):**
```bash
cd src
streamlit run streamlit_app.py
```

**Build and run with Podman:**
```bash
podman build -f deploy/Containerfile -t localhost/personal-assistant:latest .
bash src/start_container.sh
```

The container runs on port **8502** (quest_portfolio uses 8501, so both can run
at once). It reaches the host's vLLM via `host.docker.internal`, mapped with
`--add-host=host.docker.internal:host-gateway` in `start_container.sh`.

## Environment Variables (`.env`)

Loaded from the project-root `.env`, passed via `--env-file`:
- `BRAVE_API_KEY` — Brave Search API key for the web-search tool
- `ADMIN_USERNAME` — login username (default `admin`)
- `ADMIN_PASSWORD_HASH` — bcrypt hash of the password (app stops if unset)
- `COOKIE_KEY` — secret key for signing the auth cookie
- `VLLM_BASE_URL` — vLLM endpoint (default `http://host.docker.internal:8000/v1`)
- `VLLM_MODEL` — served model id (default `openai/gpt-oss-20b`; must match the
  server's `--served-model-name`)
- `VLLM_API_KEY` — unused by vLLM, but the protocol needs a non-empty token

## Architecture

### Source files (`src/`)

**`streamlit_app.py`** — The entire UI and agent wiring:
- `set_page_config` first, then the auth gate (`require_authentication`)
- `build_agent_executor()` is cached with `@st.cache_resource` so the agent and
  the vLLM connection are built once and reused across reruns. It builds a
  `ReasoningChatOpenAI` (a `ChatOpenAI` subclass) with `disable_streaming=True` so
  gpt-oss's out-of-band reasoning is recovered into `additional_kwargs`
- Sidebar: "Clear Conversation" button, current model name
- Chat loop: stores history as LangChain message objects in `st.session_state`,
  passes prior turns (minus the system message) as `chat_history` to the agent

**`auth_config.py`** — `streamlit-authenticator` wrapper (cookie name
`personal_assistant_cookie`); reads credentials from env vars, renders the login
form, returns `True` when authenticated. Adapted from quest_portfolio.

**`.streamlit/config.toml`** — Dark theme.

**`start_container.sh`** — Stops/removes any existing container, then runs the
image detached on port 8502 with `--restart unless-stopped` and the host-gateway
mapping so the container can reach the host's vLLM.

### Deploy (`deploy/`)

- `Containerfile` — Python 3.13-slim image; installs `requirements.txt`, copies
  `src/`, runs Streamlit on 8502 with a `/_stcore/health` healthcheck.
- `requirements.txt` — Streamlit, streamlit-authenticator, the LangChain stack
  (`langchain`, `langchain-core`, `langchain-community`, `langchain-openai`).

### vLLM dependency

The model is **not** bundled in the image — it runs on the host's vLLM server
(`:8000`, OpenAI-compatible), serving `openai/gpt-oss-20b`. Launch vLLM with
`--served-model-name openai/gpt-oss-20b` (matching `VLLM_MODEL`) plus a gpt-oss
reasoning parser and tool-call parser. Point the app elsewhere by setting
`VLLM_BASE_URL` / `VLLM_MODEL`.

> **Legacy:** `src/agent_assistant.py` is an older, unused entry point that still
> references Ollama; the live app is `streamlit_app.py`.
