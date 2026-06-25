# personal_assistant

My Agentic Personal Assistant — a Streamlit chat interface backed by a local
Ollama model with Brave web-search tool use (via LangChain), packaged to run
always-on in a container.

## Running locally

```bash
cd src
streamlit run streamlit_app.py
```

Opens on http://localhost:8501 (local default). Requires a running Ollama
instance with the configured model pulled (`ollama pull qwen3:32b`).

## Running as an always-on container (Podman)

```bash
# 1. Build the image
podman build -f deploy/Containerfile -t localhost/personal-assistant:latest .

# 2. Start the container (handles stop/restart automatically)
bash src/start_container.sh
```

The app then runs on **http://localhost:8502** with `--restart unless-stopped`,
so it comes back automatically after a reboot or crash.

The container reaches Ollama on the host via `host.docker.internal` (mapped with
`--add-host=host.docker.internal:host-gateway` in `start_container.sh`).

## Environment variables (`.env`)

Loaded from the project-root `.env` and passed to the container via `--env-file`:

| Variable | Purpose |
|----------|---------|
| `BRAVE_API_KEY` | Brave Search API key (web-search tool) |
| `ADMIN_USERNAME` | Login username (default `admin`) |
| `ADMIN_PASSWORD_HASH` | **bcrypt hash** of the login password (required) |
| `COOKIE_KEY` | Secret used to sign the auth cookie |
| `OLLAMA_BASE_URL` | Ollama endpoint (default `http://host.docker.internal:11434`) |
| `OLLAMA_MODEL` | Model name (default `qwen3:32b`) |

Generate the password hash and cookie key:

```bash
python -c "import bcrypt; print(bcrypt.hashpw(b'YOUR_PASSWORD', bcrypt.gensalt()).decode())"
python -c "import secrets; print(secrets.token_hex(32))"
```
