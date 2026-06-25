# Running the Personal Assistant

How to start and stop the app. It runs as a rootless **podman** container named
`personal-assistant` on port **8502**, and talks to an LLM backend over HTTP
(Ollama by default, or the vLLM container — see *GPU note* below).

## Start

The repo ships a helper script that (re)creates the container:

```bash
bash src/start_container.sh
```

It runs the image detached with `--restart unless-stopped`, so it comes back
after a reboot. Equivalent raw command:

```bash
podman run -d \
    --name personal-assistant \
    -p 8502:8502 \
    --add-host=host.docker.internal:host-gateway \
    --env-file /home/bmartins/dev/personal_assistant/.env \
    --restart unless-stopped \
    localhost/personal-assistant:latest
```

Then open <http://localhost:8502> (or `http://airig.local:8502` on the LAN).

To rebuild the image first (after code changes):

```bash
podman build -f deploy/Containerfile -t localhost/personal-assistant:latest .
```

## Stop

```bash
podman stop personal-assistant
```

A manual `stop` keeps it stopped — `--restart unless-stopped` will **not**
bring it back until you start it again. To remove the container entirely:

```bash
podman rm personal-assistant
```

## Check status

```bash
podman ps                       # running containers
podman logs -f personal-assistant   # follow logs
```

## GPU note

The `personal-assistant` container **does not use the GPU** — it only serves the
Streamlit UI and calls the model backend over HTTP. The GPU is consumed by the
**`vllm-qwen3`** container (when `LLM_BACKEND=vllm`).

To free the GPU, stop the vLLM container instead:

```bash
podman stop vllm-qwen3
nvidia-smi            # confirm memory is freed
```

`vllm-qwen3` is started with `--rm`, so stopping it removes it. Restart it with
its full `podman run ... vllm/vllm-openai:latest ...` command when needed.

## Troubleshooting: `podman ps` shows nothing

If a shell can't see the containers (e.g. one without the login session env),
podman is pointing at an empty runroot. Set the session dir, or pass the paths
explicitly:

```bash
export XDG_RUNTIME_DIR=/run/user/1000
# or:
podman --root /home/bmartins/.local/share/containers/storage \
       --runroot /run/user/1000/containers ps -a
```
