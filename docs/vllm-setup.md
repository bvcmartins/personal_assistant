# vLLM Local Serving Setup

This document describes the local **vLLM** deployment that serves Qwen3 with an
OpenAI-compatible API, running alongside Ollama. The `personal_assistant` app can
target either backend via the `LLM_BACKEND` environment variable.

## Overview

| | Ollama | vLLM |
|---|---|---|
| Endpoint | `http://localhost:11434` (host default) / `:8080` (this host) | `http://localhost:8000/v1` |
| Default model | `qwen3:32b` | `Qwen/Qwen3-14B-FP8` |
| API | Ollama native | OpenAI-compatible |
| Strengths | simple, model hot-swap, CPU fallback | throughput, guided/structured decoding, native tool calling |

Both run at the same time. The app flips between them with one env var — see
[App integration](#app-integration).

## Hardware

- **GPU:** NVIDIA GeForce RTX 5090 **Laptop** — **24 GB** (Blackwell, `sm_120`).
- Driver `580.159.03`, CUDA userspace 12.8+.
- The display runs on the laptop's **iGPU**, so the 5090 is **effectively dedicated
  to compute** (~18 MiB used when idle). That lets us push utilization high.
- **Sizing rationale:** the 24 GB rules out Qwen3-32B. **Qwen3-14B-FP8** is the sweet
  spot — FP8 is accelerated natively on Blackwell, weights are ~15.3 GiB, and at
  `--gpu-memory-utilization 0.92` total usage lands around **21.5 / 24 GB**, giving the
  KV cache enough room for **1.63× concurrency at 16k tokens**. Qwen3-8B is the safe
  fallback; Qwen3-14B-AWQ also fits but FP8 gives better quality on this GPU.

## The server

### Run command (manual)

```bash
podman run -d --name vllm-qwen3 \
  --device nvidia.com/gpu=all \
  --ipc=host \
  -p 8000:8000 \
  -v /home/bmartins/.cache/huggingface:/root/.cache/huggingface:z \
  --restart unless-stopped \
  docker.io/vllm/vllm-openai:latest \
  --model Qwen/Qwen3-14B-FP8 \
  --served-model-name Qwen/Qwen3-14B-FP8 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.92 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3
```

### Key flags

- `--device nvidia.com/gpu=all` — GPU passthrough via CDI (see [setup gotchas](#setup-gotchas)).
- `--ipc=host` — vLLM uses shared memory between workers; without this it crashes at startup.
- `--enable-auto-tool-choice --tool-call-parser hermes` — **required** for tool-calling
  agents (LangChain `create_tool_calling_agent`). Qwen3 uses the Hermes tool-call format.
- `--reasoning-parser qwen3` — splits Qwen3's thinking out of the answer. `content`
  comes back clean (no `<think>` tags) and the trace is delivered in a separate
  **`reasoning`** field (note: vLLM 0.22 uses `reasoning`, *not* `reasoning_content`).
  **Caveat:** langchain-openai 1.2 drops that Chat-Completions field, so the app uses a
  small `ChatOpenAI` subclass + a callback to recover it — see
  [App integration](#app-integration). The registered parser name for Qwen3 is `qwen3`
  (confirmed via `vllm.reasoning.ReasoningParserManager`).
- `--gpu-memory-utilization 0.92` — high because the 5090 is effectively dedicated
  (display on the iGPU). **Do not drop to 0.85**: that leaves the KV cache right at the
  edge for 16k tokens (~2.45 vs 2.5 GiB needed) and the engine fails to start with
  `ValueError: ... KV cache ...` (see [troubleshooting](#troubleshooting)). If you ever
  drive an external display off the 5090, lower utilization *or* `max-model-len`.
- `--max-model-len 16384` — fits with 1.63× concurrency headroom at 0.92.

> For reboot persistence, prefer the [systemd user service](#persistence-systemd-user-service)
> over the manual command (drop `-d` and `--restart unless-stopped` when systemd manages it).

## Persistence (systemd user service)

Runs the server as a **rootless** systemd *user* service so it survives reboots.
Requires user lingering (`loginctl enable-linger bmartins`) — already enabled.

Unit file: `~/.config/systemd/user/vllm-qwen3.service`

```ini
[Unit]
Description=vLLM OpenAI-compatible server (Qwen3-14B-FP8 on RTX 5090)
Documentation=https://docs.vllm.ai
After=network-online.target
Wants=network-online.target

[Service]
Type=notify
NotifyAccess=all
Restart=always
RestartSec=10
TimeoutStartSec=900
TimeoutStopSec=70
ExecStart=/usr/bin/podman run \
    --replace --rm --name vllm-qwen3 \
    --sdnotify=conmon \
    --device nvidia.com/gpu=all \
    --ipc=host \
    --publish 8000:8000 \
    --volume /home/bmartins/.cache/huggingface:/root/.cache/huggingface:z \
    docker.io/vllm/vllm-openai:latest \
    --model Qwen/Qwen3-14B-FP8 \
    --served-model-name Qwen/Qwen3-14B-FP8 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.92 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --reasoning-parser qwen3
ExecStop=/usr/bin/podman stop -t 30 vllm-qwen3

[Install]
WantedBy=default.target
```

### Managing the service

```bash
systemctl --user daemon-reload
systemctl --user enable --now vllm-qwen3.service   # start now + on boot
systemctl --user status vllm-qwen3.service
journalctl --user -u vllm-qwen3.service -f         # follow logs
systemctl --user restart vllm-qwen3.service
systemctl --user stop vllm-qwen3.service
```

Notes:
- `Type=notify` + `--sdnotify=conmon`: systemd marks the service started when the
  container process is up; vLLM still warms up (model load + CUDA graph capture) for
  ~1–3 min afterward before the API answers.
- `--restart unless-stopped` is **not** used here — systemd's `Restart=always` owns
  restarts instead.
- Lingering (`Linger=yes`) is what makes the user service start at boot without a login.

### Stopping vLLM to free the GPU (e.g. for training)

The 14B-FP8 server holds **~21.5/24 GB**, so nothing else heavy (local training
runs, another model) fits while it's up — you'll get `torch.OutOfMemoryError`.
To free the GPU, **stop the service** — do not kill the process:

```bash
systemctl --user stop vllm-qwen3.service
# verify the GPU drained (expect 0 compute processes, ~24 GB free):
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
nvidia-smi --query-gpu=memory.free --format=csv
```

> **Gotcha:** `kill <pid>` (or killing `VLLM::EngineCore` / the `podman run`
> process) does **not** work — systemd's `Restart=always` immediately respawns the
> container and the GPU fills right back up. Only `systemctl --user stop` keeps it
> down. Likewise, don't `start` vLLM again while a training job is running, or it
> OOMs both.

Bring it back when you're done:

```bash
systemctl --user start vllm-qwen3.service
```

## App integration

`src/streamlit_app.py` selects the backend from `LLM_BACKEND`:

- `ollama` (default) → `langchain_ollama.ChatOllama`
- `vllm` → a `ChatOpenAI` subclass pointed at the vLLM endpoint

**Reasoning handling.** The thinking pane (`split_thinking()` / the 🧠 expander) is fed
from one of two sources depending on backend:

- **Ollama** (no reasoning parser): `<think>...</think>` is inline in the answer;
  `split_thinking()` extracts it with a regex.
- **vLLM** (`--reasoning-parser qwen3`): `content` is clean and the trace is in the
  `reasoning` field. Because langchain-openai 1.2 drops that field, the app defines a
  `ReasoningChatOpenAI(ChatOpenAI)` subclass that overrides `_create_chat_result` to copy
  `reasoning` into `additional_kwargs['reasoning']`. A `_ReasoningCollector` callback then
  captures the final turn's reasoning during `agent_executor.invoke(...)` (since
  `AgentExecutor` only returns the answer string). `get_answer()` prefers the collected
  reasoning and falls back to the inline regex — so **both backends populate the pane**.

  **Gotcha — must disable streaming.** langchain-openai only drops the `reasoning` field
  in the *streaming* path: the chunk converter ignores it and `_create_chat_result` (where
  the subclass recovers it) is never called. `AgentExecutor` streams the final turn by
  default, so with streaming on the trace is silently lost (collector captures 0 chars).
  The vLLM model is therefore built with `disable_streaming=True`, which routes the final
  turn through `_create_chat_result`. Verified: with it off, capture is 0 chars; with it on,
  ~700–960 chars for both no-tool and tool-call turns (content stays clean, no `<think>`).
  Note this is **not** a temperature effect — qwen3 emits reasoning even at `temperature=0`.

`.env` for the vLLM backend:

```ini
LLM_BACKEND=vllm
VLLM_MODEL=Qwen/Qwen3-14B-FP8
VLLM_BASE_URL=http://localhost:8000/v1            # local `streamlit run`
# VLLM_BASE_URL=http://host.docker.internal:8000/v1  # app running in its container
```

Requires `langchain-openai` (added to `deploy/requirements.txt`). For a local run:
`pip install langchain-openai`.

Flip back to Ollama by setting `LLM_BACKEND=ollama` (or removing it) and restarting Streamlit.

## Setup gotchas

Hit while bringing this up on **Ubuntu 24.04 / podman 4.9.3 / nvidia-ctk 1.19.1**:

1. **Driver mismatch.** The running kernel module (570) didn't match the installed
   userspace (580) after a driver update → every CUDA workload failed with
   `Failed to initialize NVML: Driver/library version mismatch`. Fix: **reboot** to
   load the 580 module. Verify with `nvidia-smi`.
2. **`nvidia-container-toolkit` not in default apt repos.** Add NVIDIA's repo:
   ```bash
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
     | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
   echo 'deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://nvidia.github.io/libnvidia-container/stable/deb/amd64 /' \
     | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   ```
3. **podman 4.9.3 can't parse CDI spec v0.7.0.** `nvidia-ctk cdi generate` emits a
   `cdiVersion: 0.7.0` spec containing the 0.7.0-only `additionalGids` field; podman
   4.9.3 fails with `unresolvable CDI devices nvidia.com/gpu=all`. Fix:
   ```bash
   sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
   sudo sed -i 's/cdiVersion: 0.7.0/cdiVersion: 0.6.0/' /etc/cdi/nvidia.yaml
   sudo sed -i '/additionalGids:/,+2d' /etc/cdi/nvidia.yaml   # strip 0.7.0-only field
   ```
   Verify GPU access:
   ```bash
   podman run --rm --device nvidia.com/gpu=all \
     docker.io/nvidia/cuda:12.6.2-base-ubuntu24.04 nvidia-smi -L
   ```

## Troubleshooting

**`ValueError: ... KV cache ...` / engine core init fails at startup.** The model
weights leave too little room for the KV cache at the requested `max_model_len`.
Either raise `--gpu-memory-utilization` (safe here since the 5090 is dedicated) or
lower `--max-model-len`. Observed: `0.85` was too tight for 16384 tokens; `0.92`
gives 1.63× headroom.

**Service is `failed` after repeated crashes.** `Restart=always` increments a counter;
clear it before starting again:
```bash
systemctl --user reset-failed vllm-qwen3.service
systemctl --user start vllm-qwen3.service
```

**Transient failure right after switching from a manual `podman run`.** The old
container's VRAM may not be freed when the new one starts (a one-off race). systemd's
`RestartSec=10` self-heals it; on a clean reboot there's no prior container so it
doesn't occur.

**`unresolvable CDI devices`.** podman can't parse the CDI spec — see
[setup gotchas](#setup-gotchas) (spec version / `additionalGids`).

## Smoke tests

```bash
# Model is served
curl -s http://localhost:8000/v1/models | python3 -m json.tool

# Tool calling works (expect a tool_calls entry for get_weather)
curl -s http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-14B-FP8",
  "messages": [{"role":"user","content":"Weather in Paris? Use the get_weather tool."}],
  "tools": [{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
  "tool_choice":"auto","temperature":0
}'

# VRAM headroom
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
```
