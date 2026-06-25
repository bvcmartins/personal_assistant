#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="personal-assistant"
IMAGE="localhost/personal-assistant:latest"
PORT="8502"
ENV_FILE="/home/bmartins/dev/personal_assistant/.env"

# Stop and remove existing container if present
if podman container exists "$CONTAINER_NAME" 2>/dev/null; then
    echo "Stopping existing $CONTAINER_NAME..."
    podman stop "$CONTAINER_NAME" 2>/dev/null || true
    podman rm "$CONTAINER_NAME" 2>/dev/null || true
fi

echo "Starting $CONTAINER_NAME..."
podman run -d \
    --name "$CONTAINER_NAME" \
    -p "$PORT:$PORT" \
    --add-host=host.docker.internal:host-gateway \
    --env-file "$ENV_FILE" \
    --secret pa_admin_password_hash,type=env,target=ADMIN_PASSWORD_HASH \
    --secret pa_cookie_key,type=env,target=COOKIE_KEY \
    --secret pa_tavily_api_key,type=env,target=TAVILY_API_KEY \
    --secret pa_brave_api_key,type=env,target=BRAVE_API_KEY \
    --secret pa_langsmith_api_key,type=env,target=LANGSMITH_API_KEY \
    --restart unless-stopped \
    "$IMAGE"

echo "Waiting for container to be healthy..."
sleep 3

if podman ps --filter "name=$CONTAINER_NAME" --format "{{.Status}}" | grep -q "Up"; then
    echo "$CONTAINER_NAME is running on port $PORT"
else
    echo "ERROR: $CONTAINER_NAME failed to start"
    podman logs "$CONTAINER_NAME"
    exit 1
fi
