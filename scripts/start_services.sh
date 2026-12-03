#!/bin/bash
# Start the full local stack: Redis, MongoDB, Celery, Flask API and the Vite frontend.
# Ctrl+C stops everything this script started.
#
# Usage: scripts/start_services.sh [--no-frontend]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="$ROOT_DIR/venv"
FRONTEND_DIR="${FRONTEND_DIR:-$ROOT_DIR/frontend-iai/Instant-AI-Frontend}"
MONGO_DBPATH="${MONGO_DBPATH:-$HOME/.local/share/mongodb-instant-ai}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
START_FRONTEND=1
[[ "${1:-}" == "--no-frontend" ]] && START_FRONTEND=0

PIDS=()

cleanup() {
    trap - SIGINT SIGTERM EXIT
    echo "Stopping services..."
    for pid in "${PIDS[@]:-}"; do
        [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

port_open() { nc -z 127.0.0.1 "$1" >/dev/null 2>&1; }

setup_venv() {
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        echo "Creating virtualenv with $PYTHON_BIN..."
        "$PYTHON_BIN" -m venv "$VENV_DIR"
        "$VENV_DIR/bin/pip" install -q --upgrade pip
        "$VENV_DIR/bin/pip" install -q -r "$ROOT_DIR/requirements.txt"
    fi
}

start_redis() {
    if port_open 6379; then
        echo "Redis already running on 6379."
    else
        echo "Starting Redis..."
        redis-server --port 6379 >/dev/null &
        PIDS+=($!)
    fi
}

start_mongo() {
    if port_open 27017; then
        echo "MongoDB already running on 27017."
    else
        echo "Starting MongoDB (data: $MONGO_DBPATH)..."
        mkdir -p "$MONGO_DBPATH"
        mongod --dbpath "$MONGO_DBPATH" --bind_ip 127.0.0.1 --port 27017 \
            --logpath "$MONGO_DBPATH/mongod.log" &
        PIDS+=($!)
    fi
}

start_celery() {
    # On macOS the default prefork pool starts children without Celery's task
    # state, so every task fails with "not enough values to unpack". Threads work.
    local pool_args=(--concurrency=8 --prefetch-multiplier=1 --autoscale=8,2)
    [[ "$(uname -s)" == "Darwin" ]] && pool_args=(--pool=threads --concurrency=8)
    echo "Starting Celery worker..."
    (cd "$ROOT_DIR" && "$VENV_DIR/bin/celery" -A celery_worker.celery worker \
        "${pool_args[@]}" --loglevel=INFO) &
    PIDS+=($!)
}

start_flask() {
    echo "Starting Flask API on http://127.0.0.1:8009 ..."
    (cd "$ROOT_DIR" && "$VENV_DIR/bin/python" run.py) &
    PIDS+=($!)
}

start_frontend() {
    if [[ ! -d "$FRONTEND_DIR" ]]; then
        echo "Frontend not found at $FRONTEND_DIR, skipping."
        return
    fi
    [[ -d "$FRONTEND_DIR/node_modules" ]] || (cd "$FRONTEND_DIR" && npm install --no-audit --no-fund)
    echo "Starting frontend on http://localhost:5173 ..."
    (cd "$FRONTEND_DIR" && npm run dev) &
    PIDS+=($!)
}

main() {
    setup_venv
    start_redis
    start_mongo
    start_celery
    start_flask
    [[ "$START_FRONTEND" == 1 ]] && start_frontend
    wait
}

main
