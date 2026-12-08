#!/usr/bin/env bash
# Launch Ergo 1.1T (SparkEngine) across 4x NVIDIA DGX Sparks over a 100 GbE RoCEv2 switch.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_DIR="${1:-$HOME/ergo-sharded}"
DSPARK_DIR="${DSPARK_DIR:-$HOME/ergo-dspark}"
MAX_SEQ="${MAX_SEQ:-1048576}"
CHUNK="${CHUNK:-8192}"
PORT="${PORT:-8888}"
MASTER_IP="${MASTER_IP:-10.0.40.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
HCA="${HCA:-rocep1s0f0}"
GID="${GID:-3}"
SPARK_SSH_USER="${SPARK_SSH_USER:-$USER}"
ENGINE_DIR="${ENGINE_DIR:-$DEFAULT_ENGINE_DIR}"
LIB="$ENGINE_DIR/build/libspark_engine.so"

NODES=(${SPARK_NODES:-"10.0.40.1" "10.0.40.2" "10.0.40.3" "10.0.40.4"})

echo "[launch] Starting workers ranks 1..3 over 100 GbE RoCEv2 (dspark=$DSPARK_DIR, conf=${SPARK_DSPARK_CONF:-0.16})..."
for r in 1 2 3; do
    ip="${NODES[$r]}"
    ssh -o BatchMode=yes "${SPARK_SSH_USER}@${ip}" \
        "setsid env SPARK_DSPARK_CONF=${SPARK_DSPARK_CONF:-0.16} python3 '$ENGINE_DIR/tools/serve_openai.py' --lib '$LIB' --model-dir '$MODEL_DIR' --dspark-dir '$DSPARK_DIR' --rank $r --world 4 --master '$MASTER_IP' --master-port '$MASTER_PORT' --hca '$HCA' --gid '$GID' --max-seq '$MAX_SEQ' --chunk '$CHUNK' > ~/spark-engine-rank${r}.log 2>&1 < /dev/null &"
done

echo "[launch] Starting head rank 0 on :$PORT (max_seq=$MAX_SEQ, chunk=$CHUNK, dspark=$DSPARK_DIR)..."
if python3 -c "import tokenizers, jinja2" >/dev/null 2>&1; then
    PY_HEAD=(python3)
elif command -v uvx >/dev/null 2>&1; then
    PY_HEAD=(uvx --with tokenizers --with jinja2 python3)
elif [ -x "$HOME/.local/bin/uvx" ]; then
    PY_HEAD=("$HOME/.local/bin/uvx" --with tokenizers --with jinja2 python3)
else
    echo "[error] Missing Python dependencies on rank 0: run 'pip install tokenizers jinja2' (or install uv)." >&2
    exit 1
fi

exec "${PY_HEAD[@]}" "$ENGINE_DIR/tools/serve_openai.py" \
    --lib "$LIB" --model-dir "$MODEL_DIR" --dspark-dir "$DSPARK_DIR" --rank 0 --world 4 \
    --master "$MASTER_IP" --master-port "$MASTER_PORT" \
    --hca "$HCA" --gid "$GID" \
    --max-seq "$MAX_SEQ" --chunk "$CHUNK" --port "$PORT"
