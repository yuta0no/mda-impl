#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=runs/slurm/%x-%j.log
#
# One arm of the model-size sweep, as a Slurm job on one GPU: serve the arm's model with vLLM,
# run `mda-impl run` against that server, and stop it. Submit it through submit.sh, from the
# repository root:
#
#     sbatch experiments/qwen-size-sweep/job.sbatch <arm> [options of mda-impl run]
#
# The cells already done are skipped, so submitting an arm again resumes its grid. The same file
# runs outside Slurm, as `bash experiments/qwen-size-sweep/job.sbatch <arm> ...` on a node with
# a free GPU.
set -euo pipefail

arm=${1:?usage: job.sbatch <arm> [options of mda-impl run]}
shift

# The sampling of every server of the sweep. The client sends no sampling parameter, and the
# three repositories ship different defaults, so the arms are sampled alike only if every server
# is started with the same values (README, "Sampling"). They are not in the reply cache's key:
# after changing them, start from an empty cache
SAMPLING='{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
# Cells in flight, each in a worker process of its own. A worker waits for the server nearly all
# the time (the timing pilot: about 30 s of its own work per cell), so there are more of them
# than the job has cores. MDA_JOBS in the environment sets another number
jobs=${MDA_JOBS:-32}
# Seconds to wait for the server. Loading the 27B takes about 2 minutes
startup=1200

# A batch job starts in the directory it was submitted from, which submit.sh makes the root
[ -f "configs/$arm.json" ] || {
    echo "no configs/$arm.json here: run from the repository root" >&2
    exit 2
}
export PATH="$HOME/.local/bin:$PATH" # uv, and the vllm that `uv tool install vllm` put there
mkdir -p runs/slurm

# The model is the arm's, so the server and the client cannot name two different ones
model=$(uv run --no-sync python -c '
import sys

from mda.grid import Arm

arm = Arm.load(f"configs/{sys.argv[1]}.json")
if arm.config.llm_provider != "vllm":
    sys.exit(f"arm {arm.name} is not served by vLLM: its llm_provider is {arm.config.llm_provider!r}")
print(arm.config.llm_model)
' "$arm")
port=$(uv run --no-sync python -c '
import socket

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))  # a free port: several jobs can share a node
    print(s.getsockname()[1])
')
log=runs/slurm/${SLURM_JOB_NAME:-mda-$arm}-${SLURM_JOB_ID:-local}.vllm.log

echo "$(date -Is) arm $arm on $(hostname): serving $model on port $port, $jobs cells in flight"
# As the manifest records it: untracked files make the tree dirty too
echo "code: $(git rev-parse --short HEAD), $([ -z "$(git status --porcelain)" ] && echo 'clean tree' || echo 'DIRTY tree')"
echo "vllm $(vllm --version 2>/dev/null | tail -1), sampling $SAMPLING"
echo "model snapshot: $(ls "$HOME/.cache/huggingface/hub/models--${model//\//--}/snapshots" 2>/dev/null | tr '\n' ' ')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# The models are already in the Hugging Face cache; offline, the server cannot fetch another revision
HF_HUB_OFFLINE=1 vllm serve "$model" --reasoning-parser qwen3 --host 127.0.0.1 --port "$port" \
    --override-generation-config "$SAMPLING" >"$log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null; wait "$server" 2>/dev/null || true' EXIT
trap 'exit 143' TERM INT # so that a cancelled job still stops its server

waited=0
until curl -sf -m 5 "http://127.0.0.1:$port/health" >/dev/null; do
    if ! kill -0 "$server" 2>/dev/null; then
        echo "the vLLM server exited before it was ready; the end of $log:" >&2
        tail -n 5 "$log" >&2
        exit 1
    fi
    if [ "$waited" -ge "$startup" ]; then
        echo "the vLLM server was not ready after $startup s; see $log" >&2
        exit 1
    fi
    sleep 5
    waited=$((waited + 5))
done
echo "$(date -Is) server ready after about $waited s"

status=0
VLLM_BASE_URL="http://127.0.0.1:$port/v1" uv run --no-sync mda-impl run --arm "$arm" --jobs "$jobs" "$@" || status=$?
echo "$(date -Is) mda-impl run ended with status $status"
exit "$status"
