#!/bin/bash
# Submit the model-size sweep to Slurm: one job per arm, each with a GPU of its own (job.sbatch).
#
#     experiments/qwen-size-sweep/submit.sh                                          # the full grid
#     experiments/qwen-size-sweep/submit.sh --worlds c0,c8,c10,c27,c69,c93 --seeds 0  # the pilot
#     ARMS=hybrid-qwen3.5-4b experiments/qwen-size-sweep/submit.sh                    # one arm
#
# The options are those of `mda-impl run`, passed to every job. Cells already done are skipped,
# so submitting again resumes each arm's grid. sbatch reads its own variables from the
# environment, such as SBATCH_TIMELIMIT, and MDA_JOBS sets the cells in flight (job.sbatch).
set -euo pipefail

cd "$(dirname "$0")/../.." # the repository root: the jobs read configs/ and write runs/ and cache/ there
read -r -a arms <<<"${ARMS:-hybrid-qwen3.5-4b hybrid-qwen3.5-9b hybrid-qwen3.5-27b}"

for arm in "${arms[@]}"; do
    [ -f "configs/$arm.json" ] || { echo "no arm file configs/$arm.json" >&2; exit 2; }
done
if [ -n "$(git status --porcelain)" ]; then
    echo "warning: uncommitted or untracked files; the manifests will record a dirty tree" >&2
fi

uv sync --locked # the jobs use this environment as it is (`uv run --no-sync`)
mkdir -p runs/slurm # Slurm does not create the directory of a job's log
for arm in "${arms[@]}"; do
    sbatch --job-name="mda-$arm" experiments/qwen-size-sweep/job.sbatch "$arm" "$@"
done
echo "logs: runs/slurm/mda-<arm>-<job ID>.log, and .vllm.log for each server"
