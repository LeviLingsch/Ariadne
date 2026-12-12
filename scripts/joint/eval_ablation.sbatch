#!/bin/bash
# Public-data ablation evaluations (26 Oct 2026; renders/ablations_public): eval_joint.sbatch behind a run-once guard,
# so the same evaluation can be raced on several GPU types (ONCE=<dir>; the first copy to start runs, later copies exit).
#   SNAP=$SNAP CKPTS=<ckpt> DATASETS=<list> OUTDIR=<dir> EXTRA="--per-item --no-crm-n24" [POU_NMAX=16] ONCE=<dir> \
#   sbatch --export=ALL --gpus=rtx_4090:1 --output=<log> scripts/joint/eval_ablation.sbatch
#SBATCH --job-name=abl_eval
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=08:00:00
#SBATCH --exclude=node-0,node-0
set -uo pipefail
: "${SNAP:?SNAP required}"
if [ -n "${ONCE:-}" ]; then
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy of this evaluation started; exiting"; exit 0; }
fi
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader))"
exec bash "$SNAP/scripts/joint/eval_joint.sbatch"
