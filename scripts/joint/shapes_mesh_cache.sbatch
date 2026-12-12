#!/bin/bash
# shapes_mesh_cache.py: one task of the corpus mesh cache (source meshes in the samples' frame), many CPUs.
#   SNAP=$(bash scripts/joint/snapshot_code.sh meshcache) DS=abc TASK=0 NT=8 sbatch --export=ALL scripts/joint/shapes_mesh_cache.sbatch
#SBATCH --job-name=meshcache
#SBATCH --gpus=rtx_2080_ti:1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4G
#SBATCH --tmp=40G
#SBATCH --time=08:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/shapes/logs/mesh_cache/meshcache_%x_%j.out
set -euo pipefail
: "${SNAP:?}"; : "${DS:?}"; : "${TASK:?}"; : "${NT:?}"
cd "$SNAP"
source "$SNAP/setup_env.sh"
export PYTHONPATH=$SNAP
echo "[job] $SLURM_JOB_ID on $(hostname); $DS task $TASK/$NT"
python scripts/joint/shapes_mesh_cache.py --dataset "$DS" --task "$TASK" --n-tasks "$NT" --workers 30 \
    --out /path/to/scratch/ariadne/shapes/meshes --tmp "$TMPDIR"
echo "[job] done"
