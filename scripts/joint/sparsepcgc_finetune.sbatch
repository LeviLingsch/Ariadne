#!/bin/bash
# Fine-tune one SparsePCGC dense model (sparsepcgc_finetune.py) on the shape corpus' train split, from a code snapshot;
# the train + val splits of abc / thingi10k / gso staged to node-local disk once.
#   SNAP=$(bash scripts/joint/snapshot_code.sh learned_pcc) MODEL=dense ONCE=<dir> \
#   sbatch --gpus=rtx_4090:1 --time=4:00:00 --job-name=lpcc_ft_dense --export=ALL scripts/joint/sparsepcgc_finetune.sbatch
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=80G
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/learned_pcc/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${MODEL:?MODEL required}"
L=/path/to/scratch/ariadne/learned_pcc
if [ -n "${ONCE:-}" ]; then mkdir "$ONCE" 2>/dev/null || { echo "[job] another copy started; exiting"; exit 0; }; fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$SNAP JOINT_REGISTRY=$SNAP/ariadne/joint/registry_new_shapes.yaml PIP_CACHE_DIR=$L/pip_cache
echo "[job] $SLURM_JOB_ID on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)); snapshot $SNAP; model $MODEL"
T0=$(date +%s)
if J=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets abc,thingi10k,gso --splits train,val \
       --no-pou --budget-gb 75); then
  export JOINT_ROOT=$J; echo "[job] staged in $(( $(date +%s) - T0 )) s"
else
  echo "[job] staging failed; reading from Lustre"
fi
cd "$SNAP"
python scripts/joint/sparsepcgc_finetune.py --ckpts $L/weights_sparsepcgc/ckpts --out "${FT_OUT:-$L/finetuned}" \
  --model "$MODEL" --steps "${STEPS:-6000}" --lr "${LR:-1e-4}" --rel="${FT_REL:--2,-1,0,1}"
rc=$?
echo "[job] exit $rc after $(( $(date +%s) - T0 )) s"
exit $rc
