#!/bin/bash
# Ariadne's optimized tokens at several optimization budgets ("variants") for one dataset and checkpoint, in one job
# (renders/inr_baseline: optimized tokens of the per-dataset fine-tuned model, accuracy against encoding time). Each
# variant is one code_opt_eval.py compute run into $OUT/<variant>/; the test / calib splits and the n32 PoU sidecars are
# staged to node-local disk once (as code_opt_eval.sbatch). Every variant anneals or sweeps from the encoder's own
# continuous embedding (--steps 0: no cont_opt), the four-setting table's quant_opt settings otherwise:
#   sweep   one discrete coordinate-descent sweep from the encoder's tokens (topk 4 x levels -1,0,1)
#   sweep3  three sweeps
#   a50     50 soft-to-hard annealing steps (kappa 50 -> 5000), no sweep
#   a200s   200 annealing steps + one sweep (the four-setting table's recipe)
# Run-once guard: copies with the same ONCE dir exit at once (a failed run removes ONCE; the jsonl outputs resume).
#   SNAP=<snapshot> DATASETS=shift_pump CKPT=<ckpt_best.pt> OUT=<root>/code_opt_ft ONCE=<root>/once/<name> \
#   ITEMS="--max-items 16 --shard 0/2" VARIANTS="sweep a50" \
#   sbatch --export=ALL --gpus=rtx_4090:1 --job-name=inr_coft_<name> scripts/joint/inr_codeopt.sbatch
#SBATCH --job-name=inr_coft
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=150G
#SBATCH --time=04:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/inr_baseline/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${DATASETS:?DATASETS required}"; : "${CKPT:?CKPT required}"; : "${OUT:?OUT required}"
: "${VARIANTS:?VARIANTS required}"
if [ -n "${ONCE:-}" ]; then
  mkdir -p "$(dirname "$ONCE")"
  mkdir "$ONCE" 2>/dev/null || { echo "[job] $ONCE exists: another copy runs or ran; exiting"; exit 0; }
  echo "${SLURM_JOB_ID:-} $(hostname) $(date +%FT%T)" > "$ONCE/winner"
fi
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] code_opt $DATASETS ($VARIANTS) on $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
echo "[job] snapshot $SNAP ($(cat "$SNAP/SNAPSHOT_TIME" 2>/dev/null)), ckpt $CKPT"
T0=$(date +%s)
JOINT_LOCAL=$(ARIADNE=$SNAP bash "$SNAP/scripts/joint/stage_to_local.sh" --datasets "$DATASETS" --splits test,calib \
              --pou-strict --pou-n-max 32 --budget-gb 150) || {
  echo "[job] staging FAILED"; [ -z "${ONCE:-}" ] || rm -rf "$ONCE"; exit 1; }
export JOINT_LOCAL JOINT_POU_STRICT=1
echo "[job] staged in $(( $(date +%s) - T0 )) s"
cd "$SNAP"
COMMON="--n-max 32 --steps 0 --topk 4 --amp-steps=-1,0,1 --anneal-from cont --anneal-k 16 --kappa 50,5000
        --anneal-lr-m 0.01 --anneal-lr-a 1.0 --anneal-every 10"
declare -A VA=([sweep]="--qopt snap --sweeps 1" [sweep3]="--qopt snap --sweeps 3"
               [a50]="--qopt anneal --anneal-steps 50 --sweeps 0" [a200s]="--qopt anneal --anneal-steps 200 --sweeps 1")
rc=0
for v in $VARIANTS; do
  [ -n "${VA[$v]:-}" ] || { echo "[job] unknown variant $v"; rc=1; continue; }
  echo "[job] variant $v: ${VA[$v]} ${ITEMS:-}"
  python scripts/joint/code_opt_eval.py compute --ckpt "$CKPT" --datasets "$DATASETS" --out "$OUT/$v" \
      --joint-root "$JOINT_LOCAL" $COMMON ${VA[$v]} ${ITEMS:-} || rc=1
done
echo "[job] exit $rc, total $(( $(date +%s) - T0 )) s"
if [ -n "${ONCE:-}" ]; then if [ $rc -ne 0 ]; then rm -rf "$ONCE"; else touch "$ONCE/DONE"; fi; fi
exit $rc
