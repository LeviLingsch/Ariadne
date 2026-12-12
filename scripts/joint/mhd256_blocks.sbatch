#!/bin/bash
# Ariadne on the MHD_256 test snapshot at 3^3 / 5^3 blocks (mhd256_blocks.py), from a code snapshot. Per block size:
# the frame (leaf half-size) is chosen on the CALIBRATION snapshot as renders/mhd_large chose it, with mhd_large.py
# selftest on its first 120^3 cells (divisible by 2, 3, 4, 5; all 7 fields; frames h32 / h64 / h128 / h256; lowest mean
# relative L1 of the whole-window runs); then the test snapshot is wrapped and tokenized at that frame. The tile core is
# --core (one window when >= the leaves per axis); on failure (memory) the run is repeated with half the core.
#   SNAP=<snapshot> BLOCKS="3 5" OUT=<dir> sbatch --export=ALL --gpus=rtx_pro_6000:1 scripts/joint/mhd256_blocks.sbatch
#SBATCH --job-name=inr_mhd256_ari
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --tmp=8G
#SBATCH --time=03:00:00
#SBATCH --exclude=node-0,node-0
#SBATCH --output=/path/to/scratch/ariadne/inr_baseline/logs/%x_%j.out
set -uo pipefail
: "${SNAP:?SNAP required}"; : "${OUT:?OUT required}"
RAW=/path/to/scratch/ariadne/raw/well_mhd256
CODEC=/path/to/scratch/ariadne/mhd_large/run/codec.json
source "$SNAP/setup_env.sh" >/dev/null 2>&1
export PYTHONPATH=$SNAP:${PYTHONPATH:-}
echo "[job] mhd256 blocks ${BLOCKS:-3 5} on $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
LOC=${TMPDIR:-/tmp}/mhd256
mkdir -p "$LOC" && cp $RAW/MHD_256_test_Ma_2_Ms_2_t090.h5 $RAW/MHD_256_valid_Ma_2_Ms_2_t090.h5 $CODEC "$LOC/" || exit 1
cd "$SNAP"
F=density,magnetic_field_x,magnetic_field_y,magnetic_field_z,velocity_x,velocity_y,velocity_z
rc=0
for p in ${BLOCKS:-3 5}; do
  n=$(( 120 / p ))
  ST=$OUT/selftest_b$p
  [ -s $ST/selftest.jsonl ] || python scripts/joint/mhd_large.py selftest --data $LOC/MHD_256_valid_Ma_2_Ms_2_t090.h5 \
      --codec $LOC/codec.json --out $ST --sub 120 --cases $p:$n --fields $F --frames h32,h64,h128,h256 \
      --main-frame $(( 64 * p / 2 )) || { echo "[job] selftest $p FAILED"; rc=1; continue; }
  FR=$(python - $ST/selftest.jsonl <<'EOF'
import json, sys
from collections import defaultdict
e = defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["case"] == "whole":
        e[r["frame"]].append(r["relL1"])
m = {f: sum(v) / len(v) for f, v in e.items()}
for f, v in sorted(m.items()):
    print(f"frame {f}: mean relL1 {v:.3f} %", file=sys.stderr)
print(min(m, key=m.get))
EOF
)
  echo "[job] $p^3: frame $FR chosen on the calibration sub-volume"
  [ -s $OUT/b$p/summary.json ] && continue
  N=$(( (256 + p - 1) / p ))
  python scripts/joint/mhd256_blocks.py --data $LOC/MHD_256_test_Ma_2_Ms_2_t090.h5 --codec $LOC/codec.json --block $p \
      --frame $FR --core ${CORE:-$N} --out $OUT/b$p \
  || python scripts/joint/mhd256_blocks.py --data $LOC/MHD_256_test_Ma_2_Ms_2_t090.h5 --codec $LOC/codec.json \
      --block $p --frame $FR --core $(( (N + 1) / 2 )) --out $OUT/b$p || rc=1
done
echo "[job] exit $rc"
exit $rc
