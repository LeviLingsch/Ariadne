#!/bin/bash
# Download the public shape datasets for the geometry-tokenizer corpus (19 Oct 2026): GSO, Thingi10K (npz variant),
# ABC OBJ chunks 0000-0004 (+ their tiny stat files). Raw archives go to lab data, at most CAP_GB (50) in total
# under $lab; any file that would push the total past the cap goes to $OVERFLOW ($SCRATCH) instead. Sizes are
# checked BEFORE each download (ABC size.yml, Fuel `filesize`, HF LFS size). Idempotent: files already present with
# the expected size (and md5 where the source publishes one) are skipped. Never touches anything outside
# $lab/{abc,thingi10k,gso} and $OVERFLOW.
#   bash scripts/joint/shapes_download.sh            (or as a Slurm job: scripts/joint/shapes_download.sbatch)
# Inputs: $META (the ABC link / size / md5 lists, the GSO model list, the Thingi10K metadata) prepared on 19 Oct 2026.
set -euo pipefail
lab=${lab:-/path/to/raw_data/shapes}
OVERFLOW=${OVERFLOW:-${SCRATCH:-/path/to/scratch/$USER}/ariadne/shapes_raw}
META=${META:-${SCRATCH:-/path/to/scratch/$USER}/ariadne/shapes/meta}
CAP_GB=${CAP_GB:-50}
ABC_CHUNKS=${ABC_CHUNKS:-"0000 0001 0002 0003 0004"}
GSO_PAR=${GSO_PAR:-6}
LEDGER=$META/download_ledger.tsv           # dataset  file  bytes  location  md5  time
CAP=$((CAP_GB * 1000000000))
mkdir -p "$lab"/{abc,thingi10k,gso} "$OVERFLOW"/{abc,thingi10k,gso}
touch "$LEDGER"
log() { echo "$(date +%H:%M:%S) $*"; }

lab_bytes() { du -sb "$lab" | cut -f1; }

# dest_for <dataset> <name> <bytes> -> prints the directory the file belongs in (lab unless it would pass the cap;
# an existing complete copy in either place wins).
dest_for() {
  local ds=$1 name=$2 bytes=$3
  for d in "$lab/$ds" "$OVERFLOW/$ds"; do
    if [ -f "$d/$name" ] && [ "$(stat -c %s "$d/$name")" = "$bytes" ]; then echo "$d"; return; fi
  done
  local used; used=$(lab_bytes)
  if [ $((used + bytes)) -le $CAP ]; then echo "$lab/$ds"; else echo "$OVERFLOW/$ds"; fi
}

fetch() {   # fetch <url> <dest file> <expected bytes or ''> <md5 or ''>
  local url=$1 out=$2 bytes=$3 md5=$4 tmp="$2.part"
  if [ -f "$out" ] && { [ -z "$bytes" ] || [ "$(stat -c %s "$out")" = "$bytes" ]; }; then
    return 0
  fi
  local try
  for try in 1 2 3 4; do
    rm -f "$tmp"
    if curl -sSL --fail --retry 3 --connect-timeout 30 -o "$tmp" "$url"; then
      if [ -n "$bytes" ] && [ "$(stat -c %s "$tmp")" != "$bytes" ]; then
        log "size mismatch $out: $(stat -c %s "$tmp") != $bytes (try $try)"; continue
      fi
      if [ -n "$md5" ] && [ "$(md5sum "$tmp" | cut -d' ' -f1)" != "$md5" ]; then
        log "md5 mismatch $out (try $try)"; continue
      fi
      mv "$tmp" "$out"; return 0
    fi
    log "curl failed $url (try $try)"; sleep 20
  done
  rm -f "$tmp"; return 1
}

record() { echo -e "$1\t$(basename "$2")\t$(stat -c %s "$2")\t$(dirname "$2")\t${3:--}\t$(date +%FT%T)" >> "$LEDGER"; }

# ── Thingi10K (npz variant = the raw meshes' vertex / facet arrays; HF dataset Thingi10K/Thingi10K) ─────────────────
HF=https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main
T_BYTES=4085347936
d=$(dest_for thingi10k Thingi10K_npz.tar.gz $T_BYTES)
log "thingi10k npz -> $d (lab now $(lab_bytes) B)"
fetch "$HF/Thingi10K_npz.tar.gz" "$d/Thingi10K_npz.tar.gz" $T_BYTES "" && record thingi10k "$d/Thingi10K_npz.tar.gz"
mkdir -p "$lab/thingi10k/metadata"
for f in contextual_data.csv file_ids.txt geometry_data.csv input_summary.csv tag_data.csv; do
  cp -p "$META/thingi10k/$f" "$lab/thingi10k/metadata/$f"
done
cp -p "$META/thingi10k/README.md" "$lab/thingi10k/metadata/HF_README.md"

# ── GSO (Gazebo Fuel, owner GoogleResearch, collection "Scanned Objects by Google Research": 1,030 models) ───────────
cp -p "$META/gso/gso_models.json" "$lab/gso/fuel_models_listing.json"
python3 -I - "$META/gso/gso_models.json" > "$META/gso/gso_jobs.tsv" <<'EOF'
import json, sys, urllib.parse
for m in json.load(open(sys.argv[1])):
    if m["owner"] == "GoogleResearch":
        print(f"{m['name']}\t{m['filesize']}\thttps://fuel.gazebosim.org/1.0/GoogleResearch/models/"
              f"{urllib.parse.quote(m['name'])}.zip")
EOF
G_BYTES=$(awk -F'\t' '{s+=$2} END {print s}' "$META/gso/gso_jobs.tsv")
used=$(lab_bytes); have=$(du -sb "$lab/gso" | cut -f1)
if [ $((used - have + G_BYTES)) -le $CAP ]; then d=$lab/gso; else d=$OVERFLOW/gso; fi
log "gso: $(wc -l < "$META/gso/gso_jobs.tsv") models, listed $G_BYTES B -> $d"
export -f fetch log
export GD=$d
# Fuel's `filesize` is not always the zip's size: check the zip's integrity instead.
cut -f1,3 "$META/gso/gso_jobs.tsv" | xargs -d '\n' -P "$GSO_PAR" -I{} bash -c '
  name=$(echo "{}" | cut -f1); url=$(echo "{}" | cut -f2); out="$GD/$name.zip"
  if [ -f "$out" ] && unzip -tqq "$out" >/dev/null 2>&1; then exit 0; fi
  for t in 1 2 3; do
    fetch "$url" "$out" "" "" && unzip -tqq "$out" >/dev/null 2>&1 && exit 0
    rm -f "$out"; sleep 10
  done
  echo "GSO FAILED $name" >&2'
n_ok=$(ls "$d"/*.zip 2>/dev/null | wc -l)
log "gso: $n_ok zips in $d ($(du -sb "$d" | cut -f1) B)"
echo -e "gso\t$n_ok zips\t$(du -sb "$d" | cut -f1)\t$d\t-\t$(date +%FT%T)" >> "$LEDGER"

# ── ABC (NYU archive; no Range support, so no resume: a failed transfer restarts) ────────────────────────────────────
cp -p "$META/abc"/{obj_v00.txt,stat_v00.txt,size.yml,md5.yml} "$lab/abc/"
for c in $ABC_CHUNKS; do
  for kind in obj stat; do
    f=abc_${c}_${kind}_v00.7z
    url=$(awk -v f=$f '$2 == f {print $1}' "$META/abc/${kind}_v00.txt")
    bytes=$(awk -v f=$f: '$1 == f {print $2}' "$META/abc/size.yml")
    md5=$(awk -v f=$f: '$1 == f {print $2}' "$META/abc/md5.yml" | head -1)
    d=$(dest_for abc $f $bytes)
    log "abc $f ($bytes B) -> $d (lab now $(lab_bytes) B)"
    fetch "$url" "$d/$f" "$bytes" "$md5" && record abc "$d/$f" "$md5"
  done
done
log "done; lab total $(lab_bytes) B (cap $CAP)"
