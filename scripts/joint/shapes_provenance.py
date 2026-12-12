#!/usr/bin/env python
"""Write PROVENANCE.md into each raw shape-dataset directory (lab data) from the download ledger (19 Oct 2026):
source URLs, licences, citations, files with sizes and checksums. Run after scripts/joint/shapes_download.sh.

  python scripts/joint/shapes_provenance.py --ledger $SCRATCH/ariadne/shapes/meta/download_ledger.tsv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

RAW = Path("/path/to/raw_data/shapes")

TEXT = {
    "abc": """# ABC: A Big CAD Model Dataset (raw download, OBJ chunks 0000-0004)

- Source: NYU Faculty Digital Archive, https://archive.nyu.edu/handle/2451/43778 (links: obj_v00.txt /
  stat_v00.txt here, from https://deep-geometry.github.io/abc-dataset/data/; sizes size.yml, md5 md5.yml).
- Paper: S. Koch, A. Matveev, Z. Jiang, F. Williams, A. Artemov, E. Burnaev, M. Alexa, D. Zorin, D. Panozzo.
  "ABC: A Big CAD Model Dataset For Geometric Deep Learning", CVPR 2019, arXiv:1812.06216.
- Licence: the dataset (collection, scripts) is MIT (https://github.com/deep-geometry/abc-dataset/blob/master/LICENSE).
  The models' copyright stays with their creators under Onshape's terms of use for public documents
  (https://www.onshape.com/legal/terms-of-use#your_content); the ABC website points to these terms.
- Content: abc_<chunk>_obj_v00.7z = Onshape triangulations (OBJ, patches share vertices) of the models of chunk
  <chunk> (10,000 ids per chunk; only ids with an OBJ, 7,168 in chunk 0000); abc_<chunk>_stat_v00.7z = per-model
  statistics (YAML: surface / curve types, #sharp curves). Feature annotations (feat, ~4 GB per chunk) were not
  downloaded (over the size budget); sharp edges are detected from dihedral angles instead.
- Used by: ariadne shape corpus (joint_cache/abc; ariadne/joint/registry_new_shapes.yaml).
""",
    "thingi10k": """# Thingi10K (raw download, npz variant)

- Source: HuggingFace dataset Thingi10K/Thingi10K (https://huggingface.co/datasets/Thingi10K/Thingi10K),
  file Thingi10K_npz.tar.gz (vertex / facet arrays of the raw meshes, npz/<file_id>.npz) and metadata/*.csv
  (copied into metadata/, plus the dataset README as metadata/HF_README.md). SHA-256 checked against the HF LFS oid.
- Paper: Q. Zhou, A. Jacobson. "Thingi10K: A Dataset of 10,000 3D-Printing Models", arXiv:1605.04797, 2016.
- Licence: per model (metadata/input_summary.csv, column License): Creative Commons BY-SA 3680, BY 2945, BY-NC
  1581, BY-NC-SA 975, BY-NC-ND 330, GPL 202, CC public domain dedication 99, public domain 88, BY-ND 84, BSD 10,
  LGPL 2, unknown 4 files. The code of the thingi10k package is Apache 2.0.
- Used by: ariadne shape corpus (joint_cache/thingi10k); the per-shape licence is kept in
  ariadne/joint/index/thingi10k/shapes.json.gz and per item in joint_cache/thingi10k/items/*.jsonl.
""",
    "gso": """# Google Scanned Objects (raw download)

- Source: Gazebo Fuel, collection "Scanned Objects by Google Research", owner GoogleResearch
  (https://app.gazebosim.org/GoogleResearch/fuel/collections/Scanned%20Objects%20by%20Google%20Research); one zip per
  model from https://fuel.gazebosim.org/1.0/GoogleResearch/models/<name>.zip (meshes/model.obj + textures,
  thumbnails, SDF). fuel_models_listing.json = the collection listing at download time (1,046 entries; the 16 by
  other owners were not downloaded). Zip integrity checked with unzip -t (Fuel publishes no checksums).
- Paper: L. Downs, A. Francis, N. Koenig, B. Kinman, R. Hickman, K. Reymann, T. B. McHugh, V. Vanhoucke.
  "Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items", ICRA 2022, arXiv:2204.11918.
- Licence: Creative Commons Attribution 4.0 International (every GoogleResearch model, per the Fuel listing).
- Used by: ariadne shape corpus (joint_cache/gso).
""",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", required=True)
    a = ap.parse_args()
    rows = [line.rstrip("\n").split("\t") for line in open(a.ledger) if line.strip()]
    for ds, txt in TEXT.items():
        files = [r for r in rows if r[0] == ds]
        lines = [txt, "\n## Files (download ledger)\n", "| file | bytes | location | md5 | downloaded |", "|---|---|---|---|---|"]
        seen = set()
        for r in reversed(files):
            if r[1] in seen:
                continue
            seen.add(r[1])
            lines.append(f"| {r[1]} | {int(r[2]):,} | {r[3]} | {r[4]} | {r[5]} |")
        lines.append(f"\nWritten {time.strftime('%Y-%m-%d %H:%M')} by scripts/joint/shapes_provenance.py "
                     f"(download: scripts/joint/shapes_download.sh).\n")
        (RAW / ds / "PROVENANCE.md").write_text("\n".join(lines))
        print(f"wrote {RAW / ds / 'PROVENANCE.md'}")


if __name__ == "__main__":
    main()
