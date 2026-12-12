#!/usr/bin/env python
"""Entry point of ariadne.joint.run for the shape corpus that runs under `python -I` (the jobs read downloaded
archives, so no script or working directory goes on sys.path implicitly): inserts the repo root, then
ariadne.joint.run.main(argv). Set JOINT_REGISTRY to ariadne/joint/registry_new_shapes.yaml.
  python -I scripts/joint/shapes_convert.py convert --dataset abc --task 0 --n-tasks 96
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ariadne.joint.run import main                                                  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
