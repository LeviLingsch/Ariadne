# Ariadne: Discrete Tokenization for the Physical Sciences on Arbitrary Domains

Levi Lingsch, Sepehr Mousavi, Laura De Lorenzis, Siddhartha Mishra (ETH Zurich)

Paper: [arXiv:2612.19893](https://arxiv.org/abs/2612.19893) · Code and trained weights for the paper.

One discrete tokenizer for physical fields on 2D and 3D grids, meshes, surfaces and volume point clouds, and for the
geometry of bodies as a signed distance, with one set of weights. A sample is cut into patches (fixed blocks on grids,
adaptive quadtree / octree leaves elsewhere), and every patch becomes one 23-bit token: a morphology code (one of 8,192)
and an amplitude level (one of 1,024). The tokens are decoded as a neural field that can be queried anywhere inside the
patches, blended by a partition of unity.

## Contents

| path | what |
|---|---|
| `weights/ariadne_final.pt` | the model of the paper, weights only (`model`, `config`, `phase`, `step`): 300,000 steps on the 22 public training datasets of fields and the geometry stream. 14.3M parameters are used to tokenize and decode. |
| `weights/config.json` | the training configuration (datasets and mixture, value transforms, geometry stream, schedule, model). |
| `ariadne/joint/` | the model (`model.py`: `JointTokenizer`, `build_from_checkpoint`; `vq.py`: the morphology codebook), patches and partition of unity (`patch_cache.py`, `pou_cache.py`), the shard format, the dataset registry (`registry.yaml`; shapes in `registry_new_shapes.yaml`), converters of the public releases (`converters/`), the split indices (`index/`), training windows, value transforms and metrics; the GAOT autoencoder baseline (`gaot_ae.py`). |
| `ariadne/model/`, `ariadne/dataloader/` | building blocks (patch graph encoder, context decoder) and patch construction (octree, partition-of-unity pairs, leaf graph). |
| `scripts/joint/` | training (`train_joint.py`; geometry stream: `levelset_ft_data.py`, `train_levelset_ft.py`), evaluation (`eval_joint.py`), optimized tokens and the four latent settings (`code_opt_eval.py`), geometry coding and decoding (`levelset_codec.py`, `token_search.py`), whole samples (CFD surfaces with their geometry: `end_to_end_compression.py`; whole native CFD surface and volume samples in core-and-halo windows: `full_volume.py`, their rows of Table 1: `whole_sample_rows.py`), leaf sizes (`nmax_sweep_eval.py`), storage formats (`rate_distortion.py`), the baselines (Phaedra: `cnn_matched_eval.py`; Supernode Perceiver: `train_tokenset.py`, `eval_tokenset.py`; GAOT-AE: `gaot_ae_*`; SIREN and NeurComp: `inr_baseline.py`, `inr_neurcomp.py`, `inr_sdf_baseline.py`; point-cloud codecs and SparsePCGC: `geometry_rd_public.py`, `sparsepcgc_*.py`), the convective boundary layer (`cbl_*.py`), and the tables and number macros of the paper (`paper_tables.py`, `main_table_paper.py`, `tabmain_combined.py`, `ablations_public_table.py`, `operator_opt_table.py`); data preprocessing (`submit_dataset.sh`, `preprocess_array.sbatch`) and staging (`stage_to_local.sh`). |
| other `scripts/`, `train/`, `ariadne/configs/`, `ariadne/systems/` | the convolutional Phaedra tokenizers used as baselines on grids. |

## Environment

Python 3.11 with torch (2.x, CUDA), numpy, scipy, h5py, pyyaml, omegaconf (Phaedra baselines), matplotlib and pyvista
(figures). The repository root must be on `PYTHONPATH`. `setup_env.sh` shows the module setup used for the paper's
runs; adapt it to your system. Scripts that default to cluster paths (`/path/to/scratch`, `/path/to/work`,
`/path/to/raw_data`) take them as command-line flags or environment variables.

## Load the model

```python
import torch
from ariadne.joint.model import build_from_checkpoint

ck = torch.load("weights/ariadne_final.pt", map_location="cpu", weights_only=False)
model = build_from_checkpoint(ck, "cuda")      # eval mode, with the context decoder
```

To tokenize and reconstruct registry datasets, follow `scripts/joint/eval_joint.py` (`Evaluator.eval_grid_item` /
`eval_point_item`: patches, windows, `model.reconstruct`, inverse value transform). Decoding needs, besides the tokens,
the patch layout (centres, half-sizes, point counts, item extent) and the per-field value transform.

## Data

Every dataset is public; `ariadne/joint/registry.yaml` names each source, its fields and its split. The preprocessed
shards (contiguous HDF5) are built from the registry with `scripts/joint/submit_dataset.sh`; training and evaluation
jobs copy them to node-local disk first (`scripts/joint/stage_to_local.sh`). Where a dataset has a published split, it
is used (`ariadne/joint/index/`).

The hyperelastic rubber plate (`olbc_sqh_rubber`) leaves out the samples whose largest stress exceeds 1,000: 99
training samples (`train_exclude` in the registry) and test items 34, 77, 138, 223 and 231, so that the paper tests on
251 of its 256 test samples. Evaluate it on its own with `--datasets olbc_sqh_rubber --exclude-items
34,77,138,223,231` (`eval_joint.py`, `cnn_matched_eval.py`, `train_gaot_ae.py`; the flag applies to every dataset of a
run).

## Evaluate and train

```bash
JOINT_LOCAL=$(bash scripts/joint/stage_to_local.sh --datasets all --splits test,calib --pou-strict \
              --pou-n-max 16,24,32,64) || exit 1
python scripts/joint/eval_joint.py --ckpt weights/ariadne_final.pt --datasets all --joint-root $JOINT_LOCAL \
    --out eval/ariadne
```

Training: `scripts/joint/train_joint.py` (single GPU; usage and schedule in its docstring; the paper's settings in
`weights/config.json`). The ablations are opt-in flags of the same script (see `scripts/joint/ablations_public_table.py`
for the list of runs).

## License

The code is released under the MIT License (`LICENSE`). The trained weights in `weights/` are released under
CC BY-NC 4.0 (`weights/LICENSE`), since part of the training data is licensed for non-commercial use only. Each dataset
keeps its own licence; `ariadne/joint/registry.yaml` names the sources.

## Citation

```bibtex
@article{lingsch2026ariadne,
  title   = {Ariadne: Discrete Tokenization for the Physical Sciences on Arbitrary Domains},
  author  = {Lingsch, Levi and Mousavi, Sepehr and De Lorenzis, Laura and Mishra, Siddhartha},
  journal = {arXiv preprint arXiv:2612.19893},
  year    = {2026}
}
```
