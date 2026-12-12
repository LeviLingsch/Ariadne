#!/usr/bin/env python
"""Native 2D Phaedra tokenizer (AE_FSQ_4x4) as a baseline for the patch GNN tokenizer.

Two uses:
  --dataset riemann   the tokenizer on its home turf: CEU_2D_RiemannCurvedLowRes on its
                      native 128x128 grid. Reproduces the downstream "tokenizer floor"
                      (masked_discrete_diffusion_pde, val/ceu_crp/tokenizer_floor_rel_l1 =
                      0.03845933 in mdd_smoke_12286988.out; that run's config
                      $SCRATCH/mddpde_smoke/config_smoke.yaml has val max_members 8 /
                      validation.samples 8, pair 0->14, so the floor is over val members
                      9640..9647 at t=14; config_crp.yaml would use the first 16) and
                      reports per-variable / per-timestep error on held-out members.
  --dataset cone      "interpolate, tokenize, interpolate back" on a point cloud
                      (CEU_2D_Cone.vtkhdf, a high-order DG mesh with AMR): scattered
                      points -> griddata (linear, nearest fill outside the hull) onto a
                      128x128 grid over the points' bounding box -> normalise ->
                      reconstruct2d -> RegularGridInterpolator back to the original
                      points. Also reports the interpolation-only floor (same round trip
                      with the tokenizer removed) so the tokenizer's share is separable.
                      Items are (sample, step) snapshots of TEST samples 116-131 (the
                      contiguous 100/16/16 split of ariadne's ConeSource), scored on
                      the file's raw per-element nodes (DG duplicates kept; they are
                      merged, values averaged, only for building the grid). Fields are
                      z-scored either with dataset stats (8 evenly spaced train items,
                      the pointcloud_patches.field_stats recipe) or per item.

Model / loading. Follows masked_discrete_diffusion_pde/train.py::load_decoder exactly
(decoder.model_name = Phaedra_AE_FSQ_4x4, use_ema = true): PhaedraAEFSQSystem built from
Phaedra/configs/model_phaedra_ae_fsq_4x4.yaml, pytorch_model.bin loaded with strict=False
after stripping a uniform "module."/"model." prefix, then the EMA shadow_params from
ema.pt copied over model.parameters() in order. The helpers are copied rather than
imported because train.py's sibling modules (data, model, diffusion) have generic names.

Normalisation. The tokenizer is single-channel and was trained on per-variable z-scores
x_n = (x - mean_var) / (std_var + 1e-6). Three sets of stats exist for RiemannCurved:
  TOKENIZE  ICML_rebuttal_2026/configs/ceu_crp_lowres_tokens.yaml -- used by
            ICML_rebuttal_2026/scripts/generate_tokens.py to WRITE
            token_data/Phaedra_tokens/CEU2D_RiemannCurvedTokens.nc. The encoder side of
            the downstream floor therefore used these.
  DENORM    masked_discrete_diffusion_pde/config_*.yaml `denormalization:` block, which
            _resolve_denorm_stats_for_dataset picks via the alias ceu_crp ->
            ceu_2d_riemanncurvedlowres. Identical to TOKENIZE except v mean (0.00042 vs
            0.0026327: the u mean was copy-pasted), so the downstream floor decodes v
            with a 0.0022 offset.
  TRAIN     Phaedra/configs/data_pretraining.yaml, what the tokenizer was trained with;
            differs from TOKENIZE only in rho (0.551906/0.323048 vs 0.548238/0.322666).
The default everywhere below is TOKENIZE on both sides (self-consistent); the downstream
convention (TOKENIZE in, DENORM out) is reported separately to reproduce 3.85%.

Continuous ("infinite codebook") path. Both quantizers are Phaedra FSQ modules
(Phaedra/model/building_blocks/quantizers/fsq_quant.py): morphology FSQ(levels
[5,4,4,3,3,3,2,2], dim 8, scale 10) and amplitude FSQ(levels [1024], dim 1, scale 0.1).
FSQ.__call__ does z*scale -> project_in -> quantize -> project_out -> /scale, where
quantize(z) = round_ste(bound(z)) / (levels // 2). quantized=False swaps quantize, on
the two module instances only and only inside a context manager, for
bound(z) / (levels // 2): the rounding is removed, bound (tanh squashing), the
half-width renormalisation, scale and projections are kept. (For this checkpoint both
projections are Identity because dim == len(levels).) Token indices computed in that
mode are meaningless and are discarded.

Relative L1 everywhere is the downstream definition: mean|pred - true| /
(mean|true| + 1e-8) per (field, variable) in PHYSICAL units, then averaged; "pooled" is
the mean over variables.

Examples
  PYTHONPATH=. python scripts/phaedra2d_baseline.py \
      --dataset riemann --out $SCRATCH/phaedra2d_baseline/riemann
  PYTHONPATH=. python scripts/phaedra2d_baseline.py \
      --dataset cone --out $SCRATCH/phaedra2d_baseline/cone
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PHAEDRA_ROOT = Path("/path/to/home/Phaedra")
PHAEDRA_CONFIG = PHAEDRA_ROOT / "Phaedra" / "configs" / "model_phaedra_ae_fsq_4x4.yaml"
PHAEDRA_WEIGHTS = Path("/path/to/home/Phaedra-Models/Phaedra/AE_FSQ_4x4")

CRP_SOURCE = Path("/path/to/raw_data/synthetic/CEU_2D_RiemannCurvedLowRes.nc")
CRP_TOKENS = Path("/path/to/raw_data/token_data/Phaedra_tokens/CEU2D_RiemannCurvedTokens.nc")
CONE_PATH = Path("/path/to/raw_data/unstruct_data/bluff_unsteady/CEU_2D_Cone.vtkhdf")

CRP_VARS = ("rho", "u", "v", "p")
# (mean, std) per variable; provenance in the module docstring.
CRP_STATS_TOKENIZE = {"rho": (0.548238, 0.322666), "u": (0.00042, 0.275455),
                      "v": (0.0026327, 0.275455), "p": (0.552022, 0.169886)}
CRP_STATS_DENORM = {"rho": (0.548238, 0.322666), "u": (0.00042, 0.275455),
                    "v": (0.00042, 0.275455), "p": (0.552022, 0.169886)}
CRP_STATS_TRAIN = {"rho": (0.551906, 0.323048), "u": (0.00042, 0.275455),
                   "v": (0.0026327, 0.275455), "p": (0.552022, 0.169886)}

NORM_EPS = 1e-6      # generate_tokens.py / Phaedra normalize_tensor: (x - m) / (s + 1e-6)
GRID = 128           # tokenizer input resolution


# --------------------------------------------------------------------------------------
# Loading (mirrors masked_discrete_diffusion_pde/train.py)
# --------------------------------------------------------------------------------------
@dataclass
class Phaedra2DHandle:
    task: object
    model: torch.nn.Module
    device: torch.device
    load_info: dict


def _normalize_state_dict_keys(state_dict: dict) -> dict:
    if not state_dict:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith("module.") for k in keys):
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    if all(k.startswith("model.") for k in keys):
        return {k.replace("model.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def _load_state_dict_from_path(path: Path) -> dict:
    if path.is_dir():
        candidate = path / "pytorch_model.bin"
        if not candidate.exists():
            for ext in ("*.pt", "*.pth", "*.bin"):
                matches = list(path.glob(ext))
                if matches:
                    candidate = matches[0]
                    break
        if not candidate.exists():
            raise FileNotFoundError(f"No model file found in directory: {path}")
        path = candidate
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict):
        if "model" in state:
            return state["model"]
        if "state_dict" in state:
            return state["state_dict"]
    return state


def _apply_ema_weights(model: torch.nn.Module, ema_path: Path) -> int:
    ema_state = torch.load(ema_path, map_location="cpu")
    shadow = ema_state.get("shadow_params")
    if shadow is None:
        raise ValueError(f"EMA file missing shadow_params: {ema_path}")
    params = list(model.parameters())
    if len(params) != len(shadow):
        raise ValueError("EMA shadow length does not match model parameters")
    for p, s in zip(params, shadow):
        p.data.copy_(s.to(p.device))
    return int(ema_state.get("num_updates", -1))


def load_phaedra2d(device, model_path: Path = PHAEDRA_WEIGHTS, use_ema: bool = True) -> Phaedra2DHandle:
    """Phaedra_AE_FSQ_4x4 with EMA weights, eval mode, on `device`."""
    from omegaconf import OmegaConf
    if str(PHAEDRA_ROOT) not in sys.path:
        sys.path.insert(0, str(PHAEDRA_ROOT))
    from Phaedra.systems import PhaedraAEFSQSystem

    device = torch.device(device)
    model_path = Path(model_path).expanduser().resolve()
    task = PhaedraAEFSQSystem(OmegaConf.load(PHAEDRA_CONFIG))
    state_dict = _normalize_state_dict_keys(_load_state_dict_from_path(model_path))
    missing, unexpected = task.model.load_state_dict(state_dict, strict=False)
    info = {"missing_keys": len(missing), "unexpected_keys": len(unexpected),
            "n_state_tensors": len(state_dict), "ema": bool(use_ema)}
    if use_ema:
        ema_path = model_path / "ema.pt" if model_path.is_dir() else model_path.parent / "ema.pt"
        if not ema_path.exists():
            raise FileNotFoundError(f"EMA path not found: {ema_path}")
        info["ema_num_updates"] = _apply_ema_weights(task.model, ema_path)
    task.model.to(device)
    task.model.eval()
    return Phaedra2DHandle(task=task, model=task.model, device=device, load_info=info)


# --------------------------------------------------------------------------------------
# Encode / decode
# --------------------------------------------------------------------------------------
def _fsq_quantize_unrounded(self, z):
    """FSQ.quantize without round_ste: bound + renormalisation to [-1, 1] only."""
    return self.bound(z) / (self._levels // 2)


@contextmanager
def unrounded_fsq(model):
    """Within the block both FSQ quantizers of `model` skip rounding (continuous path)."""
    qs = (model.quantizer, model.approximate_continuous)
    for q in qs:
        q.quantize = types.MethodType(_fsq_quantize_unrounded, q)
    try:
        yield
    finally:
        for q in qs:
            del q.quantize          # falls back to the class method


def _as_nchw(x):
    """(H,W) | (B,H,W) | (B,1,H,W), numpy or torch -> float32 torch (B,1,H,W) + restorer."""
    is_np = isinstance(x, np.ndarray)
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) if is_np else x.float()
    shape = tuple(t.shape)
    if t.ndim == 2:
        t = t[None, None]
    elif t.ndim == 3:
        t = t[:, None]
    elif t.ndim != 4 or t.shape[1] != 1:
        raise ValueError(f"expected (H,W), (B,H,W) or (B,1,H,W), got {shape}")
    if tuple(t.shape[-2:]) != (GRID, GRID):
        raise ValueError(f"Phaedra AE_FSQ_4x4 takes {GRID}x{GRID} fields, got {shape}")

    def restore(y):
        y = y.reshape(shape)
        return y.cpu().numpy() if is_np else y
    return t, restore


@torch.inference_mode()
def reconstruct2d(handle: Phaedra2DHandle, field, quantized: bool = True, chunk: int = 32):
    """decode(encode(field)) for fields already normalised with the tokenizer's stats.

    field: (128,128), (B,128,128) or (B,1,128,128), numpy or torch; the result has the
    same shape/type and the same normalisation. quantized=False bypasses the rounding in
    both FSQ quantizers (see unrounded_fsq) -- the infinite-codebook continuous path.
    """
    x, restore = _as_nchw(field)
    model, out = handle.model, []
    ctx = nullcontext() if quantized else unrounded_fsq(model)
    with ctx:
        for i in range(0, x.shape[0], chunk):
            xb = x[i:i + chunk].to(handle.device)
            quant = model.encode(xb)[0]
            out.append(model.decode(quant).float())
    return restore(torch.cat(out, 0))


@torch.inference_mode()
def encode2d(handle: Phaedra2DHandle, field, chunk: int = 32):
    """Normalised field -> (morph, amp) token grids, each (B, 32, 32) int64 on CPU."""
    x, _ = _as_nchw(field)
    morph, amp = [], []
    for i in range(0, x.shape[0], chunk):
        _, _, (m, a), _ = handle.model.encode(x[i:i + chunk].to(handle.device))
        morph.append(m.long().cpu())
        amp.append(a.long().cpu())
    return torch.cat(morph), torch.cat(amp)


@torch.inference_mode()
def decode_tokens2d(handle: Phaedra2DHandle, morph, amp, chunk: int = 32):
    """Exactly masked_discrete_diffusion_pde/train.py::decode_tokens (morph WITHOUT the
    token-file morphology_offset). Returns normalised (B, 128, 128) numpy."""
    model, out = handle.model, []
    morph, amp = torch.as_tensor(morph).long(), torch.as_tensor(amp).long()
    for i in range(0, morph.shape[0], chunk):
        m = morph[i:i + chunk].to(handle.device)
        a = amp[i:i + chunk].to(handle.device)
        emb = torch.cat([model.quantizer.get_codebook_entry(m),
                         model.approximate_continuous.get_codebook_entry(a)], dim=1)
        out.append(model.decode(emb)[:, 0].float().cpu())
    return torch.cat(out).numpy()


def normalise(x, stats):
    m, s = stats
    return (x - m) / (s + NORM_EPS)


def denormalise(x, stats):
    m, s = stats
    return x * s + m                   # downstream denorm has no eps


def rel_l1(pred, true):
    """masked_discrete_diffusion_pde/train.py::_relative_l1."""
    return float(np.mean(np.abs(pred - true)) / (np.mean(np.abs(true)) + 1e-8))


# --------------------------------------------------------------------------------------
# RiemannCurved: downstream floor + held-out breakdown
# --------------------------------------------------------------------------------------
def _split_range(ds, name):
    a, b = str(ds.getncattr(f"split_{name}_range")).split(":")
    return int(a), int(b)


def eval_riemann(handle, args):
    import netCDF4 as nc
    res = {"normalisation": {"tokenize": CRP_STATS_TOKENIZE, "downstream_denorm": CRP_STATS_DENORM,
                             "phaedra_training": CRP_STATS_TRAIN}}
    src = nc.Dataset(str(CRP_SOURCE), "r")
    tok = nc.Dataset(str(CRP_TOKENS), "r")
    offset = int(tok.getncattr("morphology_offset"))
    val_lo, val_hi = _split_range(tok, "val")
    test_lo, test_hi = _split_range(tok, "test")
    assert np.array_equal(np.asarray(tok.variables["member"][:5]), np.arange(5)), \
        "token file members are not 0..N-1; index by member id instead"
    T = int(args.time_index)

    # ---- (1) downstream floor: val members, output time T -----------------------------
    val_members = list(range(val_lo, val_hi))[: args.n_val]
    print(f"\n[riemann] val members {val_members[0]}..{val_members[-1]} (n={len(val_members)}), t={T}")
    per = {k: {v: [] for v in CRP_VARS} for k in
           ("A_downstream", "B_stored_consistent", "C_encdec_q", "D_encdec_cont", "E_encdec_q_trainstats")}
    match = {v: [] for v in CRP_VARS}
    for v in CRP_VARS:
        true = np.stack([np.asarray(src.variables[v][m, T], dtype=np.float32) for m in val_members])
        morph = np.stack([np.asarray(tok.variables[f"{v}_morph"][m, T]) for m in val_members]).astype(np.int64) - offset
        amp = np.stack([np.asarray(tok.variables[f"{v}_amp"][m, T]) for m in val_members]).astype(np.int64)
        dec = decode_tokens2d(handle, morph, amp)
        xn = normalise(true, CRP_STATS_TOKENIZE[v])
        rq = reconstruct2d(handle, xn, quantized=True)
        rc = reconstruct2d(handle, xn, quantized=False)
        re = reconstruct2d(handle, normalise(true, CRP_STATS_TRAIN[v]), quantized=True)
        m2, a2 = encode2d(handle, xn)
        match[v] = [float(((m2.numpy() == morph) & (a2.numpy() == amp)).mean())]
        for i in range(len(val_members)):
            per["A_downstream"][v].append(rel_l1(denormalise(dec[i], CRP_STATS_DENORM[v]), true[i]))
            per["B_stored_consistent"][v].append(rel_l1(denormalise(dec[i], CRP_STATS_TOKENIZE[v]), true[i]))
            per["C_encdec_q"][v].append(rel_l1(denormalise(rq[i], CRP_STATS_TOKENIZE[v]), true[i]))
            per["D_encdec_cont"][v].append(rel_l1(denormalise(rc[i], CRP_STATS_TOKENIZE[v]), true[i]))
            per["E_encdec_q_trainstats"][v].append(rel_l1(denormalise(re[i], CRP_STATS_TRAIN[v]), true[i]))

    def summarise(block, n=None):
        out = {}
        for k, d in block.items():
            vv = {v: float(np.mean(d[v][:n])) for v in CRP_VARS}
            vv["pooled"] = float(np.mean([np.mean(d[v][:n]) for v in CRP_VARS]))
            out[k] = vv
        return out

    labels = {"A_downstream": "stored tokens, DENORM stats (== downstream metric)",
              "B_stored_consistent": "stored tokens, TOKENIZE stats both ways",
              "C_encdec_q": "reconstruct2d quantized, TOKENIZE stats",
              "D_encdec_cont": "reconstruct2d continuous (no rounding), TOKENIZE",
              "E_encdec_q_trainstats": "reconstruct2d quantized, TRAIN stats"}
    subsets = [(f"first {n} val members" + (" (== mdd_smoke_12286988, logged 3.8459%)" if n == 8 else
                                           " (== config_crp.yaml validation.samples)" if n == 16 else ""), n)
               for n in sorted(set(min(n, len(val_members)) for n in args.report_subsets))
               if n < len(val_members)]
    subsets.append((f"all {len(val_members)} val members", None))
    for tag, n in subsets:
        res[f"val_first{n}" if n else "val_all"] = summarise(per, n)
    res["val_members"] = val_members
    res["val_per_member"] = {k: {v: [100 * x for x in d[v]] for v in CRP_VARS} for k, d in per.items()}
    res["token_match_vs_file"] = {v: match[v][0] for v in CRP_VARS}
    for tag, n in subsets:
        print(f"\n  rel L1 [%] at t={T}, {tag}")
        print(f"  {'':52s}" + "".join(f"{v:>8s}" for v in CRP_VARS) + f"{'pooled':>9s}")
        for k, lab in labels.items():
            row = [100 * np.mean(per[k][v][:n]) for v in CRP_VARS]
            print(f"  {lab:52s}" + "".join(f"{x:8.3f}" for x in row) + f"{np.mean(row):9.3f}")
    print("  encode(truth) tokens == token-file tokens (both morph & amp): " +
          ", ".join(f"{v} {100 * match[v][0]:.2f}%" for v in CRP_VARS))

    # ---- (2) per-timestep breakdown on held-out TEST members ---------------------------
    if args.n_test <= 0:
        src.close()
        tok.close()
        return res
    test_members =[int(m) for m in np.linspace(test_lo, test_hi - 1, args.n_test).round()]
    n_t = int(src.dimensions["time"].size)
    print(f"\n[riemann] test members {test_members}, all {n_t} timesteps, TOKENIZE stats")
    tab = {k: np.zeros((len(test_members), n_t, len(CRP_VARS))) for k in ("q", "cont", "downstream")}
    for j, v in enumerate(CRP_VARS):
        true = np.stack([np.asarray(src.variables[v][m, :n_t], dtype=np.float32) for m in test_members])
        morph = np.stack([np.asarray(tok.variables[f"{v}_morph"][m, :n_t]) for m in test_members]).astype(np.int64) - offset
        amp = np.stack([np.asarray(tok.variables[f"{v}_amp"][m, :n_t]) for m in test_members]).astype(np.int64)
        flat = true.reshape(-1, GRID, GRID)
        xn = normalise(flat, CRP_STATS_TOKENIZE[v])
        rq = denormalise(reconstruct2d(handle, xn, True), CRP_STATS_TOKENIZE[v]).reshape(true.shape)
        rc = denormalise(reconstruct2d(handle, xn, False), CRP_STATS_TOKENIZE[v]).reshape(true.shape)
        rd = denormalise(decode_tokens2d(handle, morph.reshape(-1, 32, 32), amp.reshape(-1, 32, 32)),
                         CRP_STATS_DENORM[v]).reshape(true.shape)
        for a in range(len(test_members)):
            for t in range(n_t):
                tab["q"][a, t, j] = rel_l1(rq[a, t], true[a, t])
                tab["cont"][a, t, j] = rel_l1(rc[a, t], true[a, t])
                tab["downstream"][a, t, j] = rel_l1(rd[a, t], true[a, t])
    print(f"  rel L1 [%], mean over the {len(test_members)} test members")
    print(f"  {'t':>3s}" + "".join(f"{v:>8s}" for v in CRP_VARS) + f"{'pooled':>9s}{'cont':>9s}{'dnstrm':>9s}")
    for t in range(n_t):
        q = 100 * tab["q"][:, t].mean(0)
        print(f"  {t:3d}" + "".join(f"{x:8.3f}" for x in q) + f"{q.mean():9.3f}"
              f"{100 * tab['cont'][:, t].mean():9.3f}{100 * tab['downstream'][:, t].mean():9.3f}")
    q = 100 * tab["q"].mean((0, 1))
    print(f"  all" + "".join(f"{x:8.3f}" for x in q) + f"{q.mean():9.3f}"
          f"{100 * tab['cont'].mean():9.3f}{100 * tab['downstream'].mean():9.3f}")
    print("  (cont = quantizer rounding bypassed; dnstrm = stored tokens decoded with DENORM stats)")
    print(f"\n  per test member, pooled over vars and time [%]:")
    for a, m in enumerate(test_members):
        print(f"    member {m}: quantized {100 * tab['q'][a].mean():.3f}  "
              f"per-var " + " ".join(f"{v}={100 * tab['q'][a, :, j].mean():.3f}" for j, v in enumerate(CRP_VARS)))
    res["test_members"] = test_members
    res["test_per_timestep_quantized"] = {v: (100 * tab["q"][:, :, j].mean(0)).tolist() for j, v in enumerate(CRP_VARS)}
    res["test_per_timestep_cont_pooled"] = (100 * tab["cont"].mean((0, 2))).tolist()
    res["test_per_timestep_downstream_pooled"] = (100 * tab["downstream"].mean((0, 2))).tolist()
    res["test_per_member_var_time_quantized"] = tab["q"].tolist()
    src.close()
    tok.close()
    return res


# --------------------------------------------------------------------------------------
# Point-cloud baseline
# --------------------------------------------------------------------------------------
class ConeReader:
    """Minimal reader for one (sample, step) of the time-dependent VTKHDF UnstructuredGrid.

    Layout: all steps of all samples are concatenated; sample s owns global steps
    SampleOffsets[s]:SampleOffsets[s+1]; global step g has NumberOfPoints[g] points starting
    at Steps/PointOffsets[g] (Points) and Steps/PointDataOffsets/<var>[g] (PointData).
    Points are the nodes of degree-4 Lagrange quads (VTK type 70), stored per element, so
    shared nodes appear several times (with possibly different DG values).
    """
    VARS = ("rho", "v1", "v2", "p")

    def __init__(self, path=CONE_PATH):
        import h5py
        self.f = h5py.File(str(path), "r")
        V = self.f["VTKHDF"]
        self.V, self.S = V, V["Steps"]
        self.sample_offsets = self.f["SampleOffsets"][:]
        self.point_offsets = self.S["PointOffsets"][:]
        self.n_points = V["NumberOfPoints"][:]
        self.pd_offsets = {k: self.S["PointDataOffsets"][k][:] for k in self.VARS}
        self.times = self.S["Values"][:]
        self.mach, self.aoa = self.f["Mach"][:], self.f["AoA"][:]

    @property
    def n_samples(self):
        return len(self.sample_offsets) - 1

    def n_steps(self, s):
        return int(self.sample_offsets[s + 1] - self.sample_offsets[s])

    def read(self, s, t):
        """-> points (N, 2) float64, values (N, 4) float64 in VARS order."""
        if t < 0:
            t += self.n_steps(s)
        g = int(self.sample_offsets[s] + t)
        n, a = int(self.n_points[g]), int(self.point_offsets[g])
        pts = self.V["Points"][a:a + n, :2]
        vals = np.stack([self.V["PointData"][k][int(self.pd_offsets[k][g]):int(self.pd_offsets[k][g]) + n]
                         for k in self.VARS], axis=1)
        return pts, vals


def _scatter_to_grid(points, values, grid=GRID):
    """Linear barycentric interpolation (scipy griddata 'linear') with nearest fill.

    Exact duplicate points are merged first (values averaged): Qhull keeps only one of a
    set of coincident points, which would otherwise pick an arbitrary DG copy.
    Returns xs, ys, G with G[i, j] = f(xs[i], ys[j]) of shape (grid, grid, C).
    """
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.spatial import Delaunay
    uniq, inv = np.unique(points, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    uval = np.stack([np.bincount(inv, weights=values[:, c], minlength=len(uniq)) / cnt
                     for c in range(values.shape[1])], axis=1)
    lo, hi = points.min(0), points.max(0)
    xs, ys = np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    q = np.stack([X.ravel(), Y.ravel()], 1)
    tri = Delaunay(uniq)
    G = LinearNDInterpolator(tri, uval)(q)
    bad = ~np.isfinite(G).all(1)
    if bad.any():
        G[bad] = NearestNDInterpolator(uniq, uval)(q[bad])
    return xs, ys, G.reshape(grid, grid, -1), int(bad.sum())


def _grid_to_points(xs, ys, G, points):
    from scipy.interpolate import RegularGridInterpolator
    out = np.empty((len(points), G.shape[-1]))
    for c in range(G.shape[-1]):
        rgi = RegularGridInterpolator((xs, ys), G[..., c], method="linear", bounds_error=False, fill_value=None)
        out[:, c] = rgi(points)
    return out


def _pointcloud_round_trips(points, values, handle, stats, modes=(True,)):
    """One shared grid, several tokenizer passes. `modes` entries are either a bool
    (quantized, using `stats`) or a (quantized, (mean, std)) pair overriding the stats.
    -> (list of recon (N, C), aux dict)."""
    points = np.asarray(points, dtype=np.float64)[:, :2]
    vals = np.asarray(values, dtype=np.float64)
    C = vals.shape[1]
    xs, ys, G, n_fill = _scatter_to_grid(points, vals)
    recs = []
    for mode in modes:
        quantized, st = (mode, stats) if isinstance(mode, (bool, np.bool_)) else mode
        mean = np.broadcast_to(np.asarray(st[0], dtype=np.float64), (C,))
        std = np.broadcast_to(np.asarray(st[1], dtype=np.float64), (C,))
        Gn = np.moveaxis((G - mean) / (std + NORM_EPS), -1, 0).astype(np.float32)
        R = reconstruct2d(handle, Gn, quantized=quantized)
        R = np.moveaxis(np.asarray(R, dtype=np.float64), 0, -1) * std + mean
        recs.append(_grid_to_points(xs, ys, R, points))
    aux = {"grid": G, "xs": xs, "ys": ys, "n_nearest_fill": n_fill,
           "interp_only": _grid_to_points(xs, ys, G, points)}
    return recs, aux


def pointcloud_baseline(points, values, handle, stats, quantized=True, return_aux=False):
    """Interpolate -> tokenize -> interpolate back.

    points (N, 2) or (N, 3) (only x, y used); values (N,) or (N, C) physical; stats =
    (mean, std) scalars or length-C sequences (per column of `values`). Returns the
    reconstruction at `points`, same shape as `values`, physical units. With
    return_aux=True also returns a dict with the interpolation-only reconstruction
    (same round trip, tokenizer removed), the input grid and its axes.
    """
    values = np.asarray(values, dtype=np.float64)
    squeeze = values.ndim == 1
    (rec,), aux = _pointcloud_round_trips(points, values[:, None] if squeeze else values,
                                          handle, stats, modes=(bool(quantized),))
    if squeeze:
        rec, aux["interp_only"] = rec[:, 0], aux["interp_only"][:, 0]
    return (rec, aux) if return_aux else rec


CONE_N_TRAIN, CONE_N_VAL = 100, 16     # contiguous sample split used by ariadne's ConeSource


def _cone_split_items(rd, samples):
    """(sample, step) pairs of `samples`, steps >= 1 (step 0 is the uniform free stream)."""
    return [(int(s), k) for s in samples for k in range(1, rd.n_steps(int(s)))]


def cone_field_stats(rd, n_items=8):
    """{field: (mean, std)} point-weighted over `n_items` evenly spaced TRAIN items, the
    recipe of ariadne.dataloader.pointcloud_patches.field_stats (not imported: that
    module's API is still changing)."""
    items = _cone_split_items(rd, range(CONE_N_TRAIN))
    pick = sorted(set(np.linspace(0, len(items) - 1, min(n_items, len(items))).round().astype(int)))
    acc = np.concatenate([rd.read(*items[i])[1] for i in pick], 0)
    return {f: (float(acc[:, c].mean()), float(acc[:, c].std())) for c, f in enumerate(rd.VARS)}, \
        [items[i] for i in pick]


def _cone_loader(args):
    """-> (description, fields, stats, items, load). Raw per-element nodes (duplicates
    kept, i.e. literally the file's points), TEST samples of the contiguous 100/16/16
    split, dataset stats from the train split."""
    rd = ConeReader(args.cone_path)
    stats, stat_items = cone_field_stats(rd, args.n_stat_items)
    test = np.arange(CONE_N_TRAIN + CONE_N_VAL, rd.n_samples)
    chosen = args.eval_samples or [int(test[int(round(k))]) for k in
                                   np.linspace(0, len(test) - 1, args.n_cone_samples)]
    items = []
    for s in chosen:
        for t in args.eval_steps:
            tt = t if t >= 0 else rd.n_steps(s) + t
            if 0 <= tt < rd.n_steps(s):
                items.append((int(s), tt))

    def load(item):
        s, tt = item
        pts, vals = rd.read(s, tt)
        return pts, vals, dict(sample=s, step=tt, time=float(rd.times[rd.sample_offsets[s] + tt]),
                               mach=float(rd.mach[s]), aoa=float(rd.aoa[s]), n_raw=len(pts))
    how = (f"raw per-element nodes of test samples {chosen}; dataset stats from {len(stat_items)} "
           f"evenly spaced train items {stat_items}")
    return how, rd.VARS, stats, items, load


def eval_cone(handle, args):
    t0 = time.time()
    how, V, stats, items, load = _cone_loader(args)
    mean = np.array([stats[f][0] for f in V])
    std = np.array([stats[f][1] for f in V])
    print(f"\n[cone] {args.cone_path}\n  points: {how}; crop={args.crop}")
    print("  normalisation (mean/std): " + ", ".join(f"{f} {m:.4f}/{s_:.4f}" for f, m, s_ in zip(V, mean, std))
          + f"  ({time.time() - t0:.0f}s)")
    res = {"points": how, "stats": {f: stats[f] for f in V}, "crop": args.crop, "items": []}
    bits_per_field = 32 * 32 * (np.log2(8640) + np.log2(1024))

    hdr = "".join(f"{v:>8s}" for v in V) + f"{'pooled':>9s}"
    print(f"\n  rel L1 [%] on the item's points (physical units)")
    print(f"  {'item':36s}{'method':13s}" + hdr)
    agg = {k: [] for k in ("tok_q", "tok_cont", "tok_q_item", "tok_cont_item", "interp_only")}
    for item in items:
        t1 = time.time()
        pts, vals, d = load(item)
        pts = np.asarray(pts, dtype=np.float64)
        vals = np.asarray(vals, dtype=np.float64)
        if args.crop is not None:
            k = (np.abs(pts) <= args.crop).all(1)
            pts, vals = pts[k], vals[k]
        item_stats = (vals.mean(0), np.maximum(vals.std(0), 1e-8))
        (rq, rc, rqi, rci), aux = _pointcloud_round_trips(
            pts, vals, handle, (mean, std), modes=(True, False, (True, item_stats), (False, item_stats)))
        rows = {"tok_q": rq, "tok_cont": rc, "tok_q_item": rqi, "tok_cont_item": rci,
                "interp_only": aux["interp_only"]}
        d |= {"n_points": int(len(pts)), "n_nearest_fill": aux["n_nearest_fill"],
              "bits_per_point_per_field": float(bits_per_field / len(pts))}
        tag = f"s{d['sample']:03d} t{d['step']:02d} M{d['mach']:.2f} a{d['aoa']:.0f} N{len(pts)}"
        for k, r in rows.items():
            e = [rel_l1(r[:, c], vals[:, c]) for c in range(len(V))]
            d[k] = {v: 100 * x for v, x in zip(V, e)} | {"pooled": 100 * float(np.mean(e))}
            agg[k].append(e)
            print(f"  {tag if k == 'tok_q' else '':36s}{k:13s}" + "".join(f"{100 * x:8.3f}" for x in e)
                  + f"{100 * np.mean(e):9.3f}", flush=True)
        d["seconds"] = time.time() - t1
        res["items"].append(d)
    print(f"  MEAN over {len(items)} items")
    res["mean"] = {}
    for k, lst in agg.items():
        e = np.mean(np.asarray(lst), 0)
        res["mean"][k] = {v: 100 * float(x) for v, x in zip(V, e)} | {"pooled": 100 * float(e.mean())}
        print(f"  {'':36s}{k:13s}" + "".join(f"{100 * x:8.3f}" for x in e) + f"{100 * e.mean():9.3f}")
    print("  tok_q = quantized tokenizer round trip; tok_cont = rounding bypassed; both z-scored with the\n"
          "  dataset (train-split) stats. *_item = z-scored with the item's own per-field mean/std instead\n"
          "  (2 extra floats per field). interp_only = points->grid->points with no tokenizer (the\n"
          "  interpolation floor).")
    npts = np.mean([it["n_points"] for it in res["items"]])
    print(f"  budget: 32x32 token sites x {bits_per_field / 1024:.2f} bits = {bits_per_field:.0f} bits per field"
          f" = {bits_per_field / npts:.3f} bits/point at the mean N={npts:.0f}")
    return res


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=("riemann", "cone"), required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="directory for results.json")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--tf32", action="store_true",
                    help="enable TF32 matmul+cudnn (downstream train.py does; default: torch defaults)")
    # riemann
    ap.add_argument("--time-index", type=int, default=14)
    ap.add_argument("--n-val", type=int, default=120, help="val members, starting at the split start")
    ap.add_argument("--report-subsets", type=int, nargs="+", default=[8, 16],
                    help="also report the first N val members (downstream validate() subsets)")
    ap.add_argument("--n-test", type=int, default=4, help="test members for the per-timestep table")
    # cone
    ap.add_argument("--cone-path", default=str(CONE_PATH))
    ap.add_argument("--eval-samples", type=int, nargs="+", default=None,
                    help="cone sample ids (default: --n-cone-samples evenly spaced TEST samples)")
    ap.add_argument("--n-cone-samples", type=int, default=5)
    ap.add_argument("--eval-steps", type=int, nargs="+", default=[10, 20, -1])
    ap.add_argument("--n-stat-items", type=int, default=8,
                    help="evenly spaced train (sample, step) items for the dataset field stats")
    ap.add_argument("--crop", type=float, default=None,
                    help="keep only points with |x|,|y| <= CROP (grid then spans the crop)")
    args = ap.parse_args()

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    handle = load_phaedra2d(args.device, use_ema=not args.no_ema)
    print(f"[load] Phaedra_AE_FSQ_4x4 on {handle.device} in {time.time() - t0:.0f}s: {handle.load_info}")
    m = handle.model
    print(f"[load] morph FSQ levels {m.quantizer._levels.tolist()} scale {m.quantizer.scale} "
          f"proj {m.quantizer.has_projections}; amp FSQ levels {m.approximate_continuous._levels.tolist()} "
          f"scale {m.approximate_continuous.scale} proj {m.approximate_continuous.has_projections}")
    res = eval_riemann(handle, args) if args.dataset == "riemann" else eval_cone(handle, args)
    res["load_info"] = handle.load_info
    res["args"] = vars(args)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"\nwrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
