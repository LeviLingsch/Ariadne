#!/usr/bin/env python
"""Independent check (CPU) that the 3D context-decoder training / validation streams (region_streams_3d.Grid3DRegionStream,
scripts/train_context_decoder.py --source shear | tg) never draw the members the 3D eval scores
(scripts/eval_context_decoder_3d.py: shear = the 8 first test members of data_3d_ieu_shear.yaml's random split,
tg = 9820-9827 of data_3d_taylorgreen.yaml's contiguous split).

  1. Each split is re-derived from the YAML with a separate implementation written here (numpy default_rng(seed)
     permutation: test = first round(test_frac N), val = next round(val_frac N), train = rest; contiguous: train =
     first n_train, the rest halved into val / test) and compared with Grid3DData.members (the code the streams and
     the eval use); pairwise disjointness and coverage of all members.
  2. The eval's member list (data.members['test'][:8]) == the lists quoted with the results.
  3. The ACTUAL sampling code: Grid3DRegionStream.__iter__ with the runs' arguments (train and val split, every
     DataLoader worker seed the trainer uses), h5 reads replaced by a recorder (zeros; window assembly stubbed, it
     consumes no randomness), many reads: every member drawn is in the train (val) split, none is a test member.
  4. Provenance of the weights being continued: the ft checkpoints' recorded data config / stream args, and the
     patch tokenizers' training data config, give the same split (so neither ever trained on the eval members).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import ariadne.dataloader.region_streams_3d as RS3   # noqa: E402

AE = "/path/to/home/ariadne/AE"
EVAL_MEMBERS = {"shear": [3577, 8925, 1634, 485, 4753, 726, 9505, 3650], "tg": list(range(9820, 9828))}
FT = {"shear": f"{AE}/CtxDec_shear_p2_ov10_ftenc", "tg": f"{AE}/CtxDec_tg_p2_ov10_ftenc"}
TOK = {"shear": f"{AE}/PatchTok_shear_p2_learned/ckpt.pt", "tg": f"{AE}/PatchTok_tg_p2_learned/ckpt.pt"}
RUN = {"shear": dict(crop=20, rim=3, batch=2), "tg": dict(crop=16, rim=2, batch=2)}


def independent_split(cfg, n):
    """Written from the YAML semantics, not by calling dataloader._split_members*."""
    if str(cfg.get("split_mode", "random")).lower() == "contiguous":
        nt = min(int(cfg["n_train_members"]), n)
        rest = list(range(nt, n))
        h = len(rest) // 2
        return set(range(nt)), set(rest[:h]), set(rest[h:])
    perm = np.random.default_rng(int(cfg.get("seed", 0))).permutation(n)
    nte, nva = int(round(float(cfg["test_frac"]) * n)), int(round(float(cfg["val_frac"]) * n))
    return set(perm[nte + nva:].tolist()), set(perm[nte:nte + nva].tolist()), set(perm[:nte].tolist())


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def draws(src, split, crop, rim, batch, n_reads, n_workers, seed):
    """Members / times the real __iter__ reads, for every worker seed (seed + wid * 7919, region_patches._worker_rng)."""
    st = RS3.Grid3DRegionStream(src, split=split, batch=batch, crop=crop, rim=rim, overlap=1.0, check=False,
                                vols_per_read=8, batches_per_read=16, seed=seed)
    got = []
    shape = (len(st.data.fields),) + st.data.shape

    def rec(h, m, t, fields=None):
        got.append((int(m), int(t)))
        return np.zeros(shape, np.float32)
    st.data.read = rec
    st.window = lambda vol, o: None                      # no randomness consumed (o is drawn in __iter__)
    orig = RS3.collate
    RS3.collate = lambda ws: len(ws)
    try:
        for wid in range(n_workers):
            st.seed = seed + wid * 7919                   # what _worker_rng gives worker wid
            it = iter(st)
            for _ in range(n_reads * st.K):
                next(it)
    finally:
        RS3.collate = orig
    return np.array(got), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads", type=int, default=200, help="volume reads per worker (8 volumes each)")
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args()
    ok = True
    for src in ("shear", "tg"):
        d = RS3.Grid3DData(src)
        cfg = OmegaConf.to_container(OmegaConf.load(d.cfg_path))
        tr, va, te = independent_split(cfg, d.n_members)
        same = (tr == set(d.members["train"].tolist()) and va == set(d.members["val"].tolist())
                and te == set(d.members["test"].tolist()))
        disj = not (tr & va) and not (tr & te) and not (va & te) and len(tr | va | te) == d.n_members
        ev = [int(m) for m in d.members["test"][:8]]
        ev_ok = ev == EVAL_MEMBERS[src]
        print(f"[{src}] {Path(d.cfg_path).name} (md5 {md5(d.cfg_path)[:10]}): {d.n_members} members, split "
              f"{cfg.get('split_mode', 'random')}: train {len(tr)} / val {len(va)} / test {len(te)}; independent "
              f"re-derivation == Grid3DData.members: {same}; disjoint and complete: {disj}")
        print(f"[{src}] eval members (data.members['test'][:8]) {ev} == quoted {EVAL_MEMBERS[src]}: {ev_ok}; in train: "
              f"{sorted(set(ev) & tr)}, in val: {sorted(set(ev) & va)}")
        ok &= same and disj and ev_ok and not (set(ev) & (tr | va))
        r = RUN[src]
        for split, seed in (("train", 0), ("val", 12345)):
            g, st = draws(src, split, r["crop"], r["rim"], r["batch"], a.reads if split == "train" else 20,
                          a.workers if split == "train" else 1, seed)
            mem = set(g[:, 0].tolist())
            allowed = tr if split == "train" else va
            bad_test, bad_split = sorted(mem & te), sorted(mem - allowed)
            print(f"[{src}] {split} stream (crop {r['crop']}, rim {r['rim']}, batch {r['batch']}, seed {seed}, "
                  f"{a.workers if split == 'train' else 1} worker seed(s)): {len(g):,} volume reads, {len(mem):,} distinct "
                  f"members ({100 * len(mem) / len(allowed):.1f}% of the {split} split), times {sorted(set(g[:, 1].tolist()))[:3]}.."
                  f"{max(g[:, 1])}; members outside the {split} split: {len(bad_split)}; test members drawn: {len(bad_test)}; "
                  f"eval members drawn: {sorted(mem & set(EVAL_MEMBERS[src]))}")
            ok &= not bad_test and not bad_split and np.array_equal(st.members, d.members[split])
        # provenance of the weights that get continued
        cj = json.loads(Path(FT[src], "config.json").read_text())
        g3 = cj["args"].get("grid3d") or {}
        ftc = g3.get("data_config")
        same_cfg = ftc is not None and Path(ftc).exists() and md5(ftc) == md5(d.cfg_path)
        print(f"[{src}] ft checkpoint {FT[src]}: source {cj['args']['source']}, data config {ftc} (identical to the live "
              f"one: {same_cfg}), train stream split 'train' by construction (make_stream(args, 'train', ...))")
        import torch
        tc = torch.load(TOK[src], map_location="cpu", weights_only=False)["config"]
        tdc = tc.get("data_config")
        cand = [Path(tdc), _ROOT / "ariadne" / "configs" / Path(tdc).name] if tdc else []
        tpath = next((p for p in cand if p.exists()), None)
        if tpath is not None:
            tcfg = OmegaConf.to_container(OmegaConf.load(tpath))
            ttr, tva, tte = independent_split(tcfg, d.n_members)
            t_ok = tte == te and not (set(EVAL_MEMBERS[src]) & ttr)
        else:
            t_ok = False
        print(f"[{src}] tokenizer {TOK[src]}: data config {tdc} -> {tpath}; its split's test set == the eval's test set "
              f"and no eval member in its train split: {t_ok}")
        ok &= same_cfg and t_ok
    print(f"[verify split] {'PASSED' if ok else 'FAILED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
