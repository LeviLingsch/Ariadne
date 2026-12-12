"""Settle the A/C/D ranking on the test set, and measure whether the entropy
regularizer actually lifted codebook efficiency above the 48.7% baseline."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from accelerate import Accelerator
from ariadne.dataloader.dataloader import CEU3DPerFieldDataset, _split_members
from ariadne.systems import SYSTEM_REGISTRY
from ariadne.utils.normalization import denormalize_tensor
from ariadne.utils.error_metrics import rel_l1_error_tensor, rel_l2_error_tensor

STORE = "/path/to/home/ariadne/AE"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 900
acc = Accelerator(); dev = acc.device
data_cfg = OmegaConf.load("ariadne/configs/data_3d_ieu_shear.yaml")
fields = list(data_cfg.fields)
means = {k: float(v) for k, v in dict(data_cfg.means).items()}
stds  = {k: float(v) for k, v in dict(data_cfg.stds).items()}

import h5py
with h5py.File(str(data_cfg.path), "r", swmr=True) as f:
    n_mem, n_t = f[fields[0]].shape[0], f[fields[0]].shape[1]
_, _, test_m = _split_members(n_mem, float(data_cfg.val_frac), float(data_cfg.test_frac), int(data_cfg.seed))
ds = CEU3DPerFieldDataset(path=str(data_cfg.path), member_indices=test_m, time_indices=range(n_t),
                          fields=fields, means=means, stds=stds, max_samples=N, seed=7)
loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
print(f"test samples: {len(ds)}\n")

out = {}
for arm in ("A", "C", "D"):
    cfg = OmegaConf.load(f"ariadne/configs/model_ae_phaedra_3d_16cubed_{arm}.yaml")
    task = SYSTEM_REGISTRY[cfg.system_class](cfg); task.prepare_model(acc)
    ck = Path(f"{STORE}/Phaedra_16cubed_{arm}/checkpoints/ariadne_16cubed_{arm}_79750")
    st = torch.load(ck / "pytorch_model.bin", map_location=dev)
    acc.unwrap_model(task.model).load_state_dict({k.removeprefix("module."): v for k, v in st.items()}, strict=True)
    task.ema.load_state_dict(torch.load(ck / "ema.pt", map_location=dev))
    m = acc.unwrap_model(task.model); m.eval()

    mcb, acb = m.quantizer.codebook_size, m.approximate_continuous.codebook_size
    cm = torch.zeros(mcb, dtype=torch.float64); ca = torch.zeros(acb, dtype=torch.float64)
    l1s, l2s = [], []
    with torch.no_grad(), task.ema.average_parameters():
        for b in loader:
            x = b["field_variables_in"].to(dev); gt = b["field_variables_out"].to(dev)
            mu, sd = b["field_variables_in_mean"].to(dev), b["field_variables_in_std"].to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev.type=="cuda"):
                rec, _, _, toks, _ = m(x)
            rp = denormalize_tensor(rec.float(), mu, sd)
            for i in range(x.shape[0]):
                l1s.append(rel_l1_error_tensor(rp[i:i+1], gt[i:i+1].float()).item())
                l2s.append(rel_l2_error_tensor(rp[i:i+1], gt[i:i+1].float()).item())
            cm += torch.bincount(toks[0].reshape(-1).long().cpu(), minlength=mcb).double()
            ca += torch.bincount(toks[1].reshape(-1).long().cpu(), minlength=acb).double()

    def stats(c, cb):
        p = (c / c.sum()).numpy(); nz = p[p > 0]
        H = float(-(nz * np.log2(nz)).sum()); Hm = float(np.log2(cb))
        return dict(cov=float((c > 0).sum()) / cb * 100, H=H, Hmax=Hm, ppl=2**H, eff=H / Hm * 100)
    sm, sa = stats(cm, mcb), stats(ca, acb)
    out[arm] = dict(rel_l1=float(np.mean(l1s)), rel_l1_se=float(np.std(l1s)/np.sqrt(len(l1s))),
                    rel_l2=float(np.mean(l2s)), morph=sm, amp=sa, n=len(l1s))
    print(f"arm {arm}: rel_l1 = {np.mean(l1s):6.3f} +/- {np.std(l1s)/np.sqrt(len(l1s)):.3f} (SE, n={len(l1s)})   "
          f"rel_l2 = {np.mean(l2s):6.3f}")
    print(f"        morph cb={mcb:5d} cov={sm['cov']:5.1f}% H={sm['H']:5.2f}/{sm['Hmax']:5.2f} bits "
          f"ppl={sm['ppl']:7.1f} EFFICIENCY={sm['eff']:5.1f}%")
    print(f"        amp   cb={acb:5d} cov={sa['cov']:5.1f}% H={sa['H']:5.2f}/{sa['Hmax']:5.2f} bits "
          f"ppl={sa['ppl']:7.1f} EFFICIENCY={sa['eff']:5.1f}%")
    del task, m; torch.cuda.empty_cache()

json.dump(out, open("eval_out/16cubed_arms.json", "w"), indent=2)
print("\nBaseline for comparison: 32^3 model (NO entropy reg) morph efficiency = 48.7%, amp = 68.2%")
