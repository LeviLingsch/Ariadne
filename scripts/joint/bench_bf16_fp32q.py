#!/usr/bin/env python
"""Re-time the tokenizers with the bf16 + FP32 QUANTIZER policy (ariadne/model/mixed_precision.py): a thin wrapper
around scripts/joint/bench_tokenizer_speed.py (same runners, timing, batches, agreement bookkeeping).

Precisions (--precs):
  fp32       torch defaults, no autocast (as the benchmark)
  tf32       + TF32 matmuls (as the benchmark)
  bf16       autocast bfloat16 WITH the fp32 islands of mixed_precision (GNN: encoder head + FSQs, stat heads, PoU blend;
             conv: quant_conv + both FSQs through the runtime wrapper conv_fp32_quantizer) -- the new default
  bf16plain  autocast bfloat16 with the islands OFF: the benchmark's original "bf16" (its tokens / timings)

Differences to the benchmark run: its runtime monkey-patches of the two index_add_ reductions are NOT installed (the
model code now accumulates in fp32 itself; bf16plain therefore equals the benchmark's patched bf16 op for op), and the
conv runners' encode is wrapped in conv_fp32_quantizer (inert outside autocast and in bf16plain).

  python scripts/joint/bench_bf16_fp32q.py --cases riemann shear cone16 --precs fp32 bf16 bf16plain \\
      --out renders/bf16_fp32q/speed --tag retime --no-parts --no-profile
  python scripts/joint/bench_bf16_fp32q.py --report renders/bf16_fp32q/speed/raw_retime.json
"""
from __future__ import annotations

import importlib.util as _I
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ariadne.model.mixed_precision import conv_fp32_quantizer, fp32_islands   # noqa: E402

PRECS = ["fp32", "tf32", "bf16", "bf16plain"]


def load_bench():
    sp = _I.spec_from_file_location("bench_tokenizer_speed", Path(__file__).with_name("bench_tokenizer_speed.py"))
    bench = _I.module_from_spec(sp)
    sys.modules["bench_tokenizer_speed"] = bench
    sp.loader.exec_module(bench)
    orig_prec, orig_conv_enc = bench.prec_ctx, bench.ConvRunner.encode

    def prec_ctx(prec):
        if prec == "bf16plain":
            st = orig_prec("bf16")
            st.enter_context(fp32_islands(False))
            return st
        return orig_prec(prec)

    def conv_encode(self, inp):
        with conv_fp32_quantizer(self.model):
            return orig_conv_enc(self, inp)

    bench.prec_ctx = prec_ctx
    bench.ConvRunner.encode = conv_encode
    bench.install_patches = bench.uninstall_patches = lambda: None     # the model code accumulates in fp32 now
    return bench


def report(path):
    j = json.loads(Path(path).read_text())
    recs = [r for r in j["records"] if not r.get("error")]
    runners = list(dict.fromkeys(r["runner"] for r in recs))
    lines = [f"env {json.dumps(j.get('env'))}",
             "enc/dec ms at B=1 (median, synchronised) | best throughput fields/s over the batch sweep | relL1 of the "
             "B=1 field | tokens identical to fp32 at B=1 (morph/amp)"]
    for run in runners:
        lines.append(f"\n{run}")
        for prec in PRECS:
            rs = [r for r in recs if r["runner"] == run and r["prec"] == prec]
            if not rs:
                continue
            b1 = next((r for r in rs if r["B"] == 1), rs[0])
            be = max(rs, key=lambda r: r["enc_samples_per_s"])
            bd = max(rs, key=lambda r: r["dec_samples_per_s"])
            ag = (f"{100 * b1['tok_agree_both']:.2f}% ({100 * b1['tok_agree_morph']:.1f}/{100 * b1['tok_agree_amp']:.1f})"
                  if "tok_agree_both" in b1 else "ref")
            lines.append(f"  {prec:9s} enc {1e3 * b1['enc_s']:8.2f} ms  dec {1e3 * b1['dec_s']:8.2f} ms | enc "
                         f"{be['enc_samples_per_s']:8.1f}/s @B{be['B']:<4d} dec {bd['dec_samples_per_s']:8.1f}/s @B{bd['B']:<4d}| "
                         f"relL1 {b1['relL1_pct']:.3f}% | tok=fp32 {ag}")
        big = {}
        for prec in PRECS:
            for r in recs:
                if r["runner"] == run and r["prec"] == prec:
                    big.setdefault(r["B"], {})[prec] = r
        Bs = [B for B, d in big.items() if all(p in d for p in ("fp32", "bf16", "bf16plain"))]
        if Bs:
            B = max(Bs)
            d = big[B]
            lines.append(f"  at B={B}: relL1 fp32 {d['fp32']['relL1_pct']:.3f} / bf16+fp32q {d['bf16']['relL1_pct']:.3f} / "
                         f"bf16 plain {d['bf16plain']['relL1_pct']:.3f}; tokens = fp32: bf16+fp32q "
                         f"{100 * d['bf16'].get('tok_agree_both', float('nan')):.2f}% (morph "
                         f"{100 * d['bf16'].get('tok_agree_morph', float('nan')):.1f} / amp "
                         f"{100 * d['bf16'].get('tok_agree_amp', float('nan')):.1f}), plain "
                         f"{100 * d['bf16plain'].get('tok_agree_both', float('nan')):.2f}% (morph "
                         f"{100 * d['bf16plain'].get('tok_agree_morph', float('nan')):.1f} / amp "
                         f"{100 * d['bf16plain'].get('tok_agree_amp', float('nan')):.1f}); enc speed-up vs fp32 "
                         f"{d['fp32']['enc_s'] / d['bf16']['enc_s']:.2f}x (plain {d['fp32']['enc_s'] / d['bf16plain']['enc_s']:.2f}x), "
                         f"dec {d['fp32']['dec_s'] / d['bf16']['dec_s']:.2f}x (plain {d['fp32']['dec_s'] / d['bf16plain']['dec_s']:.2f}x)")
    txt = "\n".join(lines)
    print(txt)
    Path(path).with_name(Path(path).stem.replace("raw_", "table_") + ".txt").write_text(txt + "\n")


def main():
    if "--report" in sys.argv:
        report(sys.argv[sys.argv.index("--report") + 1])
        return
    load_bench().main()          # the benchmark's own CLI (--precs takes free strings, so bf16plain passes through)


if __name__ == "__main__":
    main()
