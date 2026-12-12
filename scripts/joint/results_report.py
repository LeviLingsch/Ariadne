#!/usr/bin/env python
"""Reproducible results report for the Phaedra patch-graph tokenizer.

Reads every number from its source file (scripts/joint/results_sources.yaml) and writes

  renders/results_report/results.json    every number with value, display string, units, caveat tags and provenance
                                         (file, key path or regex, file sha256 and mtime), plus tables, figures,
                                         the joint registry, the unified-model section, pending items and checks
  renders/results_report/tables/*.tex    booktabs LaTeX tables (paper-ready; \\usepackage{booktabs})
  renders/results_report/fig/*.png       the chosen figures (copied, downscaled to <= 1800 px wide)
  renders/results_report/index.html      self-contained results page (page content only; images as fig/<name>.png)

The UNIFIED MODEL section is rendered from renders/joint_eval/<dataset>.json when those files exist (format:
scripts/joint/UNIFIED_EVAL_SCHEMA.md) and as a 'pending' skeleton otherwise, so rerunning this script after the
joint evaluation fills it in. The speed section uses renders/speed_benchmark/v2/ only (v1's 3D-conv timings are
wrong) and is 'pending' until v2 exists.

    source setup_env.sh
    python scripts/joint/measure_joint_tokens.py      # tokens / item of the joint datasets (once; ~1-2 min)
    python scripts/joint/results_report.py            # everything else (seconds)

Nothing here trains or evaluates a model; it only reads result files.
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import hashlib
import html
import itertools
import json
import math
import operator
import re
import shutil
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SOURCES = REPO / "scripts/joint/results_sources.yaml"
DEFAULT_OUT = REPO / "renders/results_report"
SCHEMA_ID = "phaedra-joint-eval-v1"


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Source resolution
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
_PH = re.compile(r"\{(\w+)(?:\[(\d+)\])?\}")


def _subst(obj, env_id, env_val):
    """Replace {var} / {var[i]} placeholders. Strings that are exactly one placeholder take the raw value
    (so a key path or an int group can be substituted); otherwise the value is stringified."""
    if isinstance(obj, str):
        m = _PH.fullmatch(obj)
        if m and m.group(1) in env_val:
            v = env_val[m.group(1)]
            return v[int(m.group(2))] if m.group(2) is not None else v

        def rep(mm):
            name, idx = mm.group(1), mm.group(2)
            if name not in env_val:
                return mm.group(0)
            v = env_val[name]
            if idx is not None:
                v = v[int(idx)]
            return str(v)
        return _PH.sub(rep, obj)
    if isinstance(obj, list):
        return [_subst(x, env_id, env_val) for x in obj]
    if isinstance(obj, dict):
        return {k: _subst(v, env_id, env_val) for k, v in obj.items()}
    return obj


def expand_numbers(numbers):
    out = {}
    for nid, spec in numbers.items():
        spec = dict(spec)
        exp = spec.pop("expand", None)
        if not exp:
            out[nid] = spec
            continue
        names = list(exp)
        opts = []
        for n in names:
            items = []
            for it in exp[n]:
                if isinstance(it, list) and len(it) == 2 and isinstance(it[0], str):
                    items.append((it[0], it[1]))
                else:
                    items.append((str(it), it))
            opts.append(items)
        for combo in itertools.product(*opts):
            env_id = {n: c[0] for n, c in zip(names, combo)}
            env_val = {n: c[1] for n, c in zip(names, combo)}
            new_id = _PH.sub(lambda m: env_id.get(m.group(1), m.group(0)), nid)
            if new_id in out:
                raise ValueError(f"duplicate number id after expansion: {new_id}")
            out[new_id] = _subst(spec, env_id, env_val)
    return out


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_FUNCS = {"min": min, "max": max, "abs": abs, "log2": math.log2}


def eval_expr(expr, env):
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
                and not node.keywords and node.args):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression element: {ast.dump(node)}")
    return ev(ast.parse(expr, mode="eval"))


def json_lookup(data, key):
    cur = data
    for k in key:
        if isinstance(k, dict):
            if not isinstance(cur, list):
                raise KeyError(f"selector {k} applied to non-list")
            hit = [e for e in cur if isinstance(e, dict) and all(e.get(a) == b for a, b in k.items())]
            if not hit:
                raise KeyError(f"no list element matches {k}")
            cur = hit[0]
        elif isinstance(k, int) and isinstance(cur, list):
            cur = cur[k]
        else:
            if not isinstance(cur, dict) or str(k) not in cur:
                raise KeyError(f"missing key {k!r}")
            cur = cur[str(k)]
    return cur


class Resolver:
    def __init__(self, cfg):
        self.cfg = cfg
        self.roots = {k: Path(v) for k, v in cfg["roots"].items()}
        self.specs = expand_numbers(cfg["numbers"])
        self.records = {}
        self._json, self._text, self._hash = {}, {}, {}
        self.files = {}

    def path(self, p):
        p = str(p)
        if p.startswith("${scratch}"):
            return self.roots["scratch"] / p[len("${scratch}"):].lstrip("/")
        if p.startswith("/"):
            return Path(p)
        return self.roots["repo"] / p

    def file_info(self, path):
        path = Path(path)
        k = str(path)
        if k not in self._hash:
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            st = path.stat()
            self._hash[k] = dict(path=self.rel(path), sha256=h[:16], bytes=st.st_size,
                                 mtime=_dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"))
            self.files[k] = self._hash[k]
        return self._hash[k]

    def rel(self, path):
        path = Path(path)
        for name in ("repo", "scratch"):
            try:
                r = path.relative_to(self.roots[name])
                return str(r) if name == "repo" else "${scratch}/" + str(r)
            except ValueError:
                pass
        return str(path)

    def load_json(self, path):
        k = str(path)
        if k not in self._json:
            self._json[k] = json.loads(Path(path).read_text())
        return self._json[k]

    def load_text(self, path):
        k = str(path)
        if k not in self._text:
            self._text[k] = Path(path).read_text(errors="replace")
        return self._text[k]

    def get(self, nid):
        if nid in self.records:
            return self.records[nid]
        if nid not in self.specs:
            raise KeyError(f"unknown number id {nid!r}")
        spec = self.specs[nid]
        rec = dict(id=nid, desc=spec.get("desc", ""), units=spec.get("units", ""), tags=list(spec.get("tags", [])),
                   fmt=spec.get("fmt", ".2f"), value=None, display=None, status="ok", source={})
        self.records[nid] = rec  # guard against cycles
        try:
            if "json" in spec:
                p = self.path(spec["json"])
                rec["source"] = dict(kind="json", key=spec["key"], **self.file_info(p))
                rec["value"] = json_lookup(self.load_json(p), spec["key"])
            elif "log" in spec:
                p = self.path(spec["log"])
                rec["source"] = dict(kind="log", regex=spec["regex"], group=int(spec.get("group", 1)), **self.file_info(p))
                m = re.search(spec["regex"], self.load_text(p), re.MULTILINE)
                if not m:
                    raise KeyError("regex did not match")
                s = m.group(int(spec.get("group", 1)))
                s2 = s.replace(",", "")
                rec["value"] = float(s2) if re.fullmatch(r"-?[0-9.]+(e-?\d+)?", s2) else s
                rec["source"]["matched"] = m.group(0)[:300]
            elif "expr" in spec:
                env, deps = {}, {}
                for name, dep in spec["from"].items():
                    d = self.get(dep)
                    if d["status"] != "ok":
                        raise KeyError(f"input {dep} is {d['status']}")
                    env[name] = d["value"]
                    deps[name] = dep
                rec["source"] = dict(kind="expr", expr=spec["expr"], inputs=deps)
                rec["value"] = eval_expr(spec["expr"], env)
            else:
                raise ValueError("entry has no json / log / expr")
            if isinstance(rec["value"], int) and not isinstance(rec["value"], bool) and rec["fmt"] == ".2f":
                rec["fmt"] = ","
        except FileNotFoundError as e:
            rec["status"] = "pending" if spec.get("optional") else "missing"
            rec["error"] = f"file not found: {e.filename}"
        except Exception as e:  # noqa: BLE001 - every failure is reported on the page
            rec["status"] = "missing"
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["display"] = fmt_value(rec["value"], rec["fmt"]) if rec["status"] == "ok" else None
        return rec

    def resolve_all(self):
        for nid in self.specs:
            self.get(nid)
        return self.records

    def add(self, nid, spec):
        """Register a number found at run time (registry, unified eval, speed v2) with the same provenance
        machinery as the YAML entries, and resolve it."""
        self.specs[nid] = spec
        self.records.pop(nid, None)
        return self.get(nid)


_FIXED = re.compile(r"^(,?)\.(\d+)f$")


def round_half_up(v, nd):
    """Round like a person reading the printed number (10.635 -> 10.64), not like binary float rounding."""
    q = Decimal(1).scaleb(-nd)
    return Decimal(repr(float(v))).quantize(q, rounding=ROUND_HALF_UP)


def fmt_value(v, fmt):
    if v is None:
        return None
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    if isinstance(v, str) or fmt == "s":
        return str(v)
    if isinstance(v, bool):
        return str(v)
    m = _FIXED.match(fmt)
    if m:
        d = round_half_up(v, int(m.group(2)))
        return format(d, f"{m.group(1)}.{m.group(2)}f")
    if fmt == "," and isinstance(v, float) and v.is_integer():
        v = int(v)
    try:
        return format(v, fmt)
    except (ValueError, TypeError):
        return str(v)


def run_checks(res, checks):
    out = []
    for nid, exp in (checks or {}).items():
        try:
            rec = res.get(nid)
        except KeyError:
            out.append(dict(id=nid, expected=exp, got=None, ok=False, note="unknown id"))
            continue
        if rec["status"] != "ok":
            out.append(dict(id=nid, expected=exp, got=None, ok=False, note=rec.get("error", rec["status"])))
            continue
        v = rec["value"]
        nd = 2
        m = re.search(r"\.(\d+)f", rec["fmt"])
        if m:
            nd = int(m.group(1))
        r = float(round_half_up(v, nd))
        if isinstance(exp, list):
            ok = exp[0] - 1e-9 <= r <= exp[1] + 1e-9
        else:
            ok = format(r, f".{nd}f") == format(float(exp), f".{nd}f")
        out.append(dict(id=nid, expected=exp, got=r, ok=bool(ok)))
    return out


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Table model: rendered to HTML and LaTeX from the same spec
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
class Ref:
    def __init__(self, nid, best=False, pre="", post="", sub=None, sub_html=None):
        """sub: plain text under the value (HTML-escaped; used for LaTeX). sub_html: the same with source spans."""
        self.nid, self.best, self.pre, self.post, self.sub, self.sub_html = nid, best, pre, post, sub, sub_html


class Txt:
    def __init__(self, text, sub=None, pill=None, html_text=None, tex=None, sub_html=None):
        self.text, self.sub, self.pill, self.html_text, self.tex, self.sub_html = text, sub, pill, html_text, tex, sub_html


class Group:
    def __init__(self, text, html_text=None):
        """A group header row; html_text (optional) may carry sourced number spans, text is used for LaTeX / JSON."""
        self.text, self.html_text = text, html_text


class Table:
    def __init__(self, tid, title, caption, cols, rows, align=None, notes=None, latex=True):
        self.tid, self.title, self.caption, self.cols, self.rows = tid, title, caption, cols, rows
        self.align = align or ["l"] + ["r"] * (len(cols) - 1)
        self.notes = notes or []
        self.latex = latex


_TEX_ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}", "\\": r"\textbackslash{}",
            # OT1 text mode prints < > | as ¡ ¿ and an em dash: set them in math
            "<": r"$<$", ">": r"$>$", "|": r"$|$"}
_TEX_UNI = {"²": r"$^2$", "³": r"$^3$", "×": r"$\times$", "→": r"$\to$", "≈": r"$\approx$", "≤": r"$\le$", "≥": r"$\ge$",
            "–": "--", "—": "---", "ρ": r"$\rho$", "ω": r"$\omega$", "Δ": r"$\Delta$", "·": r"$\cdot$", "−": "-",
            "’": "'", "‘": "`", "“": "``", "”": "''", "\u00a0": "~", "…": r"\dots{}", "μ": r"$\mu$", "§": r"\S{}",
            "†": r"\textdagger{}"}


_MATH_JOIN = re.compile(r"(?<!\\)\$\$")


def tex_escape(s):
    """Escape plain text for LaTeX; adjacent inline-math pieces are merged ('$|$$\\omega$$|$' -> '$|\\omega|$')."""
    return _MATH_JOIN.sub("", _tex_escape(s))


def _tex_escape(s):
    s = str(s)
    if "n_max" in s:
        return r"$n_{\max}$".join(_tex_escape(part) for part in s.split("n_max"))
    out = []
    for ch in s:
        if ch in _TEX_ESC:
            out.append(_TEX_ESC[ch])
        elif ch in _TEX_UNI:
            out.append(_TEX_UNI[ch])
        else:
            out.append(ch)
    return "".join(out)


class Renderer:
    def __init__(self, res):
        self.res = res
        self.used = set()

    # ---- numbers in prose ----
    def rec(self, nid):
        self.used.add(nid)
        return self.res.get(nid)

    def val(self, nid):
        r = self.rec(nid)
        return r["value"] if r["status"] == "ok" else None

    def t(self, nid, suffix=""):
        """Plain display string (for LaTeX / JSON)."""
        r = self.rec(nid)
        return (r["display"] + suffix) if r["status"] == "ok" else "pending"

    def h(self, nid, suffix="", cls="v"):
        """HTML span with the source as a tooltip."""
        r = self.rec(nid)
        if r["status"] != "ok":
            return '<span class="pending-inline">pending</span>'
        return (f'<span class="{cls}" title="{html.escape(src_str(r), quote=True)}">'
                f'{html.escape(r["display"] + suffix)}</span>')

    def hr(self, lo, hi, suffix=""):
        """A range lo–hi of two sourced numbers (one value if both display the same)."""
        a, b = self.rec(lo), self.rec(hi)
        if a["status"] != "ok" or b["status"] != "ok":
            return '<span class="pending-inline">pending</span>'
        if a["display"] == b["display"]:
            return self.h(lo, suffix)
        return self.h(lo) + "–" + self.h(hi, suffix)

    def tr(self, lo, hi, suffix=""):
        """Plain-text version of hr (LaTeX / JSON)."""
        a, b = self.t(lo), self.t(hi)
        return (a if a == b else f"{a}–{b}") + suffix

    def mix(self, *parts, **kw):
        """Txt cell from literal strings and (id,) / (id, suffix) tuples; numbers carry their source in HTML."""
        plain, htm = [], []
        for p in parts:
            if isinstance(p, tuple):
                plain.append(self.t(*p))
                htm.append(self.h(*p))
            else:
                plain.append(p)
                htm.append(html.escape(p))
        return Txt("".join(plain), html_text="".join(htm), **kw)

    def sub_parts(self, *parts):
        """(plain, html) for a cell's sub line built from literal strings and (id,) / (id, suffix) tuples."""
        c = self.mix(*parts)
        return c.text, c.html_text

    def subkw(self, *parts):
        """sub= / sub_html= keyword arguments for Ref or Txt."""
        a, b = self.sub_parts(*parts)
        return dict(sub=a, sub_html=b)

    @staticmethod
    def hsrc(display, title):
        """A number that is counted rather than looked up (e.g. registry entries), with its origin as the tooltip."""
        return f'<span class="v" title="{html.escape(title, quote=True)}">{html.escape(str(display))}</span>'

    # ---- cells ----
    def cell_html(self, c, align):
        cls = ' class="r"' if align == "r" else ""
        if c is None:
            return f"<td{cls}></td>"
        if isinstance(c, Ref):
            r = self.rec(c.nid)
            if r["status"] != "ok":
                inner = '<span class="pill pend">pending</span>'
            else:
                inner = (f'{html.escape(c.pre)}<span class="{"best" if c.best else "v"}" '
                         f'title="{html.escape(src_str(r), quote=True)}">{html.escape(r["display"])}</span>{html.escape(c.post)}')
            if c.sub_html is not None:
                inner += f'<span class="sub">{c.sub_html}</span>'
            elif c.sub:
                inner += f'<span class="sub">{html.escape(c.sub)}</span>'
            return f"<td{cls}>{inner}</td>"
        if isinstance(c, Txt):
            inner = c.html_text if c.html_text is not None else html.escape(c.text)
            if c.pill:
                inner = f'<span class="pill {c.pill}">{inner}</span>'
            if c.sub_html is not None:
                inner += f'<span class="sub">{c.sub_html}</span>'
            elif c.sub:
                inner += f'<span class="sub">{html.escape(c.sub)}</span>'
            return f"<td{cls}>{inner}</td>"
        return f"<td{cls}>{html.escape(str(c))}</td>"

    def cell_tex(self, c):
        if c is None:
            return ""
        if isinstance(c, Ref):
            r = self.rec(c.nid)
            if r["status"] != "ok":
                return r"\textit{pending}"
            s = tex_escape(c.pre + r["display"] + c.post)
            return r"\textbf{" + s + "}" if c.best else s
        if isinstance(c, Txt):
            if c.tex is not None:
                return c.tex
            return tex_escape(c.text)
        return tex_escape(str(c))

    def table_html(self, tb):
        head = "".join(f'<th{" class=r" if a == "r" else ""}>{html.escape(col)}</th>'
                       for col, a in zip(tb.cols, tb.align))
        body = []
        for row in tb.rows:
            if isinstance(row, Group):
                body.append(f'<tr class="grp"><td colspan="{len(tb.cols)}">{row.html_text if row.html_text is not None else html.escape(row.text)}</td></tr>')
                continue
            body.append("<tr>" + "".join(self.cell_html(c, a) for c, a in zip(row, tb.align)) + "</tr>")
        notes = "".join(f"<p>{n}</p>" for n in tb.notes)
        cap = f'<figcaption class="tcap"><b>{html.escape(tb.title)}.</b> {tb.caption}</figcaption>' if tb.title else ""
        return (f'<figure class="tfig" id="tab-{tb.tid}"><div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table></div>{cap}'
                f'{f"<div class=tnotes>{notes}</div>" if notes else ""}'
                f'<p class="texlink">LaTeX: <code>tables/{tb.tid}.tex</code></p></figure>')

    def table_json(self, tb):
        rows = []
        for row in tb.rows:
            if isinstance(row, Group):
                rows.append({"group": row.text})
                continue
            cells = []
            for c in row:
                if isinstance(c, Ref):
                    r = self.rec(c.nid)
                    cells.append({"id": c.nid, "display": (c.pre + r["display"] + c.post) if r["status"] == "ok" else "pending",
                                  "status": r["status"]})
                elif isinstance(c, Txt):
                    cells.append({"text": c.text})
                else:
                    cells.append({"text": "" if c is None else str(c)})
            rows.append(cells)
        return dict(title=tb.title, caption=strip_tags(tb.caption), columns=tb.cols, rows=rows, latex=f"tables/{tb.tid}.tex")


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def src_str(r):
    s = r.get("source", {})
    if s.get("kind") == "json":
        key = " → ".join(json.dumps(k) if isinstance(k, dict) else str(k) for k in s["key"])
        return f"{s['path']} :: {key}"
    if s.get("kind") == "log":
        return f"{s['path']} :: /{s['regex']}/ group {s['group']}"
    if s.get("kind") == "expr":
        return f"{s['expr']} with " + ", ".join(f"{k} = {v}" for k, v in s["inputs"].items())
    return r.get("error", "")


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Figures
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
FIGURES = {
    "sweep_rd": "renders/cone_patch_sweep/cone_patch_sweep_rd.png",
    "grid_projection": "renders/tok_pointclouds/cone_grid_projection_rho_nearbody.png",
    "crm_tokenizer": "renders/tok_pointclouds/tok_crm.png",
    "ctx_riemann": "renders/context_decoder/CtxDec_riemann_p4_ftenc/riemann_zoom.png",
    "ctx_cone_n128": "renders/context_decoder/CtxDec_cone_n128/cone_nearbody.png",
    "ctx_shear3d": "renders/context_decoder/CtxDec3D_compare_shear/quadlook_ctx3d_shear_t4_m3577.png",
    "ctx_crm": "renders/context_decoder/CtxDec3D_compare_nasa_crm/crm_context_item43.png",
    "encctx_shear": "renders/context_decoder/CtxDec3D_encctx_compare_lr1e4_shear/quadlook_encctx3d_shear_t4_m3577.png",
    "encctx_tg": "renders/context_decoder/CtxDec3D_encctx_compare4_tg/quadlook_encctx3d_tg_t50_m9820.png",
    "err_shear_stats": "renders/error_fields_3d/stats_shear_m3577_t4.png",
    "err_shear_volumes": "renders/error_fields_3d/volumes_shear_m3577_t4.png",
    "err_tg_t20_stats": "renders/error_fields_3d/stats_tg_m9820_t20.png",
    "err_tg_t50_stats": "renders/error_fields_3d/stats_tg_m9820_t50.png",
    "refine_rd": "renders/adaptive_refinement_sim/rd_adaptive_refinement.png",
    "refine_partition": "renders/adaptive_refinement_sim/partition_map_zeroshot16.png",
    "zeroshot3d": "renders/zeroshot_shear3d/quadlook_zeroshot3d_t4_m3577.png",
}


def copy_figures(res, fig_dir, maxw=3400):
    """Copy the figures at (up to) native resolution: the page's full-screen viewer zooms to 100%."""
    try:
        from PIL import Image
    except ImportError:  # plain copy without downscaling
        Image = None
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, src in FIGURES.items():
        p = res.path(src)
        dst = fig_dir / f"{name}.png"
        rec = dict(name=name, src=res.rel(p), dst=f"fig/{name}.png")
        if not p.exists():
            rec.update(ok=False, error="source missing")
            out[name] = rec
            continue
        info = res.file_info(p)
        rec.update(src_sha256=info["sha256"], src_mtime=info["mtime"])
        if Image is not None:
            im = Image.open(p)
            rec["src_size"] = list(im.size)
            if im.width > maxw:
                h = round(im.height * maxw / im.width)
                im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").resize((maxw, h), Image.LANCZOS)
            im.save(dst, optimize=True)
            rec["size"] = list(im.size)
        else:
            shutil.copy2(p, dst)
        rec["ok"] = True
        out[name] = rec
    return out


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Page sections
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def fmt_range(vals, nd=2, suffix=""):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "pending"
    lo, hi = min(vals), max(vals)
    a, b = fmt_value(lo, f".{nd}f"), fmt_value(hi, f".{nd}f")
    return f"{a}{suffix}" if a == b else f"{a}–{b}{suffix}"


def pct_drop(a, b):
    return None if a is None or b is None else 100.0 * (1.0 - b / a)


class Page:
    def __init__(self, cfg, res, figs, out_dir):
        self.cfg, self.res, self.figs, self.out = cfg, res, figs, out_dir
        self.R = Renderer(res)
        self.tables = []
        self.pending = []
        self.sections = []

    # helpers
    def tab(self, tb):
        self.tables.append(tb)
        return self.R.table_html(tb)

    def fig(self, name, caption, alt, wide=False):
        f = self.figs.get(name, {})
        if not f.get("ok"):
            self.pending.append(dict(item=f"figure {name}", why=f.get("error", "not copied")))
            return f'<p class="pending-box">Figure <code>{name}</code> is missing ({html.escape(f.get("error", ""))}).</p>'
        return (f'<figure class="{"wide" if wide else ""}"><div class="plate"><img src="{f["dst"]}" alt="{html.escape(alt, quote=True)}" '
                f'loading="lazy"></div><figcaption>{caption}<span class="figsrc">Source: <code>{html.escape(f["src"])}</code></span>'
                f'</figcaption></figure>')

    _PLACE = re.compile(r"\{([A-Za-z_][\w.]*)\}")

    def _fill(self, text):
        """(plain, html) of a config text whose {number.id} placeholders become sourced numbers."""
        parts, pos = [], 0
        for m in self._PLACE.finditer(text or ""):
            if m.group(1) not in self.res.specs:
                continue
            parts += [text[pos:m.start()], (m.group(1),)]
            pos = m.end()
        parts.append((text or "")[pos:])
        return self.R.sub_parts(*[x for x in parts if x != ""])

    def _fill_kw(self, text):
        a, b = self._fill(text)
        return dict(sub=a, sub_html=b)

    def _col_best_rows(self, spec):
        """Rows [(label, [id per column])] with the lowest displayed value of each column in bold (ties: all)."""
        def num(nid):
            r = self.R.rec(nid)
            return float(r["display"].replace(",", "")) if r["status"] == "ok" else None
        vals = [[num(i) for i in ids] for _, ids in spec]
        ncol = max(len(ids) for _, ids in spec)
        best = [min((row[j] for row in vals if j < len(row) and row[j] is not None), default=None) for j in range(ncol)]
        return [[Txt(lbl)] + [Ref(i, best=(vals[r][j] is not None and vals[r][j] == best[j])) for j, i in enumerate(ids)]
                for r, (lbl, ids) in enumerate(spec)]

    def _arm_steps_note(self):
        """Training steps of the control / no-message / encoder-context arms, labelled per dataset."""
        R = self.R
        parts, same_all = [], True
        for d, lbl in (("shear", "shear"), ("riemann", "RiemannCurved"), ("tg", "Taylor–Green")):
            ids = [f"enc.{d}.arm_steps.{a}" for a in ("control", "nomsg", "encctx")]
            disp = {R.t(i) for i in ids}
            if len(disp) == 1:
                parts.append(f"{lbl} {R.h(ids[2])}")
            else:
                same_all = False
                parts.append(f"{lbl} {' / '.join(R.h(i) for i in ids)} (control / no messages / encoder context)")
        lead = ("The control, no-message and encoder-context arms each train from the ft checkpoint for the same number of steps: "
                if same_all else "Training steps from the ft checkpoint: ")
        return lead + ", ".join(parts) + "."

    def section(self, sid, eyebrow, title, body):
        self.sections.append((sid, title))
        return (f'<section id="{sid}"><header><div class="eyebrow">{eyebrow}</div><h2>{html.escape(title)}</h2></header>'
                f'{body}</section>')

    # ───────────────────────── 0. at a glance ─────────────────────────
    def glance(self):
        R, v = self.R, self.R.val
        items = [
            f'On the Cone mesh the patch graph beats the grid route (interpolate to 128² tiles, 2D Phaedra, interpolate back) at every budget: '
            f'{R.h("sweep.n16.gnn", "%")} vs {R.h("sweep.n16.tiled", "%")} at n<sub>max</sub> 16 ({R.h("sweep.n16.tokens")} vs {R.h("sweep.n16.tiled_tokens")} tokens per field), '
            f'{R.h("sweep.n256.gnn", "%")} vs {R.h("sweep.n256.tiled", "%")} at n<sub>max</sub> 256 ({R.h("sweep.n256.tokens")} vs {R.h("sweep.n256.tiled_tokens")}). '
            f'Adaptive patches carry most of it: exact patch means alone reach {R.h("sweep.n16.leafmean", "%")} at n<sub>max</sub> 16, and projecting onto the tiles, '
            f'before any tokenizer, already costs {R.h("sweep.n16.tiled_interp", "%")}.',
            f'The context decoder removes patch seams and cuts error at the same bits: RiemannCurved {R.h("ctx.riemann.local", "%")} → {R.h("ctx.riemann.ft", "%")}, '
            f'shear {R.h("ctx.shear.local", "%")} → {R.h("ctx.shear.ft", "%")}, Taylor–Green {R.h("ctx.tg.local", "%")} → {R.h("ctx.tg.ft", "%")}, '
            f'NASA-CRM {R.h("ctx.crm.local", "%")} → {R.h("ctx.crm.ft", "%")}.',
            f'Encoder-side context (two rounds of message passing between patches before the quantizer) beats a steps-matched control and a '
            f'capacity control on all three grids: RiemannCurved {R.h("enc.riemann.control", "%")} → {R.h("enc.riemann.encctx", "%")}, '
            f'shear {R.h("enc.shear.control", "%")} → {R.h("enc.shear.encctx", "%")}, Taylor–Green {R.h("enc.tg.control", "%")} → {R.h("enc.tg.encctx", "%")}.',
            f'Against conv Phaedra at equal bits and tokens: better on 3D shear ({R.h("enc.shear.encctx", "%")} vs {R.h("enc.shear.conv", "%")}) and on '
            f'Taylor–Green pooled ({R.h("enc.tg.encctx", "%")} vs {R.h("enc.tg.conv", "%")}, late times only), worse on RiemannCurved 2D '
            f'({R.h("enc.riemann.encctx", "%")} vs {R.h("ctx.riemann.native", "%")}). Single seeds; compute not matched.',
            f'Refinement simulation on the Cone: greedy error-driven refinement reaches 1.5–3% error at {R.hr("ref.zs16.greedy.min", "ref.zs16.greedy.max", "×")} the rate of uniform patches '
            f'(one model at every patch size).',
            f'Transfer: a continuous patch GNN trained only on random synthetic fields transfers zero-shot better than one trained on shear; '
            f'a quantized 2D model applied to 3D shear fails ({R.h("zs.3d.ctx_direct", "%")}).',
        ]
        return ('<section id="glance" class="glance"><header><div class="eyebrow">Main results so far</div><h2>At a glance</h2></header>'
                '<ol class="glance-list">' + "".join(f"<li>{x}</li>" for x in items) + "</ol></section>")

    # ───────────────────────── 1. setup ─────────────────────────
    def setup(self):
        R = self.R
        pipe = f'''<ol class="pipeline">
<li><strong>Field at points</strong><span>Grid cells, mesh nodes or surface points, each with a value. Each field is tokenized on its own.</span></li>
<li><strong>Adaptive patches</strong><span>Quadtree or octree leaves of at most n<sub>max</sub> points. Grids use fixed blocks (4×4 in 2D, 2³ in 3D).</span></li>
<li><strong>Patch encoder</strong><span>A small GNN over each patch's points in patch-local coordinates, then {R.h("setup.ctx.enc_ctx_layers")} rounds of message passing between neighbouring patches (encoder context).</span></li>
<li class="quant"><strong>Phaedra quantizer</strong><span>Morphology FSQ [{R.h("setup.fsq_levels")}] ({R.h("setup.morph_codes")} codes) plus a {R.h("setup.amp_levels")}-level amplitude: {R.h("setup.bits")} bits per token.</span></li>
<li><strong>Context decoder</strong><span>{R.h("setup.ctx.mix_layers")} rounds of mixing over the k = {R.h("setup.ctx.knn")} nearest patches, then partition-of-unity blending of overlapping patches.</span></li>
<li><strong>Field anywhere</strong><span>The decoder can be queried at any point, including points not in the input.</span></li>
</ol>'''
        defs = f'''<div class="defs">
<div class="def"><b>Metric</b>Relative L1 in physical units, Σ|pred − true| / Σ|true|, pooled over the evaluation items per field. 2D grids, meshes and surfaces report the mean over fields; the 3D grids (shear, Taylor–Green) pool u, v, w together. The metric favours fields with a large mean, so values are not comparable across datasets.</div>
<div class="def"><b>Bits and tokens</b>Tokens and bits are per field. Every comparison within a table row is at the same bits per token and the same token count, unless marked. Taylor–Green uses {R.h("setup.tg_bits")} bits (FSQ [{R.h("setup.tg_fsq_levels")}] + {R.h("setup.tg_amp_levels")} amplitude levels) to match conv tg16. Rates are fixed-length codes, not entropy-coded.</div>
<div class="def"><b>Decoders</b><i>Patch-local</i>: each patch decoded from its own token. <i>Context, frozen</i>: same tokens, decoded with neighbours in view. <i>Context, fine-tuned</i>: encoder trained through the context decoder; new tokens at the same rate. <i>Encoder context</i>: tokens computed with neighbour messages before the quantizer, so a token is no longer a function of its own patch alone.</div>
</div>'''
        sizes = Table("model_sizes", "Model sizes",
                      "Parameters of the patch-graph models (from the run configs) and of the conv baselines (from the v1 benchmark's model inventory; its timings are not used).",
                      ["Model", "Encoder", "Decoder", "Total"],
                      [[Txt("Patch tokenizer (patch-local decoder)"), Ref("setup.params.patch.encoder"), None, Ref("setup.params.patch.tokenizer")],
                       [Txt("+ context decoder"), Ref("setup.params.patch.encoder"), Ref("setup.params.patch.ctx_decoder"), None],
                       [Txt("+ encoder context", **R.subkw("module adds ", ("setup.params.patch.enc_ctx",), " to the encoder side")),
                        R.mix(("setup.params.patch.encoder",), " + ", ("setup.params.patch.enc_ctx",)), Ref("setup.params.patch.ctx_decoder"),
                        Ref("setup.params.patch.encctx_total")],
                       [Txt("Conv 2x (shear, 32³ latent)"), Ref("setup.params.conv2x.enc"), Ref("setup.params.conv2x.dec"), Ref("setup.params.conv2x.total")],
                       [Txt("Conv tg16 (Taylor–Green, 16³ latent)"), Ref("setup.params.convtg16.enc"), Ref("setup.params.convtg16.dec"), Ref("setup.params.convtg16.total")],
                       [Txt("Native 2D Phaedra AE_FSQ_4x4 (multi-dataset pretrained, 32² latent)"), Ref("setup.params.native2d.enc"), Ref("setup.params.native2d.dec"), Ref("setup.params.native2d.total")]],
                      notes=[f"Patch-graph counts are for the RiemannCurved runs; the parameter counts of the shear and Taylor–Green encoder-context models "
                             f"differ from them by {R.h('setup.params.diff.shear', '%')} and {R.h('setup.params.diff.tg', '%')} (Table <a href='#tab-headline'>headline</a>). "
                             f"The native 2D Phaedra is the multi-dataset pretrained AE_FSQ_4x4 (2D CEU and IEU datasets including RiemannCurved, not Cone); "
                             f"every native 2D Phaedra and grid-route number on this page uses it."])
        usage = Table("codebook_usage", "Codebook usage of the patch-local tokenizers",
                      "Entropy of the used codes (morph + amplitude) against the code capacity. Except on Taylor–Green the used bits stay well below capacity, "
                      "so the patch-local decoder rather than the codebook size limits the error (§3).",
                      ["Dataset", "Tokens / field", "Used bits", "Capacity"],
                      [[Txt("RiemannCurved 2D"), Ref("setup.riemann_tokens"), Ref("setup.usage.riemann.eff"), Ref("setup.bits")],
                       [Txt("Shear 3D"), Ref("setup.shear_tokens"), Ref("setup.usage.shear.eff"), Ref("setup.bits")],
                       [Txt("Taylor–Green 3D"), Ref("setup.tg_tokens"), Ref("setup.usage.tg.eff"), Ref("setup.tg_bits")],
                       [Txt("Cone, n_max 16"), Ref("sweep.n16.tokens"), Ref("setup.usage.cone.eff"), Ref("setup.bits")],
                       [Txt("NASA-CRM, n_max 24"), Ref("pc.crm.tokens"), Ref("setup.usage.crm.eff"), Ref("setup.bits")]])
        body = (pipe + '<div class="prose"><p>The encoder, quantizer and decoders are the same code for every data type; only the patching '
                'differs. A token is its code plus the patch position in the tree; the tree&#8217;s side information is excluded from the rates '
                'below except in the refinement simulation. The token shapes stay fixed for the unified model.</p></div>' + defs +
                '<div class="two">' + self.tab(sizes) + self.tab(usage) + '</div>')
        return self.section("setup", "1 · Setup", "Architecture, quantizer, metric and bits", body)

    # ───────────────────────── 2. point clouds ─────────────────────────
    def pointclouds(self):
        R, v = self.R, self.R.val
        ns = ["n16", "n32", "n64", "n128", "n256", "n512"]
        rows = []
        for n in ns:
            sub, sub_h = R.sub_parts((f"sweep.{n}.tiled_tokens", " tok"))
            rows.append([Txt(n[1:]), Ref(f"sweep.{n}.tokens"), Ref(f"sweep.{n}.bpp"), Ref(f"sweep.{n}.gnn", best=True),
                         Ref(f"sweep.{n}.cont"), Ref(f"sweep.{n}.tiled", sub=sub, sub_html=sub_h),
                         Ref(f"sweep.{n}.zeroshot"), Ref(f"sweep.{n}.leafmean")])
        sweep = Table("cone_sweep", "Cone patch-size sweep",
                      f"One model per n<sub>max</sub>, same quantizer ({R.h('setup.bits')} bits/token), 8 held-out items "
                      f"({R.h('sweep.points_per_item')} points per item on average), rel-L1 % averaged over p, ρ, v1, v2. The tiled grid route "
                      f"uses its own token count (shown with each value), matched to the patch graph as closely as the tiling allows, and the multi-dataset "
                      f"pretrained native 2D Phaedra, which was not trained on Cone.",
                      ["n_max", "Tokens / field", "Bits / point", "Patch graph", "Unquantized", "Tiled grid → 2D Phaedra", "n_max-16 model, zero-shot", "Exact patch mean"],
                      rows, notes=[f"n<sub>max</sub> 512: {R.h('sweep.n512_note')}."])
        proj = Table("grid_projection", "The grid route on one Cone snapshot",
                     f"Test item 639 ({R.h('proj.n_points')} points), rel-L1 % of one field. Projection only = interpolate to the grid and back, no tokenizer.",
                     ["Field", "One 128² grid: projection", "One 128² grid: total", "6×6 tiles: projection", "6×6 tiles: total", "Patch graph, n_max 16"],
                     [[Txt("ρ"), Ref("proj.rho.single_interp"), Ref("proj.rho.single_total"), Ref("proj.rho.tiled_interp"), Ref("proj.rho.tiled_total"), Ref("proj.rho.gnn_total", best=True)],
                      [Txt("p"), Ref("proj.p.single_interp"), Ref("proj.p.single_total"), Ref("proj.p.tiled_interp"), Ref("proj.p.tiled_total"), Ref("proj.p.gnn_total", best=True)],
                      [Txt("Tokens / field"), Ref("proj.single_tokens"), Ref("proj.single_tokens"), Ref("proj.tiled_tokens"), Ref("proj.tiled_tokens"), Ref("proj.gnn_tokens")]])
        crm = Table("crm_tokenizer", "NASA-CRM surface pressure",
                    f"8 held-out cases, {R.h('pc.crm.points')} surface points each, n<sub>max</sub> 24 octree. There is no grid tokenizer for this surface, so the only reference is the exact mean of each patch.",
                    ["Method", "Tokens / field", "Bits / point", "rel-L1 %"],
                    [[Txt("Patch graph, patch-local decoder"), Ref("pc.crm.tokens"), Ref("pc.crm.bpp"), Ref("pc.crm.gnn")],
                     [Txt("Same, unquantized"), Ref("pc.crm.tokens"), None, Ref("pc.crm.cont")],
                     [Txt("Exact patch means"), Ref("pc.crm.tokens"), None, Ref("pc.crm.leafmean")],
                     [Txt("Context decoder, encoder fine-tuned (§3)"), Ref("ctx.crm.tokens"), Ref("pc.crm.bpp"), Ref("ctx.crm.ft", best=True)]])
        body = f'''<div class="prose">
<p>A grid tokenizer can only see a mesh field after interpolation onto a grid. On Cone item 639 one 128² grid has pixels {R.h("proj.pixel_over_mesh")}× the mesh spacing near the body, so projection alone costs {R.h("proj.rho.single_interp", "%")} of ρ and 2D Phaedra adds little on top ({R.h("proj.rho.single_total", "%")}). Tiling 6×6 grids ({R.h("proj.tiled_tokens")} tokens) brings it to {R.h("proj.rho.tiled_total", "%")}; the patch graph at a similar budget ({R.h("proj.gnn_tokens")} tokens) gets {R.h("proj.rho.gnn_total", "%")}.</p>
<p>Across the sweep the patch graph beats the budget-matched tiled grid route {R.hr("sweep.tiled_over_gnn.min", "sweep.tiled_over_gnn.max", "×")} at every patch size. Adaptivity is most of it: the exact patch means, with no encoder at all, already beat the tiled grids {R.hr("sweep.tiled_over_leafmean.min", "sweep.tiled_over_leafmean.max", "×")} up to n<sub>max</sub> 256 and tie at 512. At n<sub>max</sub> 16 the patch graph costs {R.h("pc.cone.bpp")} bits per point against {R.h("sweep.n16.tiled_bpp")} for the tiles. The single 128² grid ({R.h("sweep.single_grid_tokens")} tokens) reaches {R.h("sweep.single_grid", "%")}.</p>
<p>The grid route&#8217;s 2D Phaedra is the multi-dataset pretrained model and was not trained on Cone, but the tokenizer is not what loses: projecting onto the tiled grids and back, with no tokenizer at all, already costs {R.h("sweep.n16.tiled_interp", "%")} at n<sub>max</sub> 16 against {R.h("sweep.n16.gnn", "%")} for the whole patch graph ({R.h("sweep.n512.tiled_interp", "%")} vs {R.h("sweep.n512.gnn", "%")} at 512).</p>
<p>Rounding costs almost nothing at small patches ({R.h("sweep.n16.gnn", "%")} quantized vs {R.h("sweep.n16.cont", "%")} unquantized at n<sub>max</sub> 16) and more at large ones ({R.h("sweep.n512.gnn", "%")} vs {R.h("sweep.n512.cont", "%")} at 512). A model trained on 16-point patches is {R.hr("sweep.zeroshot_over_gnn.min", "sweep.zeroshot_over_gnn.max", "×")} worse on bigger patches than a model trained at that size, so the unified model trains on mixed patch sizes.</p>
</div>
{self.tab(sweep)}
{self.fig("sweep_rd", "<b>Error vs tokens per field on the Cone</b>, mean over fields (left) and per field. Blue: patch graph trained at each n<sub>max</sub> (open: unquantized). Orange: the n<sub>max</sub>-16 model applied to bigger patches. Grey: exact patch means. Green: tiled grids through 2D Phaedra; star: one 128² grid.", "Rate-distortion curves of the Cone patch-size sweep")}
<div class="two">{self.tab(proj)}{self.tab(crm)}</div>
<div class="fig-pair">
{self.fig("grid_projection", "<b>Cone item 639, ρ near the body.</b> Rows: one 128² grid, 6×6 tiled grids, patch graph (truth, reconstruction, error).", "Cone near-body window: grid projections, 2D Phaedra reconstructions and the patch graph")}
{self.fig("crm_tokenizer", "<b>NASA-CRM pressure coefficient</b>, test case 43, patch-local tokenizer: truth, reconstruction and error, isometric and top views.", "NASA-CRM surface pressure: truth, reconstruction and error")}
</div>'''
        return self.section("pointclouds", "2 · Meshes and point clouds", "Point clouds vs the grid route", body)

    # ───────────────────────── 3. context decoder ─────────────────────────
    def _per_member_table(self):
        """Per-member rel-L1 of the 3D context decoders vs conv, from the reviewer's fp32 CPU re-run (logs), with a check that
        its members are the GPU evaluation's members in the same order."""
        R = self.R
        rows, notes = [], []
        for d, lbl, times in (("shear", "Shear 64³", "ctx.shear.times"), ("tg", "Taylor–Green 32³", "ctx.tg.times")):
            gpu = self.res.get(f"ctx.{d}.members")
            log_members = [self.res.get(f"ctx.pm.{d}.m{k}.member")["value"] for k in range(8)]
            same = gpu["status"] == "ok" and [int(x) for x in gpu["value"]] == [int(x) if x is not None else None for x in log_members]
            if not same:
                notes.append(f'<span class="pill gap">check</span> {html.escape(lbl)}: the re-run\'s members differ from the GPU evaluation\'s.')
                self.pending.append(dict(item=f"per-member re-run ({d})", why="member list differs from the GPU evaluation"))
            for q, gid in (("frozen", f"ctx.{d}.frozen"), ("ft", f"ctx.{d}.ft")):
                a, b = self.res.get(f"ctx.pm.{d}.pooled.{q}"), self.res.get(gid)
                if a["status"] != "ok" or b["status"] != "ok" or abs(a["value"] - b["value"]) > 0.0015:
                    notes.append(f'<span class="pill gap">check</span> {html.escape(lbl)}: the re-run\'s pooled {q} error does not reproduce the GPU evaluation.')
                    self.pending.append(dict(item=f"per-member re-run ({d}, {q})", why="pooled value differs from the GPU evaluation by more than rounding"))
            rows.append(Group(f"{lbl}, pooled over u, v, w and t = {R.t(times)}", html_text=f"{html.escape(lbl)}, pooled over u, v, w and t = {R.h(times)}"))
            for k in range(8):
                ids = [f"ctx.pm.{d}.m{k}.{q}" for q in ("frozen", "ft", "conv")]
                vals = [self.res.get(i)["value"] for i in ids]
                lo = min(v for v in vals if v is not None) if any(v is not None for v in vals) else None
                rows.append([Ref(f"ctx.pm.{d}.m{k}.member")] + [Ref(i, best=(vals[j] == lo)) for j, i in enumerate(ids)]
                            + [Ref(f"ctx.pm.{d}.ft.d{k}"), Ref(f"ctx.pm.{d}.frozen.d{k}")])
            ids = [f"ctx.pm.{d}.pooled.{q}" for q in ("frozen", "ft", "conv")]
            vals = [self.res.get(i)["value"] for i in ids]
            lo = min(v for v in vals if v is not None) if any(v is not None for v in vals) else None
            rows.append([Txt("Pooled")] + [Ref(i, best=(vals[j] == lo)) for j, i in enumerate(ids)]
                        + [R.mix((f"ctx.pm.{d}.ft.wins",), " / ", (f"ctx.pm.{d}.ft.n",), " wins"),
                           R.mix((f"ctx.pm.{d}.frozen.wins",), " / ", (f"ctx.pm.{d}.frozen.n",), " wins")])
        return Table("per_member_3d", "Per-member errors of the 3D context decoders (reviewer's fp32 CPU re-run)",
                     "rel-L1 % per test member. The reviewer re-ran the frozen and fine-tuned context decoders and conv on CPU in fp32 "
                     "(<code>/path/to/scratch/claude_review_ctxdec3d/</code>, jobs 15490430 and 15490431): same checkpoints, the same 8 test "
                     "members in the same order and the same times as the GPU evaluation in Table <a href='#tab-context_decoder'>context_decoder</a>. "
                     "The context decoders reproduce their GPU numbers; conv differs slightly because it runs in fp32 here and in bf16 autocast on the GPU. "
                     "Differences in percentage points (negative: the context decoder is better). Bold: best in each row.",
                     ["Member", "Context, frozen", "Context, fine-tuned", "Conv (fp32)", "Fine-tuned − conv", "Frozen − conv"], rows, notes=notes)

    def context(self):
        R, v = self.R, self.R.val
        rows = [
            Group("2D"),
            [Txt("RiemannCurved 128²"), Ref("setup.riemann_tokens"), Ref("setup.bits"), Ref("ctx.riemann.local"), Ref("ctx.riemann.frozen"), Ref("ctx.riemann.ft", best=True), Ref("ctx.riemann.native", sub="native 2D Phaedra")],
            [Txt("Cone, n_max 16"), Ref("ctx.cone.n16.tokens"), Ref("setup.bits"), Ref("ctx.cone.n16.local"), Ref("ctx.cone.n16.frozen", best=True), Txt("–"), Ref("sweep.n16.tiled", sub="tiled grid route")],
            [Txt("Cone, n_max 128"), Ref("ctx.cone.n128.tokens"), Ref("setup.bits"), Ref("ctx.cone.n128.local"), Ref("ctx.cone.n128.frozen"), Ref("ctx.cone.n128.ft", best=True), Ref("sweep.n128.tiled", sub="tiled grid route")],
            [Txt("Cone, n_max 256"), Ref("ctx.cone.n256.tokens"), Ref("setup.bits"), Ref("ctx.cone.n256.local"), Ref("ctx.cone.n256.frozen", best=True), Ref("ctx.cone.n256.ft"), Ref("sweep.n256.tiled", sub="tiled grid route")],
            Group("3D"),
            [Txt("Shear 64³ (pooled u, v, w)"), Ref("setup.shear_tokens"), Ref("setup.bits"), Ref("ctx.shear.local"), Ref("ctx.shear.frozen"), Ref("ctx.shear.ft", best=True), Ref("ctx.shear.conv", sub="conv 2x")],
            [Txt("Taylor–Green 32³ (pooled u, v, w)"), Ref("setup.tg_tokens"), Ref("setup.tg_bits"), Ref("ctx.tg.local"), Ref("ctx.tg.frozen"), Ref("ctx.tg.ft", best=True), Ref("ctx.tg.conv", sub="conv tg16")],
            [Txt("NASA-CRM surface, n_max 24"), Ref("ctx.crm.tokens"), Ref("setup.bits"), Ref("ctx.crm.local"), Ref("ctx.crm.frozen"), Ref("ctx.crm.ft", best=True), Txt("–")],
        ]
        ctx = Table("context_decoder", "Context decoder at the same bits",
                    "rel-L1 %. Patch-local = the tokenizer's own decoder. Frozen: same tokens. Fine-tuned: encoder trained through the context decoder (new tokens, same rate). "
                    "Fine-tuned rows are compared with the sweep's patch-local numbers, not with the old decoder reading the new tokens.",
                    ["Data", "Tokens / field", "Bits / token", "Patch-local", "Context, frozen", "Context, fine-tuned", "Reference"], rows)
        seams = Table("seams", "Seams at patch edges",
                      "2D and CRM: reconstructed step across patch edges divided by the true step (1 = the reconstructed step equals the true step; "
                      "above 1 = spurious jumps; below 1 = smoothed). "
                      "Shear: along x, J = error jump across patch faces over the same inside patches, G = gradient error.",
                      ["Data and measure", "Patch-local", "Context, frozen", "Context, fine-tuned", "Conv"],
                      [[Txt("RiemannCurved, step ratio"), Ref("ctx.riemann.seam.local"), Ref("ctx.riemann.seam.frozen"), Ref("ctx.riemann.seam.ft"), Ref("ctx.riemann.seam.native")],
                       [Txt("Cone n_max 128, step ratio"), Ref("ctx.cone.n128.seam.local"), Ref("ctx.cone.n128.seam.frozen"), None, None],
                       [Txt("Cone n_max 256, step ratio"), Ref("ctx.cone.n256.seam.local"), Ref("ctx.cone.n256.seam.frozen"), None, None],
                       [Txt("NASA-CRM, step ratio"), Ref("ctx.crm.seam.local"), Ref("ctx.crm.seam.frozen"), Ref("ctx.crm.seam.ft"), None],
                       [Txt("Shear, J along x"), Ref("ctx.shear.seam.local.J"), Ref("ctx.shear.seam.frozen.J"), Ref("ctx.shear.seam.ft.J"), Ref("ctx.shear.seam.conv.J")],
                       [Txt("Shear, G along x"), Ref("ctx.shear.seam.local.G"), Ref("ctx.shear.seam.frozen.G"), Ref("ctx.shear.seam.ft.G"), Ref("ctx.shear.seam.conv.G")]])
        pm = self._per_member_table()
        body = f'''<div class="prose">
<p>The context decoder keeps the tokens and adds a pass over the patch graph: each patch mixes information from its {R.h("setup.ctx.knn")} nearest patches over {R.h("setup.ctx.mix_layers")} rounds, and each point is decoded from every patch whose enlarged box contains it, with weights that fall to zero at the box edge. The output is continuous across patch edges by construction.</p>
<p>With frozen tokens the error drops {R.h("ctx.riemann.drop.frozen", "%")} on RiemannCurved ({R.h("ctx.riemann.drop.ft", "%")} with the encoder fine-tuned). On the Cone the gain grows with patch size: none at n<sub>max</sub> 16 ({R.h("ctx.cone.n16.drop", "%")}), {R.h("ctx.cone.n128.drop", "%")} at 128 and {R.h("ctx.cone.n256.drop", "%")} at 256; fine-tuning helps at 128 but not at 256. Trained in 3D, the fine-tuned context decoder beats conv 2x on shear ({R.h("ctx.shear.ft", "%")} vs {R.h("ctx.shear.conv", "%")}); frozen tokens do not ({R.h("ctx.shear.frozen", "%")}). Per test member the fine-tuned decoder wins on {R.h("ctx.pm.shear.ft.wins")} of {R.h("ctx.pm.shear.ft.n")}, by {R.hr("ctx.pm.shear.ft.gain_lo", "ctx.pm.shear.ft.gain_hi")} points, and the frozen one loses on {R.h("ctx.pm.shear.frozen.losses")} of {R.h("ctx.pm.shear.frozen.n")}, by {R.hr("ctx.pm.shear.frozen.loss_lo", "ctx.pm.shear.frozen.loss_hi")} (Table <a href="#tab-per_member_3d">per_member_3d</a>; the reviewer's re-run on CPU in fp32, where conv scores {R.h("ctx.pm.shear.pooled.conv", "%")} pooled against {R.h("ctx.shear.conv_3dp", "%")} in bf16 on the GPU). On Taylor–Green the fine-tuned model is better pooled ({R.h("ctx.tg.ft", "%")} vs {R.h("ctx.tg.conv", "%")}) but only because of the late times (§4); per member it wins on {R.h("ctx.pm.tg.ft.wins")} of {R.h("ctx.pm.tg.ft.n")} and the frozen one on {R.h("ctx.pm.tg.frozen.wins")} of {R.h("ctx.pm.tg.frozen.n")} in the same re-run.</p>
<p>On 2³ patches the mixer does the work, not the blending: at PoU overlap 0.5 no voxel centre is blended (share {R.h("ctx.shear.pou_blended.ov05")}, against {R.h("ctx.shear.pou_blended.ov10")} at overlap 1.0), and the frozen result is the same ({R.h("ctx.shear.frozen_ov05", "%")} vs {R.h("ctx.shear.frozen", "%")}).</p>
</div>
{self.tab(ctx)}
{self.tab(pm)}
{self.tab(seams)}
<div class="fig-pair">
{self.fig("ctx_riemann", "<b>RiemannCurved, encoder fine-tuned</b> (member 9820, t = 20). Zoomed crops: truth, the old patch decoder on the new tokens, the context decoder, native 2D Phaedra, and errors. The fair patch-local baseline is the tokenizer's own " + R.h("ctx.riemann.local", "%") + ".", "RiemannCurved zoomed crops: truth, patch-local, context decoder, native 2D Phaedra and error maps")}
{self.fig("ctx_cone_n128", "<b>Cone, n<sub>max</sub> 128, frozen tokens</b>, near the body of the last test item: patch-local vs context decoder on the same tokens (whole-item rel-L1 in the panel titles).", "Cone near body at n_max 128: truth, patch-local and context reconstructions and errors")}
</div>
<div class="fig-pair">
{self.fig("ctx_shear3d", "<b>Shear, member 3577, t = 4.</b> Columns: truth, conv 2x, patch-local tokenizer, context decoder (frozen, fine-tuned). Rows: Q-criterion isosurfaces coloured by u, vorticity, kinetic energy, momentum.", "3D shear renders comparing truth, conv and context decoders")}
{self.fig("ctx_crm", "<b>NASA-CRM, test case 43.</b> Pressure coefficient: truth, patch-local, context decoder (frozen, fine-tuned) and their errors.", "NASA-CRM pressure coefficient reconstructions with the context decoder")}
</div>'''
        return self.section("context", "3 · Decoding with neighbours", "Context decoder in 2D and 3D", body)

    # ───────────────────────── 4. encoder context ─────────────────────────
    def encctx(self):
        R, v = self.R, self.R.val
        arms = Table("encoder_context", "Encoder-side context with controls",
                     "rel-L1 %. <i>ft</i>: context decoder with fine-tuned encoder (the initialisation of the three arms). <i>control</i>: the same run continued for the same "
                     "number of steps without the module (steps-matched). <i>no messages</i>: the encoder-context module with its cross-patch edges removed (capacity and "
                     "learning-rate control). <i>encoder context</i>: 2 rounds of message passing before the quantizer. Read left to right: control → no messages (capacity) → encoder context (neighbours).",
                     ["Data", "Tokens / field", "Bits", "ft (init)", "Control", "No messages", "Encoder context", "Conv"],
                     [[Txt("RiemannCurved 2D"), Ref("setup.riemann_tokens"), Ref("setup.bits"), Ref("ctx.riemann.ft"), Ref("enc.riemann.control"), Ref("enc.riemann.nomsg"), Ref("enc.riemann.encctx", best=True), Ref("ctx.riemann.native", best=False)],
                      [Txt("Shear 3D", sub="enc-ctx lr 1e-4"), Ref("setup.shear_tokens"), Ref("setup.bits"), Ref("enc.shear.ft"), Ref("enc.shear.control"), Ref("enc.shear.nomsg"), Ref("enc.shear.encctx", best=True), Ref("enc.shear.conv")],
                      [Txt("Taylor–Green 3D"), Ref("setup.tg_tokens"), Ref("setup.tg_bits"), Ref("enc.tg.ft"), Ref("enc.tg.control"), Ref("enc.tg.nomsg"), Ref("enc.tg.encctx", best=True), Ref("enc.tg.conv")]],
                     notes=[self._arm_steps_note()])
        iso = Table("size_vs_context", "RiemannCurved: model size vs context",
                    "Which change closes the gap to conv? All rows at " + R.h("setup.riemann_tokens") + " tokens per field and " + R.h("setup.bits") + " bits per token.",
                    ["Run", "What changes", "rel-L1 %"],
                    [[Txt("Context decoder, frozen tokens"), Txt("reference"), Ref("ctx.riemann.frozen")],
                     [Txt("Wide context decoder, frozen"), R.mix("decoder ", ("enc.riemann.wide_ratio", "×"), " the parameters (", ("enc.riemann.wide_dec_params",), ")"), Ref("enc.riemann.wide_frozen")],
                     [Txt("Context decoder, encoder fine-tuned"), Txt("encoder trained through the decoder"), Ref("ctx.riemann.ft")],
                     [Txt("Wide context decoder, fine-tuned"), R.mix("decoder ", ("enc.riemann.wide_ratio", "×"), " the parameters"), Ref("enc.riemann.wide_ft")],
                     [Txt("Bigger encoder, fine-tuned"), R.mix("new tokenizer, ", ("enc.riemann.bigenc_enc_params",), "-parameter encoder"), Ref("enc.riemann.bigenc")],
                     [Txt("Steps-matched control"), Txt("ft run continued"), Ref("enc.riemann.control")],
                     [Txt("Encoder-context module, no messages"), R.mix("+", ("setup.encctx_pernode_params",), " per-patch parameters"), Ref("enc.riemann.nomsg")],
                     [Txt("Encoder context"), Txt("+ messages between patches"), Ref("enc.riemann.encctx", best=True)],
                     [Txt("Native 2D Phaedra AE_FSQ_4x4 (conv)"), R.mix(("setup.params.native2d.total",), " parameters, multi-dataset pretrained"), Ref("ctx.riemann.native")]])
        tr_sh = Table("per_time_shear", "Shear: error by time",
                      "rel-L1 % pooled over u, v, w and 8 test members. Bold: best in each column.",
                      ["Model", "t = 0", "t = 2", "t = 4", "All"],
                      self._col_best_rows([(lbl, [f"enc.shear.t.{r}.{t}" for t in ("0", "2", "4")] + [f"enc.shear.{r}"])
                                           for lbl, r in [("Patch-local", "local"), ("Context, ft", "ft"), ("Control", "control"), ("No messages", "nomsg"), ("Encoder context", "encctx"), ("Conv 2x", "conv")]]))
        tr_tg = Table("per_time_tg", "Taylor–Green: error by time",
                      "rel-L1 % pooled over u, v, w and 8 test members, " + R.h("setup.tg_bits") + " bits per token. Bold: best in each column. Conv is better up to t = 30; the context models are better at t = 40 and t = 50.",
                      ["Model", "t = 0", "t = 20", "t = 30", "t = 40", "t = 50", "All"],
                      self._col_best_rows([(lbl, [f"enc.tg.t.{r}.{t}" for t in ("0", "20", "30", "40", "50")] + [f"enc.tg.{r}"])
                                           for lbl, r in [("Patch-local", "local"), ("Context, ft", "ft"), ("Control", "control"), ("No messages", "nomsg"), ("Encoder context", "encctx"), ("Conv tg16", "conv")]]))
        body = f'''<div class="prose">
<p>Encoder context adds {R.h("setup.ctx.enc_ctx_layers")} rounds of message passing between neighbouring patches before the quantizer, so each token can spend its bits on what its neighbours cannot predict. Against the steps-matched control it lowers the error by {R.h("enc.riemann.gain")} points on RiemannCurved, {R.h("enc.shear.gain")} on shear and {R.h("enc.tg.gain")} on Taylor–Green.</p>
<p>Capacity alone never helps: the same module without its cross-patch edges is worse than the control on all three datasets ({R.h("enc.riemann.nomsg", "%")}, {R.h("enc.shear.nomsg", "%")}, {R.h("enc.tg.nomsg", "%")}). The messages carry the gain: re-encoding the trained model with the messages removed changes {R.h("enc.msg.shear.codes_changed", "%")} of the shear codes and takes the error from {R.h("enc.msg.shear.with", "%")} to {R.h("enc.msg.shear.removed", "%")}; on Taylor–Green {R.h("enc.msg.tg.codes_changed", "%")} of codes change and the error goes from {R.h("enc.msg.tg.with", "%")} to {R.h("enc.msg.tg.removed", "%")} (diagnostic subsets: shear members {R.h("enc.window.shear.subset")}, Taylor–Green members {R.h("enc.window.tg.subset")}).</p>
<p>On RiemannCurved a {R.h("enc.riemann.wide_ratio", "×")} wider decoder gains only {R.h("enc.riemann.wide_gain.frozen")} (frozen) and {R.h("enc.riemann.wide_gain.ft")} (fine-tuned) points, and a bigger encoder matches the control ({R.h("enc.riemann.bigenc", "%")} vs {R.h("enc.riemann.control", "%")}). The remaining gap to native 2D Phaedra ({R.h("enc.riemann.encctx", "%")} vs {R.h("ctx.riemann.native", "%")}) is not closed by size in these runs.</p>
<p>Shear uses enc-ctx lr 1e-4. In the first shear run, at the RiemannCurved/Taylor–Green recipe (5e-4), the encoder-context module had collapsed to a constant feature shift at 35k steps; that run&#8217;s encoder-context arm recovered by the end ({R.h("enc.shear5e4.encctx", "%")}), while its no-message arm ended collapsed, at the control&#8217;s error ({R.h("enc.shear5e4.nomsg", "%")} vs {R.h("enc.shear.control", "%")}). Encoder-context tokens are no longer patch-local: a token depends on its 2-hop neighbourhood, which matters for refinement and streaming.</p>
</div>
{self.tab(arms)}
<div class="two">{self.tab(iso)}<div>{self.tab(tr_sh)}{self.tab(tr_tg)}</div></div>
<div class="fig-pair">
{self.fig("encctx_shear", "<b>Shear, member 3577, t = 4.</b> 3D renders: truth, conv 2x and the ft / control / no-message / encoder-context arms (enc-ctx lr 1e-4).", "3D shear renders of the encoder-context comparison")}
{self.fig("encctx_tg", "<b>Taylor–Green, member 9820, t = 50.</b> The same comparison at the last snapshot, where the patch graph beats conv.", "Taylor-Green t=50 renders of the encoder-context comparison")}
</div>'''
        return self.section("encctx", "4 · Context before the quantizer", "Encoder-side context, with controls", body)

    # ───────────────────────── 5. headline vs conv + error fields ─────────────────────────
    def headline(self):
        R, v = self.R, self.R.val

        def best_pair(a, b):
            va, vb = v(a), v(b)
            return (va is not None and vb is not None and va < vb), (va is not None and vb is not None and vb < va)
        rows = []
        for lbl, tok, bits, a, b, ratio, pa, pb, conv in [
                ("RiemannCurved 2D grid", "setup.riemann_tokens", "setup.bits", "enc.riemann.encctx", "ctx.riemann.native", "head.riemann.ratio", "params.riemann.total", "setup.params.native2d.total", "native 2D Phaedra"),
                ("Shear 3D grid", "setup.shear_tokens", "setup.bits", "enc.shear.encctx", "enc.shear.conv", "head.shear.ratio", "params.shear.total", "setup.params.conv2x.total", "conv 2x"),
                ("Taylor–Green 3D grid", "setup.tg_tokens", "setup.tg_bits", "enc.tg.encctx", "enc.tg.conv", "head.tg.ratio", "params.tg.total", "setup.params.convtg16.total", "conv tg16")]:
            ba, bb = best_pair(a, b)
            rows.append([Txt(lbl), Ref(tok), Ref(bits), Ref(a, best=ba, sub="encoder context"), Ref(b, best=bb, sub=conv), Ref(ratio), Ref(pa), Ref(pb)])
        ba, bb = best_pair("sweep.n16.gnn", "sweep.n16.tiled")
        rows.append([Txt("Cone 2D mesh, n_max 16"), Ref("sweep.n16.tokens"), Ref("setup.bits"), Ref("sweep.n16.gnn", best=ba, sub="patch-local"),
                     Ref("sweep.n16.tiled", best=bb, sub="tiled grids → 2D Phaedra"), Ref("head.cone.ratio"), Ref("setup.params.patch.tokenizer"), Ref("setup.params.native2d.total")])
        head = Table("headline", "Patch graph vs conv Phaedra at equal bits",
                     "rel-L1 %, best patch-graph model vs the conv tokenizer at the same tokens per field and bits per token (Cone: the budget-matched grid route, "
                     "whose token count differs slightly, see Table <a href='#tab-cone_sweep'>cone_sweep</a>; its 2D Phaedra is the multi-dataset pretrained model, "
                     f"not trained on Cone, and projection alone already costs {R.h('sweep.n16.tiled_interp', '%')} at n<sub>max</sub> 16). Ratio below 1: the patch graph is better.",
                     ["Data", "Tokens / field", "Bits / token", "Patch graph", "Conv", "Ratio", "Params, patch graph", "Params, conv"], rows)
        cav_ids = ["single_seed", "compute_unmatched", "tg_late_only", "not_patch_local", "enc_lr_differs", "grid_route_pretrained", "eval_subset", "fixed_rate"]
        cav = "".join(f"<li>{html.escape(self.cfg['caveats'][c])}</li>" for c in cav_ids if c in self.cfg["caveats"])
        ef_rows = []
        for s, lbl in [("shear_t4", "Shear, member 3577, t = 4"), ("tg_t20", "Taylor–Green, member 9820, t = 20"), ("tg_t50", "Taylor–Green, member 9820, t = 50")]:
            ef_rows.append(Group(lbl))
            for m, ml in [("conv", "Conv"), ("encctx", "Encoder context")]:
                other = "encctx" if m == "conv" else "conv"
                ef_rows.append([Txt(ml)] + [Ref(f"err.{s}.{m}.{q}", best=(v(f"err.{s}.{m}.{q}") is not None and v(f"err.{s}.{other}.{q}") is not None and v(f"err.{s}.{m}.{q}") < v(f"err.{s}.{other}.{q}")))
                                            for q in ("pooled", "ke", "om")] + [Ref(f"err.{s}.{m}.omtop")])
        ef = Table("error_fields", "Error fields on single snapshots",
                   "Shear at " + R.h("setup.bits") + " bits (" + R.h("setup.shear_tokens") + " tokens), Taylor–Green at " + R.h("setup.tg_bits") + " bits (" + R.h("setup.tg_tokens") + " tokens). "
                   "Velocity rel-L1 % pooled over u, v, w; kinetic energy rel-L1 %; vorticity rel-L2 %; share of the vorticity error that falls in the 10% of voxels with the largest |ω|.",
                   ["Model", "Velocity", "Kinetic energy", "Vorticity", "ω error in top-10% |ω|"], ef_rows)
        sp_rows = []
        for s, lbl in [("shear_t4", "Shear, t = 4"), ("tg_t20", "Taylor–Green, t = 20"), ("tg_t50", "Taylor–Green, t = 50")]:
            sp_rows.append(Group(lbl))
            labels = self.R.val(f"err.{s}.bands") or []
            for b in range(5):
                sp_rows.append([Txt(labels[b] if b < len(labels) else f"band {b}"), Ref(f"err.{s}.band_ratio.{b}"), Ref(f"err.{s}.band_net.{b}")])
        spec = Table("error_spectra", "Where the difference sits in wavenumber",
                     "Velocity-error energy per spherical wavenumber band (periodic FFT). Ratio = conv / encoder-context error energy in the band (above 1: conv worse). "
                     "Share = the band's percentage of the total conv − encoder-context difference (negative: the band goes against the total).",
                     ["Band", "Conv / encoder context", "Share of difference %"], sp_rows)
        body = f'''<div class="prose">
<p>Summing up §3 and §4 at equal bits and tokens: the patch graph with encoder context is better than conv on 3D shear and, pooled over time, on Taylor–Green, and worse on the 2D RiemannCurved grid, where encoder context closes {R.h("head.riemann.gap_closed", "%")} of the patch-local → conv gap. On the Cone mesh the comparison is against the grid route, which a conv tokenizer needs there.</p>
</div>
{self.tab(head)}
<div class="caveats"><h3>Caveats</h3><ul>{cav}</ul></div>
<h3 class="sub-h">Error-field analysis</h3>
<div class="prose">
<p>On shear the encoder-context model is better in every derived quantity (velocity, kinetic energy, vorticity), and a similar share of its vorticity error sits in the vortex cores ({R.h("err.shear_t4.encctx.omtop", "%")} vs {R.h("err.shear_t4.conv.omtop", "%")} in the top-10% |ω| voxels). Almost all of the difference lies above the token Nyquist wavenumber: the bands k ≥ 17 hold {R.h("err.shear_t4.band_net_hi", "%")} of the net difference, while k 9–16 goes slightly the other way ({R.h("err.shear_t4.band_net.2", "%")}). On Taylor–Green the picture flips with time: at t = 20 conv is better ({R.h("err.tg_t20.conv.pooled", "%")} vs {R.h("err.tg_t20.encctx.pooled", "%")}) in every band above k = 2 (conv / encoder-context energy {R.hr("err.tg_t20.band_ratio_hi.min", "err.tg_t20.band_ratio_hi.max")}); at t = 50 the encoder-context model wins ({R.h("err.tg_t50.encctx.pooled", "%")} vs {R.h("err.tg_t50.conv.pooled", "%")}), {R.h("err.tg_t50.band_net.3", "%")} of it from k 9–16.</p>
</div>
<div class="two">{self.tab(ef)}{self.tab(spec)}</div>
<div class="fig-pair">
{self.fig("err_shear_stats", "<b>Shear, member 3577, t = 4.</b> Error statistics of conv 2x and the encoder-context model.", "Error statistics for shear: conv versus encoder context")}
{self.fig("err_shear_volumes", "<b>Shear, t = 4.</b> Kinetic-energy (top) and vorticity (bottom) errors of conv 2x and the encoder-context model; right: their difference (red where conv is worse).", "3D error volumes for shear")}
</div>
<div class="fig-pair">
{self.fig("err_tg_t20_stats", "<b>Taylor–Green, t = 20.</b> Conv is better at this time.", "Error statistics for Taylor-Green at t=20")}
{self.fig("err_tg_t50_stats", "<b>Taylor–Green, t = 50.</b> The encoder-context model is better at this time.", "Error statistics for Taylor-Green at t=50")}
</div>'''
        return self.section("headline", "5 · The comparison that matters", "Patch graph vs conv Phaedra at equal bits", body)

    # ───────────────────────── 6. refinement ─────────────────────────
    def refinement(self):
        R, v = self.R, self.R.val
        strat = [("greedy", "Greedy: largest error drop per token"), ("maxerr", "Largest error first"), ("thrD", "Split while patch error > threshold"),
                 ("grad_h", "Field gradient × patch size (no decoding needed)"), ("bfos", "Best nested partition (optimal pruning)")]
        rows = []
        for set_, lbl in [("zs16", "One model (trained at n_max 16) at every patch size"), ("perlevel", "One model per patch size (finest-level rule)")]:
            rows.append(Group(lbl))
            rows.append([Txt("Uniform patch size", sub="tokens per item"), Ref(f"ref.{set_}.uniform.3"), Ref(f"ref.{set_}.uniform.2"), Ref(f"ref.{set_}.uniform.1p5"), Ref(f"ref.{set_}.err.uniform")])
            for s, sl in strat:
                errs = {k: v(f"ref.{set_}.err.{k}") for k, _ in strat}
                emin = min(x for x in errs.values() if x is not None) if any(x is not None for x in errs.values()) else None
                rows.append([Txt(sl)] + [Ref(f"ref.{set_}.{s}.{lv}", post="×") for lv in ("3", "2", "1p5")] + [Ref(f"ref.{set_}.err.{s}", best=(errs[s] is not None and errs[s] == emin))])
        tb = Table("refinement", "Adaptive refinement simulation on the Cone",
                   "Rate to reach a target error, relative to uniform patches (uniform row: tokens per item), and the error at the n<sub>max</sub>-128 budget of "
                   + R.h("ref.budget") + " tokens per item. Rates include the tree side information. 8 test items; patch-local decoder.",
                   ["Strategy", "Rate to 3%", "Rate to 2%", "Rate to 1.5%", "Error at the n_max-128 budget"], rows)
        body = f'''<div class="prose">
<p>The sweep trees are nested, so each coarse patch can be split into its finer sub-patches. Each strategy starts from the 512-point patches and refines one patch at a time; the rate counts tokens plus the bits to send the tree. With one model at every patch size, greedy refinement reaches 1.5–3% at {R.hr("ref.zs16.greedy.min", "ref.zs16.greedy.max", "×")} the uniform rate (all error-driven rules: greedy, largest error first, threshold and optimal pruning, {R.hr("ref.zs16.errdriven.min", "ref.zs16.errdriven.max", "×")}), and greedy, largest-error-first and threshold rules all land within a few percent of the optimal partition. The gradient rule, which needs no decoding, costs {R.hr("ref.zs16.gradh_extra.min", "ref.zs16.gradh_extra.max", "%")} more rate than greedy.</p>
<p>With a model trained at each patch size the uniform baseline is much stronger: refinement still needs {R.h("ref.perlevel.greedy.2")}× the rate at 2% and {R.h("ref.perlevel.greedy.1p5")}× at 1.5%, but gives no saving at 3% ({R.h("ref.perlevel.greedy.3")}×). At the {R.h("ref.budget")}-token budget it lowers the error from {R.h("ref.perlevel.err.uniform", "%")} to {R.h("ref.perlevel.err.greedy", "%")} ({R.h("ref.coarsest.err.greedy", "%")} when each patch uses the coarsest-level model that has it as a leaf).</p>
<p class="muted">This is a simulation: per-leaf errors come from the patch-local decoder and are added up, so it ignores that a context decoder couples neighbours. A real refiner on the unified model is still to be built.</p>
</div>
{self.tab(tb)}
<div class="fig-pair">
{self.fig("refine_rd", "<b>Error vs rate for each strategy.</b> Top: one model per patch size (finest-level rule, left; coarsest-level rule, right). Bottom left: best model per patch (oracle, model bits charged). Bottom right: the n<sub>max</sub>-16 model at every size. Circles: uniform patch sizes.", "Adaptive refinement: error against rate for each strategy and model set")}
{self.fig("refine_partition", "<b>Partitions at the uniform-n<sub>max</sub>-128 rate</b> on Cone item 639 with the n<sub>max</sub>-16 model at every size: uniform, greedy, gradient rule. Rows: wake, near body, near-body error, points per token.", "Adaptive partitions of the Cone mesh chosen by the refinement strategies")}
</div>'''
        return self.section("refinement", "6 · Spending tokens where they matter", "Adaptive refinement simulation", body)

    # ───────────────────────── 7. zero-shot ─────────────────────────
    def zeroshot(self):
        R, v = self.R, self.R.val
        cont = Table("zeroshot_continuous", "Zero-shot transfer of the continuous patch GNN",
                     "Unquantized patch GNN (no fixed bit rate), one snapshot and one field per target: RiemannCurved ρ, Cone ρ, NASA-CRM Cp. "
                     "Data-free = trained only on random synthetic fields.",
                     ["Target", "Tokens", "Data-free", "Trained on shear"],
                     [[Txt("RiemannCurved 2D grid"), Ref("zs.cont.riemann.tokens"), Ref("zs.cont.riemann.datafree", best=True), Ref("zs.cont.riemann.shear")],
                      [Txt("Cone 2D mesh"), Ref("zs.cont.cone.tokens"), Ref("zs.cont.cone.datafree", best=True), Ref("zs.cont.cone.shear")],
                      [Txt("NASA-CRM 3D surface"), Ref("zs.cont.crm.tokens"), Ref("zs.cont.crm.datafree", best=True), Ref("zs.cont.crm.shear")]])
        d3 = Table("zeroshot_2d_to_3d", "A quantized 2D model on 3D shear",
                   "The RiemannCurved models applied to 3D shear, 8 test members × t 0, 2, 4, rel-L1 % pooled over u, v, w.",
                   ["Method", "Tokens / field", "rel-L1 %"],
                   [Group("Trained on shear (in-domain)"),
                    [Txt("Conv 2x"), Ref("setup.shear_tokens"), Ref("zs.3d.conv")],
                    [Txt("Patch tokenizer, patch-local"), Ref("setup.shear_tokens"), Ref("zs.3d.shear_gnn")],
                    Group("Reference"),
                    [Txt("Exact 2³ block means (unquantized)"), Txt("–"), Ref("zs.3d.block_means")],
                    Group("RiemannCurved 2D model, zero-shot"),
                    [Txt("Patch-local, direct on 2³ patches"), Ref("setup.shear_tokens"), Ref("zs.3d.local_direct")],
                    [Txt("Context + fine-tuned, direct on 2³ patches"), Ref("zs.3d.ctx_direct.tokens"), Ref("zs.3d.ctx_direct")],
                    [Txt("Same, mixer off"), Ref("setup.shear_tokens"), Ref("zs.3d.mixer_off")],
                    [Txt("Context + fine-tuned, 4×4 patches on z-slices"), Ref("zs.3d.ctx_slices.tokens"), Ref("zs.3d.ctx_slices", best=True)],
                    [Txt("Patch-local, 4×4 patches on z-slices"), Ref("zs.3d.ctx_slices.tokens"), Ref("zs.3d.local_slices")]])
        body = f'''<div class="prose">
<p>Unquantized, a patch GNN trained only on random synthetic fields transfers to a 2D grid, a 2D mesh and a 3D surface better than the same GNN trained on real shear data (Table <a href="#tab-zeroshot_continuous">zeroshot_continuous</a>). The quantized tokenizers are per-dataset models, and the one cross-dimension test fails: the RiemannCurved context model applied directly to 2³ patches of 3D shear reaches {R.h("zs.3d.ctx_direct", "%")}, worse than sending each block's exact mean ({R.h("zs.3d.block_means", "%")}). Two things break: the 2D encoder has no within-patch structure along z, and the mixer fails on the 3D patch graph (turning it off improves the result to {R.h("zs.3d.mixer_off", "%")}). Applied slice by slice with half the tokens, the same model gets {R.h("zs.3d.ctx_slices", "%")}. The unified model therefore trains on 3D data directly.</p>
</div>
<div class="two">{self.tab(cont)}{self.tab(d3)}</div>
{self.fig("zeroshot3d", "<b>Shear, member 3577, t = 4.</b> Truth, conv 2x, the shear-trained patch tokenizer, and the RiemannCurved model applied directly in 3D and on z-slices.", "3D shear renders: in-domain models versus the 2D model applied zero-shot")}'''
        return self.section("zeroshot", "7 · Transfer", "Zero-shot transfer", body)

    # ───────────────────────── 8. speed ─────────────────────────
    def _speed_value(self, nid):
        """A number's value without marking it as shown on the page."""
        r = self.res.get(nid)
        return r["value"] if r["status"] == "ok" else None

    def _speed_sdpa_check(self, sp):
        """True if, for every conv model in the v2 run, the old attention fails under a fused-only restriction and the
        fixed one runs (both precisions recorded). Returns (ok, html span with the source)."""
        data = self.res.load_json(self.res.path(sp["v2_summary"]))
        ent = data.get("attention", {}).get("sdpa", [])
        checks = [(e.get("runner"), q, str(e[q].get("old_fused_only", "")).startswith("FAILS"), e[q].get("fixed_fused_only") == "ok")
                  for e in ent for q in ("fp32", "bf16") if q in e]
        ok = bool(checks) and all(a and b for _, _, a, b in checks)
        title = f"{self.res.rel(self.res.path(sp['v2_summary']))} :: attention → sdpa → [*] → fp32 / bf16 → old_fused_only, fixed_fused_only"
        span = self.R.hsrc(f"{len(ent)} conv models, fp32 and bf16", title)
        if not ok:
            self.pending.append(dict(item="speed: SDPA dispatch check", why="old path did not fail / fixed path did not run under the fused-only restriction for every conv"))
        return ok, span

    def _speed_guards(self, guards):
        """Static sentences that rest on a direction in the data: list the ones the data no longer supports."""
        bad = []
        for nid, cond, what in guards:
            v = self._speed_value(nid)
            if v is None or not cond(v):
                bad.append(what)
        if bad:
            self.pending.append(dict(item="speed: text vs data", why="; ".join(bad)))
        return bad

    def _speed_code_state(self, sp):
        """Check the attention code the text describes (3D fix present, 2D change reverted). Returns (html, all_ok)."""
        items, ok_all = [], True
        for cs in sp.get("code_state", []):
            p = self.res.path(cs["path"])
            if not p.exists():
                ok_all = False
                items.append(f"{html.escape(cs['label'])}: file missing (<code>{html.escape(str(p))}</code>)")
                self.pending.append(dict(item=f"code state: {cs['label']}", why=f"{p} missing"))
                continue
            info = self.res.file_info(p)
            found = re.search(cs["pattern"], self.res.load_text(p)) is not None
            ok = found == (cs["expect"] == "present")
            ok_all &= ok
            state = "has" if found else "does not have"
            title = f"{info['path']} (sha256 {info['sha256']}, modified {info['mtime']}) :: /{cs['pattern']}/ {'found' if found else 'not found'}"
            items.append(f'{html.escape(cs["label"])} {state} the <code>.contiguous()</code> call '
                         f'({self.R.hsrc(Path(info["path"]).name + ", modified " + info["mtime"], title)})' + ("" if ok else ' <span class="pill gap">unexpected</span>'))
            if not ok:
                self.pending.append(dict(item=f"code state: {cs['label']}", why=f"expected pattern {cs['expect']}, found {found}"))
        return "; ".join(items), ok_all

    def _speed_dispatch(self, sp, runner, prec):
        """Which fused SDPA kernel the fixed conv attention dispatched in the v2 run (from speed_summary.json)."""
        data = self.res.load_json(self.res.path(sp["v2_summary"]))
        for e in data.get("attention", {}).get("sdpa", []):
            if e.get("runner") == runner and prec in e:
                ops = e[prec].get("fixed_ops", {})
                kind = ("flash" if any("flash_attention" in k for k in ops) else
                        "memory-efficient" if any("efficient_attention" in k for k in ops) else "math (not fused)")
                title = f"{self.res.rel(self.res.path(sp['v2_summary']))} :: attention → sdpa → {{runner: {runner}}} → {prec} → fixed_ops"
                return kind, self.R.hsrc(f"{kind} kernel", title)
        return None, '<span class="pending-inline">not recorded</span>'

    def _speed_winner(self, conv_x_id, gnn_x_id):
        """(winner, id) of a conv-vs-GNN time ratio pair: the side whose speed-up is >= 1."""
        r = self.res.get(conv_x_id)
        v = r["value"] if r["status"] == "ok" else None
        if v is None:
            return None, conv_x_id
        return ("conv", conv_x_id) if v >= 1 else ("GNN", gnn_x_id)

    def _speed_x_cell(self, conv_x_id, gnn_x_id, **kw):
        w, nid = self._speed_winner(conv_x_id, gnn_x_id)
        if w is None:
            return Txt("pending", pill="pend")
        return self.R.mix(f"{w} ", (nid, "×"), **kw)

    def _speed_register_per_batch(self, sp):
        """Register GNN-vs-conv time ratios at every common batch size (bf16) from raw_v2.json records."""
        raw_p = self.res.path(sp["v2_raw"])
        raw = self.res.load_json(raw_p)
        recs = raw.get("records", [])
        out = {}
        for c, cc in sp["cases"].items():
            bs = {fam: sorted(r["B"] for r in recs if r["runner"] == cc[fam] and r["prec"] == "bf16") for fam in ("conv", "gnn")}
            common = [b for b in bs["conv"] if b in bs["gnn"]]
            out[c] = common
            for b in common:
                for fam in ("conv", "gnn"):
                    for q in ("enc", "dec"):
                        self.res.add(f"speed.pb.{c}.{fam}.B{b}.{q}_s", dict(
                            json=sp["v2_raw"], key=["records", {"runner": cc[fam], "prec": "bf16", "B": b}, f"{q}_s"], fmt=".5f",
                            desc=f"Speed v2 raw, {cc[fam]}, bf16, B={b}: {q}ode time per call", units="s"))
                for q in ("enc", "dec"):
                    frm = {"c": f"speed.pb.{c}.conv.B{b}.{q}_s", "g": f"speed.pb.{c}.gnn.B{b}.{q}_s"}
                    self.res.add(f"speed.pb.{c}.{q}.B{b}.conv_x", {"expr": "g / c", "from": frm, "fmt": ".2f", "units": "×",
                                 "desc": f"{c}, bf16, B={b}, {q}ode: GNN time / conv time (> 1: conv faster)"})
                    self.res.add(f"speed.pb.{c}.{q}.B{b}.gnn_x", {"expr": "c / g", "from": frm, "fmt": ".2f", "units": "×",
                                 "desc": f"{c}, bf16, B={b}, {q}ode: conv time / GNN time (> 1: GNN faster)"})
        return out

    def _speed_pb_phrase(self, c, common):
        """Plain summary of who is faster at which batch sizes, from the per-batch ratios (encode and decode)."""
        pats = {}
        for q in ("enc", "dec"):
            seq = [(b, self._speed_winner(f"speed.pb.{c}.{q}.B{b}.conv_x", f"speed.pb.{c}.{q}.B{b}.gnn_x")[0]) for b in common]
            if not seq or any(w is None for _, w in seq):
                pats[q] = "not measured"
                continue
            if len({w for _, w in seq}) == 1:
                pats[q] = f"{seq[0][1]} faster at every batch size tested, {seq[0][0]} to {seq[-1][0]}"
                continue
            switches = [i for i in range(1, len(seq)) if seq[i][1] != seq[i - 1][1]]
            if len(switches) == 1:
                i = switches[0]
                lo = f"batch {seq[0][0]}" if i == 1 else f"batches {seq[0][0]}–{seq[i - 1][0]}"
                pats[q] = f"{seq[0][1]} faster at {lo}, {seq[i][1]} from batch {seq[i][0]} up"
            else:
                pats[q] = "; ".join(f"B{b} {w}" for b, w in seq)
        if pats["enc"] == pats["dec"]:
            return f"{pats['enc']}, encode and decode"
        return f"encode: {pats['enc']}; decode: {pats['dec']}"

    def _speed_register_spread(self, sp, data):
        """Node-to-node spread (second node / this run, B=1): ranges over the launch-bound cases' rows and the rest."""
        model_case = {r["model"]: r["case"] for r in data.get("rows", [])}
        small = set(sp.get("launch_bound_cases", []))
        groups = {"small_bf16": [], "small_fp": [], "large": []}
        for j, e in enumerate((data.get("spread") or [{}])[0].get("ratios", [])):
            model, prec = e[0], e[1]
            case = model_case.get(model)
            if case is None:
                continue
            g = ("small_bf16" if prec == "bf16" else "small_fp") if case in small else "large"
            for col, q in ((2, "enc"), (3, "dec")):
                nid = f"speed.spread.r{j}.{q}"
                self.res.add(nid, dict(json=self.cfg["speed"]["v2_summary"], key=["spread", 0, "ratios", j, col], fmt=".2f", units="ratio",
                                       desc=f"Second-node / main-run time at B=1: {model}, {prec}, {q}ode"))
                groups[g].append(nid)
        for g, ids in groups.items():
            if not ids:
                continue
            frm = {f"x{k}": nid for k, nid in enumerate(ids)}
            args = ", ".join(frm)
            for f in ("min", "max"):
                self.res.add(f"speed.spread.{g}.{f}", dict(expr=f"{f}({args})", **{"from": frm}, fmt=".2f", units="ratio",
                                                            desc=f"Second-node / main-run B=1 time ratio, {g} rows ({len(ids)} values): {f}"))
        if groups["small_bf16"]:
            self.res.add("speed.spread.small_bf16.faster_max", dict(expr="100 * (1 - a)", **{"from": {"a": "speed.spread.small_bf16.min"}}, fmt=".0f", units="%",
                                                                    desc="Launch-bound bf16 rows: most faster on the second node"))
            self.res.add("speed.spread.small_bf16.faster_min", dict(expr="100 * (1 - a)", **{"from": {"a": "speed.spread.small_bf16.max"}}, fmt=".0f", units="%",
                                                                    desc="Launch-bound bf16 rows: least faster on the second node"))

    def _speed_check_pairs(self, sp, data):
        """The headline entries must equal the named rows' B=1 times (guards the case -> model pairing in the YAML)."""
        bad = []
        rows = {(r["model"], r["prec"]): r for r in data.get("rows", [])}
        for c, cc in sp["cases"].items():
            for fam, key in (("conv", "conv"), ("gnn", "gnn"), ("conv_old", "conv")):
                model = cc[key] + (" [old attn]" if fam == "conv_old" else "")
                r = rows.get((model, "bf16"))
                for q in ("enc", "dec"):
                    hr = self.res.get(f"speed.hl.{c}.b1_{q}.{fam}")
                    hv = hr["value"] if hr["status"] == "ok" else None
                    if r is None or hv is None or abs(r["b1"][f"{q}_ms"] - hv) > 1e-9:
                        bad.append(f"{c} {fam} {q}")
        if bad:
            self.pending.append(dict(item="speed headline pairing", why="headline entries do not match the named rows: " + ", ".join(bad)))
        return bad

    def speed(self):
        R = self.R
        sp = self.cfg.get("speed", {})
        p = self.res.path(sp.get("v2_summary", "renders/speed_benchmark/v2/speed_summary.json"))
        if not p.exists():
            self.pending.append(dict(item="Speed benchmark v2 (patch graph vs conv, fixed attention)", why=f"{self.res.rel(p)} does not exist yet"))
            body = f'''<div class="pending-box"><span class="pill pend">Pending</span>
<p>The GNN-vs-conv speed comparison waits for benchmark v2 (<code>{html.escape(self.res.rel(p))}</code>). Version 1 is not used anywhere on this page: {html.escape(sp.get("note", ""))}</p></div>'''
            return self.section("speed", "8 · Cost", "Speed", body)
        data = self.res.load_json(p)
        info = self.res.file_info(p)
        cases = sp["cases"]
        bad_pairs = self._speed_check_pairs(sp, data)
        common = self._speed_register_per_batch(sp)
        self._speed_register_spread(sp, data)

        # ---- headline: conv vs GNN, bf16, batch 1 and best batch ----
        rows = []
        for c, cc in cases.items():
            rows.append(Group(f"{cc['label']}: {cc['conv_label']} vs {cc['gnn']} ({R.t(f'speed.tok.{c}')} tokens / field)",
                              html_text=f"{html.escape(cc['label'])}: {html.escape(cc['conv_label'])} vs {html.escape(cc['gnn'])} ({R.h(f'speed.tok.{c}')} tokens / field)"))
            rows.append([Txt("Batch 1", sub="ms per call"), Ref(f"speed.hl.{c}.b1_enc.conv"), Ref(f"speed.hl.{c}.b1_enc.gnn"),
                         self._speed_x_cell(f"speed.hl.{c}.b1_enc.conv_x", f"speed.hl.{c}.b1_enc.gnn_x"),
                         Ref(f"speed.hl.{c}.b1_dec.conv"), Ref(f"speed.hl.{c}.b1_dec.gnn"),
                         self._speed_x_cell(f"speed.hl.{c}.b1_dec.conv_x", f"speed.hl.{c}.b1_dec.gnn_x")])
            best = [Txt("Best batch", sub="ms per field")]
            for q in ("enc", "dec"):
                for fam in ("conv", "gnn"):
                    best.append(Ref(f"speed.hl.{c}.best_{q}.{fam}", **R.subkw("batch ", (f"speed.hl.{c}.best_{q}.{fam}_B",))))
                best.append(self._speed_x_cell(f"speed.hl.{c}.best_{q}.conv_x", f"speed.hl.{c}.best_{q}.gnn_x"))
            rows.append(best)
        hl_notes = [f'RiemannCurved: the conv column is the native 2D Phaedra with the attention change, which was reverted on {html.escape(sp.get("revert_date", ""))}. '
                    f'Against the deployed (old-attention) 2D code the patch graph is {R.h("speed.hl.riemann.b1_enc.old_gnn_x", "×")} / {R.h("speed.hl.riemann.b1_dec.old_gnn_x", "×")} '
                    f'faster at batch 1 and {R.h("speed.hl.riemann.best_enc.old_gnn_x", "×")} / {R.h("speed.hl.riemann.best_dec.old_gnn_x", "×")} at the best batch (encode / decode; '
                    f'<a href="#attn-fix">attention fix</a>).']
        if bad_pairs:
            hl_notes.append('<span class="pill gap">check</span> The headline entries do not match the named rows: ' + html.escape(", ".join(bad_pairs)) + ".")
        head = Table("speed_headline", "Encode and decode time, conv vs patch graph (bf16)",
                     "GPU wall time on one RTX 4090, median of repeated calls. Batch 1: ms per call. Best batch: ms per field at the batch "
                     "with the highest throughput, chosen separately for each model (batch size under the value). Conv = for the 3D grids the current "
                     "code with the fixed attention, for RiemannCurved the native 2D Phaedra with the since-reverted 2D change (see the note); "
                     "patch graph = the case's encoder-context model. Faster = ratio of the two times.",
                     ["Setting", "Encode: conv", "Encode: patch graph", "Encode: faster", "Decode: conv", "Decode: patch graph", "Decode: faster"],
                     rows, notes=hl_notes)

        # ---- per batch size ----
        allb = sorted({b for bl in common.values() for b in bl})
        pb_rows = []
        for c, cc in cases.items():
            for q, ql in (("enc", "encode"), ("dec", "decode")):
                row = [Txt(f"{cc['label'].split(' (')[0]}, {ql}")]
                for b in allb:
                    row.append(self._speed_x_cell(f"speed.pb.{c}.{q}.B{b}.conv_x", f"speed.pb.{c}.{q}.B{b}.gnn_x") if b in common[c] else Txt("–"))
                pb_rows.append(row)
        pb = Table("speed_per_batch", "Who is faster at each batch size (bf16)",
                   f"Time ratio of the same two models at the same batch size (from <code>{html.escape(self.res.rel(self.res.path(sp['v2_raw'])))}</code>); "
                   "– = that batch size was not run for both models. RiemannCurved conv = the native 2D Phaedra with the since-reverted 2D attention change, as in the headline table.",
                   ["Case"] + [f"B = {b}" for b in allb], pb_rows)
        pb_text = "; ".join(f"{cc['label'].split(' (')[0]}: {self._speed_pb_phrase(c, common[c])}" for c, cc in cases.items())

        # ---- meshes and surfaces ----
        mrows = []
        for m, mm in sp["meshes"].items():
            mrows.append([Txt(mm["label"], sub=mm["model"]), Ref(f"speed.mesh.{m}.tok", **R.subkw((f"speed.mesh.{m}.pts",), " points")),
                          Ref(f"speed.mesh.{m}.b1_enc_ms"), Ref(f"speed.mesh.{m}.b1_dec_ms"),
                          Ref(f"speed.mesh.{m}.enc_tps_scaled", **R.subkw("batch ", (f"speed.mesh.{m}.enc_B",))),
                          Ref(f"speed.mesh.{m}.dec_pps_scaled", **R.subkw("batch ", (f"speed.mesh.{m}.dec_B",)))])
        note_title = src_str(self.res.get("speed.mesh.cone16.note"))
        mesh_note = ("Batches on a mesh are item-major (all fields of one test item, then the next), and batch 1 is one field of the first item. "
                     "The best batch is the one with the most tokens/s (encode) or points/s (decode); counted in fields per second it mixes items of "
                     "different sizes and can come out below batch 1 ("
                     + R.hsrc("on the Cone the batch of 16 contains the 301k-point item", note_title)
                     + "). Mesh throughput is therefore given in tokens/s and points/s, never fields/s.")
        mesh = Table("speed_meshes", "Meshes and surfaces: patch graph throughput (bf16)",
                     "No conv tokenizer runs on a mesh; the conv route interpolates to grids first (CPU cost below). Tokens and points per field "
                     "are those of the first test item (batch 1).",
                     ["Data", "Tokens / field", "Encode ms, batch 1", "Decode ms, batch 1", "Encode, best: k tokens / s", "Decode, best: M points / s"],
                     mrows, notes=[mesh_note])

        # ---- attention fix: inference and training ----
        _, disp2d = self._speed_dispatch(sp, cases["riemann"]["conv"], "bf16")
        k_sh, disp_sh = self._speed_dispatch(sp, cases["shear"]["conv"], "bf16")
        k_tg, disp_tg = self._speed_dispatch(sp, cases["tg"]["conv"], "bf16")
        disp3d = disp_sh if k_sh == k_tg else f"{disp_sh} (conv 2x) and the {disp_tg} (conv tg16)"
        sdpa_ok, sdpa_span = self._speed_sdpa_check(sp)
        gt1, lt1 = (lambda v: v >= 1), (lambda v: v < 1)
        guards = [("speed.hl.shear.b1_enc.conv_x", gt1, "shear B=1 encode: conv not faster"), ("speed.hl.shear.b1_dec.conv_x", gt1, "shear B=1 decode: conv not faster"),
                  ("speed.hl.tg.best_enc.conv_x", gt1, "TG best-batch encode: conv not faster"), ("speed.hl.tg.best_dec.conv_x", gt1, "TG best-batch decode: conv not faster"),
                  ("speed.hl.riemann.best_enc.gnn_x", gt1, "2D best-batch encode: GNN not faster"), ("speed.hl.riemann.best_dec.gnn_x", gt1, "2D best-batch decode: GNN not faster"),
                  ("speed.hl.tg.b1_enc.gnn_x", gt1, "TG B=1 encode: GNN not faster"), ("speed.hl.tg.b1_dec.gnn_x", gt1, "TG B=1 decode: GNN not faster"),
                  ("speed.train.native2d.x", lt1, "2D training step not slower with the change"), ("speed.attn.native2d.fp32.b1_enc.x", lt1, "2D fp32 encode not slower"),
                  ("speed.attn.native2d.fp32.b1_dec.x", lt1, "2D fp32 decode not slower"), ("speed.attn.native2d.enc_ms.x", gt1, "2D bf16 encode not faster"),
                  ("speed.attn.native2d.dec_ms.x", gt1, "2D bf16 decode not faster"),
                  ("speed.spread.hl.tg.enc.gnn_x", gt1, "second node: TG B=1 encode GNN not faster"), ("speed.spread.hl.tg.dec.gnn_x", gt1, "second node: TG B=1 decode GNN not faster")]
        guard_bad = self._speed_guards(guards)
        old_larger = all((self._speed_value(f"speed.hl.riemann.{s}.old_gnn_x") or 0) > (self._speed_value(f"speed.hl.riemann.{s}.gnn_x") or 0)
                         for s in ("b1_enc", "b1_dec", "best_enc", "best_dec"))
        code_html, code_ok = self._speed_code_state(sp)
        rev = sp.get("revert_date", "")
        inf_rows = []
        for m, lbl, sub in (("conv2x", "Conv 2x, shear 64³", None), ("convtg16", "Conv tg16, Taylor–Green 32³", None),
                            ("native2d", "Native 2D Phaedra, RiemannCurved 128²", f"2D change reverted {rev}")):
            inf_rows.append([Txt(lbl, sub=sub),
                             R.mix((f"speed.attn.{m}.old.enc_ms",), " → ", (f"speed.attn.{m}.fixed.enc_ms",)),
                             R.mix((f"speed.attn.{m}.old.dec_ms",), " → ", (f"speed.attn.{m}.fixed.dec_ms",)),
                             R.mix((f"speed.attn.{m}.enc_ms.x", "×"), " / ", (f"speed.attn.{m}.dec_ms.x", "×")),
                             R.mix((f"speed.attn.{m}.best_enc.x", "×"), " / ", (f"speed.attn.{m}.best_dec.x", "×")),
                             R.mix((f"speed.attn.{m}.old.enc_mib",), " → ", (f"speed.attn.{m}.fixed.enc_mib",))])
        inf = Table("attn_fix_inference", "Conv attention fix: inference (bf16)",
                    "Old attention (the pre-fix forward, swapped in at run time) → with the change (the current code for the 3D convs; the 2D change was "
                    "reverted, so for the native 2D Phaedra the old time is the deployed one), same job and weights. Speed-up = old time / new time "
                    "(below 1: slower). Best batch: time per field at each version's own best batch. Memory: working memory of the encode call.",
                    ["Model", "Encode ms, batch 1", "Decode ms, batch 1", "Speed-up, batch 1 (enc / dec)", "Speed-up, best batch (enc / dec)", "Encode MiB, batch 1"],
                    inf_rows)
        tr_rows = []
        for m, lbl, sub in (("conv2x", "Conv 2x, shear 64³", None), ("conv16", "Conv 16³ A, shear 64³", None),
                            ("convtg16", "Conv tg16, Taylor–Green 32³", None), ("native2d", "Native 2D Phaedra AE_FSQ_4x4", f"2D change reverted {rev}")):
            tr_rows.append([Txt(lbl, sub=sub), Ref(f"speed.train.{m}.B"),
                            R.mix((f"speed.train.{m}.old.step_ms",), " → ", (f"speed.train.{m}.fixed.step_ms",)),
                            Ref(f"speed.train.{m}.x", post="×"),
                            R.mix((f"speed.train.{m}.old.peak_gib",), " → ", (f"speed.train.{m}.fixed.peak_gib",))])
        tr = Table("attn_fix_training", "Conv attention fix: training step (bf16)",
                   "Forward + backward + optimizer step under bf16 autocast (as accelerate runs it), the config's per-GPU batch, same initial weights. "
                   "Peak = maximum allocated memory during forward and backward, measured before the optimizer state exists.",
                   ["Model", "Batch", "Step ms, old → new", "Speed-up", "Peak GiB, old → new"], tr_rows)

        # ---- full table (every run of v2) ----
        mesh_cases = set(sp["meshes"])
        labels = {c: cc["label"] for c, cc in cases.items()} | {m: mm["label"] for m, mm in sp["meshes"].items()}
        frows, last = [], None
        for i, r in enumerate(data.get("rows", [])):
            if r.get("case") != last:
                frows.append(Group(labels.get(r.get("case"), str(r.get("case")))))
                last = r.get("case")
            base = f"speed.v2.{i}"
            def add(suffix, key, fmt, desc, units=""):
                self.res.add(base + suffix, dict(json=sp["v2_summary"], key=["rows", i] + key, fmt=fmt, desc=f"{r.get('model')}, {r.get('prec')}: {desc}", units=units))
            add(".tok", ["tokens_per_field_B1"], ",", "tokens / field (B=1)", "tokens")
            add(".enc_ms", ["b1", "enc_ms"], ".2f", "encode ms, B=1", "ms")
            add(".dec_ms", ["b1", "dec_ms"], ".2f", "decode ms, B=1", "ms")
            add(".enc_B", ["best_enc", "B"], ",", "best encode batch (most tokens / s)", "fields")
            add(".dec_B", ["best_dec", "B"], ",", "best decode batch (most points / s)", "fields")
            add(".enc_tps", ["best_enc", "tokens_per_s"], ",.0f", "encode tokens / s at the best batch", "tokens / s")
            add(".dec_pps", ["best_dec", "points_per_s"], ",.0f", "decode points / s at the best batch", "points / s")
            self.res.add(base + ".enc_ktps", dict(expr="v / 1000", **{"from": {"v": base + ".enc_tps"}}, fmt=",.0f", units="k tokens / s", desc="encode k tokens / s, best batch"))
            self.res.add(base + ".dec_mpps", dict(expr="v / 1000000", **{"from": {"v": base + ".dec_pps"}}, fmt=".2f", units="M points / s", desc="decode M points / s, best batch"))
            if r.get("case") in mesh_cases:
                es, ds = R.subkw("batch ", (base + ".enc_B",), " †"), R.subkw("batch ", (base + ".dec_B",), " †")
            else:
                add(".enc_fps", ["best_enc", "samples_per_s"], ".1f", "encode fields / s at the best batch", "fields / s")
                add(".dec_fps", ["best_dec", "samples_per_s"], ".1f", "decode fields / s at the best batch", "fields / s")
                es = R.subkw("batch ", (base + ".enc_B",), " · ", (base + ".enc_fps",), " fields/s")
                ds = R.subkw("batch ", (base + ".dec_B",), " · ", (base + ".dec_fps",), " fields/s")
            frows.append([Txt(str(r.get("model")), sub=str(r.get("prec"))), Ref(base + ".tok"), Ref(base + ".enc_ms"), Ref(base + ".dec_ms"),
                          Ref(base + ".enc_ktps", **es), Ref(base + ".dec_mpps", **ds)])
        full = Table("speed_v2", "Every run of benchmark v2",
                     f"All models and precisions of the one v2 job. fp32 = torch defaults (cuDNN convolutions on TF32), tf32 = TF32 matmuls too, "
                     f"bf16 = autocast. [old attn] = the pre-fix conv attention: a reference for the 3D convs, but the deployed code for the native 2D "
                     f"Phaedra, whose attention change was reverted on {html.escape(sp.get('revert_date', ''))} (its unmarked rows measure code no longer deployed). "
                     f"Best = the batch with the most tokens/s (encode) or "
                     f"points/s (decode); for grids the fields/s at that batch is under the value. Source: <code>{html.escape(info['path'])}</code> ({info['mtime']}).",
                     ["Model", "Tokens / field", "Encode ms, batch 1", "Decode ms, batch 1", "Encode, best: k tokens / s", "Decode, best: M points / s"],
                     frows, notes=["† Mesh rows: throughput in tokens/s and points/s only; fields/s at the best batch mixes item sizes and can be "
                                   "lower than at batch 1 (see the mesh table's note)."])

        # ---- cached PoU and the Cone grid route ----
        pou = data.get("pou", [])
        n_ident = sum(1 for e in pou if e.get("identical") is True and e.get("status") == "ok")
        ident = R.hsrc(f"{n_ident} of {len(pou)}", f"{self.res.rel(p)} :: pou[*].identical == true and pou[*].status == 'ok'")
        cav_items = "".join(f"<li>{self._fill(t)[1]}</li>" for t in sp.get("caveats", []))
        eq = ("speed.attn.eq.convtg16.tok_pct", "speed.attn.eq.conv2x.tok_pct")
        eq_lo, eq_hi = sorted(eq, key=lambda i: self._speed_value(i) or 0)
        code_warn = "" if code_ok else ' <span class="pill gap">The code no longer matches this description; see the check below.</span>'

        body = f'''<div class="prose">
<p>Benchmark v2 times every tokenizer in one job on one node (job {R.h("speed.env.job")}, {R.h("speed.env.node")}, {R.h("speed.env.gpu")}, torch {R.h("speed.env.torch")}, CUDA {R.h("speed.env.cuda")}): GPU wall time with synchronisation, the median of at least 10 calls after warm-up, in inference mode. Encode takes a normalised field on the GPU to tokens; decode takes the token latents back to the field at every point. The patch graph's geometry (patches, kNN graph, PoU pairs) is CPU work outside these timings. The 3D conv models run the current code, with the fixed attention. The native 2D Phaedra was timed with the matching 2D attention change, which has since been reverted: its deployed code is the run's old-attention row (<a href="#attn-fix">attention fix</a>). No timing from version 1 of the benchmark is used on this page: {html.escape(sp.get("note", ""))}</p>
<p>In bf16, the deployed setting, the conv is faster on 3D shear ({R.h("speed.hl.shear.b1_enc.conv_x", "×")} encode, {R.h("speed.hl.shear.b1_dec.conv_x", "×")} decode at batch 1) and on Taylor–Green once batches are larger (best batch {R.h("speed.hl.tg.best_enc.conv_x", "×")} / {R.h("speed.hl.tg.best_dec.conv_x", "×")}). The patch graph is faster on the 2D grid (best batch {R.h("speed.hl.riemann.best_enc.gnn_x", "×")} encode, {R.h("speed.hl.riemann.best_dec.gnn_x", "×")} decode) and on Taylor–Green at batch 1 ({R.h("speed.hl.tg.b1_enc.gnn_x", "×")} / {R.h("speed.hl.tg.b1_dec.gnn_x", "×")}), where kernel-launch overhead dominates. By batch size: {html.escape(pb_text)}.</p>
</div>
{('<p class="pending-box"><span class="pill gap">Check</span> The data no longer supports: ' + html.escape("; ".join(guard_bad)) + ". Revise the text in <code>results_report.py</code>.</p>") if guard_bad else ""}
{self.tab(head)}
{self.tab(pb)}
<h3 class="sub-h">Meshes and surfaces</h3>
<div class="prose">
<p>On the Cone mesh the conv needs the grid route, and its CPU interpolation alone takes {R.h("speed.conegrid.cone16.grid_s", " s")} per test item against {R.h("speed.conegrid.cone16.gnn8_s", " s")} for the patch graph's geometry at n<sub>max</sub> 16 with 8 threads (about {R.h("speed.conegrid.cone16.gnn1_s", " s")} single-threaded, summed from the single-threaded steps): {R.h("speed.conegrid.cone16.x8", "×")} / {R.h("speed.conegrid.cone16.x1", "×")}, mean over the same 4 items.</p>
<p>Caching the PoU pairs in the joint-cache sidecars removes most of the patch graph's CPU cost. Per item, the geometry drops from {R.hr("speed.pou.cone.live_min", "speed.pou.cone.live_max", " s")} to {R.hr("speed.pou.cone.warm_min", "speed.pou.cone.warm_max", " s")} on the Cone ({R.hr("speed.pou.cone.x_min", "speed.pou.cone.x_max", "×")} less with a warm cache; {R.hr("speed.pou.cone.xcold_min", "speed.pou.cone.xcold_max", "×")} on the first, cold open) and from {R.hr("speed.pou.nasa.live_min", "speed.pou.nasa.live_max", " s")} to {R.hr("speed.pou.nasa.warm_min", "speed.pou.nasa.warm_max", " s")} on NASA-CRM ({R.hr("speed.pou.nasa.x_min", "speed.pou.nasa.x_max", "×")} warm; {R.hr("speed.pou.nasa.xcold_min", "speed.pou.nasa.xcold_max", "×")} cold). The cached geometry equals the live one on {ident} items; the fp32 decode differs by at most {R.h("speed.pou.cone.dec_diff_max")} (Cone) and {R.h("speed.pou.nasa.dec_diff_max")} (NASA-CRM), from the non-deterministic order of index_add_.</p>
</div>
{self.tab(mesh)}
<h3 class="sub-h" id="attn-fix">The conv attention fix</h3>
<div class="prose">
<p>The 3D conv attention (AttnBlock3D) passed non-contiguous q, k and v to PyTorch's scaled_dot_product_attention, which then fell back to its math kernel and built the full attention matrix; benchmark v1 timed that path. The fix makes q, k and v contiguous before the call, and the fused kernels run: {"in this job the old path fails when attention is restricted to the fused kernels and the fixed one runs (" + sdpa_span + ")" if sdpa_ok else "the fused-kernel check of this job did not pass for every model (" + sdpa_span + ")"}, and the fixed 3D convs dispatch the {disp3d} in bf16. The results do not change beyond rounding: in fp32 the two paths give the same tokens on {R.hr(eq_lo, eq_hi, "%")} of positions (conv tg16, conv 2x) and the same conv 2x error ({R.h("speed.attn.eq.conv2x.rel_old", "%")} old, {R.h("speed.attn.eq.conv2x.rel_fixed", "%")} fixed).{code_warn}</p>
<p>For conv 2x in bf16 at batch 1 the fix is {R.h("speed.attn.conv2x.enc_ms.x", "×")} faster on encode and {R.h("speed.attn.conv2x.dec_ms.x", "×")} on decode, and the encode working memory falls from {R.h("speed.attn.conv2x.old.enc_mib", " MiB")} to {R.h("speed.attn.conv2x.fixed.enc_mib", " MiB")}; its training step goes from {R.h("speed.train.conv2x.old.step_ms", " ms")} to {R.h("speed.train.conv2x.fixed.step_ms", " ms")} ({R.h("speed.train.conv2x.x", "×")}). Conv tg16 gains little at batch 1 ({R.h("speed.attn.convtg16.enc_ms.x", "×")} / {R.h("speed.attn.convtg16.dec_ms.x", "×")}) but {R.h("speed.attn.convtg16.best_enc.x", "×")} / {R.h("speed.attn.convtg16.best_dec.x", "×")} per field at its best batch, which is where it overtakes the patch graph; its training step is {R.h("speed.train.convtg16.x", "×")} faster, conv 16³ A's {R.h("speed.train.conv16.x", "×")}. An earlier, separate check of the fix (job 15671838) measured {R.h("speed.attnfix.conv2x.fixed_ms", " ms")} vs {R.h("speed.attnfix.conv2x.old_ms", " ms")} per conv 2x encode + decode, in line with {R.h("speed.attn.conv2x.encdec_fixed", " ms")} vs {R.h("speed.attn.conv2x.encdec_old", " ms")} here.</p>
<p>The same change made the native 2D Phaedra slower: its training step went from {R.h("speed.train.native2d.old.step_ms", " ms")} to {R.h("speed.train.native2d.fixed.step_ms", " ms")} ({R.h("speed.train.native2d.x", "×")}), and its fp32 inference to {R.h("speed.attn.native2d.fp32.b1_enc.x", "×")} (encode) and {R.h("speed.attn.native2d.fp32.b1_dec.x", "×")} (decode) of the old speed, although bf16 inference gained {R.h("speed.attn.native2d.enc_ms.x", "×")} / {R.h("speed.attn.native2d.dec_ms.x", "×")}. Its attention works on {R.h("speed.attn.head_dim.native2d")} channels, above flash attention's limit of {R.h("speed.attn.head_dim.flash_max")}, so it gets the {disp2d} instead of flash. <strong>The 2D change was therefore reverted on {html.escape(rev)}; only the 3D AttnBlock3D fix remains.</strong> The native 2D Phaedra's rows without [old attn] (its conv column in the headline and per-batch tables, and its unmarked rows in the full table) measure code that is no longer deployed; the deployed 2D model is its [old attn] row. Against that row the patch graph's bf16 lead on the 2D grid is {R.h("speed.hl.riemann.b1_enc.old_gnn_x", "×")} / {R.h("speed.hl.riemann.b1_dec.old_gnn_x", "×")} (encode / decode) at batch 1 and {R.h("speed.hl.riemann.best_enc.old_gnn_x", "×")} / {R.h("speed.hl.riemann.best_dec.old_gnn_x", "×")} at the best batch{", slightly larger than in the headline table" if old_larger else " (compare the headline table)"}.</p>
<p class="muted">Code state, checked when this page was built: {code_html}.</p>
</div>
<div class="two">{self.tab(inf)}{self.tab(tr)}</div>
<div class="caveats"><h3>Caveats</h3><ul>{cav_items}</ul></div>
<details><summary>Every run of benchmark v2 ({len(data.get("rows", []))} rows: all models, precisions and the old-attention reference)</summary>
{self.tab(full)}
</details>'''
        return self.section("speed", "8 · Cost", "Speed", body)

    # ───────────────────────── 9. joint registry ─────────────────────────
    def load_registry(self):
        jcfg = self.cfg["joint"]
        path = self.res.path(jcfg["registry"])
        self.res.file_info(path)
        try:
            sys.path.insert(0, str(REPO))
            from ariadne.joint.registry import load_registry
            reg = load_registry(path)
            names = list(reg.names())
            ents = {n: reg.datasets[n] for n in names}
            groups = dict(reg.groups) if hasattr(reg, "groups") and not callable(reg.groups) else yaml.safe_load(path.read_text()).get("groups", {})
        except Exception:  # noqa: BLE001 - fall back to the raw YAML
            raw = yaml.safe_load(path.read_text())
            names = list(raw["datasets"])
            ents = {n: {**raw.get("defaults", {}), **raw["datasets"][n]} for n in names}
            groups = raw.get("groups", {})
        return path, names, ents, groups

    def registry(self):
        R = self.R
        jcfg = self.cfg["joint"]
        path, names, ents, groups = self.load_registry()
        self.reg = (names, ents, groups)
        tpath = self.res.path(jcfg["tokens_json"])
        have_tokens = tpath.exists()
        if not have_tokens:
            self.pending.append(dict(item="joint token counts", why=f"run {jcfg['tokens_script']} to create {self.res.rel(tpath)}"))
        tj = self.res.load_json(tpath) if have_tokens else {"datasets": {}}
        rows = []
        order = [t for t in ("grid2d", "grid3d", "mesh2d", "surface3d", "volume3d")]
        n_train = sum(1 for n in names if ents[n].get("role") == "train")
        n_held = sum(1 for n in names if ents[n].get("role") == "heldout")
        self.registry_json = dict(path=self.res.rel(path), n_datasets=len(names), n_train=n_train, n_heldout=n_held, datasets={})
        rp = self.res.rel(path)
        self.reg_counts = dict(all=R.hsrc(len(names), f"{rp}: number of datasets (counted at build time)"),
                               train=R.hsrc(n_train, f"{rp}: datasets with role: train (counted at build time)"),
                               held=R.hsrc(n_held, f"{rp}: datasets with role: heldout (counted at build time)"))
        rc = self.reg_counts
        for typ in order:
            ds_of = [n for n in names if ents[n].get("type") == typ]
            if not ds_of:
                continue
            rows.append(Group(f"{jcfg['type_label'].get(typ, typ)} · planned setting: {jcfg['chosen'].get(typ, '?')}"))
            for n in ds_of:
                e = ents[n]
                t = tj["datasets"].get(n, {})
                setting = jcfg["chosen"].get(typ, "block")
                tj_key = ["datasets", n, "tokens_per_field", setting]
                base = f"joint.{n}"
                if have_tokens and t and "error" not in t:
                    self.res.add(base + ".tokens", dict(json=jcfg["tokens_json"], key=tj_key + ["mean"], fmt=",.0f", units="tokens / field",
                                                        desc=f"{n}: tokens per field at {setting} (mean over the test split)"))
                    self.res.add(base + ".ppt", dict(json=jcfg["tokens_json"], key=tj_key + ["points_per_token"], fmt=".1f", units="points / token",
                                                     desc=f"{n}: points per token at {setting}"))
                    pkey = ["datasets", n, "points_per_item"] + ([] if e.get("kind") == "grid" else ["mean"])
                    self.res.add(base + ".points", dict(json=jcfg["tokens_json"], key=pkey, fmt=",.0f", units="points / item", desc=f"{n}: points per item"))
                    self.res.add(base + ".test_items", dict(json=jcfg["tokens_json"], key=["datasets", n, "splits", "test"],
                                                            fmt=",", units="items", desc=f"{n}: evaluation items (test split)"))
                    others = []
                    if e.get("kind") != "grid":
                        for m in ("n16", "n32", "n64"):
                            if t.get("tokens_per_field", {}).get(m):
                                self.res.add(f"{base}.tok.{m}", dict(json=jcfg["tokens_json"], key=["datasets", n, "tokens_per_field", m, "mean"], fmt=",.0f",
                                                                     units="tokens / field", desc=f"{n}: tokens per field at {m}"))
                        others = [(f"{base}.tok.{m}",) if f"{base}.tok.{m}" in self.res.specs else "–" for m in ("n16", "n32", "n64")]
                    tok_cells = [Ref(base + ".tokens"), Ref(base + ".ppt")]
                    pts_cell = Ref(base + ".points")
                    items_cell = Ref(base + ".test_items")
                else:
                    tok_cells = [Txt("pending", pill="pend"), Txt("")]
                    pts_cell, items_cell, others = Txt("–"), Txt("–"), []
                role = e.get("role", "?")
                src = Path(str(e.get("source", ""))).name
                rows.append([Txt(n, sub=src), Txt("held out" if role == "heldout" else "train", pill="zs" if role == "heldout" else None),
                             Txt(str(len(e.get("fields", [])))), items_cell, pts_cell,
                             Txt(setting if setting != "block" else ("4×4 blocks" if typ == "grid2d" else "2³ blocks"))] + tok_cells +
                            [R.mix(*[x for i, o in enumerate(others) for x in ((" · ", o) if i else (o,))]) if others else Txt("–")])
                self.registry_json["datasets"][n] = dict(type=typ, role=role, fields=list(e.get("fields", [])), source=str(e.get("source", "")),
                                                         setting=setting, tokens_per_field=R.val(base + ".tokens") if have_tokens and t else None,
                                                         points_per_token=R.val(base + ".ppt") if have_tokens and t else None)
        tb = Table("joint_registry", "The joint dataset registry",
                   f"{rc['all']} datasets ({rc['train']} for training, {rc['held']} held out and never seen in training). Tokens per field are measured on the test split "
                   f"(from the cached patch trees; grids: grid cells / block size) at the planned leaf setting; the last column gives the other cached settings "
                   f"n<sub>max</sub> 16 · 32 · 64. Source: <code>{html.escape(self.res.rel(path))}</code>, <code>{html.escape(self.res.rel(tpath))}</code>.",
                   ["Dataset", "Role", "Fields", "Test items", "Points / item", "Setting", "Tokens / field", "Points / token", "Tokens at n16 · n32 · n64"],
                   rows, align=["l", "l", "r", "r", "r", "l", "r", "r", "r"])
        body = f'''<div class="prose">
<p>The unified model trains on {rc['train']} datasets in five data types and is tested zero-shot on {rc['held']} more, one per type. Train shards are float16 with a per-(item, field) mean and scale; validation and test shards are float32. {self._fill(jcfg.get("chosen_note", ""))[1]}</p>
</div>
{self.tab(tb)}'''
        return self.section("registry", "9 · Data for the unified model", "The joint dataset registry", body)

    # ───────────────────────── 10. unified model ─────────────────────────
    def unified(self):
        R = self.R
        ucfg, jcfg = self.cfg["unified"], self.cfg["joint"]
        names, ents, _ = self.reg
        eval_dir = self.res.path(ucfg["eval_dir"])
        evals, errors, run_meta = {}, [], None
        required = ["schema", "dataset", "type", "role", "zero_shot", "checkpoint", "precision", "leaf", "fields", "eval_set",
                    "per_field_relL1", "mean_relL1", "pooled_relL1", "tokens_per_field", "bits_per_token", "bits_per_point",
                    "points_per_item", "n_invalid_pairs", "codebook_usage", "created", "script"]
        if eval_dir.exists():
            for f in sorted(eval_dir.glob("*.json")):
                try:
                    d = json.loads(f.read_text())
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{f.name}: unreadable ({e})")
                    continue
                if f.name.startswith("_"):
                    run_meta = dict(file=self.res.rel(f), **{k: d.get(k) for k in ("checkpoint", "precision", "created", "notes")})
                    continue
                miss = [k for k in required if k not in d]
                if d.get("schema") != SCHEMA_ID:
                    errors.append(f"{f.name}: schema {d.get('schema')!r} != {SCHEMA_ID!r}")
                    continue
                if miss:
                    errors.append(f"{f.name}: missing keys {miss}")
                if d.get("dataset") not in ents:
                    errors.append(f"{f.name}: dataset {d.get('dataset')!r} is not in the registry")
                    continue
                if ucfg["priors"].get(d["dataset"]) and "prior_eval_set" not in d:
                    errors.append(f"{f.name}: prior_eval_set missing (required: a prior per-dataset result exists)")
                evals[d["dataset"]] = (f, d)
        status = "complete" if len(evals) == len(names) else ("partial" if evals else "pending")
        rows, urows = [], []
        self.unified_json = dict(status=status, eval_dir=self.res.rel(eval_dir), schema=SCHEMA_ID, errors=errors, run=run_meta, datasets={})
        for typ in ("grid2d", "grid3d", "mesh2d", "surface3d", "volume3d"):
            ds_of = [n for n in names if ents[n].get("type") == typ]
            if not ds_of:
                continue
            rows.append(Group(jcfg["type_label"].get(typ, typ)))
            urows.append(Group(jcfg["type_label"].get(typ, typ)))
            for n in ds_of:
                e = ents[n]
                held = e.get("role") == "heldout"
                metric = "pooled" if typ == "grid3d" else "mean"
                prior = ucfg["priors"].get(n)
                ev = evals.get(n)
                base = f"unified.{n}"
                name_cell = Txt(n, html_text=(html.escape(n) + (' <span class="pill zs">zero-shot</span>' if held else "")),
                                tex=tex_escape(n) + (r" {\footnotesize (zero-shot)}" if held else ""))
                if ev:
                    rel = self.res.rel(ev[0])
                    self.res.add(base + ".tokens", dict(json=rel, key=["tokens_per_field", "mean"], fmt=",.0f", units="tokens / field", desc=f"unified {n}: tokens per field"))
                    self.res.add(base + ".bits", dict(json=rel, key=["bits_per_token"], fmt=".2f", units="bits / token", desc=f"unified {n}: bits per token"))
                    self.res.add(base + ".headline", dict(json=rel, key=[f"{metric}_relL1"], fmt=".2f", units="rel-L1 %",
                                                          desc=f"unified {n}: {metric} rel-L1 on the joint test split", tags=["single_seed"]))
                    tok, bits, uni = Ref(base + ".tokens"), Ref(base + ".bits"), Ref(base + ".headline")
                else:
                    tok = Ref(f"joint.{n}.tokens", sub="planned") if f"joint.{n}.tokens" in self.res.specs else Txt("–")
                    bits = Ref("setup.bits", sub="planned")
                    uni = Txt("pending", pill="pend")
                if prior and prior.get("best"):
                    best = Ref(prior["best"], **self._fill_kw(prior.get("best_label", "")))
                else:
                    best = Txt("–")
                if prior and prior.get("conv"):
                    conv = Ref(prior["conv"], **self._fill_kw(prior.get("conv_label", "")))
                elif n in ucfg.get("conv_pending", {}):
                    conv = Txt("pending", pill="pend", sub=ucfg["conv_pending"][n])
                else:
                    conv = Txt("–")
                if prior:
                    if ev and "prior_eval_set" in ev[1]:
                        f_only = prior.get("fields")
                        if f_only and len(f_only) == 1 and len(ev[1].get("fields", [])) > 1:
                            key = ["prior_eval_set", "per_field_relL1", f_only[0]]
                        else:
                            key = ["prior_eval_set", f"{prior['metric']}_relL1"]
                        self.res.add(base + ".prior_set", dict(json=self.res.rel(ev[0]), key=key, fmt=".2f", units="rel-L1 %",
                                                               desc=f"unified {n} on the prior eval set ({prior['metric']})"))
                        vs = Ref(base + ".prior_set", best=(R.val(base + ".prior_set") is not None and R.val(prior["best"]) is not None and R.val(base + ".prior_set") < R.val(prior["best"])))
                    else:
                        vs = Txt("pending", pill="pend")
                else:
                    vs = Txt("–")
                rows.append([name_cell, Txt(jcfg["type_label"].get(typ, typ)), tok, bits, best, conv, uni, vs])
                if ev:
                    rel = self.res.rel(ev[0])
                    cells = []
                    for k, fmt in (("morph_bits", ".2f"), ("amp_bits", ".2f"), ("effective_bits", ".2f"), ("morph_codes_used", ","), ("amp_codes_used", ",")):
                        self.res.add(f"{base}.usage.{k}", dict(json=rel, key=["codebook_usage", k], fmt=fmt, units="bits" if "bits" in k else "codes",
                                                               desc=f"unified {n}: codebook usage {k}"))
                        cells.append(Ref(f"{base}.usage.{k}"))
                else:
                    cells = [Txt("pending", pill="pend")] + [Txt("")] * 4
                urows.append([name_cell] + cells)
                self.unified_json["datasets"][n] = dict(type=typ, role=e.get("role"), zero_shot=held, headline_metric=metric,
                                                        eval_file=self.res.rel(ev[0]) if ev else None,
                                                        value=R.val(base + ".headline") if ev else None,
                                                        prior=prior, status="ok" if ev else "pending")
                if not ev:
                    self.pending.append(dict(item=f"unified model: {n}", why="no renders/joint_eval/" + n + ".json yet"))
        tb = Table("unified", "Unified model vs per-dataset models",
                   "One row per registry dataset. rel-L1 %: mean over fields, except the 3D grids (pooled over fields), matching the prior numbers. "
                   "<i>Unified (joint test)</i>: the full joint test split. <i>Unified (prior set)</i>: the same model on the prior model's evaluation set, the like-for-like comparison. "
                   "Held-out rows are zero-shot. Before the evaluation, tokens and bits show the planned values.",
                   ["Dataset", "Type", "Tokens / field", "Bits / token", "Best prior per-dataset", "Conv baseline", "Unified (joint test)", "Unified (prior set)"], rows,
                   align=["l", "l", "r", "r", "r", "r", "r", "r"],
                   notes=[self._fill(p["note"])[1] for p in ucfg["priors"].values() if p.get("note")])
        us = Table("unified_usage", "Unified model: codebook usage per dataset",
                   f"Entropy of the used codes on the joint test split. Capacity: morph {R.h('setup.morph_bits')} bits ({R.h('setup.morph_codes')} codes), "
                   f"amplitude {R.h('setup.amp_bits')} bits ({R.h('setup.amp_levels')} codes), {R.h('setup.bits')} in total.",
                   ["Dataset", "Morph bits", "Amp bits", "Effective bits", "Morph codes used", "Amp codes used"], urows)
        if status == "pending":
            state = (f'<div class="pending-box"><span class="pill pend">Not trained yet</span><p>The unified model has not been trained. Every '
                     f'<span class="pill pend">pending</span> cell below fills in when <code>{html.escape(self.res.rel(eval_dir))}/&lt;dataset&gt;.json</code> '
                     f'exists (format: <code>{html.escape(ucfg["schema_doc"])}</code>) and <code>scripts/joint/results_report.py</code> is rerun.</p></div>')
        else:
            state = (f'<p class="meta">{len(evals)} of {len(names)} datasets evaluated'
                     + (f"; checkpoint <code>{html.escape(str(run_meta.get('checkpoint')))}</code>" if run_meta else "") + ".</p>")
        err = ("<div class='caveats'><h3>Evaluation files with problems</h3><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in errors) + "</ul></div>") if errors else ""
        body = state + err + self.tab(tb) + self.tab(us)
        return self.section("unified", "10 · Reserved", "Unified model", body)

    # ───────────────────────── 11. provenance ─────────────────────────
    def provenance(self, checks):
        groups = {}
        for nid in sorted(self.R.used):
            groups.setdefault(nid.split(".")[0], []).append(nid)
        names = {"setup": "Setup", "params": "Model sizes", "sweep": "Cone sweep", "proj": "Grid projection", "pc": "Point-cloud tokenizers",
                 "ctx": "Context decoder", "enc": "Encoder context", "head": "Headline ratios", "err": "Error fields", "ref": "Refinement",
                 "zs": "Zero-shot", "speed": "Speed", "joint": "Joint registry", "unified": "Unified model"}
        det = []
        for g, ids in groups.items():
            rows = []
            for nid in ids:
                r = self.res.get(nid)
                val = html.escape(r["display"]) if r["status"] == "ok" else f'<span class="pill pend">{r["status"]}</span>'
                rows.append(f"<tr><td><code>{html.escape(nid)}</code></td><td class='r'>{val}</td><td>{html.escape(r['units'])}</td>"
                            f"<td class='srccell'><code>{html.escape(src_str(r))}</code></td></tr>")
            det.append(f"<details><summary>{names.get(g, g)} ({len(ids)} numbers)</summary><div class='table-wrap'><table>"
                       f"<thead><tr><th>Id</th><th class='r'>Value</th><th>Units</th><th>Source</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></details>")
        n_ok = sum(c["ok"] for c in checks)
        fails = [c for c in checks if not c["ok"]]
        fail_html = ("<ul>" + "".join(f"<li><code>{html.escape(c['id'])}</code>: expected {c['expected']}, got {c['got']} {html.escape(c.get('note', ''))}</li>" for c in fails) + "</ul>") if fails else ""
        uns = "".join(f"<li>{html.escape(u['claim'])} <span class='muted'>({html.escape(u['why'])})</span></li>" for u in self.cfg.get("unsourced", []))
        missing = [r for r in self.res.records.values() if r["status"] == "missing"]
        miss_html = ("<ul>" + "".join(f"<li><code>{html.escape(r['id'])}</code>: {html.escape(r.get('error', ''))}</li>" for r in missing) + "</ul>") if missing else "<p>None.</p>"
        pend = "".join(f"<li>{html.escape(p['item'])} <span class='muted'>({html.escape(p['why'])})</span></li>" for p in self.pending_summary())
        body = f'''<div class="prose">
<p>Every result on this page is read from a result file at build time, and every derived number (ratio, difference, range) is computed from those; hover a number to see its source file and key, or its formula. The full list, with file hashes, is in <code>results.json</code>. Numbers that describe the setup rather than a result (grid and patch sizes, the size of an evaluation set, target error levels such as 1.5–3%) are part of the text. {n_ok} of {len(checks)} cross-checks against the values quoted in earlier fact-checked summaries pass.</p>
</div>
{f"<div class='caveats'><h3>Failed cross-checks</h3>{fail_html}</div>" if fails else ""}
<div class="split">
<div class="col"><h3>Pending</h3><ul>{pend}</ul></div>
<div class="col"><h3>Claims with no source (not used)</h3><ul>{uns}</ul><h3>Numbers that failed to resolve</h3>{miss_html}</div>
</div>
<div>{"".join(det)}</div>
<div class="prose"><h3>Rebuild</h3>
<pre><code>source setup_env.sh
python scripts/joint/measure_joint_tokens.py   # joint token counts (once, ~1-2 min, reads index arrays only)
python scripts/joint/results_report.py         # this page, results.json, tables/*.tex, fig/</code></pre>
<p>Sources: <code>scripts/joint/results_sources.yaml</code>. Unified-model files: <code>scripts/joint/UNIFIED_EVAL_SCHEMA.md</code>.</p></div>'''
        return self.section("provenance", "11 · Where every number comes from", "Provenance, checks and pending items", body)

    def pending_summary(self):
        out, uni = [], [p for p in self.pending if p["item"].startswith("unified model: ")]
        if uni:
            out.append(dict(item=f"Unified model: {len(uni)} of {len(self.reg[0])} datasets", why="renders/joint_eval/<dataset>.json not written yet"))
        out += [p for p in self.pending if not p["item"].startswith("unified model: ")]
        for n, note in self.cfg["unified"].get("conv_pending", {}).items():
            out.append(dict(item=f"Conv baseline for {n}", why=note))
        return out

    # ───────────────────────── page assembly ─────────────────────────
    def masthead(self, n_numbers, checks):
        n_ok = sum(c["ok"] for c in checks)
        uni = self.unified_json["status"]
        spd = "present" if self.res.path(self.cfg.get("speed", {}).get("v2_summary", "renders/speed_benchmark/v2/speed_summary.json")).exists() else "pending"
        pills = [("Unified model: " + ("not trained yet" if uni == "pending" else uni), "pend" if uni != "complete" else "ok"),
                 ("Speed benchmark v2: " + spd, "pend" if spd == "pending" else "ok"),
                 (f"{n_numbers} numbers sourced from result files", "ok"),
                 (f"{n_ok} / {len(checks)} cross-checks pass", "ok" if n_ok == len(checks) else "gap")]
        date = _dt.date.today().strftime("%-d %B %Y")
        return f'''<header class="masthead">
<div class="eyebrow">Results report · generated {date}</div>
<h1>Phaedra patch-graph tokenizer: main results so far</h1>
<p class="lead">One tokenizer design for scientific fields on grids, meshes and point clouds, in 2D and 3D, with the Phaedra quantizer. This page collects the per-dataset results measured so far. The unified model, one set of weights for all {self.reg_counts["all"]} registry datasets, has not been trained yet; its section is a placeholder that fills itself in from the joint evaluation files.</p>
<div class="status">{"".join(f'<span class="pill {c}">{html.escape(t)}</span>' for t, c in pills)}</div>
<p class="meta">Errors are relative L1 in physical units (Σ|pred − true| / Σ|true|), pooled over the evaluation items per field; mean over fields, except the 3D grids, which pool u, v, w. Tokens and bits are per field; {self.R.h("setup.bits")} bits per token unless marked. All runs are single-seed.</p>
<p class="fig-hint">Click any figure to open it full screen and zoom.</p>
</header>'''

    def build(self, checks):
        parts = [self.glance(), self.setup(), self.pointclouds(), self.context(), self.encctx(), self.headline(),
                 self.refinement(), self.zeroshot(), self.speed(), self.registry(), self.unified()]
        prov = self.provenance(checks)
        top = self.masthead(len(self.R.used), checks)
        toc = ('<nav class="toc" aria-label="Sections">' + "".join(f'<a href="#{sid}">{html.escape(t)}</a>' for sid, t in self.sections) + "</nav>")
        return (f"<title>Phaedra Patch-Graph Tokenizer</title>\n{FONTS}\n<style>{CSS}{LIGHTBOX_CSS}</style>\n<main class=\"page\">\n{top}\n{toc}\n"
                + "\n".join(parts) + "\n" + prov + "\n</main>\n" + LIGHTBOX_HTML)


FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">\n<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@75..100,500..800&family=IBM+Plex+Mono:wght@400;500'
         '&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap">')

CSS = r"""
:root{--ground:#f3f6f8;--surface:#ffffff;--ink:#15202b;--muted:#566473;--rule:#d3dbe2;--accent:#0b6d77;--accent-soft:#e0eff0;
--ok:#2d7649;--ok-soft:#e3f1e8;--part:#9a6310;--part-soft:#f6ecd9;--gap:#a8353a;--gap-soft:#f7e3e3;--plate:#ffffff;
--display:"Archivo","Helvetica Neue",Arial,sans-serif;--body:"Source Serif 4","Iowan Old Style",Georgia,serif;
--mono:"IBM Plex Mono",ui-monospace,"SFMono-Regular",Menlo,monospace;color-scheme:light}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;--ground:#0e141a;--surface:#151e27;--ink:#e1e8ee;
--muted:#93a2b0;--rule:#2a3743;--accent:#5cc3ca;--accent-soft:#15333a;--ok:#67c493;--ok-soft:#173427;--part:#e3aa52;--part-soft:#3a2c14;
--gap:#ef8589;--gap-soft:#3d1c1f;--plate:#f4f6f8}}
:root[data-theme="dark"]{color-scheme:dark;--ground:#0e141a;--surface:#151e27;--ink:#e1e8ee;--muted:#93a2b0;--rule:#2a3743;--accent:#5cc3ca;
--accent-soft:#15333a;--ok:#67c493;--ok-soft:#173427;--part:#e3aa52;--part-soft:#3a2c14;--gap:#ef8589;--gap-soft:#3d1c1f;--plate:#f4f6f8}
*{box-sizing:border-box}
body{background:var(--ground);color:var(--ink);font-family:var(--body);font-size:17px;line-height:1.6;margin:0}
.page{max-width:1120px;margin:0 auto;padding-inline:16px;padding-block:40px 72px;display:flex;flex-direction:column;gap:56px}
@media (min-width:700px){.page{padding-inline:24px}}
.prose{max-width:72ch}.prose>*+*{margin-top:.9em}p{margin:0}
h1,h2,h3{font-family:var(--display);font-stretch:88%;text-wrap:balance;margin:0;color:var(--ink)}
h1{font-size:clamp(2rem,5vw,3.1rem);font-weight:780;line-height:1.05;letter-spacing:-.01em}
h2{font-size:1.65rem;font-weight:720;line-height:1.15}h3{font-size:1.12rem;font-weight:680;line-height:1.25}
.sub-h{margin-top:12px}
.eyebrow{font-family:var(--display);font-size:.78rem;font-weight:650;letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
.lead{font-size:1.18rem;line-height:1.55;max-width:66ch}
.muted{color:var(--muted)}
code,.mono,pre{font-family:var(--mono);font-size:.84em}
pre{background:var(--surface);border:1px solid var(--rule);border-radius:4px;padding:12px 14px;overflow-x:auto;margin:0}
section{display:flex;flex-direction:column;gap:22px;scroll-margin-top:12px}
section>header{display:flex;flex-direction:column;gap:6px}
a{color:var(--accent);text-underline-offset:2px}
a:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:3px;border-radius:2px}
.masthead{display:flex;flex-direction:column;gap:14px;border-bottom:2px solid var(--ink);padding-bottom:28px}
.meta{font-family:var(--mono);font-size:.78rem;color:var(--muted);max-width:110ch}
.status{display:flex;flex-wrap:wrap;gap:8px}
.toc{display:flex;flex-wrap:wrap;gap:6px 16px;font-family:var(--display);font-stretch:92%;font-size:.9rem;margin-top:-28px}
.toc a{text-decoration:none;border-bottom:1px solid var(--rule)}
.glance-list{margin:0;padding-left:1.3em;display:flex;flex-direction:column;gap:10px;max-width:84ch}
.glance-list li::marker{font-family:var(--display);font-weight:750;color:var(--accent)}
.pipeline{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;counter-reset:stage}
.pipeline li{background:var(--surface);border:1px solid var(--rule);border-radius:4px;padding:14px 14px 16px;display:flex;flex-direction:column;gap:6px;position:relative;counter-increment:stage}
.pipeline li::before{content:counter(stage);font-family:var(--mono);font-size:.75rem;color:var(--accent)}
.pipeline li:not(:last-child)::after{content:"";position:absolute;right:-9px;top:50%;width:8px;height:8px;border-top:2px solid var(--accent);border-right:2px solid var(--accent);transform:translateY(-50%) rotate(45deg)}
.pipeline strong{font-family:var(--display);font-stretch:90%;font-weight:680;font-size:.98rem;line-height:1.2}
.pipeline span{font-size:.86rem;line-height:1.45;color:var(--muted)}
.pipeline li.quant{border-color:var(--accent);background:var(--accent-soft)}
@media (max-width:900px){.pipeline{grid-template-columns:repeat(2,minmax(0,1fr))}.pipeline li::after{display:none}}
@media (max-width:480px){.pipeline{grid-template-columns:1fr}}
.defs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
@media (max-width:820px){.defs{grid-template-columns:1fr}}
.def{border-left:2px solid var(--accent);padding-left:12px;font-size:.9rem;line-height:1.5}
.def b{display:block;font-family:var(--display);font-stretch:92%;font-weight:650;font-size:.95rem;margin-bottom:2px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:20px;align-items:start}
.two>div{display:flex;flex-direction:column;gap:20px;min-width:0}
.tfig{margin:0;display:flex;flex-direction:column;gap:8px;min-width:0}
.table-wrap{overflow-x:auto;background:var(--surface);border:1px solid var(--rule);border-radius:4px;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:.9rem;line-height:1.4}
th,td{padding:8px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--rule)}
tbody tr:last-child td{border-bottom:0}
th{font-family:var(--display);font-stretch:90%;font-weight:650;font-size:.76rem;letter-spacing:.04em;text-transform:uppercase;color:var(--muted);background:var(--ground);vertical-align:bottom}
td.r,th.r{text-align:right;font-variant-numeric:tabular-nums}
td.r{white-space:nowrap}
tr.grp td{font-family:var(--display);font-stretch:92%;font-weight:650;font-size:.82rem;color:var(--accent);background:var(--accent-soft);padding-block:5px}
td .sub{display:block;font-size:.78rem;color:var(--muted);white-space:normal}
td.r .sub{white-space:nowrap}
.v{border-bottom:1px dotted var(--rule);cursor:help}
.best{font-weight:650;color:var(--accent);border-bottom:1px dotted var(--rule);cursor:help}
.tcap{font-size:.86rem;line-height:1.5;color:var(--muted);max-width:100ch}
.tcap b{color:var(--ink);font-weight:600}
.tnotes{font-size:.82rem;color:var(--muted);max-width:100ch}
.texlink{font-size:.72rem;color:var(--muted)}
.pill{display:inline-block;font-family:var(--display);font-stretch:90%;font-size:.76rem;font-weight:650;letter-spacing:.02em;padding:2px 9px;border-radius:999px;white-space:nowrap}
.pill.ok{color:var(--ok);background:var(--ok-soft)}.pill.part{color:var(--part);background:var(--part-soft)}
.pill.gap{color:var(--gap);background:var(--gap-soft)}.pill.pend{color:var(--part);background:var(--part-soft)}
.pill.zs{color:var(--accent);background:var(--accent-soft)}
.pending-inline{color:var(--part);font-style:italic}
.pending-box{background:var(--part-soft);border-radius:4px;padding:16px 20px;display:flex;flex-direction:column;gap:8px;max-width:90ch}
.caveats{background:var(--surface);border:1px solid var(--rule);border-left:3px solid var(--part);border-radius:4px;padding:14px 18px;max-width:100ch}
.caveats ul{margin:8px 0 0;padding-left:1.1em;display:flex;flex-direction:column;gap:6px;font-size:.93rem}
figure{margin:0;display:flex;flex-direction:column;gap:10px;min-width:0}
figure .plate{background:var(--plate);border:1px solid var(--rule);border-radius:4px;padding:8px;overflow:hidden}
figure img{display:block;width:100%;height:auto;max-width:100%;cursor:zoom-in}
figure img:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
figcaption{font-size:.86rem;line-height:1.5;color:var(--muted);max-width:90ch}
figcaption b{color:var(--ink);font-weight:600}
.figsrc{display:block;font-size:.72rem;margin-top:2px;word-break:break-all}
.fig-pair{display:flex;flex-direction:column;gap:28px}
.fig-hint{font-family:var(--mono);font-size:.74rem;color:var(--muted)}
.split{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
@media (max-width:760px){.split{grid-template-columns:1fr}}
.col{background:var(--surface);border:1px solid var(--rule);border-radius:4px;padding:16px 18px;display:flex;flex-direction:column;gap:10px;min-width:0}
.col ul{margin:0;padding-left:1.1em;display:flex;flex-direction:column;gap:6px;font-size:.9rem;line-height:1.5}
details{background:var(--surface);border:1px solid var(--rule);border-radius:4px;padding:10px 16px}
details+details{margin-top:8px}
summary{cursor:pointer;font-family:var(--display);font-stretch:92%;font-weight:650}
details .table-wrap{margin-top:10px;border:0}
details table{font-size:.8rem}
td.srccell code{word-break:break-all;font-size:.74rem}
.prose code,.pending-box code,.tcap code,figcaption code,.col code,.caveats code{overflow-wrap:anywhere}
"""


# Full-screen figure viewer (click a figure: zoom with buttons, Ctrl/Cmd + wheel or +/-, drag or scroll to pan,
# double-click toggles fit / 100%, Esc closes). From agent_notes/figure_viewer_snippet.html, used as is; it targets
# `figure img` and reads the figure's figcaption for the viewer caption.
LIGHTBOX_CSS = r"""
.lb { position: fixed; inset: 0; z-index: 1000; background: rgba(9, 13, 17, 0.95); color: #e8eef3; display: flex; flex-direction: column; }
.lb-bar { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: calc(env(safe-area-inset-top, 0px) + 10px) 16px 10px; border-bottom: 1px solid rgba(255, 255, 255, 0.12); font-family: var(--display); }
.lb-cap { font-size: 0.85rem; line-height: 1.35; color: #c2ccd5; overflow: hidden; text-overflow: ellipsis; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.lb-btns { display: flex; gap: 6px; flex-shrink: 0; }
.lb-btns button { font: 600 0.9rem var(--display); color: #e8eef3; background: rgba(255, 255, 255, 0.08); border: 1px solid rgba(255, 255, 255, 0.2); border-radius: 4px; padding: 6px 11px; cursor: pointer; min-width: 38px; }
.lb-btns button:hover { background: rgba(255, 255, 255, 0.16); }
.lb-btns button:focus-visible { outline: 2px solid #5cc3ca; outline-offset: 2px; }
.lb-stage { flex: 1; overflow: auto; display: grid; place-items: center; cursor: grab; touch-action: pan-x pan-y pinch-zoom; }
.lb-stage.dragging { cursor: grabbing; }
.lb-stage img { display: block; max-width: none; background: #ffffff; user-select: none; -webkit-user-drag: none; }
.lb-hint { font-size: 0.75rem; color: #8d9aa6; padding: 6px 16px calc(env(safe-area-inset-bottom, 0px) + 8px); font-family: var(--mono); }
"""

LIGHTBOX_HTML = r"""<div id="lb" class="lb" hidden role="dialog" aria-modal="true" aria-label="Figure viewer">
  <div class="lb-bar">
    <span id="lb-cap" class="lb-cap"></span>
    <div class="lb-btns">
      <button type="button" id="lb-out" aria-label="Zoom out">−</button>
      <button type="button" id="lb-fit">Fit</button>
      <button type="button" id="lb-one">100%</button>
      <button type="button" id="lb-in" aria-label="Zoom in">+</button>
      <button type="button" id="lb-close" aria-label="Close">✕</button>
    </div>
  </div>
  <div id="lb-stage" class="lb-stage"><img id="lb-img" alt=""></div>
  <div class="lb-hint">Drag or scroll to pan · Ctrl/⌘ + scroll or +/− to zoom · double-click toggles fit / 100% · Esc closes</div>
</div>
<script>
(function () {
  var lb = document.getElementById('lb'), stage = document.getElementById('lb-stage'), img = document.getElementById('lb-img');
  var cap = document.getElementById('lb-cap'), scale = 1, fitScale = 1, natW = 0, natH = 0, lastFocus = null;
  function fitValue() { return Math.min(stage.clientWidth / natW, stage.clientHeight / natH, 1); }
  function apply(newScale, cx, cy) {
    newScale = Math.max(0.05, Math.min(8, newScale));
    var r = stage.getBoundingClientRect();
    if (cx === undefined) { cx = r.width / 2; cy = r.height / 2; }
    var fx = (stage.scrollLeft + cx) / (natW * scale), fy = (stage.scrollTop + cy) / (natH * scale);
    scale = newScale;
    img.style.width = Math.round(natW * scale) + 'px';
    img.style.height = Math.round(natH * scale) + 'px';
    stage.scrollLeft = fx * natW * scale - cx;
    stage.scrollTop = fy * natH * scale - cy;
  }
  function open(el) {
    lastFocus = document.activeElement;
    var fig = el.closest('figure'), fc = fig ? fig.querySelector('figcaption') : null;
    cap.textContent = fc ? fc.textContent.trim() : (el.alt || '');
    img.alt = el.alt || '';
    lb.hidden = false;
    document.documentElement.style.overflow = 'hidden';
    var start = function () {
      natW = img.naturalWidth || el.naturalWidth || 1000; natH = img.naturalHeight || el.naturalHeight || 700;
      fitScale = fitValue(); scale = fitScale; apply(fitScale);
      document.getElementById('lb-close').focus();
    };
    img.onload = start;
    img.src = el.currentSrc || el.src;
    if (img.complete && img.naturalWidth) start();
  }
  function close() {
    lb.hidden = true; img.removeAttribute('src');
    document.documentElement.style.overflow = '';
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }
  document.querySelectorAll('figure img').forEach(function (el) {
    el.setAttribute('tabindex', '0');
    el.setAttribute('role', 'button');
    el.setAttribute('aria-label', 'Open figure full screen: ' + (el.alt || 'figure'));
    el.addEventListener('click', function () { open(el); });
    el.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(el); } });
  });
  document.getElementById('lb-close').addEventListener('click', close);
  document.getElementById('lb-in').addEventListener('click', function () { apply(scale * 1.5); });
  document.getElementById('lb-out').addEventListener('click', function () { apply(scale / 1.5); });
  document.getElementById('lb-fit').addEventListener('click', function () { fitScale = fitValue(); apply(fitScale); });
  document.getElementById('lb-one').addEventListener('click', function () { apply(1); });
  img.addEventListener('dblclick', function (e) {
    var r = stage.getBoundingClientRect();
    apply(Math.abs(scale - 1) < 0.01 ? fitValue() : 1, e.clientX - r.left, e.clientY - r.top);
  });
  stage.addEventListener('wheel', function (e) {
    if (!(e.ctrlKey || e.metaKey)) return;
    e.preventDefault();
    var r = stage.getBoundingClientRect();
    apply(scale * (e.deltaY < 0 ? 1.15 : 1 / 1.15), e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });
  var drag = null;
  stage.addEventListener('pointerdown', function (e) {
    if (e.pointerType === 'touch') return;
    drag = { x: e.clientX, y: e.clientY, l: stage.scrollLeft, t: stage.scrollTop };
    stage.classList.add('dragging'); stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener('pointermove', function (e) {
    if (!drag) return;
    stage.scrollLeft = drag.l - (e.clientX - drag.x);
    stage.scrollTop = drag.t - (e.clientY - drag.y);
  });
  function endDrag() { drag = null; stage.classList.remove('dragging'); }
  stage.addEventListener('pointerup', endDrag);
  stage.addEventListener('pointercancel', endDrag);
  document.addEventListener('keydown', function (e) {
    if (lb.hidden) return;
    if (e.key === 'Escape') close();
    else if (e.key === '+' || e.key === '=') apply(scale * 1.5);
    else if (e.key === '-' || e.key === '_') apply(scale / 1.5);
    else if (e.key === '0') { fitScale = fitValue(); apply(fitScale); }
  });
  window.addEventListener('resize', function () { if (!lb.hidden && Math.abs(scale - fitScale) < 1e-6) { fitScale = fitValue(); apply(fitScale); } });
})();
</script>
"""

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# LaTeX helpers and main
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def html_to_tex(s):
    out = []
    s = str(s).replace("n<sub>max</sub>", "n_max")
    for tok in re.split(r"(<[^>]+>)", s):
        if not tok:
            continue
        if tok.startswith("<"):
            t = tok.lower().split()[0].rstrip(">") + ">" if " " in tok else tok.lower()
            out.append({"<i>": r"\textit{", "<em>": r"\textit{", "<b>": r"\textbf{", "<strong>": r"\textbf{", "<code>": r"\texttt{",
                        "<sub>": r"\textsubscript{", "<sup>": r"\textsuperscript{", "</i>": "}", "</em>": "}", "</b>": "}", "</strong>": "}",
                        "</code>": "}", "</sub>": "}", "</sup>": "}"}.get(t, ""))
        else:
            out.append(tex_escape(html.unescape(tok)))
    return "".join(out)


def _cell_tex_with_sub(R, c):
    s = R.cell_tex(c)
    sub = getattr(c, "sub", None)
    if sub and not (isinstance(c, Txt) and c.pill):
        s += r" {\footnotesize (" + tex_escape(sub) + ")}"
    elif isinstance(c, Txt) and c.pill == "zs":
        s += r" {\footnotesize (zero-shot)}"
    return s


def table_tex(R, tb):
    lines = [r"% generated by scripts/joint/results_report.py from scripts/joint/results_sources.yaml -- do not edit, rerun the script",
             r"% requires \usepackage{booktabs} and \usepackage{graphicx} (resizebox)", r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{" + tex_escape(tb.title) + ". " + html_to_tex(tb.caption) + "}", r"\label{tab:" + tb.tid + "}",
             r"\resizebox{\linewidth}{!}{%" if len(tb.cols) > 6 else "%", r"\begin{tabular}{" + "".join(tb.align) + "}", r"\toprule",
             " & ".join(tex_escape(c) for c in tb.cols) + r" \\", r"\midrule"]
    first = True
    for row in tb.rows:
        if isinstance(row, Group):
            if not first:
                lines.append(r"\midrule")
            lines.append(r"\multicolumn{" + str(len(tb.cols)) + r"}{l}{\textit{" + tex_escape(row.text) + r"}} \\")
            first = False
            continue
        first = False
        lines.append(" & ".join(_cell_tex_with_sub(R, c) for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}" + ("}" if len(tb.cols) > 6 else "")]
    for n in tb.notes:
        lines.append(r"\par\smallskip{\footnotesize " + html_to_tex(n) + "}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default=str(DEFAULT_SOURCES))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--no-figures", action="store_true", help="skip copying figures (keeps existing fig/)")
    args = ap.parse_args()
    out = Path(args.out)
    cfg = yaml.safe_load(Path(args.sources).read_text())
    res = Resolver(cfg)
    res.resolve_all()
    checks = run_checks(res, cfg.get("checks"))
    figs = {} if args.no_figures else copy_figures(res, out / "fig")
    if args.no_figures:
        for name, src in FIGURES.items():
            figs[name] = dict(name=name, src=src, dst=f"fig/{name}.png", ok=(out / "fig" / f"{name}.png").exists())
    page = Page(cfg, res, figs, out)
    html_text = page.build(checks)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for old in (out / "tables").glob("*.tex"):
        old.unlink()
    for tb in page.tables:
        (out / "tables" / f"{tb.tid}.tex").write_text(table_tex(page.R, tb))
    (out / "tables" / "all_tables.tex").write_text(
        "% \\input{} every generated table\n" + "".join(f"\\input{{tables/{tb.tid}}}\n" for tb in page.tables))
    (out / "index.html").write_text(html_text)
    src_info = res.file_info(Path(args.sources))
    numbers = {nid: {k: r[k] for k in ("value", "display", "units", "desc", "tags", "status", "source") if k in r} | ({"error": r["error"]} if "error" in r else {})
               for nid, r in sorted(res.records.items())}
    result = dict(
        generated=_dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), generator="scripts/joint/results_report.py", sources=src_info,
        caveats=cfg.get("caveats", {}), numbers=numbers, used_on_page=sorted(page.R.used), checks=checks,
        unsourced=cfg.get("unsourced", []), tables={tb.tid: page.R.table_json(tb) for tb in page.tables}, figures=figs,
        registry=page.registry_json, unified=page.unified_json, pending=page.pending_summary(),
        files={v["path"]: v for v in res.files.values()})
    (out / "results.json").write_text(json.dumps(result, indent=1, default=str))
    n_missing = sum(1 for r in res.records.values() if r["status"] == "missing")
    print(f"numbers: {len(res.records)} resolved ({n_missing} missing), {len(page.R.used)} on the page; "
          f"checks {sum(c['ok'] for c in checks)}/{len(checks)}; tables {len(page.tables)}; figures {sum(1 for f in figs.values() if f.get('ok'))}/{len(figs)}")
    print(f"unified: {page.unified_json['status']}; pending items: {len(page.pending_summary())}")
    for c in checks:
        if not c["ok"]:
            print("CHECK FAILED:", c)
    for r in res.records.values():
        if r["status"] == "missing":
            print("MISSING:", r["id"], r.get("error"))
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
