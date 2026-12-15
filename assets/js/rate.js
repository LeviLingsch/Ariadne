// The rate-distortion article (rate-distortion.html): the paper's tables of app:rate-distortion (storage, error at the
// default leaf size, error at the same rate) and app:nmax (error against the leaf size) as charts. Every number comes
// from assets/data/paper.json (build.py). Series colours: orange tokens, blue floating point, aqua scalar quantization
// (the first three slots of the validated reference palette, all pairs, both themes).
import { loadJSON, cssVar, onTheme } from './common.js';
import { el, marker, legendSvg, loglogFrame, line, showTip, resizeRedraw, toc } from './plot.js';

const $ = (id) => document.getElementById(id);
const TOK = '--s-ariadne', FLT = '--s-cnn', SQC = '--s-sp';
const shortName = (d) => d.replace('Emmi-Wing vol.', 'Emmi-Wing volume');

loadJSON('assets/data/paper.json').then((P) => {
  formats(P.rate);
  isorate(P.rate);
  nmaxTypes(P.rate);
  nmaxDatasets(P.rate);
}).catch((e) => console.error(e));
toc();

// ── error against bits at the default leaf size (rd_storage + rd_error) ─────────────────────────────────────────────
function formats(R) {
  const box = $('fmt-chart'); if (!box) return;
  const tip = box.querySelector('.chart-tip');
  const sets = R.error.columns.filter((c) => c !== 'bits/token');
  const store = Object.fromEntries(R.storage.rows.map((r) => [r.name, r]));
  const bitsOf = { bf16: 'bf16 / fp16', fp16: 'bf16 / fp16', 'fp8 e4m3': 'fp8 (e4m3 / e5m2)', 'fp8 e5m2': 'fp8 (e4m3 / e5m2)',
    optimized: 'Ariadne tokens', 'fp32, optimized': 'fp32' };
  const kind = (r) => (!r.group ? (r.name === 'optimized' ? 'tokopt' : 'tok') : r.group.startsWith('continuous') ? (r.name.includes('optimized') ? 'fltopt' : 'flt')
    : r.group.includes('every channel') ? 'sq' : 'sqm');
  const LEG = [
    ['tok', 'Ariadne tokens', TOK, 'circle'], ['tokopt', 'tokens, optimized', TOK, 'diamond'],
    ['flt', 'floating point', FLT, 'square'], ['fltopt', 'fp32, optimized', FLT, 'diamond'],
    ['sq', 'SQ, every channel', SQC, 'ring'], ['sqm', 'SQ, morphology (amplitude at its levels)', SQC, 'circle'],
  ];
  let set = sets[0], asTable = false;
  const seg = $('fmt-sets');
  seg.innerHTML = sets.map((d) => `<button type="button" data-v="${d}">${shortName(d)}</button>`).join('');
  seg.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { set = b.dataset.v; draw(); } });
  $('fmt-table').addEventListener('click', () => { asTable = !asTable; draw(); });
  $('fmt-legend').innerHTML = LEG.map(([, l, c, s]) => `<span>${legendSvg(s, cssVar(c))}${l}</span>`).join('');

  function points() {
    return R.error.rows.map((r) => {
      const sr = store[bitsOf[r.name] || r.name];
      return { r, k: kind(r), bits: sr ? sr.values[set] : null, bitsRaw: sr ? sr.cells[set] : '', perTok: r.cells['bits/token'],
        err: r.values[set], errRaw: r.cells[set] };
    }).filter((p) => p.bits && p.err);
  }
  function draw() {
    seg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === set)));
    $('fmt-table').setAttribute('aria-pressed', String(asTable));
    const pts = points();
    const tw = $('fmt-tablewrap');
    tw.hidden = !asTable; box.hidden = asTable; $('fmt-legend').hidden = asTable;
    if (asTable) {
      tw.innerHTML = `<div class="table-scroll"><table class="ds-table full"><thead><tr><th>${shortName(set)}</th><th>bits / token</th><th>bits / point and field</th><th>rel. <i>L</i><sup>1</sup> %</th></tr></thead><tbody>${
        pts.map((p) => `<tr><td>${p.r.indent ? '&nbsp;&nbsp;' : ''}${p.r.name}${p.r.group ? ` <span class="muted">(${p.r.group.split(',')[0]})</span>` : ''}</td><td>${p.perTok}</td><td>${p.bitsRaw}</td><td>${p.errRaw}</td></tr>`).join('')}</tbody></table></div>`;
      return;
    }
    const raw = store['raw data (fp32)'].values[set];
    const f = loglogFrame(box, [...pts.map((p) => p.bits), raw], pts.map((p) => p.err), { xTitle: 'bits per point and field', yTitle: 'relative L1 error, %', H: 400 });
    // the data in single precision
    el('line', { x1: f.X(raw), x2: f.X(raw), y1: f.mt, y2: f.H - f.mb, stroke: cssVar('--muted'), 'stroke-dasharray': '2 4', 'stroke-width': 1.5 }, f.svg);
    const rt = el('text', { x: f.X(raw) - 6, y: f.mt + 12, 'text-anchor': 'end', class: 'tick' }, f.svg); rt.textContent = 'the data, fp32';
    for (const [k, dash] of [['sq', '6 4'], ['sqm', '']]) {
      const s = pts.filter((p) => p.k === k).sort((a, b) => a.bits - b.bits);
      line(f.svg, s.map((p) => [f.X(p.bits), f.Y(p.err)]), cssVar(SQC), dash);
      const start = s[0];                             // labelled at the 2-bit end, clear of the fp8 points
      if (start && !f.phone) { const t = el('text', { x: f.X(start.bits) + 10, y: f.Y(start.err) - 9, class: 'dlab' }, f.svg); t.textContent = k === 'sq' ? 'SQ, every channel' : 'SQ, morphology'; }
    }
    const LAB = { 'Ariadne tokens': 'tokens', optimized: 'tokens, optimized', fp32: 'fp32', fp16: 'fp16 / bf16', 'fp8 e4m3': 'e4m3', 'fp8 e5m2': 'e5m2', 'fp32, optimized': 'fp32, optimized' };
    pts.forEach((p) => {
      const [, , c, shape] = LEG.find(([k]) => k === p.k);
      const shp = p.k === 'flt' && p.r.name.startsWith('fp8') ? 'triangle' : shape;
      const g = el('g', {}, f.svg);
      marker(g, shp, f.X(p.bits), f.Y(p.err), cssVar(c));
      if (LAB[p.r.name] && p.r.name !== 'bf16' && !f.phone) {
        const t = el('text', { x: f.X(p.bits) + 10, y: f.Y(p.err) + 4, class: 'dlab' }, f.svg); t.textContent = LAB[p.r.name];
      }
      const h = el('circle', { cx: f.X(p.bits), cy: f.Y(p.err), r: 12, class: 'hit' }, g);
      const show = () => showTip(box, tip, `<b>${p.r.name}</b>${p.r.group ? `<div class="note">${p.r.group}</div>` : ''}<div class="r"><span>bits per latent</span><b>${p.perTok}</b></div><div class="r"><span>bits per point and field</span><b>${p.bitsRaw}</b></div><div class="r"><span>relative L1 error</span><b>${p.errRaw}%</b></div>`, f.X(p.bits), f.Y(p.err));
      h.addEventListener('pointerenter', show); h.addEventListener('pointerdown', show); h.addEventListener('pointerleave', () => { tip.hidden = true; });
    });
  }
  draw(); onTheme(draw); resizeRedraw(box, draw);
}

// ── error relative to the tokens at the same rate (rd_isorate) ──────────────────────────────────────────────────────
function isorate(R) {
  const box = $('iso-chart'); if (!box) return;
  const tip = box.querySelector('.chart-tip');
  const cols = R.isorate.columns.filter((c) => c !== 'bits/token' && c !== 'geo. mean');
  $('iso-legend').innerHTML = `<span>${legendSvg('circle', cssVar(FLT))}floating point</span><span>${legendSvg('circle', cssVar(SQC))}scalar quantization</span><span><i class="sq" style="width:2px;height:12px;background:${cssVar('--muted')}"></i>tokens = 1</span>`;
  function draw() {
    box.querySelectorAll('svg').forEach((s) => s.remove());
    const W = box.clientWidth || 700, phone = W < 560;
    const lab = phone ? 128 : 220, right = 18, top = 30, rowH = 26;
    const rows = R.isorate.rows;
    const ext = rows.map((r) => { const rs = cols.map((c) => r.ranges[c]).filter(Boolean); return [Math.min(...rs.map((x) => x[0])), Math.max(...rs.map((x) => x[1]))]; });
    const lo = Math.log10(0.8), hi = Math.log10(Math.max(...ext.map((e) => e[1])) * 1.25);
    const X = (v) => lab + (Math.log10(v) - lo) / (hi - lo) * (W - lab - right);
    const H = top + rows.length * rowH + 30;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': 'Error of each format relative to the tokens at the same rate' });
    [1, 2, 5, 10, 20].filter((t) => Math.log10(t) <= hi).forEach((t) => {
      el('line', { x1: X(t), x2: X(t), y1: top - 6, y2: H - 26, class: 'gridl' }, svg);
      const tx = el('text', { x: X(t), y: top - 12, 'text-anchor': 'middle', class: 'tick' }, svg); tx.textContent = `${t}×`;
    });
    el('line', { x1: X(1), x2: X(1), y1: top - 6, y2: H - 26, stroke: cssVar('--text-soft'), 'stroke-width': 1.6 }, svg);
    const lt = el('text', { x: X(1) - 6, y: H - 10, 'text-anchor': 'end', class: 'tick' }, svg); lt.textContent = '← better than tokens';
    rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2, c = cssVar(r.name.startsWith('SQ') ? SQC : FLT);
      const g = el('g', { class: 'row' }, svg);
      el('rect', { x: 0, y: y - rowH / 2 + 1, width: W, height: rowH - 2, rx: 6, fill: 'transparent' }, g);
      const t = el('text', { x: 4, y: y + 4, class: 'dlab' }, g); t.textContent = phone ? r.name.replace('bits per channel', 'b/ch').replace('-bit morphology', 'b morph.') : r.name;
      const [a, b] = ext[i];
      el('line', { x1: X(a), x2: X(b), y1: y, y2: y, stroke: c, 'stroke-width': 3, 'stroke-linecap': 'round', opacity: 0.45 }, g);
      marker(g, 'circle', X(r.values['geo. mean']), y, c, 5.5);
      const v = el('text', { x: X(b) + 8, y: y + 4, class: 'tick' }, g); v.textContent = `${r.cells['geo. mean']}×`;
      const show = (e) => {
        const bb = box.getBoundingClientRect();
        showTip(box, tip, `<b>${r.name}</b> <span class="muted">(${r.cells['bits/token']} bits per latent)</span>${cols.map((c2) => `<div class="r"><span>${shortName(c2)}</span><b>${r.cells[c2] === '–' ? 'curve does not reach' : r.cells[c2] + '×'}</b></div>`).join('')}<div class="r"><span>geometric mean</span><b>${r.cells['geo. mean']}×</b></div>`, e.clientX - bb.left, e.clientY - bb.top);
      };
      g.addEventListener('pointerenter', show); g.addEventListener('pointermove', show); g.addEventListener('pointerdown', show);
      g.addEventListener('pointerleave', () => { tip.hidden = true; });
    });
    box.insertBefore(svg, tip);
  }
  draw(); onTheme(draw); resizeRedraw(box, draw);
}

// ── error against rate by data type (nmax_types) ───────────────────────────────────────────────────────────────────
const TRAINED = new Set(['16', '32', '64']);
function nmaxTypes(R) {
  const box = $('nt-chart'); if (!box) return;
  const tip = box.querySelector('.chart-tip');
  const cols = [FLT, TOK, SQC];
  const types = R.nmax_types;
  const colour = (i) => (types[i].type.startsWith('all') ? cssVar('--text-soft') : cssVar(cols[i]));
  $('nt-legend').innerHTML = types.map((t, i) => `<span>${legendSvg('circle', colour(i))}${t.type}</span>`).join('');
  function draw() {
    const xs = types.flatMap((t) => Object.values(t.bits)), ys = types.flatMap((t) => Object.values(t.err));
    const f = loglogFrame(box, xs, ys, { xTitle: 'bits per point and field', yTitle: 'relative L1 error, %', H: 380 });
    types.forEach((t, i) => {
      const keys = Object.keys(t.bits).sort((a, b) => t.bits[a] - t.bits[b]);
      const all = t.type.startsWith('all');
      line(f.svg, keys.map((k) => [f.X(t.bits[k]), f.Y(t.err[k])]), colour(i), all ? '6 4' : '');
      keys.forEach((k) => {
        const g = el('g', {}, f.svg);
        marker(g, TRAINED.has(k) ? 'circle' : 'ring', f.X(t.bits[k]), f.Y(t.err[k]), colour(i), 4.6);
        if (all && !f.phone) { const lb = el('text', { x: f.X(t.bits[k]), y: f.Y(t.err[k]) + 17, 'text-anchor': 'middle', class: 'tick' }, f.svg); lb.textContent = k; }
        const h = el('circle', { cx: f.X(t.bits[k]), cy: f.Y(t.err[k]), r: 11, class: 'hit' }, g);
        const show = () => showTip(box, tip, `<b>${t.type}</b><div class="r"><span>leaf size</span><b>${k} points${TRAINED.has(k) ? '' : ' (not trained)'}</b></div><div class="r"><span>bits per point and field</span><b>${t.bits_raw[k]}</b></div><div class="r"><span>relative L1 error</span><b>${t.err_raw[k]}%</b></div>`, f.X(t.bits[k]), f.Y(t.err[k]));
        h.addEventListener('pointerenter', show); h.addEventListener('pointerdown', show); h.addEventListener('pointerleave', () => { tip.hidden = true; });
      });
    });
  }
  draw(); onTheme(draw); resizeRedraw(box, draw);
}

// ── every point dataset against the leaf size (nmax_datasets) ──────────────────────────────────────────────────────
function nmaxDatasets(R) {
  const box = $('nd-chart'); if (!box) return;
  const tip = box.querySelector('.chart-tip');
  const rows = R.nmax_datasets.rows, cols = R.nmax_datasets.columns;
  const groups = [...new Set(rows.map((r) => r.group))];
  let group = groups[1] || groups[0], sel = rows.find((r) => r.group === group).name;
  const segG = $('nd-groups'), chips = $('nd-chips');
  segG.innerHTML = groups.map((g) => `<button type="button" data-v="${g}">${g.replace(' and point clouds', '').replace(' point clouds', '')}</button>`).join('');
  segG.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; group = b.dataset.v; sel = rows.find((r) => r.group === group).name; draw(); });
  chips.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; sel = b.dataset.v; draw(); });
  const nmax = cols.map(Number);
  function draw() {
    segG.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === group)));
    const G = rows.filter((r) => r.group === group);
    chips.innerHTML = G.map((r) => `<button type="button" class="chip" data-v="${r.name}" aria-pressed="${r.name === sel}">${r.name}${r.heldout ? '<span class="ho">*</span>' : ''}</button>`).join('');
    const ys = G.flatMap((r) => cols.map((c) => r.values[c])).filter(Boolean);
    const f = loglogFrame(box, nmax, ys, { xTitle: 'leaf size n_max, points per patch', yTitle: 'relative L1 error, %', H: 340, xTicks: nmax });
    G.filter((r) => r.name !== sel).forEach((r) => line(f.svg, cols.map((c) => [f.X(+c), f.Y(r.values[c])]), `rgba(${cssVar('--ink-rgb')}, 0.22)`));
    const r = G.find((x) => x.name === sel);
    line(f.svg, cols.map((c) => [f.X(+c), f.Y(r.values[c])]), cssVar(TOK));
    cols.forEach((c) => {
      const g = el('g', {}, f.svg);
      marker(g, TRAINED.has(c) ? 'circle' : 'ring', f.X(+c), f.Y(r.values[c]), cssVar(TOK));
      const t = el('text', { x: f.X(+c), y: f.Y(r.values[c]) - 11, 'text-anchor': 'middle', class: 'tick' }, f.svg); t.textContent = r.cells[c];
      const h = el('circle', { cx: f.X(+c), cy: f.Y(r.values[c]), r: 12, class: 'hit' }, g);
      const show = () => showTip(box, tip, `<b>${r.name}</b>${r.heldout ? ' <span class="muted">(held out)</span>' : ''}<div class="r"><span>leaf size</span><b>${c} points${TRAINED.has(c) ? '' : ' (not trained)'}</b></div><div class="r"><span>relative L1 error</span><b>${r.cells[c]}%</b></div>`, f.X(+c), f.Y(r.values[c]));
      h.addEventListener('pointerenter', show); h.addEventListener('pointerdown', show); h.addEventListener('pointerleave', () => { tip.hidden = true; });
    });
  }
  draw(); onTheme(draw); resizeRedraw(box, draw);
}
