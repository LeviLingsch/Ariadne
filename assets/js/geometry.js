// The geometry article (geometry.html): a signed-distance illustration computed in the browser, the paper's geometry
// tables as charts (accuracy against rate per leaf size; Ariadne against the point-cloud codecs; whole samples), and a
// gallery of true and decoded surfaces. Every number shown comes from assets/data/paper.json and viewer.json
// (build.py: the paper's tables and macros), except the illustration's, which are computed live and labelled so.
import { loadJSON, cssVar, onTheme, cmap, cssGradient, fmtNum } from './common.js';
import { el, marker, legendSvg, loglogFrame, line, showTip, resizeRedraw, toc } from './plot.js';

const $ = (id) => document.getElementById(id);

Promise.all([loadJSON('assets/data/paper.json'), loadJSON('assets/data/viewer.json')]).then(([P, V]) => {
  leafChart(P);
  rdChart(P);
  gallery(P, V);
  wholeSamples(P);
}).catch((e) => console.error(e));
sdfIllustration();
toc();

// ── accuracy against rate, per leaf size (tables/geometry.tex) ───────────────────────────────────────────────────
function leafChart(P) {
  const box = $('leaf-chart'); if (!box) return;
  const tip = box.querySelector('.chart-tip');
  const rows = P.geometry.geometry;
  const corpora = [['ABC', '--s-cnn'], ['Thingi10K', '--s-ariadne'], ['GSO', '--s-sp']];
  const bodies = rows.filter((r) => !corpora.some(([n]) => n === r.dataset));
  $('leaf-legend').innerHTML = corpora.map(([n, c]) => `<span>${legendSvg('circle', cssVar(c))}${n}</span>`).join('')
    + `<span>${legendSvg('diamond', cssVar('--muted'))}aerodynamic bodies</span>`;
  function draw() {
    const f = loglogFrame(box, rows.map((r) => r.bits), rows.map((r) => r.acc), { xTitle: 'bits per surface point (tokens and octree)', yTitle: 'surface error, point spacings', H: 360 });
    corpora.forEach(([name, c], k) => {
      const pts = rows.filter((r) => r.dataset === name).sort((a, b) => a.bits - b.bits);
      line(f.svg, pts.map((r) => [f.X(r.bits), f.Y(r.acc)]), cssVar(c));
      pts.forEach((r) => {
        const g = el('g', {}, f.svg);
        marker(g, 'circle', f.X(r.bits), f.Y(r.acc), cssVar(c));
        if (k === 0) { const t = el('text', { x: f.X(r.bits), y: f.Y(r.acc) + 19, 'text-anchor': 'middle', class: 'tick' }, f.svg); t.textContent = `n ${r.nmax_raw}`; }
        hit(g, f.X(r.bits), f.Y(r.acc), r);
      });
      const last = pts[0];
      const t = el('text', { x: f.X(last.bits) - 10, y: f.Y(last.acc) + 4, 'text-anchor': 'end', class: 'dlab' }, f.svg); t.textContent = name;
    });
    bodies.forEach((r) => {
      const g = el('g', {}, f.svg);
      marker(g, 'diamond', f.X(r.bits), f.Y(r.acc), cssVar('--muted'));
      const t = el('text', { x: f.X(r.bits) + 10, y: f.Y(r.acc) + 4, class: 'dlab' }, f.svg); t.textContent = r.dataset + (r.heldout ? ' *' : '');
      hit(g, f.X(r.bits), f.Y(r.acc), r);
    });
  }
  function hit(g, x, y, r) {
    const h = el('circle', { cx: x, cy: y, r: 14, class: 'hit' }, g);
    const show = () => showTip(box, tip, `<b>${r.dataset}</b>${r.heldout ? ' <span class="muted">(held out)</span>' : ''}
      <div class="r"><span>leaf size</span><b>${r.nmax_raw} points</b></div><div class="r"><span>bits per point</span><b>${r.bits_raw}</b></div>
      <div class="r"><span>acc</span><b>${r.acc_raw} spacings</b></div><div class="r"><span>missed surface</span><b>${r.missed_raw}%</b></div>
      <div class="r"><span>test items</span><b>${r.items_raw}</b></div>`, x * box.clientWidth / (box.querySelector('svg').viewBox.baseVal.width || 1), y);
    h.addEventListener('pointerenter', show); h.addEventListener('pointerdown', show);
    h.addEventListener('pointerleave', () => { tip.hidden = true; });
  }
  draw();
  onTheme(draw);
  resizeRedraw(box, draw);
}

// ── against the codecs, at matched bits (tables/geometry_rd.tex, geometry_rd_points.tex) ───────────────────────────
function rdChart(P) {
  const box = $('rd-chart'); if (!box) return;
  const tip = box.querySelector('.chart-tip');
  const rows = P.geometry.rd, pts = P.geometry.rd_points;
  const sets = [...new Set(rows.map((r) => r.dataset))];
  const corpora = new Set(pts.map((r) => r.dataset));
  let set = sets[0], withPts = false, asTable = false;
  const SER = [
    { key: 'opt', label: 'Ariadne, optimized tokens', color: '--s-ariadne', shape: 'circle' },
    { key: 'enc', label: 'Ariadne, encoder’s tokens', color: '--s-ariadne', shape: 'ring', dash: '6 4' },
    { key: 'gpcc', label: 'G-PCC octree', color: '--s-codec', shape: 'square' },
    { key: 'mls', label: 'G-PCC + MLS', color: '--s-codec', shape: 'diamond' },
    { key: 'trisoup', label: 'G-PCC trisoup', color: '--s-codec', shape: 'triangle' },
    { key: 'draco', label: 'Draco', color: '--s-codec', shape: 'circle', dash: '2 3' },
  ];
  const PTS = [
    { key: 'pts_opt', label: 'Ariadne opt., field from the points', color: '--s-sp', shape: 'circle' },
    { key: 'pts_enc', label: 'Ariadne enc., field from the points', color: '--s-sp', shape: 'ring', dash: '6 4' },
  ];
  const segSets = $('rd-sets');
  segSets.innerHTML = sets.map((s) => `<button type="button" data-set="${s}" aria-pressed="${s === set}">${s.replace('DrivAerNet++', 'DrivAerNet++')}${rows.find((r) => r.dataset === s).heldout ? '*' : ''}</button>`).join('');
  segSets.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; set = b.dataset.set; draw(); });
  $('rd-points').addEventListener('click', () => { withPts = !withPts; draw(); });
  $('rd-table').addEventListener('click', () => { asTable = !asTable; draw(); });

  function draw() {
    segSets.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.set === set)));
    const ptsOK = corpora.has(set);
    $('rd-points').hidden = !ptsOK;
    $('rd-points').setAttribute('aria-pressed', String(withPts && ptsOK));
    $('rd-table').setAttribute('aria-pressed', String(asTable));
    const R = rows.filter((r) => r.dataset === set).sort((a, b) => a.bits - b.bits);
    const Pt = ptsOK && withPts ? pts.filter((r) => r.dataset === set) : [];
    const series = [...SER, ...(Pt.length ? PTS : [])];
    $('rd-legend').innerHTML = series.map((s) => `<span>${legendSvg(s.shape, cssVar(s.color))}${s.label}</span>`).join('');
    const tw = $('rd-tablewrap');
    tw.hidden = !asTable; box.hidden = asTable; $('rd-legend').hidden = asTable;
    if (asTable) { tw.innerHTML = table(R, Pt); return; }
    // values per rate: the rows of the codec table (and of the points-only table at the same leaves)
    const val = (r, k) => {
      if (k.startsWith('pts_')) { const p = Pt.find((q) => q.leaf === r.leaf); return p ? { v: p[k], raw: p[k + '_raw'], beyond: false } : null; }
      return r[k] == null ? null : { v: r[k], raw: r[k + '_raw'], beyond: !!r[k + '_beyond'] };
    };
    const ys = R.flatMap((r) => series.map((s) => val(r, s.key)).filter(Boolean).map((o) => o.v));
    const f = loglogFrame(box, R.map((r) => r.bits), ys, { xTitle: 'bits per surface point', yTitle: 'surface error, point spacings', H: 400 });
    [...series].reverse().forEach((s) => {
      const p = R.map((r) => [r, val(r, s.key)]).filter(([, o]) => o);
      line(f.svg, p.map(([r, o]) => [f.X(r.bits), f.Y(o.v)]), cssVar(s.color), s.dash);
      p.forEach(([r, o]) => marker(f.svg, s.shape, f.X(r.bits), f.Y(o.v), cssVar(s.color), 5.2, o.beyond));
    });
    R.forEach((r) => {                                  // leaf labels and a hover band per rate
      const t = el('text', { x: f.X(r.bits), y: f.mt + 12, 'text-anchor': 'middle', class: 'tick' }, f.svg); t.textContent = `leaf ${r.leaf_raw}`;
      const band = el('rect', { x: f.X(r.bits) - 16, y: f.mt, width: 32, height: f.H - f.mt - f.mb, class: 'hit' }, f.svg);
      const show = (e) => {
        const b = box.getBoundingClientRect();
        const lines = series.map((s) => { const o = val(r, s.key); return o ? `<div class="r"><span><i style="background:${cssVar(s.color)}"></i>${s.label}</span><b>${o.raw}</b></div>` : ''; }).join('');
        showTip(box, tip, `<b>${set}, leaves of ${r.leaf_raw} points</b><div class="note" style="margin:2px 0 6px">${r.bits_raw} bits per point · strongest codec / Ariadne opt. ${r.ratio_raw}</div>${lines}
          <div class="note" style="margin-top:6px">missed surface: Ariadne opt. ${r.missed_opt_raw}, best codec ${r.missed_codec_raw}</div>`, e.clientX - b.left, e.clientY - b.top);
      };
      band.addEventListener('pointerenter', show); band.addEventListener('pointermove', show); band.addEventListener('pointerdown', show);
      band.addEventListener('pointerleave', () => { tip.hidden = true; });
    });
  }
  function table(R, Pt) {
    const cols = [['leaf', 'leaf'], ['bits', 'bits/pt'], ['enc', 'encoder'], ['opt', 'optimized'], ['gpcc', 'G-PCC oct.'], ['mls', '+ MLS'], ['trisoup', 'trisoup'], ['draco', 'Draco'], ['ratio', 'best codec / opt.'], ['missed_opt', 'missed, opt.'], ['missed_codec', 'missed, codec']];
    let h = `<div class="table-scroll"><table class="ds-table full"><thead><tr>${cols.map(([, l]) => `<th>${l}</th>`).join('')}</tr></thead><tbody>`;
    h += R.map((r) => `<tr>${cols.map(([k]) => `<td>${r[k + '_raw'] ?? ''}</td>`).join('')}</tr>`).join('');
    h += '</tbody></table></div>';
    if (Pt.length) {
      const c2 = [['leaf', 'leaf'], ['bits', 'bits/pt'], ['mesh_enc', 'mesh: encoder'], ['mesh_opt', 'mesh: optimized'], ['pts_enc', 'points: encoder'], ['pts_opt', 'points: optimized'], ['codec', 'strongest codec'], ['ratio', 'codec / opt. (points)']];
      h += `<div class="table-scroll" style="margin-top:12px"><table class="ds-table full"><thead><tr>${c2.map(([, l]) => `<th>${l}</th>`).join('')}</tr></thead><tbody>${Pt.map((r) => `<tr>${c2.map(([k]) => `<td>${r[k + '_raw'] ?? ''}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    }
    return h + '<p class="note">Surface error (acc) in median point spacings; * beyond some items’ settings of the codec, mean over the items it covers; –: under half of the items covered.</p>';
  }
  draw();
  onTheme(draw);
  resizeRedraw(box, draw);
}

// ── gallery: true and decoded surfaces with a handle ─────────────────────────────────────────────────────────────
function compare(host, a, b, tagA, tagB, alt) {
  host.innerHTML = `<div class="compare"><img alt="${alt}: ${tagA}" src="${a}" loading="lazy"><img class="over" alt="${alt}: ${tagB}" src="${b}" loading="lazy">
    <div class="divider"></div><div class="handle" role="slider" tabindex="0" aria-label="Comparison position" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">⇔</div>
    <span class="tag l">${tagA}</span><span class="tag r">${tagB}</span></div>`;
  const box = host.querySelector('.compare'), over = box.querySelector('.over'), div = box.querySelector('.divider'), hd = box.querySelector('.handle');
  let pos = 50, drag = false;
  const set = (p) => { pos = Math.max(0, Math.min(100, p)); over.style.clipPath = `inset(0 0 0 ${pos}%)`; div.style.left = hd.style.left = `${pos}%`; hd.setAttribute('aria-valuenow', String(Math.round(pos))); };
  const ev = (e) => { const r = box.getBoundingClientRect(); set((e.clientX - r.left) / r.width * 100); };
  box.addEventListener('pointerdown', (e) => { drag = true; box.setPointerCapture(e.pointerId); ev(e); });
  box.addEventListener('pointermove', (e) => { if (drag) ev(e); });
  box.addEventListener('pointerup', () => { drag = false; });
  hd.addEventListener('keydown', (e) => { if (e.key === 'ArrowLeft') set(pos - 5); if (e.key === 'ArrowRight') set(pos + 5); });
  set(50);
}
function gallery(P, V) {
  const g = $('gallery-grid'); if (!g) return;
  const m = P.macros;
  const cards = [
    { name: 'DrivAerNet++', note: 'Fig. 1', a: 'assets/img/method/geo_strip_t.webp', b: 'assets/img/method/geo_strip_r.webp', tagA: 'true points', tagB: 'decoded',
      meta: `acc <b>${m.ppgeoStripAcc}</b> spacings · <b>${m.ppgeoStripBits}</b> bits per point, ${m.ppgeoStripRatio}× fewer than single-precision coordinates · encoded in ${m.ppgeoStripTime}`,
      lic: 'DrivAerNet++: CC BY-NC 4.0, shown for non-commercial research.' },
    { name: 'ABC flange', note: 'Fig. 1', a: 'assets/img/method/geo_leaves.webp', b: 'assets/img/method/geo_surf.webp', tagA: 'truth, leaves', tagB: 'decoded, error',
      meta: `<b>${m.ppgeoLeaves}</b> tokens · <b>${m.ppgeoBpp}</b> bits per point · acc <b>${m.ppgeoAcc}</b> spacings · ${m.ppgeoMissed}% missed`,
      lic: 'ABC: Onshape Terms of Use.' },
  ];
  ['geo_thingi10k', 'geo_gso', 'geo_superwing', 'geo_nasa_crm'].forEach((k) => {
    const it = V.items[k]; if (!it) return;
    cards.push({ name: it.name, held: it.heldout, a: `assets/img/viewer/${k}/truth.webp`, b: `assets/img/viewer/${k}/tokens.webp`, tagA: 'true points', tagB: 'decoded',
      meta: `test item ${it.item} · acc <b>${fmtNum(it.acc_tokens)}</b> spacings · ${fmtNum(100 * it.missed_tokens)}% missed · set: ${it.table1.raw.compression} fewer bits than coordinates`,
      lic: `${it.name}: ${it.licence === 'none' ? 'no licence stated' : it.licence}. ${it.notice}` });
  });
  g.innerHTML = cards.map((c, i) => `<div class="gcard reveal visible"><div data-cmp="${i}"></div><h3>${c.name}${c.note ? ` <span class="pill lic">${c.note}</span>` : ''}${c.held ? ' <span class="pill ho">held out</span>' : ''}</h3><p class="meta">${c.meta}</p><p class="lic">${c.lic}</p></div>`).join('');
  cards.forEach((c, i) => compare(g.querySelector(`[data-cmp="${i}"]`), c.a, c.b, c.tagA, c.tagB, c.name));
}

// ── whole samples (tables/e2e.tex) ───────────────────────────────────────────────────────────────────────────────
function wholeSamples(P) {
  const bars = $('e2e-bars'); if (!bars) return;
  const rows = P.geometry.e2e;
  const sets = [...new Set(rows.map((r) => r.dataset))];
  const leaves = [...new Set(rows.map((r) => r.leaf_raw))];
  let set = sets[0], leaf = '32';
  const segS = $('e2e-sets'), segL = $('e2e-leaf');
  segS.innerHTML = sets.map((s) => `<button type="button" data-v="${s}">${s}</button>`).join('');
  segL.innerHTML = leaves.map((l) => `<button type="button" data-v="${l}">leaf ${l}</button>`).join('');
  segS.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { set = b.dataset.v; draw(); } });
  segL.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { leaf = b.dataset.v; draw(); } });
  function draw() {
    segS.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === set)));
    segL.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === leaf)));
    const r = rows.find((x) => x.dataset === set && x.leaf_raw === leaf);
    const max = r.fp32_bits;
    const w = (v) => `${(100 * v / max).toFixed(2)}%`;
    const neutral = 'rgba(var(--ink-rgb), 0.22)';
    const bar = (name, sub, segs, val) => `<div class="e2e-bar"><div class="name">${name}<small>${sub}</small></div>
      <div class="track"><span class="bars">${segs.map(([v, c, t]) => `<span class="seg" title="${t || ''}" style="width:${w(v)};background:${c}"></span>`).join('')}</span><span class="val">${val}</span></div></div>`;
    bars.innerHTML = bar('Single precision', 'coordinates and fields', [[max, neutral]], `${max} <small>bits</small>`)
      + bar('Single-precision coordinates', 'with field tokens', [[r.fp32_points_tokens_bits, neutral]], `${r.fp32_points_tokens_bits} <small>bits · ${r.fp32_points_tokens_ratio}</small>`)
      + bar('Ariadne, all tokens', `geometry + fields, leaves of ${leaf}`, [[r.geo_bits, 'var(--violet)', 'geometry: octree and level-set tokens'], [r.field_bits, 'var(--accent)', 'fields: field tokens and side information']], `${r.total_bits_raw} <small>bits · ${r.ratio_raw}</small>`)
      + `<p class="note" style="margin:0"><span style="color:var(--violet)">■</span> geometry ${r.geo_bits_raw} bits (octree and level-set tokens) &nbsp; <span style="color:var(--accent)">■</span> fields ${r.field_bits_raw} bits (field tokens and side information)</p>`;
    $('e2e-kv').innerHTML = `
      <div><div class="k">Entropy-coded tokens</div><div class="v">${r.ratio_ec_raw}<small> fewer bits</small></div></div>
      <div><div class="k">Geometry acc, enc. / opt.</div><div class="v">${r.acc_raw.replace(' / ', ' <small>/</small> ')}<small> spacings</small></div></div>
      <div><div class="k">Field error, stored / decoded surface</div><div class="v">${r.err_stored_raw.split(' / ')[0]}<small>% / </small>${r.err_decoded_raw.split(' / ')[0]}<small>%, encoder</small></div></div>`;
  }
  draw();
}

// ── the signed-distance illustration (not Ariadne's output: a made-up 2D shape) ───────────────────────────────────
function sdfIllustration() {
  const cv = $('sdf-canvas'); if (!cv) return;
  const ctx = cv.getContext('2d');
  const R = 0.86, holes = [[0, 0, 0.2], [0.5, 0, 0.12], [-0.5, 0, 0.12], [0, 0.5, 0.12], [0, -0.5, 0.12]];
  const psi = (x, y) => Math.max(Math.hypot(x, y) - R, ...holes.map(([cx, cy, r]) => r - Math.hypot(x - cx, y - cy)));
  // boundary points, about evenly spaced with a little seeded jitter
  let seed = 7; const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };
  const pts = [];
  // denser on the small holes than on the rim, as meshes refine at small features: leaves of many sizes
  [[0, 0, R, 0.06], ...holes.map((h) => [...h, 0.011])].forEach(([cx, cy, r, ds]) => {
    const n = Math.round(2 * Math.PI * r / ds);
    for (let i = 0; i < n; i++) { const a = (i + 0.35 * (rnd() - 0.5)) / n * 2 * Math.PI; pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); }
  });
  let nmax = 12, mode = 'scaled', leaves = [], hover = -1;
  function build() {
    leaves = [];
    const split = (x0, y0, h, idx, depth) => {
      if (idx.length > nmax && depth < 8) {
        const q = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
        q.forEach(([sx, sy]) => {
          const cx = x0 + sx * h / 2, cy = y0 + sy * h / 2;
          split(cx, cy, h / 2, idx.filter((i) => Math.abs(pts[i][0] - cx) <= h / 2 && Math.abs(pts[i][1] - cy) <= h / 2 && !(sx < 0 && pts[i][0] === cx + h / 2) && !(sy < 0 && pts[i][1] === cy + h / 2)), depth + 1);
        });
      } else if (idx.length) leaves.push({ cx: x0, cy: y0, h, n: idx.length });
    };
    split(0, 0, 1, pts.map((_, i) => i), 0);
    leaves.forEach((L) => { L.v = []; for (const a of [-1, 0, 1]) for (const b of [-1, 0, 1]) { const x = L.cx + a * L.h, y = L.cy + b * L.h; L.v.push([x, y, psi(x, y)]); } });
  }
  function draw() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.clientWidth * dpr;
    if (!W) return;
    cv.width = cv.height = Math.round(W);
    const pad = W * 0.04, S = W - 2 * pad, X = (x) => pad + (x + 1) / 2 * S, Y = (y) => pad + (1 - (y + 1) / 2) * S;
    ctx.clearRect(0, 0, W, W);
    const ink = cssVar('--ink-rgb');
    const maxRaw = Math.max(...leaves.flatMap((L) => L.v.map((c) => Math.abs(c[2]))));
    const lim = mode === 'scaled' ? 2 : maxRaw;
    $('sdf-lo').textContent = mode === 'scaled' ? '−2' : `−${lim.toFixed(2)}`;
    $('sdf-hi').textContent = mode === 'scaled' ? '+2' : `+${lim.toFixed(2)}`;
    $('sdf-ramp').style.background = cssGradient('rdbu');
    // the true outline
    ctx.strokeStyle = `rgba(${ink}, 0.5)`; ctx.lineWidth = 1.2 * dpr;
    [[0, 0, R], ...holes].forEach(([cx, cy, r]) => { ctx.beginPath(); ctx.arc(X(cx), Y(cy), r / 2 * S, 0, 6.2832); ctx.stroke(); });
    leaves.forEach((L, k) => {
      const h = L.h / 2 * S;
      ctx.strokeStyle = k === hover ? cssVar('--accent') : `rgba(${ink}, 0.22)`; ctx.lineWidth = (k === hover ? 2 : 1) * dpr;
      ctx.strokeRect(X(L.cx) - h, Y(L.cy) - h, 2 * h, 2 * h);
      const r = Math.max(1.6 * dpr, Math.min(h * 0.16, 6 * dpr));
      L.v.forEach(([x, y, v]) => {
        const val = mode === 'scaled' ? v / L.h : v;
        const c = cmap('rdbu', 0.5 + 0.5 * Math.max(-1, Math.min(1, val / lim)));
        ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.beginPath(); ctx.arc(X(x), Y(y), r, 0, 6.2832); ctx.fill();
      });
    });
    ctx.fillStyle = `rgba(${ink}, 0.8)`;
    pts.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(X(x), Y(y), 1.1 * dpr, 0, 6.2832); ctx.fill(); });
    cv._map = { pad, S, dpr };
  }
  function readout() {
    const o = $('sdf-readout');
    if (hover < 0) { o.innerHTML = `<b>${leaves.length}</b> leaves of at most ${nmax} boundary points, <b>${9 * leaves.length}</b> carriers. Hover or tap a leaf.`; return; }
    const L = leaves[hover], raw = L.v.map((c) => c[2]), sc = raw.map((v) => v / L.h);
    const f = (v) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(v === 0 ? 0 : 3);
    o.innerHTML = `<div class="big">leaf half-size ${L.h.toPrecision(3)}</div>${L.n} boundary points<br>ψ at its carriers: ${f(Math.min(...raw))} to ${f(Math.max(...raw))}<br>ψ / half-size: <b>${f(Math.min(...sc))} to ${f(Math.max(...sc))}</b>`;
  }
  cv.addEventListener('pointermove', pick); cv.addEventListener('pointerdown', pick);
  cv.addEventListener('pointerleave', () => { hover = -1; draw(); readout(); });
  function pick(e) {
    const r = cv.getBoundingClientRect(), m = cv._map; if (!m) return;
    const x = ((e.clientX - r.left) * m.dpr - m.pad) / m.S * 2 - 1, y = 1 - ((e.clientY - r.top) * m.dpr - m.pad) / m.S * 2;
    const k = leaves.findIndex((L) => Math.abs(x - L.cx) <= L.h && Math.abs(y - L.cy) <= L.h);
    if (k !== hover) { hover = k; draw(); readout(); }
  }
  $('sdf-mode').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; mode = b.dataset.mode; $('sdf-mode').querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); draw(); });
  $('sdf-nmax').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; nmax = +b.dataset.n; hover = -1; $('sdf-nmax').querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); build(); draw(); readout(); });
  onTheme(draw);
  new ResizeObserver(draw).observe(cv);
  build(); draw(); readout();
}
