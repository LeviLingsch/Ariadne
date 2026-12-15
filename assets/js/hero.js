// The hero: the main example of the paper's Fig. 1 (NACA 2412, GAOT test item 91) at its 8,000 points, with the 555
// leaves of its quadtree. A lens magnifies one patch: the one under the pointer, or, when idle, a tour of patches that
// starts at the patch P of Fig. 1 and its token. Data: assets/data/hero.json (tools/export_figure1.py).
import { loadJSON, cssVar, onTheme, cmap } from './common.js';

const canvas = document.getElementById('hero-canvas');
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

if (canvas) loadJSON('assets/data/hero.json').then(init).catch((e) => console.error(e));

function init(d) {
  const ctx = canvas.getContext('2d');
  const tag = document.getElementById('hero-tag');
  const N = d.x.length, L = d.leaves.h.length;
  const err = d.t.map((t, i) => Math.abs(d.r[i] - t));
  const eSorted = [...err].sort((a, b) => a - b);
  const eMax = eSorted[Math.floor(0.99 * (N - 1))];
  // the domain: the bounding square of the root leaf
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let k = 0; k < L; k++) {
    const h = d.leaves.h[k];
    x0 = Math.min(x0, d.leaves.cx[k] - h); x1 = Math.max(x1, d.leaves.cx[k] + h);
    y0 = Math.min(y0, d.leaves.cy[k] - h); y1 = Math.max(y1, d.leaves.cy[k] + h);
  }
  const span = Math.max(x1 - x0, y1 - y0);
  const depth = d.leaves.h.map((h) => Math.round(Math.log2(span / (2 * h))));
  const maxDepth = Math.max(...depth);
  // points per leaf
  const members = Array.from({ length: L }, () => []);
  for (let i = 0; i < N; i++) {
    const k = leafAt(d.x[i], d.y[i]);
    if (k >= 0) members[k].push(i);
  }
  const tourable = [];
  for (let k = 0; k < L; k++) if (members[k].length >= 18) tourable.push(k);

  let W = 0, S = 1, pad = 0, dpr = 1, mode = 't';
  let base = null;            // offscreen canvas: leaves and points of the current mode
  let lens = d.P, hover = false, intro = reduce ? 1 : 0, t0 = performance.now();
  let colors = readColors();

  function readColors() {
    return { ink: cssVar('--ink-rgb'), accent: cssVar('--accent'), well: cssVar('--well'), muted: cssVar('--muted'),
      text: cssVar('--text'), tagBg: cssVar('--tag-bg'), tagText: cssVar('--tag-text') };
  }
  function leafAt(x, y) {
    for (let k = 0; k < L; k++) {
      const h = d.leaves.h[k];
      if (Math.abs(x - d.leaves.cx[k]) <= h && Math.abs(y - d.leaves.cy[k]) <= h) return k;
    }
    return -1;
  }
  const X = (x) => pad + (x - x0) / span * S;
  const Y = (y) => pad + (1 - (y - y0) / span) * S;
  function color(i) {
    if (mode === 'e') return cmap('magma', 0.08 + 0.92 * Math.min(err[i] / eMax, 1));
    const v = mode === 't' ? d.t[i] : d.r[i];
    return cmap('viridis', (v - d.range[0]) / (d.range[1] - d.range[0]));
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = canvas.clientWidth * dpr;
    if (!W) return;
    canvas.width = canvas.height = Math.round(W);
    pad = W * 0.035; S = W - 2 * pad;
    drawBase();
  }

  function drawBase(progress = 1) {
    base = base || document.createElement('canvas');
    base.width = base.height = canvas.width;
    const b = base.getContext('2d');
    b.clearRect(0, 0, base.width, base.height);
    // leaves, coarse to fine as the intro runs
    const shownDepth = progress * (maxDepth + 1);
    b.lineWidth = Math.max(1, dpr * 0.7);
    for (let k = 0; k < L; k++) {
      const a = Math.min(Math.max(shownDepth - depth[k], 0), 1);
      if (a <= 0) continue;
      const h = d.leaves.h[k] / span * S;
      b.strokeStyle = `rgba(${colors.ink}, ${0.16 * a})`;
      b.strokeRect(X(d.leaves.cx[k]) - h, Y(d.leaves.cy[k]) - h, 2 * h, 2 * h);
    }
    // points
    const pa = Math.min(Math.max((progress - 0.35) / 0.65, 0), 1);
    if (pa > 0) {
      const r = Math.max(1.1, W / 420);
      b.globalAlpha = pa;
      for (let i = 0; i < N; i++) {
        const c = color(i);
        b.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
        b.beginPath(); b.arc(X(d.x[i]), Y(d.y[i]), r, 0, 6.2832); b.fill();
      }
      b.globalAlpha = 1;
    }
  }

  function drawLens(k) {
    const h = d.leaves.h[k], cx = d.leaves.cx[k], cy = d.leaves.cy[k];
    const px = X(cx), py = Y(cy), hp = h / span * S;
    // the lens sits in the sparse upper-left of the domain, or opposite the patch when the patch is there
    const R = W * 0.17;
    const lx = px < W * 0.45 && py < W * 0.45 ? W * 0.76 : W * 0.24;
    const ly = px < W * 0.45 && py < W * 0.45 ? W * 0.78 : W * 0.24;
    const zoom = R * 0.62 / hp;
    ctx.save();
    // the patch
    ctx.strokeStyle = colors.accent; ctx.lineWidth = 2 * dpr;
    ctx.strokeRect(px - hp, py - hp, 2 * hp, 2 * hp);
    // connectors
    ctx.setLineDash([4 * dpr, 4 * dpr]); ctx.lineWidth = 1 * dpr; ctx.globalAlpha = 0.75;
    const ang = Math.atan2(py - ly, px - lx), perp = ang + Math.PI / 2;
    for (const s of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(px + s * hp * Math.cos(perp), py + s * hp * Math.sin(perp));
      ctx.lineTo(lx + s * R * Math.cos(perp), ly + s * R * Math.sin(perp));
      ctx.stroke();
    }
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    // the magnified view
    ctx.beginPath(); ctx.arc(lx, ly, R, 0, 6.2832); ctx.closePath();
    ctx.fillStyle = colors.well; ctx.fill();
    ctx.save(); ctx.clip();
    ctx.translate(lx, ly); ctx.scale(zoom, zoom); ctx.translate(-px, -py);
    ctx.lineWidth = 1 / zoom * dpr;
    for (let q = 0; q < L; q++) {           // neighbouring leaves
      const hq = d.leaves.h[q] / span * S, qx = X(d.leaves.cx[q]), qy = Y(d.leaves.cy[q]);
      if (Math.abs(qx - px) > hp * 4 + hq || Math.abs(qy - py) > hp * 4 + hq) continue;
      ctx.strokeStyle = q === k ? colors.accent : `rgba(${colors.ink}, 0.25)`;
      ctx.lineWidth = (q === k ? 2.2 : 1) * dpr / zoom;
      ctx.strokeRect(qx - hq, qy - hq, 2 * hq, 2 * hq);
    }
    const rr = Math.max(2.4, W / 190) * dpr / zoom;
    for (let i = 0; i < N; i++) {
      const qx = X(d.x[i]), qy = Y(d.y[i]);
      if (Math.abs(qx - px) > R / zoom * 1.05 || Math.abs(qy - py) > R / zoom * 1.05) continue;
      const c = color(i);
      ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
      ctx.beginPath(); ctx.arc(qx, qy, rr, 0, 6.2832); ctx.fill();
    }
    ctx.restore();
    ctx.lineWidth = 2 * dpr; ctx.strokeStyle = colors.accent;
    ctx.beginPath(); ctx.arc(lx, ly, R, 0, 6.2832); ctx.stroke();
    // the label
    const n = d.leaves.n[k];                // the leaf's point count, as stored with its tree
    const line1 = k === d.P ? `patch P of Fig. 1 · ${n} points` : `one patch · ${n} points`;
    const line2 = k === d.P ? `token: code ${d.token.code.toLocaleString('en-US')} · level ${d.token.level}` : '→ one 23-bit token';
    ctx.font = `600 ${Math.round(11 * dpr)}px "JetBrains Mono", monospace`;
    const tw = Math.max(ctx.measureText(line1).width, ctx.measureText(line2).width) + 16 * dpr;
    const ty = ly + R + 14 * dpr;
    const tx = Math.min(Math.max(lx, tw / 2 + 6 * dpr), W - tw / 2 - 6 * dpr);   // kept inside the canvas
    ctx.fillStyle = colors.tagBg;
    roundRect(ctx, tx - tw / 2, ty, tw, 38 * dpr, 8 * dpr); ctx.fill();
    ctx.fillStyle = colors.tagText; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(line1, tx, ty + 6 * dpr);
    ctx.fillStyle = colors.accent;
    ctx.fillText(line2, tx, ty + 21 * dpr);
    ctx.restore();
  }

  function roundRect(c, x, y, w, h, r) {
    c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
    c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
  }

  function frame(now) {
    if (intro < 1) {
      intro = Math.min((now - t0) / 1800, 1);
      drawBase(easeOut(intro));
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!base || !base.width) return;
    ctx.drawImage(base, 0, 0);
    if (intro >= 1) drawLens(lens);
    if (intro < 1) requestAnimationFrame(frame);
  }
  const easeOut = (t) => 1 - Math.pow(1 - t, 3);
  const redraw = () => requestAnimationFrame(frame);

  // pointer
  function pick(ev) {
    const r = canvas.getBoundingClientRect();
    const sx = (ev.clientX - r.left) * dpr, sy = (ev.clientY - r.top) * dpr;
    const x = x0 + (sx - pad) / S * span, y = y0 + (1 - (sy - pad) / S) * span;
    const k = leafAt(x, y);
    if (k >= 0 && members[k].length) { lens = k; hover = true; redraw(); }
  }
  canvas.addEventListener('pointermove', pick);
  canvas.addEventListener('pointerdown', pick);
  canvas.addEventListener('pointerleave', () => { hover = false; });

  // the idle tour: P first, then patches with many points
  let tourTimer = null;
  function tour() {
    if (!hover && intro >= 1 && !document.hidden && inView) {
      lens = tourable[Math.floor(Math.random() * tourable.length)];
      redraw();
    }
  }
  let inView = true;
  if ('IntersectionObserver' in window) new IntersectionObserver((es) => { inView = es[0].isIntersecting; }).observe(canvas);
  if (!reduce) setTimeout(() => { tourTimer = setInterval(tour, 3600); }, 5200);

  // modes
  const seg = document.getElementById('hero-mode');
  const names = { t: 'truth', r: `decoded from ${L} tokens`, e: '|error|' };
  seg.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    mode = b.dataset.mode;
    seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    tag.textContent = names[mode];
    drawBase(); redraw();
  });
  onTheme(() => { colors = readColors(); drawBase(intro); redraw(); });
  new ResizeObserver(() => { resize(); redraw(); }).observe(canvas);
  resize();
  requestAnimationFrame(frame);
}
