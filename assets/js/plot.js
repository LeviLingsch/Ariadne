// Plotting helpers shared by the article pages: SVG markers, legends, log-log frames, lines, tooltips.
import { cssVar } from './common.js';

export const NS = 'http://www.w3.org/2000/svg';
export const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};

// ── markers and log-log charts ───────────────────────────────────────────────────────────────────────────────────
export function marker(g, shape, x, y, color, r = 5.2, faded = false) {
  let m;
  if (shape === 'circle' || shape === 'ring') m = el('circle', { cx: x, cy: y, r: shape === 'ring' ? r - 0.8 : r }, g);
  else {
    const pts = shape === 'square' ? [[-r, -r], [r, -r], [r, r], [-r, r]].map(([a, b]) => [a * 0.88, b * 0.88])
      : shape === 'triangle' ? [[0, -r * 1.15], [r * 1.1, r * 0.8], [-r * 1.1, r * 0.8]]
        : [[0, -r * 1.25], [r * 1.05, 0], [0, r * 1.25], [-r * 1.05, 0]];
    m = el('polygon', { points: pts.map(([a, b]) => `${x + a},${y + b}`).join(' ') }, g);
  }
  if (shape === 'ring') { m.setAttribute('fill', cssVar('--bg')); m.setAttribute('stroke', color); m.setAttribute('stroke-width', '2.2'); }
  else { m.setAttribute('fill', color); m.setAttribute('stroke', cssVar('--bg')); m.setAttribute('stroke-width', '1.5'); }
  if (faded) m.setAttribute('opacity', '0.45');
  return m;
}
export function legendSvg(shape, c) {
  return `<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true">${
    shape === 'circle' ? `<circle r="5" fill="${c}"/>` : shape === 'ring' ? `<circle r="4.2" fill="none" stroke="${c}" stroke-width="2"/>`
      : shape === 'square' ? `<rect x="-4.5" y="-4.5" width="9" height="9" fill="${c}"/>`
        : shape === 'triangle' ? `<polygon points="0,-5.5 5.2,4 -5.2,4" fill="${c}"/>` : `<polygon points="0,-6 5,0 0,6 -5,0" fill="${c}"/>`}</svg>`;
}
export function logTicks(lo, hi) {
  const t = [], ms = hi - lo < 1.2 ? [1, 2, 3, 4, 5, 6, 8] : [1, 2, 5];     // denser under about a decade
  for (let e = Math.floor(lo) - 1; e <= Math.ceil(hi); e++) ms.forEach((m) => { const v = m * 10 ** e; if (Math.log10(v) >= lo - 1e-9 && Math.log10(v) <= hi + 1e-9) t.push(v); });
  return t;
}
export const tickLabel = (t) => (t >= 1 ? String(t) : String(Number(t.toPrecision(1))));

// a log-log frame: returns {svg, X, Y} and draws grid, ticks and axis titles
export function loglogFrame(box, xs, ys, { xTitle, yTitle, H = 380, xTicks = null, yTicks = null }) {
  box.querySelectorAll('svg').forEach((s) => s.remove());
  const W = box.clientWidth || 700, phone = W < 560;
  const ml = phone ? 46 : 58, mr = 18, mt = 14, mb = 46;
  let xlo = Math.log10(Math.min(...xs)), xhi = Math.log10(Math.max(...xs));
  let ylo = Math.log10(Math.min(...ys)), yhi = Math.log10(Math.max(...ys));
  const px = (xhi - xlo) * 0.08 + 0.02, py = (yhi - ylo) * 0.08 + 0.03;
  xlo -= px; xhi += px; ylo -= py; yhi += py;
  const X = (v) => ml + (Math.log10(v) - xlo) / (xhi - xlo) * (W - ml - mr);
  const Y = (v) => mt + (1 - (Math.log10(v) - ylo) / (yhi - ylo)) * (H - mt - mb);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, height: H });
  const xt = xTicks || logTicks(xlo, xhi), yt = yTicks || logTicks(ylo, yhi);
  xt.forEach((t) => {
    el('line', { x1: X(t), x2: X(t), y1: mt, y2: H - mb, class: 'gridl' }, svg);
    const tx = el('text', { x: X(t), y: H - mb + 16, 'text-anchor': 'middle', class: 'tick' }, svg); tx.textContent = tickLabel(t);
  });
  yt.forEach((t) => {
    el('line', { x1: ml, x2: W - mr, y1: Y(t), y2: Y(t), class: 'gridl' }, svg);
    const ty = el('text', { x: ml - 8, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, svg); ty.textContent = tickLabel(t);
  });
  el('line', { x1: ml, x2: W - mr, y1: H - mb, y2: H - mb, class: 'axisl' }, svg);
  el('line', { x1: ml, x2: ml, y1: mt, y2: H - mb, class: 'axisl' }, svg);
  const a = el('text', { x: (ml + W - mr) / 2, y: H - 8, 'text-anchor': 'middle', class: 'axis-title' }, svg); a.textContent = xTitle;
  const b = el('text', { x: 14, y: (mt + H - mb) / 2, 'text-anchor': 'middle', class: 'axis-title', transform: `rotate(-90 14 ${(mt + H - mb) / 2})` }, svg); b.textContent = yTitle;
  box.insertBefore(svg, box.querySelector('.chart-tip'));
  return { svg, X, Y, W, H, ml, mr, mt, mb, phone };
}
export function line(svg, pts, color, dash) {
  if (pts.length < 2) return;
  el('polyline', { points: pts.map(([x, y]) => `${x},${y}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-dasharray': dash || '', 'stroke-linejoin': 'round', opacity: 0.9 }, svg);
}
export function showTip(box, tip, html, x, y) {
  tip.innerHTML = html; tip.hidden = false;
  const tw = tip.offsetWidth, th = tip.offsetHeight, W = box.clientWidth;
  let l = x + 14; if (l + tw > W) l = x - tw - 14; l = Math.max(0, l);
  tip.style.left = `${l}px`; tip.style.top = `${Math.max(0, Math.min(y - th / 2, box.clientHeight - th))}px`;
}

export function resizeRedraw(box, draw) {
  let w = box.clientWidth;
  new ResizeObserver(() => { if (box.clientWidth && Math.abs(box.clientWidth - w) > 4) { w = box.clientWidth; draw(); } }).observe(box);
}


// ── the margin table of contents ─────────────────────────────────────────────────────────────────────────────────
export function toc() {
  const links = [...document.querySelectorAll('#toc a')];
  const secs = links.map((a) => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  if (!('IntersectionObserver' in window)) return;
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) links.forEach((a) => a.classList.toggle('current', a.getAttribute('href') === `#${e.target.id}`));
  }), { rootMargin: '-40% 0px -55% 0px' });
  secs.forEach((s) => io.observe(s));
}

