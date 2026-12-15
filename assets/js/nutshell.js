// "The method in a nutshell": four stages that advance on their own until the reader picks one; the token of patch P
// (Fig. 1 of the paper) as its 23 bits; and panel 7 of Fig. 1, the partition of unity along a line through three
// patches, as an interactive plot (assets/data/hero.json: pou).
import { loadJSON } from './common.js';

const tabs = [...document.querySelectorAll('.stage-tab')];
const panels = [...document.querySelectorAll('[data-panel]')];
const playBtn = document.getElementById('stage-play');
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const DWELL = 9000;

let cur = 0, playing = !reduce, start = performance.now(), visible = false;

function show(i, user = false) {
  cur = i;
  tabs.forEach((t, k) => { t.setAttribute('aria-selected', String(k === i)); t.querySelector('.bar').style.width = '0'; });
  panels.forEach((p, k) => { p.hidden = k !== i; });
  start = performance.now();
  if (user) setPlaying(false);
  if (i === 3) drawPou();
}
function setPlaying(p) {
  playing = p;
  playBtn.textContent = p ? '❚❚' : '▶';
  playBtn.setAttribute('aria-label', p ? 'Pause the tour' : 'Play the tour');
  start = performance.now();
  if (!p) tabs.forEach((t) => { t.querySelector('.bar').style.width = '0'; });
}
function tick(now) {
  if (playing && visible && !document.hidden) {
    const f = (now - start) / DWELL;
    if (f >= 1) show((cur + 1) % tabs.length);
    else tabs[cur].querySelector('.bar').style.width = `${(100 * f).toFixed(1)}%`;
  } else start = now - (tabs[cur].querySelector('.bar').style.width ? parseFloat(tabs[cur].querySelector('.bar').style.width) / 100 * DWELL : 0);
  requestAnimationFrame(tick);
}
if (tabs.length) {
  tabs.forEach((t, k) => t.addEventListener('click', () => show(k, true)));
  playBtn.addEventListener('click', () => setPlaying(!playing));
  if ('IntersectionObserver' in window) new IntersectionObserver((es) => { visible = es[0].isIntersecting; }, { threshold: 0.3 })
    .observe(document.querySelector('.stage-tabs'));
  show(0);
  if (reduce) setPlaying(false);
  requestAnimationFrame(tick);
}

// ── the token of P: 13 bits of morphology, 10 of amplitude ────────────────────────────────────────────────────────
let hero = null;
loadJSON('assets/data/hero.json').then((d) => { hero = d; tokenBits(d.token); vq(d.token); drawPou(); });

function tokenBits(tok) {
  const el = document.getElementById('token-bits');
  if (!el) return;
  const mb = Math.round(Math.log2(tok.codes)), ab = Math.round(Math.log2(tok.levels));
  const m = tok.code.toString(2).padStart(mb, '0'), a = tok.level.toString(2).padStart(ab, '0');
  const cell = (b, cls) => `<span class="bit ${cls}${b === '1' ? ' one' : ''}">${b}</span>`;
  el.innerHTML = `<div class="row">${[...m].map((b) => cell(b, 'm')).join('')}<span class="bit gap"></span>${[...a].map((b) => cell(b, 'a')).join('')}</div>`
    + `<div class="labels"><span>morphology · ${mb} bits · code <b>${tok.code.toLocaleString('en-US')}</b></span><span>amplitude · ${ab} bits · level <b>${tok.level}</b></span></div>`;
}

// ── the partition of unity along a line (panel 7 of Fig. 1) ───────────────────────────────────────────────────────
const pc = document.getElementById('pou-canvas');
const read = document.getElementById('pou-read');
let cursor = null;
const COLS = ['#2f6db5', '#e8590c', '#6b9e3a'];   // P-1, P, P+1: the colours of Fig. 1 (on a white plate)

function drawPou() {
  if (!pc || !hero || pc.offsetParent === null) return;
  const p = hero.pou;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = pc.clientWidth * dpr, H = pc.clientHeight * dpr;
  pc.width = W; pc.height = H;
  const c = pc.getContext('2d');
  const n = p.t.length, tmin = p.t[0], tmax = p.t[n - 1];
  const ml = 12 * dpr, mr = 12 * dpr, gap = 14 * dpr;
  const hTop = (H - gap - 36 * dpr) * 0.66, hBot = (H - gap - 36 * dpr) * 0.34;
  const yTop0 = 10 * dpr, yBot0 = yTop0 + hTop + gap;
  const X = (t) => ml + (t - tmin) / (tmax - tmin) * (W - ml - mr);
  // value range over the blend, the fields where weighted, and the truth
  let lo = Infinity, hi = -Infinity;
  const vals = [...p.blend, ...p.true_v];
  for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) if (p.w[k][i] > 0.02 && p.f[k][i] > -1e9) vals.push(p.f[k][i]);
  vals.forEach((v) => { lo = Math.min(lo, v); hi = Math.max(hi, v); });
  const padv = 0.08 * (hi - lo); lo -= padv; hi += padv;
  const Yv = (v) => yTop0 + (1 - (v - lo) / (hi - lo)) * hTop;
  const Yw = (w) => yBot0 + (1 - w) * hBot;
  c.clearRect(0, 0, W, H);
  // frames
  c.strokeStyle = 'rgba(20,16,42,0.15)'; c.lineWidth = dpr;
  c.strokeRect(ml, yTop0, W - ml - mr, hTop); c.strokeRect(ml, yBot0, W - ml - mr, hBot);
  // weights: stacked areas c_k (cumulative), as in the paper
  for (let k = 2; k >= 0; k--) {
    const ck = p.c[k];               // cumulative weights: c0 = phi(P-1), c1 = c0 + phi(P), c2 = c1 + phi(P+1)
    c.beginPath(); c.moveTo(X(p.t[0]), Yw(0));
    for (let i = 0; i < n; i++) c.lineTo(X(p.t[i]), Yw(ck[i]));
    c.lineTo(X(p.t[n - 1]), Yw(0)); c.closePath();
    c.fillStyle = hexA(COLS[k], 0.45); c.fill();
  }
  // fields where their weight is positive
  for (let k = 0; k < 3; k++) {
    c.beginPath(); let pen = false;
    for (let i = 0; i < n; i++) {
      if (p.w[k][i] <= 0 || p.f[k][i] < -1e9) { pen = false; continue; }
      const x = X(p.t[i]), y = Yv(p.f[k][i]);
      if (!pen) { c.moveTo(x, y); pen = true; } else c.lineTo(x, y);
    }
    c.strokeStyle = hexA(COLS[k], 0.85); c.lineWidth = (k === 1 ? 2.4 : 1.8) * dpr; c.stroke();
  }
  // the blend and the truth
  c.beginPath();
  for (let i = 0; i < n; i++) (i ? c.lineTo : c.moveTo).call(c, X(p.t[i]), Yv(p.blend[i]));
  c.strokeStyle = '#111'; c.lineWidth = 1.4 * dpr; c.setLineDash([5 * dpr, 3 * dpr]); c.stroke(); c.setLineDash([]);
  c.fillStyle = 'rgba(20,16,42,0.55)';
  p.true_t.forEach((t, i) => { c.beginPath(); c.arc(X(t), Yv(p.true_v[i]), 2.6 * dpr, 0, 6.2832); c.fill(); });
  // labels
  c.fillStyle = '#4d4a66'; c.font = `600 ${Math.round(11 * dpr)}px Inter, sans-serif`; c.textAlign = 'center'; c.textBaseline = 'top';
  [[-2, 'P₋₁'], [0, 'P'], [2, 'P₊₁']].forEach(([t, s]) => c.fillText(s, X(t), yBot0 + hBot + 6 * dpr));
  c.textAlign = 'left'; c.textBaseline = 'top'; c.font = `600 ${Math.round(10 * dpr)}px Inter, sans-serif`;
  c.fillText('fields and blend', ml + 6 * dpr, yTop0 + 5 * dpr);
  c.fillText('weights, summing to one', ml + 6 * dpr, yBot0 + 5 * dpr);
  // cursor
  if (cursor != null) {
    const i = Math.max(0, Math.min(n - 1, Math.round((cursor - tmin) / (tmax - tmin) * (n - 1))));
    const x = X(p.t[i]);
    c.strokeStyle = 'rgba(20,16,42,0.5)'; c.lineWidth = dpr;
    c.beginPath(); c.moveTo(x, yTop0); c.lineTo(x, yBot0 + hBot); c.stroke();
    const phi = [p.c[0][i], p.c[1][i] - p.c[0][i], p.c[2][i] - p.c[1][i]];
    read.textContent = `φ: P₋₁ ${phi[0].toFixed(2)} · P ${phi[1].toFixed(2)} · P₊₁ ${phi[2].toFixed(2)}`;
    read.hidden = false;
  } else read.hidden = true;
}
function hexA(h, a) { const v = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); return `rgba(${v.join(',')},${a})`; }
if (pc) {
  const move = (e) => {
    if (!hero) return;
    const r = pc.getBoundingClientRect(), p = hero.pou;
    const f = (e.clientX - r.left - 12) / (r.width - 24);
    cursor = p.t[0] + Math.max(0, Math.min(1, f)) * (p.t[p.t.length - 1] - p.t[0]);
    drawPou();
  };
  pc.addEventListener('pointermove', move);
  pc.addEventListener('pointerdown', move);
  pc.addEventListener('pointerleave', () => { cursor = null; drawPou(); });
  new ResizeObserver(() => drawPou()).observe(pc);
}

// ── panel 4 of Fig. 1: the morphology direction, its nearest code, and the amplitude level ─────────────────────────
function vq(tok) {
  const svg = document.getElementById('vq-svg');
  if (!svg || !tok.direction) return;
  const O = '#e8590c', O2 = 'rgba(232,89,12,0.32)', INK = '#4d4a66';
  const bars = (x, y, v, w, h, color, label) => {
    const n = v.length, bw = w / n, m = Math.max(...v.map(Math.abs));
    let g = `<line x1="${x}" x2="${x + w}" y1="${y}" y2="${y}" stroke="rgba(20,16,42,0.25)"/>`;
    v.forEach((a, i) => {
      const hh = a / m * h;
      g += `<rect x="${x + i * bw + 1.5}" y="${hh > 0 ? y - hh : y}" width="${bw - 3}" height="${Math.max(Math.abs(hh), 0.8)}" rx="1.5" fill="${color}"/>`;
    });
    if (label) g += `<text x="${x}" y="${y - h - 8}" font-size="13" font-weight="600">${label}</text>`;
    return g;
  };
  const rows = [tok.others[0], tok.others[1], tok.chosen, tok.others[2], tok.others[3]];
  let g = '';
  g += bars(30, 150, tok.direction, 170, 52, O2, 'encoder direction');
  g += `<path d="M212 150 C 240 150, 250 150, 282 150" fill="none" stroke="${O}" stroke-width="2.4" marker-end="url(#vq-ar)"/>`;
  g += `<text x="246" y="140" font-size="12" text-anchor="middle" fill="${INK}">nearest</text>`;
  g += `<text x="246" y="170" font-size="11" text-anchor="middle" fill="${INK}">cos ${tok.cos.toFixed(3)}</text>`;
  g += `<text x="300" y="34" font-size="13" font-weight="600">${tok.codes.toLocaleString('en-US')} codes</text>`;
  rows.forEach((v, k) => {
    const y = 74 + k * 38 + (k === 2 ? 4 : 0) + (k > 2 ? 8 : 0);
    if (k === 2) g += `<rect x="292" y="${y - 24}" width="252" height="44" rx="8" fill="rgba(232,89,12,0.10)" stroke="${O}" stroke-width="1.4"/>`;
    g += bars(300, y, v, 170, k === 2 ? 18 : 13, k === 2 ? O : O2, '');
    g += `<text x="480" y="${y + 4}" font-size="11" fill="${INK}" font-family="JetBrains Mono, monospace">${k === 2 ? '#' + tok.code.toLocaleString('en-US') : '…'}</text>`;
  });
  // the amplitude ruler: one tick per 32 levels, the level of P marked
  const x0 = 30, x1 = 510, yr = 340, L = tok.levels;
  g += `<text x="${x0}" y="${yr - 34}" font-size="13" font-weight="600">amplitude, ${L.toLocaleString('en-US')} levels</text>`;
  g += `<defs><linearGradient id="vq-g" x1="0" x2="1"><stop offset="0" stop-color="rgba(232,89,12,0.08)"/><stop offset="1" stop-color="rgba(232,89,12,0.55)"/></linearGradient>`
    + `<marker id="vq-ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="${O}"/></marker></defs>`;
  g += `<rect x="${x0}" y="${yr - 16}" width="${x1 - x0}" height="16" rx="4" fill="url(#vq-g)" stroke="rgba(20,16,42,0.2)"/>`;
  for (let i = 0; i <= L; i += 32) {
    const x = x0 + i / L * (x1 - x0);
    g += `<line x1="${x}" x2="${x}" y1="${yr}" y2="${yr + (i % 256 === 0 ? 9 : 5)}" stroke="rgba(20,16,42,0.45)"/>`;
  }
  const xl = x0 + (tok.level + 0.5) / L * (x1 - x0);
  g += `<line x1="${xl}" x2="${xl}" y1="${yr - 22}" y2="${yr + 6}" stroke="#17142a" stroke-width="3"/>`;
  g += `<text x="${xl}" y="${yr + 26}" font-size="12" text-anchor="middle" fill="${INK}" font-family="JetBrains Mono, monospace">level ${tok.level}</text>`;
  svg.innerHTML = g;
}
