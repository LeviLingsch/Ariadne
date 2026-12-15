// Shared behaviour of the page: theme toggle, top bar, reveal on scroll, the current section in the navigation, the
// copy button; and helpers the other modules import (data loading, theme colours, colour maps).

const root = document.documentElement;

// ── data ──────────────────────────────────────────────────────────────────────────────────────────────────────────
const cache = new Map();
export function loadJSON(url) {
  if (!cache.has(url)) cache.set(url, fetch(url).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); }));
  return cache.get(url);
}

// ── theme ─────────────────────────────────────────────────────────────────────────────────────────────────────────
export function cssVar(name, el = root) { return getComputedStyle(el).getPropertyValue(name).trim(); }
export function onTheme(fn) { window.addEventListener('ariadne-theme', fn); }
function setTheme(t) {
  root.dataset.theme = t;
  root.style.colorScheme = t;
  try { localStorage.setItem('ariadne-theme', t); } catch (e) { /* private mode */ }
  window.dispatchEvent(new CustomEvent('ariadne-theme', { detail: t }));
}

// ── colour maps (matplotlib's viridis, magma and RdBu_r, as used for the rendered panels: 17 anchors each,
//    interpolated in sRGB) ─────────────────────────────────────────────────────────────────────────────────────────
const MAPS = {
  viridis: ['#440154', '#48186a', '#472d7b', '#424086', '#3b528b', '#33638d', '#2c728e', '#26828e', '#21918c', '#1fa088',
    '#28ae80', '#3fbc73', '#5ec962', '#84d44b', '#addc30', '#d8e219', '#fde725'],
  magma: ['#000004', '#0a0822', '#1d1147', '#36106b', '#51127c', '#6a1c81', '#832681', '#9c2e7f', '#b73779', '#d0416f',
    '#e75263', '#f56b5c', '#fc8961', '#fea772', '#fec488', '#fde2a3', '#fcfdbf'],
  rdbu: ['#053061', '#175290', '#2a71b2', '#3f8ec0', '#6bacd1', '#9bc9e0', '#c2ddec', '#e0ecf3', '#f7f6f6', '#fbe5d8',
    '#fbccb4', '#f5aa89', '#e48066', '#d05548', '#ba2832', '#930e26', '#67001f'],
  // the distance-to-truth colours of the paper's geometry panels (grey to dark red, 0 to 0.5 point spacings)
  dist: ['#e6e6e6', '#ead5cc', '#f4a582', '#d6604d', '#67001f'],
};
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const RGB = Object.fromEntries(Object.entries(MAPS).map(([k, v]) => [k, v.map(hex)]));
export function cmap(name, t) {
  const a = RGB[name], n = a.length - 1;
  const x = Math.min(Math.max(t, 0), 1) * n, i = Math.min(Math.floor(x), n - 1), f = x - i;
  return a[i].map((c, k) => Math.round(c + (a[i + 1][k] - c) * f));
}
export function cssGradient(name) { return `linear-gradient(90deg, ${MAPS[name].join(', ')})`; }

// ── formatting ────────────────────────────────────────────────────────────────────────────────────────────────────
export function fmtPct(v) {
  if (v == null || !isFinite(v)) return '–';
  if (v >= 10) return v.toFixed(1);
  if (v >= 1) return v.toFixed(2);
  if (v >= 0.1) return v.toFixed(3);
  return v.toPrecision(2);
}
export function fmtNum(v) {
  if (v == null || !isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2).replace('e', '·10^').replace('+', '');
  return Number(v.toPrecision(3)).toString();
}

// ── page behaviour ────────────────────────────────────────────────────────────────────────────────────────────────
function init() {
  const tb = document.getElementById('topbar');
  const onScroll = () => tb && tb.classList.toggle('scrolled', window.scrollY > 10);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  const tt = document.getElementById('theme-toggle');
  if (tt) tt.addEventListener('click', () => setTheme(root.dataset.theme === 'light' ? 'dark' : 'light'));

  const reveal = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((es) => es.forEach((e) => {
      if (e.isIntersecting) { e.target.classList.add('visible'); io.unobserve(e.target); }
    }), { rootMargin: '0px 0px -6% 0px', threshold: 0.04 });
    reveal.forEach((el) => io.observe(el));
  } else reveal.forEach((el) => el.classList.add('visible'));

  // the section in view, marked in the navigation
  const links = [...document.querySelectorAll('.nav a')];
  const secs = links.map((a) => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  if (secs.length && 'IntersectionObserver' in window) {
    const so = new IntersectionObserver((es) => es.forEach((e) => {
      if (!e.isIntersecting) return;
      links.forEach((a) => a.classList.toggle('current', a.getAttribute('href') === `#${e.target.id}`));
    }), { rootMargin: '-45% 0px -50% 0px' });
    secs.forEach((s) => so.observe(s));
  }

  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
    const src = document.querySelector(b.dataset.copy);
    if (!src) return;
    try { await navigator.clipboard.writeText(src.textContent); b.textContent = 'Copied'; }
    catch (e) {
      const r = document.createRange(); r.selectNodeContents(src);
      const s = getSelection(); s.removeAllRanges(); s.addRange(r); b.textContent = 'Selected';
    }
    setTimeout(() => { b.textContent = 'Copy'; }, 1600);
  }));
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
