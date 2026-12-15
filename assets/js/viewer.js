// The reconstruction viewer: one test item per dataset (the items of the paper's appendix figures), the truth on the
// left of the handle and, on the right, the reconstruction from Ariadne's tokens, from optimized tokens, or the error.
// Data: assets/data/viewer.json (build.py), panels: assets/img/viewer/<key>/{truth,tokens,opt,err}.webp.
import { loadJSON, cssGradient, fmtPct, fmtNum } from './common.js';

const $ = (id) => document.getElementById(id);
const box = $('vw-compare');
if (box) loadJSON('assets/data/viewer.json').then(init).catch((e) => { console.error(e); });

const MODE_LABEL = { tokens: 'from tokens', opt: 'optimized tokens', err: '|error| of the tokens' };
const PATH = (k, n) => `assets/img/viewer/${k}/${n}.webp`;

function init(data) {
  const typesEl = $('vw-types'), chipsEl = $('vw-chips'), modeEl = $('vw-mode'), info = $('vw-info');
  const imgA = $('vw-a'), imgB = $('vw-b'), handle = $('vw-handle'), divider = $('vw-divider');
  let type = data.types[0].key, key = data.types[0].items[0], mode = 'tokens', pos = 50;

  typesEl.innerHTML = data.types.map((t) => `<button type="button" data-type="${t.key}" aria-pressed="false">${t.label}</button>`).join('');
  typesEl.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    type = b.dataset.type; key = data.types.find((t) => t.key === type).items[0]; render();
  });
  chipsEl.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    key = b.dataset.key; render();
  });
  modeEl.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    mode = b.dataset.mode; render();
  });

  // the handle
  function setPos(p) {
    pos = Math.max(0, Math.min(100, p));
    imgB.style.clipPath = `inset(0 0 0 ${pos}%)`;
    divider.style.left = handle.style.left = `${pos}%`;
    handle.setAttribute('aria-valuenow', String(Math.round(pos)));
  }
  let drag = false;
  const fromEvent = (e) => { const r = box.getBoundingClientRect(); setPos((e.clientX - r.left) / r.width * 100); };
  box.addEventListener('pointerdown', (e) => { drag = true; box.setPointerCapture(e.pointerId); fromEvent(e); });
  box.addEventListener('pointermove', (e) => { if (drag) fromEvent(e); });
  box.addEventListener('pointerup', () => { drag = false; });
  box.addEventListener('pointercancel', () => { drag = false; });
  handle.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') { setPos(pos - 5); e.preventDefault(); }
    if (e.key === 'ArrowRight') { setPos(pos + 5); e.preventDefault(); }
  });
  setPos(50);

  function render() {
    const it = data.items[key];
    const geo = it.group === 'geometry';
    typesEl.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.type === type)));
    modeEl.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
    const t = data.types.find((x) => x.key === type);
    chipsEl.innerHTML = t.items.map((k) => {
      const x = data.items[k];
      return `<button type="button" class="chip" data-key="${k}" aria-pressed="${k === key}">${x.name}${x.heldout ? '<span class="ho" title="held out">*</span>' : ''}</button>`;
    }).join('');
    // images
    [imgA, imgB].forEach((im) => im.classList.toggle('px', !!it.pixelated));
    imgA.src = PATH(key, 'truth');
    imgB.src = PATH(key, mode);
    imgA.alt = `${it.name}: ${geo ? 'true surface points' : 'true ' + it.field_label}`;
    imgB.alt = `${it.name}: ${MODE_LABEL[mode]}`;
    $('vw-tag-l').textContent = geo ? 'true surface' : 'truth';
    $('vw-tag-r').textContent = geo ? { tokens: 'decoded from tokens', opt: 'decoded, optimized tokens', err: 'distance to the truth' }[mode] : MODE_LABEL[mode];
    // preload the other panels of this item
    ['tokens', 'opt', 'err'].forEach((n) => { const i = new Image(); i.src = PATH(key, n); });
    colourbar(it, geo);
    info.innerHTML = geo ? infoGeo(it) : infoField(it);
  }

  function colourbar(it, geo) {
    const lo = $('vw-lo'), hi = $('vw-hi'), ramp = $('vw-ramp'), lab = $('vw-cbar-label');
    if (geo) {
      if (mode === 'err') {
        ramp.style.background = cssGradient('dist'); lo.textContent = '0'; hi.textContent = '0.5';
        lab.textContent = 'distance of the decoded surface to the true surface, in median point spacings';
      } else {
        ramp.style.background = 'linear-gradient(90deg, #6b6f7a, #e7e9ee)'; lo.textContent = ''; hi.textContent = '';
        lab.textContent = 'surface points shaded by their normals; the decoded surface is sampled from the zero level set';
      }
      return;
    }
    if (mode === 'err') {
      ramp.style.background = cssGradient('magma');
      lo.textContent = fmtNum(it.err_range[0]); hi.textContent = fmtNum(it.err_range[1]);
      lab.textContent = `|error| of the right panel${it.err_log ? ', log scale' : ''}; the left panel keeps the truth's scale`;
    } else {
      ramp.style.background = cssGradient(it.cmap);
      lo.textContent = fmtNum(it.range[0]); hi.textContent = fmtNum(it.range[1]);
      lab.textContent = `${it.field_label}, the truth's 1st to 99th percentile, on both sides`;
    }
  }

  function where(it) {
    if (it.group === 'grid3d') return `, the z-slice where the truth varies most`;
    if (it.group === 'volume3d') return `, a thin slab of points across the ${it.slab_axis}-axis`;
    if (it.group === 'surface3d') return `, the surface points in 3D`;
    return '';
  }

  function srcHtml(it) {
    const s = it.sources.map((x) => x.url ? `<a href="${x.url}">${x.who} (${x.year})</a>` : `${x.who} (${x.year})`).join('; ');
    const lic = it.licence_url ? `<a href="${it.licence_url}">${it.licence}</a>` : it.licence;
    return `<div class="notice">Source: ${s || '–'}. Licence: ${lic}. ${it.notice}</div>`;
  }

  function infoField(it) {
    const r = it.table1, raw = r.raw;
    const cols = [['Ariadne', 'ariadne'], ['CNN (grids only)', 'cnn'], ['Supernode Perceiver', 'sp']];
    const fit = [['Ariadne, fine-tuned', 'finetuned'], ['Ariadne, optimized', 'optimized'], ['SIREN per sample', 'siren'], ['NeurComp (grids only)', 'neurcomp']];
    const tr = (rows) => rows.filter(([, c]) => r[c] != null).map(([n, c]) => `<tr class="${c === 'ariadne' ? 'me' : ''}"><td class="${r.bold.includes(c) ? 'best' : ''}">${n}</td><td>${raw[c]}</td></tr>`).join('');
    return `<h3>${it.name}${it.heldout ? ' <span class="pill ho">held out</span>' : ''} <span class="pill lic">${it.licence}</span></h3>
      <div class="sub">${cap(it.field_label)} · test item ${it.item}${where(it)}</div>
      <div class="kv">
        <div><div class="k">This item, tokens</div><div class="v acc">${fmtPct(it.err_tokens)}<small>%</small></div></div>
        <div><div class="k">Optimized tokens</div><div class="v opt">${fmtPct(it.err_opt)}<small>%</small></div></div>
        <div><div class="k">Compression</div><div class="v">${raw.compression}<small> vs single precision</small></div></div>
        <div><div class="k">Tokens per field</div><div class="v">${it.dataset_row ? it.dataset_row.tokens : '–'}<small>${it.pixelated ? '' : ' mean, n<sub>max</sub> 32'}</small></div></div>
      </div>
      <p class="note" style="margin:0 0 4px">Relative <i>L</i><sup>1</sup> error of the field shown; over all ${it.n_fields} field${it.n_fields > 1 ? 's' : ''} of the item: ${fmtPct(it.item_err_tokens)}% from tokens, ${fmtPct(it.item_err_opt)}% optimized.</p>
      <table class="ds-table"><thead><tr><th>Whole test set (Table 1)</th><th>rel. <i>L</i><sup>1</sup> %</th></tr></thead><tbody>${tr(cols)}</tbody></table>
      <table class="ds-table"><thead><tr><th>Fitted, test subset</th><th>rel. <i>L</i><sup>1</sup> %</th></tr></thead><tbody>${tr(fit)}</tbody></table>
      ${srcHtml(it)}`;
  }

  function infoGeo(it) {
    const r = it.table1, raw = r.raw;
    const rows = [['Ariadne', 'ariadne'], ['G-PCC', 'gpcc'], ['Draco', 'draco'], ['SparsePCGC', 'sparsepcgc'], ['Ariadne, optimized', 'optimized'], ['SIREN per shape', 'siren']];
    return `<h3>${it.name} geometry${it.heldout ? ' <span class="pill ho">held out</span>' : ''} <span class="pill lic">${it.licence}</span></h3>
      <div class="sub">test item ${it.item} · ${it.n_points.toLocaleString('en-US')} surface points · the signed distance as level-set tokens</div>
      <div class="kv">
        <div><div class="k">This item, tokens</div><div class="v acc">${fmtNum(it.acc_tokens)}<small> spacings</small></div></div>
        <div><div class="k">Optimized tokens</div><div class="v opt">${fmtNum(it.acc_opt)}<small> spacings</small></div></div>
        <div><div class="k">Compression</div><div class="v">${raw.compression}<small> vs coordinates, octree included</small></div></div>
        <div><div class="k">Missed surface</div><div class="v">${fmtPct(100 * it.missed_tokens)}<small>%</small></div></div>
      </div>
      <p class="note" style="margin:0 0 4px">Mean distance of the decoded surface to the true one (acc), in median spacings of the surface points, and the share of the true surface with no decoded point within one spacing.</p>
      <table class="ds-table"><thead><tr><th>Test shapes (Table 1), same bits</th><th>acc</th></tr></thead><tbody>${rows.map(([n, c]) => `<tr class="${c === 'ariadne' ? 'me' : ''}"><td class="${r.bold.includes(c) ? 'best' : ''}">${n}</td><td>${raw[c]}</td></tr>`).join('')}</tbody></table>
      ${srcHtml(it)}`;
  }

  // links elsewhere on the page can open a dataset: <a data-viewer="drivaernet">
  document.addEventListener('click', (e) => {
    const a = e.target.closest('[data-viewer]'); if (!a) return;
    const k = a.dataset.viewer; if (!data.items[k]) return;
    key = k; type = data.items[k].group; render();
  });
  render();
}
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
