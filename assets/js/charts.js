// Charts built from the paper's Table 1 (assets/data/paper.json, build.py): the pips of the key results, the
// per-dataset dot plot with its table view, the bit shares of whole samples, and the data credits.
// Series colours are the dataviz reference steps, validated per view for both themes (main.css: --s-*).
import { loadJSON, cssVar, onTheme } from './common.js';

loadJSON('assets/data/paper.json').then((P) => {
  pips(P);
  dotplot(P);
  bitShares();
  credits(P);
}).catch((e) => console.error(e));

// ── pips: one mark per dataset ────────────────────────────────────────────────────────────────────────────────────
function pips(P) {
  const all = P.table1.fields;                                  // every row of Table 1, as its footer counts them
  const fill = (el, on, title, rows = all) => {
    if (!el) return;
    let g = null, html = '';
    rows.forEach((r, i) => {
      if (g !== null && r.group !== g) html += '<span class="gap"></span>';
      g = r.group;
      const cls = on === null ? 'on' : on(r) ? 'on' : 'off';
      html += `<i class="${cls}${r.heldout ? ' ho' : ''}" title="${r.name}${r.heldout ? ' (held out)' : ''}: ${title(r)}"></i>`;
    });
    el.innerHTML = html;
  };
  fill(document.getElementById('pips-datasets'), null, (r) => r.group);
  fill(document.getElementById('pips-below5'), (r) => r.ariadne < 5, (r) => `${r.raw.ariadne}% error`);
  fill(document.querySelector('[data-pips="cnn"]'), (r) => r.ariadne < r.cnn, (r) => `Ariadne ${r.raw.ariadne}%, CNN ${r.raw.cnn}%`,
    all.filter((r) => r.cnn != null));
  fill(document.querySelector('[data-pips="sp"]'), (r) => r.ariadne < r.sp, (r) => `Ariadne ${r.raw.ariadne}%, SP ${r.raw.sp}%`);
  fill(document.querySelector('[data-pips="siren"]'), (r) => r.optimized < r.siren, (r) => `optimized ${r.raw.optimized}%, SIREN ${r.raw.siren}%`);
}

// ── the dot plot ──────────────────────────────────────────────────────────────────────────────────────────────────
const VIEWS = {
  tok: {
    block: 'fields', unit: '%',
    title: 'Relative <i>L</i><sup>1</sup> error <small>%, log scale, full test sets</small>',
    series: [
      { key: 'ariadne', label: 'Ariadne', color: '--s-ariadne', shape: 'circle' },
      { key: 'cnn', label: 'CNN (Phaedra)', color: '--s-cnn', shape: 'circle' },
      { key: 'sp', label: 'Supernode Perceiver', color: '--s-sp', shape: 'circle' },
    ],
    cap: 'Relative <i>L</i><sup>1</sup> error on the full test set of every dataset, all at Ariadne’s number of tokens and bits (Table&nbsp;1 of the paper). CNN: the convolutional tokenizers of Phaedra, on the grids only. Supernode Perceiver: one supernode per Ariadne patch, with Ariadne’s quantizer, data and training budget. Datasets in coral are held out from training; † a 128³ grid, twice the resolution of the training data. Hover or tap a row for the values.',
  },
  fit: {
    block: 'fields', unit: '%',
    title: 'Relative <i>L</i><sup>1</sup> error <small>%, log scale, a subset of each test set</small>',
    series: [
      { key: 'finetuned', label: 'Ariadne fine-tuned', color: '--s-ariadne', shape: 'ring' },
      { key: 'optimized', label: 'Ariadne, optimized tokens', color: '--s-ariadne', shape: 'diamond' },
      { key: 'siren', label: 'SIREN per sample', color: '--s-siren', shape: 'circle' },
      { key: 'neurcomp', label: 'NeurComp (grids)', color: '--s-neurcomp', shape: 'square' },
    ],
    cap: 'Encodings that spend effort on one dataset or one sample, at the same bits, on a subset of each test set (Table&nbsp;1): Ariadne fine-tuned on the dataset, the optimized tokens of that model, a SIREN fitted to each sample and stored in the same bits (the best of its variants and fitting budgets on the test items themselves, which favors SIREN), and NeurComp on the grids. The per-sample fits take far longer to encode; see the key results.',
  },
  geo: {
    block: 'geometry', unit: 'spacings',
    title: 'Surface error <small>median point spacings, log scale</small>',
    series: [
      { key: 'ariadne', label: 'Ariadne', color: '--s-ariadne', shape: 'circle' },
      { key: 'gpcc', label: 'G-PCC', color: '--s-codec', shape: 'square' },
      { key: 'draco', label: 'Draco', color: '--s-codec', shape: 'triangle' },
      { key: 'sparsepcgc', label: 'SparsePCGC', color: '--s-codec', shape: 'diamond' },
    ],
    cap: 'Mean distance of the decoded surface to the true surface (acc), in median spacings of the surface points, with every codec at Ariadne’s bits per point (Table&nbsp;1): G-PCC in its best mode per item, SparsePCGC fine-tuned on the shape corpora. NASA CRM is held out. The table view adds Ariadne’s optimized tokens and a SIREN fitted to each shape’s signed distance.',
  },
};
const TABLE_COLS = {
  fields: [['compression', 'compression'], ['ariadne', 'Ariadne'], ['cnn', 'Phaedra'], ['sp', 'SP'], ['finetuned', 'fine-tuned'], ['optimized', 'optimized'], ['siren', 'SIREN'], ['neurcomp', 'NeurComp']],
  geometry: [['compression', 'compression'], ['ariadne', 'Ariadne'], ['gpcc', 'G-PCC'], ['draco', 'Draco'], ['sparsepcgc', 'SparsePCGC'], ['optimized', 'Ariadne opt.'], ['siren', 'SIREN']],
};
const NS = 'http://www.w3.org/2000/svg';

function dotplot(P) {
  const boxEl = document.getElementById('ch-box');
  if (!boxEl) return;
  const tip = document.getElementById('ch-tip');
  const seg = document.getElementById('ch-view');
  const legend = document.getElementById('ch-legend');
  const capEl = document.getElementById('ch-cap');
  const titleEl = document.getElementById('ch-title');
  const tableBtn = document.getElementById('ch-table');
  const tableWrap = document.getElementById('ch-tablewrap');
  let view = 'tok', asTable = false;

  function marker(shape, x, y, color, r = 5.2) {
    let el;
    if (shape === 'circle' || shape === 'ring') {
      el = document.createElementNS(NS, 'circle');
      el.setAttribute('cx', x); el.setAttribute('cy', y); el.setAttribute('r', shape === 'ring' ? r - 0.8 : r);
    } else {
      const pts = shape === 'square' ? [[-r, -r], [r, -r], [r, r], [-r, r]].map(([a, b]) => [a * 0.88, b * 0.88])
        : shape === 'triangle' ? [[0, -r * 1.15], [r * 1.1, r * 0.8], [-r * 1.1, r * 0.8]]
          : [[0, -r * 1.25], [r * 1.05, 0], [0, r * 1.25], [-r * 1.05, 0]];
      el = document.createElementNS(NS, 'polygon');
      el.setAttribute('points', pts.map(([a, b]) => `${x + a},${y + b}`).join(' '));
    }
    if (shape === 'ring') { el.setAttribute('fill', cssVar('--bg')); el.setAttribute('stroke', color); el.setAttribute('stroke-width', '2.2'); }
    else { el.setAttribute('fill', color); el.setAttribute('stroke', cssVar('--bg')); el.setAttribute('stroke-width', '1.6'); }
    return el;
  }
  function legendHtml(v) {
    return v.series.map((s) => {
      const c = cssVar(s.color);
      const svg = `<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true">${
        s.shape === 'circle' ? `<circle r="5" fill="${c}"/>` : s.shape === 'ring' ? `<circle r="4.2" fill="none" stroke="${c}" stroke-width="2"/>`
          : s.shape === 'square' ? `<rect x="-4.5" y="-4.5" width="9" height="9" fill="${c}"/>`
            : s.shape === 'triangle' ? `<polygon points="0,-5.5 5.2,4 -5.2,4" fill="${c}"/>` : `<polygon points="0,-6 5,0 0,6 -5,0" fill="${c}"/>`}</svg>`;
      return `<span>${svg}${s.label}</span>`;
    }).join('');
  }

  function draw() {
    const v = VIEWS[view];
    const rows = P.table1[v.block];
    titleEl.innerHTML = v.title;
    capEl.innerHTML = v.cap;
    legend.innerHTML = legendHtml(v);
    seg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
    if (tableBtn) tableBtn.setAttribute('aria-pressed', String(asTable));
    boxEl.querySelectorAll('svg').forEach((s) => s.remove());
    if (tableWrap) { tableWrap.hidden = !asTable; if (asTable) tableWrap.innerHTML = table(v.block); }
    boxEl.hidden = asTable;
    legend.hidden = asTable;
    if (asTable) return;
    const W = boxEl.clientWidth || 800;
    const phone = W < 560;
    const lab = phone ? 112 : 196, right = 14, top = 26, rowH = phone ? 24 : 22, grpH = 26, dl = phone ? 0 : 40;
    const vals = rows.flatMap((r) => v.series.map((s) => r[s.key])).filter((x) => x > 0);
    let lo = Math.log10(Math.min(...vals)), hi = Math.log10(Math.max(...vals));
    lo = Math.floor(lo * 2) / 2 - 0.05; hi = Math.ceil(hi * 2) / 2 + 0.05;
    const X = (x) => lab + (Math.log10(x) - lo) / (hi - lo) * (W - lab - right);
    let y = top + dl, g = null;
    const layout = rows.map((r) => {
      const head = r.group !== g; g = r.group;
      if (head) y += grpH;
      const out = { r, y: y + rowH / 2, head, gy: y - grpH / 2 + 4 };
      y += rowH;
      return out;
    });
    const H = y + 10;
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('height', H);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', `${v.series.map((s) => s.label).join(', ')}: ${v.block === 'geometry' ? 'surface error' : 'relative L1 error'} per dataset, log scale`);
    // grid and ticks: 1-2-5 per decade
    const ticks = [];
    for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) [1, 2, 5].forEach((m) => { const t = m * 10 ** e; if (Math.log10(t) >= lo && Math.log10(t) <= hi) ticks.push(t); });
    const major = ticks.filter((t) => Math.abs(Math.log10(t) - Math.round(Math.log10(t))) < 1e-9);
    const shown = (phone || ticks.length > 12) ? (major.length >= 2 ? major : ticks) : ticks;
    ticks.forEach((t) => {
      const l = document.createElementNS(NS, 'line');
      l.setAttribute('x1', X(t)); l.setAttribute('x2', X(t)); l.setAttribute('y1', top - 6); l.setAttribute('y2', H - 6);
      l.setAttribute('class', 'gridl'); svg.appendChild(l);
    });
    shown.forEach((t) => {
      const tx = document.createElementNS(NS, 'text');
      tx.setAttribute('x', X(t)); tx.setAttribute('y', top - 12); tx.setAttribute('text-anchor', 'middle'); tx.setAttribute('class', 'tick');
      tx.textContent = t >= 1 ? String(t) : String(Number(t.toPrecision(1))); svg.appendChild(tx);
    });
    const unit = document.createElementNS(NS, 'text');
    unit.setAttribute('x', W - right); unit.setAttribute('y', H - 0); unit.setAttribute('text-anchor', 'end'); unit.setAttribute('class', 'tick');
    unit.textContent = v.unit === '%' ? 'error, %' : 'error, point spacings'; svg.appendChild(unit);
    layout.forEach(({ r, y: cy, head, gy }, i) => {
      if (head) {
        const gt = document.createElementNS(NS, 'text');
        gt.setAttribute('x', 0); gt.setAttribute('y', gy + 8); gt.setAttribute('class', 'grp'); gt.textContent = r.group; svg.appendChild(gt);
      }
      const row = document.createElementNS(NS, 'g'); row.setAttribute('class', 'row');
      const band = document.createElementNS(NS, 'rect');
      band.setAttribute('x', 0); band.setAttribute('y', cy - rowH / 2 + 1); band.setAttribute('width', W); band.setAttribute('height', rowH - 2);
      band.setAttribute('rx', 6); band.setAttribute('class', 'band'); row.appendChild(band);
      const nm = document.createElementNS(NS, 'text');
      nm.setAttribute('x', 8); nm.setAttribute('y', cy + 4); nm.setAttribute('class', `dsn${r.heldout ? ' ho' : ''}`);
      let name = r.name + (r.heldout ? ' *' : '') + (r.beyond ? ' †' : '');
      if (phone && name.length > 17) name = name.slice(0, 16) + '…';
      nm.textContent = name; row.appendChild(nm);
      const xs = v.series.map((s) => r[s.key]).filter((x) => x > 0).map(X);
      const span = document.createElementNS(NS, 'line');
      span.setAttribute('x1', Math.min(...xs)); span.setAttribute('x2', Math.max(...xs)); span.setAttribute('y1', cy); span.setAttribute('y2', cy);
      span.setAttribute('class', 'span'); row.appendChild(span);
      // draw Ariadne last, on top
      [...v.series].reverse().forEach((s) => { if (r[s.key] > 0) row.appendChild(marker(s.shape, X(r[s.key]), cy, cssVar(s.color))); });
      row.addEventListener('pointerenter', (e) => showTip(e, r, v, cy));
      row.addEventListener('pointermove', (e) => showTip(e, r, v, cy));
      row.addEventListener('pointerdown', (e) => showTip(e, r, v, cy));
      row.addEventListener('pointerleave', () => { tip.hidden = true; });
      svg.appendChild(row);
      // direct labels: above the first row, each series at its first-row marker, staggered upwards when two would
      // collide (the legend above the chart names them too)
      if (i === 0 && !phone) {
        const lv = [];
        v.series.map((s_) => ({ s: s_, x: X(r[s_.key]) })).filter((o) => r[o.s.key] > 0).sort((a, b) => a.x - b.x).forEach((o) => {
          const name = o.s.label.replace('Ariadne, ', '').replace('Ariadne ', '').replace(' (Phaedra)', '');
          const w = name.length * 6.3 + 10;
          let level = 0;
          while (lv.some((q) => q.level === level && Math.abs(q.x - o.x) < (q.w + w) / 2)) level++;
          lv.push({ x: o.x, w, level });
          const t = document.createElementNS(NS, 'text');
          const yy = cy - 12 - 13 * level;
          t.setAttribute('x', Math.min(Math.max(o.x, lab + w / 2), W - right - w / 2)); t.setAttribute('y', yy);
          t.setAttribute('text-anchor', 'middle'); t.setAttribute('class', 'dlab'); t.textContent = name;
          const ln = document.createElementNS(NS, 'line');
          ln.setAttribute('x1', o.x); ln.setAttribute('x2', o.x); ln.setAttribute('y1', yy + 3); ln.setAttribute('y2', cy - 6);
          ln.setAttribute('class', 'dlab-line');
          svg.appendChild(ln); svg.appendChild(t);
        });
      }
    });
    boxEl.insertBefore(svg, tip);
  }

  function showTip(e, r, v, cy) {
    const box = boxEl.getBoundingClientRect();
    const rowsHtml = v.series.filter((s) => r[s.key] != null).map((s) => `<div class="r"><span><i style="background:${cssVar(s.color)}"></i>${s.label}</span><b>${r.raw[s.key]}</b></div>`).join('');
    tip.innerHTML = `<b>${r.name}</b>${r.heldout ? ' <span class="muted">(held out)</span>' : ''}${r.beyond ? ' <span class="muted">(128³, twice the training resolution)</span>' : ''}<div class="note" style="margin:2px 0 6px">${r.raw.compression} smaller than single precision</div>${rowsHtml}`;
    tip.hidden = false;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = e.clientX - box.left + 16; if (x + tw > box.width) x = e.clientX - box.left - tw - 16; x = Math.max(0, x);
    let y = cy - th / 2; y = Math.max(0, Math.min(y, boxEl.clientHeight - th));
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
  }

  function table(block) {
    const cols = TABLE_COLS[block];
    const rows = P.table1[block];
    let g = null;
    const body = rows.map((r) => {
      const head = r.group !== g ? `<tr class="grp"><td colspan="${cols.length + 1}">${r.group}</td></tr>` : '';
      g = r.group;
      return head + `<tr><td>${r.name}${r.heldout ? ' *' : ''}${r.beyond ? ' †' : ''}</td>${cols.map(([k]) => `<td class="${r.bold.includes(k) ? 'best' : ''}">${r.raw[k]}</td>`).join('')}</tr>`;
    }).join('');
    const foot = block === 'geometry' ? P.table1.geometry_footer : P.table1.footer;
    const fr = Object.entries(foot).map(([k, vals]) => `<tr class="foot"><td colspan="2">${k}</td>${cols.slice(1).map(([c]) => `<td>${vals[c] ?? ''}</td>`).join('')}</tr>`).join('');
    return `<div class="table-scroll"><table class="ds-table full"><thead><tr><th>${block === 'geometry' ? 'shape set' : 'dataset'}</th>${cols.map(([, l]) => `<th>${l}</th>`).join('')}</tr></thead><tbody>${body}${fr}</tbody></table></div>
      <p class="note">Table&nbsp;1 of the paper. Compression: against single precision, without entropy coding. ${block === 'geometry' ? 'Surface error (acc) in median point spacings.' : 'Relative <i>L</i><sup>1</sup> error in %; left of fine-tuned: full test sets; fine-tuned, optimized, SIREN and NeurComp: a subset of each test set; CNN and NeurComp on the grids only (footer over them).'} Bold in the paper (dot here): the lowest error of each group; * held out; † a 128³ grid, twice the training resolution.</p>`;
  }

  seg.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; view = b.dataset.view; draw(); });
  if (tableBtn) tableBtn.addEventListener('click', () => { asTable = !asTable; draw(); });
  document.querySelectorAll('[data-chart-view]').forEach((a) => a.addEventListener('click', () => { view = a.dataset.chartView; asTable = false; draw(); }));
  onTheme(draw);
  let w = 0;
  new ResizeObserver(() => { if (Math.abs(boxEl.clientWidth - w) > 4) { w = boxEl.clientWidth; draw(); } }).observe(boxEl);
  draw();
}

// ── where the bits of a whole sample go ───────────────────────────────────────────────────────────────────────────
function bitShares() {
  const el = document.getElementById('bits-rows');
  if (!el) return;
  const rows = [['field tokens', el.dataset.field, '--s-ariadne'], ['geometry tokens', el.dataset.geo, '--s-siren'], ['side information', el.dataset.side, '--s-cnn']];
  el.innerHTML = rows.map(([n, r, c]) => {
    const [a, b] = r.split(',').map(Number);
    return `<div class="bits-row"><span>${n}</span><span class="track" style="color:var(${c})"><span class="fill lo" style="left:0;width:${a}%"></span><span class="fill hi" style="left:${a}%;width:${b - a}%"></span></span><span class="v">${a}–${b}%</span></div>`;
  }).join('') + '<p class="note" style="margin:6px 0 0">Share of the bits of a whole sample, the range over the three datasets; geometry: the level-set tokens and the octree; side information: the field tree, the number of points in each patch and the bounding box.</p>';
}

// ── data credits ──────────────────────────────────────────────────────────────────────────────────────────────────
function credits(P) {
  const el = document.getElementById('credits');
  if (!el) return;
  el.innerHTML = P.credits.map((c) => {
    const s = c.sources.map((x) => (x.url ? `<a href="${x.url}">${x.who} (${x.year})</a>` : `${x.who} (${x.year})`)).join('; ');
    return `<p><b>${c.name}</b>${c.heldout ? ' (held out)' : ''}: ${s || '–'}. <span class="muted">${c.licence === 'none' ? 'No licence stated' : c.licence}.</span></p>`;
  }).join('');
}
