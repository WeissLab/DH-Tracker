// Sortable, virtualized track table linked to the selection.
// Only the rows in view (+ a small buffer) exist in the DOM; nothing is rendered while the
// Tracks tab is hidden (a dirty flag is kept instead).
import { S } from './state.js';
import { on, emit, fmt, trackColor, debounce } from './util.js';

const COLS = [
  { key: 'id', label: 'track', d: 0 },
  { key: 'len', label: 'len', d: 0, title: 'number of localizations (after filters)' },
  { key: 'first', label: 'first', d: 0 },
  { key: 'last', label: 'last', d: 0 },
  { key: 'meanZ', label: 'z̄', d: 2, title: 'mean z (µm)' },
  { key: 'zRange', label: 'Δz', d: 2, title: 'z range (µm)' },
  { key: 'net', label: 'net', d: 2, title: 'net 3D displacement first→last (µm)' },
  { key: 'maxStep', label: 'step', d: 2, title: 'max step between consecutive localizations (µm)' },
  { key: 'pctRec', label: '%rec', d: 0, title: '% recovered localizations', optional: 'recovered' },
  { key: 'bright', label: 'bright', d: 0, title: 'brightness (%): median weaker-lobe amplitude relative to the tracks within 150 px', optional: 'bright' },
  { key: 'motion', label: 'motion', title: 'motion type of the whole track (aTrack-style likelihood-ratio test): directed, confined or Brownian', optional: 'motionClass',
    format: s => ['Brownian', 'confined', 'directed'][s.motion] || '' },
  { key: 'moving', label: 'moving', d: 0, title: 'Fitted frames with P(moving) > 0.5 after filters. A range indicates an ambiguous rounded probability in an older fit.', optional: 'pMoving',
    format: s => s.movingMax > s.moving ? `${s.moving}–${s.movingMax}` : fmt(s.moving, 0) },
  { key: 'speed', label: 'speed', d: 3, optional: 'speedWhileMoving' },
];
const RH = 24;
let sortKey = 'id', sortDir = 1;
let head, scroller, spacer, body, lastClickedId = null, activeId = null;
let rows = [], columns = [];
let paintedRows, paintedStart, paintedEnd;
let dirty = true;
const visible = () => S.ui.panel && S.ui.tab === 'tracks';

export function initTable() {
  head = document.getElementById('tblHead');
  scroller = document.getElementById('tblScroll');
  spacer = document.getElementById('tblSpacer');
  body = document.getElementById('tblBody');
  head.addEventListener('click', e => {
    const k = e.target.closest('button')?.dataset.key;
    if (!k) return;
    if (sortKey === k) sortDir = -sortDir;
    else { sortKey = k; sortDir = k === 'id' ? 1 : -1; }
    dirty = true;
    refreshTable();
  });
  body.addEventListener('click', e => {
    const tr = e.target.closest('.tr');
    if (!tr) return;
    activeId = Number(tr.dataset.id);
    scroller.focus({ preventScroll: true });
    pick(e);
    paint();
  });
  body.addEventListener('dblclick', e => {
    const tr = e.target.closest('.tr');
    if (tr) emit('gotoTrack', Number(tr.dataset.id));
  });
  scroller.addEventListener('keydown', onGridKey);
  let raf = 0;
  scroller.addEventListener('scroll', () => {
    if (!raf) raf = requestAnimationFrame(() => { raf = 0; paint(); });
  });
  new ResizeObserver(paint).observe(scroller);
  const mark = debounce(() => { dirty = true; refreshTable(); }, 60);
  on('data', () => { activeId = null; lastClickedId = null; mark(); });
  on('filter', mark);
  on('selection', () => {
    if (!visible()) return;
    if (document.activeElement !== scroller && S.sel.size) {
      const i = rows.findIndex(r => S.sel.has(r.id));
      if (i >= 0) { activeId = rows[i].id; revealRow(i); }
    }
    paint();
  });
  on('panel', refreshTable);
}

function pick(e) {
  if (e.shiftKey && lastClickedId !== null) {
    const a = rows.findIndex(r => r.id === lastClickedId), b = rows.findIndex(r => r.id === activeId);
    if (a >= 0 && b >= 0) {
      emit('setSelection', { ids: rows.slice(Math.min(a, b), Math.max(a, b) + 1).map(r => r.id), mode: 'add' });
      return;
    }
  }
  lastClickedId = activeId;
  emit('pickTrack', { id: activeId, additive: e.ctrlKey || e.metaKey, source: 'table' });
}

function onGridKey(e) {
  if (e.target !== scroller || !rows.length) return;
  let i = Math.max(0, rows.findIndex(r => r.id === activeId));
  activeId = rows[i].id;
  switch (e.key) {
    case 'ArrowDown': i = Math.min(rows.length - 1, i + 1); break;
    case 'ArrowUp': i = Math.max(0, i - 1); break;
    case 'Home': i = 0; break;
    case 'End': i = rows.length - 1; break;
    case ' ': pick(e); break;
    case 'Enter': emit('gotoTrack', rows[i].id); break;
    default: return;
  }
  e.preventDefault();
  activeId = rows[i].id;
  revealRow(i);
  paint();
}

function revealRow(i) {
  const top = i * RH, h = scroller.clientHeight - head.offsetHeight;
  if (top < scroller.scrollTop) scroller.scrollTop = top;
  else if (top + RH > scroller.scrollTop + h) scroller.scrollTop = top + RH - h;
}

function cols() {
  return COLS.filter(c => !c.optional || S.ds?.has[c.optional]).map(c => {
    if (c.key !== 'speed') return c;
    const timing = S.ds.motionTiming, unit = timing?.time_unit;
    const units = unit === 's' ? 'µm/s' : unit === 'frame' ? 'µm/frame' : 'unit unknown';
    const dt = timing?.frame_interval_ms;
    const estimate = timing?.interval_source?.startsWith('estimated') ? ' (est.)' : '';
    const interval = dt ? ` using ${dt} ms between frames${estimate}` : '';
    return { ...c, label: `speed (${units})${estimate}`, title: `Mean 3D speed while moving, ${units}${interval}` };
  });
}

const cellText = (r, c) => c.format ? c.format(r) : fmt(r[c.key], c.d);

export function refreshTable() {
  if (!visible()) return;
  if (dirty) {
    dirty = false;
    columns = cols();
    rows = [];
    if (S.ds && S.F) for (let k = 0; k < S.ds.ids.length; k++) if (S.F.trackOk[k]) rows.push(S.F.stats[k]);
    rows.sort((a, b) => {
      const x = a[sortKey], y = b[sortKey];
      const fx = Number.isFinite(x), fy = Number.isFinite(y);
      if (!fx || !fy) return fx === fy ? a.id - b.id : fx ? -1 : 1;
      return (x - y) * sortDir || a.id - b.id;
    });
    if (!rows.some(r => r.id === activeId)) activeId = rows[0]?.id ?? null;

    // Use all filtered values, so scrolling virtual rows never changes the column widths.
    const widths = columns.map(c => {
      let chars = c.label.length + 2; // includes the sort arrow
      for (const r of rows) chars = Math.max(chars, cellText(r, c).length);
      const padding = c.key === 'id' || c.key === 'motion' ? 32 : 16;
      return chars + 'ch + ' + padding + 'px';
    });
    scroller.style.setProperty('--track-min', 'calc(' + widths.join(' + ') + ')');
    scroller.style.setProperty('--track-cols', widths.map(w => 'minmax(calc(' + w + '), 1fr)').join(' '));
    const focusedKey = head.contains(document.activeElement) && document.activeElement.dataset.key;
    head.innerHTML = columns.map(c => {
      const sort = c.key === sortKey ? ' aria-sort="' + (sortDir > 0 ? 'ascending' : 'descending') + '"' : '';
      return `<div class="th" role="columnheader"${sort}><button data-key="${c.key}" title="${c.title || c.label}">${c.label}</button></div>`;
    }).join('');
    if (focusedKey) head.querySelector(`[data-key="${focusedKey}"]`)?.focus({ preventScroll: true });
    spacer.style.height = rows.length * RH + 'px';
    scroller.setAttribute('aria-rowcount', rows.length + 1);
    scroller.setAttribute('aria-colcount', columns.length);
    document.getElementById('tableCount').textContent = rows.length + ' tracks';
  }
  paint();
}

function paint() {
  if (!visible() || !columns.length) return;
  const top = scroller.scrollTop, h = scroller.clientHeight;
  const i0 = Math.max(0, Math.floor(top / RH) - 5), i1 = Math.min(rows.length, Math.ceil((top + h) / RH) + 5);
  // A selection change during the first click must preserve the row for the second click.
  if (rows !== paintedRows || i0 !== paintedStart || i1 !== paintedEnd) {
    renderRows(i0, i1);
    paintedRows = rows; paintedStart = i0; paintedEnd = i1;
  }
  for (const tr of body.children) {
    const id = Number(tr.dataset.id), selected = S.sel.has(id);
    tr.classList.toggle('sel', selected);
    tr.classList.toggle('current', id === activeId);
    tr.setAttribute('aria-selected', selected);
  }
  const current = body.querySelector('.current');
  if (current) scroller.setAttribute('aria-activedescendant', current.id);
  else scroller.removeAttribute('aria-activedescendant');
}

function renderRows(i0, i1) {
  const html = [];
  for (let i = i0; i < i1; i++) {
    const s = rows[i];
    const cells = columns.map(c => {
      let value = cellText(s, c);
      if (c.key === 'id') value = `<span class="sw" style="background:${trackColor(s.id)}"></span>${value}`;
      if (c.key === 'motion' && value) value = `<span class="mc mc${s.motion}">${value}</span>`;
      return `<div role="gridcell">${value}</div>`;
    });
    html.push(`<div role="row" aria-rowindex="${i + 2}" id="track-row-${s.id}" class="tr" data-id="${s.id}" style="top:${i * RH}px">${cells.join('')}</div>`);
  }
  body.innerHTML = html.join('');
}
