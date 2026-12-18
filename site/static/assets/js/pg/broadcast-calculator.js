// T.08 lab: align two shapes from the right and apply PyTorch's broadcasting rule.
import * as M from './math.mjs';
import { h, loadLab, flag } from './ui.mjs';

const { root, data } = loadLab();
const parse = (s) => s.split(/[^0-9]+/).filter(Boolean).map(Number);
const key = (a, b) => `${a.join('x')}|${b.join('x')}`;
const recorded = new Map(data.cases.map((c) => [key(c.a, c.b), c]));
const fmtShape = (s) => `(${s.join(', ')}${s.length === 1 ? ',' : ''})`;

const inA = h('input', { class: 'shape', value: '4, 1, 3', 'aria-label': 'Shape of a' });
const inB = h('input', { class: 'shape', value: '5, 1', 'aria-label': 'Shape of b' });
const preset = h('select', { 'aria-label': 'Preset examples' }, h('option', { value: '' }, 'Choose an example'),
  data.cases.map((c, i) => h('option', { value: i }, `${fmtShape(c.a)} with ${fmtShape(c.b)}${c.ok ? '' : ' (fails)'}`)));
const out = h('div', { class: 'pg-out' });
root.append(h('div', { class: 'pg-controls' },
  h('label', {}, 'Shape of a', inA), h('label', {}, 'Shape of b', inB), h('label', {}, 'Examples recorded from PyTorch', preset)), out);

function run() {
  const a = parse(inA.value), b = parse(inB.value);
  if (a.some((n) => n > 64) || b.some((n) => n > 64) || a.length > 6 || b.length > 6) {
    out.replaceChildren(h('p', { class: 'pg-err' }, 'Use at most 6 axes with sizes up to 64.'));
    return;
  }
  const r = M.broadcastShapes(a, b);
  const rec = recorded.get(key(a, b));
  const n = r.padded[0].length;
  const head = h('tr', {}, h('th', {}, ''), ...r.axes.map((_, k) => h('th', {}, `axis ${k - n}`)));
  const row = (label, vals, side) => h('tr', {}, h('td', {}, label), ...vals.map((v, k) => {
    const ax = r.axes[k];
    const stretched = ax && ((side === 'a' && ax.rule === 'a stretches') || (side === 'b' && ax.rule === 'b stretches'));
    const padded = (side === 'a' && k < n - a.length) || (side === 'b' && k < n - b.length);
    return h('td', { class: stretched ? 'stretched' : '' }, padded ? `(${v})` : String(v));
  }));
  const rows = [head, row('a', r.padded[0], 'a'), row('b', r.padded[1], 'b')];
  if (r.ok) rows.push(h('tr', {}, h('td', {}, 'result'), ...r.result.map((v) => h('td', {}, h('strong', {}, String(v))))));
  const kids = [h('table', {}, rows),
    h('p', {}, 'Sizes in brackets were padded with 1 on the left. Highlighted sizes are stretched without copying data.')];
  if (r.ok) {
    kids.push(h('p', { class: 'pg-ok' }, `Result shape ${fmtShape(r.result)}`));
    kids.push(h('p', { class: 'formula' }, `a.expand${fmtShape(r.result)}.stride() = ${fmtShape(M.expandedStrides(a, r.result))}`));
    kids.push(h('p', { class: 'formula' }, `b.expand${fmtShape(r.result)}.stride() = ${fmtShape(M.expandedStrides(b, r.result))}`));
    kids.push(h('p', {}, 'A stride of 0 means every step along that axis reads the same memory.'));
  } else {
    kids.push(h('p', { class: 'pg-err' }, `PyTorch refuses: sizes ${r.axes[r.axes.length - 1].a} and ${r.axes[r.axes.length - 1].b} clash at axis ${r.conflictAxis}, and neither is 1.`));
    if (rec && !rec.ok) kids.push(h('p', { class: 'formula' }, `RuntimeError: ${rec.error}`));
  }
  kids.push(flag(!rec));
  out.replaceChildren(...kids);
}

preset.addEventListener('change', () => {
  if (preset.value === '') return;
  const c = data.cases[Number(preset.value)];
  inA.value = c.a.join(', '); inB.value = c.b.join(', ');
  run();
});
inA.addEventListener('input', run);
inB.addEventListener('input', run);
run();
