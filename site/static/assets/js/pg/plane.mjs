// Shared 2x2 matrix controls and plane drawing for the L.03 and L.13 labs.
import * as M from './math.mjs';
import { svg, text, h } from './ui.mjs';

export const SIZE = 400, UNIT = 36, C = SIZE / 2;
export const P = ([x, y]) => [C + x * UNIT, C - y * UNIT];

export function matrixControls(cases, onChange, startName) {
  const start = cases.find((c) => c.name === startName) || cases[0];
  const inputs = [0, 1, 2, 3].map((k) => h('input', { type: 'number', step: 0.1, value: start.A[k >> 1][k & 1],
    'aria-label': ['Row 1, column 1', 'Row 1, column 2', 'Row 2, column 1', 'Row 2, column 2'][k] }));
  const preset = h('select', { 'aria-label': 'Preset matrices' }, cases.map((c) => h('option', { value: c.name, selected: c === start }, c.name)));
  const read = () => [[+inputs[0].value || 0, +inputs[1].value || 0], [+inputs[2].value || 0, +inputs[3].value || 0]];
  inputs.forEach((i) => i.addEventListener('input', () => { preset.value = ''; onChange(read()); }));
  preset.addEventListener('change', () => {
    const c = cases.find((x) => x.name === preset.value);
    if (!c) return;
    c.A.flat().forEach((v, k) => { inputs[k].value = v; });
    onChange(read());
  });
  const box = h('div', { class: 'pg-controls' },
    h('label', {}, 'Matrix A', h('div', { class: 'row', style: 'display:grid;grid-template-columns:auto auto;gap:.35rem' }, inputs)),
    h('label', {}, 'Presets recorded from PyTorch', preset));
  return { box, read, isPreset: (A) => cases.find((c) => c.A.flat().every((v, k) => v === A.flat()[k])) };
}

export function planeBase(fig) {
  fig.setAttribute('viewBox', `0 0 ${SIZE} ${SIZE}`);
  fig.replaceChildren();
  for (let k = -5; k <= 5; k++) {
    svg('line', { x1: C + k * UNIT, y1: 0, x2: C + k * UNIT, y2: SIZE, class: k ? 'plane-grid' : 'plane-axis' }, fig);
    svg('line', { x1: 0, y1: C + k * UNIT, x2: SIZE, y2: C + k * UNIT, class: k ? 'plane-grid' : 'plane-axis' }, fig);
  }
}

export function arrow(fig, from, to, cls, label) {
  const [x1, y1] = P(from), [x2, y2] = P(to);
  const len = Math.hypot(x2 - x1, y2 - y1);
  svg('line', { x1, y1, x2, y2, class: cls, 'stroke-linecap': 'round' }, fig);
  if (len > 8) {
    const ux = (x2 - x1) / len, uy = (y2 - y1) / len, s = 9;
    svg('path', { d: `M${x2} ${y2} L${x2 - s * ux + s * 0.5 * uy} ${y2 - s * uy - s * 0.5 * ux} L${x2 - s * ux - s * 0.5 * uy} ${y2 - s * uy + s * 0.5 * ux} Z`, class: cls }, fig);
  }
  if (label) text(fig, x2 + 6, y2 - 6, label, 'svg-strong');
}

export const f = (v) => M.fmt(v, 3);
