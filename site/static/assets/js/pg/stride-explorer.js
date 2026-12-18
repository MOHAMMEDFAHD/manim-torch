// T.04 lab: shape + axis order -> strides -> memory address of any cell.
import * as M from './math.mjs';
import { svg, text, h, loadLab, flag } from './ui.mjs';

const { root, data } = loadLab();
const verified = new Set(data.cases.map((c) => c.base_shape.join('x') + '|' + c.perm.join()));
const state = { shape: [2, 3, 4], perm: [0, 1, 2], pick: [1, 2, 3] };

const sizeInputs = [0, 1, 2].map((k) => h('input', { type: 'number', min: 1, max: 4, value: state.shape[k], 'aria-label': `Size of axis ${k}` }));
const rankSel = h('select', { 'aria-label': 'Number of axes' }, [1, 2, 3].map((r) => h('option', { value: r, selected: r === 3 }, `${r}`)));
const permSel = h('select', { 'aria-label': 'Axis order' });
const controls = h('div', { class: 'pg-controls' },
  h('label', {}, 'Axes', rankSel),
  h('label', {}, 'Shape', h('div', { class: 'row' }, sizeInputs)),
  h('label', {}, 'permute(...)', permSel));
const fig = svg('svg', { class: 'pg-svg', role: 'img', 'aria-label': 'Tensor view and its memory' });
const out = h('div', { class: 'pg-out' });
const flagBox = h('div');
root.append(controls, fig, out, flagBox);

function refreshPerms() {
  const r = state.shape.length;
  permSel.replaceChildren(...M.permutations(r).map((p) => h('option', { value: p.join(','), selected: p.join() === state.perm.join() }, `(${p.join(', ')})`)));
}

function readControls() {
  const r = Number(rankSel.value);
  state.shape = sizeInputs.slice(0, r).map((i) => Math.min(4, Math.max(1, Math.round(Number(i.value) || 1))));
  sizeInputs.forEach((i, k) => { i.hidden = k >= r; });
  if (state.perm.length !== r) state.perm = [...Array(r).keys()];
  else state.perm = permSel.value.split(',').map(Number);
  state.pick = state.pick.slice(0, r);
  while (state.pick.length < r) state.pick.push(0);
}

function draw() {
  const view = M.permuteView(state.shape, state.perm);
  const vs = view.shape;
  state.pick = state.pick.map((p, k) => Math.min(p, vs[k] - 1));
  const n = state.shape.reduce((a, b) => a * b, 1);
  const cs = 34, gap = 22;
  const slices = vs.length === 3 ? vs[0] : 1;
  const rows = vs.length === 1 ? 1 : vs[vs.length - 2];
  const cols = vs[vs.length - 1];
  const gridW = slices * cols * cs + (slices - 1) * gap;
  const memW = n * 26;
  const W = Math.max(gridW, memW) + 40;
  const memY = 70 + rows * cs + 60;
  const Hh = memY + 26 + 44;
  fig.setAttribute('viewBox', `0 0 ${W} ${Hh}`);
  fig.replaceChildren();
  text(fig, 20, 24, `View: shape (${vs.join(', ')})   stride (${view.stride.join(', ')})`, 'svg-strong');
  text(fig, 20, 44, 'Click a cell to see where it lives in memory.', 'svg-label');
  const target = M.address(state.pick, view.stride, view.offset);
  const gx0 = (W - gridW) / 2, gy = 64;
  const wires = svg('g', {}, fig);
  const memX = (W - memW) / 2;
  for (const idx of M.allIndices(vs)) {
    const s = vs.length === 3 ? idx[0] : 0;
    const i = vs.length === 1 ? 0 : idx[vs.length - 2];
    const j = idx[vs.length - 1];
    const x = gx0 + s * (cols * cs + gap) + j * cs, y = gy + i * cs;
    const a = M.address(idx, view.stride, view.offset);
    const on = idx.join() === state.pick.join();
    const g = svg('g', { tabindex: 0, role: 'button', 'aria-label': `Index (${idx.join(', ')}), address ${a}` }, fig);
    svg('rect', { x, y, width: cs, height: cs, class: on ? 'cell on' : 'cell' }, g);
    text(g, x + cs / 2, y + cs / 2, String(a), 'cell-text');
    const choose = () => { state.pick = idx; draw(); };
    g.addEventListener('click', choose);
    g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose(); } });
    if (on) {
      const mx = memX + a * 26 + 13;
      svg('path', { d: `M${x + cs / 2} ${y + cs} C ${x + cs / 2} ${(y + cs + memY) / 2}, ${mx} ${(y + cs + memY) / 2}, ${mx} ${memY}`, class: 'wire' }, wires);
    }
  }
  if (vs.length === 3) for (let s = 0; s < slices; s++) text(fig, gx0 + s * (cols * cs + gap), gy + rows * cs + 16, `[${s}]`, 'svg-label');
  for (let a = 0; a < n; a++) {
    svg('rect', { x: memX + a * 26, y: memY, width: 26, height: 26, class: a === target ? 'cell on' : 'cell' }, fig);
    text(fig, memX + a * 26 + 13, memY + 13, String(a), 'cell-text', { style: 'font-size:11px' });
  }
  text(fig, memX, memY + 44, `Memory: ${n} numbers from torch.arange(${n}); the value in each cell is its address`, 'svg-label');

  const terms = state.pick.map((i, k) => `${i}×${view.stride[k]}`).join(' + ');
  const contiguous = M.isContiguous(vs, view.stride);
  out.replaceChildren(
    h('p', { class: 'formula' }, `address(${state.pick.join(', ')}) = 0 + ${terms} = ${target}`),
    h('p', {}, contiguous
      ? 'This view is contiguous: reading it row by row walks memory in order.'
      : 'This view is not contiguous: row-by-row reading jumps around memory. view() would fail; contiguous() would copy.'),
    h('p', { class: 'formula' }, `x = torch.arange(${n}).reshape(${state.shape.join(', ')})${state.perm.join() === [...state.perm.keys()].join() ? '' : `.permute(${state.perm.join(', ')})`}`));
  flagBox.replaceChildren(flag(!verified.has(state.shape.join('x') + '|' + state.perm.join())));
}

rankSel.addEventListener('change', () => { readControls(); refreshPerms(); draw(); });
sizeInputs.forEach((i) => i.addEventListener('change', () => { readControls(); draw(); }));
permSel.addEventListener('change', () => { readControls(); draw(); });
refreshPerms();
readControls();
draw();
