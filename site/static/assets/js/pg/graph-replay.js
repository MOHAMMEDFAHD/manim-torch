// D.08 lab: replay a graph PyTorch recorded. Every value and gradient shown is
// read from the fixture; this script only formats and arranges them.
import { svg, text, h, loadLab, flag } from './ui.mjs';
import { fmt } from './math.mjs';

const { root, data } = loadLab();
const N = Object.fromEntries(data.nodes.map((n) => [n.id, n]));
const L = (a, b) => data.edges.find((e) => e.from === a && e.to === b).local;
const f = (v) => fmt(v, 4);
const POS = { x: [70, 80], w: [70, 230], m: [250, 155], s: [430, 155], y: [610, 120] };

const steps = [
  { phase: 'f', node: 'x', say: () => `Leaf x = ${f(N.x.value)} (requires_grad=True).` },
  { phase: 'f', node: 'w', say: () => `Leaf w = ${f(N.w.value)}.` },
  { phase: 'f', node: 'm', say: () => `m = x · w = ${f(N.x.value)} × ${f(N.w.value)} = ${f(N.m.value)}. PyTorch records ${N.m.grad_fn}.` },
  { phase: 'f', node: 's', say: () => `s = sin(m) = sin(${f(N.m.value)}) = ${f(N.s.value)}. Recorded as ${N.s.grad_fn}.` },
  { phase: 'f', node: 'y', say: () => `y = s + x = ${f(N.s.value)} + ${f(N.x.value)} = ${f(N.y.value)}. Recorded as ${N.y.grad_fn}. Forward pass done.` },
  { phase: 'b', node: 'y', say: () => `backward() seeds ∂y/∂y = ${f(N.y.grad)}.` },
  { phase: 'b', node: 's', edge: ['s', 'y'], say: () => `∂y/∂s = ∂y/∂y × ∂(s + x)/∂s = ${f(N.y.grad)} × ${f(L('s', 'y'))} = ${f(N.s.grad)}.` },
  { phase: 'b', node: 'm', edge: ['m', 's'], say: () => `∂y/∂m = ∂y/∂s × cos(m) = ${f(N.s.grad)} × ${f(L('m', 's'))} = ${f(N.m.grad)}.` },
  { phase: 'b', node: 'w', edge: ['w', 'm'], say: () => `∂y/∂w = ∂y/∂m × x = ${f(N.m.grad)} × ${f(L('w', 'm'))} = ${f(N.w.grad)}. Stored in w.grad.` },
  { phase: 'b', node: 'x', edge: ['x', 'm'], edge2: ['x', 'y'], say: () => `x feeds two nodes, so its gradients add: ∂y/∂x = ${f(N.y.grad)} × ${f(L('x', 'y'))} + ${f(N.m.grad)} × ${f(L('x', 'm'))} = ${f(N.x.grad)}. Stored in x.grad.` },
];

let k = -1;
const fig = svg('svg', { class: 'pg-svg', viewBox: '0 0 700 300', role: 'img', 'aria-label': 'Computational graph of y = sin(x · w) + x' });
const label = h('span', { class: 'pg-step-label' });
const back = h('button', { class: 'btn btn-small', type: 'button' }, 'Back');
const fwd = h('button', { class: 'btn btn-small btn-primary', type: 'button' }, 'Step');
const reset = h('button', { class: 'btn btn-small', type: 'button' }, 'Reset');
const say = h('p', { class: 'formula', 'aria-live': 'polite', style: 'white-space:normal' });
root.append(h('pre', { class: 'formula', style: 'margin:0 0 .9rem' }, data.code),
  h('div', { class: 'pg-steps' }, back, fwd, reset, label), fig, h('div', { class: 'pg-out' }, say), flag(false));

function draw() {
  fig.replaceChildren();
  const done = (id, phase) => steps.slice(0, k + 1).some((s) => s.node === id && s.phase === phase);
  const doneEdge = (a, b) => steps.slice(0, k + 1).some((s) => s.phase === 'b' && ((s.edge && s.edge.join() === `${a},${b}`) || (s.edge2 && s.edge2.join() === `${a},${b}`)));
  for (const e of data.edges) {
    const [x1, y1] = POS[e.from], [x2, y2] = POS[e.to];
    const cls = doneEdge(e.from, e.to) ? 'edge bwd' : (done(e.to, 'f') ? 'edge fwd' : 'edge');
    const path = e.from === 'x' && e.to === 'y' ? `M${x1 + 52} ${y1 - 10} C 300 20, 520 40, ${x2 - 52} ${y2 - 12}` : `M${x1 + 52} ${y1} L${x2 - 52} ${y2}`;
    svg('path', { d: path, class: cls }, fig);
    if (doneEdge(e.from, e.to)) {
      const mx = e.from === 'x' && e.to === 'y' ? 410 : (x1 + x2) / 2, my = e.from === 'x' && e.to === 'y' ? 44 : (y1 + y2) / 2 - 8;
      text(fig, mx, my, `× ${f(e.local)}`, 'val-g', { 'text-anchor': 'middle' });
    }
  }
  for (const n of data.nodes) {
    const [x, y] = POS[n.id];
    const isF = done(n.id, 'f'), isB = done(n.id, 'b');
    svg('rect', { x: x - 52, y: y - 28, width: 104, height: 56, rx: 8, class: isB ? 'node-box bwd' : isF ? 'node-box fwd' : 'node-box' }, fig);
    text(fig, x, y - 8, n.label, 'svg-strong', { 'text-anchor': 'middle' });
    if (isF) text(fig, x, y + 9, f(n.value), 'val-f', { 'text-anchor': 'middle' });
    if (isB) text(fig, x, y + 23, `grad ${f(n.grad)}`, 'val-g', { 'text-anchor': 'middle' });
    if (n.grad_fn) text(fig, x, y + 44, n.grad_fn, 'svg-label', { 'text-anchor': 'middle' });
  }
  const cur = steps[k];
  label.textContent = k < 0 ? 'Press Step to run the forward pass.' : `${cur.phase === 'f' ? 'Forward' : 'Backward'} step ${k + 1} of ${steps.length}`;
  say.textContent = k < 0 ? 'Blue boxes hold forward values. Orange boxes hold gradients.' : cur.say();
  back.disabled = k < 0; fwd.disabled = k >= steps.length - 1;
}
fwd.addEventListener('click', () => { k = Math.min(k + 1, steps.length - 1); draw(); });
back.addEventListener('click', () => { k = Math.max(k - 1, -1); draw(); });
reset.addEventListener('click', () => { k = -1; draw(); });
draw();
