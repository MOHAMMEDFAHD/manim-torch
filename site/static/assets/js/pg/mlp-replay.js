// D.10 lab: replay a 3-5-3 network that PyTorch ran on a batch of 4.
// Every number comes from the fixture; nothing is recomputed here.
import { svg, text, h, loadLab, flag } from './ui.mjs';
import { fmt } from './math.mjs';

const { root, data: T } = loadLab();
const f = (v) => fmt(v, 3);
const X = [90, 330, 570];
const Y = (n, i) => 150 + (i - (n - 1) / 2) * 52;

const stages = [
  { name: 'Input', tell: (b) => `Sample ${b + 1} of ${T.batch_size}: x = (${T.x[b].map(f).join(', ')}), target class ${T.y[b]}. Edge width shows |weight|; blue is positive, orange negative.` },
  { name: 'Hidden layer', tell: () => 'z¹ = W¹x + b¹, then a¹ = tanh(z¹). Each hidden node shows a¹.' },
  { name: 'Output layer', tell: (b) => `z² = W²a¹ + b², then softmax gives probabilities. The target class ${T.y[b]} is ringed.` },
  { name: 'Loss', tell: (b) => `Cross-entropy for this sample is −log p[target] = −log ${f(T.p[b][T.y[b]])}. Averaged over the batch: loss = ${fmt(T.loss, 4)}.` },
  { name: 'Output error δ²', tell: () => `δ² = (p − one_hot(y)) / ${T.batch_size}. Positive means "too confident", negative means "not enough".` },
  { name: 'Gradient of W²', tell: () => `∂L/∂W² = Σ over the batch of δ² (a¹)ᵀ. Edge width now shows |gradient| for the whole batch.` },
  { name: 'Hidden error δ¹', tell: () => 'δ¹ = (W²ᵀ δ²) ⊙ (1 − a¹²): the output error sent back through W², gated by the slope of tanh.' },
  { name: 'Gradient of W¹', tell: () => '∂L/∂W¹ = Σ over the batch of δ¹ xᵀ. This is what loss.backward() leaves in l1.weight.grad.' },
];

let k = 0, b = 0;
const fig = svg('svg', { class: 'pg-svg', viewBox: '0 0 680 330', role: 'img', 'aria-label': 'A 3-5-3 network' });
const sample = h('select', { 'aria-label': 'Sample in the batch' }, [0, 1, 2, 3].map((i) => h('option', { value: i }, `Sample ${i + 1}`)));
const back = h('button', { class: 'btn btn-small', type: 'button' }, 'Back');
const fwd = h('button', { class: 'btn btn-small btn-primary', type: 'button' }, 'Step');
const label = h('span', { class: 'pg-step-label' });
const say = h('p', { 'aria-live': 'polite' });
const table = h('div', { class: 'table-scroll' });
root.append(h('div', { class: 'pg-steps' }, back, fwd, h('label', {}, ' ', sample), label), fig, h('div', { class: 'pg-out' }, say, table), flag(false));

function edges(W, x0, x1, nIn, nOut, cls, signed) {
  const max = Math.max(...W.flat().map(Math.abs)) || 1;
  for (let j = 0; j < nOut; j++) for (let i = 0; i < nIn; i++) {
    const w = W[j][i];
    svg('line', { x1: x0 + 22, y1: Y(nIn, i), x2: x1 - 22, y2: Y(nOut, j),
      style: `stroke:${cls === 'bwd' ? 'var(--grad)' : (signed && w < 0 ? 'var(--grad)' : 'var(--forward)')};stroke-width:${0.4 + 4 * Math.abs(w) / max};opacity:${cls === 'dim' ? 0.18 : 0.75}` }, fig);
  }
}

function node(x, y, val, cls, ring) {
  svg('circle', { cx: x, cy: y, r: 20, class: cls ? `node-box ${cls}` : 'node-box' }, fig);
  if (ring) svg('circle', { cx: x, cy: y, r: 25, style: 'fill:none;stroke:var(--ok);stroke-width:2' }, fig);
  if (val !== null) text(fig, x, y + 4, f(val), cls === 'bwd' ? 'val-g' : 'val-f', { 'text-anchor': 'middle', style: 'font-size:9.5px' });
}

function draw() {
  fig.replaceChildren();
  const fwdStage = k <= 3;
  edges(T.W1, X[0], X[1], 3, 5, k === 7 ? 'bwd' : (k >= 1 && k <= 3 ? 'fwd' : 'dim'), true);
  edges(T.W2, X[1], X[2], 5, 3, k === 5 ? 'bwd' : (k >= 2 && k <= 3 ? 'fwd' : 'dim'), true);
  if (k === 7) { fig.replaceChildren(); edges(T.W2, X[1], X[2], 5, 3, 'dim', true); edges(T.gW1, X[0], X[1], 3, 5, 'bwd', false); }
  if (k === 5) { fig.replaceChildren(); edges(T.W1, X[0], X[1], 3, 5, 'dim', true); edges(T.gW2, X[1], X[2], 5, 3, 'bwd', false); }
  T.x[b].forEach((v, i) => node(X[0], Y(3, i), v, 'fwd'));
  for (let j = 0; j < 5; j++) {
    if (k >= 6) node(X[1], Y(5, j), T.delta1[b][j], 'bwd');
    else node(X[1], Y(5, j), k >= 1 ? T.a1[b][j] : null, k >= 1 ? 'fwd' : '');
  }
  for (let j = 0; j < 3; j++) {
    if (k >= 4) node(X[2], Y(3, j), T.delta2[b][j], 'bwd', j === T.y[b]);
    else node(X[2], Y(3, j), k >= 2 ? T.p[b][j] : null, k >= 2 ? 'fwd' : '', k >= 2 && j === T.y[b]);
  }
  text(fig, X[0], 22, 'input x', 'svg-label', { 'text-anchor': 'middle' });
  text(fig, X[1], 22, k >= 6 ? 'hidden δ¹' : 'hidden a¹ = tanh(z¹)', 'svg-label', { 'text-anchor': 'middle' });
  text(fig, X[2], 22, k >= 4 ? 'output δ²' : 'output p = softmax(z²)', 'svg-label', { 'text-anchor': 'middle' });
  if (k === 3) text(fig, 640, 160, `loss ${fmt(T.loss, 4)}`, 'svg-strong', { 'text-anchor': 'end' });

  label.textContent = `${fwdStage ? 'Forward' : 'Backward'}: ${stages[k].name} (${k + 1} of ${stages.length})`;
  say.textContent = stages[k].tell(b);
  const mat = (name, M, rowName) => h('table', {}, h('tr', {}, h('th', {}, name), ...M[0].map((_, i) => h('th', {}, `col ${i}`))),
    ...M.map((row, j) => h('tr', {}, h('td', {}, `${rowName} ${j}`), ...row.map((v) => h('td', {}, f(v))))));
  table.replaceChildren(
    k === 5 ? mat('∂L/∂W²', T.gW2, 'row') : k === 7 ? mat('∂L/∂W¹', T.gW1, 'row')
      : k === 1 ? mat('z¹ (whole batch)', T.z1, 'sample') : k === 2 ? mat('p (whole batch)', T.p, 'sample')
        : k === 4 ? mat('δ² (whole batch)', T.delta2, 'sample') : k === 6 ? mat('δ¹ (whole batch)', T.delta1, 'sample') : '');
  back.disabled = k === 0; fwd.disabled = k === stages.length - 1;
}
fwd.addEventListener('click', () => { k = Math.min(k + 1, stages.length - 1); draw(); });
back.addEventListener('click', () => { k = Math.max(k - 1, 0); draw(); });
sample.addEventListener('change', () => { b = Number(sample.value); draw(); });
draw();
