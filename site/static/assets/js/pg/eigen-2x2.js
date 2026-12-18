// L.13 lab: the directions a 2x2 matrix only stretches.
import * as M from './math.mjs';
import { svg, text, h, loadLab, flag } from './ui.mjs';
import { matrixControls, planeBase, arrow, P, f, SIZE } from './plane.mjs';

const { root, data } = loadLab();
const fig = svg('svg', { class: 'pg-svg', role: 'img', 'aria-label': 'Unit vectors, their images and the eigen-directions' });
const out = h('div', { class: 'pg-out' });
const flagBox = h('div');
const ctl = matrixControls(data.cases, draw, 'Symmetric');
root.append(ctl.box, fig, out, flagBox);

function draw(A) {
  planeBase(fig);
  const e = M.eig2(A);
  for (const v of e.vectors) {
    const a = P([-6 * v[0], -6 * v[1]]), b = P([6 * v[0], 6 * v[1]]);
    svg('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: 'eig-line' }, fig);
  }
  for (let k = 0; k < 16; k++) {
    const t = (k / 16) * 2 * Math.PI, u = [Math.cos(t), Math.sin(t)], Au = M.matVec(A, u);
    const p0 = P(u), p1 = P(Au);
    svg('line', { x1: p0[0], y1: p0[1], x2: p1[0], y2: p1[1], class: 'plane-tgrid' }, fig);
    svg('circle', { cx: p0[0], cy: p0[1], r: 2.5, style: 'fill:var(--muted)' }, fig);
    svg('circle', { cx: p1[0], cy: p1[1], r: 3, style: 'fill:var(--forward)' }, fig);
  }
  e.vectors.forEach((v, i) => {
    const lam = e.vectors.length === 2 && !e.repeated ? e.values[i].re : e.values[0].re;
    arrow(fig, [0, 0], [lam * v[0], lam * v[1]], 'eig-vec', `λ = ${f(lam)}`);
  });
  text(fig, 10, SIZE - 12, 'Grey dots: unit vectors. Blue dots: where A sends them. Green: eigen-directions.', 'svg-label');
  const t = M.trace2(A), d = M.det2(A);
  const vals = e.values.map((v) => (v.im ? `${f(v.re)} ${v.im > 0 ? '+' : '−'} ${f(Math.abs(v.im))}i` : f(v.re)));
  const kids = [
    h('p', { class: 'formula' }, `λ² − (trace A) λ + det A = λ² − ${f(t)} λ + ${f(d)} = 0`),
    h('p', { class: 'formula' }, `λ₁ = ${vals[0]},   λ₂ = ${vals[1]}`)];
  if (!e.real) kids.push(h('p', {}, 'The eigenvalues are complex: no real direction stays on its own line. Every vector is turned, as in a rotation.'));
  else if (e.repeated && e.vectors.length === 1) kids.push(h('p', {}, 'The eigenvalue is repeated but there is only one eigen-direction. The matrix is defective: it cannot be diagonalized.'));
  else if (e.repeated) kids.push(h('p', {}, 'A is a multiple of the identity: every direction is an eigen-direction.'));
  else kids.push(h('p', {}, 'Vectors on the green lines stay on them and are only scaled by λ. Every other vector changes direction.'));
  kids.push(h('p', { class: 'formula' }, 'torch.linalg.eig(A)   # always returns complex tensors for a general matrix'));
  out.replaceChildren(...kids);
  flagBox.replaceChildren(flag(!ctl.isPreset(A)));
}
draw(ctl.read());
