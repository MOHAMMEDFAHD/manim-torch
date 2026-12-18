// L.03 lab: a 2x2 matrix moves the whole plane; its columns are where i-hat and j-hat land.
import * as M from './math.mjs';
import { svg, text, h, loadLab, flag } from './ui.mjs';
import { matrixControls, planeBase, arrow, P, f, SIZE } from './plane.mjs';

const { root, data } = loadLab();
const fig = svg('svg', { class: 'pg-svg', role: 'img', 'aria-label': 'The plane before and after the matrix' });
const out = h('div', { class: 'pg-out' });
const flagBox = h('div');
const ctl = matrixControls(data.cases, draw, 'Column picture');
root.append(ctl.box, fig, out, flagBox);

function draw(A) {
  planeBase(fig);
  for (let k = -6; k <= 6; k++) {
    const a = P(M.matVec(A, [k, -6])), b = P(M.matVec(A, [k, 6]));
    const c = P(M.matVec(A, [-6, k])), d = P(M.matVec(A, [6, k]));
    svg('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: 'plane-tgrid' }, fig);
    svg('line', { x1: c[0], y1: c[1], x2: d[0], y2: d[1], class: 'plane-tgrid' }, fig);
  }
  const sq = [[0, 0], [1, 0], [1, 1], [0, 1]].map((v) => P(M.matVec(A, v)).join(',')).join(' ');
  svg('polygon', { points: sq, class: 'unit-sq' }, fig);
  const x = [1, 1];
  const Ax = M.matVec(A, x);
  arrow(fig, [0, 0], [A[0][0], A[1][0]], 'vec-i', 'A î');
  arrow(fig, [0, 0], [A[0][1], A[1][1]], 'vec-j', 'A ĵ');
  arrow(fig, [0, 0], Ax, 'vec-x', 'A x');
  text(fig, 10, SIZE - 12, 'Blue: first column. Orange: second column. Plain arrow: x = (1, 1). Shaded: image of the unit square.', 'svg-label');
  const det = M.det2(A);
  const preset = ctl.isPreset(A);
  out.replaceChildren(
    h('p', { class: 'formula' }, `A x = 1 × (${f(A[0][0])}, ${f(A[1][0])}) + 1 × (${f(A[0][1])}, ${f(A[1][1])}) = (${f(Ax[0])}, ${f(Ax[1])})`),
    h('p', { class: 'formula' }, `det A = ${f(A[0][0])}×${f(A[1][1])} − ${f(A[0][1])}×${f(A[1][0])} = ${f(det)}`),
    h('p', {}, Math.abs(det) < 1e-12
      ? 'The determinant is 0: the plane collapses onto a line (or a point), so A has no inverse.'
      : det < 0 ? `The shaded area is ${f(Math.abs(det))} times the unit square, and the plane is flipped (negative determinant).`
        : `The shaded area is ${f(det)} times the unit square.`),
    h('p', { class: 'formula' }, `A = torch.tensor([[${A[0].map(f).join(', ')}], [${A[1].map(f).join(', ')}]])`));
  flagBox.replaceChildren(flag(!preset));
}
draw(ctl.read());
