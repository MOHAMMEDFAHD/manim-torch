// Pure functions used by the labs. tests/labs.test.mjs checks each one against
// values recorded from real PyTorch (fixtures/*.json) before the site is built.

// ---- T.04: contiguous strides, permutation and addresses
export function contiguousStrides(shape) {
  const s = new Array(shape.length);
  let acc = 1;
  for (let k = shape.length - 1; k >= 0; k--) { s[k] = acc; acc *= shape[k]; }
  return s;
}

export function permuteView(shape, perm) {
  const base = contiguousStrides(shape);
  return { shape: perm.map((p) => shape[p]), stride: perm.map((p) => base[p]), offset: 0 };
}

export function isContiguous(shape, stride) {
  const c = contiguousStrides(shape);
  return shape.every((n, k) => n === 1 || c[k] === stride[k]);
}

export function address(index, stride, offset = 0) {
  return index.reduce((a, i, k) => a + i * stride[k], offset);
}

export function allIndices(shape) {
  const out = [];
  const rec = (k, idx) => {
    if (k === shape.length) { out.push(idx.slice()); return; }
    for (let i = 0; i < shape[k]; i++) { idx[k] = i; rec(k + 1, idx); }
  };
  rec(0, []);
  return out;
}

export function addressesRowMajor(view) {
  return allIndices(view.shape).map((idx) => address(idx, view.stride, view.offset));
}

export function permutations(n) {
  const res = [];
  const rec = (arr, rest) => {
    if (!rest.length) { res.push(arr); return; }
    rest.forEach((r, i) => rec([...arr, r], [...rest.slice(0, i), ...rest.slice(i + 1)]));
  };
  rec([], [...Array(n).keys()]);
  return res;
}

// ---- T.08: broadcasting
export function broadcastShapes(a, b) {
  const n = Math.max(a.length, b.length);
  const pa = Array(n - a.length).fill(1).concat(a);
  const pb = Array(n - b.length).fill(1).concat(b);
  const result = [];
  const axes = [];
  for (let k = 0; k < n; k++) {
    const x = pa[k], y = pb[k];
    if (x === y) { result.push(x); axes.push({ a: x, b: y, out: x, rule: 'equal' }); }
    else if (x === 1) { result.push(y); axes.push({ a: x, b: y, out: y, rule: 'a stretches' }); }
    else if (y === 1) { result.push(x); axes.push({ a: x, b: y, out: x, rule: 'b stretches' }); }
    else { axes.push({ a: x, b: y, out: null, rule: 'mismatch' }); return { ok: false, padded: [pa, pb], axes, conflictAxis: k - n }; }
  }
  return { ok: true, result, padded: [pa, pb], axes };
}

export function expandedStrides(shape, outShape) {
  const base = contiguousStrides(shape);
  const lead = outShape.length - shape.length;
  return outShape.map((n, k) => {
    if (k < lead) return 0;
    const j = k - lead;
    return shape[j] === 1 && n !== 1 ? 0 : (shape[j] === 1 ? base[j] : base[j]);
  });
}

// ---- L.03 / L.13: 2x2 maps
export function matVec(A, x) {
  return [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]];
}

export function det2(A) {
  return A[0][0] * A[1][1] - A[0][1] * A[1][0];
}

export function trace2(A) {
  return A[0][0] + A[1][1];
}

// Eigenvalues of a 2x2 matrix in closed form; eigenvectors when they are real.
export function eig2(A) {
  const t = trace2(A), d = det2(A);
  const disc = (t * t) / 4 - d;
  const scale = Math.max(1, Math.abs(t), Math.abs(d));
  if (disc < -1e-12 * scale) {
    const im = Math.sqrt(-disc);
    return { real: false, values: [{ re: t / 2, im }, { re: t / 2, im: -im }], vectors: [] };
  }
  const r = Math.sqrt(Math.max(disc, 0));
  const l1 = t / 2 + r, l2 = t / 2 - r;
  const vecFor = (l) => {
    const a = A[0][0] - l, b = A[0][1], c = A[1][0], dd = A[1][1] - l;
    let v = Math.abs(b) + Math.abs(a) > Math.abs(c) + Math.abs(dd) ? [-b, a] : [-dd, c];
    if (Math.abs(v[0]) + Math.abs(v[1]) < 1e-12) v = [1, 0]; // A - lI = 0: every vector works
    const n = Math.hypot(v[0], v[1]);
    return [v[0] / n, v[1] / n];
  };
  const repeated = r < 1e-9 * scale;
  const v1 = vecFor(l1);
  const vectors = [v1];
  if (!repeated) vectors.push(vecFor(l2));
  else {
    const M = [[A[0][0] - l1, A[0][1]], [A[1][0], A[1][1] - l1]];
    const zero = M.flat().every((m) => Math.abs(m) < 1e-12);
    if (zero) vectors.push([-v1[1], v1[0]]); // scalar matrix: a whole plane of eigenvectors
  }
  return { real: true, repeated, values: [{ re: l1, im: 0 }, { re: l2, im: 0 }], vectors };
}

export function fmt(x, digits = 4) {
  if (!Number.isFinite(x)) return String(x);
  if (Math.abs(x) < 0.5 * 10 ** -digits) return '0';
  return Number(x.toFixed(digits)).toString();
}
