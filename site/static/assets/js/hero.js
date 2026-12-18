// Home page: a 2x3 tensor wired to its 6-cell storage. Transposing re-routes the
// wires; the storage cells never move. Shapes, strides and addresses come from
// PyTorch fixtures embedded in the page.
const fig = document.querySelector('.hero-demo');
if (fig) {
  const cases = JSON.parse(fig.dataset.hero);
  const plain = cases.find((c) => c.perm.join() === '0,1');
  const trans = cases.find((c) => c.perm.join() === '1,0');
  const NS = 'http://www.w3.org/2000/svg';
  const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
  const stage = fig.querySelector('.hero-stage');
  const W = 420, H = 300, cs = 46;
  const s = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'A 2 by 3 tensor and its memory' }, stage);
  const memY = 228, memX = (W - 6 * cs) / 2;
  const wires = el('g', {}, s);
  const grid = el('g', {}, s);
  const mem = el('g', {}, s);
  for (let a = 0; a < 6; a++) {
    el('rect', { x: memX + a * cs, y: memY, width: cs, height: cs, class: 'cell' }, mem);
    const t = el('text', { x: memX + a * cs + cs / 2, y: memY + cs / 2, class: 'cell-text' }, mem); t.textContent = a;
  }
  const memLabel = el('text', { x: memX, y: memY + cs + 20, class: 'svg-label' }, mem);
  memLabel.textContent = 'Memory: 6 numbers in one row, never moved';
  const title = el('text', { x: 20, y: 24, class: 'svg-strong' }, s);
  const sub = el('text', { x: 20, y: 44, class: 'svg-label' }, s);

  let showing = plain;
  function draw(c) {
    grid.replaceChildren(); wires.replaceChildren();
    const [rows, cols] = c.shape;
    const gx = (W - cols * cs) / 2, gy = 66;
    let k = 0;
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const addr = c.addresses[k++];
      el('rect', { x: gx + j * cs, y: gy + i * cs, width: cs, height: cs, class: 'cell on' }, grid);
      const t = el('text', { x: gx + j * cs + cs / 2, y: gy + i * cs + cs / 2, class: 'cell-text' }, grid); t.textContent = addr;
      const x1 = gx + j * cs + cs / 2, y1 = gy + i * cs + cs - 4, x2 = memX + addr * cs + cs / 2, y2 = memY;
      el('path', { d: `M${x1} ${y1} C ${x1} ${(y1 + y2) / 2}, ${x2} ${(y1 + y2) / 2}, ${x2} ${y2}`, class: 'wire' }, wires);
    }
    title.textContent = c === plain ? 'x = torch.arange(6).reshape(2, 3)' : 'x.T';
    sub.textContent = `shape (${c.shape.join(', ')})   stride (${c.stride.join(', ')})`;
  }
  draw(showing);
  const btn = fig.querySelector('.hero-toggle');
  btn.addEventListener('click', () => {
    showing = showing === plain ? trans : plain;
    btn.textContent = showing === plain ? 'Transpose' : 'Undo transpose';
    draw(showing);
  });
}
