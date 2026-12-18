// Small DOM and SVG helpers shared by the labs.
const NS = 'http://www.w3.org/2000/svg';

export function svg(tag, attrs = {}, parent) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}

export function text(parent, x, y, str, cls = 'svg-label', extra = {}) {
  const t = svg('text', { x, y, class: cls, ...extra }, parent);
  t.textContent = str;
  return t;
}

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) el.append(k.nodeType ? k : String(k));
  return el;
}

export function loadLab() {
  const root = document.querySelector('.pg');
  const data = JSON.parse(document.getElementById('pg-data').textContent);
  root.replaceChildren();
  return { root, data };
}

export function flag(computed) {
  return h('p', { class: computed ? 'pg-flag' : 'pg-flag verified' },
    computed
      ? 'Computed in your browser; formulas verified against PyTorch on the preset examples.'
      : 'Recorded from PyTorch: this preset matches a PyTorch run exactly.');
}
