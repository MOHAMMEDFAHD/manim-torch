// Client-side filtering of the 196-concept catalogue. Reads ?domain=T from the address.
const $ = (id) => document.getElementById(id);
const fields = { text: $('f-text'), domain: $('f-domain'), status: $('f-status'), difficulty: $('f-difficulty'), priority: $('f-priority') };
const rows = [...document.querySelectorAll('.cat-table tbody tr')];
const groups = [...document.querySelectorAll('[data-domain-group]')];

const params = new URLSearchParams(location.search);
for (const k of Object.keys(fields)) {
  const v = params.get(k === 'text' ? 'q' : k);
  if (v) fields[k].value = v;
}

function apply() {
  const q = fields.text.value.trim().toLowerCase();
  let shown = 0;
  for (const tr of rows) {
    const ok = (!q || tr.dataset.text.includes(q))
      && (!fields.domain.value || tr.dataset.domain === fields.domain.value)
      && (!fields.status.value || tr.dataset.status === fields.status.value)
      && (!fields.difficulty.value || tr.dataset.difficulty === fields.difficulty.value)
      && (!fields.priority.value || tr.dataset.priority === fields.priority.value);
    tr.hidden = !ok;
    if (ok) shown++;
  }
  for (const g of groups) {
    const n = g.querySelectorAll('tbody tr:not([hidden])').length;
    g.hidden = n === 0;
    g.querySelector('[data-count]').textContent = `${n} concept${n === 1 ? '' : 's'}`;
  }
  $('f-result').textContent = `Showing ${shown} of ${rows.length} concepts`;
  $('f-empty').hidden = shown !== 0;
  const p = new URLSearchParams();
  if (fields.text.value.trim()) p.set('q', fields.text.value.trim());
  for (const k of ['domain', 'status', 'difficulty', 'priority']) if (fields[k].value) p.set(k, fields[k].value);
  const qs = p.toString();
  history.replaceState(null, '', qs ? `?${qs}` : location.pathname);
}

for (const el of Object.values(fields)) el.addEventListener('input', apply);
apply();
