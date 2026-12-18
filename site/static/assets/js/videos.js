// DeepManim video gallery: search and package filter over the cards in the page.
// Every card is already in the HTML; this only shows and hides them.
(function () {
  var section = document.querySelector('[data-videos]');
  if (!section) return;
  var cards = Array.prototype.slice.call(section.querySelectorAll('.film-card'));
  var q = document.querySelector('[data-vfilter="q"]');
  var seg = document.querySelector('.seg[data-vfilter="package"]');
  var result = section.querySelector('[data-result]');
  var empty = section.querySelector('[data-empty]');
  var params = new URLSearchParams(location.search);
  var state = { q: params.get('q') || '', pkg: params.get('package') || '' };

  function apply() {
    var words = state.q.toLowerCase().split(/\s+/).filter(Boolean);
    var shown = 0;
    cards.forEach(function (c) {
      var ok = (!state.pkg || c.dataset.package === state.pkg) &&
        words.every(function (w) { return c.dataset.text.indexOf(w) !== -1; });
      c.hidden = !ok;
      if (ok) shown++;
    });
    if (result) result.textContent = shown + (shown === 1 ? ' video' : ' videos');
    if (empty) empty.hidden = shown !== 0;
    if (seg) seg.querySelectorAll('button').forEach(function (b) {
      b.setAttribute('aria-pressed', b.dataset.value === state.pkg ? 'true' : 'false');
    });
    var p = new URLSearchParams();
    if (state.q) p.set('q', state.q);
    if (state.pkg) p.set('package', state.pkg);
    var s = p.toString();
    history.replaceState(null, '', location.pathname + (s ? '?' + s : ''));
  }
  if (q) { q.value = state.q; q.addEventListener('input', function () { state.q = q.value.trim(); apply(); }); }
  if (seg) seg.addEventListener('click', function (e) {
    var b = e.target.closest('button');
    if (!b) return;
    state.pkg = b.dataset.value;
    apply();
  });
  apply();
})();
