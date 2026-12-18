// DeepManim film gallery: search, filters, sorting and paging over the cards in the page.
// Every card is already in the HTML (works without JavaScript and for search engines);
// this script only shows, hides and orders them. It scales to thousands of cards.
(function () {
  var PAGE = 24;
  document.querySelectorAll('[data-gallery]').forEach(function (section) {
    var grid = section.querySelector('[data-grid]');
    var cards = Array.prototype.slice.call(grid.children);
    var tools = section.previousElementSibling && section.previousElementSibling.classList.contains('gallery-tools')
      ? section.previousElementSibling : document;
    var lockTrack = section.dataset.trackLock || '';
    var result = section.querySelector('[data-result]');
    var empty = section.querySelector('[data-empty]');
    var more = section.querySelector('[data-more]');
    var reset = section.querySelector('[data-reset]');
    var q = tools.querySelector('[data-filter="q"]');
    var domain = tools.querySelector('[data-filter="domain"]');
    var level = tools.querySelector('[data-filter="difficulty"]');
    var sort = tools.querySelector('[data-filter="sort"]');
    var segs = {};
    tools.querySelectorAll('.seg[data-filter]').forEach(function (s) { segs[s.dataset.filter] = s; });

    var state = { q: '', track: lockTrack, status: section.dataset.defaultStatus || '', domain: '', difficulty: '', sort: 'order', shown: PAGE };
    var defaults = { q: '', track: lockTrack, status: state.status, domain: '', difficulty: '', sort: 'order' };

    // Read the address: ?q=einsum&track=dl&status=released&domain=L&difficulty=Beginner&sort=title
    var params = new URLSearchParams(location.search);
    ['q', 'status', 'domain', 'difficulty', 'sort'].forEach(function (k) { if (params.has(k)) state[k] = params.get(k); });
    if (!lockTrack && params.has('track')) state.track = params.get('track');
    if (params.has('status') && state.status === 'all') state.status = '';

    function setSeg(name, value) {
      var s = segs[name];
      if (!s) return;
      s.querySelectorAll('button').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.value === value ? 'true' : 'false'); });
    }
    function syncControls() {
      if (q) q.value = state.q;
      if (domain) domain.value = state.domain;
      if (level) level.value = state.difficulty;
      if (sort) sort.value = state.sort;
      setSeg('track', state.track);
      setSeg('status', state.status);
      // only offer the domains of the chosen gallery
      if (domain) Array.prototype.forEach.call(domain.options, function (o) {
        if (!o.value) return;
        var inTrack = !state.track || cards.some(function (c) { return c.dataset.domain === o.value && c.dataset.track === state.track; });
        o.hidden = !inTrack;
      });
    }
    function matches(c) {
      var d = c.dataset;
      if (state.track && d.track !== state.track) return false;
      if (state.status === 'released' && d.status !== 'released') return false;
      if (state.status === 'upcoming' && d.status === 'released') return false;
      if (state.domain && d.domain !== state.domain) return false;
      if (state.difficulty && d.difficulty !== state.difficulty) return false;
      if (state.q) {
        var words = state.q.toLowerCase().split(/\s+/).filter(Boolean);
        for (var i = 0; i < words.length; i++) if (d.text.indexOf(words[i]) === -1) return false;
      }
      return true;
    }
    function compare(a, b) {
      if (state.sort === 'title') return a.dataset.title.localeCompare(b.dataset.title);
      if (state.sort === 'films') {
        var fa = a.dataset.status === 'released' ? 0 : 1, fb = b.dataset.status === 'released' ? 0 : 1;
        if (fa !== fb) return fa - fb;
      }
      return a.dataset.order - b.dataset.order;
    }
    function writeAddress() {
      var p = new URLSearchParams();
      if (state.q) p.set('q', state.q);
      if (!lockTrack && state.track) p.set('track', state.track);
      if (state.status !== defaults.status) p.set('status', state.status || 'all');
      if (state.domain) p.set('domain', state.domain);
      if (state.difficulty) p.set('difficulty', state.difficulty);
      if (state.sort !== 'order') p.set('sort', state.sort);
      var qs = p.toString();
      history.replaceState(null, '', (qs ? '?' + qs : location.pathname) + location.hash);
    }
    function render() {
      var hits = cards.filter(matches).sort(compare);
      var frag = document.createDocumentFragment();
      cards.forEach(function (c) { c.hidden = true; });
      hits.forEach(function (c, i) { c.hidden = i >= state.shown; frag.appendChild(c); });
      grid.appendChild(frag);
      var films = hits.filter(function (c) { return c.dataset.status === 'released'; }).length;
      result.textContent = hits.length === 0 ? 'Nothing found'
        : 'Showing ' + Math.min(hits.length, state.shown) + ' of ' + hits.length + (hits.length === 1 ? ' item' : ' items')
          + (state.status === 'released' ? '' : ' · ' + films + (films === 1 ? ' film' : ' films'));
      empty.hidden = hits.length !== 0;
      more.hidden = hits.length <= state.shown;
      more.textContent = 'Show ' + Math.min(PAGE, hits.length - state.shown) + ' more';
      var dirty = ['q', 'track', 'status', 'domain', 'difficulty', 'sort'].some(function (k) { return state[k] !== defaults[k]; });
      reset.hidden = !dirty;
      syncControls();
      writeAddress();
    }
    function update(k, v) { state[k] = v; state.shown = PAGE; render(); }

    if (q) q.addEventListener('input', function () { update('q', q.value.trim()); });
    if (domain) domain.addEventListener('change', function () { update('domain', domain.value); });
    if (level) level.addEventListener('change', function () { update('difficulty', level.value); });
    if (sort) sort.addEventListener('change', function () { update('sort', sort.value); });
    Object.keys(segs).forEach(function (name) {
      segs[name].addEventListener('click', function (e) {
        var b = e.target.closest('button');
        if (!b) return;
        if (name === 'track') state.domain = '';
        update(name, b.dataset.value);
      });
    });
    more.addEventListener('click', function () { state.shown += PAGE; render(); });
    reset.addEventListener('click', function () { Object.keys(defaults).forEach(function (k) { state[k] = defaults[k]; }); state.shown = PAGE; render(); });

    // Domain cards on gallery pages filter the gallery below them
    document.querySelectorAll('[data-domain-link]').forEach(function (a) {
      a.addEventListener('click', function () { state.status = ''; update('domain', a.dataset.domainLink); });
    });
    render();
  });
})();
