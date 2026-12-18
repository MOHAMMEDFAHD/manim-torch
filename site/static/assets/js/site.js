// DeepManim site behaviour: theme, mobile menu, copy buttons, film previews.
// Storage access is wrapped because it can be unavailable (private mode).
(function () {
  var root = document.documentElement;

  // Theme: dark is the brand default, light is saved when chosen.
  var themeBtn = document.querySelector('.theme-toggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var next = root.dataset.theme === 'light' ? 'dark' : 'light';
      root.dataset.theme = next;
      try { localStorage.setItem('dm-theme', next); } catch (e) { /* ignore */ }
    });
  }

  // Mobile menu
  var navBtn = document.querySelector('.nav-toggle');
  var nav = document.getElementById('site-nav');
  if (navBtn && nav) {
    navBtn.addEventListener('click', function () {
      var open = nav.classList.toggle('open');
      navBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
      navBtn.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && nav.classList.contains('open')) { nav.classList.remove('open'); navBtn.setAttribute('aria-expanded', 'false'); navBtn.focus(); }
    });
  }

  // Copy buttons: .copy (encyclopedia), .dm-codeblock__copy (code blocks), [data-copy] (install pills)
  function copyText(btn, text) {
    if (!navigator.clipboard) return;
    var label = btn.textContent;
    navigator.clipboard.writeText(text).then(function () {
      btn.textContent = 'Copied';
      setTimeout(function () { btn.textContent = label; }, 1500);
    }, function () { btn.textContent = 'Select and copy'; });
  }
  document.addEventListener('click', function (e) {
    var b = e.target.closest('[data-copy], .copy, .dm-codeblock__copy');
    if (!b) return;
    if (b.dataset.copy) return copyText(b, b.dataset.copy);
    var box = b.closest('.code, .dm-codeblock');
    var code = box && box.querySelector('code');
    if (code) copyText(b, code.innerText);
  });

  // Film cards: hovering or focusing a card swaps the poster for the animated preview.
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  function setPlaying(cardEl, on) {
    var img = cardEl.querySelector('img[data-gif]');
    if (!img) return;
    if (!img.dataset.poster) img.dataset.poster = img.getAttribute('src');
    img.setAttribute('src', on ? img.dataset.gif : img.dataset.poster);
    cardEl.classList.toggle('playing', on);
  }
  if (!reduce) {
    document.addEventListener('mouseover', function (e) {
      var c = e.target.closest('.film-card');
      if (c && !c.classList.contains('playing')) setPlaying(c, true);
    });
    document.addEventListener('mouseout', function (e) {
      var c = e.target.closest('.film-card');
      if (c && !c.contains(e.relatedTarget)) setPlaying(c, false);
    });
    document.addEventListener('focusin', function (e) { var c = e.target.closest('.film-card'); if (c) setPlaying(c, true); });
    document.addEventListener('focusout', function (e) { var c = e.target.closest('.film-card'); if (c && !c.contains(e.relatedTarget)) setPlaying(c, false); });
  }

  // Players: the poster plays the preview when clicked.
  document.querySelectorAll('.player').forEach(function (p) {
    var btn = p.querySelector('.poster-btn');
    var img = p.querySelector('img[data-gif]');
    if (!btn || !img) return;
    btn.addEventListener('click', function () {
      img.setAttribute('src', img.dataset.gif);
      p.classList.add('is-playing');
    });
  });
})();
