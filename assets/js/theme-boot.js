// The theme before the first paint: ?theme=, the stored choice, or the system's. A classic script in the <head>,
// so that the page never flashes in the wrong theme (common.js holds the toggle).
(function () {
  var d = document.documentElement, t = null;
  try {
    t = new URLSearchParams(location.search).get('theme');
    if (t !== 'light' && t !== 'dark') t = localStorage.getItem('ariadne-theme');
  } catch (e) {}
  if (t !== 'light' && t !== 'dark') t = window.matchMedia && matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  d.dataset.theme = t;
  d.style.colorScheme = t;
})();
