// Overview stat cards: fetch measured results and animate the counters.
(function () {
  function animate(el, target, decimals, suffix) {
    if (!el) return;
    var start = null;
    function step(ts) {
      if (!start) start = ts;
      var p = Math.min((ts - start) / 900, 1);
      var v = target * (1 - Math.pow(1 - p, 3));
      el.textContent = v.toFixed(decimals) + (suffix || '');
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }
  fetch('/api/results').then(function (r) { return r.json(); }).then(function (d) {
    if (d.best) {
      animate(document.getElementById('stat-accuracy'), d.best.accuracy * 100, 1, '%');
      animate(document.getElementById('stat-f1'), d.best.macro_f1, 3, '');
      document.getElementById('stat-backbone').textContent =
        d.best.backbone + ' · ' + d.best.variant;
    }
    var total = 0;
    Object.values(d.class_counts || {}).forEach(function (c) { total += c.total; });
    animate(document.getElementById('stat-images'), total, 0, '');
    animate(document.getElementById('stat-models'), (d.comparison || []).length || 7, 0, '');
  }).catch(function () { /* cards keep their placeholders */ });
})();
