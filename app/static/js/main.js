// EyeSense shell behaviour: sidebar collapse (desktop) and drawer (mobile).
(function () {
  var sidebar = document.getElementById('sidebar');
  var scrim = document.getElementById('scrim');
  var collapse = document.getElementById('collapse-btn');
  var menu = document.getElementById('menu-btn');
  if (localStorage.getItem('eyesense-sidebar') === 'collapsed') {
    sidebar.classList.add('collapsed');
  }
  collapse.addEventListener('click', function () {
    sidebar.classList.toggle('collapsed');
    localStorage.setItem('eyesense-sidebar',
      sidebar.classList.contains('collapsed') ? 'collapsed' : 'open');
  });
  menu.addEventListener('click', function () {
    sidebar.classList.add('open');
    scrim.classList.add('show');
  });
  scrim.addEventListener('click', function () {
    sidebar.classList.remove('open');
    scrim.classList.remove('show');
  });
})();
