// Test view: file upload (picker or drag-and-drop), camera capture, analyse.
(function () {
  var input = document.getElementById('image-input');
  var dropzone = document.getElementById('dropzone');
  var preview = document.getElementById('preview');
  var analyseBtn = document.getElementById('analyse-btn');
  var status = document.getElementById('status');
  var video = document.getElementById('camera');
  var canvas = document.getElementById('canvas');
  var cameraActions = document.getElementById('camera-actions');
  var stream = null;
  var currentFile = null;

  function setFile(file) {
    if (!file) return;
    currentFile = file;
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    analyseBtn.disabled = false;
    status.textContent = '';
  }
  input.addEventListener('change', function () { setFile(input.files[0]); });
  ['dragover', 'dragenter'].forEach(function (ev) {
    dropzone.addEventListener(ev, function (e) { e.preventDefault(); dropzone.classList.add('drag'); });
  });
  ['dragleave', 'drop'].forEach(function (ev) {
    dropzone.addEventListener(ev, function (e) { e.preventDefault(); dropzone.classList.remove('drag'); });
  });
  dropzone.addEventListener('drop', function (e) {
    setFile(e.dataTransfer.files[0]);
  });

  document.getElementById('camera-btn').addEventListener('click', function () {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      status.textContent = 'Camera is not available in this browser.';
      return;
    }
    navigator.mediaDevices.getUserMedia({ video: true }).then(function (s) {
      stream = s;
      video.srcObject = s;
      video.hidden = false;
      cameraActions.hidden = false;
    }).catch(function () {
      status.textContent = 'Camera access was not granted.';
    });
  });
  function stopCamera() {
    if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
    stream = null;
    video.hidden = true;
    cameraActions.hidden = true;
  }
  document.getElementById('camera-stop-btn').addEventListener('click', stopCamera);
  document.getElementById('capture-btn').addEventListener('click', function () {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(function (blob) {
      setFile(new File([blob], 'camera.jpg', { type: 'image/jpeg' }));
      stopCamera();
    }, 'image/jpeg', 0.92);
  });

  analyseBtn.addEventListener('click', function () {
    if (!currentFile) return;
    status.textContent = 'Analysing…';
    analyseBtn.disabled = true;
    var form = new FormData();
    form.append('image', currentFile);
    fetch('/predict', { method: 'POST', body: form })
      .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, d: d }; }); })
      .then(function (res) {
        analyseBtn.disabled = false;
        if (!res.ok) { status.textContent = res.d.error || 'Request failed.'; return; }
        var d = res.d;
        status.textContent = '';
        document.getElementById('result-empty').hidden = true;
        var result = document.getElementById('result');
        result.hidden = false;
        document.getElementById('prediction').textContent = d.predicted_label;
        document.getElementById('confidence').textContent =
          'Confidence ' + (d.confidence * 100).toFixed(1) + '%';
        var bars = document.getElementById('prob-bars');
        bars.innerHTML = '';
        Object.entries(d.probabilities).forEach(function (pair) {
          var row = document.createElement('div');
          row.className = 'bar-row';
          row.innerHTML = '<span></span><div class="bar-track"><div class="bar-fill"></div></div><span></span>';
          row.children[0].textContent = pair[0];
          row.children[2].textContent = (pair[1] * 100).toFixed(1) + '%';
          bars.appendChild(row);
          requestAnimationFrame(function () {
            row.querySelector('.bar-fill').style.width = (pair[1] * 100) + '%';
          });
        });
        document.getElementById('original-img').src = d.original;
        document.getElementById('gradcam-img').src = d.gradcam;
        document.getElementById('taxonomy-note').textContent =
          'Target taxonomy: ' + d.taxonomy.join(', ') +
          '. Probabilities cover the classes the saved model was trained on.';
      })
      .catch(function (err) {
        analyseBtn.disabled = false;
        status.textContent = 'Something went wrong: ' + err.message;
      });
  });
})();
