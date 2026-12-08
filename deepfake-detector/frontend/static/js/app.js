(() => {
  const input = document.getElementById('image-input');
  const drop = document.getElementById('dropzone');
  const preview = document.getElementById('preview');
  const errBox = document.getElementById('upload-error');
  const progress = document.getElementById('analysis-progress');
  const submitBtn = document.getElementById('submit-btn');
  const form = document.getElementById('upload-form');

  const ALLOWED_EXT = /\.(jpe?g|png|webp)$/i;
  const MAX_BYTES = 7 * 1024 * 1024;

  const showError = (msg) => {
    if (!errBox) return;
    if (msg) {
      errBox.textContent = msg;
      errBox.hidden = false;
    } else {
      errBox.textContent = '';
      errBox.hidden = true;
    }
  };

  if (input && drop && preview) {
    const img = document.getElementById('preview-image');
    const name = document.getElementById('file-name');
    const meta = document.getElementById('file-meta');
    let objectUrl = null;

    const clearPreview = () => {
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }
      input.value = '';
      preview.hidden = true;
      img.removeAttribute('src');
    };

    const showFile = (file) => {
      showError('');
      if (!file) return;
      if (!ALLOWED_EXT.test(file.name)) {
        clearPreview();
        showError('Unsupported file format. Please choose a JPG, JPEG, PNG, or WEBP image.');
        return;
      }
      if (file.size > MAX_BYTES) {
        clearPreview();
        showError('Image exceeds the 7 MB maximum upload limit (7,340,032 bytes).');
        return;
      }
      if (file.size === 0) {
        clearPreview();
        showError('The selected file is empty.');
        return;
      }
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = URL.createObjectURL(file);
      img.src = objectUrl;
      name.textContent = file.name;
      meta.textContent = `${(file.size / 1024).toFixed(1)} KB`;
      preview.hidden = false;
    };

    input.addEventListener('change', () => showFile(input.files[0]));

    ['dragenter', 'dragover'].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.add('dragging');
      })
    );
    ['dragleave', 'drop'].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.remove('dragging');
      })
    );

    drop.addEventListener('drop', (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) {
        const dt = new DataTransfer();
        dt.items.add(f);
        input.files = dt.files;
        showFile(f);
      }
    });

    document.getElementById('clear-file')?.addEventListener('click', () => {
      clearPreview();
      showError('');
    });

    form?.addEventListener('submit', (e) => {
      if (!input.files || !input.files[0]) {
        e.preventDefault();
        showError('Choose an image first.');
        return;
      }
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = 'Analysing…';
      }
      if (progress) progress.hidden = false;
    });

    window.addEventListener('pageshow', () => {
      if (progress) progress.hidden = true;
      if (submitBtn && !submitBtn.hasAttribute('data-model-offline')) {
        // Restore button label if user navigated back
        if (submitBtn.textContent === 'Analysing…') {
          submitBtn.disabled = false;
          submitBtn.textContent = 'Run analysis →';
        }
      }
    });
  }

  // Lightbox for Grad-CAM and original images on result page
  const lightbox = document.getElementById('lightbox');
  const lbImg = document.getElementById('lightbox-img');
  const lbCap = document.getElementById('lightbox-caption');
  const lbClose = document.getElementById('lightbox-close');

  if (lightbox && lbImg && lbCap) {
    document.querySelectorAll('.visual-grid img').forEach((el) => {
      el.addEventListener('click', () => {
        lbImg.src = el.src;
        lbImg.alt = el.alt;
        lbCap.textContent = el.parentElement?.querySelector('b')?.textContent || el.alt;
        lightbox.hidden = false;
      });
    });

    const closeLightbox = () => {
      lightbox.hidden = true;
      lbImg.removeAttribute('src');
    };

    lbClose?.addEventListener('click', closeLightbox);
    lightbox.addEventListener('click', (e) => {
      if (e.target === lightbox) closeLightbox();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !lightbox.hidden) closeLightbox();
    });
  }
})();
