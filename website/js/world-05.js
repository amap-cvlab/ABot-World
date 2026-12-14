(() => {
  const panels = [...document.querySelectorAll('[data-model]')];
  const pointer = matchMedia('(hover: hover) and (pointer: fine) and (min-width: 931px)');
  function showModel(selected) {
    panels.forEach((panel) => {
      const button = panel.querySelector('.model-toggle');
      const open = panel === selected;
      panel.classList.toggle('is-open', open);
      button.setAttribute('aria-expanded', String(open));
      button.setAttribute('aria-disabled', String(open));
      button.querySelector('.model-symbol').textContent = open ? '−' : '+';
      document.getElementById(button.getAttribute('aria-controls')).hidden = !open;
    });
  }
  showModel(panels[0]);
  panels.forEach((panel) => {
    const button = panel.querySelector('.model-toggle');
    button.addEventListener('click', () => showModel(panel));
    button.addEventListener('pointerenter', (event) => {
      if (pointer.matches && event.pointerType === 'mouse') showModel(panel);
    });
  });

  const viewer = document.getElementById('figure-viewer');
  const preview = document.querySelector('.audio-preview');
  preview.addEventListener('click', (event) => {
    if (!viewer.showModal || event.metaKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    viewer.querySelector('img').src = preview.href;
    viewer.showModal();
    viewer.querySelector('.figure-scroll').scrollTo(0, 0);
  });
  viewer.addEventListener('click', (event) => {
    if (event.target === viewer) viewer.close();
  });

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const examples = document.querySelector('.examples');
  const strip = examples.querySelector('.examples-strip');
  const pause = examples.querySelector('.examples-motion');
  function updateExamples() {
    pause.hidden = reduced.matches;
    examples.classList.toggle('is-moving', !reduced.matches);
    if (reduced.matches) {
      strip.querySelector('[aria-hidden]')?.remove();
    } else {
      const copy = strip.firstElementChild.cloneNode(true);
      copy.setAttribute('aria-hidden', 'true');
      strip.append(copy);
    }
  }
  pause.addEventListener('click', () => {
    const paused = examples.classList.toggle('is-paused');
    pause.setAttribute('aria-label', paused ? 'Resume examples' : 'Pause examples');
  });
  updateExamples();
  reduced.addEventListener('change', updateExamples);
})();
