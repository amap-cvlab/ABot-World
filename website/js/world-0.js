(() => {
  const recording = document.querySelector('.long-run video');
  const start = recording.parentElement.querySelector('.hls-start');
  const timeline = document.querySelector('.timeline');
  const chapters = [...timeline.querySelectorAll('button')];
  const status = document.getElementById(recording.dataset.hlsStatus);
  let pendingTime = null;

  function markChapter(time) {
    for (const [index, button] of chapters.entries()) {
      const next = chapters[index + 1];
      if (time >= Number(button.dataset.time) && (!next || time < Number(next.dataset.time))) {
        if (!button.hasAttribute('aria-current')) {
          timeline.querySelector('[aria-current]')?.removeAttribute('aria-current');
          button.setAttribute('aria-current', 'time');
        }
        break;
      }
    }
  }

  // The HLS player attaches its source on the first user action.
  function seek() {
    if (pendingTime === null || recording.readyState === 0) return;
    recording.currentTime = pendingTime;
    pendingTime = null;
  }
  recording.addEventListener('loadedmetadata', seek);
  recording.addEventListener('timeupdate', () => {
    if (pendingTime === null) markChapter(recording.currentTime);
  });
  chapters.forEach((button) => {
    button.addEventListener('click', () => {
      pendingTime = Number(button.dataset.time);
      markChapter(pendingTime);
      if (!start.hidden) start.click();
      else if (recording.paused) recording.play().catch(() => recording.controls = true);
      seek();
    });
  });
  const showTimeline = () => {
    timeline.hidden = !status.hidden || (start.hidden && !recording.controls);
  };
  const observer = new MutationObserver(showTimeline);
  observer.observe(start, { attributes: true, attributeFilter: ['hidden'] });
  observer.observe(status, { attributes: true, attributeFilter: ['hidden'] });
  showTimeline();

  // Native details and the original video links remain usable without dialog support.
  const viewer = document.getElementById('world-viewer');
  if (!viewer.showModal) return;
  const screen = viewer.querySelector('.viewer-screen');
  const fallback = viewer.querySelector('.original-clip');
  const cards = [...document.querySelectorAll('.world-card')];
  const [previous, next] = viewer.querySelectorAll('.viewer-header > button');
  let current = 0;

  function releaseVideo() {
    const video = screen.querySelector('video');
    if (video) {
      video.pause();
      cards[current].append(video);
    }
  }
  function showCase(index) {
    releaseVideo();
    current = (index + cards.length) % cards.length;
    const card = cards[current];
    const video = card.querySelector('video');
    const title = card.querySelector('.world-caption').firstChild.textContent;
    viewer.querySelector('h3').textContent = title;
    video.setAttribute('aria-label', title);
    fallback.href = video.querySelector('source').src;
    fallback.hidden = true;
    screen.append(video);
    if (!viewer.open) viewer.showModal();
    if (video.ended) video.currentTime = 0;
    video.play().catch((error) => {
      if (error.name !== 'AbortError' && screen.contains(video)) fallback.hidden = false;
    });
  }

  cards.forEach((card, index) => {
    const summary = card.querySelector('summary');
    summary.setAttribute('aria-haspopup', 'dialog');
    summary.addEventListener('click', (event) => {
      event.preventDefault();
      showCase(index);
    });
  });
  previous.addEventListener('click', () => showCase(current - 1));
  next.addEventListener('click', () => showCase(current + 1));
  viewer.addEventListener('keydown', (event) => {
    if (event.target.tagName === 'VIDEO') return;
    if (event.key === 'ArrowLeft') showCase(current - 1);
    if (event.key === 'ArrowRight') showCase(current + 1);
  });
  viewer.addEventListener('click', (event) => {
    if (event.target === viewer) viewer.close();
  });
  viewer.addEventListener('close', releaseVideo);
})();
