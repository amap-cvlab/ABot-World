(() => {
  const menu = document.querySelector('.menu-button');
  const header = menu.closest('header');
  const setMenu = (open) => {
    if (menu.getAttribute('aria-expanded') === String(open)) return;
    menu.setAttribute('aria-expanded', String(open));
    menu.textContent = open ? 'Close' : 'Menu';
  };
  menu.hidden = false;
  menu.addEventListener('click', () => setMenu(menu.getAttribute('aria-expanded') !== 'true'));
  document.addEventListener('click', (event) => {
    if (!header.contains(event.target) || event.target.closest('a')) setMenu(false);
  });
  header.addEventListener('focusout', (event) => {
    if (!header.contains(event.relatedTarget)) setMenu(false);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
      setMenu(false);
      menu.focus();
    }
  });

  // Perspective rows of points follow the orbit in the wordmark. No animation loop.
  const canvas = document.querySelector('.trajectory');
  const ctx = canvas.getContext('2d');
  function drawTrajectory() {
    const { clientWidth: width, clientHeight: height } = canvas;
    const density = Math.min(devicePixelRatio, 2);
    canvas.width = width * density;
    canvas.height = height * density;
    ctx.scale(density, density);
    const steps = Math.ceil(width / 5);
    const narrow = width <= 930;
    const rows = narrow ? 25 : 46;
    const gradient = ctx.createLinearGradient(0, 0, width, 0);
    gradient.addColorStop(0, '#3fabe6');
    gradient.addColorStop(.32, '#7ebfdc');
    gradient.addColorStop(.65, '#0788db');
    gradient.addColorStop(1, '#ffffff');
    ctx.fillStyle = gradient;
    for (let j = 0; j <= rows; j++) {
      const z = j / rows;
      ctx.beginPath();
      // Continue beyond the viewport so the lateral offset never exposes an edge.
      for (let i = -6; i <= steps + 6; i++) {
        const x = i / steps;
        const rise = (x - .28) ** 2 * (1.28 - .75 * z);
        const fold = .09 * Math.sin(8 * x + z * 3.6) + .12 * z;
        const y = narrow ? .91 + (fold - rise) * .44 : .853 + fold - rise;
        const px = x * width + Math.sin(5 * x + z * 2) * z * 28;
        const py = y * height;
        const radius = .48 + .8 * z;
        ctx.moveTo(px + radius, py);
        ctx.arc(px, py, radius, 0, Math.PI * 2);
      }
      ctx.globalAlpha = .14 + z * .44;
      ctx.fill();
    }
  }
  if (ctx) new ResizeObserver(drawTrajectory).observe(canvas);

  const films = document.querySelectorAll('video');
  films.forEach((film) => {
    film.addEventListener('play', () => {
      films.forEach((other) => {
        if (other !== film && !other.paused) other.pause();
      });
    });
  });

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

  const research = document.getElementById('research-projects');
  const controls = document.querySelector('.research-controls');
  const [previous, next] = controls.querySelectorAll('button');
  research.classList.add('is-scrollable');
  controls.hidden = false;
  function updateArrows() {
    previous.disabled = research.scrollLeft <= 1;
    next.disabled = research.scrollLeft >= research.scrollWidth - research.clientWidth - 1;
  }
  function moveResearch(direction) {
    const [first, second] = research.children;
    research.scrollBy({
      left: direction * (second.offsetLeft - first.offsetLeft),
      behavior: reduced.matches ? 'instant' : 'smooth'
    });
  }
  previous.addEventListener('click', () => moveResearch(-1));
  next.addEventListener('click', () => moveResearch(1));
  research.addEventListener('scroll', updateArrows, { passive: true });
  new ResizeObserver(updateArrows).observe(research);

  // Essential interaction stays independent of the optional animation library.
  if (reduced.matches) return;
  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = src;
      script.async = true;
      script.onload = resolve;
      script.onerror = reject;
      document.head.appendChild(script);
    });
  }
  loadScript('https://cdn.jsdelivr.net/npm/gsap@3.13.0/dist/gsap.min.js')
    .then(() => loadScript('https://cdn.jsdelivr.net/npm/gsap@3.13.0/dist/ScrollTrigger.min.js'))
    .then(() => {
      if (!window.gsap || !window.ScrollTrigger) return;
      gsap.registerPlugin(ScrollTrigger);
      const media = gsap.matchMedia();
      media.add('(prefers-reduced-motion: no-preference) and (min-width: 931px) and (min-height: 560px)', () => {
        ScrollTrigger.create({
          trigger: '.capability-heading',
          start: 'top 10%',
          endTrigger: '.feature-grid',
          end: () => 'bottom ' + (innerHeight * .1 + document.querySelector('.capability-heading').offsetHeight),
          pin: true,
          pinSpacing: false,
          invalidateOnRefresh: true
        });
      });
      media.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.fromTo('.footer-inner > p span', { opacity: .1 }, {
          opacity: 1, ease: 'none', stagger: .18,
          scrollTrigger: { trigger: '.footer-inner > p', start: 'top bottom', end: 'top 74%', scrub: true }
        });
        // Opening the score tables moves the footer without resizing the viewport.
        const layout = new ResizeObserver(() => ScrollTrigger.refresh());
        layout.observe(document.querySelector('main'));
        return () => layout.disconnect();
      });
    })
    .catch(() => {});
})();
