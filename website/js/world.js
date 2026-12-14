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

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const gallery = document.querySelector('.gallery-grid');
  const controls = document.querySelector('.gallery-controls');
  const [previous, next] = controls.querySelectorAll('button');
  gallery.classList.add('is-scrollable');
  controls.hidden = false;
  function updateArrows() {
    previous.disabled = gallery.scrollLeft <= 1;
    next.disabled = gallery.scrollLeft >= gallery.scrollWidth - gallery.clientWidth - 1;
  }
  function moveGallery(direction) {
    const [first, second] = gallery.children;
    gallery.scrollBy({
      left: direction * (second.offsetLeft - first.offsetLeft),
      behavior: reduced.matches ? 'instant' : 'smooth'
    });
  }
  previous.addEventListener('click', () => moveGallery(-1));
  next.addEventListener('click', () => moveGallery(1));
  gallery.addEventListener('scroll', updateArrows, { passive: true });
  new ResizeObserver(updateArrows).observe(gallery);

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
        gsap.fromTo('.closing span', { opacity: .1 }, {
          opacity: 1, ease: 'none', stagger: .18,
          scrollTrigger: { trigger: '.closing', start: 'top bottom', end: 'top 74%', scrub: true }
        });
        // Expandable sections can move the footer without resizing the viewport.
        const layout = new ResizeObserver(() => ScrollTrigger.refresh());
        layout.observe(document.querySelector('main'));
        return () => layout.disconnect();
      });
    })
    .catch(() => {});
})();
