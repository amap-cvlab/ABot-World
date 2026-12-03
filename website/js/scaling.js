(() => {
  const section = document.getElementById('scaling');
  if (!section) return;

  const find = (selector) => section.querySelector(selector);
  const bench = find('.scale-workbench');
  const measure = find('#scale-measure');
  const range = find('#scale-samples');
  const graph = find('.scale-graph');
  const series = find('.scale-series');
  const guides = find('.scale-guides');
  const cursor = find('.scale-cursor');
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  // Read the printed precision from the same tables available without script.
  const measures = Array.from(section.querySelectorAll('.scale-tables table'), table => ({
    label: table.caption.textContent,
    insight: table.dataset.insight,
    rows: Array.from(table.tBodies[0].rows, row => Array.from(row.cells, cell => cell.textContent))
  }));
  const sizes = measures[0].rows.map(row => row[0]);
  const last = sizes.length - 1;
  const ticks = sizes.map((size, i) => {
    const tick = document.createElement('span');
    tick.style.left = (i / last) * 100 + '%';
    tick.textContent = size;
    find('.scale-ticks').append(tick);
    return tick;
  });
  measures.forEach(({ label }, index) => measure.add(new Option(label, String(index))));
  range.max = String(last);
  range.value = String(last);

  function svg(tag, attrs, parent) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    parent.append(node);
    return node;
  }

  const clip = svg('clipPath', { id: 'scale-reveal' }, svg('defs', {}, graph));
  const windowRect = svg('rect', { x: -10, y: -10 }, clip);
  series.setAttribute('clip-path', 'url(#scale-reveal)');
  let width, height, markers = [], reveal;
  const x = i => 7.5 + (width - 15) * i / last; // Align to the native slider thumb centers.
  const y = value => height - 12 - (height - 24) * Number(value) / 100;

  function draw() {
    width = graph.clientWidth;
    height = graph.clientHeight;
    if (!width || !height) return;
    graph.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
    windowRect.setAttribute('width', width + 20);
    windowRect.setAttribute('height', height + 20);
    guides.replaceChildren();
    [0, 25, 50, 75, 100].forEach(value => svg('line', {x1:x(0), x2:x(last), y1:y(value), y2:y(value)}, guides));
    const rows = measures[measure.selectedIndex].rows;
    series.replaceChildren();
    markers = ['iris', 'halo'].map((model, m) => {
      const g = svg('g', {class: 'scale-trace-' + model}, series);
      const points = rows.map((row, i) => [x(i), y(row[m + 1])]);
      svg('polyline', {class:'scale-line', points:points.map(p => p.join(',')).join(' ')}, g);
      return points.map(([cx, cy]) => m
        ? svg('circle', {class:'scale-point', cx, cy, r:3.7}, g)
        : svg('rect', {class:'scale-point', x:cx - 3.3, y:cy - 3.3, width:6.6, height:6.6}, g));
    });
    read();
  }

  function read() {
    const i = range.valueAsNumber;
    const [size, iris, halo] = measures[measure.selectedIndex].rows[i];
    find('#scale-current').textContent = size;
    find('#scale-iris').textContent = iris;
    find('#scale-halo').textContent = halo;
    range.setAttribute('aria-valuetext', size + ' training samples. Iris ' + iris + ', Halo ' + halo + '.');
    cursor.setAttribute('x1', x(i));
    cursor.setAttribute('x2', x(i));
    cursor.setAttribute('y1', y(100));
    cursor.setAttribute('y2', y(0));
    ticks.forEach((tick, n) => tick.classList.toggle('is-selected', n === i));
    markers.forEach(group => group.forEach((point, n) => point.classList.toggle('is-selected', n === i)));
  }

  function sweep(seconds) {
    if (reveal) reveal();
    if (reduced.matches) return;
    if (window.gsap) {
      const tween = window.gsap.fromTo(windowRect, {scaleX: 0, svgOrigin: '0 0'}, {
        scaleX: 1, duration: seconds, ease: 'power2.out'
      });
      reveal = () => { tween.progress(1).kill(); };
    } else if (windowRect.animate) {
      const animation = windowRect.animate([{transform:'scaleX(0)'}, {transform:'scaleX(1)'}],
        {duration:seconds * 1000, easing:'cubic-bezier(.2,.65,.3,1)'});
      reveal = () => animation.cancel();
    }
  }

  function changeMeasure() {
    find('.scale-insight').textContent = measures[measure.selectedIndex].insight;
    draw();
  }
  bench.hidden = false;
  changeMeasure();
  find('.scale-data').open = false;
  measure.addEventListener('change', () => { changeMeasure(); sweep(.38); });
  range.addEventListener('input', read);
  function selectAtPointer(event) {
    const px = event.clientX - graph.getBoundingClientRect().left;
    range.value = String(Math.max(0, Math.min(last, Math.round((px - x(0)) * last / (x(last) - x(0))))));
    read();
  }
  graph.addEventListener('click', selectAtPointer);
  find('.scale-ticks').addEventListener('click', selectAtPointer);
  new ResizeObserver(draw).observe(graph);
  const observer = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) { sweep(.85); observer.disconnect(); }
  }, {threshold:.35});
  observer.observe(graph);
  reduced.addEventListener('change', () => { if (reduced.matches && reveal) reveal(); });
})();
