// Final Map: renders map/canvas.json (JSON Canvas 1.0, exported from the Obsidian canvas by
// final-map/export_web.py) the way Obsidian draws it: groups, cards (markdown + KaTeX), diagrams, curved
// coloured edges with labels. Pan with drag, zoom with wheel / pinch, "Present" steps through the
// card chain that starts at metadata.startNode.

const COLORS = { 1: '#fb464c', 2: '#e9973f', 3: '#e0de71', 4: '#44cf6e', 5: '#53dfdd', 6: '#a882ff' };
const EDGE_GREY = '#7d8396';
const TOP = 62;                       // height kept clear for the toolbar when framing
const $ = s => document.querySelector(s);
const vp = $('#viewport'), world = $('#world');
const view = { x: 0, y: 0, s: 1 };
const errors = [];
let nodes = [], byId = new Map(), edges = [], groups = [], cards = [], files = [];
let order = [], idx = -1, svg, labelLayer;

const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/* ---------------- markdown + math (the subset the cards use) ---------------- */
function tex(src, display) {
  try {
    return katex.renderToString(src, { displayMode: display, throwOnError: true, strict: 'ignore', output: 'html' });
  } catch (e) {
    errors.push({ src, msg: e.message });
    return `<span class="k-err">${esc(src)}</span>`;
  }
}
function inline(s) {
  const math = [];
  s = s.replace(/\$([^$]+?)\$/g, (_, m) => `\u0000${math.push(m) - 1}\u0000`);
  s = esc(s)
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\s][^*]*?)\*(?!\*)/g, '$1<em>$2</em>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => tex(math[+i], false));
}
function markdown(src) {
  const out = []; let list = null, para = [];
  const flushPara = () => { if (para.length) { out.push(`<p>${para.map(inline).join('<br>')}</p>`); para = []; } };
  const flushList = () => { if (list) { out.push(`<${list.tag}>${list.items.map(i => `<li>${inline(i)}</li>`).join('')}</${list.tag}>`); list = null; } };
  const lines = src.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], t = line.trim();
    if (!t) { flushPara(); flushList(); continue; }
    if (t.startsWith('$$')) {
      flushPara(); flushList();
      let body = t.slice(2);
      if (body.endsWith('$$') && body.length >= 2) body = body.slice(0, -2);
      else { // multi-line block
        const acc = [body];
        while (++i < lines.length && !lines[i].trim().endsWith('$$')) acc.push(lines[i]);
        if (i < lines.length) acc.push(lines[i].trim().slice(0, -2));
        body = acc.join('\n');
      }
      out.push(tex(body.trim(), true));
      continue;
    }
    const h = /^(#{1,3})\s+(.*)$/.exec(t);
    if (h) { flushPara(); flushList(); out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`); continue; }
    const li = /^-\s+(.*)$/.exec(t), oi = /^\d+\.\s+(.*)$/.exec(t);
    if (li || oi) {
      flushPara();
      const tag = li ? 'ul' : 'ol';
      if (!list || list.tag !== tag) { flushList(); list = { tag, items: [] }; }
      list.items.push((li || oi)[1]);
      continue;
    }
    flushList(); para.push(t);
  }
  flushPara(); flushList();
  return out.join('');
}

/* ---------------- view transform ---------------- */
function apply() {
  world.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.s})`;
  world.classList.toggle('far', view.s < 0.28);
  world.classList.toggle('very-far', view.s < 0.1);
  world.style.setProperty('--zm', Math.max(1, 0.55 / view.s).toFixed(3));   // group labels stay readable zoomed out
  world.style.setProperty('--ew', Math.max(3, 1.6 / view.s).toFixed(1) + 'px');  // edges keep >= 1.6 px on screen
}
function animate(on) {
  world.classList.toggle('anim', on);
  if (on) { clearTimeout(animate.t); animate.t = setTimeout(() => world.classList.remove('anim'), 600); }
}
function zoomAt(px, py, f) {
  const s = Math.min(3, Math.max(0.025, view.s * f));
  const wx = (px - view.x) / view.s, wy = (py - view.y) / view.s;
  view.s = s; view.x = px - wx * s; view.y = py - wy * s; apply();
}
const narrow = () => vp.clientWidth < 700;
const headerBottom = () => Math.max(TOP, Math.ceil(document.querySelector('.map-top').getBoundingClientRect().bottom) + 6);
function fitBox(b, { pad = 40, max = 1.3, anim = true, bottom = 0 } = {}) {
  if (narrow()) pad = Math.min(pad, 10);
  const top = headerBottom(), W = vp.clientWidth, H = vp.clientHeight - top - bottom;
  const sw = (W - 2 * pad) / b.w, sh = (H - 2 * pad) / b.h;
  // phones: fill the width and start at the top rather than shrinking a tall card to nothing
  const s = Math.min(max, narrow() ? sw : Math.min(sw, sh));
  view.s = s; view.x = (W - b.w * s) / 2 - b.x * s;
  view.y = top + (b.h * s <= H - 2 * pad ? (H - b.h * s) / 2 : pad) - b.y * s;
  animate(anim); apply();
}
const bbox = list => {
  const x = Math.min(...list.map(n => n.x)), y = Math.min(...list.map(n => n.y));
  return { x, y, w: Math.max(...list.map(n => n.x + n.width)) - x, h: Math.max(...list.map(n => n.y + n.height)) - y };
};
const figsOf = c => files.filter(f => f.x < c.x + c.width && f.x + f.width > c.x && f.y >= c.y + c.height - 2 && f.y <= c.y + c.height + 80);

/* ---------------- build ---------------- */
function contains(g, n) {
  const cx = n.x + n.width / 2, cy = n.y + n.height / 2;
  return n !== g && cx > g.x && cx < g.x + g.width && cy > g.y && cy < g.y + g.height;
}
function build(data) {
  nodes = data.nodes; edges = data.edges;
  nodes.forEach(n => byId.set(n.id, n));
  groups = nodes.filter(n => n.type === 'group');
  cards = nodes.filter(n => n.type === 'text');
  files = nodes.filter(n => n.type === 'file');
  for (const g of groups) g.chapter = /^Chapter/.test(g.label || '');
  // innermost section group for every card / file (used to grow rows)
  for (const n of [...cards, ...files]) n.sec = groups.filter(g => !g.chapter && contains(g, n))[0] || null;

  for (const g of groups) {
    const el = document.createElement('div');
    el.className = 'cv-group' + (g.chapter ? ' chapter' : '');
    const c = COLORS[g.color];
    if (c) { el.style.borderColor = c + '99'; el.style.background = c + '0f'; }
    if (g.label) {
      const lab = document.createElement('div');
      lab.className = 'cv-glabel'; lab.textContent = g.label;
      if (c) { lab.style.background = c + '33'; lab.style.color = '#fff'; }
      el.appendChild(lab);
    }
    g.el = el; world.appendChild(el);
  }
  svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.id = 'edges'; world.appendChild(svg);
  for (const n of cards) {
    const el = document.createElement('div');
    el.className = 'cv-card'; el.dataset.id = n.id;
    if (n.color) el.dataset.color = n.color;
    el.innerHTML = `<div class="cv-body">${markdown(n.text)}</div>`;
    n.el = el; world.appendChild(el);
  }
  for (const n of files) {
    const el = document.createElement('div');
    el.className = 'cv-file'; el.dataset.id = n.id;
    el.innerHTML = `<img src="${n.file}" alt="" loading="lazy" decoding="async" draggable="false">`;
    n.el = el; world.appendChild(el);
  }
  labelLayer = document.createElement('div'); world.appendChild(labelLayer);

  // presentation order: follow the uncoloured "next" edges from the start node
  const next = id => edges.find(e => e.fromNode === id && !e.color);
  let cur = data.metadata && data.metadata.startNode;
  const seen = new Set();
  while (cur && !seen.has(cur) && byId.has(cur)) { seen.add(cur); order.push(cur); const e = next(cur); cur = e && e.toNode; }
}
function place() {
  for (const n of nodes) Object.assign(n.el.style, { left: n.x + 'px', top: n.y + 'px', width: n.width + 'px', height: n.height + 'px' });
  for (const g of groups) {         // keep group labels readable when zoomed out
    const lab = g.el.firstChild; if (lab) lab.style.transform = '';
  }
  drawEdges();
}

/* grow cards whose text renders taller than in Obsidian, push their diagrams and the rows below */
function relayout() {
  let changed = 0;
  const pads = new Map(groups.filter(g => !g.chapter).map(g => {
    const inside = [...cards, ...files].filter(n => n.sec === g);
    return [g, inside.length ? g.y + g.height - Math.max(...inside.map(n => n.y + n.height)) : 0];
  }));
  for (const c of cards) {
    const need = c.el.firstChild.offsetHeight + 6;
    if (need <= c.height) continue;
    const d = need - c.height, oldBottom = c.y + c.height;
    for (const f of files) if (f.x < c.x + c.width && f.x + f.width > c.x && f.y >= oldBottom - 2 && f.sec === c.sec) f.y += d;
    c.height = need; changed++;
  }
  if (!changed) return 0;
  for (const g of groups.filter(g => !g.chapter).sort((a, b) => a.y - b.y)) {
    const inside = [...cards, ...files].filter(n => n.sec === g);
    if (!inside.length) continue;
    const want = Math.max(...inside.map(n => n.y + n.height)) + pads.get(g);
    const d = want - (g.y + g.height);
    if (d <= 0) continue;
    const oldBottom = g.y + g.height;
    for (const n of nodes) if (n !== g && n.sec !== g && n.y >= oldBottom - 1) n.y += d;
    g.height += d;
    for (const ch of groups) if (ch.chapter && ch.y < oldBottom && ch.y + ch.height >= oldBottom - 1) ch.height += d;
  }
  return changed;
}

/* ---------------- edges (Obsidian-style cubic curves) ---------------- */
const SIDES = ['top', 'right', 'bottom', 'left'];
const NORM = { left: [-1, 0], right: [1, 0], top: [0, -1], bottom: [0, 1] };
function anchor(n, side) {
  switch (side) {
    case 'left': return [n.x, n.y + n.height / 2];
    case 'right': return [n.x + n.width, n.y + n.height / 2];
    case 'top': return [n.x + n.width / 2, n.y];
    default: return [n.x + n.width / 2, n.y + n.height];
  }
}
function sides(a, b, e) {
  if (e.fromSide && e.toSide) return [e.fromSide, e.toSide];
  let best = null;
  for (const s1 of SIDES) for (const s2 of SIDES) {
    const p = anchor(a, s1), q = anchor(b, s2), d = Math.hypot(p[0] - q[0], p[1] - q[1]);
    if (!best || d < best[0]) best = [d, s1, s2];
  }
  return [e.fromSide || best[1], e.toSide || best[2]];
}
function drawEdges() {
  const all = nodes;
  const minX = Math.min(...all.map(n => n.x)) - 400, minY = Math.min(...all.map(n => n.y)) - 400;
  const maxX = Math.max(...all.map(n => n.x + n.width)) + 400, maxY = Math.max(...all.map(n => n.y + n.height)) + 400;
  Object.assign(svg.style, { left: minX + 'px', top: minY + 'px' });
  svg.setAttribute('width', maxX - minX); svg.setAttribute('height', maxY - minY);
  svg.setAttribute('viewBox', `${minX} ${minY} ${maxX - minX} ${maxY - minY}`);
  let paths = '', labels = '';
  for (const e of edges) {
    const a = byId.get(e.fromNode), b = byId.get(e.toNode);
    if (!a || !b) continue;
    const [s1, s2] = sides(a, b, e);
    const p = anchor(a, s1), q = anchor(b, s2), n1 = NORM[s1], n2 = NORM[s2];
    const dist = Math.hypot(q[0] - p[0], q[1] - p[1]);
    const k = Math.min(Math.max(dist * 0.4, 50), 320);
    const c1 = [p[0] + n1[0] * k, p[1] + n1[1] * k], c2 = [q[0] + n2[0] * k, q[1] + n2[1] * k];
    const col = COLORS[e.color] || EDGE_GREY;
    paths += `<path d="M${p} C${c1} ${c2} ${q}" stroke="${col}"/>`;
    if (e.toEnd !== 'none') {                 // arrowhead pointing into the target side
      const L = 18, W = 9, dx = -n2[0], dy = -n2[1];
      const bx = q[0] - dx * L, by = q[1] - dy * L;
      paths += `<path d="M${q} L${bx - dy * W},${by + dx * W} L${bx + dy * W},${by - dx * W} Z" style="fill:${col}" stroke="${col}"/>`;
    }
    if (e.label) {
      const t = 0.5, u = 1 - t;
      const x = u * u * u * p[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t * t * t * q[0];
      const y = u * u * u * p[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t * t * t * q[1];
      labels += `<div class="cv-elabel" style="left:${x}px;top:${y}px;color:${col}"><span>${esc(e.label)}</span></div>`;
    }
  }
  svg.innerHTML = paths;
  labelLayer.innerHTML = labels;
}

/* ---------------- focus + presentation ---------------- */
function focusNode(n, opts) {
  document.querySelectorAll('.cv-card.focus').forEach(el => el.classList.remove('focus'));
  if (n.type === 'text') n.el.classList.add('focus');
  fitBox(bbox(n.type === 'text' ? [n, ...figsOf(n)] : [n]), opts);
}
function present(i) {
  idx = Math.max(0, Math.min(order.length - 1, i));
  $('#present-bar').hidden = false; $('#hint').hidden = true;
  $('#p-count').textContent = `${idx + 1} / ${order.length}`;
  const n = byId.get(order[idx]);
  focusNode(n, { pad: 24, max: 1.6, bottom: 64 });
  showReader(n);
}
// On a phone the canvas text is far too small at card width, so presenting opens the card full width at normal size.
function showReader(n) {
  const r = $('#reader');
  if (!narrow()) { r.hidden = true; return; }
  const figs = n.type === 'text' ? figsOf(n) : [n];
  r.innerHTML = (n.type === 'text'
      ? `<div class="cv-card"${n.color ? ` data-color="${n.color}"` : ''}>${n.el.innerHTML}</div>` : '')
    + figs.map(f => `<div class="cv-file"><img src="${f.file}" alt=""></div>`).join('');
  r.style.top = headerBottom() + 'px'; r.hidden = false; r.scrollTop = 0;
}
function stopPresent() {
  idx = -1; $('#present-bar').hidden = true; $('#reader').hidden = true;
  document.querySelectorAll('.cv-card.focus').forEach(el => el.classList.remove('focus'));
}

/* ---------------- input ---------------- */
function bindInput() {
  const pts = new Map(); let start = null, moved = 0, pinch = null;
  vp.addEventListener('pointerdown', e => {
    vp.setPointerCapture(e.pointerId);
    pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (pts.size === 1) { start = [e.clientX, e.clientY, view.x, view.y]; moved = 0; }
    if (pts.size === 2) {
      const [a, b] = [...pts.values()];
      pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), s: view.s, mx: (a[0] + b[0]) / 2, my: (a[1] + b[1]) / 2, x: view.x, y: view.y };
    }
    world.classList.remove('anim');
  });
  vp.addEventListener('pointermove', e => {
    if (!pts.has(e.pointerId)) return;
    pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (pts.size === 2 && pinch) {
      const [a, b] = [...pts.values()];
      const d = Math.hypot(a[0] - b[0], a[1] - b[1]), mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
      const s = Math.min(3, Math.max(0.025, pinch.s * d / pinch.d));
      const wx = (pinch.mx - pinch.x) / pinch.s, wy = (pinch.my - pinch.y) / pinch.s;
      view.s = s; view.x = mx - wx * s; view.y = my - wy * s; apply(); moved = 99;
    } else if (pts.size === 1 && start) {
      const dx = e.clientX - start[0], dy = e.clientY - start[1];
      moved = Math.max(moved, Math.hypot(dx, dy));
      if (moved > 4) { vp.classList.add('dragging'); view.x = start[2] + dx; view.y = start[3] + dy; apply(); }
    }
  });
  const up = e => {
    if (!pts.has(e.pointerId)) return;
    pts.delete(e.pointerId);
    if (pts.size < 2) pinch = null;
    if (pts.size === 1) { const [p] = [...pts.values()]; start = [p[0], p[1], view.x, view.y]; }
    if (pts.size === 0) {
      vp.classList.remove('dragging');
      if (moved <= 4 && e.type === 'pointerup') {
        const hit = document.elementFromPoint(e.clientX, e.clientY);
        const el = hit && hit.closest('.cv-card, .cv-file');
        if (el) {
          const n = byId.get(el.dataset.id);
          if (idx >= 0 && order.includes(n.id)) present(order.indexOf(n.id)); else focusNode(n);
        }
      }
      start = null;
    }
  };
  vp.addEventListener('pointerup', up); vp.addEventListener('pointercancel', up);
  vp.addEventListener('wheel', e => {
    e.preventDefault(); world.classList.remove('anim');
    const mouseWheel = e.deltaMode === 1 || (e.deltaX === 0 && Math.abs(e.deltaY) >= 40 && Number.isInteger(e.deltaY));
    if (e.ctrlKey || e.metaKey) zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * 0.01));
    else if (mouseWheel) zoomAt(e.clientX, e.clientY, Math.exp(-Math.sign(e.deltaY) * 0.18));
    else { view.x -= e.deltaX; view.y -= e.deltaY; apply(); }
  }, { passive: false });
  window.addEventListener('keydown', e => {
    if (e.target.closest && e.target.closest('input, textarea')) return;
    const k = e.key;
    if (idx >= 0) {
      if (k === 'ArrowRight' || k === 'PageDown' || k === ' ') { e.preventDefault(); present(idx + 1); return; }
      if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); present(idx - 1); return; }
      if (k === 'Escape') { stopPresent(); return; }
    }
    if (k === 'Escape') toggleMenu(false);
    const c = [vp.clientWidth / 2, vp.clientHeight / 2];
    if (k === '+' || k === '=') zoomAt(...c, 1.25);
    else if (k === '-' || k === '_') zoomAt(...c, 0.8);
    else if (k === 'f' || k === 'F') fitBox(bbox(nodes), { max: 1 });
    else if (k.startsWith('Arrow')) {
      const step = 160, d = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[k];
      e.preventDefault(); view.x += d[0]; view.y += d[1]; animate(true); apply();
    }
  });
  window.addEventListener('resize', () => apply());

  const c = () => [vp.clientWidth / 2, vp.clientHeight / 2];
  $('#b-in').onclick = () => { animate(true); zoomAt(...c(), 1.35); };
  $('#b-out').onclick = () => { animate(true); zoomAt(...c(), 1 / 1.35); };
  $('#b-fit').onclick = () => fitBox(bbox(nodes), { max: 1 });
  $('#b-present').onclick = () => { toggleMenu(false); idx >= 0 ? stopPresent() : present(0); };
  $('#p-prev').onclick = () => present(idx - 1);
  $('#p-next').onclick = () => present(idx + 1);
  $('#p-exit').onclick = stopPresent;
  $('#b-sections').onclick = () => toggleMenu();
}

/* ---------------- sections menu + #sec= links ---------------- */
function sectionFrame(g) {
  const inside = cards.filter(n => n.sec === g).sort((a, b) => a.x - b.x);
  const first = inside.slice(0, vp.clientWidth < 700 ? 1 : 2);
  return bbox([...first, ...first.flatMap(figsOf)]);
}
function jumpToSection(id) {
  const g = groups.find(g => !g.chapter && (g.label || '').startsWith(id + ' '));
  if (!g) return false;
  stopPresent(); fitBox(sectionFrame(g), { max: 1.2 });
  history.replaceState(null, '', '#sec=' + id);
  return true;
}
function buildMenu() {
  const menu = $('#sections'); let html = '';
  for (const ch of groups.filter(g => g.chapter).sort((a, b) => a.y - b.y)) {
    html += `<div class="mm-ch">${esc(ch.label.replace(/^Chapter\s*/, 'Ch. '))}</div>`;
    for (const g of groups.filter(g => !g.chapter && contains(ch, g)).sort((a, b) => a.y - b.y)) {
      const [id, ...rest] = g.label.split(' ');
      html += `<button data-sec="${esc(id)}"><b>${esc(id)}</b>${esc(rest.join(' '))}</button>`;
    }
  }
  menu.innerHTML = html;
  menu.addEventListener('click', e => {
    const b = e.target.closest('button[data-sec]'); if (!b) return;
    toggleMenu(false); jumpToSection(b.dataset.sec);
  });
}
function toggleMenu(open) {
  const m = $('#sections'); const show = open === undefined ? m.hidden : open;
  m.hidden = !show; $('#b-sections').setAttribute('aria-expanded', String(show));
}

/* ---------------- boot ---------------- */
async function boot() {
  for (let i = 0; !window.katex && i < 200; i++) await new Promise(r => setTimeout(r, 25));
  const data = await fetch('map/canvas.json').then(r => r.json());
  build(data);
  place();
  if (document.fonts && document.fonts.ready) await document.fonts.ready;
  if (relayout()) place();
  buildMenu(); bindInput();
  $('#loading').remove();
  const m = /sec=([\d.]+)/.exec(location.hash);
  if (!(m && jumpToSection(m[1]))) {
    const start = byId.get(order[0]);              // the title card, plus the first card on wide screens
    const frame = vp.clientWidth >= 1100 ? [start, byId.get(order[1])] : [start];
    fitBox(bbox(frame), { max: 1, anim: false });
  }
  const hint = $('#hint'); hint.hidden = false;
  setTimeout(() => { hint.style.opacity = 0; setTimeout(() => (hint.hidden = true), 700); }, 6000);
  if (/^(localhost|127\.0\.0\.1)$/.test(location.hostname)) {
    window.__map = { errors, view, nodes, order, relayout, present, jumpToSection, fitBox, bbox };
  }
}
boot().catch(err => { $('#loading').textContent = 'Could not load the map: ' + err.message; console.error(err); });
