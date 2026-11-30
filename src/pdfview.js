// In-page PDF viewer (pdf.js): every page rendered to a canvas on demand, page jump, zoom, download.
// pdf.html?doc=<id from src/docs.js>&page=<n>
import { DOCS } from './docs.js';

const q = new URLSearchParams(location.search), doc = DOCS[q.get('doc')] || DOCS.notes;
const $ = id => document.getElementById(id);
const main = $('pv'), pageIn = $('pv-page');
document.title = `${doc.title} · MLR 570 Course Guide`;
$('pv-title').textContent = doc.title;
$('pv-back').href = doc.back[0]; $('pv-back').title = doc.back[1];
$('pv-dl').href = doc.file; $('pv-dl').setAttribute('download', doc.file.split('/').pop());
document.querySelector(`.top-nav a[data-k="${q.get('doc') === 'notes' || !q.get('doc') ? 'notes' : 'exams'}"]`)?.classList.add('on');

let pdf = null, zoom = 1, pages = [], ratio = 1.414, io = null;
const DPR = () => Math.min(2.5, window.devicePixelRatio || 1);
const baseW = () => Math.min(main.clientWidth - 24, 900);   // "fit" width in CSS px

function layout() {
  const w = Math.round(baseW() * zoom);
  for (const p of pages) {
    p.el.style.width = w + 'px'; p.el.style.height = Math.round(w * p.ratio) + 'px';
    if (p.w !== w) { p.w = w; p.done = false; if (p.visible) render(p); }
  }
  $('pv-z').textContent = Math.round(zoom * 100) + '%';
}

async function render(p) {
  if (p.done || p.busy) return;
  p.busy = true;
  const page = await pdf.getPage(p.n), v0 = page.getViewport({ scale: 1 });
  p.ratio = v0.height / v0.width; p.el.style.height = Math.round(p.w * p.ratio) + 'px';
  const scale = (p.w / v0.width) * DPR(), vp = page.getViewport({ scale });
  const c = document.createElement('canvas'); c.width = Math.round(vp.width); c.height = Math.round(vp.height);
  await page.render({ canvasContext: c.getContext('2d'), viewport: vp }).promise;
  p.el.querySelector('canvas')?.remove(); p.el.appendChild(c);
  p.done = true; p.busy = false;
  if (p.w !== Math.round(baseW() * zoom)) { p.done = false; render(p); }
}

function current() {
  const mid = window.innerHeight * 0.4;
  let best = 1;
  for (const p of pages) { const r = p.el.getBoundingClientRect(); if (r.top <= mid) best = p.n; else break; }
  return best;
}
function go(n, smooth = false) {
  const p = pages[Math.max(1, Math.min(pages.length, n)) - 1]; if (!p) return;
  window.scrollTo({ top: p.el.getBoundingClientRect().top + window.scrollY - 110, behavior: smooth ? 'smooth' : 'auto' });
}

async function main_() {
  if (!window.pdfjsLib) { main.innerHTML = `<div class="pv-msg">The viewer could not load. <a href="${doc.file}">Open the PDF directly</a>.</div>`; return; }
  pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@3.11.174/build/pdf.worker.min.js';
  try { pdf = await pdfjsLib.getDocument(doc.file).promise; } catch (e) { main.innerHTML = `<div class="pv-msg">Could not open the PDF (${e.message}). <a href="${doc.file}">Open it directly</a>.</div>`; return; }
  const first = await pdf.getPage(1), v = first.getViewport({ scale: 1 }); ratio = v.height / v.width;
  main.innerHTML = '';
  $('pv-n').textContent = pdf.numPages; pageIn.max = pdf.numPages;
  io = new IntersectionObserver(es => { for (const e of es) { const p = pages[+e.target.dataset.n - 1]; p.visible = e.isIntersecting; if (e.isIntersecting) render(p); } }, { rootMargin: '900px 0px' });
  for (let n = 1; n <= pdf.numPages; n++) {
    const el = document.createElement('div'); el.className = 'pv-p'; el.dataset.n = n; el.id = 'page-' + n;
    el.innerHTML = `<span class="pv-num">${n}</span>`;
    main.appendChild(el); pages.push({ n, el, ratio, w: 0, done: false, busy: false, visible: false }); io.observe(el);
  }
  layout();
  const start = +(q.get('page') || (location.hash.match(/page=(\d+)/) || [])[1] || 1);
  if (start > 1) requestAnimationFrame(() => go(start));
  window.__pdf = { pages: pdf.numPages, rendered: () => pages.filter(p => p.done).length, go };
}

let st = 0;
window.addEventListener('scroll', () => { cancelAnimationFrame(st); st = requestAnimationFrame(() => { if (document.activeElement !== pageIn) pageIn.value = current(); }); }, { passive: true });
pageIn.addEventListener('change', () => go(+pageIn.value, true));
pageIn.addEventListener('keydown', e => { if (e.key === 'Enter') { go(+pageIn.value, true); pageIn.blur(); } });
const setZoom = z => { const n = current(); zoom = Math.max(0.5, Math.min(3, z)); layout(); go(n); };
$('pv-in').onclick = () => setZoom(zoom * 1.25);
$('pv-out').onclick = () => setZoom(zoom / 1.25);
$('pv-fit').onclick = () => setZoom(1);
let rt = 0; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(layout, 150); });
main_();
