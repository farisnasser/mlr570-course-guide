// Part 4.1 Decision Trees — interactive visuals: ID3 on the lecture's Play Tennis table (gains computed live), the
// impurity curves (entropy, Gini, Tsallis), the threshold search on the temperature example, and a real CART tree
// grown on noisy 2D data to show overfitting (all numbers recomputed in scripts/check/4_1.py).
import { Chart, COL, FONT } from '../../src/viz/plane.js';
import { Pix, txt, rrect, line } from '../../src/viz/pix.js';
import { el, T, fmt, seg, slider, buttons, readout, legend } from '../../src/viz/ui.js';
import { rng, gauss } from '../../src/viz/stats.js';

const H = (f, h) => { f.stage.style.height = h; };
const MONO = '600 11.5px "JetBrains Mono", monospace';
function split(f, titles) {
  const sp = el('div', 'split'); f.stage.appendChild(sp);
  return titles.map(t => { const d = el('div'); sp.appendChild(d); if (t) d.appendChild(el('div', 'stage-t', t)); return d; });
}
const YES = '#5fe0b0', NO = '#ff7a59';

// ---------------------------------------------------------------------------------------------------------------
// Play Tennis (days 1..14): Outlook, Temp, Humidity, Wind, Tennis?
export const FEATS = ['Outlook', 'Temp', 'Humidity', 'Wind'];
export const TENNIS = [
  ['Sunny', 'Hot', 'High', 'Weak', 'No'], ['Sunny', 'Hot', 'High', 'Strong', 'No'], ['Overcast', 'Hot', 'High', 'Weak', 'Yes'],
  ['Rain', 'Mild', 'High', 'Weak', 'Yes'], ['Rain', 'Cool', 'Normal', 'Weak', 'Yes'], ['Rain', 'Cool', 'Normal', 'Strong', 'No'],
  ['Overcast', 'Cool', 'Normal', 'Strong', 'Yes'], ['Sunny', 'Mild', 'High', 'Weak', 'No'], ['Sunny', 'Cool', 'Normal', 'Weak', 'Yes'],
  ['Rain', 'Mild', 'Normal', 'Weak', 'Yes'], ['Sunny', 'Mild', 'Normal', 'Strong', 'Yes'], ['Overcast', 'Mild', 'High', 'Strong', 'Yes'],
  ['Overcast', 'Hot', 'Normal', 'Weak', 'Yes'], ['Rain', 'Mild', 'High', 'Strong', 'No'],
];
const VALUES = { Outlook: ['Sunny', 'Overcast', 'Rain'], Temp: ['Hot', 'Mild', 'Cool'], Humidity: ['High', 'Normal'], Wind: ['Weak', 'Strong'] };
const lg2 = x => (x > 0 ? Math.log2(x) : 0);
export const Hb = p => -(p * lg2(p) + (1 - p) * lg2(1 - p));
const counts = days => { const y = days.filter(d => TENNIS[d - 1][4] === 'Yes').length; return [y, days.length - y]; };
export const entropyOf = days => { const [y, n] = counts(days); return days.length ? Hb(y / days.length) : 0; };
export function gain(days, feat) {
  const j = FEATS.indexOf(feat), after = VALUES[feat].reduce((s, v) => { const sub = days.filter(d => TENNIS[d - 1][j] === v); return s + sub.length / days.length * entropyOf(sub); }, 0);
  return { before: entropyOf(days), after, gain: entropyOf(days) - after };
}

const id3 = {
  title: 'ID3 on Play Tennis: pick the split, watch the gains',
  mount(f) {
    H(f, 'clamp(340px, 46vw, 420px)');
    const all = Array.from({ length: 14 }, (_, i) => i + 1);
    let root, sel;
    const mk = (days, used, val, parent) => ({ days, used, val, parent, feat: null, kids: [] });
    const reset = () => { root = mk(all, [], null, null); sel = root; };
    reset();
    const P = new Pix(f.stage);
    let boxes = [];
    const leafs = n => (n.kids.length ? n.kids.reduce((s, k) => s + leafs(k), 0) : 1);
    const depth = n => (n.kids.length ? 1 + Math.max(...n.kids.map(depth)) : 0);
    P.render = (g, w, h) => {
      boxes = [];
      const D = Math.max(2, depth(root)), dy = (h - 70) / D, nl = leafs(root);
      const place = (n, x0, x1, lvl) => {
        const x = (x0 + x1) / 2, y = 34 + lvl * dy, [yc, nc] = counts(n.days), pure = !yc || !nc;
        let cx = x0; for (const k of n.kids) { const wk = (x1 - x0) * leafs(k) / leafs(n); const kx = cx + wk / 2, ky = 34 + (lvl + 1) * dy; line(g, x, y + 14, kx, ky - 14, 'rgba(232,236,248,.35)', 1.4); txt(g, k.val, (x + kx) / 2, (y + ky) / 2, { font: '500 10.5px "JetBrains Mono", monospace', color: COL.muted }); place(k, cx, cx + wk, lvl + 1); cx += wk; }
        const label = n.feat ?? (pure ? (yc ? 'Yes' : 'No') : '?'), bw = Math.max(58, Math.min(110, (x1 - x0) - 6)), bh = 30;
        const stroke = n === sel ? COL.eig : n.feat ? COL.span : pure ? (yc ? YES : NO) : COL.muted;
        rrect(g, x - bw / 2, y - bh / 2, bw, bh, 7, n.feat ? 'rgba(124,196,255,.12)' : pure ? (yc ? 'rgba(95,224,176,.14)' : 'rgba(255,122,89,.14)') : 'rgba(142,153,189,.1)', stroke, n === sel ? 2.4 : 1.4);
        txt(g, label, x, y - 5, { font: '700 12px Sora, system-ui, sans-serif', color: n.feat ? COL.span : pure ? (yc ? YES : NO) : COL.ink });
        txt(g, `${yc}Y ${nc}N`, x, y + 8, { font: '500 10px "JetBrains Mono", monospace', color: COL.muted });
        boxes.push({ n, x0: x - bw / 2, x1: x + bw / 2, y0: y - bh / 2, y1: y + bh / 2 });
      };
      place(root, 6, w - 6, 0);
      if (!root.feat) txt(g, 'split the root on a feature (right) to grow the tree', w / 2, h / 2, { font: '500 12px Sora, system-ui, sans-serif', color: COL.faint });
      txt(g, `${nl} leaves, depth ${depth(root)}`, w - 10, h - 12, { align: 'right', font: '500 10.5px "JetBrains Mono", monospace', color: COL.faint });
    };
    const hit = (x, y) => boxes.find(b => x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1);
    P.onHit = (x, y) => !!hit(x, y);
    P.onPointer = (t, x, y) => { if (t === 'down') { const b = hit(x, y); if (b) { sel = b.n; upd(); } } };
    const doSplit = (n, feat) => {
      const j = FEATS.indexOf(feat); n.feat = feat;
      n.kids = VALUES[feat].map(v => mk(n.days.filter(d => TENNIS[d - 1][j] === v), [...n.used, feat], v, n)).filter(k => k.days.length);
    };
    const auto = n => {
      const [y, no] = counts(n.days); if (!y || !no) return;
      const rem = FEATS.filter(x => !n.used.includes(x)); if (!rem.length) return;
      const best = rem.map(x => [x, gain(n.days, x).gain]).sort((a, b) => b[1] - a[1])[0][0];
      doSplit(n, best); n.kids.forEach(auto);
    };
    const box = el('div'); f.side.appendChild(box);
    buttons(f.side, [{ label: 'run ID3 to the end', pri: true, on: () => { auto(root); upd(); } }, { label: 'undo this split', on: () => { sel.feat = null; sel.kids = []; upd(); } }]);
    legend(f.side, [[COL.eig, 'selected node (click any node)'], [YES, 'pure Yes leaf'], [NO, 'pure No leaf']]);
    function upd() {
      const [y, n] = counts(sel.days), rem = FEATS.filter(x => !sel.used.includes(x));
      const path = []; for (let k = sel; k.parent; k = k.parent) path.unshift(`${k.parent.feat} = ${k.val}`);
      const rows = rem.map(x => [x, gain(sel.days, x)]), best = Math.max(...rows.map(r => r[1].gain));
      box.innerHTML = `<h5>${path.length ? path.join(' → ') : 'root'}</h5>
        <div class="ro"><div class="line">days {${sel.days.join(', ')}}: ${T(`${y}\\text{Y},\\ ${n}\\text{N}`)}, ${T(`H_{\\text{before}}=${entropyOf(sel.days).toFixed(3)}`)}</div></div>`;
      if (y && n && rows.length) {
        const tb = el('div', 'gain-tbl'); tb.style.cssText = 'display:grid;grid-template-columns:auto 1fr auto;gap:4px 8px;align-items:center;margin-top:6px';
        for (const [x, gn] of rows) {
          const b = el('button', '', x); b.type = 'button'; b.style.cssText = `padding:3px 9px;border-radius:7px;border:1px solid ${gn.gain === best ? COL.eig : 'rgba(124,196,255,.35)'};background:rgba(15,19,36,.6);color:${gn.gain === best ? COL.eig : COL.ink};font:600 12px Sora,system-ui,sans-serif;cursor:pointer;text-align:left`; b.onclick = () => { doSplit(sel, x); sel = sel.kids[0] && (counts(sel.kids[0].days)[0] && counts(sel.kids[0].days)[1]) ? sel.kids[0] : sel; upd(); };
          const bar = el('div'); bar.style.cssText = `height:8px;border-radius:4px;background:${gn.gain === best ? COL.eig : COL.span};width:${Math.max(2, 100 * gn.gain / Math.max(1e-9, entropyOf(sel.days)))}%`;
          tb.append(b, bar, el('span', '', T(gn.gain.toFixed(3))));
        }
        box.appendChild(el('div', '', 'information gain of each remaining feature (click to split):')); box.appendChild(tb);
        [...tb.querySelectorAll('button')].forEach((b, i) => { b.title = `H_after = ${rows[i][1].after.toFixed(3)}`; });
      } else box.appendChild(el('div', '', (y && n) ? 'no features left: majority class' : 'pure: this is a leaf'));
      P.draw();
    }
    upd();
    return { reset() { reset(); upd(); }, state: () => ({ root: Object.fromEntries(FEATS.map(x => [x, +gain(all, x).gain.toFixed(4)])), H: entropyOf(all), leaves: leafs(root) }), auto() { auto(root); upd(); return leafs(root); } };
  },
};

// ---------------------------------------------------------------------------------------------------------------
export const tsallis = (p, q) => (Math.abs(q - 1) < 1e-9 ? -(p * Math.log(p || 1) + (1 - p) * Math.log(1 - p || 1)) : (p ** q + (1 - p) ** q - 1) / (1 - q));
const impurity = {
  title: 'Entropy, Gini and the Tsallis family on one axis',
  mount(f) {
    H(f, 'clamp(290px, 40vw, 360px)');
    let p = 9 / 14, q = 0.5;
    const C = new Chart(f.stage, { x: [0, 1], y: [0, 1.25], xlabel: 'p', pad: [16, 16, 28, 36] });
    C.handle({ get: () => [p, Hb(p)], set: v => { p = Math.min(0.999, Math.max(0.001, v[0])); upd(); }, color: COL.free });
    C.render = () => {
      C.fn(x => Hb(x), '#ff6b6b', { lw: 2.6, dom: [0.0005, 0.9995] });
      C.fn(x => 2 * x * (1 - x), COL.span, { lw: 2.6 });
      C.fn(x => tsallis(x, q), COL.eig, { lw: 2, dash: [6, 4], dom: [0.0005, 0.9995] });
      C.seg([p, 0], [p, 1.2], 'rgba(178,140,255,.5)', { dash: [4, 4] });
      C.dot([p, 2 * p * (1 - p)], 5, COL.span); C.dot([p, tsallis(p, q)], 4, COL.eig);
    };
    const qS = slider(f.side, { label: 'Tsallis $q$', min: 0.1, max: 4, step: 0.05, value: q, fmt: v => v.toFixed(2) }, v => { q = v; upd(); });
    buttons(f.side, [{ label: '$p=9/14$ (root)', on: () => { p = 9 / 14; upd(); } }, { label: '$p=0.5$', on: () => { p = 0.5; upd(); } }, { label: '$q\\to1$', on: () => { q = 1; qS.set(1); upd(); } }, { label: '$q=2$', on: () => { q = 2; qS.set(2); upd(); } }]);
    legend(f.side, [['#ff6b6b', 'Shannon entropy $H(p)$ (bits)'], [COL.span, 'Gini $2p(1-p)$'], [COL.eig, 'Tsallis $S_q$ (natural log at $q\\to1$)'], [COL.free, 'drag $p$']]);
    const ro = readout(f.side);
    function upd() {
      ro(`<div class="line">${T(`p=${fmt(p, 3)}`)}: ${T(`H=${Hb(p).toFixed(3)}`)}, ${T(`\\text{Gini}=${(2 * p * (1 - p)).toFixed(3)}`)}</div>
        <div class="line">${T(`S_{${fmt(q, 2)}}=${fmt(tsallis(p, q), 3)}`)}</div>
        <div class="line" style="color:var(--muted)">${T(`\\epsilon=p-0.5=${fmt(p - 0.5, 3)}`)}: ${T(`0.5-2\\epsilon^2=${fmt(0.5 - 2 * (p - 0.5) ** 2, 3)}`)}, ${T(`1-2.885\\epsilon^2=${fmt(1 - 2.885 * (p - 0.5) ** 2, 3)}`)}</div>`);
      C.draw();
    }
    upd();
    return { reset() { p = 9 / 14; q = 0.5; qS.set(q); upd(); }, state: () => ({ p, H: Hb(p), gini: 2 * p * (1 - p), q, S: tsallis(p, q) }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
export const TEMPS = [[20.0, 1], [20.6, 1], [21.1, 1], [21.7, 0], [22.0, 0]];
export function thrGain(th, pts = TEMPS) {
  const L = pts.filter(p => p[0] <= th), R = pts.filter(p => p[0] > th), n = pts.length;
  const Hs = s => (s.length ? Hb(s.filter(p => p[1]).length / s.length) : 0);
  const before = Hs(pts), after = L.length / n * Hs(L) + R.length / n * Hs(R);
  return { L, R, before, after, gain: before - after };
}
const threshold = {
  title: 'Choosing a threshold on a continuous feature',
  mount(f) {
    H(f, 'clamp(280px, 38vw, 340px)');
    let th = 21.4;
    const C = new Chart(f.stage, { x: [19.6, 22.4], y: [-0.55, 1.15], xlabel: '°C', ylabel: 'Gain(θ)', pad: [18, 16, 24, 40], yticks: [0, 0.5, 1], xticks: [] });
    const mids = TEMPS.slice(1).map((p, i) => [(TEMPS[i][0] + p[0]) / 2, TEMPS[i][1] !== p[1]]);
    C.handle({ get: () => [th, -0.3], set: v => { th = v[0]; upd(); }, color: COL.free });
    C.render = () => {
      const xs = Array.from({ length: 561 }, (_, i) => 19.6 + 2.8 * i / 560);
      C.path(xs.map(x => [x, thrGain(x).gain]), COL.eig, { lw: 2.4 });
      for (const [m, ch] of mids) { C.seg([m, -0.5], [m, 1.1], ch ? 'rgba(178,140,255,.75)' : 'rgba(142,153,189,.3)', { dash: [3, 4], lw: ch ? 1.6 : 1 }); C.label([m, 1.08], ch ? 'candidate' : 'same label', ch ? COL.free : COL.faint, { align: 'center', font: '500 10px "JetBrains Mono", monospace' }); }
      C.seg([19.6, -0.3], [22.4, -0.3], 'rgba(232,236,248,.3)');
      TEMPS.forEach(([x, y]) => { C.dot([x, -0.3], 6, y ? YES : NO); C.label([x, -0.3], fmt(x, 1), COL.muted, { dy: 16, align: 'center', font: '500 10px "JetBrains Mono", monospace' }); });
      C.seg([th, -0.5], [th, 1.1], COL.free, { lw: 2 });
      C.dot([th, thrGain(th).gain], 5, COL.eig);
    };
    buttons(f.side, [{ label: '$\\theta=21.4$', on: () => { th = 21.4; upd(); } }, { label: '$\\theta=20.3$', on: () => { th = 20.3; upd(); } }]);
    legend(f.side, [[YES, 'Yes'], [NO, 'No'], [COL.eig, 'Gain($\\theta$) for every threshold'], [COL.free, 'drag $\\theta$']]);
    const ro = readout(f.side);
    function upd() {
      const r = thrGain(th), c = s => `${s.filter(p => p[1]).length}\\text{Y},${s.filter(p => !p[1]).length}\\text{N}`;
      ro(`<div class="line">${T(`x\\le${fmt(th, 2)}`)}: ${T(c(r.L))}; ${T(`x>${fmt(th, 2)}`)}: ${T(c(r.R))}</div>
        <div class="line">${T(`I_{\\text{before}}=${r.before.toFixed(3)}`)}, ${T(`I_{\\text{after}}(\\theta)=${r.after.toFixed(3)}`)}</div>
        <div class="line">${T(`\\text{Gain}(\\theta)=${r.gain.toFixed(3)}`)}</div>`);
      C.draw();
    }
    upd();
    return { reset() { th = 21.4; upd(); }, state: () => ({ th, ...thrGain(th) }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
// noisy 2D data: class 1 inside the circle x^2 + y^2 < 0.5, 15% of labels flipped; CART with Gini, midpoint thresholds
export const D2 = (() => {
  const r = rng(41), mk = n => Array.from({ length: n }, () => {
    const x = r() * 2 - 1, y = r() * 2 - 1, cls = x * x + y * y < 0.5 ? 1 : 0;
    return [x, y, r() < 0.15 ? 1 - cls : cls];
  });
  return { train: mk(150), val: mk(400) };
})();
const gini = s => { if (!s.length) return 0; const p = s.filter(q => q[2]).length / s.length; return 2 * p * (1 - p); };
export function cart(pts, maxDepth, minLeaf = 1, d = 0) {
  const ones = pts.filter(p => p[2]).length, node = { n: pts.length, pred: ones * 2 >= pts.length ? 1 : 0, err: Math.min(ones, pts.length - ones) };
  if (d >= maxDepth || !ones || ones === pts.length) return node;
  let best = null;
  for (const j of [0, 1]) {
    const s = pts.slice().sort((a, b) => a[j] - b[j]);
    for (let i = minLeaf; i <= s.length - minLeaf; i++) {
      if (i === 0 || i === s.length || s[i - 1][j] === s[i][j]) continue;
      const L = s.slice(0, i), R = s.slice(i), imp = (L.length * gini(L) + R.length * gini(R)) / s.length;
      if (!best || imp < best.imp - 1e-12) best = { imp, j, t: (s[i - 1][j] + s[i][j]) / 2 };
    }
  }
  if (!best || best.imp >= gini(pts) - 1e-12) return node;
  node.j = best.j; node.t = best.t;
  node.l = cart(pts.filter(p => p[best.j] <= best.t), maxDepth, minLeaf, d + 1);
  node.r = cart(pts.filter(p => p[best.j] > best.t), maxDepth, minLeaf, d + 1);
  return node;
}
export const predict = (n, p) => (n.j === undefined ? n.pred : predict(p[n.j] <= n.t ? n.l : n.r, p));
export const nLeaves = n => (n.j === undefined ? 1 : nLeaves(n.l) + nLeaves(n.r));
export const acc = (tree, s) => s.filter(p => predict(tree, p) === p[2]).length / s.length;
const depthViz = {
  title: 'Grow the tree deeper: training accuracy up, validation accuracy down',
  mount(f) {
    H(f, 'clamp(320px, 46vw, 420px)');
    const [hl, hr] = split(f, ['axis-aligned regions (training points)', 'accuracy against depth']);
    let dep = 3;
    const trees = Array.from({ length: 13 }, (_, d) => cart(D2.train, d));
    const tr = trees.map(t => acc(t, D2.train)), va = trees.map(t => acc(t, D2.val));
    const A = new Chart(hl, { x: [-1, 1], y: [-1, 1], pad: [30, 12, 24, 30], grid: false, xticks: [-1, 0, 1], yticks: [-1, 0, 1] });
    const B = new Chart(hr, { x: [0, 12], y: [0.5, 1.02], xlabel: 'depth', pad: [26, 14, 26, 40] });
    A.render = () => {
      const t = trees[dep], rects = [];
      const walk = (n, b) => { if (n.j === undefined) { rects.push([b, n.pred]); return; } const l = b.slice(), r = b.slice(); if (n.j === 0) { l[1] = n.t; r[0] = n.t; } else { l[3] = n.t; r[2] = n.t; } walk(n.l, l); walk(n.r, r); };
      walk(t, [-1, 1, -1, 1]);
      for (const [[x0, x1, y0, y1], c] of rects) A.rect(x0, y0, x1, y1, c ? 'rgba(95,224,176,.16)' : 'rgba(255,122,89,.12)', 'rgba(232,236,248,.28)');
      D2.train.forEach(p => A.dot([p[0], p[1]], 3.2, p[2] ? YES : NO, { alpha: 0.9 }));
    };
    B.render = () => {
      B.path(tr.map((v, d) => [d, v]), COL.c1, { lw: 2.4 }); B.path(va.map((v, d) => [d, v]), COL.eig, { lw: 2.4 });
      tr.forEach((v, d) => B.dot([d, v], 3, COL.c1)); va.forEach((v, d) => B.dot([d, v], 3, COL.eig));
      B.seg([dep, 0.5], [dep, 1.02], COL.free, { dash: [4, 4], lw: 1.6 });
    };
    const dS = slider(f.side, { label: 'max depth', min: 0, max: 12, step: 1, value: dep }, v => { dep = v; upd(); });
    const bestD = va.indexOf(Math.max(...va));
    buttons(f.side, [{ label: `best validation depth (${bestD})`, pri: true, on: () => { dep = bestD; dS.set(dep); upd(); } }, { label: 'fully grown', on: () => { dep = 12; dS.set(12); upd(); } }]);
    legend(f.side, [[COL.c1, 'training accuracy (150 points)'], [COL.eig, 'validation accuracy (400 points)'], [YES, 'class 1'], [NO, 'class 0 (15% of labels flipped)']]);
    const ro = readout(f.side);
    function upd() {
      ro(`<div class="line">depth ${dep}: ${T(`\\lvert T\\rvert=${nLeaves(trees[dep])}`)} leaves</div>
        <div class="line">training ${T(fmt(100 * tr[dep], 1) + '\\%')}, validation ${T(fmt(100 * va[dep], 1) + '\\%')}</div>`);
      A.draw(); B.draw();
    }
    upd();
    return { reset() { dep = 3; dS.set(3); upd(); }, state: () => ({ dep, leaves: nLeaves(trees[dep]), train: tr, val: va, bestD }) };
  },
};

export default { 'id3': id3, 'impurity': impurity, 'threshold': threshold, 'depth': depthViz };
