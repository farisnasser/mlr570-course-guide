// Part 6.1 Clustering — interactive visuals: k-means step by step on the notes' ten points (draggable centroids,
// the perpendicular-bisector boundary, WCSS), k-means++ seeding probabilities, mean vs medoid with a draggable
// outlier, and DBSCAN on the notes' six points with epsilon / minPts sliders. Checked by scripts/check/6_1.py.
import { Chart, COL } from '../../src/viz/plane.js';
import { el, T, fmt, seg, slider, buttons, readout, legend } from '../../src/viz/ui.js';
import { rng, gauss } from '../../src/viz/stats.js';

const H = (f, h) => { f.stage.style.height = h; };
const K2 = ['#7cc4ff', '#ff7a59', '#5fe0b0'];
// keep one unit equal in x and y (circles stay circles): y range follows the stage's aspect ratio
function equal(C, f, xr, yr) {
  const fit = () => {
    const r = f.stage.getBoundingClientRect(), [t, rr, b, l] = C.o.pad; if (!r.width) return;
    const W = r.width - l - rr, Hh = r.height - t - b, sc = Math.min(W / (xr[1] - xr[0]), Hh / (yr[1] - yr[0]));
    const xc = (xr[0] + xr[1]) / 2, yc = (yr[0] + yr[1]) / 2;
    C.o.x = [xc - W / sc / 2, xc + W / sc / 2]; C.o.y = [yc - Hh / sc / 2, yc + Hh / sc / 2]; C.draw();
  };
  new ResizeObserver(fit).observe(f.stage); fit();
}
function onClick(C, cb) { C.c.addEventListener('pointerdown', e => { const r = C.c.getBoundingClientRect(); cb(C.inv(e.clientX - r.left, e.clientY - r.top)); }); }
function circle(C, c, rad, color, dash) { const g = C.ctx, [px, py] = C.P(c); g.save(); g.strokeStyle = color; g.lineWidth = 1.4; if (dash) g.setLineDash(dash); g.beginPath(); g.arc(px, py, rad * C.sx, 0, 7); g.stroke(); g.restore(); }
const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

// ---------------------------------------------------------------------------------------------------------------
export const PTS = [[1, 1], [1.5, 2], [3, 4], [5, 7], [3.5, 5], [4.5, 5], [3.5, 4.5], [2, 2], [8, 8], [9, 11]];
export const assign = (X, Z) => X.map(x => { let b = 0; for (let j = 1; j < Z.length; j++) if (d2(x, Z[j]) < d2(x, Z[b])) b = j; return b; }); // ties -> lower index
export const wcss = (X, Z, a) => X.reduce((s, x, i) => s + d2(x, Z[a[i]]), 0);
export const means = (X, a, Z) => Z.map((z, j) => { const m = X.filter((_, i) => a[i] === j); return m.length ? [m.reduce((s, p) => s + p[0], 0) / m.length, m.reduce((s, p) => s + p[1], 0) / m.length] : z; });

const kmeans = {
  title: 'k-means on the ten points: assign, update, repeat',
  mount(f) {
    H(f, 'clamp(340px, 46vw, 440px)');
    let Z, a, phase, it, log;
    const reset = () => { Z = [[1, 1], [5, 7]]; a = assign(PTS, Z); phase = 'update'; it = 0; log = [`assign: WCSS = ${wcss(PTS, Z, a).toFixed(2)}`]; };
    reset();
    const C = new Chart(f.stage, { x: [-0.5, 10.5], y: [-0.5, 12], xlabel: 'x₁', ylabel: 'x₂', pad: [14, 14, 26, 32] });
    equal(C, f, [-0.5, 10.5], [-0.5, 11.8]);
    for (let j = 0; j < 2; j++) C.handle({ get: () => Z[j], set: p => { Z[j] = [Math.round(p[0] * 4) / 4, Math.round(p[1] * 4) / 4]; a = assign(PTS, Z); phase = 'update'; log = [`dragged: WCSS = ${wcss(PTS, Z, a).toFixed(2)}`]; upd(); }, color: K2[j] });
    C.render = () => {
      // perpendicular bisector: x^T (z2 - z1) = (|z2|^2 - |z1|^2) / 2
      const [z1, z2] = Z, n = [z2[0] - z1[0], z2[1] - z1[1]], b = (z2[0] ** 2 + z2[1] ** 2 - z1[0] ** 2 - z1[1] ** 2) / 2;
      if (Math.hypot(...n) > 1e-9) {
        const pts = [];
        if (Math.abs(n[1]) > 1e-9) for (const x of [-0.5, 10.5]) pts.push([x, (b - n[0] * x) / n[1]]);
        else for (const y of [-0.5, 12]) pts.push([b / n[0], y]);
        C.seg(pts[0], pts[1], 'rgba(255,200,87,.7)', { dash: [6, 5], lw: 1.6 });
      }
      PTS.forEach((p, i) => { C.seg(p, Z[a[i]], K2[a[i]] + '55', { lw: 1 }); C.dot(p, 5, K2[a[i]]); C.label(p, `x${i + 1}`, '#8e99bd', { dx: 9, dy: 8, font: '500 10px "JetBrains Mono", monospace' }); });
    };
    const [bStep] = buttons(f.side, [{ label: 'next step', pri: true, on: () => step() }, { label: 'run to convergence', on: () => { for (let k = 0; k < 40; k++) if (!step(true)) break; upd(); } }, { label: 'reset to the notes’ start', on: () => { reset(); upd(); } }]);
    legend(f.side, [[K2[0], '$C_1$ (drag its centroid)'], [K2[1], '$C_2$'], ['rgba(255,200,87,.8)', 'perpendicular bisector']]);
    const ro = readout(f.side);
    function step(quiet) {
      if (phase === 'update') { const Zn = means(PTS, a, Z); const moved = Zn.some((z, j) => d2(z, Z[j]) > 1e-12); Z = Zn; phase = 'assign'; log.push(`update: WCSS = ${wcss(PTS, Z, a).toFixed(2)}`); if (!quiet) upd(); return moved; }
      const an = assign(PTS, Z), ch = an.some((v, i) => v !== a[i]); a = an; it++; phase = 'update'; log.push(`assign: WCSS = ${wcss(PTS, Z, a).toFixed(2)}${ch ? '' : ' (no change)'}`); if (!quiet) upd(); return ch;
    }
    function upd() {
      bStep.textContent = phase === 'update' ? 'next step: take means' : 'next step: reassign';
      const c = j => PTS.map((_, i) => i).filter(i => a[i] === j).map(i => `x_{${i + 1}}`).join(',');
      ro(`<div class="line">${T(`\\mathbf z_1=(${fmt(Z[0][0], 4)},\\ ${fmt(Z[0][1], 4)})`)}, ${T(`\\mathbf z_2=(${fmt(Z[1][0], 4)},\\ ${fmt(Z[1][1], 4)})`)}</div>
        <div class="line">${T(`C_1=\\{${c(0)}\\}`)}</div><div class="line">${T(`C_2=\\{${c(1)}\\}`)}</div>
        <div class="line">${T(`\\text{WCSS}=${wcss(PTS, Z, a).toFixed(2)}`)}</div>
        <div class="line" style="color:var(--muted);font-size:12px">${log.slice(-4).join(' → ')}</div>`);
      C.draw();
    }
    upd();
    return { reset() { reset(); upd(); }, state: () => ({ Z, a: a.slice(), wcss: wcss(PTS, Z, a), phase }), step: () => { step(); return { Z, a: a.slice(), wcss: wcss(PTS, Z, a) }; } };
  },
};

// ---------------------------------------------------------------------------------------------------------------
// k-means++: three blobs (seeded); the first centre is chosen by clicking, then the D(x)^2 probabilities are drawn
export const BLOBS = (() => { const r = rng(17), c = [[-2.4, -1.2], [0.3, 2.1], [2.6, -1.4]]; return c.flatMap(m => Array.from({ length: 30 }, () => [m[0] + 0.55 * gauss(r), m[1] + 0.55 * gauss(r)])); })();
export const ppProbs = (X, S) => { const D = X.map(x => Math.min(...S.map(s => d2(x, s)))), t = D.reduce((u, v) => u + v, 0); return D.map(v => v / t); };
const kpp = {
  title: 'k-means++ seeding: far points get more probability',
  mount(f) {
    H(f, 'clamp(300px, 40vw, 380px)');
    let S = [BLOBS[3]], r = rng(5);
    const C = new Chart(f.stage, { x: [-4.6, 4.6], y: [-3.4, 3.8], pad: [12, 12, 22, 28] });
    equal(C, f, [-4.6, 4.6], [-3.4, 3.8]);
    C.render = () => {
      const P = S.length < 3 ? ppProbs(BLOBS, S) : null, mx = P ? Math.max(...P) : 1;
      BLOBS.forEach((x, i) => C.dot(x, P ? 2.5 + 9 * Math.sqrt(P[i] / mx) : 3.5, P ? `rgba(255,200,87,${0.25 + 0.7 * P[i] / mx})` : '#7cc4ff'));
      S.forEach((s, k) => { C.dot(s, 8, '#ff5d73'); C.label(s, `seed ${k + 1}`, '#ff5d73', { dy: -14, align: 'center', font: '600 11px "JetBrains Mono", monospace' }); });
    };
    onClick(C, p => { let b = 0; BLOBS.forEach((x, i) => { if (d2(x, p) < d2(BLOBS[b], p)) b = i; }); S = [BLOBS[b]]; upd(); });
    buttons(f.side, [{ label: 'sample the next seed', pri: true, on: () => { if (S.length >= 3) return; const P = ppProbs(BLOBS, S); let u = r(), i = 0; while (i < P.length - 1 && (u -= P[i]) > 0) i++; S.push(BLOBS[i]); upd(); } }, { label: 'start over', on: () => { S = [S[0]]; upd(); } }]);
    legend(f.side, [['#ffc857', 'dot size and brightness = $P(\\mathbf x_i\\text{ chosen})$'], ['#ff5d73', 'chosen seeds (click a point to pick seed 1)']]);
    const ro = readout(f.side);
    const D = [1, 2, 4], W = D.map(v => v * v), Ws = W.reduce((s, v) => s + v, 0);
    function upd() {
      const P = S.length < 3 ? ppProbs(BLOBS, S) : null, own = P ? P.map((p, i) => [p, i]).sort((x, y) => y[0] - x[0])[0] : null;
      ro(`<div class="line">${S.length} of 3 seeds chosen${P ? `; most likely next: ${T(`P=${own[0].toFixed(3)}`)}` : ''}</div>
        <div class="line" style="color:var(--muted)">notes' example: ${T(`D=1,2,4\\Rightarrow P=\\tfrac{${W[0]}}{${Ws}},\\tfrac{${W[1]}}{${Ws}},\\tfrac{${W[2]}}{${Ws}}`)}</div>`);
      C.draw();
    }
    upd();
    return { reset() { S = [BLOBS[3]]; r = rng(5); upd(); }, state: () => ({ seeds: S.length, P: S.length < 3 ? ppProbs(BLOBS, S) : null }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
export const medoidOf = X => { const tot = X.map(m => X.reduce((s, x) => s + Math.abs(x - m), 0)), b = Math.min(...tot); return { tot, med: X.filter((_, i) => tot[i] === b) }; };
const medoid = {
  title: 'Mean vs medoid: drag the outlier',
  mount(f) {
    H(f, 'clamp(240px, 32vw, 290px)');
    let X = [1, 2, 3, 100];
    const C = new Chart(f.stage, { x: [-4, 110], y: [-1, 1.4], xlabel: 'x', pad: [16, 14, 28, 14], yticks: [] });
    C.handle({ get: () => [X[3], 0], set: p => { X[3] = Math.round(Math.max(-3, Math.min(108, p[0])) * 2) / 2; upd(); }, color: COL.free });
    C.render = () => {
      const m = X.reduce((s, v) => s + v, 0) / 4, { med } = medoidOf(X);
      C.seg([-4, 0], [110, 0], 'rgba(232,236,248,.3)');
      X.slice(0, 3).forEach(v => C.dot([v, 0], 6, '#7cc4ff'));
      C.seg([m, -0.45], [m, 0.45], '#ff7a59', { lw: 3 }); C.label([m, 0.45], `mean ${fmt(m, 3)}`, '#ff7a59', { dy: -10, align: 'center' });
      med.forEach((v, k) => { C.dot([v, 0], 11, '#5fe0b0', { ring: true, lw: 2.4 }); if (!k) C.label([v, -0.45], `medoid ${med.map(q => fmt(q, 2)).join(' or ')}`, '#5fe0b0', { dy: 12, align: 'left' }); });
    };
    const ro = readout(f.side);
    buttons(f.side, [{ label: 'outlier at 100 (notes)', on: () => { X[3] = 100; upd(); } }, { label: 'no outlier (x = 4)', on: () => { X[3] = 4; upd(); } }]);
    function upd() {
      const { tot, med } = medoidOf(X), m = X.reduce((s, v) => s + v, 0) / 4;
      ro(`<div class="line">${T(`\\bar x=\\tfrac{${X.map(v => fmt(v, 2)).join('+')}}{4}=${fmt(m, 3)}`)}</div>
        <div class="line">total distance: ${X.map((v, i) => `${T(fmt(v, 2))}→${T(fmt(tot[i], 2))}`).join(', ')}</div>
        <div class="line">medoid: ${T(med.map(v => fmt(v, 2)).join('\\text{ or }'))}</div>`);
      C.draw();
    }
    upd();
    return { reset() { X = [1, 2, 3, 100]; upd(); }, state: () => ({ X: X.slice(), mean: X.reduce((s, v) => s + v, 0) / 4, ...medoidOf(X) }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
export const DB = { A: [1, 2], B: [2, 2], C: [2, 3], D: [8, 7], E: [8, 8], F: [25, 80] };
export function dbscan(eps, minPts, self = false) {
  const names = Object.keys(DB), N = {};
  for (const p of names) N[p] = names.filter(q => q !== p && Math.sqrt(d2(DB[p], DB[q])) <= eps + 1e-12);
  const core = names.filter(p => N[p].length + (self ? 1 : 0) >= minPts), lab = {};
  let c = 0;
  for (const p of names) {
    if (lab[p] !== undefined || !core.includes(p)) continue;
    c++; const q = [p]; lab[p] = c;
    while (q.length) { const u = q.shift(); if (!core.includes(u)) continue; for (const v of N[u]) if (lab[v] === undefined) { lab[v] = c; q.push(v); } }
  }
  const type = Object.fromEntries(names.map(p => [p, core.includes(p) ? 'core' : lab[p] ? 'border' : 'noise']));
  return { N, core, lab, type, clusters: c };
}
const dbViz = {
  title: 'DBSCAN on the six points: change $\\epsilon$ and minPts',
  mount(f) {
    H(f, 'clamp(320px, 42vw, 400px)');
    let eps = 8, mp = 3, self = false;
    const C = new Chart(f.stage, { x: [-1, 17], y: [-1, 12.5], pad: [12, 14, 24, 28] });
    equal(C, f, [-1, 17], [-1, 13]);
    const TC = { core: '#5fe0b0', border: '#ffc857', noise: '#ff5d73' };
    C.render = () => {
      const r = dbscan(eps, mp, self);
      for (const p of r.core) circle(C, DB[p], eps, 'rgba(95,224,176,.5)', [5, 5]);
      for (const p of Object.keys(DB)) for (const q of r.N[p]) if (r.core.includes(p) && p < q) C.seg(DB[p], DB[q], 'rgba(95,224,176,.35)', { lw: 1.2 });
      for (const p of ['A', 'B', 'C', 'D', 'E']) { C.dot(DB[p], 7, TC[r.type[p]]); C.label(DB[p], p, '#e8ecf8', { dx: p === 'A' ? -12 : 10, dy: p === 'B' ? 12 : -8, font: '700 12px Sora, system-ui, sans-serif' }); }
      C.label([C.o.x[1] - 0.3, C.o.y[1] - 0.6], `F = (25, 80): ${r.type.F}`, TC[r.type.F], { align: 'right', font: '600 11px "JetBrains Mono", monospace' });
    };
    const eS = slider(f.side, { label: '$\\epsilon$', min: 0.5, max: 10, step: 0.5, value: eps, fmt: v => v.toFixed(1) }, v => { eps = v; upd(); });
    const mS = slider(f.side, { label: 'minPts', min: 1, max: 5, step: 1, value: mp }, v => { mp = v; upd(); });
    const sS = seg(f.side, [{ label: 'exclude the point itself (notes)', value: false }, { label: 'count the point itself', value: true }], v => { self = v; upd(); }, self);
    buttons(f.side, [{ label: 'Case 1', on: () => { eps = 2; mp = 3; eS.set(2); mS.set(3); upd(); } }, { label: 'Case 2', on: () => { eps = 2; mp = 2; eS.set(2); mS.set(2); upd(); } }, { label: 'Case 3', on: () => { eps = 8; mp = 3; eS.set(8); mS.set(3); upd(); } }]);
    legend(f.side, [['#5fe0b0', 'core (dashed: its $\\epsilon$ circle)'], ['#ffc857', 'border'], ['#ff5d73', 'noise']]);
    const ro = readout(f.side);
    function upd() {
      const r = dbscan(eps, mp, self), g = t => Object.keys(DB).filter(p => r.type[p] === t).join(', ') || '∅';
      const cl = Array.from({ length: r.clusters }, (_, k) => `C${k + 1} = {${Object.keys(DB).filter(p => r.lab[p] === k + 1).join(', ')}}`).join('; ');
      ro(`<div class="line">${Object.keys(DB).map(p => `${T(`\\lvert N(${p})\\rvert=${r.N[p].length}`)}`).join(', ')}</div>
        <div class="line">core: ${g('core')} · border: ${g('border')} · noise: ${g('noise')}</div>
        <div class="line">${cl || 'no clusters'}</div>`);
      C.draw();
    }
    upd();
    return { reset() { eps = 8; mp = 3; self = false; eS.set(8); mS.set(3); sS.set(false); upd(); }, state: () => dbscan(eps, mp, self) };
  },
};

export default { 'kmeans': kmeans, 'kmeanspp': kpp, 'medoid': medoid, 'dbscan': dbViz };
