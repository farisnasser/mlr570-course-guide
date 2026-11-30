// Part 5.1 Convolutional Neural Networks — interactive visuals: a filter sliding over an input with stride and
// padding (opens on the notes' edge example), max/average pooling on the notes' 4x4 slice, a layer-by-layer shape and
// parameter tracker for the notes' examples, and the receptive field of stacked / dilated 3x3 filters.
// Numbers recomputed in scripts/check/5_1.py.
import { COL } from '../../src/viz/plane.js';
import { Pix, txt, rrect, line, ramp } from '../../src/viz/pix.js';
import { el, T, fmt, matTex, seg, slider, buttons, readout, legend } from '../../src/viz/ui.js';

const H = (f, h) => { f.stage.style.height = h; };
const NUM = '600 11px "JetBrains Mono", monospace';

/** valid 2D convolution (cross-correlation, as in the notes' formula) of one channel with padding P and stride S */
export function conv2d(X, K, S = 1, P = 0) {
  const h = X.length, w = X[0].length, F = K.length;
  const Xp = Array.from({ length: h + 2 * P }, (_, i) => Array.from({ length: w + 2 * P }, (_, j) => (i < P || j < P || i >= h + P || j >= w + P ? 0 : X[i - P][j - P])));
  const H2 = Math.floor((h - F + 2 * P) / S) + 1, W2 = Math.floor((w - F + 2 * P) / S) + 1;
  const Y = Array.from({ length: H2 }, (_, i) => Array.from({ length: W2 }, (_, j) => { let s = 0; for (let u = 0; u < F; u++) for (let v = 0; v < F; v++) s += K[u][v] * Xp[i * S + u][j * S + v]; return s; }));
  return { Y, Xp, H2, W2, exactW: (w - F + 2 * P) / S + 1, exactH: (h - F + 2 * P) / S + 1 };
}
export const EDGE_X = [[1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]];
export const KERNELS = {
  vert: { name: 'vertical edge', K: [[1, 0, -1], [1, 0, -1], [1, 0, -1]] },
  horiz: { name: 'horizontal edge', K: [[1, 1, 1], [0, 0, 0], [-1, -1, -1]] },
  box: { name: 'average (1/9)', K: [[1, 1, 1], [1, 1, 1], [1, 1, 1]].map(r => r.map(v => v / 9)) },
  id: { name: 'identity', K: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
};
const IMG = (() => { const n = 8, X = Array.from({ length: n }, () => Array(n).fill(0)); for (let i = 1; i < 7; i++) for (let j = 2; j < 6; j++) X[i][j] = 1; for (let j = 2; j < 6; j++) X[3][j] = 0; X[3][2] = 1; return X; })();

const convViz = {
  title: 'One filter sliding over the input: stride, padding, output size',
  mount(f) {
    H(f, 'clamp(320px, 44vw, 410px)');
    let X = EDGE_X.map(r => r.slice()), kn = 'vert', S = 1, P = 0, pos = 1, preset = 'edge', timer = 0;
    const Px = new Pix(f.stage);
    let geo = null;
    Px.render = (g, w, h) => {
      const r = conv2d(X, KERNELS[kn].K, S, P), Hp = r.Xp.length, Wp = r.Xp[0].length, F = 3;
      const cell = Math.min((w * 0.56 - 20) / Wp, (h - 60) / Hp, 44), x0 = 14, y0 = (h - Hp * cell) / 2 + 8;
      const oc = Math.min((w * 0.4 - 20) / Math.max(1, r.W2), (h - 60) / Math.max(1, r.H2), 44), ox = w * 0.6, oy = (h - r.H2 * oc) / 2 + 8;
      geo = { x0, y0, cell, Hp, Wp };
      const n = r.H2 * r.W2, k = Math.min(pos, n - 1), oi = Math.floor(k / r.W2), oj = k % r.W2;
      for (let i = 0; i < Hp; i++) for (let j = 0; j < Wp; j++) {
        const pad = i < P || j < P || i >= Hp - P || j >= Wp - P, v = r.Xp[i][j];
        rrect(g, x0 + j * cell + 1, y0 + i * cell + 1, cell - 2, cell - 2, 3, pad ? 'rgba(142,153,189,.06)' : `rgba(232,236,248,${0.06 + 0.5 * v})`, pad ? 'rgba(142,153,189,.35)' : 'rgba(232,236,248,.18)', 1);
        if (cell > 18) txt(g, fmt(v, 2), x0 + (j + 0.5) * cell, y0 + (i + 0.5) * cell, { font: NUM, color: pad ? COL.faint : v > 0.5 ? '#0b0e1a' : COL.muted, halo: false });
      }
      if (n > 0) {
        const wx = x0 + oj * S * cell, wy = y0 + oi * S * cell;
        rrect(g, wx, wy, F * cell, F * cell, 4, 'rgba(255,200,87,.12)', COL.eig, 2.4);
        const K = KERNELS[kn].K; if (cell > 26) for (let u = 0; u < F; u++) for (let v = 0; v < F; v++) txt(g, fmt(K[u][v], 2), wx + (v + 0.85) * cell, wy + (u + 0.2) * cell, { font: '600 8.5px "JetBrains Mono", monospace', color: COL.eig });
      }
      txt(g, P ? `input ${X.length}×${X[0].length} with P = ${P} (grey zeros)` : `input ${X.length}×${X[0].length}`, x0, y0 - 14, { align: 'left', font: '600 11px "JetBrains Mono", monospace', color: COL.muted });
      const mx = Math.max(1e-9, ...r.Y.flat().map(Math.abs));
      for (let i = 0; i < r.H2; i++) for (let j = 0; j < r.W2; j++) {
        const v = r.Y[i][j], cur = i === oi && j === oj;
        rrect(g, ox + j * oc + 1, oy + i * oc + 1, oc - 2, oc - 2, 3, ramp(v / mx), cur ? COL.eig : 'rgba(232,236,248,.2)', cur ? 2.4 : 1);
        if (oc > 18) txt(g, fmt(v, 2), ox + (j + 0.5) * oc, oy + (i + 0.5) * oc, { font: NUM });
      }
      txt(g, `output ${r.H2}×${r.W2}`, ox, oy - 14, { align: 'left', font: '600 11px "JetBrains Mono", monospace', color: COL.muted });
      if (n > 0) line(g, x0 + (oj * S + 1.5) * cell + 1.5 * cell, y0 + (oi * S + 1.5) * cell, ox + (oj + 0.5) * oc - oc / 2, oy + (oi + 0.5) * oc, 'rgba(255,200,87,.45)', 1.2, [4, 4]);
    };
    const cellAt = (x, y) => { if (!geo || preset === 'edge') return null; const j = Math.floor((x - geo.x0) / geo.cell) - P, i = Math.floor((y - geo.y0) / geo.cell) - P; return i >= 0 && j >= 0 && i < X.length && j < X[0].length ? [i, j] : null; };
    Px.onHit = (x, y) => !!cellAt(x, y);
    Px.onPointer = (t, x, y) => { if (t === 'down') { const c = cellAt(x, y); if (c) { X[c[0]][c[1]] = 1 - X[c[0]][c[1]]; upd(); } } };
    const pS = seg(f.side, [{ label: 'edge example', value: 'edge' }, { label: '8×8 shape (click cells)', value: 'img' }], v => { preset = v; X = (v === 'edge' ? EDGE_X : IMG).map(r => r.slice()); pos = 0; upd(); }, preset);
    const kS = seg(f.side, Object.entries(KERNELS).map(([v, o]) => ({ label: o.name, value: v })), v => { kn = v; upd(); }, kn);
    const sS = slider(f.side, { label: 'stride $S$', min: 1, max: 3, step: 1, value: S }, v => { S = v; pos = 0; upd(); });
    const padS = slider(f.side, { label: 'padding $P$', min: 0, max: 2, step: 1, value: P }, v => { P = v; pos = 0; upd(); });
    const posS = slider(f.side, { label: 'filter position', min: 0, max: 3, step: 1, value: pos }, v => { pos = v; upd(); });
    const [bPlay] = buttons(f.side, [{ label: 'slide', pri: true, on: () => { if (timer) { clearInterval(timer); timer = 0; bPlay.textContent = 'slide'; return; } bPlay.textContent = 'stop'; timer = setInterval(() => { const r = conv2d(X, KERNELS[kn].K, S, P); pos = (pos + 1) % Math.max(1, r.H2 * r.W2); posS.set(pos); upd(); }, 650); } }]);
    const ro = readout(f.side);
    function upd() {
      const r = conv2d(X, KERNELS[kn].K, S, P), n = r.H2 * r.W2;
      posS.input.max = Math.max(0, n - 1); if (pos > n - 1) pos = Math.max(0, n - 1); posS.set(pos);
      const oi = Math.floor(pos / r.W2), oj = pos % r.W2, K = KERNELS[kn].K, terms = [];
      for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) { const xv = r.Xp[oi * S + u]?.[oj * S + v] ?? 0; if (K[u][v] && xv) terms.push(`${fmt(K[u][v], 2)}\\cdot${fmt(xv, 2)}`); }
      const okW = Number.isInteger(+r.exactW.toFixed(9)), okH = Number.isInteger(+r.exactH.toFixed(9));
      ro(`<div class="line">${T(`W_2=\\frac{${X[0].length}-3+2(${P})}{${S}}+1=${fmt(r.exactW, 2)}`)}${okW ? '' : ` <span style="color:${COL.nul}">not an integer: rounded down to ${r.W2}</span>`}</div>
        <div class="line">${T(`H_2=\\frac{${X.length}-3+2(${P})}{${S}}+1=${fmt(r.exactH, 2)}`)}${okH ? '' : ` <span style="color:${COL.nul}">not an integer: rounded down to ${r.H2}</span>`}</div>
        <div class="line">${n ? `${T(`Y_{${oi + 1},${oj + 1}}=${terms.length ? terms.join('+') : '0'}=${fmt(r.Y[oi][oj], 3)}`)}` : 'the filter does not fit'}</div>
        <div class="line" style="color:var(--muted)">parameters ${T('K(F^2D_1+1)=1(3^2\\cdot1+1)=10')}, reused at all ${n} positions</div>`);
      Px.draw();
    }
    upd();
    return { reset() { if (timer) { clearInterval(timer); timer = 0; bPlay.textContent = 'slide'; } X = EDGE_X.map(r => r.slice()); kn = 'vert'; S = 1; P = 0; pos = 1; preset = 'edge'; pS.set(preset); kS.set(kn); sS.set(1); padS.set(0); upd(); },
      state: () => { const r = conv2d(X, KERNELS[kn].K, S, P); return { Y: r.Y, W2: r.exactW, H2: r.exactH }; } };
  },
};

// ---------------------------------------------------------------------------------------------------------------
export const SLICE = [[1, 1, 2, 4], [5, 6, 7, 8], [3, 2, 1, 0], [1, 2, 3, 4]];
export function pool(X, F, S, mode) {
  const n = Math.floor((X.length - F) / S) + 1;
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => { const w = []; for (let u = 0; u < F; u++) for (let v = 0; v < F; v++) w.push(X[i * S + u][j * S + v]); return mode === 'max' ? Math.max(...w) : w.reduce((a, b) => a + b, 0) / w.length; }));
}
const poolViz = {
  title: 'Max and average pooling on the notes’ $4\\times4$ slice',
  mount(f) {
    H(f, 'clamp(260px, 34vw, 320px)');
    let mode = 'max', cfg = '2,2', hov = [0, 0];
    const Px = new Pix(f.stage);
    let geo = null;
    Px.render = (g, w, h) => {
      const [F, S] = cfg.split(',').map(Number), Y = pool(SLICE, F, S, mode), n = Y.length;
      const c = Math.min((w * 0.5 - 30) / 4, (h - 60) / 4, 52), x0 = w * 0.06, y0 = (h - 4 * c) / 2 + 6, oc = Math.min(c, (w * 0.4 - 20) / n), ox = w * 0.62, oy = (h - n * oc) / 2 + 6;
      geo = { ox, oy, oc, n };
      const [hi, hj] = hov.map(v => Math.min(v, n - 1));
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        const inw = i >= hi * S && i < hi * S + F && j >= hj * S && j < hj * S + F, win = inw && mode === 'max' && SLICE[i][j] === Y[hi][hj];
        rrect(g, x0 + j * c + 1, y0 + i * c + 1, c - 2, c - 2, 4, inw ? 'rgba(255,200,87,.18)' : 'rgba(232,236,248,.05)', win ? COL.eig : 'rgba(232,236,248,.2)', win ? 2.4 : 1);
        txt(g, String(SLICE[i][j]), x0 + (j + 0.5) * c, y0 + (i + 0.5) * c, { font: '600 14px "JetBrains Mono", monospace', color: inw ? COL.ink : COL.muted });
      }
      rrect(g, x0 + hj * S * c, y0 + hi * S * c, F * c, F * c, 5, null, COL.eig, 2);
      txt(g, '4×4×1 slice', x0, y0 - 14, { align: 'left', font: '600 11px "JetBrains Mono", monospace', color: COL.muted });
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const cur = i === hi && j === hj;
        rrect(g, ox + j * oc + 1, oy + i * oc + 1, oc - 2, oc - 2, 4, cur ? 'rgba(255,200,87,.25)' : 'rgba(124,196,255,.12)', cur ? COL.eig : 'rgba(124,196,255,.4)', cur ? 2.4 : 1);
        txt(g, fmt(Y[i][j], 2), ox + (j + 0.5) * oc, oy + (i + 0.5) * oc, { font: '600 13px "JetBrains Mono", monospace' });
      }
      txt(g, `${n}×${n}×1`, ox, oy - 14, { align: 'left', font: '600 11px "JetBrains Mono", monospace', color: COL.muted });
      line(g, x0 + 4 * c + 10, h / 2, ox - 12, h / 2, 'rgba(232,236,248,.4)', 1.5);
    };
    const at = (x, y) => { if (!geo) return null; const j = Math.floor((x - geo.ox) / geo.oc), i = Math.floor((y - geo.oy) / geo.oc); return i >= 0 && j >= 0 && i < geo.n && j < geo.n ? [i, j] : null; };
    Px.onHit = (x, y) => !!at(x, y);
    Px.onPointer = (t, x, y) => { const c = at(x, y); if (c && (t === 'hover' || t === 'down')) { hov = c; upd(); } };
    const mS = seg(f.side, [{ label: 'max pooling', value: 'max' }, { label: 'average pooling', value: 'avg' }], v => { mode = v; upd(); }, mode);
    const cS = seg(f.side, [{ label: '$F=2,\\ S=2$', value: '2,2' }, { label: '$F=2,\\ S=1$', value: '2,1' }, { label: '$F=3,\\ S=1$', value: '3,1' }], v => { cfg = v; hov = [0, 0]; upd(); }, cfg);
    const ro = readout(f.side);
    function upd() {
      const [F, S] = cfg.split(',').map(Number), Y = pool(SLICE, F, S, mode), n = Y.length;
      const [hi, hj] = hov.map(v => Math.min(v, n - 1)), w = []; for (let u = 0; u < F; u++) for (let v = 0; v < F; v++) w.push(SLICE[hi * S + u][hj * S + v]);
      ro(`<div class="line">${T(`W_2=\\frac{4-${F}}{${S}}+1=${n}`)}, ${T('D_2=D_1')}, no parameters</div>
        <div class="line">window ${T(`(${hi + 1},${hj + 1})`)}: ${mode === 'max' ? T(`\\max(${w.join(',')})=${fmt(Y[hi][hj], 2)}`) : T(`\\tfrac{${w.join('+')}}{${w.length}}=${fmt(Y[hi][hj], 3)}`)}</div>
        <div class="line">${T(matTex(Y, 3))}</div>`);
      Px.draw();
    }
    upd();
    return { reset() { mode = 'max'; cfg = '2,2'; hov = [0, 0]; mS.set(mode); cS.set(cfg); upd(); }, state: () => { const [F, S] = cfg.split(',').map(Number); return { mode, F, S, Y: pool(SLICE, F, S, mode) }; } };
  },
};

// ---------------------------------------------------------------------------------------------------------------
// layer stacks from the notes; each layer: {t:'conv',K,F,S,P} | {t:'relu'} | {t:'pool',F,S} | {t:'flat'} | {t:'fc',n}
export const STACKS = {
  e2e: { name: 'end-to-end example', input: [32, 32, 3], layers: [{ t: 'conv', K: 32, F: 3, S: 1, P: 1 }, { t: 'relu' }, { t: 'pool', F: 2, S: 2 }, { t: 'conv', K: 64, F: 3, S: 1, P: 1 }, { t: 'relu' }, { t: 'pool', F: 2, S: 2 }, { t: 'flat' }] },
  worked: { name: 'worked example', input: [32, 32, 3], layers: [{ t: 'conv', K: 16, F: 3, S: 1, P: 1 }, { t: 'pool', F: 2, S: 2 }] },
  alex: { name: 'AlexNet conv 1', input: [227, 227, 3], layers: [{ t: 'conv', K: 96, F: 11, S: 4, P: 0 }] },
  fcconv: { name: 'FC as conv', input: [7, 7, 512], layers: [{ t: 'conv', K: 4096, F: 7, S: 1, P: 0 }] },
};
export function track(st) {
  let [Wd, Hd, D] = st.input; const rows = [{ name: 'input', shape: [Wd, Hd, D], params: 0 }];
  for (const L of st.layers) {
    if (L.t === 'conv') { const pr = L.K * (L.F * L.F * D + 1); Wd = (Wd - L.F + 2 * L.P) / L.S + 1; Hd = (Hd - L.F + 2 * L.P) / L.S + 1; D = L.K; rows.push({ name: `CONV ${L.F}×${L.F}, K=${L.K}, S=${L.S}, P=${L.P}`, shape: [Wd, Hd, D], params: pr, L }); }
    else if (L.t === 'pool') { Wd = (Wd - L.F) / L.S + 1; Hd = (Hd - L.F) / L.S + 1; rows.push({ name: `POOL ${L.F}×${L.F}, S=${L.S}`, shape: [Wd, Hd, D], params: 0, L }); }
    else if (L.t === 'relu') rows.push({ name: 'ReLU', shape: [Wd, Hd, D], params: 0, L });
    else if (L.t === 'flat') rows.push({ name: 'Flatten', shape: [Wd * Hd * D], params: 0, L });
  }
  return rows;
}
const shapesViz = {
  title: 'Track every shape and parameter count, layer by layer',
  mount(f) {
    H(f, 'clamp(280px, 36vw, 340px)');
    let key = 'e2e', st = JSON.parse(JSON.stringify(STACKS[key])), sel = 0;
    const Px = new Pix(f.stage);
    Px.render = (g, w, h) => {
      const rows = track(st), n = rows.length, gap = w / n, base = h * 0.56;
      const maxS = Math.max(...rows.map(r => r.shape[0])), maxD = Math.max(...rows.map(r => r.shape[2] ?? 1));
      rows.forEach((r, i) => {
        const cx = gap * (i + 0.5), isConv = r.L?.t === 'conv', bad = r.shape.some(v => !Number.isInteger(+v.toFixed(9)));
        const col = r.L?.t === 'conv' ? COL.eig : r.L?.t === 'pool' ? COL.span : r.L?.t === 'relu' ? COL.c1 : r.L?.t === 'flat' ? COL.free : COL.ink;
        if (r.shape.length === 3) {
          const s = 12 + Math.min(gap * 0.5, h * 0.34) * Math.sqrt(r.shape[0] / maxS), d = 5 + Math.min(gap * 0.32, h * 0.2) * Math.log(1 + r.shape[2]) / Math.log(1 + maxD);
          g.save(); g.strokeStyle = bad ? COL.nul : col; g.lineWidth = isConv && rows.indexOf(r) === sel ? 2.4 : 1.3;
          g.fillStyle = 'rgba(15,19,36,.9)';
          const x = cx - s / 2 - d / 2, y = base - s / 2 + d / 2;
          g.beginPath(); g.moveTo(x, y); g.lineTo(x + d, y - d); g.lineTo(x + d + s, y - d); g.lineTo(x + s, y); g.closePath(); g.fill(); g.stroke();
          g.beginPath(); g.moveTo(x + s, y); g.lineTo(x + s + d, y - d); g.lineTo(x + s + d, y - d + s); g.lineTo(x + s, y + s); g.closePath(); g.fill(); g.stroke();
          g.fillStyle = (bad ? COL.nul : col) + '22'; g.fillRect(x, y, s, s); g.strokeRect(x, y, s, s); g.restore();
          txt(g, r.shape.map(v => fmt(v, 2)).join('×'), cx, base + s / 2 + 22, { font: '600 10.5px "JetBrains Mono", monospace', color: bad ? COL.nul : COL.ink });
        } else {
          const len = Math.min(h * 0.5, 30 + Math.log10(r.shape[0]) * 25);
          rrect(g, cx - 5, base - len / 2, 10, len, 3, 'rgba(178,140,255,.25)', COL.free, 1.4);
          txt(g, String(r.shape[0]), cx, base + len / 2 + 14, { font: '600 10.5px "JetBrains Mono", monospace' });
        }
        txt(g, i ? r.name.split(',')[0] : 'input', cx, 18, { font: '600 10.5px Sora, system-ui, sans-serif', color: col });
        if (r.params) txt(g, r.params.toLocaleString('en-US'), cx, 34, { font: '500 10px "JetBrains Mono", monospace', color: COL.eig });
      });
    };
    const kS = seg(f.side, Object.entries(STACKS).map(([v, o]) => ({ label: o.name, value: v })), v => { key = v; st = JSON.parse(JSON.stringify(STACKS[v])); sel = convIdx()[0] ?? 0; build(); upd(); }, key);
    const ctl = el('div'); ctl.style.cssText = 'display:grid;gap:8px'; f.side.appendChild(ctl);
    const convIdx = () => track(st).map((r, i) => (r.L?.t === 'conv' ? i : -1)).filter(i => i >= 0);
    function build() {
      ctl.innerHTML = '';
      const ids = convIdx(); if (!ids.length) return;
      if (!ids.includes(sel)) sel = ids[0];
      if (ids.length > 1) seg(ctl, ids.map((i, k) => ({ label: `conv ${k + 1}`, value: i })), v => { sel = v; build(); upd(); }, sel);
      const L = track(st)[sel].L;
      const mk = (lab, k, min, max, step = 1) => slider(ctl, { label: lab, min, max, step, value: L[k] }, v => { L[k] = v; upd(); });
      mk('filters $K$', 'K', 1, Math.max(128, L.K), L.K > 128 ? 64 : 1); mk('filter size $F$', 'F', 1, Math.max(11, L.F), 1); mk('stride $S$', 'S', 1, 4); mk('padding $P$', 'P', 0, 3);
    }
    const ro = readout(f.side);
    function upd() {
      const rows = track(st), tot = rows.reduce((s, r) => s + r.params, 0), bad = rows.find(r => r.shape.some(v => !Number.isInteger(+v.toFixed(9))));
      const r = rows[sel], prev = rows[sel - 1];
      ro(`${r?.L?.t === 'conv' ? `<div class="line">${T(`${r.L.K}(${r.L.F}\\cdot${r.L.F}\\cdot${prev.shape[2]}+1)=${r.params.toLocaleString('en-US').replace(/,/g, '{,}')}`)} parameters</div>
        <div class="line">${T(`\\frac{${fmt(prev.shape[0], 2)}-${r.L.F}+2(${r.L.P})}{${r.L.S}}+1=${fmt(r.shape[0], 2)}`)}</div>` : ''}
        <div class="line">learned parameters in total: ${T(tot.toLocaleString('en-US').replace(/,/g, '{,}'))}</div>
        ${bad ? `<div class="line" style="color:${COL.nul}">${bad.name}: the size is not an integer, the filter does not tile</div>` : ''}`);
      Px.draw();
    }
    build(); upd();
    return { reset() { key = 'e2e'; st = JSON.parse(JSON.stringify(STACKS[key])); sel = 1; kS.set(key); build(); upd(); }, state: () => Object.fromEntries(Object.keys(STACKS).map(k => [k, track(STACKS[k]).map(r => ({ shape: r.shape, params: r.params }))])) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
/** receptive field (in input cells, per side) of one neuron after n stacked FxF convs (stride 1) with dilation d */
export const rf = (n, F = 3, d = 1) => 1 + n * d * (F - 1);
const receptive = {
  title: 'Receptive field: stacked $3\\times3$ filters and dilation',
  mount(f) {
    H(f, 'clamp(300px, 40vw, 380px)');
    let n = 2, d = 1;
    const N = 17, Px = new Pix(f.stage);
    Px.render = (g, w, h) => {
      const c = Math.min((h - 40) / N, (w - 30) / N), x0 = (w - N * c) / 2, y0 = (h - N * c) / 2 + 6, mid = (N - 1) / 2;
      // which input cells feed the centre neuron: propagate a set through the layers
      let set = new Set([`${mid},${mid}`]); const layers = [set];
      for (let l = 0; l < n; l++) { const nx = new Set(); for (const s of set) { const [i, j] = s.split(',').map(Number); for (let u = -1; u <= 1; u++) for (let v = -1; v <= 1; v++) nx.add(`${i + u * d},${j + v * d}`); } set = nx; layers.push(set); }
      const tint = ['rgba(255,93,115,.85)', 'rgba(95,224,176,.45)', 'rgba(124,196,255,.38)', 'rgba(255,200,87,.32)', 'rgba(178,140,255,.3)'];
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        let L = -1; for (let l = 0; l <= n; l++) if (layers[l].has(`${i},${j}`)) { L = l; break; }
        rrect(g, x0 + j * c + 1, y0 + i * c + 1, c - 2, c - 2, 2, L >= 0 ? tint[Math.min(L, 4)] : 'rgba(232,236,248,.04)', 'rgba(232,236,248,.12)', 1);
      }
      const R = rf(n, 3, d); rrect(g, x0 + (mid - (R - 1) / 2) * c, y0 + (mid - (R - 1) / 2) * c, R * c, R * c, 3, null, COL.ink, 1.6);
      txt(g, `input grid: one top-layer neuron sees ${R}×${R}`, w / 2, 12, { font: '600 11px "JetBrains Mono", monospace', color: COL.muted });
    };
    const nS = slider(f.side, { label: 'stacked $3\\times3$ layers $n$', min: 1, max: 4, step: 1, value: n }, v => { n = v; upd(); });
    const dS = slider(f.side, { label: 'dilation $d$', min: 1, max: 2, step: 1, value: d }, v => { d = v; upd(); });
    legend(f.side, [['rgba(255,93,115,.85)', 'the output neuron'], ['rgba(95,224,176,.6)', 'cells one layer down'], ['rgba(124,196,255,.55)', 'two layers down'], ['rgba(255,200,87,.5)', 'three layers down']]);
    const ro = readout(f.side);
    function upd() {
      const R = rf(n, 3, d);
      ro(`<div class="line">${d === 1 ? T(`(2n+1)\\times(2n+1)=${R}\\times${R}`) : T(`F_{\\text{eff}}=d(F-1)+1=${2 * d + 1}`) + ` per layer, ${R}×${R} in all`}</div>
        <div class="line">weights, ${T('C')} channels in and out: ${T(`${n}\\cdot9C^2=${9 * n}C^2`)} vs one ${T(`${R}\\times${R}`)}: ${T(`${R * R}C^2`)}</div>
        <div class="line" style="color:var(--muted)">${n} ReLU${n > 1 ? 's' : ''} in between instead of one</div>`);
      Px.draw();
    }
    upd();
    return { reset() { n = 2; d = 1; nS.set(n); dS.set(d); upd(); }, state: () => ({ n, d, R: rf(n, 3, d), stacked: 9 * n, single: rf(n, 3, d) ** 2 }) };
  },
};

export default { 'conv': convViz, 'pool': poolViz, 'shapes': shapesViz, 'receptive': receptive };
