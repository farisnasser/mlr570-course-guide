// Part 4.2 Neural Networks — interactive visuals: softmax + cross-entropy on draggable logits, the lecture-style
// 2->2->2 forward/backward pass stage by stage, activation derivatives and vanishing products, variance propagation
// under He / Xavier initialization, and a real 2->8->8->2 ReLU network trained on XOR in the browser.
// Every default reproduces the notes' numbers (scripts/check/4_2.py).
import { Chart, COL, FONT } from '../../src/viz/plane.js';
import { Pix, txt, rrect, line, ramp } from '../../src/viz/pix.js';
import { el, T, fmt, matTex, vecTex, seg, slider, buttons, readout, legend } from '../../src/viz/ui.js';
import { rng, gauss } from '../../src/viz/stats.js';

const H = (f, h) => { f.stage.style.height = h; };
const MONO = '600 11.5px "JetBrains Mono", monospace';
function split(f, titles) {
  const sp = el('div', 'split'); f.stage.appendChild(sp);
  return titles.map(t => { const d = el('div'); sp.appendChild(d); if (t) d.appendChild(el('div', 'stage-t', t)); return d; });
}
export const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
const f3 = x => x.toFixed(3);
const CLS = ['#5fe0b0', '#ff7a59', '#7cc4ff'];

// ---------------------------------------------------------------------------------------------------------------
const softmaxViz = {
  title: 'Softmax and cross-entropy: drag the logits',
  mount(f) {
    H(f, 'clamp(290px, 40vw, 350px)');
    const [hl, hr] = split(f, [`logits ${T('\\mathbf z')} (drag the bars)`, `${T('\\mathbf o')}, ${T('\\mathbf p')} and ${T('\\boldsymbol\\delta=\\mathbf o-\\mathbf p')}`]);
    let K = 2, z = [2, 1, 0], tr = 0;
    const A = new Chart(hl, { x: [-0.6, 2.6], y: [-4, 4], pad: [28, 12, 24, 34], xticks: [] });
    const B = new Chart(hr, { x: [-0.6, 2.6], y: [-1, 1], pad: [28, 12, 24, 34], xticks: [] });
    for (let k = 0; k < 3; k++) A.handle({ get: () => [k, z[k]], set: p => { z[k] = Math.round(p[1] * 20) / 20; upd(); }, color: CLS[k], visible: () => k < K });
    A.render = () => { for (let k = 0; k < K; k++) { A.rect(k - 0.28, 0, k + 0.28, z[k], CLS[k] + '55', CLS[k]); A.label([k, -4], `z${'₁₂₃'[k]}`, CLS[k], { dy: 12, align: 'center' }); } };
    B.render = () => {
      const o = softmax(z.slice(0, K));
      for (let k = 0; k < K; k++) {
        B.rect(k - 0.32, 0, k - 0.02, o[k], CLS[k]); B.label([k - 0.17, o[k]], f3(o[k]), COL.ink, { dy: -9, align: 'center', font: '600 10.5px "JetBrains Mono", monospace' });
        const d = o[k] - (k === tr ? 1 : 0); B.rect(k + 0.02, 0, k + 0.32, d, 'rgba(178,140,255,.55)', COL.free);
        if (k === tr) B.rect(k - 0.34, 0, k - 0.0, 1, null, 'rgba(232,236,248,.6)');
        B.label([k, -1], `class ${k + 1}`, CLS[k], { dy: 12, align: 'center', font: '500 10.5px "JetBrains Mono", monospace' });
      }
    };
    const kS = seg(f.side, [{ label: '$K=2$', value: 2 }, { label: '$K=3$', value: 3 }], v => { K = v; if (tr >= K) tr = 0; tS.set(tr); upd(); }, K);
    const tS = seg(f.side, [{ label: 'true class 1', value: 0 }, { label: 'true class 2', value: 1 }, { label: 'true class 3', value: 2 }], v => { tr = Math.min(v, K - 1); tS.set(tr); upd(); }, tr);
    buttons(f.side, [{ label: 'gradient step on z', pri: true, on: () => { const o = softmax(z.slice(0, K)); for (let k = 0; k < K; k++) z[k] = +(z[k] - (o[k] - (k === tr ? 1 : 0))).toFixed(4); upd(); } }, { label: 'add 3 to every logit', on: () => { for (let k = 0; k < K; k++) z[k] = Math.min(4, z[k] + 3); upd(); } }]);
    legend(f.side, [['rgba(232,236,248,.6)', 'outline: $\\mathbf p$ (one-hot target)'], [COL.free, '$\\boldsymbol\\delta^{(2)}=\\mathbf o-\\mathbf p$']]);
    const ro = readout(f.side);
    function upd() {
      const zz = z.slice(0, K), o = softmax(zz), L = -Math.log(o[tr]);
      let jac = '';
      if (K === 2) jac = `<div class="line">${T(`J=\\begin{bmatrix}${f3(o[0] * (1 - o[0]))}&${f3(-o[0] * o[1])}\\\\${f3(-o[1] * o[0])}&${f3(o[1] * (1 - o[1]))}\\end{bmatrix}`)}</div>`;
      ro(`<div class="line">${T(`\\mathbf z=(${zz.map(v => fmt(v, 2)).join(',\\ ')})`)} → ${T(`\\mathbf o=(${o.map(f3).join(',\\ ')})`)}</div>
        <div class="line">${T(`L=-\\ln o_{${tr + 1}}=${f3(L)}`)}</div>
        <div class="line">${T(`\\boldsymbol\\delta=(${o.map((v, k) => f3(v - (k === tr ? 1 : 0))).join(',\\ ')})`)}</div>${jac}`);
      A.draw(); B.draw();
    }
    upd();
    return { reset() { K = 2; z = [2, 1, 0]; tr = 0; kS.set(2); tS.set(0); upd(); }, state: () => { const o = softmax(z.slice(0, K)); return { z: z.slice(0, K), o, L: -Math.log(o[tr]), delta: o.map((v, k) => v - (k === tr ? 1 : 0)) }; } };
  },
};

// ---------------------------------------------------------------------------------------------------------------
// the notes' 2->2->2 example: x = (1, 2), ReLU hidden, softmax output, true class 2
export const EX = { x: [1, 2], W1: [[1, -1], [0.5, 1]], b1: [0, -1], W2: [[1, 1], [-1, 0]], b2: [0.5, 0], p: [0, 1] };
const mv = (M, v) => M.map(r => r.reduce((s, a, j) => s + a * v[j], 0));
export function passes(P) {
  const z1 = mv(P.W1, P.x).map((v, i) => v + P.b1[i]), a1 = z1.map(v => Math.max(0, v));
  const z2 = mv(P.W2, a1).map((v, i) => v + P.b2[i]), o = softmax(z2), L = -P.p.reduce((s, q, k) => s + (q ? q * Math.log(o[k]) : 0), 0);
  const d2 = o.map((v, k) => v - P.p[k]), gW2 = d2.map(d => a1.map(a => d * a));
  const back = [0, 1].map(j => d2.reduce((s, d, i) => s + d * P.W2[i][j], 0)), fp = z1.map(v => (v > 0 ? 1 : 0));
  const d1 = back.map((v, j) => v * fp[j]), gW1 = d1.map(d => P.x.map(x => d * x));
  return { z1, a1, z2, o, L, d2, gW2, gb2: d2, back, fp, d1, gW1, gb1: d1 };
}
const backprop = {
  title: 'Forward pass, then backprop stage by stage (the $2\\to2\\to2$ example)',
  mount(f) {
    H(f, 'clamp(320px, 42vw, 400px)');
    let P = JSON.parse(JSON.stringify(EX)), st = 'F', steps = 0;
    const eta = 0.5;
    const Px = new Pix(f.stage);
    const STAGES = [['F', 'forward'], ['A', 'A: δ⁽²⁾'], ['B', 'B: ∇W⁽²⁾'], ['D', 'D: W⁽²⁾ᵀδ⁽²⁾'], ['E', 'E: δ⁽¹⁾'], ['Fb', 'F: ∇W⁽¹⁾']];
    Px.render = (g, w, h) => {
      const r = passes(P), X = [w * 0.12, w * 0.45, w * 0.8], Y = [h * 0.33, h * 0.7], R = Math.min(26, w * 0.05);
      const on = s => STAGES.findIndex(q => q[0] === st) >= STAGES.findIndex(q => q[0] === s);
      const back = st !== 'F';
      // edges
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
        const hi = (st === 'Fb' || st === 'E') && r.d1[i] !== 0;
        line(g, X[0] + R, Y[j], X[1] - R, Y[i], hi ? COL.free : 'rgba(124,196,255,.45)', hi ? 2.2 : 1.4);
        const mx = X[0] + (X[1] - X[0]) * (j === i ? 0.32 : 0.62), my = Y[j] + (Y[i] - Y[j]) * (j === i ? 0.32 : 0.62);
        txt(g, st === 'Fb' ? f3(r.gW1[i][j]) : fmt(P.W1[i][j], 3), mx, my - 9, { font: '600 10.5px "JetBrains Mono", monospace', color: st === 'Fb' ? COL.free : COL.span });
      }
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
        const hi = st === 'B' || st === 'D';
        line(g, X[1] + R, Y[j], X[2] - R, Y[i], hi && (st === 'D' || r.a1[j] !== 0) ? COL.free : 'rgba(124,196,255,.45)', hi ? 2.2 : 1.4);
        const mx = X[1] + (X[2] - X[1]) * (j === i ? 0.32 : 0.62), my = Y[j] + (Y[i] - Y[j]) * (j === i ? 0.32 : 0.62);
        txt(g, st === 'B' ? f3(r.gW2[i][j]) : fmt(P.W2[i][j], 3), mx, my - 9, { font: '600 10.5px "JetBrains Mono", monospace', color: st === 'B' ? COL.free : COL.span });
      }
      const node = (x, y, top, bot, col, dim) => { g.save(); g.globalAlpha = dim ? 0.45 : 1; g.beginPath(); g.arc(x, y, R, 0, 7); g.fillStyle = 'rgba(15,19,36,.95)'; g.fill(); g.strokeStyle = col; g.lineWidth = 2; g.stroke(); g.restore(); txt(g, top, x, y - 5, { font: '600 11px "JetBrains Mono", monospace', color: col }); if (bot) txt(g, bot, x, y + 9, { font: '500 9.5px "JetBrains Mono", monospace', color: COL.muted }); };
      for (let j = 0; j < 2; j++) node(X[0], Y[j], `x${'₁₂'[j]}=${fmt(P.x[j], 2)}`, '', COL.c1);
      for (let i = 0; i < 2; i++) {
        const dead = r.a1[i] === 0;
        node(X[1], Y[i], `a=${fmt(r.a1[i], 3)}`, `z=${fmt(r.z1[i], 3)}`, dead ? COL.nul : COL.eig, dead && back);
        if (st === 'D' || st === 'E' || st === 'Fb') txt(g, st === 'D' ? `∂L/∂a=${f3(r.back[i])}` : `δ⁽¹⁾=${f3(r.d1[i])}`, X[1], Y[i] + R + 13, { font: '600 10.5px "JetBrains Mono", monospace', color: COL.free });
        if (st === 'E' && dead) txt(g, "f'(z)=0: gate closed", X[1], Y[i] - R - 10, { font: '500 10px "JetBrains Mono", monospace', color: COL.nul });
      }
      for (let k = 0; k < 2; k++) {
        node(X[2], Y[k], `o=${f3(r.o[k])}`, `z=${fmt(r.z2[k], 3)}`, CLS[k]);
        txt(g, `p=${P.p[k]}`, X[2] + R + 26, Y[k] - 6, { font: '500 10.5px "JetBrains Mono", monospace', color: COL.muted });
        if (back) txt(g, `δ⁽²⁾=${f3(r.d2[k])}`, X[2], Y[k] + R + 13, { font: '600 10.5px "JetBrains Mono", monospace', color: COL.free });
      }
      txt(g, `L = ${f3(r.L)}`, X[2], h * 0.1, { font: '700 13px "JetBrains Mono", monospace', color: COL.nul });
      txt(g, 'input', X[0], h * 0.1, { color: COL.faint, font: '500 11px Sora, system-ui, sans-serif' }); txt(g, 'hidden (ReLU)', X[1], h * 0.1, { color: COL.faint, font: '500 11px Sora, system-ui, sans-serif' });
      if (back) { g.save(); g.strokeStyle = 'rgba(178,140,255,.6)'; g.setLineDash([6, 5]); g.lineWidth = 1.6; g.beginPath(); g.moveTo(w * 0.9, h * 0.93); g.lineTo(w * 0.1, h * 0.93); g.stroke(); g.restore(); txt(g, 'backprop: right to left', w / 2, h * 0.93, { color: COL.free, font: '500 10.5px "JetBrains Mono", monospace' }); }
    };
    const sS = seg(f.side, STAGES.map(([v, l]) => ({ label: l, value: v })), v => { st = v; upd(); }, st);
    const cS = seg(f.side, [{ label: 'true class 1', value: 0 }, { label: 'true class 2', value: 1 }], v => { P.p = v ? [0, 1] : [1, 0]; upd(); }, 1);
    buttons(f.side, [{ label: `SGD step, η = ${eta}`, pri: true, on: () => {
      const r = passes(P);
      P.W2 = P.W2.map((row, i) => row.map((wv, j) => wv - eta * r.gW2[i][j])); P.b2 = P.b2.map((b, i) => b - eta * r.gb2[i]);
      P.W1 = P.W1.map((row, i) => row.map((wv, j) => wv - eta * r.gW1[i][j])); P.b1 = P.b1.map((b, i) => b - eta * r.gb1[i]); steps++; upd();
    } }]);
    const ro = readout(f.side);
    function upd() {
      const r = passes(P), M = (A, d = 3) => matTex(A, d), V = (v, d = 3) => vecTex(v, d);
      const lines = {
        F: [`\\mathbf z^{(1)}=${V(r.z1)},\\quad \\mathbf a^{(1)}=${V(r.a1)}`, `\\mathbf z^{(2)}=${V(r.z2)},\\quad \\mathbf o=${V(r.o)}`],
        A: [`\\boldsymbol\\delta^{(2)}=\\mathbf o-\\mathbf p=${V(r.d2)}`],
        B: [`\\nabla_{W^{(2)}}L=\\boldsymbol\\delta^{(2)}(\\mathbf a^{(1)})^T=${M(r.gW2)}`],
        D: [`(W^{(2)})^T\\boldsymbol\\delta^{(2)}=${V(r.back)}`],
        E: [`f'(\\mathbf z^{(1)})=${V(r.fp, 0)},\\quad \\boldsymbol\\delta^{(1)}=${V(r.d1)}`],
        Fb: [`\\nabla_{W^{(1)}}L=\\boldsymbol\\delta^{(1)}\\mathbf x^T=${M(r.gW1)}`],
      };
      ro(lines[st].map(t => `<div class="line">${T(t)}</div>`).join('') + `<div class="line" style="color:var(--muted)">${steps ? `${steps} SGD step${steps > 1 ? 's' : ''} taken: ` : ''}${T(`L=${f3(r.L)}`)}</div>`);
      Px.draw();
    }
    upd();
    return { reset() { P = JSON.parse(JSON.stringify(EX)); st = 'F'; steps = 0; sS.set('F'); cS.set(1); upd(); }, state: () => passes(P) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
const sig = z => 1 / (1 + Math.exp(-z));
export const ACT = {
  sigmoid: { f: sig, d: z => sig(z) * (1 - sig(z)), name: 'sigmoid' },
  tanh: { f: Math.tanh, d: z => 1 - Math.tanh(z) ** 2, name: 'tanh' },
  relu: { f: z => Math.max(0, z), d: z => (z > 0 ? 1 : 0), name: 'ReLU' },
  leaky: { f: z => (z > 0 ? z : 0.1 * z), d: z => (z > 0 ? 1 : 0.1), name: 'leaky ReLU' },
};
const activ = {
  title: 'Activation derivatives, and what $n$ layers multiply together',
  mount(f) {
    H(f, 'clamp(300px, 40vw, 360px)');
    const [hl, hr] = split(f, [`${T('f(z)')} and ${T("f'(z)")}`, `${T("\\log_{10}\\lvert w\\,f'(z)\\rvert^k")} for ${T('k=1..n')}`]);
    let a = 'sigmoid', z = 0, n = 10, wv = 1;
    const A = new Chart(hl, { x: [-5, 5], y: [-1.2, 1.6], xlabel: 'z', pad: [28, 12, 24, 32] });
    const B = new Chart(hr, { x: [0, 20.5], y: [-8, 3], xlabel: 'k', pad: [28, 14, 24, 34], yticks: [[-8, '1e-8'], [-6, '1e-6'], [-4, '1e-4'], [-2, '0.01'], [0, '1'], [2, '100']] });
    A.handle({ get: () => [z, ACT[a].f(z)], set: p => { z = Math.round(p[0] * 20) / 20; upd(); }, color: COL.free });
    A.render = () => {
      A.fn(x => ACT[a].f(x), COL.span, { lw: 2.6 }); A.fn(x => ACT[a].d(x), COL.eig, { lw: 2.4, dash: [6, 3] });
      A.seg([z, -1.2], [z, 1.6], 'rgba(178,140,255,.5)', { dash: [4, 4] }); A.dot([z, ACT[a].d(z)], 5, COL.eig);
    };
    B.render = () => {
      const fac = Math.abs(wv * ACT[a].d(z)), lg = Math.log10(Math.max(fac, 1e-300));
      B.seg([0, 0], [20.5, 0], 'rgba(232,236,248,.4)');
      for (let k = 1; k <= n; k++) { const v = Math.max(-8, Math.min(3, k * lg)); B.rect(k - 0.36, 0, k + 0.36, v, v < 0 ? 'rgba(255,93,115,.55)' : 'rgba(95,224,176,.55)'); }
    };
    const aS = seg(f.side, Object.keys(ACT).map(k => ({ label: ACT[k].name, value: k })), v => { a = v; upd(); }, a);
    const nS = slider(f.side, { label: 'layers $n$', min: 1, max: 20, step: 1, value: n }, v => { n = v; upd(); });
    const wS = slider(f.side, { label: 'weight factor $w$', min: 0.25, max: 2, step: 0.05, value: wv, fmt: v => v.toFixed(2) }, v => { wv = v; upd(); });
    legend(f.side, [[COL.span, '$f(z)$'], [COL.eig, "$f'(z)$ (dashed)"], [COL.free, 'drag $z$']]);
    const ro = readout(f.side);
    function upd() {
      const d = ACT[a].d(z), fac = Math.abs(wv * d), prod = fac ** n;
      const sci = v => (v === 0 ? '0' : v < 1e-3 || v > 1e4 ? v.toExponential(1).replace(/e([+-]?)(\d+)/, (_, s, e) => `\\times10^{${s === '-' ? '-' : ''}${e}}`) : fmt(v, 3));
      ro(`<div class="line">${T(`f'(${fmt(z, 2)})=${fmt(d, 3)}`)}${a === 'sigmoid' ? `, max ${T("\\sigma'(0)=0.25")}` : ''}</div>
        <div class="line">factor ${T(`\\lvert w\\,f'\\rvert=${fmt(fac, 3)}`)}, after ${T(`n=${n}`)}: ${T(`${fmt(fac, 3)}^{${n}}\\approx${sci(prod)}`)}</div>
        <div class="line" style="color:var(--muted)">${prod < 1e-3 ? 'vanishing: early layers barely hear the error' : prod > 1e3 ? 'exploding: updates blow up' : 'roughly stable'}</div>`);
      A.draw(); B.draw();
    }
    upd();
    return { reset() { a = 'sigmoid'; z = 0; n = 10; wv = 1; aS.set(a); nS.set(n); wS.set(wv); upd(); }, state: () => ({ a, z, n, w: wv, d: ACT[a].d(z), prod: Math.abs(wv * ACT[a].d(z)) ** n }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
// variance propagation: 10 layers of width 100, batch 200 of standard-normal inputs, seeded weights
export const INITS = { small: n => 0.25 / n, xavier: (n, m) => 2 / (n + m), he: n => 2 / n, big: n => 4 / n };
export function propagate(act, init, L = 10, n = 100, B = 200, seed = 8) {
  const r = rng(seed), f = act === 'relu' ? (v => (v > 0 ? v : 0)) : Math.tanh;
  let a = Array.from({ length: B }, () => Array.from({ length: n }, () => gauss(r)));
  const vz = [], va = [];
  for (let l = 0; l < L; l++) {
    const s = Math.sqrt(INITS[init](n, n)), W = Array.from({ length: n }, () => Array.from({ length: n }, () => s * gauss(r)));
    let sz = 0, sz2 = 0, sa = 0, sa2 = 0;
    a = a.map(x => W.map(row => { let z = 0; for (let j = 0; j < n; j++) z += row[j] * x[j]; sz += z; sz2 += z * z; const y = f(z); sa += y; sa2 += y * y; return y; }));
    const N = B * n; vz.push(sz2 / N - (sz / N) ** 2); va.push(sa2 / N);
  }
  return { vz, va };
}
const initViz = {
  title: 'Weight scale decides whether the signal survives 10 layers',
  mount(f) {
    H(f, 'clamp(280px, 38vw, 340px)');
    let act = 'relu', init = 'he';
    const C = new Chart(f.stage, { x: [0.3, 10.7], y: [-6, 4], xlabel: 'layer ℓ', ylabel: 'Var(z)', pad: [22, 14, 26, 44], xticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], yticks: [[-6, '1e-6'], [-4, '1e-4'], [-2, '0.01'], [0, '1'], [2, '100'], [4, '1e4']] });
    let res = propagate(act, init);
    C.render = () => {
      C.seg([0.3, 0], [10.7, 0], 'rgba(232,236,248,.4)', { dash: [4, 4] });
      res.vz.forEach((v, l) => { const y = Math.max(-6, Math.min(4, Math.log10(v))); C.rect(l + 1 - 0.32, 0, l + 1 + 0.32, y, Math.abs(y) < 0.5 ? 'rgba(95,224,176,.6)' : 'rgba(255,93,115,.55)'); C.label([l + 1, y], fmt(v, v < 0.01 ? 5 : 2), COL.ink, { dy: y >= 0 ? -9 : 11, align: 'center', font: '500 9.5px "JetBrains Mono", monospace' }); });
    };
    const aS = seg(f.side, [{ label: 'ReLU', value: 'relu' }, { label: 'tanh', value: 'tanh' }], v => { act = v; upd(); }, act);
    const iS = seg(f.side, [{ label: 'too small', value: 'small' }, { label: 'Xavier', value: 'xavier' }, { label: 'He', value: 'he' }, { label: 'too big', value: 'big' }], v => { init = v; upd(); }, init);
    const ro = readout(f.side);
    function upd() {
      res = propagate(act, init);
      const s2 = INITS[init](100, 100), fac = 100 * s2 * (act === 'relu' ? 0.5 : 1);
      ro(`<div class="line">${T(`n_{\\text{in}}=n_{\\text{out}}=100`)}, ${T(`\\sigma_w^2=${fmt(s2, 4)}`)}: ${T(`n_{\\text{in}}\\sigma_w^2=${fmt(100 * s2, 2)}`)}${act === 'relu' ? `, ${T('\\times\\tfrac12')} for ReLU ${T(`=${fmt(fac, 2)}`)}` : ''} per layer</div>
        <div class="line">${T(`\\text{Var}(z^{(1)})=${fmt(res.vz[0], 3)}`)}, ${T(`\\text{Var}(z^{(10)})=${fmt(res.vz[9], res.vz[9] < 0.01 ? 6 : 3)}`)}</div>
        <div class="line" style="color:var(--muted)">200 standard-normal inputs, real random weights (seeded)</div>`);
      C.draw();
    }
    upd();
    return { reset() { act = 'relu'; init = 'he'; aS.set(act); iS.set(init); upd(); }, state: () => ({ act, init, vz: res.vz }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
// XOR: 200 points in [-1,1]^2, y = 1 when x1 x2 < 0; 2->8->8->2 ReLU, softmax, cross-entropy, He init, SGD+momentum
export const XOR = (() => { const r = rng(5); return Array.from({ length: 200 }, () => { const x = r() * 2 - 1, y = r() * 2 - 1; return [x, y, x * y < 0 ? 1 : 0]; }); })();
export function makeNet(seed = 11, sizes = [2, 8, 8, 2]) {
  const r = rng(seed), Ws = [], bs = [];
  for (let l = 1; l < sizes.length; l++) { const s = Math.sqrt(2 / sizes[l - 1]); Ws.push(Array.from({ length: sizes[l] }, () => Array.from({ length: sizes[l - 1] }, () => s * gauss(r)))); bs.push(Array(sizes[l]).fill(0)); }
  return { Ws, bs, vW: Ws.map(W => W.map(row => row.map(() => 0))), vb: bs.map(b => b.map(() => 0)), r: rng(seed + 1000), epoch: 0 };
}
export function forward(net, x) {
  const zs = [], as = [x];
  for (let l = 0; l < net.Ws.length; l++) { const z = net.Ws[l].map((row, i) => row.reduce((s, w, j) => s + w * as[l][j], net.bs[l][i])); zs.push(z); as.push(l === net.Ws.length - 1 ? softmax(z) : z.map(v => (v > 0 ? v : 0))); }
  return { zs, as };
}
export function epoch(net, data, eta = 0.05, mu = 0.9, B = 20) {
  const idx = data.map((_, i) => i); for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(net.r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  let loss = 0;
  for (let s = 0; s < idx.length; s += B) {
    const gW = net.Ws.map(W => W.map(row => row.map(() => 0))), gb = net.bs.map(b => b.map(() => 0)), bat = idx.slice(s, s + B);
    for (const k of bat) {
      const [x1, x2, y] = data[k], { zs, as } = forward(net, [x1, x2]), Lw = net.Ws.length;
      loss -= Math.log(Math.max(1e-12, as[Lw][y]));
      let d = as[Lw].map((o, c) => o - (c === y ? 1 : 0));
      for (let l = Lw - 1; l >= 0; l--) {
        for (let i = 0; i < d.length; i++) { gb[l][i] += d[i]; for (let j = 0; j < as[l].length; j++) gW[l][i][j] += d[i] * as[l][j]; }
        if (l) d = as[l].map((_, j) => d.reduce((t, di, i) => t + di * net.Ws[l][i][j], 0) * (zs[l - 1][j] > 0 ? 1 : 0));
      }
    }
    for (let l = 0; l < net.Ws.length; l++) {
      net.Ws[l].forEach((row, i) => row.forEach((_, j) => { net.vW[l][i][j] = mu * net.vW[l][i][j] - eta * gW[l][i][j] / bat.length; row[j] += net.vW[l][i][j]; }));
      net.bs[l].forEach((_, i) => { net.vb[l][i] = mu * net.vb[l][i] - eta * gb[l][i] / bat.length; net.bs[l][i] += net.vb[l][i]; });
    }
  }
  net.epoch++;
  return loss / data.length;
}
export const accuracy = (net, data) => data.filter(([a, b, y]) => { const o = forward(net, [a, b]).as.at(-1); return (o[1] > o[0] ? 1 : 0) === y; }).length / data.length;
const xorViz = {
  title: 'A $2\\to8\\to8\\to2$ ReLU network learning XOR, live',
  mount(f) {
    H(f, 'clamp(320px, 44vw, 420px)');
    const [hl, hr] = split(f, ['', 'training loss (cross-entropy) per epoch']);
    let net = makeNet(), losses = [], running = false, view = 'out', unit = 0, raf = 0;
    const P = new Pix(hl), G = 64;
    let img = null;
    const field = () => {
      const c = document.createElement('canvas'); c.width = c.height = G; const g = c.getContext('2d'), d = g.createImageData(G, G);
      let vals = [];
      for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
        const x = -1 + 2 * (j + 0.5) / G, y = 1 - 2 * (i + 0.5) / G, { as } = forward(net, [x, y]);
        vals.push(view === 'out' ? as[3][1] : view === 'h1' ? as[1][unit] : as[2][unit]);
      }
      const mx = view === 'out' ? 1 : Math.max(1e-9, ...vals);
      vals.forEach((v, k) => {
        const t = view === 'out' ? v : v / mx, p = k * 4;
        if (view === 'out') { const c1 = [95, 224, 176], c0 = [124, 196, 255]; for (let q = 0; q < 3; q++) d.data[p + q] = Math.round(15 + (t * c1[q] + (1 - t) * c0[q] - 15) * 0.42); }
        else { d.data[p] = Math.round(15 + 240 * t * 0.9); d.data[p + 1] = Math.round(19 + 180 * t * 0.9); d.data[p + 2] = Math.round(36 + 50 * t); }
        d.data[p + 3] = 255;
      });
      g.putImageData(d, 0, 0); img = c;
    };
    P.render = (g, w, h) => {
      const s = Math.min(w, h) - 36, x0 = (w - s) / 2, y0 = 26;
      if (img) { g.imageSmoothingEnabled = true; g.drawImage(img, x0, y0, s, s); }
      line(g, x0 + s / 2, y0, x0 + s / 2, y0 + s, 'rgba(232,236,248,.25)', 1); line(g, x0, y0 + s / 2, x0 + s, y0 + s / 2, 'rgba(232,236,248,.25)', 1);
      for (const [a, b, y] of XOR) { g.beginPath(); g.arc(x0 + (a + 1) / 2 * s, y0 + (1 - b) / 2 * s, 3, 0, 7); g.fillStyle = y ? '#5fe0b0' : '#7cc4ff'; g.fill(); g.strokeStyle = 'rgba(11,14,26,.8)'; g.lineWidth = 1; g.stroke(); }
      txt(g, view === 'out' ? 'output: probability of y = 1' : `${view === 'h1' ? 'hidden layer 1' : 'hidden layer 2'}, neuron ${unit + 1} (ReLU activation)`, w / 2, 12, { font: '600 11px "JetBrains Mono", monospace', color: COL.muted });
    };
    const C = new Chart(hr, { x: [0, 150], y: [0, 0.8], xlabel: 'epoch', pad: [28, 14, 26, 38] });
    C.render = () => { if (losses.length > 1) C.path(losses.map((v, i) => [i + 1, Math.min(0.8, v)]), COL.eig, { lw: 2.2 }); };
    const tick = () => {
      if (!running) return;
      for (let k = 0; k < 3; k++) losses.push(epoch(net, XOR));
      if (net.epoch >= 150) running = false;
      upd(); if (running) raf = requestAnimationFrame(tick);
    };
    const [bTrain] = buttons(f.side, [{ label: 'train', pri: true, on: () => { if (net.epoch >= 150) return; running = !running; bTrain.textContent = running ? 'pause' : 'train'; if (running) tick(); } },
      { label: '+1 epoch', on: () => { if (net.epoch < 150) { losses.push(epoch(net, XOR)); upd(); } } },
      { label: 'new initialization', on: () => { running = false; net = makeNet(11 + Math.floor(Math.random() * 1000)); losses = []; bTrain.textContent = 'train'; upd(); } }]);
    const vS = seg(f.side, [{ label: 'output', value: 'out' }, { label: 'hidden 1', value: 'h1' }, { label: 'hidden 2', value: 'h2' }], v => { view = v; upd(); }, view);
    const uS = slider(f.side, { label: 'neuron', min: 1, max: 8, step: 1, value: 1 }, v => { unit = v - 1; upd(); });
    legend(f.side, [['#5fe0b0', '$y=1$ ($x_1x_2<0$)'], ['#7cc4ff', '$y=0$']]);
    const ro = readout(f.side);
    function upd() {
      field();
      ro(`<div class="line">epoch ${net.epoch}${losses.length ? `: loss ${T(f3(losses.at(-1)))}` : ''}, training accuracy ${T(fmt(100 * accuracy(net, XOR), 1) + '\\%')}</div>
        <div class="line" style="color:var(--muted)">He init, mini-batches of 20, momentum ${T('\\mu=0.9')}, ${T('\\eta=0.05')}</div>`);
      if (net.epoch >= 150) bTrain.textContent = 'done (150 epochs)';
      P.draw(); C.draw();
    }
    upd();
    return { reset() { running = false; cancelAnimationFrame(raf); net = makeNet(); losses = []; view = 'out'; unit = 0; vS.set('out'); uS.set(1); bTrain.textContent = 'train'; upd(); },
      state: () => ({ epoch: net.epoch, acc: accuracy(net, XOR), loss: losses.at(-1) }),
      train(n) { for (let k = 0; k < n; k++) losses.push(epoch(net, XOR)); upd(); return { epoch: net.epoch, acc: accuracy(net, XOR), loss: losses.at(-1) }; } };
  },
};

export default { 'softmax': softmaxViz, 'backprop': backprop, 'activations-viz': activ, 'init': initViz, 'xor': xorViz };
