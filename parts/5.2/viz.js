// Part 5.2 Recurrent Neural Networks — interactive visuals: the H->E->L->L->O forward pass step by step with the
// notes' pretrained U, W, V; BPTT run backward on the same example (local vs future part of g_t, and the shared
// gradient sums); and the vanilla-vs-GRU gradient multiplier of the notes' T = 10 example.
// Every default reproduces the notes' numbers (scripts/check/5_2.py).
import { Chart, COL } from '../../src/viz/plane.js';
import { Pix, txt, rrect, line } from '../../src/viz/pix.js';
import { el, T, fmt, matTex, vecTex, seg, slider, buttons, readout, legend } from '../../src/viz/ui.js';

const H = (f, h) => { f.stage.style.height = h; };
const MONO = '600 11.5px "JetBrains Mono", monospace';
const SMALL = '500 10.5px "JetBrains Mono", monospace';
const f4 = x => x.toFixed(4);
const v4 = v => `\\begin{bmatrix}${v.map(x => (Math.abs(x) < 5e-5 ? 0 : x).toFixed(4)).join('\\\\')}\\end{bmatrix}`;

// ---------------------------------------------------------------------------------------------------------------
// the notes' worked example (5.2.3)
export const VOC = ['H', 'E', 'L', 'O'];
export const EX = {
  U: [[0.2870, 0.8461, 0.5724, 0.4868], [0.9029, 0.8715, 0.6911, 0.1899], [0.5375, 0.0922, 0.5582, 0.4915]],
  w: 0.4270, bs: 0.567001,
  V: [[0.3717, 0.9748, 0.8300], [0.3914, 0.2826, 0.6598], [0.6499, 0.0982, 0.3343], [0.9127, 0.3258, 0.9531]],
  inp: [0, 1, 2, 2], tgt: [1, 2, 2, 3],
};
const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
const mv = (M, v) => M.map(r => r.reduce((s, a, j) => s + a * v[j], 0));
const mtv = (M, v) => M[0].map((_, j) => M.reduce((s, r, i) => s + r[j] * v[i], 0));

/** forward pass with W = w I; returns per-step a, s, y, p, loss */
export function forward(w = EX.w) {
  let s = [0, 0, 0]; const st = [];
  for (let t = 0; t < EX.inp.length; t++) {
    const ux = EX.U.map(r => r[EX.inp[t]]), ws = s.map(v => w * v);
    const a = ux.map((v, i) => v + ws[i] + EX.bs), sn = a.map(Math.tanh), y = mv(EX.V, sn), p = softmax(y);
    st.push({ ux, ws, a, s: sn, y, p, loss: -Math.log(p[EX.tgt[t]]), pred: p.indexOf(Math.max(...p)) });
    s = sn;
  }
  return st;
}
/** BPTT on L = sum of the four losses: r_t, local V^T r_t, future W^T delta_{t+1}, g_t, delta_t, and the shared sums */
export function bptt(w = EX.w) {
  const F = forward(w), n = F.length, out = Array(n);
  let dNext = [0, 0, 0];
  for (let t = n - 1; t >= 0; t--) {
    const r = F[t].p.map((v, k) => v - (k === EX.tgt[t] ? 1 : 0));
    const loc = mtv(EX.V, r), fut = dNext.map(v => w * v), g = loc.map((v, i) => v + fut[i]);
    const d = g.map((v, i) => v * (1 - F[t].s[i] ** 2));
    out[t] = { r, loc, fut, g, d }; dNext = d;
  }
  const dW = [0, 1, 2].map(i => [0, 1, 2].map(j => out.reduce((s, o, t) => s + o.d[i] * (t ? F[t - 1].s[j] : 0), 0)));
  const dU = [0, 1, 2].map(i => [0, 1, 2, 3].map(k => out.reduce((s, o, t) => s + o.d[i] * (EX.inp[t] === k ? 1 : 0), 0)));
  const db = [0, 1, 2].map(i => out.reduce((s, o) => s + o.d[i], 0));
  return { F, B: out, dW, dU, db };
}
const nrm = v => Math.hypot(...v);

// ---------------------------------------------------------------------------------------------------------------
const helloViz = {
  title: 'H $\\to$ E $\\to$ L $\\to$ L $\\to$ O: the forward pass one time step at a time',
  mount(f) {
    H(f, 'clamp(340px, 44vw, 420px)');
    let w = EX.w, shown = 1;
    const Px = new Pix(f.stage);
    Px.render = (g, W, Hh) => {
      const F = forward(w), L0 = Math.min(64, W * 0.13), cw = (W - L0 - 8) / 4, cx = t => L0 + cw * (t + 0.5);
      const yX = Hh * 0.1, yS = Hh * 0.36, hS = Hh * 0.13, yP = Hh * 0.84, hP = Hh * 0.26;
      txt(g, 'x_t', L0 * 0.45, yX, { color: COL.span, font: MONO });
      txt(g, 's_t', L0 * 0.45, yS, { color: COL.eig, font: MONO });
      txt(g, 'p̂_t', L0 * 0.45, yP - hP / 2, { color: COL.c2, font: MONO });
      line(g, L0, yS, W - 8, yS, 'rgba(232,236,248,.12)', 1);
      for (let t = 0; t < 4; t++) {
        const on = t < shown, cur = t === shown - 1, x = cx(t), bw = Math.min(16, cw * 0.13);
        g.globalAlpha = on ? 1 : 0.18;
        rrect(g, x - 18, yX - 13, 36, 26, 6, 'rgba(124,196,255,.14)', cur ? COL.span : 'rgba(124,196,255,.5)', cur ? 2 : 1.2);
        txt(g, VOC[EX.inp[t]], x, yX, { color: COL.ink, font: '700 14px "JetBrains Mono", monospace' });
        line(g, x, yX + 14, x, yS - hS - 8, 'rgba(124,196,255,.45)', 1.2);
        txt(g, 'U', x + 9, (yX + yS - hS) / 2, { color: COL.muted, font: SMALL });
        const s = F[t].s;
        for (let i = 0; i < 3; i++) {
          const bx = x + (i - 1) * (bw + 4) - bw / 2, v = s[i];
          rrect(g, bx, v >= 0 ? yS - v * hS : yS, bw, Math.abs(v) * hS, 2, 'rgba(255,200,87,.75)', null);
        }
        if (t < 3) {
          const x0 = x + 2 * bw + 6, x1 = cx(t + 1) - 2 * bw - 6;
          line(g, x0, yS - hS - 4, x1, yS - hS - 4, 'rgba(255,200,87,.6)', 1.4);
          txt(g, '▸', x1, yS - hS - 4, { color: COL.eig, font: '700 11px sans-serif', halo: false });
          txt(g, 'W', (x0 + x1) / 2, yS - hS - 14, { color: COL.muted, font: SMALL });
        }
        line(g, x, yS + hS + 6, x, yP - hP - 14, 'rgba(255,122,89,.4)', 1.2);
        txt(g, 'V', x + 9, (yS + hS + yP - hP - 8) / 2, { color: COL.muted, font: SMALL });
        const p = F[t].p, pw = Math.min(18, cw * 0.15);
        for (let k = 0; k < 4; k++) {
          const bx = x + (k - 1.5) * (pw + 4) - pw / 2, tg = k === EX.tgt[t], am = k === F[t].pred;
          rrect(g, bx, yP - p[k] / 0.5 * hP, pw, p[k] / 0.5 * hP, 2, am ? 'rgba(255,122,89,.85)' : 'rgba(255,122,89,.35)', tg ? COL.c1 : null, 1.6);
          txt(g, VOC[k], bx + pw / 2, yP + 10, { color: tg ? COL.c1 : COL.muted, font: SMALL });
        }
        txt(g, cw < 120 ? F[t].loss.toFixed(4) : `ℓ${'₁₂₃₄'[t]} = ${F[t].loss.toFixed(4)}`, x, Hh - 10, { color: cur ? COL.ink : COL.muted, font: SMALL });
        g.globalAlpha = 1;
      }
    };
    const stepB = buttons(f.side, [{ label: 'next step', pri: true, on: () => { shown = shown % 4 + 1; upd(); } }, { label: 'all four', on: () => { shown = 4; upd(); } }]);
    const wS = slider(f.side, { label: '$W = w\\,I$', min: 0, max: 1.5, step: 0.001, value: w, fmt: v => v.toFixed(3) }, v => { w = v; upd(); });
    legend(f.side, [['rgba(255,122,89,.85)', 'prediction (largest $\\hat{\\mathbf p}_t$)'], [COL.c1, 'target']]);
    const ro = readout(f.side);
    function upd() {
      const F = forward(w), t = shown - 1, S = F[t], sp = t ? F[t - 1].s : [0, 0, 0];
      stepB[0].innerHTML = shown === 4 ? 'back to step 1' : 'next step';
      ro(`<div class="line">${T(`t=${shown}`)}: input ${VOC[EX.inp[t]]}, target ${VOC[EX.tgt[t]]}</div>
        <div class="line">${T(`\\mathbf a_${shown}=${v4(S.ux)}+${v4(S.ws)}+${v4([EX.bs, EX.bs, EX.bs])}=${v4(S.a)}`)}</div>
        <div class="line">${T(`\\mathbf s_${shown}=\\tanh(\\mathbf a_${shown})=${v4(S.s)}`)}</div>
        <div class="line">${T(`\\hat{\\mathbf p}_${shown}^T=[${S.p.map(f4).join(', ')}]`)}</div>
        <div class="line">${T(`\\ell_${shown}=-\\log\\hat{\\mathbf p}_${shown}[\\text{${VOC[EX.tgt[t]]}}]=${S.loss.toFixed(6)}`)}</div>
        <div class="line">${T(`L=\\sum_t\\ell_t=${F.reduce((s, q) => s + q.loss, 0).toFixed(6)}`)}</div>`);
      void sp; Px.draw();
    }
    upd();
    return { reset() { w = EX.w; shown = 1; wS.set(w); upd(); }, state: () => ({ w, shown, steps: forward(w).map(q => ({ a: q.a, s: q.s, p: q.p, loss: q.loss, pred: VOC[q.pred] })) }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
const bpttViz = {
  title: 'BPTT on the same example: $\\mathbf g_t = V^T\\mathbf r_t + W^T\\boldsymbol\\delta_{t+1}$, from $t=4$ back to $t=1$',
  mount(f) {
    H(f, 'clamp(320px, 42vw, 390px)');
    let w = EX.w, upto = 4;
    const C = new Chart(f.stage, { x: [0.4, 4.6], y: [0, 1], pad: [34, 16, 34, 44], xticks: [1, 2, 3, 4].map(t => [t, `t = ${t}`]), ylabel: '‖·‖' });
    C.render = (g, c) => {
      const { B } = bptt(w);
      for (let t = 1; t <= 4; t++) {
        const o = B[t - 1], on = t >= upto, a = on ? 1 : 0.15;
        g.globalAlpha = a;
        c.rect(t - 0.36, 0, t - 0.13, nrm(o.loc), 'rgba(255,122,89,.7)', COL.c2);
        c.rect(t - 0.11, 0, t + 0.12, nrm(o.fut), 'rgba(255,200,87,.7)', COL.eig);
        c.rect(t + 0.14, 0, t + 0.37, nrm(o.d), 'rgba(178,140,255,.7)', COL.free);
        if (on) {
          c.label([t + 0.255, nrm(o.d)], nrm(o.d).toFixed(3), COL.free, { dy: -9, align: 'center', font: '500 9.5px "JetBrains Mono", monospace' });
          if (t < 4) c.arrow([t + 0.75, c.o.y[1] * 0.9], [t + 0.25, c.o.y[1] * 0.9], COL.eig, { lw: 1.4, head: 8 });
        }
        g.globalAlpha = 1;
      }
      c.label([2.5, c.o.y[1]], 'gradient flows backward', COL.eig, { dy: 2, align: 'center', font: SMALL });
    };
    buttons(f.side, [{ label: 'one step back', pri: true, on: () => { upto = upto > 1 ? upto - 1 : 4; upd(); } }, { label: 'all steps', on: () => { upto = 1; upd(); } }]);
    const wS = slider(f.side, { label: '$W = w\\,I$', min: 0, max: 1.5, step: 0.001, value: w, fmt: v => v.toFixed(3) }, v => { w = v; upd(); });
    legend(f.side, [[COL.c2, '$\\lVert V^T\\mathbf r_t\\rVert$ (local)'], [COL.eig, '$\\lVert W^T\\boldsymbol\\delta_{t+1}\\rVert$ (future)'], [COL.free, '$\\lVert\\boldsymbol\\delta_t\\rVert$']]);
    const ro = readout(f.side);
    function upd() {
      const R = bptt(w), t = upto, o = R.B[t - 1], s = R.F[t - 1].s;
      const done = upto === 1, mx = Math.max(...R.B.flatMap(q => [nrm(q.loc), nrm(q.fut), nrm(q.d)]));
      C.o.y = [0, Math.max(0.8, mx * 1.35)];
      ro(`<div class="line">${T(`\\mathbf r_${t}=\\hat{\\mathbf p}_${t}-\\mathbf p_${t}=${v4(o.r)}`)}</div>
        <div class="line">${T(`\\mathbf g_${t}=${v4(o.loc)}+${v4(o.fut)}=${v4(o.g)}`)}</div>
        <div class="line">${T(`\\phi'(\\mathbf a_${t})=1-\\mathbf s_${t}^2=${v4(s.map(v => 1 - v * v))}`)}</div>
        <div class="line">${T(`\\boldsymbol\\delta_${t}=\\mathbf g_${t}\\odot\\phi'(\\mathbf a_${t})=${v4(o.d)}`)}</div>
        ${done ? `<div class="line">${T(`\\frac{\\partial L}{\\partial W}=\\sum_t\\boldsymbol\\delta_t\\mathbf s_{t-1}^T=${matTex(R.dW, 3)}`)}</div>
        <div class="line">${T(`\\frac{\\partial L}{\\partial\\mathbf b_s}=\\sum_t\\boldsymbol\\delta_t=${vecTex(R.db, 3)}`)}</div>` : ''}`);
      C.draw();
    }
    upd();
    return { reset() { w = EX.w; upto = 4; wS.set(w); upd(); }, state: () => { const R = bptt(w); return { w, upto, r1: R.B[0].r, delta: R.B.map(o => o.d), g: R.B.map(o => o.g), dW: R.dW, db: R.db }; } };
  },
};

// ---------------------------------------------------------------------------------------------------------------
// the notes' scalar example (5.2.9): T = 10, vanilla multiplier w*alpha, GRU g = (1 - z) + z*alpha*w_h*r
export const vanG = (w, a) => w * a;
export const gruG = (z, r, wh, a) => (1 - z) + z * a * wh * r;
const gruViz = {
  title: 'Vanilla RNN vs GRU: how much of $\\partial L/\\partial s_T$ reaches $s_t$',
  mount(f) {
    H(f, 'clamp(310px, 40vw, 380px)');
    const P0 = { w: 0.8, a: 0.25, z: 0.1, r: 0, wh: 1 };
    let P = { ...P0 }, logY = true;
    const Tn = 10;
    const C = new Chart(f.stage, { x: [0.5, 10.5], y: [-7.5, 0.4], pad: [16, 16, 34, 52], xticks: Array.from({ length: 10 }, (_, i) => i + 1), xlabel: 't' });
    const setAxis = () => {
      if (logY) { C.o.y = [-7.5, 0.4]; C.o.yticks = [0, -1, -2, -3, -4, -5, -6, -7].map(k => [k, k ? `1e${k}` : '1']); }
      else { C.o.y = [0, 1.08]; C.o.yticks = [0, 0.25, 0.5, 0.75, 1].map(v => [v, String(v)]); }
    };
    const Y = v => (logY ? Math.log10(Math.max(v, 1e-30)) : v);
    C.render = (g, c) => {
      const gv = vanG(P.w, P.a), gg = gruG(P.z, P.r, P.wh, P.a);
      const series = [[gv, COL.c2, 'vanilla'], [gg, COL.c1, 'GRU']];
      for (const [m, col] of series) {
        const pts = Array.from({ length: Tn }, (_, i) => [i + 1, Y(m ** (Tn - 1 - i))]).filter(p => p[1] >= c.o.y[0] - 0.01);
        c.path(pts, col, { lw: 2.2 });
        for (const p of pts) c.dot(p, 3.5, col);
      }
      const v1 = gv ** 9, g1 = gg ** 9;
      if (Y(v1) >= c.o.y[0]) c.label([1, Y(v1)], v1.toExponential(2), COL.c2, { dx: 10, dy: logY ? 14 : 10, font: SMALL });
      c.label([1, Y(g1)], g1 < 1e-3 ? g1.toExponential(2) : g1.toFixed(3), COL.c1, { dx: 8, dy: -10, font: SMALL });
    };
    const pre = seg(f.side, [{ label: 'Case 1: $z=0.10,\\ r=0$', value: 1 }, { label: 'Case 2: $z=0.3,\\ r=1$', value: 2 }], v => { P = v === 1 ? { ...P0 } : { ...P0, z: 0.3, r: 1, wh: 1 }; sync(); upd(); }, 1);
    const S = {
      w: slider(f.side, { label: '$w$', min: 0, max: 4, step: 0.01, value: P.w, fmt: v => v.toFixed(2) }, v => { P.w = v; upd(); }),
      a: slider(f.side, { label: '$\\alpha$', min: 0, max: 1, step: 0.01, value: P.a, fmt: v => v.toFixed(2) }, v => { P.a = v; upd(); }),
      z: slider(f.side, { label: '$z$', min: 0, max: 1, step: 0.01, value: P.z, fmt: v => v.toFixed(2) }, v => { P.z = v; upd(); }),
      r: slider(f.side, { label: '$r$', min: 0, max: 1, step: 0.01, value: P.r, fmt: v => v.toFixed(2) }, v => { P.r = v; upd(); }),
      wh: slider(f.side, { label: '$w_h$', min: 0, max: 4, step: 0.01, value: P.wh, fmt: v => v.toFixed(2) }, v => { P.wh = v; upd(); }),
    };
    const sync = () => Object.keys(S).forEach(k => S[k].set(P[k]));
    const sc = seg(f.side, [{ label: 'log scale', value: true }, { label: 'linear', value: false }], v => { logY = v; setAxis(); upd(); }, true);
    legend(f.side, [[COL.c2, 'vanilla $(w\\alpha)^{T-t}$'], [COL.c1, 'GRU $g^{T-t}$']]);
    const ro = readout(f.side);
    function upd() {
      const gv = vanG(P.w, P.a), gg = gruG(P.z, P.r, P.wh, P.a);
      ro(`<div class="line">${T(`w\\alpha=${fmt(P.w, 2)}(${fmt(P.a, 2)})=${fmt(gv, 4)}`)}</div>
        <div class="line">${T(`g\\approx(1-${fmt(P.z, 2)})+${fmt(P.z, 2)}(${fmt(P.a, 2)})(${fmt(P.wh, 2)})(${fmt(P.r, 2)})=${fmt(gg, 4)}`)}</div>
        <div class="line">${T(`t=1:\\ (${fmt(gv, 4)})^9=${gv ** 9 < 1e-3 ? (gv ** 9).toExponential(2).replace(/e([-+]\d+)/, '\\times10^{$1}') : (gv ** 9).toFixed(3)}`)}</div>
        <div class="line">${T(`t=1:\\ (${fmt(gg, 4)})^9=${gg ** 9 < 1e-3 ? (gg ** 9).toExponential(2).replace(/e([-+]\d+)/, '\\times10^{$1}') : (gg ** 9).toFixed(3)}`)}</div>`);
      C.draw();
    }
    setAxis(); upd();
    return { reset() { P = { ...P0 }; logY = true; pre.set(1); sc.set(true); sync(); setAxis(); upd(); }, state: () => { const gv = vanG(P.w, P.a), gg = gruG(P.z, P.r, P.wh, P.a); return { ...P, vanilla: gv, gru: gg, van1: gv ** 9, gru1: gg ** 9 }; }, preset(k) { P = k === 1 ? { ...P0 } : { ...P0, z: 0.3, r: 1, wh: 1 }; pre.set(k); sync(); upd(); } };
  },
};

export default { 'hello-rnn': helloViz, 'bptt-hello': bpttViz, 'gru-vs-vanilla': gruViz };
