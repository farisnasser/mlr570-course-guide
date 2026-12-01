// Part 6.2 Autoencoders — interactive visuals: a 2 -> 1 -> 2 linear autoencoder whose reconstruction error you
// minimize by turning its direction (it lands on PCA's first direction), the sparse-AE Bernoulli KL penalty, and the
// VAE reparameterization with its Gaussian KL term. Checked by scripts/check/6_2.py.
import { Chart, COL } from '../../src/viz/plane.js';
import { el, T, fmt, seg, slider, buttons, readout, legend } from '../../src/viz/ui.js';
import { rng, gauss, normPdf } from '../../src/viz/stats.js';

const H = (f, h) => { f.stage.style.height = h; };
function split(f, titles) {
  const sp = el('div', 'split'); f.stage.appendChild(sp);
  return titles.map(t => { const d = el('div'); sp.appendChild(d); if (t) d.appendChild(el('div', 'stage-t', t)); return d; });
}

function equal(C, host, xr, yr) {
  const fit = () => {
    const r = host.getBoundingClientRect(), [t, rr, b, l] = C.o.pad; if (!r.width) return;
    const W = r.width - l - rr, Hh = r.height - t - b, sc = Math.min(W / (xr[1] - xr[0]), Hh / (yr[1] - yr[0]));
    const xc = (xr[0] + xr[1]) / 2, yc = (yr[0] + yr[1]) / 2;
    C.o.x = [xc - W / sc / 2, xc + W / sc / 2]; C.o.y = [yc - Hh / sc / 2, yc + Hh / sc / 2]; C.draw();
  };
  new ResizeObserver(fit).observe(host); fit();
}

// ---------------------------------------------------------------------------------------------------------------
// centred, correlated 2D data (seeded); tied-weight linear AE with k = 1: z = w^T x, x_hat = w z, |w| = 1
export const DATA = (() => {
  const r = rng(23), X = Array.from({ length: 60 }, () => { const a = 1.6 * gauss(r), b = 0.5 * gauss(r); return [0.866 * a - 0.5 * b, 0.5 * a + 0.866 * b]; });
  const m = [X.reduce((s, p) => s + p[0], 0) / X.length, X.reduce((s, p) => s + p[1], 0) / X.length];
  return X.map(p => [p[0] - m[0], p[1] - m[1]]);
})();
export const mse = th => { const w = [Math.cos(th), Math.sin(th)]; return DATA.reduce((s, x) => { const z = w[0] * x[0] + w[1] * x[1]; return s + (x[0] - w[0] * z) ** 2 + (x[1] - w[1] * z) ** 2; }, 0) / DATA.length; };
export function pca() {
  const n = DATA.length, a = DATA.reduce((s, p) => s + p[0] * p[0], 0) / n, b = DATA.reduce((s, p) => s + p[0] * p[1], 0) / n, c = DATA.reduce((s, p) => s + p[1] * p[1], 0) / n;
  const l1 = (a + c) / 2 + Math.sqrt(((a - c) / 2) ** 2 + b * b), l2 = a + c - l1;
  return { th: Math.atan2(l1 - a, b), l1, l2 };
}
const linAE = {
  title: 'A linear autoencoder $2\\to1\\to2$ finds the PCA direction',
  mount(f) {
    H(f, 'clamp(320px, 42vw, 400px)');
    const [hl, hr] = split(f, [`${T('\\hat{\\mathbf x}=\\mathbf w\\mathbf w^T\\mathbf x')}`, 'reconstruction MSE vs angle']);
    let th = 0.0, raf = 0;
    const P = pca();
    const A = new Chart(hl, { x: [-4.2, 4.2], y: [-3.2, 3.2], pad: [26, 10, 22, 26] });
    equal(A, hl, [-4.2, 4.2], [-3.2, 3.2]);
    const B = new Chart(hr, { x: [0, Math.PI], y: [0, 3.4], xlabel: 'angle (rad)', pad: [26, 14, 26, 34], xticks: [[0, '0'], [Math.PI / 2, 'π/2'], [Math.PI, 'π']] });
    A.handle({ get: () => [3 * Math.cos(th), 3 * Math.sin(th)], set: p => { th = ((Math.atan2(p[1], p[0]) % Math.PI) + Math.PI) % Math.PI; upd(); }, color: COL.free });
    A.render = () => {
      const w = [Math.cos(th), Math.sin(th)];
      A.seg([-4.4 * Math.cos(P.th), -4.4 * Math.sin(P.th)], [4.4 * Math.cos(P.th), 4.4 * Math.sin(P.th)], 'rgba(255,200,87,.45)', { dash: [6, 5] });
      A.seg([-4.4 * w[0], -4.4 * w[1]], [4.4 * w[0], 4.4 * w[1]], COL.free, { lw: 2 });
      for (const x of DATA) { const z = w[0] * x[0] + w[1] * x[1], xh = [w[0] * z, w[1] * z]; A.seg(x, xh, 'rgba(255,93,115,.5)', { lw: 1 }); A.dot(x, 3, '#7cc4ff'); A.dot(xh, 2.2, COL.free); }
    };
    B.render = () => { B.fn(mse, '#ff5d73', { lw: 2.4 }); B.seg([P.th, 0], [P.th, 3.4], 'rgba(255,200,87,.6)', { dash: [5, 4] }); B.dot([th, mse(th)], 6, COL.free); };
    B.handle({ get: () => [th, mse(th)], set: p => { th = Math.max(0, Math.min(Math.PI, p[0])); upd(); }, color: COL.free });
    buttons(f.side, [{ label: 'gradient descent on the angle', pri: true, on: () => { cancelAnimationFrame(raf); let k = 0; const go = () => { const h = 1e-4, g = (mse(th + h) - mse(th - h)) / (2 * h); th -= 0.08 * g; upd(); if (++k < 120 && Math.abs(g) > 1e-5) raf = requestAnimationFrame(go); }; go(); } }, { label: 'w = PCA direction', on: () => { cancelAnimationFrame(raf); th = P.th; upd(); } }]);
    legend(f.side, [['#7cc4ff', 'data $\\mathbf x_i$ (centred)'], [COL.free, 'drag $\\mathbf w$; dots: $\\hat{\\mathbf x}_i$'], ['#ff5d73', 'reconstruction errors'], ['rgba(255,200,87,.8)', 'PCA first direction $U_1$']]);
    const ro = readout(f.side);
    function upd() {
      ro(`<div class="line">${T(`\\mathbf w=(${Math.cos(th).toFixed(3)},\\ ${Math.sin(th).toFixed(3)})`)}</div>
        <div class="line">${T(`\\tfrac1n\\sum_i\\|\\mathbf x_i-\\mathbf w\\mathbf w^T\\mathbf x_i\\|^2=${mse(th).toFixed(3)}`)}</div>
        <div class="line" style="color:var(--muted)">at ${T('U_1')}: ${T(`${mse(P.th).toFixed(3)}=\\lambda_2`)} (the discarded variance)</div>`);
      A.draw(); B.draw();
    }
    upd();
    return { reset() { cancelAnimationFrame(raf); th = 0; upd(); }, state: () => ({ th, mse: mse(th), pca: P, msePca: mse(P.th) }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
export const klB = (r, q) => r * Math.log(r / q) + (1 - r) * Math.log((1 - r) / (1 - q));
const sparse = {
  title: 'The sparse-AE penalty $\\text{KL}(\\rho\\,\\|\\,\\hat\\rho_j)$',
  mount(f) {
    H(f, 'clamp(270px, 36vw, 330px)');
    let rho = 0.05, rh = 0.2;
    const C = new Chart(f.stage, { x: [0, 1], y: [0, 1.6], xlabel: 'ρ̂', pad: [16, 14, 26, 36] });
    C.handle({ get: () => [rh, Math.min(1.6, klB(rho, rh))], set: p => { rh = Math.max(0.005, Math.min(0.995, Math.round(p[0] * 200) / 200)); upd(); }, color: COL.free });
    C.render = () => { C.fn(q => Math.min(1.7, klB(rho, q)), '#ff5d73', { lw: 2.6, dom: [0.002, 0.998], n: 400 }); C.seg([rho, 0], [rho, 1.6], 'rgba(95,224,176,.6)', { dash: [5, 4] }); C.label([rho, 1.55], 'ρ', '#5fe0b0', { dx: 6 }); C.seg([rh, 0], [rh, klB(rho, rh)], 'rgba(178,140,255,.5)', { dash: [3, 3] }); };
    const rS = slider(f.side, { label: 'target $\\rho$', min: 0.01, max: 0.5, step: 0.01, value: rho, fmt: v => v.toFixed(2) }, v => { rho = v; upd(); });
    legend(f.side, [['#ff5d73', '$\\text{KL}(\\rho\\|\\hat\\rho)$ (natural log)'], [COL.free, 'drag $\\hat\\rho$']]);
    const ro = readout(f.side);
    function upd() {
      ro(`<div class="line">${T(`\\text{KL}(${rho.toFixed(2)}\\,\\|\\,${rh.toFixed(3)})=${rho.toFixed(2)}\\log\\tfrac{${rho.toFixed(2)}}{${rh.toFixed(3)}}+${(1 - rho).toFixed(2)}\\log\\tfrac{${(1 - rho).toFixed(2)}}{${(1 - rh).toFixed(3)}}`)}</div>
        <div class="line">${T(`\\approx ${klB(rho, rh).toFixed(3)}`)}</div>`);
      C.draw();
    }
    upd();
    return { reset() { rho = 0.05; rh = 0.2; rS.set(rho); upd(); }, state: () => ({ rho, rh, kl: klB(rho, rh) }) };
  },
};

// ---------------------------------------------------------------------------------------------------------------
export const klG = (mu, s) => 0.5 * (mu * mu + s * s - Math.log(s * s) - 1);
const vae = {
  title: 'Reparameterization: $z=\\mu+\\sigma\\epsilon$, and the KL term',
  mount(f) {
    H(f, 'clamp(290px, 38vw, 350px)');
    let mu = 1, sg = 0.5, ep = -0.4, r = rng(9);
    const C = new Chart(f.stage, { x: [-4, 4], y: [-0.18, 1.0], xlabel: 'z', pad: [16, 14, 26, 30], yticks: [0, 0.4, 0.8] });
    C.handle({ get: () => [mu + sg * ep, -0.1], set: p => { ep = Math.max(-3, Math.min(3, (p[0] - mu) / sg)); upd(); }, color: COL.free });
    C.render = () => {
      C.fn(z => normPdf(z, 0, 1), 'rgba(232,236,248,.55)', { lw: 2, dash: [6, 4] });
      C.fn(z => normPdf(z, mu, sg), '#ffc857', { lw: 2.6, n: 400 });
      const z = mu + sg * ep; C.seg([z, -0.1], [z, normPdf(z, mu, sg)], COL.free, { lw: 2 }); C.seg([mu, 0], [mu, normPdf(mu, mu, sg)], 'rgba(255,200,87,.5)', { dash: [3, 3] });
      C.label([z, -0.1], `z = ${z.toFixed(2)}`, COL.free, { dy: 16, align: 'center' });
    };
    const mS = slider(f.side, { label: '$\\mu$', min: -2.5, max: 2.5, step: 0.05, value: mu, fmt: v => v.toFixed(2) }, v => { mu = v; upd(); });
    const sS = slider(f.side, { label: '$\\sigma$', min: 0.1, max: 2, step: 0.05, value: sg, fmt: v => v.toFixed(2) }, v => { sg = v; upd(); });
    buttons(f.side, [{ label: 'sample a new ε', pri: true, on: () => { ep = +gauss(r).toFixed(3); upd(); } }, { label: 'μ = 0, σ = 1', on: () => { mu = 0; sg = 1; mS.set(0); sS.set(1); upd(); } }]);
    legend(f.side, [['#ffc857', '$q(z\\mid x)=\\mathcal N(\\mu,\\sigma^2)$'], ['rgba(232,236,248,.7)', 'prior $\\mathcal N(0,1)$ (dashed)'], [COL.free, 'drag $\\epsilon$ (moves $z$)']]);
    const ro = readout(f.side);
    function upd() {
      const z = mu + sg * ep;
      ro(`<div class="line">${T(`z=${mu.toFixed(2)}+(${sg.toFixed(2)})(${ep.toFixed(2)})=${z.toFixed(2)}`)}</div>
        <div class="line">${T(`\\tfrac{\\partial z}{\\partial\\mu}=1,\\quad \\tfrac{\\partial z}{\\partial\\sigma}=\\epsilon=${ep.toFixed(2)}`)}</div>
        <div class="line">${T(`\\text{KL}=\\tfrac12(\\mu^2+\\sigma^2-\\log\\sigma^2-1)=${klG(mu, sg).toFixed(3)}`)}</div>`);
      C.draw();
    }
    upd();
    return { reset() { mu = 1; sg = 0.5; ep = -0.4; r = rng(9); mS.set(mu); sS.set(sg); upd(); }, state: () => ({ mu, sg, ep, z: mu + sg * ep, kl: klG(mu, sg) }) };
  },
};

export default { 'linear-ae': linAE, 'kl-sparse': sparse, 'vae': vae };
