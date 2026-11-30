// pix — a plain pixel-coordinate canvas for the visuals that draw grids, trees and networks (no world mapping).
// p = new Pix(host); p.render = (g, w, h) => {...}; p.draw(). Pointer: p.onPointer = (type, x, y, e) => {}
// (type 'down' | 'move' | 'up' | 'hover' | 'leave'). A touch only blocks scrolling when onHit(x, y) returns true.
const DPR = () => Math.min(2, window.devicePixelRatio || 1);
export class Pix {
  constructor(host) {
    this.host = host;
    this.c = document.createElement('canvas'); this.c.className = 'pan';
    this.c.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block';
    host.appendChild(this.c); this.g = this.c.getContext('2d');
    this.w = 0; this.h = 0; this.render = null; this.onPointer = null; this.onHit = null; this._raf = 0; this._down = false;
    this.ro = new ResizeObserver(() => requestAnimationFrame(() => this.resize())); this.ro.observe(host);
    const pos = e => { const r = this.c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    this.c.addEventListener('pointerdown', e => {
      const [x, y] = pos(e); if (this.onHit && !this.onHit(x, y)) return;
      this._down = true; this.c.setPointerCapture(e.pointerId); if (e.pointerType === 'touch') e.preventDefault(); this.onPointer?.('down', x, y, e);
    });
    this.c.addEventListener('pointermove', e => { const [x, y] = pos(e); this.onPointer?.(this._down ? 'move' : 'hover', x, y, e); if (this.onHit) this.c.style.cursor = this.onHit(x, y) ? 'pointer' : ''; });
    const up = e => { if (!this._down) return; this._down = false; const [x, y] = pos(e); this.onPointer?.('up', x, y, e); };
    this.c.addEventListener('pointerup', up); this.c.addEventListener('pointercancel', up);
    this.c.addEventListener('pointerleave', () => { if (!this._down) this.onPointer?.('leave', 0, 0); });
    this.c.addEventListener('touchstart', e => { if (this.onHit) { const r = this.c.getBoundingClientRect(), t = e.touches[0]; if (this.onHit(t.clientX - r.left, t.clientY - r.top)) e.preventDefault(); } }, { passive: false });
    this.resize();
  }
  resize() {
    const r = this.host.getBoundingClientRect(), d = DPR(); if (!r.width || !r.height) return;
    this.w = r.width; this.h = r.height; this.c.width = Math.round(r.width * d); this.c.height = Math.round(r.height * d);
    this.g.setTransform(d, 0, 0, d, 0, 0); this.paint();
  }
  draw() { if (!this._raf) this._raf = requestAnimationFrame(() => { this._raf = 0; this.paint(); }); }
  paint() { if (!this.w) return; this.g.clearRect(0, 0, this.w, this.h); this.render?.(this.g, this.w, this.h); }
}

/** text with a dark halo; o: {font, align, base, color} */
export function txt(g, s, x, y, o = {}) {
  g.save(); g.font = o.font ?? '600 12px "JetBrains Mono", monospace'; g.textAlign = o.align ?? 'center'; g.textBaseline = o.base ?? 'middle';
  if (o.halo !== false) { g.lineWidth = 4; g.strokeStyle = 'rgba(11,14,26,.9)'; g.lineJoin = 'round'; g.strokeText(s, x, y); }
  g.fillStyle = o.color ?? '#e8ecf8'; g.fillText(s, x, y); g.restore();
}
export function rrect(g, x, y, w, h, r, fill, stroke, lw = 1.5) {
  g.save(); g.beginPath(); g.roundRect ? g.roundRect(x, y, w, h, r) : g.rect(x, y, w, h);
  if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = lw; g.stroke(); } g.restore();
}
export function line(g, x0, y0, x1, y1, color, lw = 1.5, dash) {
  g.save(); g.strokeStyle = color; g.lineWidth = lw; if (dash) g.setLineDash(dash); g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); g.restore();
}
/** value -> colour on a dark diverging ramp (neg coral, zero bg, pos green); v in [-1, 1] */
export function ramp(v) {
  const t = Math.max(-1, Math.min(1, v)), a = Math.abs(t);
  const [r, g, b] = t >= 0 ? [95, 224, 176] : [255, 122, 89];
  return `rgba(${r},${g},${b},${(0.08 + 0.72 * a).toFixed(3)})`;
}
