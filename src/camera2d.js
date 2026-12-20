// Orthographic pan/zoom camera for the 2D mode.
// Exposes the same interface the renderer expects from any camera:
// { viewProj: Float32Array(16) (column-major), projScale: [P00, P11] }.
export class Camera2D {
  constructor() {
    this.cx = 0;
    this.cy = 0;
    this.halfHeight = 1.5; // world units from screen center to top edge
    this.viewProj = new Float32Array(16);
    this.projScale = [1, 1];
  }

  set({ cx = 0, cy = 0, halfHeight = 1.5 }) {
    this.cx = cx;
    this.cy = cy;
    this.halfHeight = halfHeight;
  }

  update(aspect) {
    const sx = 1 / (this.halfHeight * aspect);
    const sy = 1 / this.halfHeight;
    const m = this.viewProj;
    m.fill(0);
    m[0] = sx;
    m[5] = sy;
    m[10] = 0; // flatten z (2D)
    m[12] = -this.cx * sx;
    m[13] = -this.cy * sy;
    m[14] = 0.5;
    m[15] = 1;
    this.projScale[0] = sx;
    this.projScale[1] = sy;
    return this;
  }

  // (px, py) in CSS pixels relative to the canvas, y down.
  screenToWorld(px, py, w, h) {
    const aspect = w / h;
    const nx = (2 * px) / w - 1;
    const ny = 1 - (2 * py) / h;
    return [this.cx + nx * this.halfHeight * aspect, this.cy + ny * this.halfHeight];
  }

  // Inverse of screenToWorld: CSS pixels relative to the canvas, y down.
  worldToScreen(x, y, w, h) {
    const aspect = w / h;
    const nx = (x - this.cx) / (this.halfHeight * aspect);
    const ny = (y - this.cy) / this.halfHeight;
    return [((nx + 1) * w) / 2, ((1 - ny) * h) / 2];
  }

  // World units per CSS pixel.
  worldPerPixel(h) {
    return (2 * this.halfHeight) / h;
  }

  // Zoom keeping the world point under the cursor fixed.
  zoomAt(px, py, w, h, factor) {
    const [wx, wy] = this.screenToWorld(px, py, w, h);
    this.halfHeight = Math.min(Math.max(this.halfHeight * factor, 1e-4), 1e4);
    const aspect = w / h;
    const nx = (2 * px) / w - 1;
    const ny = 1 - (2 * py) / h;
    this.cx = wx - nx * this.halfHeight * aspect;
    this.cy = wy - ny * this.halfHeight;
  }

  pan(dxPx, dyPx, w, h) {
    this.cx -= (dxPx / w) * 2 * this.halfHeight * (w / h);
    this.cy += (dyPx / h) * 2 * this.halfHeight;
  }
}
