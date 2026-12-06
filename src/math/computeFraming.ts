import * as THREE from 'three';
import { lensMmToVerticalFovDeg } from './aquarius';
import type { ComputeSubMode } from '../state/store';

export interface BlockFrameSpec {
  readonly blockId: number;
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly w: number;
  readonly h: number;
  readonly d: number;
}

export interface FreeRect {
  readonly left: number;
  readonly top: number;
  readonly right: number;
  readonly bottom: number;
  readonly width: number;
  readonly height: number;
  readonly viewportWidth: number;
  readonly viewportHeight: number;
}

export interface ProjectedRect {
  readonly left: number;
  readonly top: number;
  readonly right: number;
  readonly bottom: number;
  readonly width: number;
  readonly height: number;
  readonly centerX: number;
  readonly centerY: number;
}

export interface ComputeFramingMetrics {
  readonly freeRect: FreeRect;
  readonly projectedRect: ProjectedRect;
  readonly margins: {
    readonly left: number;
    readonly top: number;
    readonly right: number;
    readonly bottom: number;
  };
  readonly centerOffsetPx: {
    readonly x: number;
    readonly y: number;
  };
  readonly fitsInsideFreeRect: boolean;
}

/** Shared horizontal placement of the 8-block AQ-8R machine in world space. */
export const AQ8R_X_OFF = -1.35;

/** Per-block explode displacement vectors shared by Aq8rMachine3D and framing bounds. */
export const AQ8R_BLOCK_EXPLODE: readonly [number, number, number][] = [
  [0.0, 1.15, -0.82],   // 0: Field ROM (16 x U_11)
  [0.0, 0.62, -0.38],   // 1: Program Counter & branch adder
  [1.05, 0.48, -0.22],  // 2: 4-deep Call Stack
  [0.0, 0.22, 0.0],     // 3: Register File (R0..R3)
  [1.02, 0.16, 0.36],   // 4: Flags (Z, C, HALT)
  [-1.02, 0.28, -0.06], // 5: Control & Decoder
  [0.0, -0.10, 0.96],   // 6: 8-Bit ALU
  [-1.12, -0.18, 0.34], // 7: 240-Byte 3D RAM Vault
];

/** Canonical architectural datum frames for all 8 AQ-8R blocks (single source of truth). */
export const AQ8R_BLOCK_FRAMES: readonly BlockFrameSpec[] = [
  { blockId: 0, cx: AQ8R_X_OFF, cy: 1.32, cz: -2.35, w: 5.85, h: 0.88, d: 1.25 },
  { blockId: 1, cx: AQ8R_X_OFF, cy: 0.36, cz: -1.58, w: 3.92, h: 0.52, d: 0.72 },
  { blockId: 2, cx: AQ8R_X_OFF + 2.86, cy: 0.22, cz: -0.98, w: 1.62, h: 0.86, d: 0.82 },
  { blockId: 3, cx: AQ8R_X_OFF, cy: 0.12, cz: -0.14, w: 3.24, h: 0.62, d: 1.44 },
  { blockId: 4, cx: AQ8R_X_OFF + 2.80, cy: 0.24, cz: 0.42, w: 1.36, h: 0.46, d: 0.56 },
  { blockId: 5, cx: AQ8R_X_OFF - 2.62, cy: 0.16, cz: -0.22, w: 1.64, h: 0.50, d: 1.46 },
  { blockId: 6, cx: AQ8R_X_OFF, cy: 0.0, cz: 1.56, w: 3.82, h: 0.58, d: 1.46 },
  { blockId: 7, cx: AQ8R_X_OFF - 3.48, cy: -0.44, cz: 0.96, w: 2.28, h: 0.92, d: 2.82 },
];

/** Subtle world-space pad covering hero blown-glass shells and outer particle streaks. */
const BLOCK_SHELL_PAD = 0.06;

/** Default architectural view direction for Compute (0 deg azimuth, 32 deg elevation). */
const COMPUTE_ELEV_RAD = THREE.MathUtils.degToRad(32.0);
export const COMPUTE_VIEW_DIR = new THREE.Vector3(
  0,
  Math.sin(COMPUTE_ELEV_RAD),
  Math.cos(COMPUTE_ELEV_RAD)
).normalize();

const WORLD_UP = new THREE.Vector3(0, 1, 0);

/** Return exact world-space bounding boxes for the active Compute machine sub-mode. */
export function getComputeBoundingBoxes(
  subMode: ComputeSubMode = 'aq8r',
  explode = 0
): THREE.Box3[] {
  const e = Math.max(0, Math.min(1, explode));
  if (subMode === 'fib') {
    return [
      new THREE.Box3(
        new THREE.Vector3(-4.05, -0.22, -3.20),
        new THREE.Vector3(4.05, 0.72, 2.72)
      ),
    ];
  }
  if (subMode === 'u3') {
    return [
      new THREE.Box3(
        new THREE.Vector3(-4.95, -0.30, -3.12),
        new THREE.Vector3(4.25, 0.72, 3.36)
      ),
    ];
  }
  return AQ8R_BLOCK_FRAMES.map((f) => {
    const exp = AQ8R_BLOCK_EXPLODE[f.blockId];
    const cx = f.cx + exp[0] * e;
    const cy = f.cy + exp[1] * e;
    const cz = f.cz + exp[2] * e;
    const hx = f.w * 0.5 + BLOCK_SHELL_PAD;
    const hy = f.h * 0.5 + BLOCK_SHELL_PAD;
    const hz = f.d * 0.5 + BLOCK_SHELL_PAD;
    return new THREE.Box3(
      new THREE.Vector3(cx - hx, cy - hy, cz - hz),
      new THREE.Vector3(cx + hx, cy + hy, cz + hz)
    );
  });
}

/** Return all corner vertices of the active Compute machine bounding boxes. */
export function getComputeBoundingPoints(
  subMode: ComputeSubMode = 'aq8r',
  explode = 0
): THREE.Vector3[] {
  const boxes = getComputeBoundingBoxes(subMode, explode);
  const pts: THREE.Vector3[] = [];
  for (const b of boxes) {
    const { min, max } = b;
    pts.push(
      new THREE.Vector3(min.x, min.y, min.z),
      new THREE.Vector3(max.x, min.y, min.z),
      new THREE.Vector3(min.x, max.y, min.z),
      new THREE.Vector3(max.x, max.y, min.z),
      new THREE.Vector3(min.x, min.y, max.z),
      new THREE.Vector3(max.x, min.y, max.z),
      new THREE.Vector3(min.x, max.y, max.z),
      new THREE.Vector3(max.x, max.y, max.z)
    );
  }
  return pts;
}

/** Return the overall world-space AABB enclosing the Compute machine. */
export function getComputeOverallBox(
  subMode: ComputeSubMode = 'aq8r',
  explode = 0
): THREE.Box3 {
  const out = new THREE.Box3();
  for (const b of getComputeBoundingBoxes(subMode, explode)) {
    out.union(b);
  }
  return out;
}

function makeFreeRect(
  left: number,
  top: number,
  right: number,
  bottom: number,
  viewportWidth: number,
  viewportHeight: number
): FreeRect {
  const vw = Math.max(1, viewportWidth);
  const vh = Math.max(1, viewportHeight);
  const clampedL = Math.max(0, Math.min(vw - 40, left));
  const clampedT = Math.max(0, Math.min(vh - 40, top));
  const clampedR = Math.max(clampedL + 40, Math.min(vw, right));
  const clampedB = Math.max(clampedT + 40, Math.min(vh, bottom));
  return {
    left: clampedL,
    top: clampedT,
    right: clampedR,
    bottom: clampedB,
    width: clampedR - clampedL,
    height: clampedB - clampedT,
    viewportWidth: vw,
    viewportHeight: vh,
  };
}

/**
 * Deterministic fallback estimate of the Compute free rect matching styles.css
 * (used in headless unit tests or before the terminal/legend mount on the first render tick).
 */
export function estimateComputeFreeRect(
  viewportWidth: number,
  viewportHeight: number,
  computeSubMode: ComputeSubMode = 'aq8r'
): FreeRect {
  const vw = Math.max(1, viewportWidth);
  const vh = Math.max(1, viewportHeight);
  const isLandscapePhone = vh <= 500 && vw > vh;
  const isPortraitPhone = vw <= 820 && !isLandscapePhone;

  let left = 0;
  let top = isLandscapePhone ? 48 : 56;
  let right = vw;
  let bottom = isLandscapePhone ? vh - 52 : isPortraitPhone ? vh - 74 : vh - 66;

  if (computeSubMode === 'aq8r') {
    if (isLandscapePhone) {
      top = Math.max(top, 68);
      bottom = vh - 124;
    } else if (isPortraitPhone) {
      top = Math.max(top, 96);
      bottom = vh - 196;
    } else {
      top = Math.max(top, 82);
      bottom = vh - 196;
    }
  }

  return makeFreeRect(left, top, right, bottom, vw, vh);
}

/**
 * Measure the actual live free area in the browser viewport:
 * below the top nav bar (`.bar`), left of or above the terminal (`.aq-term`),
 * and clear of the legend (`.aq-compute-legend`) and control bar (`.aq-bar`).
 */
export function measureComputeFreeRect(
  viewportWidth: number,
  viewportHeight: number,
  computeSubMode: ComputeSubMode = 'aq8r'
): FreeRect {
  const fallback = estimateComputeFreeRect(viewportWidth, viewportHeight, computeSubMode);
  if (typeof document === 'undefined') return fallback;

  const vw = Math.max(1, viewportWidth);
  const vh = Math.max(1, viewportHeight);

  let left = 0;
  let top = 0;
  let right = vw;
  let bottom = vh;

  const isVisibleRect = (el: Element | null): DOMRect | null => {
    if (!el) return null;
    if (typeof window !== 'undefined') {
      const cs = window.getComputedStyle(el);
      if (cs.display === 'none' || cs.visibility === 'hidden') return null;
    }
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return r;
  };

  const navRect = isVisibleRect(document.querySelector('.bar'));
  top = navRect ? Math.max(top, navRect.bottom) : Math.max(top, fallback.top);

  const barRect = isVisibleRect(document.querySelector('.aq-bar'));
  if (barRect) {
    bottom = Math.min(bottom, barRect.top);
  } else {
    bottom = Math.min(bottom, fallback.bottom);
  }

  if (computeSubMode === 'aq8r') {
    const legendRect = isVisibleRect(document.querySelector('.aq-compute-legend'));
    if (legendRect) {
      const midY = 0.5 * (legendRect.top + legendRect.bottom);
      if (midY < vh * 0.5) {
        top = Math.max(top, legendRect.bottom);
      } else {
        bottom = Math.min(bottom, legendRect.top);
      }
    }

    const termRect = isVisibleRect(document.querySelector('.aq-term'));
    if (termRect) {
      // Single live input bar centered below the machine always bounds the bottom of the free rect
      const inLowerHalf = termRect.top >= vh * 0.30;
      if (inLowerHalf) {
        bottom = Math.min(bottom, termRect.top - 8);
      } else if (termRect.left >= vw * 0.25) {
        right = Math.min(right, termRect.left);
      } else {
        bottom = Math.min(bottom, termRect.top);
      }
    } else {
      // Terminal not yet mounted on the very first synchronous frame of switching to Compute:
      // apply the exact CSS fallback so the camera targets the true free area immediately.
      right = Math.min(right, fallback.right);
      bottom = Math.min(bottom, fallback.bottom);
      top = Math.max(top, fallback.top);
    }
  }

  return makeFreeRect(left, top, right, bottom, vw, vh);
}

export interface FittedCameraPose {
  position: THREE.Vector3;
  target: THREE.Vector3;
  fov: number;
}

/**
 * Exact projective bounding-box camera fitter:
 * computes camera position & target (along `viewDir`) so every point in `points`
 * projects strictly inside `freeRect` with clean margins on all four sides and
 * sits centered in `freeRect` at every aspect ratio.
 */
export function fitBoundingPointsToFreeRect(
  points: readonly THREE.Vector3[],
  freeRect: FreeRect,
  fovDeg?: number,
  viewDir: THREE.Vector3 = COMPUTE_VIEW_DIR
): FittedCameraPose {
  const vw = Math.max(1, freeRect.viewportWidth);
  const vh = Math.max(1, freeRect.viewportHeight);
  const aspect = vw / vh;
  const fov = fovDeg ?? lensMmToVerticalFovDeg(aspect < 0.78 ? 50 : 58);

  const padX = Math.min(
    freeRect.width * 0.22,
    Math.max(14, Math.min(42, freeRect.width * 0.065))
  );
  const padY = Math.min(
    freeRect.height * 0.22,
    Math.max(14, Math.min(40, freeRect.height * 0.075))
  );

  const boxL = freeRect.left + padX;
  const boxR = freeRect.right - padX;
  const boxT = freeRect.top + padY;
  const boxB = freeRect.bottom - padY;

  // NDC coordinates: x in [-1, +1] left->right, y in [-1, +1] bottom->top
  const ndcL = (boxL / vw) * 2 - 1;
  const ndcR = (boxR / vw) * 2 - 1;
  const ndcT = 1 - (boxT / vh) * 2;
  const ndcB = 1 - (boxB / vh) * 2;
  const cx = 0.5 * (ndcL + ndcR);
  const cy = 0.5 * (ndcB + ndcT);
  const hx = Math.max(1e-4, 0.5 * (ndcR - ndcL));
  const hy = Math.max(1e-4, 0.5 * (ndcT - ndcB));

  const vDir = viewDir.clone().normalize();
  const forward = vDir.clone().negate();
  const right = new THREE.Vector3().crossVectors(forward, WORLD_UP).normalize();
  const camUp = new THREE.Vector3().crossVectors(right, forward).normalize();

  // Reference center M = midpoint of points' AABB
  const overall = new THREE.Box3();
  for (const p of points) overall.expandByPoint(p);
  const M = overall.getCenter(new THREE.Vector3());

  const n = points.length;
  const a = new Float64Array(n);
  const b = new Float64Array(n);
  const w = new Float64Array(n);
  const rel = new THREE.Vector3();

  let minDepthGuard = 1.0;
  for (let i = 0; i < n; i++) {
    rel.subVectors(points[i], M);
    a[i] = rel.dot(right);
    b[i] = rel.dot(camUp);
    w[i] = rel.dot(forward);
    if (-w[i] + 1.0 > minDepthGuard) {
      minDepthGuard = -w[i] + 1.0;
    }
  }

  const ty = Math.tan(THREE.MathUtils.degToRad(fov) * 0.5);
  const tx = ty * aspect;
  const denomX = 2 * hx * tx;
  const denomY = 2 * hy * ty;

  // Exact closed-form minimum distance d* satisfying all perspective frustum inequalities
  let d = minDepthGuard;
  for (let i = 0; i < n; i++) {
    const ai = a[i];
    const bi = b[i];
    const wi = w[i];
    for (let j = 0; j < n; j++) {
      const dx = (a[j] - ai + tx * (ndcL * wi - ndcR * w[j])) / denomX;
      if (dx > d) d = dx;
      const dy = (b[j] - bi + ty * (ndcB * wi - ndcT * w[j])) / denomY;
      if (dy > d) d = dy;
    }
  }

  // Tiny floating-point cushion so every corner sits strictly inside the padded rect
  d *= 1.003;

  // Feasible [min, max] intervals for lateral camera shift (sx, sy) at distance d
  let sxMin = -Infinity;
  let sxMax = Infinity;
  let syMin = -Infinity;
  let syMax = Infinity;
  for (let i = 0; i < n; i++) {
    const zi = d + w[i];
    const lox = a[i] - ndcR * tx * zi;
    const hix = a[i] - ndcL * tx * zi;
    if (lox > sxMin) sxMin = lox;
    if (hix < sxMax) sxMax = hix;

    const loy = b[i] - ndcT * ty * zi;
    const hiy = b[i] - ndcB * ty * zi;
    if (loy > syMin) syMin = loy;
    if (hiy < syMax) syMax = hiy;
  }

  // Exact 1D bisection centering the projected NDC span on (cx, cy)
  const centerShift = (
    coords: Float64Array,
    tScale: number,
    loBound: number,
    hiBound: number,
    targetCenter: number
  ): number => {
    if (hiBound <= loBound) return 0.5 * (loBound + hiBound);
    let lo = loBound;
    let hi = hiBound;
    for (let iter = 0; iter < 28; iter++) {
      const mid = 0.5 * (lo + hi);
      let minNdc = Infinity;
      let maxNdc = -Infinity;
      for (let i = 0; i < n; i++) {
        const val = (coords[i] - mid) / ((d + w[i]) * tScale);
        if (val < minNdc) minNdc = val;
        if (val > maxNdc) maxNdc = val;
      }
      const midCenter = 0.5 * (minNdc + maxNdc);
      // midCenter is strictly decreasing as shift increases
      if (midCenter > targetCenter) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return 0.5 * (lo + hi);
  };

  const sx = centerShift(a, tx, sxMin, sxMax, cx);
  const sy = centerShift(b, ty, syMin, syMax, cy);

  const target = M.clone().addScaledVector(right, sx).addScaledVector(camUp, sy);
  const position = target.clone().addScaledVector(vDir, d);

  return { position, target, fov };
}

/** Convenience wrapper: fit the Compute machine for a given sub-mode, explode, and free rect. */
export function fitComputeCamera(
  freeRect: FreeRect,
  computeSubMode: ComputeSubMode = 'aq8r',
  explode = 0,
  fovDeg?: number
): FittedCameraPose {
  const pts = getComputeBoundingPoints(computeSubMode, explode);
  return fitBoundingPointsToFreeRect(pts, freeRect, fovDeg, COMPUTE_VIEW_DIR);
}

/**
 * Project bounding points through a live (or synthetic) PerspectiveCamera and report
 * exact pixel bounds, margins inside `freeRect`, and center alignment error.
 */
export function measureProjectedFraming(
  camera: THREE.PerspectiveCamera,
  points: readonly THREE.Vector3[],
  freeRect: FreeRect
): ComputeFramingMetrics {
  camera.updateMatrixWorld(true);
  camera.updateProjectionMatrix();

  const vw = freeRect.viewportWidth;
  const vh = freeRect.viewportHeight;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  const v = new THREE.Vector3();

  for (const p of points) {
    v.copy(p).project(camera);
    const sx = (v.x * 0.5 + 0.5) * vw;
    const sy = (0.5 - v.y * 0.5) * vh;
    if (sx < minX) minX = sx;
    if (sx > maxX) maxX = sx;
    if (sy < minY) minY = sy;
    if (sy > maxY) maxY = sy;
  }

  const projectedRect: ProjectedRect = {
    left: minX,
    top: minY,
    right: maxX,
    bottom: maxY,
    width: maxX - minX,
    height: maxY - minY,
    centerX: 0.5 * (minX + maxX),
    centerY: 0.5 * (minY + maxY),
  };

  const margins = {
    left: minX - freeRect.left,
    top: minY - freeRect.top,
    right: freeRect.right - maxX,
    bottom: freeRect.bottom - maxY,
  };

  const freeCx = 0.5 * (freeRect.left + freeRect.right);
  const freeCy = 0.5 * (freeRect.top + freeRect.bottom);

  return {
    freeRect,
    projectedRect,
    margins,
    centerOffsetPx: {
      x: projectedRect.centerX - freeCx,
      y: projectedRect.centerY - freeCy,
    },
    fitsInsideFreeRect:
      margins.left >= 0 && margins.top >= 0 && margins.right >= 0 && margins.bottom >= 0,
  };
}
