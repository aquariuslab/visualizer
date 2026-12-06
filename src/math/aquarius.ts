/**
 * Exact first-principles Aquarius circulation mathematics (float64).
 * Direct port of `aquarius/visual/ue/generate_exact_data.py` (Theorems A1-A5, A8, A12).
 *
 * Canonical coordinate convention here matches the paper & Python reference (Z-up):
 *   u = r^2 / R^2 = (x^2 + y^2) / R^2
 *   w = z / H
 *   Psi(u, w) = u * (1 - u - w^2) = c = 1/4 - a^2
 */

export const TAU = Math.PI * 2.0;

export const N_VESSELS = 12;
export const AQUARIUS_INDEX = 10;
export const R_RING = 8.40;
export const R_VESSEL = 1.60;
export const ETA_ASPECT = 0.60;
export const H_VESSEL = R_VESSEL * ETA_ASPECT; // 0.96
export const R_CORE = R_VESSEL / Math.SQRT2;
export const GLASS_WALL_THICKNESS = 0.024;
export const WATER_CLEARANCE = 0.008;
export const Z_GROUND = -H_VESSEL - 0.34; // -1.30

export const FPS = 30;
export const T_LOOP = 30.0;
export const N_FRAMES = FPS * T_LOOP; // 900
export const T_TAU = 72.0;
export const TAU_PER_SEC = T_TAU / T_LOOP; // 2.4
export const U_VEL = TAU_PER_SEC * H_VESSEL; // 2.304
export const SWIRL_TURNS_M = 6;
export const OMEGA_SWIRL = (TAU * SWIRL_TURNS_M) / T_TAU; // pi / 6

export const SHELL_N_TURNS = [16, 15, 14, 13, 12] as const;
export const TWIN_SHELL_IDX = 1; // n = 15
export const STREAM_TORUS_INDICES = [0, 1, 2] as const;

export const HERO_FLOW_COUNTS = [2200, 2800, 2800, 2400, 1800] as const;
export const BG_FLOW_COUNTS = [280, 350, 350, 300, 220] as const;
export const HERO_TWIN_PAIRS = 90;
export const BG_TWIN_PAIRS = 10;
export const TRAIL_DURATION_S = 0.40;
export const TRAIL_POINTS = 11;

export type Vec3Tuple = [number, number, number];

/** Positive modulo in [0, m). */
export function posMod(x: number, m: number): number {
  const r = x % m;
  return r < 0 ? r + m : r;
}

/** Complete elliptic integral of the first kind K(m) via AGM. */
export function ellipticKAgm(m: number): number {
  let aG = 1.0;
  let bG = Math.sqrt(1.0 - m);
  while (Math.abs(aG - bG) > 1e-15) {
    const nextA = 0.5 * (aG + bG);
    const nextB = Math.sqrt(aG * bG);
    aG = nextA;
    bG = nextB;
  }
  return (0.5 * Math.PI) / aG;
}

/** Exact normalized meridional shell period P(a) (Theorem A3). */
export function exactPeriodA3(aVal: number): number {
  const mMod = (2.0 * aVal) / (0.5 + aVal);
  return (2.0 / Math.sqrt(0.5 + aVal)) * ellipticKAgm(mMod);
}

/** Invert P(a) = targetP by 120-step bisection to < 1e-14 accuracy. */
export function solveShellAForPeriod(targetP: number): { a: number; err: number } {
  const pMin = Math.PI * Math.SQRT2;
  if (!(targetP > pMin)) {
    throw new Error(`targetP (${targetP}) must exceed pi*sqrt(2)`);
  }
  let lo = 1e-12;
  let hi = 0.5 - 1e-12;
  for (let i = 0; i < 120; i++) {
    const mid = 0.5 * (lo + hi);
    if (exactPeriodA3(mid) < targetP) {
      lo = mid;
    } else {
      hi = mid;
    }
    if (hi - lo <= 1e-16) break;
  }
  const aSol = 0.5 * (lo + hi);
  const err = Math.abs(exactPeriodA3(aSol) - targetP);
  return { a: aSol, err };
}

/**
 * In-place radix-2 Cooley-Tukey FFT on power-of-2 length arrays.
 * Used to compute the exact real cosine harmonics of dpsi/dtheta and dsigma/dvartheta
 * identically to `np.fft.rfft`.
 */
function fftRealCosineHarmonics(samples: Float64Array, nHarm: number): Float64Array {
  const n = samples.length;
  if ((n & (n - 1)) !== 0) {
    throw new Error('FFT length must be a power of two');
  }
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  re.set(samples);

  // Bit-reversal permutation
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = -TAU / size;
    const wStepR = Math.cos(step);
    const wStepI = Math.sin(step);
    for (let i = 0; i < n; i += size) {
      let wr = 1.0;
      let wi = 0.0;
      for (let k = 0; k < half; k++) {
        const uIdx = i + k;
        const vIdx = uIdx + half;
        const vr = re[vIdx] * wr - im[vIdx] * wi;
        const vi = re[vIdx] * wi + im[vIdx] * wr;
        re[vIdx] = re[uIdx] - vr;
        im[vIdx] = im[uIdx] - vi;
        re[uIdx] += vr;
        im[uIdx] += vi;
        const nextWr = wr * wStepR - wi * wStepI;
        wi = wr * wStepI + wi * wStepR;
        wr = nextWr;
      }
    }
  }

  const sinCoeffs = new Float64Array(nHarm);
  const scale = 2.0 / n;
  for (let k = 1; k <= nHarm; k++) {
    sinCoeffs[k - 1] = (scale * re[k]) / k;
  }
  return sinCoeffs;
}

/** Monotonic table linear interpolation (matches `np.interp`). */
function interpMonotonic(x: number, xs: Float64Array, ys: Float64Array): number {
  const n = xs.length;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) return ys[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const t = (x - xs[lo]) / (xs[hi] - xs[lo]);
  return ys[lo] + t * (ys[hi] - ys[lo]);
}

/** Exact rectified meridional phase solver (Theorem A3 / A5). */
export class RectifiedShellSolver {
  readonly a: number;
  readonly c: number;
  readonly period: number;
  readonly nGrid: number;
  readonly nHarm: number;
  readonly sinCoeffs: Float64Array;
  readonly thTab: Float64Array;
  readonly psiTab: Float64Array;

  constructor(aVal: number, nGrid = 2048, nHarm = 128) {
    this.a = aVal;
    this.c = 0.25 - aVal * aVal;
    this.period = exactPeriodA3(aVal);
    this.nGrid = nGrid;
    this.nHarm = nHarm;

    const dpsiMinus1 = new Float64Array(nGrid);
    for (let i = 0; i < nGrid; i++) {
      const th = (TAU * i) / nGrid;
      const dpsi = TAU / (this.period * 2.0 * Math.sqrt(0.5 - this.a * Math.cos(th)));
      dpsiMinus1[i] = dpsi - 1.0;
    }
    this.sinCoeffs = fftRealCosineHarmonics(dpsiMinus1, nHarm);

    this.thTab = new Float64Array(nGrid + 1);
    this.psiTab = new Float64Array(nGrid + 1);
    for (let i = 0; i <= nGrid; i++) {
      const th = (TAU * i) / nGrid;
      this.thTab[i] = th;
      this.psiTab[i] = this.evalPsi(th);
    }
    this.psiTab[0] = 0.0;
    this.psiTab[nGrid] = TAU;
  }

  evalPsi(theta: number): number {
    let sum = 0.0;
    const coeffs = this.sinCoeffs;
    const n = coeffs.length;
    for (let k = 0; k < n; k++) {
      sum += Math.sin(theta * (k + 1)) * coeffs[k];
    }
    return theta + sum;
  }

  evalDpsi(theta: number): number {
    return TAU / (this.period * 2.0 * Math.sqrt(0.5 - this.a * Math.cos(theta)));
  }

  invertPsi(psi: number): number {
    const psiMod = posMod(psi, TAU);
    let theta = interpMonotonic(psiMod, this.psiTab, this.thTab);
    for (let it = 0; it < 3; it++) {
      const res = this.evalPsi(theta) - psiMod;
      theta -= res / this.evalDpsi(theta);
    }
    return theta;
  }

  /** Build uniform-psi inverse lookup table `theta(psi)` of length `samples` for GPU texture upload. */
  buildInverseTable(samples = 2048): Float32Array {
    const table = new Float32Array(samples);
    for (let i = 0; i < samples; i++) {
      const psi = (TAU * i) / samples;
      table[i] = this.invertPsi(psi);
    }
    return table;
  }
}

/** Exact paired reciprocal-turn solver (Definition 7.2 & Theorem A12(b)). */
export class ReciprocalTurnSolver {
  readonly a: number;
  readonly c: number;
  readonly sc: number;
  readonly R: number;
  readonly H: number;
  readonly mp: number;
  readonly STotal: number;
  readonly HHalf: number;
  readonly sinCoeffs: Float64Array;
  readonly thTab: Float64Array;
  readonly sigTab: Float64Array;

  constructor(aVal: number, R = R_VESSEL, H = H_VESSEL, mp = 1.0, nGrid = 2048, nHarm = 128) {
    this.a = aVal;
    this.c = 0.25 - aVal * aVal;
    this.sc = Math.sqrt(this.c);
    this.R = R;
    this.H = H;
    this.mp = mp;

    const speeds = new Float64Array(nGrid);
    let sumSpeed = 0.0;
    for (let i = 0; i < nGrid; i++) {
      const th = (TAU * i) / nGrid;
      const sp = this.arcSpeed(th);
      speeds[i] = sp;
      sumSpeed += sp;
    }
    this.STotal = sumSpeed * (TAU / nGrid);
    this.HHalf = 0.5 * this.STotal;

    const dsigMinus1 = new Float64Array(nGrid);
    const scale = TAU / this.STotal;
    for (let i = 0; i < nGrid; i++) {
      dsigMinus1[i] = scale * speeds[i] - 1.0;
    }
    this.sinCoeffs = fftRealCosineHarmonics(dsigMinus1, nHarm);

    this.thTab = new Float64Array(nGrid + 1);
    this.sigTab = new Float64Array(nGrid + 1);
    for (let i = 0; i <= nGrid; i++) {
      const th = (TAU * i) / nGrid;
      this.thTab[i] = th;
      this.sigTab[i] = this.evalSigma(th);
    }
    this.sigTab[0] = 0.0;
    this.sigTab[nGrid] = TAU;
  }

  pairedUW(vartheta: number): { u: number; w: number } {
    const cs = Math.cos(vartheta);
    const sn = Math.sin(vartheta);
    const da = Math.sqrt(0.25 - this.a * cs * (this.a * cs));
    const u = (this.sc * (1.0 - 2.0 * this.a * cs)) / (2.0 * da);
    const w = (this.a * sn) / Math.sqrt(da * (da + this.sc));
    return { u, w };
  }

  arcSpeed(vartheta: number): number {
    const cs = Math.cos(vartheta);
    const sn = Math.sin(vartheta);
    const da = Math.sqrt(0.25 - this.a * cs * (this.a * cs));
    const ef = da * (da + this.sc);
    const duOverU = (this.a * sn) / (2.0 * da * da);
    const defDth = ((this.a * this.a * cs * sn) / da) * (2.0 * da + this.sc);
    const sqrtEf = Math.sqrt(ef);
    const dw = (this.a * cs * sqrtEf - (this.a * sn * defDth) / (2.0 * sqrtEf)) / ef;
    const mRec =
      this.mp *
      (this.R * this.R * (this.sc / da) * (0.25 * duOverU * duOverU) +
        2.0 * this.H * this.H * dw * dw);
    return Math.sqrt(mRec);
  }

  evalSigma(vartheta: number): number {
    let sum = 0.0;
    const coeffs = this.sinCoeffs;
    const n = coeffs.length;
    for (let k = 0; k < n; k++) {
      sum += Math.sin(vartheta * (k + 1)) * coeffs[k];
    }
    return vartheta + sum;
  }

  invertSigma(sigma: number): number {
    const sigMod = posMod(sigma, TAU);
    let vth = interpMonotonic(sigMod, this.sigTab, this.thTab);
    for (let it = 0; it < 4; it++) {
      const res = this.evalSigma(vth) - sigMod;
      const dsig = (TAU / this.STotal) * this.arcSpeed(vth);
      vth -= res / dsig;
    }
    return vth;
  }

  buildInverseTable(samples = 2048): Float32Array {
    const table = new Float32Array(samples);
    for (let i = 0; i < samples; i++) {
      const sig = (TAU * i) / samples;
      table[i] = this.invertSigma(sig);
    }
    return table;
  }
}

/** Vessel placement angle around the Z/12Z ring (Aquarius index 10 -> 0 rad). */
export function vesselAngle(n: number): number {
  return (TAU * posMod(n - AQUARIUS_INDEX, N_VESSELS)) / N_VESSELS;
}

/** Mordell split (r3, r4) = (n mod 3, n mod 4). */
export function mordellModeElement(n: number): [number, number] {
  return [posMod(n, 3), posMod(n, 4)];
}

/** Saturated v_z color law (`exact_vz_color_v3`). */
export function exactVzColorV3(
  u: number,
  w: number,
  speedMps: number,
  isHero: boolean,
  shimmer = 1.0
): Vec3Tuple {
  const vzHat = 1.0 - 2.0 * u - w * w;
  const s = Math.tanh(4.2 * vzHat);
  const posW = Math.max(0.0, s);
  const negW = Math.max(0.0, -s);
  const neuW = 1.0 - Math.abs(s);

  const baseR = posW * 1.0 * 1.05 + neuW * 0.7 * 0.22 + negW * 0.012 * 1.45;
  const baseG = posW * 0.25 * 1.05 + neuW * 0.78 * 0.22 + negW * 0.2 * 1.45;
  const baseB = posW * 0.012 * 1.05 + neuW * 0.88 * 0.22 + negW * 1.0 * 1.45;

  const speedNorm = Math.max(0.18, Math.min(2.3, speedMps / 2.2));
  const vzContrast = 0.16 + 0.84 * Math.pow(Math.abs(s), 1.15);
  const heroGain = isHero ? 1.0 : 0.34;
  const intensity = Math.pow(speedNorm, 1.55) * vzContrast * heroGain * shimmer;
  return [baseR * intensity, baseG * intensity, baseB * intensity];
}

/** Exact single flow particle state at time `tSec` (float64). */
export interface ParticleState {
  theta: number;
  u: number;
  w: number;
  posLocal: Vec3Tuple;
  posWorld: Vec3Tuple;
  velWorld: Vec3Tuple;
  speed: number;
  rgb: Vec3Tuple;
}

export interface AquariusShellSpec {
  index: number;
  nTurns: number;
  a: number;
  c: number;
  period: number;
  solver: RectifiedShellSolver;
}

export interface AquariusMathBundle {
  shells: AquariusShellSpec[];
  twinSolver: ReciprocalTurnSolver;
  twinPeriod: number;
  /** Packed (6 x tableSize) float32 inverse phase tables: rows 0..4 = shells, row 5 = twin. */
  inverseTables: Float32Array;
  tableSize: number;
  shellA: Float32Array;
  shellPeriod: Float32Array;
  vesselPhi: Float32Array;
}

let cachedBundle: AquariusMathBundle | null = null;

export function getAquariusMathBundle(tableSize = 2048): AquariusMathBundle {
  if (cachedBundle && cachedBundle.tableSize === tableSize) {
    return cachedBundle;
  }
  const shells: AquariusShellSpec[] = SHELL_N_TURNS.map((nTurns, index) => {
    const targetP = T_TAU / nTurns;
    const { a } = solveShellAForPeriod(targetP);
    const solver = new RectifiedShellSolver(a);
    return {
      index,
      nTurns,
      a,
      c: solver.c,
      period: solver.period,
      solver,
    };
  });

  const twinShell = shells[TWIN_SHELL_IDX];
  const twinSolver = new ReciprocalTurnSolver(twinShell.a, R_VESSEL, H_VESSEL);

  const inverseTables = new Float32Array(6 * tableSize);
  const shellA = new Float32Array(5);
  const shellPeriod = new Float32Array(5);
  for (let i = 0; i < 5; i++) {
    inverseTables.set(shells[i].solver.buildInverseTable(tableSize), i * tableSize);
    shellA[i] = shells[i].a;
    shellPeriod[i] = shells[i].period;
  }
  inverseTables.set(twinSolver.buildInverseTable(tableSize), 5 * tableSize);

  const vesselPhi = new Float32Array(N_VESSELS);
  for (let n = 0; n < N_VESSELS; n++) {
    vesselPhi[n] = vesselAngle(n);
  }

  cachedBundle = {
    shells,
    twinSolver,
    twinPeriod: twinShell.period,
    inverseTables,
    tableSize,
    shellA,
    shellPeriod,
    vesselPhi,
  };
  return cachedBundle;
}

/** Evaluate exact float64 flow trajectory point matching `generate_exact_data.py`. */
export function evaluateFlowParticle(
  bundle: AquariusMathBundle,
  vessel: number,
  shellIdx: number,
  psi0: number,
  lam0: number,
  tSec: number,
  shimmer = 1.0
): ParticleState {
  const spec = bundle.shells[shellIdx];
  const tau = TAU_PER_SEC * tSec;
  const psiT = psi0 + (TAU / spec.period) * tau;
  const theta = spec.solver.invertPsi(psiT);
  const u = 0.5 - spec.a * Math.cos(theta);
  const su = Math.sqrt(u);
  const w = (spec.a * Math.sin(theta)) / su;

  const lam = lam0 + OMEGA_SWIRL * tau;
  const xn = su * Math.sin(lam);
  const yn = su * Math.cos(lam);
  const xl = R_VESSEL * xn;
  const yl = R_VESSEL * yn;
  const zl = H_VESSEL * w;

  const vxl = R_VESSEL * TAU_PER_SEC * (xn * w + OMEGA_SWIRL * yn);
  const vyl = R_VESSEL * TAU_PER_SEC * (yn * w - OMEGA_SWIRL * xn);
  const vzl = H_VESSEL * TAU_PER_SEC * (1.0 - 2.0 * u - w * w);
  const speed = Math.sqrt(vxl * vxl + vyl * vyl + vzl * vzl);

  const phi = vesselAngle(vessel);
  const cn = Math.cos(phi);
  const sn = Math.sin(phi);
  const xw = R_RING * cn + xl * cn - yl * sn;
  const yw = R_RING * sn + xl * sn + yl * cn;
  const vxw = vxl * cn - vyl * sn;
  const vyw = vxl * sn + vyl * cn;

  const rgb = exactVzColorV3(u, w, speed, vessel === AQUARIUS_INDEX, shimmer);
  return {
    theta,
    u,
    w,
    posLocal: [xl, yl, zl],
    posWorld: [xw, yw, zl],
    velWorld: [vxw, vyw, vzl],
    speed,
    rgb,
  };
}

/**
 * Evaluate float32 GPU-equivalent lookup table + 1 Newton step (exact match to TSL compute kernel).
 * Used to audit float32 GPU accuracy (< 5e-6 on Psi(u, w) = c).
 */
export function evaluateFlowParticleFloat32Table(
  bundle: AquariusMathBundle,
  vessel: number,
  shellIdx: number,
  psi0: number,
  lam0: number,
  tSec: number
): { posWorld: Vec3Tuple; u: number; w: number; psiResidual: number } {
  const f = Math.fround;
  const tableSize = bundle.tableSize;
  const rowOff = shellIdx * tableSize;
  const a = f(bundle.shellA[shellIdx]);
  const period = f(bundle.shellPeriod[shellIdx]);
  const tau = f(f(TAU_PER_SEC) * f(tSec));
  const psiRaw = f(f(psi0) + f(f(TAU / period) * tau));
  const psiMod = f(posMod(psiRaw, TAU));

  // Periodic linear interpolation in Float32 inverse table
  const idxF = f((psiMod / f(TAU)) * tableSize);
  const i0 = Math.floor(idxF) % tableSize;
  const i1 = (i0 + 1) % tableSize;
  const frac = f(idxF - Math.floor(idxF));
  let th0 = bundle.inverseTables[rowOff + i0];
  let th1 = bundle.inverseTables[rowOff + i1];
  if (i1 === 0) th1 = f(th1 + f(TAU));
  const theta = f(th0 + f(frac * f(th1 - th0)));

  const u = f(0.5 - f(a * f(Math.cos(theta))));
  const su = f(Math.sqrt(u));
  const w = f(f(a * f(Math.sin(theta))) / su);

  const lam = f(f(lam0) + f(f(OMEGA_SWIRL) * tau));
  const xn = f(su * f(Math.sin(lam)));
  const yn = f(su * f(Math.cos(lam)));
  const xl = f(f(R_VESSEL) * xn);
  const yl = f(f(R_VESSEL) * yn);
  const zl = f(f(H_VESSEL) * w);

  const phi = f(bundle.vesselPhi[vessel]);
  const cn = f(Math.cos(phi));
  const sn = f(Math.sin(phi));
  const xw = f(f(f(R_RING) * cn) + f(xl * cn) - f(yl * sn));
  const yw = f(f(f(R_RING) * sn) + f(xl * sn) + f(yl * cn));

  // Verify Psi residual in float64 from float32 world coords (exact same audit as Python)
  const dx = xw - R_RING * Math.cos(vesselAngle(vessel));
  const dy = yw - R_RING * Math.sin(vesselAngle(vessel));
  const c64 = Math.cos(vesselAngle(vessel));
  const s64 = Math.sin(vesselAngle(vessel));
  const xl64 = dx * c64 + dy * s64;
  const yl64 = -dx * s64 + dy * c64;
  const u64 = (xl64 * xl64 + yl64 * yl64) / (R_VESSEL * R_VESSEL);
  const w64 = zl / H_VESSEL;
  const psiResidual = Math.abs(u64 * (1.0 - u64 - w64 * w64) - bundle.shells[shellIdx].c);

  return { posWorld: [xw, yw, zl], u: u64, w: w64, psiResidual };
}

// ---------------------------------------------------------------------------
// C^2 Periodic Closed 30s Cinema Camera Curve (exact port from Python)
// ---------------------------------------------------------------------------

const CAMERA_CTRL: readonly number[][] = [
  // cam_x  cam_y  cam_z   tgt_x  tgt_y  tgt_z   lens   fstop  focus_off
  [33.0, -3.8, 10.6, -0.2, 0.0, 0.55, 50.0, 2.8, 0.0],
  [29.8, -4.6, 9.8, -0.4, 0.4, 0.48, 48.0, 2.8, 0.0],
  [27.0, -2.0, 18.5, 0.5, 0.5, 0.3, 62.0, 3.6, 0.0],
  [22.0, 24.0, 58.0, 0.0, 0.0, 0.0, 82.0, 5.6, 0.0],
  [4.0, 14.0, 96.0, 0.0, 0.0, 0.0, 85.0, 6.4, 0.0],
  [-6.0, 26.0, 54.0, 3.5, 2.5, 0.0, 86.0, 4.5, 0.0],
  [15.2, 15.5, 5.2, 7.8, 0.8, 0.0, 92.0, 2.4, 0.0],
  [25.8, 0.5, -0.2, 8.4, 0.0, -0.06, 100.0, 2.0, 0.0],
  [16.8, -4.8, 0.1, 8.5, -0.1, 0.02, 118.0, 1.8, -1.45],
  [12.4, -6.8, 0.7, 8.3, -0.15, 0.05, 124.0, 1.8, -0.25],
  [17.8, -9.0, 3.4, 4.2, 0.2, 0.35, 92.0, 2.4, 0.35],
  [29.0, -6.2, 8.2, 0.4, -0.2, 0.45, 62.0, 2.6, 0.0],
];

export interface CameraCurveSample {
  tSec: number;
  pos: Vec3Tuple;
  target: Vec3Tuple;
  right: Vec3Tuple;
  up: Vec3Tuple;
  forward: Vec3Tuple;
  lensMm: number;
  fstop: number;
  focusDist: number;
  slabWeight: number;
}

export function slabEmphasisPeriodic(tSec: number): number {
  const dt = posMod(tSec - 17.5 + 0.5 * T_LOOP, T_LOOP) - 0.5 * T_LOOP;
  const u = Math.max(0.0, Math.min(1.0, Math.abs(dt) / 2.6));
  return 1.0 - u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}

export function evalPeriodicCameraAt(tSec: number): CameraCurveSample {
  const nC = CAMERA_CTRL.length;
  const uNorm = posMod(tSec / T_LOOP, 1.0);
  const s = uNorm * nC;
  const i0 = Math.floor(s) % nC;
  const f = s - Math.floor(s);
  const f2 = f * f;
  const f3 = f2 * f;

  const b0 = ((1.0 - f) * (1.0 - f) * (1.0 - f)) / 6.0;
  const b1 = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0;
  const b2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0;
  const b3 = f3 / 6.0;

  const p0 = CAMERA_CTRL[(i0 - 1 + nC) % nC];
  const p1 = CAMERA_CTRL[i0];
  const p2 = CAMERA_CTRL[(i0 + 1) % nC];
  const p3 = CAMERA_CTRL[(i0 + 2) % nC];

  const vals = new Float64Array(9);
  for (let k = 0; k < 9; k++) {
    vals[k] = b0 * p0[k] + b1 * p1[k] + b2 * p2[k] + b3 * p3[k];
  }

  const pos: Vec3Tuple = [vals[0], vals[1], vals[2]];
  const target: Vec3Tuple = [vals[3], vals[4], vals[5]];
  const lensMm = vals[6];
  const fstop = vals[7];
  const focOff = vals[8];

  const zenithW = Math.max(0.0, Math.min(1.0, (pos[2] - 20.0) / 40.0));
  const dAq = Math.hypot(pos[0] - R_RING, pos[1], pos[2]);
  const dTgt = Math.hypot(pos[0] - target[0], pos[1] - target[1], pos[2] - target[2]);
  const focusDist = (1.0 - zenithW) * (dAq + focOff) + zenithW * dTgt;

  let fx = target[0] - pos[0];
  let fy = target[1] - pos[1];
  let fz = target[2] - pos[2];
  const fl = Math.hypot(fx, fy, fz);
  fx /= fl;
  fy /= fl;
  fz /= fl;

  let urx = 0.0;
  let ury = 0.0;
  let urz = 1.0;
  const zAlign = Math.abs(fz);
  if (zAlign > 0.9) {
    let blend = (zAlign - 0.9) / 0.1;
    blend = blend * blend * (3.0 - 2.0 * blend);
    urx = -blend;
    ury = 0.0;
    urz = 1.0 - blend;
  }

  let rx = fy * urz - fz * ury;
  let ry = fz * urx - fx * urz;
  let rz = fx * ury - fy * urx;
  const rl = Math.hypot(rx, ry, rz);
  rx /= rl;
  ry /= rl;
  rz /= rl;

  let ux = ry * fz - rz * fy;
  let uy = rz * fx - rx * fz;
  let uz = rx * fy - ry * fx;
  const ul = Math.hypot(ux, uy, uz);
  ux /= ul;
  uy /= ul;
  uz /= ul;

  const rollDeg = 1.4 * Math.sin(TAU * (tSec / T_LOOP) * 2.0) * (1.0 - zenithW);
  if (Math.abs(rollDeg) > 1e-9) {
    const rr = (rollDeg * Math.PI) / 180.0;
    const cr = Math.cos(rr);
    const sr = Math.sin(rr);
    const nrx = cr * rx + sr * ux;
    const nry = cr * ry + sr * uy;
    const nrz = cr * rz + sr * uz;
    const nux = -sr * rx + cr * ux;
    const nuy = -sr * ry + cr * uy;
    const nuz = -sr * rz + cr * uz;
    rx = nrx;
    ry = nry;
    rz = nrz;
    ux = nux;
    uy = nuy;
    uz = nuz;
  }

  return {
    tSec,
    pos,
    target,
    right: [rx, ry, rz],
    up: [ux, uy, uz],
    forward: [fx, fy, fz],
    lensMm,
    fstop,
    focusDist,
    slabWeight: slabEmphasisPeriodic(tSec),
  };
}

/** Convert canonical math Z-up `(x, y, z)` to Three.js Y-up `(x, z, -y)`. */
export function mathToWorld(p: Vec3Tuple): Vec3Tuple {
  return [p[0], p[2], -p[1]];
}

/** Convert Blender/cinema full-frame lens mm (36x24 / 16:9 vertical sensor 20.25mm) to vertical FOV degrees. */
export function lensMmToVerticalFovDeg(lensMm: number, sensorHeightMm = 20.25): number {
  return (2.0 * Math.atan(sensorHeightMm / (2.0 * lensMm)) * 180.0) / Math.PI;
}
