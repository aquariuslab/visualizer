import {
  H_VESSEL,
  N_VESSELS,
  OMEGA_SWIRL,
  R_RING,
  R_VESSEL,
  TAU,
  TAU_PER_SEC,
  getAquariusMathBundle,
  vesselAngle,
} from './aquarius';
import { RAM_BYTES } from '../computer/isa';

/**
 * Exact multi-channel frequency-division particle state math (`src/math/particleChannels.ts`).
 *
 * Direct TypeScript/float32 reference port of `aquariuslab/aquarius`
 * `bench/job_particle_channels/channels_kernels.cu` (commit cb39b20) and the
 * multi-channel frequency-division colour definition:
 *
 *   Each byte b in 0..255 is held by its particles as:
 *     b = k + 12*m + 144*s,   k in Z/12,  m in Z/12,  s in {0, 1}
 *   where:
 *     - Channel 1 (meridional clock psi): phase offset 2*pi*k/12 on rational shell s
 *     - Channel 2 (swirl clock lam, Theorem A5, omega_lam = pi/6): phase offset 2*pi*m/12
 *     - Channel 3 (rational shell s): T_psi = 72/n, n in {16, 15, 14, 13, 12}, recovered via
 *       invariant radius a = sqrt((0.5 - u)^2 + u*w^2) and Voronoi midpoints c_shell_mid[0..3]
 *
 *   Colour is computed strictly from the DECODED symbols (k, m, s):
 *     - hue        = 360 deg * k / 12
 *     - brightness = monotonic step in m / 12
 *     - band       = palette saturation/gain band selected by shell s
 */

export const CHANNEL_RADIX_K = 12;
export const CHANNEL_RADIX_M = 12;
export const CHANNEL_SHELL_COUNT = 2; // s in {0, 1} covers 12*12*2 = 288 >= 256 byte values
export const CHANNEL_TABLE_W = 2048;

export const AQ8R_RAM_BYTE_COUNT = RAM_BYTES; // 240
export const AQ8R_REG_BYTE_COUNT = 7; // R0, R1, R2, R3, PC_LO, PC_HI, FLAGS
export const AQ8R_CHANNEL_BYTE_COUNT = AQ8R_RAM_BYTE_COUNT + AQ8R_REG_BYTE_COUNT; // 247

export const CHANNEL_SLOT_OFFSET = {
  RAM: 0,      // 0..239
  R0: 240,
  R1: 241,
  R2: 242,
  R3: 243,
  PC_LO: 244,
  PC_HI: 245,
  FLAGS: 246,
} as const;

export const CHANNEL_SLOT_NAMES_REGS = [
  'R0',
  'R1',
  'R2',
  'R3',
  'PC_LO',
  'PC_HI',
  'FLAGS',
] as const;

// Exact float32 constants matching channels_kernels.cu
export const TAU_F = Math.fround(6.28318530717958647692);
export const PI_F = Math.fround(3.14159265358979323846);
export const INV_TAU_F = Math.fround(0.15915494309189533577);
export const R_VESSEL_F = Math.fround(R_VESSEL);
export const H_VESSEL_F = Math.fround(H_VESSEL);
export const R_RING_F = Math.fround(R_RING);
export const TAU_PER_SEC_F = Math.fround(TAU_PER_SEC);
export const OMEGA_SWIRL_F = Math.fround(OMEGA_SWIRL);

/**
 * Palette bands per rational shell s in {0..4}:
 * - s = 0 (n = 16, bytes 0..143): vivid saturated spectral band
 * - s = 1 (n = 15, bytes 144..255): luminous silvered pastel band
 * Hue 360*k/12 is preserved identically across all bands; brightness steps monotonically with m/12.
 */
export const SHELL_COLOR_BANDS: readonly (readonly [sat: number, gain: number])[] = [
  [0.92, 1.0],
  [0.42, 1.28],
  [0.72, 1.12],
  [0.55, 1.2],
  [0.25, 1.35],
] as const;

export const BRIGHTNESS_FLOOR = 0.3;
export const BRIGHTNESS_SPAN = 0.7;

/** Measured worst-case margin reference from channels bench cb39b20 (T=1, 12x12x5). */
export const BENCH_MARGIN_REFERENCE = {
  psiMarginRatio: 61004,
  lamMarginRatio: 168933,
  shellAMarginRatio: 22422,
  dist3dMarginRatio: 8383,
} as const;

export interface ChannelSymbols {
  readonly k: number; // 0..11 meridional
  readonly m: number; // 0..11 swirl
  readonly s: number; // 0..1 (or 0..4) rational shell
}

export interface ChannelTableBundle {
  readonly tableW: number;
  readonly shellA: Float32Array;        // length 5
  readonly shellMid: Float32Array;      // length 4
  readonly shellOmegaPsi: Float32Array; // length 5
  readonly vesselCos: Float32Array;     // length 12
  readonly vesselSin: Float32Array;     // length 12
  readonly invTab0: Float32Array;       // 5 * 2048
  readonly invTab1: Float32Array;       // 5 * 2048
  readonly fwdTab0: Float32Array;       // 5 * 2048
  readonly fwdTab1: Float32Array;       // 5 * 2048
}

export interface DecodedChannelParticle {
  readonly k: number;
  readonly m: number;
  readonly s: number;
  readonly byte: number;
  readonly psiMeas: number;
  readonly lamMeas: number;
  readonly aMeas: number;
}

export interface ChannelMarginAudit {
  readonly sampleCount: number;
  readonly maxErrPsiRad: number;
  readonly minSepPsiRad: number;
  readonly psiMarginRatio: number;
  readonly maxErrLamRad: number;
  readonly minSepLamRad: number;
  readonly lamMarginRatio: number;
  readonly maxErrShellA: number;
  readonly minSepShellA: number;
  readonly shellMarginRatio: number;
  readonly maxErr3dM: number;
  readonly minSep3dM: number;
  readonly dist3dMarginRatio: number;
  readonly passed: boolean;
}

let cachedChannelTables: ChannelTableBundle | null = null;

/** Build exact float32 forward/inverse shell tables matching `bench/job_particle_channels/run.py`. */
export function getChannelTableBundle(): ChannelTableBundle {
  if (cachedChannelTables) return cachedChannelTables;

  const mathBundle = getAquariusMathBundle(CHANNEL_TABLE_W);
  const W = CHANNEL_TABLE_W;
  const shellA = new Float32Array(5);
  const shellMid = new Float32Array(4);
  const shellOmegaPsi = new Float32Array(5);
  const invTab0 = new Float32Array(5 * W);
  const invTab1 = new Float32Array(5 * W);
  const fwdTab0 = new Float32Array(5 * W);
  const fwdTab1 = new Float32Array(5 * W);

  for (let s = 0; s < 5; s++) {
    const spec = mathBundle.shells[s];
    shellA[s] = Math.fround(spec.a);
    shellOmegaPsi[s] = Math.fround(TAU / spec.period);

    const rowOff = s * W;
    for (let i = 0; i < W; i++) {
      const th0 = mathBundle.inverseTables[rowOff + i];
      const next = (i + 1) % W;
      let th1 = mathBundle.inverseTables[rowOff + next];
      if (next === 0) th1 = Math.fround(th1 + TAU_F);
      invTab0[rowOff + i] = th0;
      invTab1[rowOff + i] = th1;

      const psi0 = Math.fround(spec.solver.psiTab[i]);
      const psi1 = Math.fround(spec.solver.psiTab[i + 1]);
      fwdTab0[rowOff + i] = psi0;
      fwdTab1[rowOff + i] = psi1;
    }
  }

  for (let i = 0; i < 4; i++) {
    shellMid[i] = Math.fround(0.5 * (mathBundle.shells[i].a + mathBundle.shells[i + 1].a));
  }

  const vesselCos = new Float32Array(N_VESSELS);
  const vesselSin = new Float32Array(N_VESSELS);
  for (let v = 0; v < N_VESSELS; v++) {
    const phi = vesselAngle(v);
    vesselCos[v] = Math.fround(Math.cos(phi));
    vesselSin[v] = Math.fround(Math.sin(phi));
  }

  cachedChannelTables = {
    tableW: W,
    shellA,
    shellMid,
    shellOmegaPsi,
    vesselCos,
    vesselSin,
    invTab0,
    invTab1,
    fwdTab0,
    fwdTab1,
  };
  return cachedChannelTables;
}

/** Encode byte b in 0..255 into exact symbols b = k + 12*m + 144*s (k, m in Z/12, s in {0, 1}). */
export function encodeByteToChannels(byteVal: number): ChannelSymbols {
  const b = byteVal & 0xff;
  const k = b % CHANNEL_RADIX_K;
  const rem = Math.floor(b / CHANNEL_RADIX_K);
  const m = rem % CHANNEL_RADIX_M;
  const s = Math.floor(rem / CHANNEL_RADIX_M);
  return { k, m, s };
}

/** Rebuild byte b = k + 12*m + 144*s from decoded channel symbols. */
export function decodeChannelsToByte(k: number, m: number, s: number): number {
  return k + CHANNEL_RADIX_K * m + CHANNEL_RADIX_K * CHANNEL_RADIX_M * s;
}

/** Pack AQ-8R 240 RAM bytes + registers (R0..R3, PC_LO, PC_HI, FLAGS) into 247 bytes. */
export function packAq8rStateBytes(
  ramBytes: ArrayLike<number>,
  regs: readonly [number, number, number, number],
  pc: number,
  z: number,
  c: number,
  halt: number,
  out: Uint8Array = new Uint8Array(AQ8R_CHANNEL_BYTE_COUNT)
): Uint8Array {
  const nRam = Math.min(AQ8R_RAM_BYTE_COUNT, ramBytes.length);
  for (let i = 0; i < nRam; i++) {
    out[i] = ramBytes[i] & 0xff;
  }
  for (let i = nRam; i < AQ8R_RAM_BYTE_COUNT; i++) {
    out[i] = 0;
  }
  out[CHANNEL_SLOT_OFFSET.R0] = regs[0] & 0xff;
  out[CHANNEL_SLOT_OFFSET.R1] = regs[1] & 0xff;
  out[CHANNEL_SLOT_OFFSET.R2] = regs[2] & 0xff;
  out[CHANNEL_SLOT_OFFSET.R3] = regs[3] & 0xff;
  out[CHANNEL_SLOT_OFFSET.PC_LO] = pc & 0xff;
  out[CHANNEL_SLOT_OFFSET.PC_HI] = (pc >> 8) & 0x0f;
  out[CHANNEL_SLOT_OFFSET.FLAGS] = ((z & 1) | ((c & 1) << 1) | ((halt & 1) << 2)) & 0xff;
  return out;
}

/**
 * Deterministic bench pattern shown when no visitor program is running:
 * 247 distinct bytes (0..246) spanning all 12 meridional hues k, all 12 swirl brightness steps m,
 * and both rational shells s in {0, 1}.
 */
export function buildBenchPatternBytes(
  out: Uint8Array = new Uint8Array(AQ8R_CHANNEL_BYTE_COUNT)
): Uint8Array {
  for (let i = 0; i < AQ8R_CHANNEL_BYTE_COUNT; i++) {
    out[i] = i & 0xff;
  }
  return out;
}

/** Exact float32 periodic wrap into [0, 2*pi) matching `wrap_tau` in `channels_kernels.cu`. */
export function wrapTauF32(x: number): number {
  const xf = Math.fround(x);
  return Math.fround(xf - Math.fround(TAU_F * Math.floor(Math.fround(xf * INV_TAU_F))));
}

/** Exact shortest angular distance on S^1 matching `ang_dist` in `channels_kernels.cu`. */
export function angDistF32(a: number, b: number): number {
  const d = wrapTauF32(Math.abs(Math.fround(Math.fround(a) - Math.fround(b))));
  return d > PI_F ? Math.fround(TAU_F - d) : d;
}

/** Exact 32-bit unsigned hash to [0, 2*pi) matching `hash_to_tau` in `channels_kernels.cu`. */
export function hashToTau(xIn: number): number {
  let x = ((xIn >>> 0) + 0x9e3779b9) >>> 0;
  x = Math.imul((x ^ (x >>> 16)) >>> 0, 0x85ebca6b) >>> 0;
  x = Math.imul((x ^ (x >>> 13)) >>> 0, 0xc2b2ae35) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return Math.fround((x & 0x00ffffff) * Math.fround(TAU_F / 16777216.0));
}

export function basePsi(idx: number): number {
  return hashToTau(idx >>> 0);
}

export function baseLam(idx: number): number {
  return hashToTau(((idx >>> 0) ^ 0xa5a55a5a) >>> 0);
}

/** Exact periodic table interpolation matching `lookup_table_periodic` in `channels_kernels.cu`. */
export function lookupTablePeriodicF32(
  tab0: Float32Array,
  tab1: Float32Array,
  shell: number,
  angle: number
): number {
  const aMod = wrapTauF32(angle);
  const idxF = Math.fround(aMod * Math.fround(INV_TAU_F * CHANNEL_TABLE_W));
  const iFloor = Math.floor(idxF);
  const i0 = iFloor & (CHANNEL_TABLE_W - 1);
  const frac = Math.fround(idxF - iFloor);
  const off = shell * CHANNEL_TABLE_W + i0;
  const t0 = tab0[off];
  const t1 = tab1[off];
  return Math.fround(t0 + Math.fround(frac * Math.fround(t1 - t0)));
}

/** Write byte b into particle idx's phase offsets (psi0, lam0, shell) matching `write_channels_kernel`. */
export function writeChannelParticleF32(
  idx: number,
  byteVal: number
): { psi0: number; lam0: number; shell: number } {
  const { k, m, s } = encodeByteToChannels(byteVal);
  const step12 = Math.fround(TAU_F / CHANNEL_RADIX_K);
  const p0 = wrapTauF32(Math.fround(basePsi(idx) + Math.fround(k * step12)));
  const l0 = wrapTauF32(Math.fround(baseLam(idx) + Math.fround(m * step12)));
  return { psi0: p0, lam0: l0, shell: s };
}

/** Advance particle idx to exact 3D world position (xw, yw, zw) matching `advance_particles_step_kernel`. */
export function advanceChannelParticleF32(
  tables: ChannelTableBundle,
  idx: number,
  psi0: number,
  lam0: number,
  shell: number,
  tSec: number
): [number, number, number] {
  const f = Math.fround;
  const vessel = idx % N_VESSELS;
  const aVal = tables.shellA[shell];
  const omegaPsi = tables.shellOmegaPsi[shell];

  const tau = f(f(tSec) * TAU_PER_SEC_F);
  const phase = f(f(psi0) + f(omegaPsi * tau));
  const theta = lookupTablePeriodicF32(tables.invTab0, tables.invTab1, shell, phase);

  const cs = f(Math.cos(theta));
  const sn = f(Math.sin(theta));
  const u = f(0.5 - f(aVal * cs));
  const su = f(Math.sqrt(Math.max(u, 1e-6)));
  const w = f(f(aVal * sn) / su);

  const lam = f(f(lam0) + f(tau * OMEGA_SWIRL_F));
  const xl = f(f(su * f(Math.sin(lam))) * R_VESSEL_F);
  const yl = f(f(su * f(Math.cos(lam))) * R_VESSEL_F);
  const zl = f(w * H_VESSEL_F);

  const cn = tables.vesselCos[vessel];
  const snp = tables.vesselSin[vessel];
  const xw = f(f(cn * R_RING_F) + f(xl * cn) - f(yl * snp));
  const yw = f(f(snp * R_RING_F) + f(xl * snp) + f(yl * cn));
  return [xw, yw, zl];
}

/**
 * Decode ALL three channels (k, m, s) and rebuild byte b = k + 12*m + 144*s STRICTLY from
 * 3D world position (xw, yw, zw) alone — exact port of `read_and_verify_channels_kernel`.
 * Never reads psi0, lam0, shell, or RAM.
 */
export function decodeChannelFromPositionF32(
  tables: ChannelTableBundle,
  idx: number,
  xw: number,
  yw: number,
  zw: number,
  tSec: number
): DecodedChannelParticle {
  const f = Math.fround;
  const vessel = idx % N_VESSELS;
  const cn = tables.vesselCos[vessel];
  const snp = tables.vesselSin[vessel];

  // 1. Invert vessel ring transform -> local (xl, yl, zl)
  const dx = f(f(xw) - f(cn * R_RING_F));
  const dy = f(f(yw) - f(snp * R_RING_F));
  const xl = f(f(dx * cn) + f(dy * snp));
  const yl = f(f(-dx * snp) + f(dy * cn));
  const zl = f(zw);

  const u = f(f(f(xl * xl) + f(yl * yl)) / f(R_VESSEL_F * R_VESSEL_F));
  const w = f(zl / H_VESSEL_F);
  const du = f(0.5 - u);
  const tau = f(f(tSec) * TAU_PER_SEC_F);

  // 2. Channel 3: shell index from torus invariant a_meas = sqrt((0.5 - u)^2 + u*w^2)
  const aMeas = f(Math.sqrt(f(f(du * du) + f(u * f(w * w)))));
  const sRec =
    (aMeas >= tables.shellMid[0] ? 1 : 0) +
    (aMeas >= tables.shellMid[1] ? 1 : 0) +
    (aMeas >= tables.shellMid[2] ? 1 : 0) +
    (aMeas >= tables.shellMid[3] ? 1 : 0);

  // 3. Channel 2: swirl phase (Theorem A5) directly from local (xl, yl)
  let lamMeas = f(Math.atan2(xl, yl));
  if (lamMeas < 0.0) lamMeas = f(lamMeas + TAU_F);
  const deltaLam = wrapTauF32(f(lamMeas - baseLam(idx) - f(tau * OMEGA_SWIRL_F)));
  const scL = f(deltaLam * f(CHANNEL_RADIX_M * INV_TAU_F));
  let mRec = Math.floor(f(scL + 0.5)) % CHANNEL_RADIX_M;
  if (mRec < 0) mRec += CHANNEL_RADIX_M;

  // 4. Channel 1: meridional phase using recovered shell sRec
  const su = f(Math.sqrt(Math.max(u, 1e-6)));
  let thMeas = f(Math.atan2(f(w * su), du));
  if (thMeas < 0.0) thMeas = f(thMeas + TAU_F);
  const psiMeas = lookupTablePeriodicF32(tables.fwdTab0, tables.fwdTab1, sRec, thMeas);
  const deltaPsi = wrapTauF32(f(psiMeas - basePsi(idx) - f(tables.shellOmegaPsi[sRec] * tau)));
  const scP = f(deltaPsi * f(CHANNEL_RADIX_K * INV_TAU_F));
  let kRec = Math.floor(f(scP + 0.5)) % CHANNEL_RADIX_K;
  if (kRec < 0) kRec += CHANNEL_RADIX_K;

  const byte = decodeChannelsToByte(kRec, mRec, sRec);
  return { k: kRec, m: mRec, s: sRec, byte, psiMeas, lamMeas, aMeas };
}

/**
 * Compute linear RGB colour STRICTLY from decoded frequency-channel symbols (k, m, s):
 *   - Hue        = 360 deg * k / 12
 *   - Brightness = monotonic step in m / 12
 *   - Band       = shell s saturation/gain band
 * Branchless HSV-to-RGB identical to the WGSL/TSL shader.
 */
export function channelSymbolsToRgb(
  k: number,
  m: number,
  s: number
): [number, number, number] {
  const h = (((k % CHANNEL_RADIX_K) + CHANNEL_RADIX_K) % CHANNEL_RADIX_K) / CHANNEL_RADIX_K;
  const mClamped = Math.max(0, Math.min(CHANNEL_RADIX_M - 1, m));
  const bandIdx = Math.max(0, Math.min(SHELL_COLOR_BANDS.length - 1, s));
  const [sat, gain] = SHELL_COLOR_BANDS[bandIdx];
  const val = (BRIGHTNESS_FLOOR + BRIGHTNESS_SPAN * (mClamped / CHANNEL_RADIX_M)) * gain;

  const h6 = h * 6.0;
  const rRaw = Math.max(0, Math.min(1, Math.abs(((h6 + 0.0) % 6.0) - 3.0) - 1.0));
  const gRaw = Math.max(0, Math.min(1, Math.abs(((h6 + 4.0) % 6.0) - 3.0) - 1.0));
  const bRaw = Math.max(0, Math.min(1, Math.abs(((h6 + 2.0) % 6.0) - 3.0) - 1.0));

  return [
    ((rRaw - 1.0) * sat + 1.0) * val,
    ((gRaw - 1.0) * sat + 1.0) * val,
    ((bRaw - 1.0) * sat + 1.0) * val,
  ];
}

function evalLocal3dF32(
  tables: ChannelTableBundle,
  sh: number,
  psiT: number,
  lamT: number
): [number, number, number] {
  const f = Math.fround;
  const aVal = tables.shellA[sh];
  const th = lookupTablePeriodicF32(tables.invTab0, tables.invTab1, sh, psiT);
  const u = f(0.5 - f(aVal * f(Math.cos(th))));
  const su = f(Math.sqrt(Math.max(u, 1e-6)));
  const w = f(f(aVal * f(Math.sin(th))) / su);
  return [
    f(f(su * f(Math.sin(lamT))) * R_VESSEL_F),
    f(f(su * f(Math.cos(lamT))) * R_VESSEL_F),
    f(w * H_VESSEL_F),
  ];
}

/**
 * Exhaustive per-channel worst-case readout margin audit ported from `audit_channels_margin_kernel`
 * in `channels_kernels.cu`.
 */
export function auditChannelMarginsF32(
  tables: ChannelTableBundle,
  positions: Float32Array, // N * 4 (xw, yw, zw, vessel)
  expectedBytes: ArrayLike<number>, // length N (expected byte per particle)
  tSec: number
): ChannelMarginAudit {
  const f = Math.fround;
  const N = expectedBytes.length;
  const tau = f(f(tSec) * TAU_PER_SEC_F);
  const stepPsi = f(TAU_F / CHANNEL_RADIX_K);
  const stepLam = f(TAU_F / CHANNEL_RADIX_M);

  let maxErrPsi = 0;
  let maxErrLam = 0;
  let maxErrA = 0;
  let minSepA = Infinity;
  let maxErr3d = 0;
  let minSep3d = Infinity;

  for (let idx = 0; idx < N; idx++) {
    const xw = positions[idx * 4 + 0];
    const yw = positions[idx * 4 + 1];
    const zw = positions[idx * 4 + 2];
    const dec = decodeChannelFromPositionF32(tables, idx, xw, yw, zw, tSec);
    const { k, m, s } = encodeByteToChannels(expectedBytes[idx]);

    const bp = basePsi(idx);
    const bl = baseLam(idx);
    const psiTrue = wrapTauF32(f(bp + f(k * stepPsi) + f(tables.shellOmegaPsi[s] * tau)));
    const lamTrue = wrapTauF32(f(bl + f(m * stepLam) + f(tau * OMEGA_SWIRL_F)));

    const errPsi = angDistF32(dec.psiMeas, psiTrue);
    const errLam = angDistF32(dec.lamMeas, lamTrue);
    const errA = Math.abs(dec.aMeas - tables.shellA[s]);
    if (errPsi > maxErrPsi) maxErrPsi = errPsi;
    if (errLam > maxErrLam) maxErrLam = errLam;
    if (errA > maxErrA) maxErrA = errA;

    if (s > 0) {
      const da = Math.abs(tables.shellA[s] - tables.shellA[s - 1]);
      if (da < minSepA) minSepA = da;
    }
    if (s < CHANNEL_SHELL_COUNT - 1) {
      const da = Math.abs(tables.shellA[s + 1] - tables.shellA[s]);
      if (da < minSepA) minSepA = da;
    }

    const vessel = idx % N_VESSELS;
    const cn = tables.vesselCos[vessel];
    const snp = tables.vesselSin[vessel];
    const dx = f(xw - f(cn * R_RING_F));
    const dy = f(yw - f(snp * R_RING_F));
    const xl = f(f(dx * cn) + f(dy * snp));
    const yl = f(f(-dx * snp) + f(dy * cn));
    const zl = zw;

    const [xlt, ylt, zlt] = evalLocal3dF32(tables, s, psiTrue, lamTrue);
    const err3d = Math.hypot(xl - xlt, yl - ylt, zl - zlt);
    if (err3d > maxErr3d) maxErr3d = err3d;

    for (const dk of [-1, 1]) {
      const nb = (k + dk + CHANNEL_RADIX_K) % CHANNEL_RADIX_K;
      const psiNb = wrapTauF32(f(bp + f(nb * stepPsi) + f(tables.shellOmegaPsi[s] * tau)));
      const [xn, yn, zn] = evalLocal3dF32(tables, s, psiNb, lamTrue);
      const d3 = Math.hypot(xlt - xn, ylt - yn, zlt - zn);
      if (d3 < minSep3d) minSep3d = d3;
    }
    for (const dm of [-1, 1]) {
      const nb = (m + dm + CHANNEL_RADIX_M) % CHANNEL_RADIX_M;
      const lamNb = wrapTauF32(f(bl + f(nb * stepLam) + f(tau * OMEGA_SWIRL_F)));
      const [xn, yn, zn] = evalLocal3dF32(tables, s, psiTrue, lamNb);
      const d3 = Math.hypot(xlt - xn, ylt - yn, zlt - zn);
      if (d3 < minSep3d) minSep3d = d3;
    }
    for (const ds of [-1, 1]) {
      const shNb = s + ds;
      if (shNb >= 0 && shNb < CHANNEL_SHELL_COUNT) {
        const psiNb = wrapTauF32(f(bp + f(k * stepPsi) + f(tables.shellOmegaPsi[shNb] * tau)));
        const [xn, yn, zn] = evalLocal3dF32(tables, shNb, psiNb, lamTrue);
        const d3 = Math.hypot(xlt - xn, ylt - yn, zlt - zn);
        if (d3 < minSep3d) minSep3d = d3;
      }
    }
  }

  const psiMarginRatio = maxErrPsi > 0 ? stepPsi / maxErrPsi : Infinity;
  const lamMarginRatio = maxErrLam > 0 ? stepLam / maxErrLam : Infinity;
  const shellMarginRatio = maxErrA > 0 ? minSepA / maxErrA : Infinity;
  const dist3dMarginRatio = maxErr3d > 0 ? minSep3d / maxErr3d : Infinity;

  return {
    sampleCount: N,
    maxErrPsiRad: maxErrPsi,
    minSepPsiRad: stepPsi,
    psiMarginRatio,
    maxErrLamRad: maxErrLam,
    minSepLamRad: stepLam,
    lamMarginRatio,
    maxErrShellA: maxErrA,
    minSepShellA: minSepA,
    shellMarginRatio,
    maxErr3dM: maxErr3d,
    minSep3dM: minSep3d,
    dist3dMarginRatio,
    passed:
      psiMarginRatio > 1000 &&
      lamMarginRatio > 1000 &&
      shellMarginRatio > 1000 &&
      dist3dMarginRatio > 100,
  };
}
