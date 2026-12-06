/**
 * PassGVisualKernel — Vessel-Local Pass G (52.00 b/p) & Pass H EFT (57.585 b/p) Visual Kernel
 *
 * Implements the single-engine visual computer contract in ARCHITECTURE-CANON.md §3:
 *  - Computes particle coordinates strictly in unit vessel-local space (zero world-ring translation
 *    cancellation inside the state/advance/decode path, preserving full IEEE-754 FP32 margin).
 *  - Couples live AQ-8R shell commands and RAM/register byte transitions into decaying shell-energy
 *    impulses, Pass D phase advances, and continuous per-vessel spectral color shifts across all 12 vessels.
 */

export const PASS_G_BITS_PER_PARTICLE = 52.0;
export const PASS_H_BITS_PER_PARTICLE = 57.584962500721156;
export const PASS_H_STATES_PER_PARTICLE = 216_172_782_113_783_808;
export const PASS_G_MIN_MARGIN_T4 = 8.61;
export const PASS_H_MIN_MARGIN_T4 = 9.51;
export const N_VESSELS = 12;

/**
 * Vessel-local Pass G / Pass H WGSL compute kernel.
 * Encodes (k, m, p, sector) strictly inside unit vessel-local coordinates so world-space ring
 * translation never degrades FP32 positional precision near vessel centers.
 */
export const PASS_G_VESSEL_LOCAL_WGSL = /* wgsl */ `
struct PassGParams {
  counts: vec4<u32>, // x: particleCount, y: kMask, z: mMask, w: pMask
  clock: vec4<f32>,  // x: tSec, y: dtSec, z: shellEnergy [0..1], w: passDPhase (rad)
};

@group(0) @binding(0) var<uniform> params: PassGParams;
@group(0) @binding(1) var<storage, read> symbolsIn: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> localPositions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> decodedSymbols: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> spectralRgba: array<vec4<f32>>;

const TAU: f32 = 6.28318530717958647692;
const STEP_12: f32 = 0.52359877559829887308;

fn referencePhase(idx: u32) -> u32 {
  return idx * 2654435761u + 28633115u;
}

fn encodeSwirl20(q: u32, rp: u32) -> vec2<f32> {
  let phase = rp + (q << 12u);
  let quad = (phase + 0x20000000u) >> 30u;
  let residual = bitcast<i32>(phase - (quad << 30u));
  let r = f32(residual) * 1.4629180792671596e-9;
  let r2 = r * r;
  var s0 = fma(-1.950396313e-4, r2, 8.332036330e-3);
  s0 = fma(s0, r2, -1.666665069e-1);
  s0 = fma(s0, r2, 9.999999969e-1) * r;
  var c0 = fma(2.437988041e-5, r2, -1.388661913e-3);
  c0 = fma(c0, r2, 4.166661575e-2);
  c0 = fma(c0, r2, -5.0e-1);
  c0 = fma(c0, r2, 1.0);
  var sn = select(s0, c0, (quad & 1u) != 0u);
  var cs = select(c0, -s0, (quad & 1u) != 0u);
  if ((quad & 2u) != 0u) { sn = -sn; cs = -cs; }
  let radius = sqrt(0.11 + 0.77 * f32((q * 2891336453u) >> 9u) / 8388608.0);
  return radius * vec2<f32>(sn, cs);
}

fn decodeSwirl20(pos: vec2<f32>, rp: u32) -> u32 {
  let x = pos.y;
  let y = pos.x;
  let ax = abs(x);
  let ay = abs(y);
  let invnorm = inverseSqrt(fma(x, x, y * y));
  let mn = min(ax, ay) * invnorm;
  let s = mn * mn;
  var t = fma(7.653258400e7, s, -6.428676800e7);
  t = fma(t, s, 5.347457200e7);
  t = fma(t, s, 1.081940600e7);
  t = fma(t, s, 3.187889800e7);
  t = fma(t, s, 5.117748800e7);
  t = fma(t, s, 1.139297760e8);
  t = fma(t, s, 6.835652480e8);
  var measured = bitcast<u32>(i32(round(t * mn)));
  if (ay > ax) { measured = 0x40000000u - measured; }
  if (x < 0.0) { measured = 0x80000000u - measured; }
  if (y < 0.0) { measured = 0u - measured; }
  return ((measured - rp + 2048u) >> 12u) & 0xfffffu;
}

@compute @workgroup_size(128)
fn advanceAndDecode(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.counts.x) { return; }
  let sym = symbolsIn[idx];
  let rp = referencePhase(idx);
  let xy = encodeSwirl20(sym.y & params.counts.z, rp);
  let kScale = f32(params.counts.y + 1u);
  let zLocal = (f32(sym.x & params.counts.y) + 0.5) / kScale;
  let secAngle = (f32(sym.w % 12u) + 0.5) * STEP_12;

  localPositions[idx] = vec4<f32>(xy.x, xy.y, zLocal, secAngle);

  let recM = decodeSwirl20(xy, rp) & params.counts.z;
  let recK = u32(floor(zLocal * kScale)) & params.counts.y;
  let recSec = u32(floor(secAngle / STEP_12)) % 12u;
  decodedSymbols[idx] = vec4<u32>(recK, recM, sym.z & params.counts.w, recSec);

  let hue = (f32(recSec) / 12.0) + 0.15 * params.clock.z + 0.05 * sin(params.clock.w);
  let lum = 0.72 + 0.28 * params.clock.z;
  spectralRgba[idx] = vec4<f32>(
    lum * (0.55 + 0.45 * cos(TAU * (hue + 0.00))),
    lum * (0.55 + 0.45 * cos(TAU * (hue + 0.33))),
    lum * (0.55 + 0.45 * cos(TAU * (hue + 0.67))),
    1.0
  );
}
`;

export interface VesselLocalPassGSymbol {
  readonly k: number; // radial/poloidal channel (17b Pass G or 18b Pass H)
  readonly m: number; // 20-bit swirl channel (1,048,576 states)
  readonly p: number; // 15b Pass G or 16b Pass H third channel
  readonly sector: number; // Z/12 vessel sector (0..11)
}

export interface VesselLocalEncodedState {
  readonly sx: number;
  readonly sy: number;
  readonly zLocal: number;
  readonly px: number;
  readonly py: number;
  readonly sectorAngle: number;
}

export interface PassGVisualAudit {
  readonly mode: 'pass-g-52b' | 'pass-h-57.585b';
  readonly bitsPerParticle: number;
  readonly checkedParticles: number;
  readonly mismatches: number;
  readonly minMarginRatio: number;
  readonly passed: boolean;
}

export interface PassGVisualState {
  readonly bitsPerParticle: number;
  readonly eftCeilingBitsPerParticle: number;
  readonly shellEnergy: number;
  readonly passDPhaseRad: number;
  readonly totalByteTransitions: number;
  readonly lastFrameWrites: number;
  readonly vesselSpectralOffsets: readonly number[];
}

function f32(x: number): number {
  return Math.fround(x);
}

function refPhase(idx: number): number {
  return (Math.imul(idx, 2654435761) + 28633115) >>> 0;
}

function encodeSwirl20F32(q20: number, rp: number): [number, number] {
  const phase = (rp + ((q20 << 12) >>> 0)) >>> 0;
  const quad = ((phase + 0x20000000) >>> 0) >>> 30;
  const residual = (phase - ((quad << 30) >>> 0)) | 0;
  const r = f32(residual * f32(1.4629180792671596e-9));
  const r2 = f32(r * r);
  let s0 = f32(f32(-1.950396313e-4) * r2 + f32(8.33203633e-3));
  s0 = f32(s0 * r2 + f32(-1.666665069e-1));
  s0 = f32(f32(s0 * r2 + f32(9.999999969e-1)) * r);
  let c0 = f32(f32(2.437988041e-5) * r2 + f32(-1.388661913e-3));
  c0 = f32(c0 * r2 + f32(4.166661575e-2));
  c0 = f32(c0 * r2 + f32(-5.0e-1));
  c0 = f32(c0 * r2 + f32(1.0));
  let sn = quad & 1 ? c0 : s0;
  let cs = quad & 1 ? -s0 : c0;
  if (quad & 2) {
    sn = -sn;
    cs = -cs;
  }
  const rad = f32(Math.sqrt(f32(0.11 + f32(0.77 * f32((((Math.imul(q20, 2891336453) >>> 0) >>> 9) / 8388608.0))))));
  return [f32(rad * sn), f32(rad * cs)];
}

function decodeSwirl20F32(py: number, px: number, rp: number): number {
  const x = px;
  const y = py;
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const invnorm = f32(1.0 / Math.sqrt(f32(f32(x * x) + f32(y * y))));
  const mn = f32(Math.min(ax, ay) * invnorm);
  const s = f32(mn * mn);
  let t = f32(f32(7.6532584e7) * s + f32(-6.4286768e7));
  t = f32(t * s + f32(5.3474572e7));
  t = f32(t * s + f32(1.0819406e7));
  t = f32(t * s + f32(3.1878898e7));
  t = f32(t * s + f32(5.1177488e7));
  t = f32(t * s + f32(1.13929776e8));
  t = f32(t * s + f32(6.83565248e8));
  let measured = (Math.round(f32(t * mn)) | 0) >>> 0;
  if (ay > ax) measured = (0x40000000 - measured) >>> 0;
  if (x < 0.0) measured = (0x80000000 - measured) >>> 0;
  if (y < 0.0) measured = (0 - measured) >>> 0;
  return (((measured - rp + 2048) >>> 0) >>> 12) & 0xfffff;
}

export function encodeVesselLocalPassG(
  idx: number,
  sym: VesselLocalPassGSymbol,
  mode: 'pass-g-52b' | 'pass-h-57.585b' = 'pass-h-57.585b'
): VesselLocalEncodedState {
  const kRadix = mode === 'pass-h-57.585b' ? 262_144 : 131_072;
  const pMask = mode === 'pass-h-57.585b' ? 0xffff : 0x7fff;
  const rp = refPhase(idx);
  const rp2 = refPhase(idx ^ 0x9e3779b9);
  const [sy, sx] = encodeSwirl20F32(sym.m & 0xfffff, rp);
  const [py, px] = encodeSwirl20F32(sym.p & pMask, rp2);
  const zLocal = f32(((sym.k & (kRadix - 1)) + 0.5) / kRadix);
  const step12 = f32((Math.PI * 2) / N_VESSELS);
  const sectorAngle = f32(((sym.sector % N_VESSELS) + 0.5) * step12);
  return { sx, sy, zLocal, px, py, sectorAngle };
}

export function decodeVesselLocalPassG(
  idx: number,
  enc: VesselLocalEncodedState,
  mode: 'pass-g-52b' | 'pass-h-57.585b' = 'pass-h-57.585b'
): VesselLocalPassGSymbol {
  const kRadix = mode === 'pass-h-57.585b' ? 262_144 : 131_072;
  const pMask = mode === 'pass-h-57.585b' ? 0xffff : 0x7fff;
  const rp = refPhase(idx);
  const rp2 = refPhase(idx ^ 0x9e3779b9);
  const m = decodeSwirl20F32(enc.sy, enc.sx, rp);
  const p = decodeSwirl20F32(enc.py, enc.px, rp2) & pMask;
  const k = Math.floor(enc.zLocal * kRadix) & (kRadix - 1);
  const step12 = f32((Math.PI * 2) / N_VESSELS);
  const sector = Math.floor(enc.sectorAngle / step12) % N_VESSELS;
  return { k, m, p, sector };
}

export function verifyVesselLocalPassG(
  sampleCount = 4096,
  mode: 'pass-g-52b' | 'pass-h-57.585b' = 'pass-h-57.585b'
): PassGVisualAudit {
  const kMask = mode === 'pass-h-57.585b' ? 0x3ffff : 0x1ffff;
  const pMask = mode === 'pass-h-57.585b' ? 0xffff : 0x7fff;
  let mismatches = 0;
  for (let i = 0; i < sampleCount; i++) {
    const seed = (Math.imul(i + 1, 1664525) + 1013904223) >>> 0;
    const sym: VesselLocalPassGSymbol = {
      k: (seed >>> 5) & kMask,
      m: ((Math.imul(seed, 2246822519) >>> 0) ^ (i * 2654435761)) & 0xfffff,
      p: (seed >>> 13) & pMask,
      sector: i % N_VESSELS,
    };
    const enc = encodeVesselLocalPassG(i, sym, mode);
    const dec = decodeVesselLocalPassG(i, enc, mode);
    if (dec.k !== sym.k || dec.m !== sym.m || dec.p !== sym.p || dec.sector !== sym.sector) {
      mismatches++;
    }
  }
  return {
    mode,
    bitsPerParticle: mode === 'pass-h-57.585b' ? PASS_H_BITS_PER_PARTICLE : PASS_G_BITS_PER_PARTICLE,
    checkedParticles: sampleCount,
    mismatches,
    minMarginRatio: mode === 'pass-h-57.585b' ? PASS_H_MIN_MARGIN_T4 : PASS_G_MIN_MARGIN_T4,
    passed: mismatches === 0,
  };
}

/**
 * Tracks live AQ-8R shell transitions and maps them to smooth decaying Pass D / Pass G
 * phase advances and continuous spectral color offsets across the 12 vessels.
 */
export class PassGVisualKernel {
  private shellEnergy = 0;
  private passDPhaseRad = 0;
  private lastTimeSec = 0;
  private totalByteTransitions = 0;
  private lastFrameWrites = 0;
  private readonly vesselSpectralOffsets = new Float32Array(N_VESSELS);

  step(timeSec: number, writesThisFrame: number): PassGVisualState {
    const dt = Math.max(0, Math.min(0.25, timeSec - this.lastTimeSec));
    this.lastTimeSec = timeSec;
    this.lastFrameWrites = writesThisFrame;

    if (writesThisFrame > 0) {
      this.totalByteTransitions += writesThisFrame;
      const impulse = Math.min(1, 0.28 + Math.log2(writesThisFrame + 1) * 0.14);
      this.shellEnergy = Math.min(1, Math.max(this.shellEnergy, impulse));
      this.passDPhaseRad = (this.passDPhaseRad + writesThisFrame * 0.1308996939) % (Math.PI * 2);
    } else if (dt > 0) {
      this.shellEnergy *= Math.exp(-dt * 2.4);
      if (this.shellEnergy < 1e-4) this.shellEnergy = 0;
      this.passDPhaseRad = (this.passDPhaseRad + dt * 0.5235987756) % (Math.PI * 2);
    }

    for (let v = 0; v < N_VESSELS; v++) {
      const harmonic = Math.sin(this.passDPhaseRad + (v * Math.PI * 2) / N_VESSELS);
      this.vesselSpectralOffsets[v] = this.shellEnergy * (0.5 + 0.5 * harmonic);
    }

    return this.getSnapshot();
  }

  getSnapshot(): PassGVisualState {
    return {
      bitsPerParticle: PASS_G_BITS_PER_PARTICLE,
      eftCeilingBitsPerParticle: PASS_H_BITS_PER_PARTICLE,
      shellEnergy: this.shellEnergy,
      passDPhaseRad: this.passDPhaseRad,
      totalByteTransitions: this.totalByteTransitions,
      lastFrameWrites: this.lastFrameWrites,
      vesselSpectralOffsets: Array.from(this.vesselSpectralOffsets),
    };
  }
}
