/**
 * Browser-Safe R02 Geometric Kernel Codecs (Pass D 16 b/p, Pass H 57.585 b/p, M1 Gray-Stride).
 *
 * Reuses the exact FP32 (Math.fround / EFT FMA) math and binary Chebyshev/turn tables
 * from staged `runtime/kernels/ts/geometry_runtime.mjs` and `runtime/kernels/ts/webgpu_adapters.mjs`,
 * replacing `node:fs` table loading with pure browser `ArrayBuffer` parsing so it runs
 * identically in browser DOM, Web Workers, and Node/Vitest.
 */

const f32 = Math.fround;

export const PASS_D_CONSTANTS = Object.freeze({
  TAU_F: f32(6.28318530717958647692),
  PI_F: f32(3.14159265358979323846),
  HALF_PI_F: f32(1.57079632679489661923),
  INV_TAU_F: f32(0.15915494309189533577),
  R_VESSEL_F: f32(1.6),
  INV_R_VESSEL2_F: f32(1.0 / (1.6 * 1.6)),
  H_VESSEL_F: f32(0.96),
  INV_H_VESSEL_F: f32(1.0 / 0.96),
  R_RING_F: f32(8.4),
  DT_TAU_F: f32((1.0 / 30.0) * 2.4),
  SWIRL_TURN_DT_F: f32(((Math.PI / 6.0) * ((1.0 / 30.0) * 2.4)) / (2.0 * Math.PI)),
  TABLE_W: 2048,
  INV_TAU_TAB_F: f32(0.15915494309189533577 * 2048.0),
});

export const PASS_GH_CONSTANTS = Object.freeze({
  A_MIN: f32(0.12),
  A_MAX: f32(0.4),
  TWO32_F: f32(4294967296.0),
  TAU_OVER_2_32_F: f32(1.46291811997656396e-9),
  TAN15_F: f32(0.26794919243112270647),
  TAN75_F: f32(3.73205080756887729353),
  INV_AUX_SCALE_F: f32(1.0 / 65536.0),
  W_HALF: 1024,
  SWIRL_U32_DT: 28633115,
});

export interface GeometryTablesManifest {
  pass_d: {
    shell_a: number[];
    shell_inv_a: number[];
    shell_om_tdt: number[];
    vessel_cos: number[];
    vessel_sin: number[];
  };
  pass_g: {
    poly_om: number[];
    r_params: number[];
    q_scales: number[];
    v_xring: number[];
    v_yring: number[];
  };
  pass_h: {
    poly_om: number[];
    r_params: number[];
    scales: number[];
    v_xring: number[];
    v_yring: number[];
  };
}

export interface PassDTables {
  shellA: Float32Array;
  shellInvA: Float32Array;
  shellOmTdt: Float32Array;
  vesselCos: Float32Array;
  vesselSin: Float32Array;
  sigPsi: Float32Array;
  sigLam: Float32Array;
  tabThF2: Float32Array;
  tabPsiTF2: Float32Array;
}

export interface PassHTables {
  tabThU32: Uint32Array;
  tabPsiU32: Uint32Array;
  polyOm: Float32Array;
  rParams: Float32Array;
  scales: Float32Array;
  vXring: Float32Array;
  vYring: Float32Array;
}

export interface BrowserGeometryFixtures {
  manifest: GeometryTablesManifest;
  passD: PassDTables;
  passH: PassHTables;
}

export interface ParticleStorageFootprint {
  sharedTableBytes: number;
  sharedConstantBytes: number;
  residentBytesPerParticle: number;
  temporaryCoordBytesPerParticle: number;
  logicalBitsPerParticle: number;
  usableIntegerBitsPerParticle: number;
}

export interface BrowserParticleWordCodec {
  readonly family: 'pass_h' | 'pass_d';
  readonly mode: 'coordinate' | 'packed-coordinate-roundtrip';
  readonly bitsPerParticle: number;
  readonly particlesPerWord32: number;
  readonly payloadBytesPerParticle?: number;
  readonly payloadBitsPerParticle?: number;
  readonly packingMode?: 'full-state-56bit-7byte' | 'full-state-48bit-6byte' | 'word32-legacy';
  readonly footprint: ParticleStorageFootprint;
  encodeWord32(word: number, slotIndex: number, step: number, auxTag16?: number, sec?: number): Float32Array;
  decodeWord32(coords: Float32Array, slotIndex: number, step: number): number;
  encodeFullStateInto?(
    lo32: number,
    hi24: number,
    slotIndex: number,
    step: number,
    outCoords: Float32Array,
    outOffset?: number,
    spareAux?: number
  ): void;
  decodeFullStateFrom?(
    coords: Float32Array,
    offset: number,
    slotIndex: number,
    step: number,
    outPair: Uint32Array
  ): Uint32Array;
  decodeRawFieldsFrom?(
    coords: Float32Array,
    offset: number,
    slotIndex: number,
    step: number
  ): { kp: number; kl: number; sh: number; sec: number };
  decodeFull?(coords: Float32Array, slotIndex: number, step: number): {
    word32: number;
    auxTag: number;
    sec: number;
    kp?: number;
    kl?: number;
    sh?: number;
  };
  roundtripWord32(
    word: number,
    slotIndex: number,
    step: number,
    auxTag16?: number,
    sec?: number
  ): { word: number; coords: Float32Array };
}

export function fma32(a: number, b: number, c: number): number {
  return f32(f32(a) * f32(b) + f32(c));
}

export function rintEven(x: number): number {
  const fl = Math.floor(x);
  const diff = x - fl;
  if (diff > 0.5) return fl + 1;
  if (diff < 0.5) return fl;
  return fl % 2 === 0 ? fl : fl + 1;
}

export function f16ToF32(h: number): number {
  const s = (h >>> 15) & 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  let val: number;
  if (e === 0) {
    val = m === 0 ? 0.0 : (m / 1024.0) * Math.pow(2, -14);
  } else if (e === 31) {
    val = m === 0 ? Infinity : NaN;
  } else {
    val = (1.0 + m / 1024.0) * Math.pow(2, e - 15);
  }
  return f32(s ? -val : val);
}

function toTypedCopy<T extends Float32Array | Uint32Array>(
  bytes: Uint8Array,
  Ctor: new (buf: ArrayBuffer) => T
): T {
  const ab = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(ab).set(bytes);
  return new Ctor(ab);
}

/**
 * Parse R02 Pass D & Pass H geometry fixtures directly from browser ArrayBuffers / Uint8Arrays.
 */
export function parseGeometryFixturesFromBuffers(blobs: {
  manifest: GeometryTablesManifest;
  passDSigPsi: Uint8Array;
  passDSigLam: Uint8Array;
  passDTabThF2: Uint8Array;
  passDTabPsiTF2: Uint8Array;
  passHTabTh: Uint8Array;
  passHTabPsi: Uint8Array;
}): BrowserGeometryFixtures {
  const m = blobs.manifest;
  const passD: PassDTables = {
    shellA: new Float32Array(m.pass_d.shell_a),
    shellInvA: new Float32Array(m.pass_d.shell_inv_a),
    shellOmTdt: new Float32Array(m.pass_d.shell_om_tdt),
    vesselCos: new Float32Array(m.pass_d.vessel_cos),
    vesselSin: new Float32Array(m.pass_d.vessel_sin),
    sigPsi: toTypedCopy(blobs.passDSigPsi, Float32Array),
    sigLam: toTypedCopy(blobs.passDSigLam, Float32Array),
    tabThF2: toTypedCopy(blobs.passDTabThF2, Float32Array),
    tabPsiTF2: toTypedCopy(blobs.passDTabPsiTF2, Float32Array),
  };
  const passH: PassHTables = {
    tabThU32: toTypedCopy(blobs.passHTabTh, Uint32Array),
    tabPsiU32: toTypedCopy(blobs.passHTabPsi, Uint32Array),
    polyOm: new Float32Array(m.pass_h.poly_om),
    rParams: new Float32Array(m.pass_h.r_params),
    scales: new Float32Array(m.pass_h.scales),
    vXring: new Float32Array(m.pass_h.v_xring),
    vYring: new Float32Array(m.pass_h.v_yring),
  };
  return { manifest: m, passD, passH };
}

// ============================================================================
// Pass D exact FP32 codec (16 b/p, 2 particles per 32-bit word)
// ============================================================================

function lookupF2Turns(tab: Float32Array, shellOffset: number, turns: number): number {
  const u = f32(turns * 2048.0);
  const fl = Math.floor(u);
  const i0 = (fl | 0) & 2047;
  const frac = f32(u - fl);
  const base = shellOffset + (i0 << 1);
  return fma32(frac, tab[base + 1], tab[base]);
}

function atan2FastPos(y: number, x: number): number {
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const mx = Math.max(ax, ay);
  const mn = Math.min(ax, ay);
  const a = f32(mn / mx);
  const s = f32(a * a);
  let r = fma32(f32(0.0208351), s, f32(-0.085133));
  r = fma32(r, s, f32(0.180141));
  r = fma32(r, s, f32(-0.3302995));
  r = fma32(r, s, f32(0.999866));
  r = f32(r * a);
  if (ay > ax) r = f32(PASS_D_CONSTANTS.HALF_PI_F - r);
  if (x < 0.0) r = f32(PASS_D_CONSTANTS.PI_F - r);
  if (y < 0.0) r = f32(PASS_D_CONSTANTS.TAU_F - r);
  return r;
}

function makePassDGeom(tables: PassDTables, shell: number, vessel: number) {
  const aVal = tables.shellA[shell];
  const invA = tables.shellInvA[shell];
  const cn = tables.vesselCos[vessel];
  const snp = tables.vesselSin[vessel];
  return {
    shell,
    vessel,
    shellOffset: shell * 2048 * 2,
    aVal,
    invA,
    halfInvA: f32(0.5 * invA),
    invHInvA: f32(PASS_D_CONSTANTS.INV_H_VESSEL_F * invA),
    omTdt: tables.shellOmTdt[shell],
    cn,
    snp,
    xRing: f32(cn * PASS_D_CONSTANTS.R_RING_F),
    yRing: f32(snp * PASS_D_CONSTANTS.R_RING_F),
  };
}

function encodePassDWord(
  wordIn: number,
  K: number,
  bits: number,
  pbT: number,
  lbT: number,
  omT: number,
  swT: number,
  geom: ReturnType<typeof makePassDGeom>,
  tables: PassDTables
) {
  const invK = f32(1.0 / K);
  const mask = K - 1;
  const kp = wordIn & mask;
  const kl = (wordIn >>> bits) & mask;

  const psiT = f32(fma32(kp, invK, pbT) + omT);
  const theta = lookupF2Turns(tables.tabThF2, geom.shellOffset, psiT);
  const sn = f32(Math.sin(theta));
  const cs = f32(Math.cos(theta));
  const u = Math.max(fma32(f32(-geom.aVal), cs, f32(0.5)), f32(1e-6));
  const rsu = f32(1.0 / Math.sqrt(u));
  const su = f32(u * rsu);
  const w = f32(f32(geom.aVal * sn) * rsu);

  let lamT = f32(fma32(kl, invK, lbT) + swT);
  lamT = f32(lamT - Math.floor(lamT));
  const lamRad = f32(lamT * PASS_D_CONSTANTS.TAU_F);
  const snl = f32(Math.sin(lamRad));
  const csl = f32(Math.cos(lamRad));

  const suR = f32(su * PASS_D_CONSTANTS.R_VESSEL_F);
  const xl = f32(suR * snl);
  const yl = f32(suR * csl);
  const zl = f32(w * PASS_D_CONSTANTS.H_VESSEL_F);
  const xw = fma32(xl, geom.cn, fma32(f32(-yl), geom.snp, geom.xRing));
  const yw = fma32(xl, geom.snp, fma32(yl, geom.cn, geom.yRing));
  return { xw, yw, zl };
}

function decodePassDWord(
  pos: { xw: number; yw: number; zl: number },
  K: number,
  bits: number,
  pbT: number,
  lbT: number,
  omT: number,
  swT: number,
  geom: ReturnType<typeof makePassDGeom>,
  tables: PassDTables
): number {
  const dx = f32(pos.xw - geom.xRing);
  const dy = f32(pos.yw - geom.yRing);
  const xlR = fma32(dx, geom.cn, f32(dy * geom.snp));
  const ylR = fma32(f32(-dx), geom.snp, f32(dy * geom.cn));

  const lamMT = f32(atan2FastPos(xlR, ylR) * PASS_D_CONSTANTS.INV_TAU_F);
  const tl = f32(lamMT - f32(lbT + swT));
  const fracL = f32(tl - Math.floor(tl));
  let klRec = rintEven(f32(fracL * K));
  if (klRec >= K) klRec = 0;

  const uR = f32(fma32(xlR, xlR, f32(ylR * ylR)) * PASS_D_CONSTANTS.INV_R_VESSEL2_F);
  const uRc = Math.max(uR, f32(1e-6));
  const suR = f32(uRc * f32(1.0 / Math.sqrt(uRc)));
  const cosTh = fma32(f32(-uR), geom.invA, geom.halfInvA);
  const sinTh = f32(f32(pos.zl * suR) * geom.invHInvA);
  const thMeas = atan2FastPos(sinTh, cosTh);

  const uP = f32(thMeas * PASS_D_CONSTANTS.INV_TAU_TAB_F);
  const flP = Math.floor(uP);
  const j0 = (flP | 0) & 2047;
  const base = geom.shellOffset + (j0 << 1);
  const psiMT = fma32(f32(uP - flP), tables.tabPsiTF2[base + 1], tables.tabPsiTF2[base]);

  const tp = f32(psiMT - f32(pbT + omT));
  const fracP = f32(tp - Math.floor(tp));
  let kpRec = rintEven(f32(fracP * K));
  if (kpRec >= K) kpRec = 0;

  return ((kpRec | 0) | ((klRec | 0) << bits)) >>> 0;
}

export function createBrowserPassDWordCodec(
  tables: PassDTables,
  options: { shell?: number; vessel?: number; mode?: 'coordinate' | 'packed-coordinate-roundtrip' } = {}
): BrowserParticleWordCodec {
  const shell = options.shell ?? 0;
  const vessel = options.vessel ?? 0;
  const mode = options.mode ?? 'coordinate';
  const geom = makePassDGeom(tables, shell, vessel);
  const footprint: ParticleStorageFootprint = {
    sharedTableBytes: 2 * 2048 * 8,
    sharedConstantBytes: 1756,
    residentBytesPerParticle: mode === 'coordinate' ? 12 : 10,
    temporaryCoordBytesPerParticle: 12,
    logicalBitsPerParticle: 16,
    usableIntegerBitsPerParticle: 16,
  };
  const slotPhase = (slotIndex: number, half: number) => {
    const sig = (slotIndex * 2 + half) % 200;
    return { pb: tables.sigPsi[sig], lb: tables.sigLam[sig] };
  };
  return {
    family: 'pass_d',
    mode,
    bitsPerParticle: 16,
    particlesPerWord32: 2,
    footprint,
    encodeWord32(word: number, slotIndex: number, step: number): Float32Array {
      const sf = f32((step % 900) + 1);
      let omT = f32(sf * geom.omTdt);
      omT = f32(omT - Math.floor(omT));
      let swT = f32(sf * PASS_D_CONSTANTS.SWIRL_TURN_DT_F);
      swT = f32(swT - Math.floor(swT));
      const s0 = slotPhase(slotIndex, 0);
      const s1 = slotPhase(slotIndex, 1);
      const p0 = encodePassDWord(word & 0xffff, 256, 8, s0.pb, s0.lb, omT, swT, geom, tables);
      const p1 = encodePassDWord((word >>> 16) & 0xffff, 256, 8, s1.pb, s1.lb, omT, swT, geom, tables);
      return new Float32Array([p0.xw, p0.yw, p0.zl, p1.xw, p1.yw, p1.zl]);
    },
    decodeWord32(coords: Float32Array, slotIndex: number, step: number): number {
      const sf = f32((step % 900) + 1);
      let omT = f32(sf * geom.omTdt);
      omT = f32(omT - Math.floor(omT));
      let swT = f32(sf * PASS_D_CONSTANTS.SWIRL_TURN_DT_F);
      swT = f32(swT - Math.floor(swT));
      const s0 = slotPhase(slotIndex, 0);
      const s1 = slotPhase(slotIndex, 1);
      const lo = decodePassDWord(
        { xw: coords[0], yw: coords[1], zl: coords[2] },
        256,
        8,
        s0.pb,
        s0.lb,
        omT,
        swT,
        geom,
        tables
      );
      const hi = decodePassDWord(
        { xw: coords[3], yw: coords[4], zl: coords[5] },
        256,
        8,
        s1.pb,
        s1.lb,
        omT,
        swT,
        geom,
        tables
      );
      return ((lo & 0xffff) | ((hi & 0xffff) << 16)) >>> 0;
    },
    roundtripWord32(word: number, slotIndex: number, step: number) {
      const coords = this.encodeWord32(word, slotIndex, step);
      return { word: this.decodeWord32(coords, slotIndex, step), coords };
    },
  };
}

// ============================================================================
// Pass H exact EFT FP32 codec (57.585 b/p, 5D local+ring coordinates)
// ============================================================================

const _u32View = new Uint32Array(1);
const _f32View = new Float32Array(_u32View.buffer);
function u32AsF32(u: number): number {
  _u32View[0] = u;
  return _f32View[0];
}

function rsqrtNr(x: number): number {
  const y = f32(1.0 / Math.sqrt(x));
  return fma32(y, fma32(f32(-0.5 * x), f32(y * y), f32(0.5)), y);
}

function sincosU32Exact(tU: number): { sn: number; cs: number } {
  const tu = tU >>> 0;
  const q = ((tu + 0x20000000) >>> 0) >>> 30;
  const octI = (tu - ((q << 30) >>> 0)) | 0;
  const r = f32(f32(octI) * PASS_GH_CONSTANTS.TAU_OVER_2_32_F);
  const r2 = f32(r * r);
  let s0 = fma32(f32(-1.950396313e-4), r2, f32(8.33203633e-3));
  s0 = fma32(s0, r2, f32(-1.666665069e-1));
  s0 = f32(fma32(s0, r2, f32(9.999999969e-1)) * r);
  let c0 = fma32(f32(2.437988041e-5), r2, f32(-1.388661913e-3));
  c0 = fma32(c0, r2, f32(4.166661575e-2));
  c0 = fma32(c0, r2, f32(-5.0e-1));
  c0 = fma32(c0, r2, f32(1.0));
  let sOut = q & 1 ? c0 : s0;
  let cOut = q & 1 ? f32(-s0) : c0;
  if (q & 2) {
    sOut = f32(-sOut);
    cOut = f32(-cOut);
  }
  return { sn: sOut, cs: cOut };
}

function atan2U32FromInvNorm(y: number, x: number, invNorm: number): number {
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const mn = f32(Math.min(ax, ay) * invNorm);
  const s = f32(mn * mn);
  let r = fma32(f32(7.6532584e7), s, f32(-6.4286768e7));
  r = fma32(r, s, f32(5.3474572e7));
  r = fma32(r, s, f32(1.0819406e7));
  r = fma32(r, s, f32(3.1878898e7));
  r = fma32(r, s, f32(5.1177488e7));
  r = fma32(r, s, f32(1.13929776e8));
  r = fma32(r, s, f32(6.83565248e8));
  let rU = (rintEven(f32(r * mn)) | 0) >>> 0;
  if (ay > ax) rU = (0x40000000 - rU) >>> 0;
  if (x < 0.0) rU = (0x80000000 - rU) >>> 0;
  if (y < 0.0) rU = (0 - rU) >>> 0;
  return rU;
}

export function decodeVesselSec(xr: number, yr: number): number {
  const ax = Math.abs(xr);
  const ay = Math.abs(yr);
  const q =
    (ay >= f32(PASS_GH_CONSTANTS.TAN15_F * ax) ? 1 : 0) +
    (ay >= ax ? 1 : 0) +
    (ay >= f32(PASS_GH_CONSTANTS.TAN75_F * ax) ? 1 : 0);
  if (xr >= 0.0) return yr >= 0.0 ? q : q === 0 ? 0 : 12 - q;
  return yr >= 0.0 ? 6 - q : 6 + q;
}

function evalOmU32(polyOm: Float32Array, z: number): number {
  let p = polyOm[0];
  p = fma32(p, z, polyOm[1]);
  p = fma32(p, z, polyOm[2]);
  p = fma32(p, z, polyOm[3]);
  p = fma32(p, z, polyOm[4]);
  return (rintEven(p) | 0) >>> 0;
}

function evalCheb6H(
  tU: number,
  z: number,
  aOverR: number,
  isPsi: boolean,
  tables: PassHTables
): number {
  const tab = isPsi ? tables.tabPsiU32 : tables.tabThU32;
  const sb = isPsi ? 5 : 0;
  const neg = (tU >>> 31) !== 0;
  const tfU = (tU ^ ((tU | 0) >> 31)) >>> 0;
  const i0 = tfU >>> 21;
  const i1 = (i0 + 1) & 1023;
  const fr = f32((tfU & 0x1fffff) * (1.0 / 2097152.0));
  const isOdd = (i0 & 1) !== 0;

  const o0 = i0 << 2;
  const o1 = i1 << 2;
  const b0_0 = u32AsF32(tab[o0]);
  const b1_0 = u32AsF32(tab[o0 + 1]);
  const b0_1 = u32AsF32(tab[o1]);
  const b1_1 = u32AsF32(tab[o1 + 1]);
  const q2_0 = (tab[o0 + 2] << 16) >> 16;
  const q3_0 = (tab[o0 + 2] | 0) >> 16;
  const q2_1 = (tab[o1 + 2] << 16) >> 16;
  const q3_1 = (tab[o1 + 2] | 0) >> 16;
  const h4_0 = f16ToF32(tab[o0 + 3] & 0xffff);
  const h4_1 = f16ToF32(tab[o1 + 3] & 0xffff);
  const wEven = isOdd ? tab[o1 + 3] : tab[o0 + 3];
  const wOdd = isOdd ? tab[o0 + 3] : tab[o1 + 3];
  const b5I = (wEven << 8) >> 24;
  const b6I = (wEven | 0) >> 24;
  const d20I = (wOdd << 8) >> 24;

  const b5 = f32(b5I * tables.scales[sb + 2]);
  const b6 = f32(b6I * tables.scales[sb + 3]);
  const d20 = f32(d20I * tables.scales[sb + 4]);

  const c0 = fma32(f32(fr * f32(fr - 1.0)), d20, fma32(fr, f32(b0_1 - b0_0), b0_0));
  const c1 = fma32(fr, f32(b1_1 - b1_0), b1_0);
  const c2 = f32(fma32(fr, f32(q2_1 - q2_0), f32(q2_0)) * tables.scales[sb + 0]);
  const c3 = f32(fma32(fr, f32(q3_1 - q3_0), f32(q3_0)) * tables.scales[sb + 1]);
  const c4 = f32(fma32(fr, f32(h4_1 - h4_0), h4_0) * f32(65536.0));

  const twoZ = f32(2.0 * z);
  const r5 = fma32(twoZ, b6, b5);
  const r4 = fma32(twoZ, r5, f32(c4 - b6));
  const r3 = fma32(twoZ, r4, f32(c3 - r5));
  const r2 = fma32(twoZ, r3, f32(c2 - r4));
  const r1 = fma32(twoZ, r2, f32(c1 - r3));
  const val = f32(fma32(z, r1, f32(c0 - r2)) * aOverR);
  return rintEven(neg ? f32(-val) : val) | 0;
}

export function encodePassH(
  st: { kp: number; kl: number; sh: number; sec: number },
  pbU: number,
  lbU: number,
  stepU: number,
  cfg: { bp: number; bl: number; ks: number; useVessel: boolean },
  tables: PassHTables
) {
  const { bp, bl, ks, useVessel } = cfg;
  const da = f32((PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN) / (ks - 1));
  const aVal = fma32(st.sh, da, PASS_GH_CONSTANTS.A_MIN);
  const oma = f32(0.5 - aVal);
  const invRW = f32(1.0 / Math.sqrt(oma));
  const zW = f32(f32(f32(oma * invRW) - tables.rParams[0]) * tables.rParams[1]);
  const omU = evalOmU32(tables.polyOm, zW);

  const psiU = (pbU + Math.imul(stepU, omU) + ((st.kp << (32 - bp)) >>> 0)) >>> 0;
  const lamU =
    (lbU + Math.imul(stepU, PASS_GH_CONSTANTS.SWIRL_U32_DT) + ((st.kl << (32 - bl)) >>> 0)) >>> 0;
  const thU = (psiU + evalCheb6H(psiU, zW, f32(aVal * invRW), false, tables)) >>> 0;

  const scTh = sincosU32Exact(thU);
  const scLm = sincosU32Exact(lamU);

  const pHi = f32(f32(-aVal) * scTh.cs);
  const pLo = fma32(f32(-aVal), scTh.cs, f32(-pHi));
  const uHi = f32(0.5 + pHi);
  const uLo = f32(f32(f32(0.5 - uHi) + pHi) + pLo);

  const rsu = rsqrtNr(uHi);
  const suHi = f32(uHi * rsu);
  const suLo = f32(f32(0.5 * rsu) * f32(fma32(f32(-suHi), suHi, uHi) + uLo));

  return {
    xv: fma32(suHi, scLm.sn, f32(suLo * scLm.sn)),
    yv: fma32(suHi, scLm.cs, f32(suLo * scLm.cs)),
    zv: f32(f32(aVal * scTh.sn) * rsu),
    xr: useVessel ? tables.vXring[st.sec] : f32(0.0),
    yr: useVessel ? tables.vYring[st.sec] : f32(0.0),
  };
}

export function decodePassH(
  c: { xv: number; yv: number; zv: number; xr: number; yr: number },
  pbU: number,
  lbU: number,
  stepU: number,
  cfg: { bp: number; bl: number; ks: number; useVessel: boolean },
  tables: PassHTables
) {
  const { bp, bl, ks, useVessel } = cfg;
  const da = f32((PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN) / (ks - 1));
  const invDa = f32((ks - 1) / (PASS_GH_CONSTANTS.A_MAX - PASS_GH_CONSTANTS.A_MIN));
  const negAminInvDa = f32(-PASS_GH_CONSTANTS.A_MIN * invDa);
  const pShift = 32 - bp;
  const lShift = 32 - bl;
  const pHalf = (1 << (31 - bp)) >>> 0;
  const lHalf = (1 << (31 - bl)) >>> 0;
  const kpMask = ((1 << bp) - 1) >>> 0;
  const klMask = ((1 << bl) - 1) >>> 0;

  const pxHi = f32(c.xv * c.xv);
  const pxLo = fma32(c.xv, c.xv, f32(-pxHi));
  const pyHi = f32(c.yv * c.yv);
  const pyLo = fma32(c.yv, c.yv, f32(-pyHi));
  const mxP = Math.max(pxHi, pyHi);
  const mnP = Math.min(pxHi, pyHi);
  const sU = f32(mxP + mnP);
  const uLoR = f32(f32(mnP - f32(sU - mxP)) + f32(pxLo + pyLo));

  const duHi = f32(0.5 - sU);
  const duLo = f32(f32(f32(0.5 - duHi) - sU) - uLoR);
  const dHi = f32(duHi + duLo);
  const dLo = f32(duLo - f32(dHi - duHi));

  const uR = f32(sU + uLoR);
  const zv2 = f32(c.zv * c.zv);
  const a2 = fma32(dHi, dHi, fma32(f32(2.0 * dHi), dLo, fma32(uLoR, zv2, f32(sU * zv2))));

  const invR = rsqrtNr(uR);
  const invA = rsqrtNr(a2);

  const yTh = f32(c.zv * f32(uR * invR));
  const aM0 = f32(a2 * invA);
  const aMeas = fma32(f32(0.5 * invA), fma32(f32(-aM0), aM0, a2), aM0);

  let shI = rintEven(fma32(aMeas, invDa, negAminInvDa));
  if (shI < 0) shI = 0;
  else if (shI >= ks) shI = ks - 1;

  const lamMU = atan2U32FromInvNorm(c.xv, c.yv, invR);
  const swBase = (lbU + Math.imul(stepU, PASS_GH_CONSTANTS.SWIRL_U32_DT)) >>> 0;
  const klRec = (((lamMU - swBase + lHalf) >>> 0) >>> lShift) & klMask;

  const thMU = atan2U32FromInvNorm(yTh, dHi, invA);
  const aRec = fma32(shI, da, PASS_GH_CONSTANTS.A_MIN);
  const omaR = f32(0.5 - aRec);
  const invRR = f32(1.0 / Math.sqrt(omaR));
  const zR = f32(f32(f32(omaR * invRR) - tables.rParams[0]) * tables.rParams[1]);
  const psiMU = (thMU + evalCheb6H(thMU, zR, f32(aRec * invRR), true, tables)) >>> 0;
  const omUR = evalOmU32(tables.polyOm, zR);
  const kpRec =
    (((psiMU - ((pbU + Math.imul(stepU, omUR)) >>> 0) + pHalf) >>> 0) >>> pShift) & kpMask;
  const secRec = useVessel ? decodeVesselSec(c.xr, c.yr) : 0;

  return { kp: kpRec, kl: klRec, sh: shI, sec: secRec };
}

export function createBrowserPassHWordCodec(
  tables: PassHTables,
  options: {
    bp?: number;
    bl?: number;
    ks?: number;
    useVessel?: boolean;
    mode?: 'coordinate' | 'packed-coordinate-roundtrip';
  } = {}
): BrowserParticleWordCodec {
  const bp = options.bp ?? 18;
  const bl = options.bl ?? 20;
  const ks = options.ks ?? 65536;
  const useVessel = options.useVessel ?? true;
  const mode = options.mode ?? 'coordinate';
  const cfg = { bp, bl, ks, useVessel };
  const ksBits = Math.log2(ks);
  const logicalBits = bp + bl + ksBits + (useVessel ? Math.log2(12) : 0);

  const footprint: ParticleStorageFootprint = {
    sharedTableBytes: 32768,
    sharedConstantBytes: 164,
    residentBytesPerParticle: mode === 'coordinate' ? (useVessel ? 20 : 12) : 16,
    temporaryCoordBytesPerParticle: useVessel ? 20 : 12,
    logicalBitsPerParticle: logicalBits,
    usableIntegerBitsPerParticle: bp + bl + Math.floor(ksBits),
  };

  const slotBase = (slotIndex: number) => ({
    pbU: Math.imul((slotIndex + 1) >>> 0, 2654435761) >>> 0,
    lbU: Math.imul((slotIndex + 1) >>> 0, 2246822519) >>> 0,
  });

  const canPack56 = bp >= 18 && bl >= 20 && ks >= 32768 && useVessel;
  const canPack48 = bp >= 18 && bl >= 20 && ks >= 1024 && !useVessel;
  const payloadBytesPerParticle = canPack56 ? 7 : canPack48 ? 6 : 4;
  const payloadBitsPerParticle = payloadBytesPerParticle * 8;
  const packingMode: 'full-state-56bit-7byte' | 'full-state-48bit-6byte' | 'word32-legacy' =
    canPack56 ? 'full-state-56bit-7byte' : canPack48 ? 'full-state-48bit-6byte' : 'word32-legacy';

  return {
    family: 'pass_h',
    mode,
    bitsPerParticle: logicalBits,
    particlesPerWord32: 1,
    payloadBytesPerParticle,
    payloadBitsPerParticle,
    packingMode,
    footprint,
    encodeWord32(word: number, slotIndex: number, step: number, auxTag16 = 0, sec = 0): Float32Array {
      const { pbU, lbU } = slotBase(slotIndex);
      const st = {
        kp: word & 0xffff,
        kl: (word >>> 16) & 0xffff,
        sh: auxTag16 & (ks - 1),
        sec: useVessel ? ((sec % 12) + 12) % 12 : 0,
      };
      const c = encodePassH(st, pbU, lbU, (step % 900) + 1, cfg, tables);
      return useVessel
        ? new Float32Array([c.xv, c.yv, c.zv, c.xr, c.yr])
        : new Float32Array([c.xv, c.yv, c.zv]);
    },
    decodeWord32(coords: Float32Array, slotIndex: number, step: number): number {
      const { pbU, lbU } = slotBase(slotIndex);
      const c = {
        xv: coords[0],
        yv: coords[1],
        zv: coords[2],
        xr: useVessel ? coords[3] : f32(0.0),
        yr: useVessel ? coords[4] : f32(0.0),
      };
      const rec = decodePassH(c, pbU, lbU, (step % 900) + 1, cfg, tables);
      return ((rec.kp & 0xffff) | ((rec.kl & 0xffff) << 16)) >>> 0;
    },
    encodeFullStateInto(
      lo32: number,
      hi24: number,
      slotIndex: number,
      step: number,
      outCoords: Float32Array,
      outOffset = 0,
      spareAux = 0
    ): void {
      const { pbU, lbU } = slotBase(slotIndex);
      const lo = lo32 >>> 0;
      const hi = hi24 >>> 0;
      let st: { kp: number; kl: number; sh: number; sec: number };
      if (canPack56) {
        st = {
          kp: lo & 0x3ffff,
          kl: ((lo >>> 18) | ((hi & 0x3f) << 14)) & 0xfffff,
          sh: (((hi >>> 6) & 0x7fff) | (ks >= 65536 ? ((spareAux & 1) << 15) : 0)) & (ks - 1),
          sec: (hi >>> 21) & 0x7,
        };
      } else if (canPack48) {
        st = {
          kp: lo & 0x3ffff,
          kl: ((lo >>> 18) | ((hi & 0x3f) << 14)) & 0xfffff,
          sh: (((hi >>> 6) & 0x3ff) | ((spareAux & 0x3f) << 10)) & (ks - 1),
          sec: 0,
        };
      } else {
        st = {
          kp: lo & 0xffff,
          kl: (lo >>> 16) & 0xffff,
          sh: spareAux & (ks - 1),
          sec: 0,
        };
      }
      const c = encodePassH(st, pbU, lbU, (step % 900) + 1, cfg, tables);
      outCoords[outOffset] = c.xv;
      outCoords[outOffset + 1] = c.yv;
      outCoords[outOffset + 2] = c.zv;
      if (useVessel) {
        outCoords[outOffset + 3] = c.xr;
        outCoords[outOffset + 4] = c.yr;
      }
    },
    decodeFullStateFrom(
      coords: Float32Array,
      offset: number,
      slotIndex: number,
      step: number,
      outPair: Uint32Array
    ): Uint32Array {
      const { pbU, lbU } = slotBase(slotIndex);
      const c = {
        xv: coords[offset],
        yv: coords[offset + 1],
        zv: coords[offset + 2],
        xr: useVessel ? coords[offset + 3] : f32(0.0),
        yr: useVessel ? coords[offset + 4] : f32(0.0),
      };
      const rec = decodePassH(c, pbU, lbU, (step % 900) + 1, cfg, tables);
      if (canPack56) {
        outPair[0] = ((rec.kp & 0x3ffff) | ((rec.kl & 0x3fff) << 18)) >>> 0;
        outPair[1] = (((rec.kl >>> 14) & 0x3f) | ((rec.sh & 0x7fff) << 6) | ((rec.sec & 0x7) << 21)) >>> 0;
        if (outPair.length >= 3) outPair[2] = (rec.sh >>> 15) & 1;
      } else if (canPack48) {
        outPair[0] = ((rec.kp & 0x3ffff) | ((rec.kl & 0x3fff) << 18)) >>> 0;
        outPair[1] = (((rec.kl >>> 14) & 0x3f) | ((rec.sh & 0x3ff) << 6)) >>> 0;
        if (outPair.length >= 3) outPair[2] = (rec.sh >>> 10) & 0x3f;
      } else {
        outPair[0] = ((rec.kp & 0xffff) | ((rec.kl & 0xffff) << 16)) >>> 0;
        outPair[1] = 0;
        if (outPair.length >= 3) outPair[2] = rec.sh;
      }
      return outPair;
    },
    decodeRawFieldsFrom(coords: Float32Array, offset: number, slotIndex: number, step: number) {
      const { pbU, lbU } = slotBase(slotIndex);
      const c = {
        xv: coords[offset],
        yv: coords[offset + 1],
        zv: coords[offset + 2],
        xr: useVessel ? coords[offset + 3] : f32(0.0),
        yr: useVessel ? coords[offset + 4] : f32(0.0),
      };
      return decodePassH(c, pbU, lbU, (step % 900) + 1, cfg, tables);
    },
    decodeFull(coords: Float32Array, slotIndex: number, step: number) {
      const { pbU, lbU } = slotBase(slotIndex);
      const c = {
        xv: coords[0],
        yv: coords[1],
        zv: coords[2],
        xr: useVessel ? coords[3] : f32(0.0),
        yr: useVessel ? coords[4] : f32(0.0),
      };
      const rec = decodePassH(c, pbU, lbU, (step % 900) + 1, cfg, tables);
      return {
        word32: ((rec.kp & 0xffff) | ((rec.kl & 0xffff) << 16)) >>> 0,
        auxTag: rec.sh,
        sec: rec.sec,
        kp: rec.kp,
        kl: rec.kl,
        sh: rec.sh,
      };
    },
    roundtripWord32(word: number, slotIndex: number, step: number, auxTag16 = 0, sec = 0) {
      const coords = this.encodeWord32(word, slotIndex, step, auxTag16, sec);
      return { word: this.decodeWord32(coords, slotIndex, step), coords };
    },
  };
}

// ============================================================================
// M1 Composable Gray-Stride Bijection Transform (Theorem A0 / A18(c))
// ============================================================================

export function invertOddModPow2(odd: number, nBits = 20): number {
  if ((odd & 1) === 0) throw new RangeError('Stride must be odd for Z/2^n bijection');
  const mask = ((1 << nBits) - 1) >>> 0;
  let inv = 1;
  for (let i = 0; i < 5; i++) {
    inv = Math.imul(inv, (2 - Math.imul(odd, inv)) >>> 0) >>> 0;
  }
  return (inv & mask) >>> 0;
}

export function grayWord(t: number): number {
  return ((t >>> 0) ^ ((t >>> 0) >>> 1)) >>> 0;
}

export function grayRank(w: number, nBits = 20): number {
  let v = w >>> 0;
  for (let k = 1; k < nBits; k <<= 1) v = (v ^ (v >>> k)) >>> 0;
  return (v & (((1 << nBits) - 1) >>> 0)) >>> 0;
}

export function createBrowserGrayStrideTransform(
  logicalStride: number,
  nBits = 20,
  physicalStride = 7
) {
  const mask = ((1 << nBits) - 1) >>> 0;
  const invLogical = invertOddModPow2(logicalStride >>> 0, nBits);
  const invPhysical = invertOddModPow2(physicalStride >>> 0, nBits);
  const encMul = (Math.imul(physicalStride >>> 0, invLogical) & mask) >>> 0;
  const decMul = (Math.imul(logicalStride >>> 0, invPhysical) & mask) >>> 0;
  const defaultPhysStep = (q: number) => ((q + physicalStride) & mask) >>> 0;
  const defaultPhysInv = (q: number) => ((q - physicalStride) & mask) >>> 0;
  return {
    nBits,
    mask,
    physicalStride,
    logicalStride: logicalStride >>> 0,
    encMul,
    decMul,
    composeSingleSweep(grayWordInput: number, physicalStepFn = defaultPhysStep): number {
      const q = (Math.imul(grayRank(grayWordInput, nBits), encMul) & mask) >>> 0;
      const qNext = physicalStepFn(q) & mask;
      return grayWord((Math.imul(decMul, qNext) & mask) >>> 0);
    },
    invert(grayWordOutput: number, physicalInvFn = defaultPhysInv): number {
      const qNext = (Math.imul(grayRank(grayWordOutput, nBits), encMul) & mask) >>> 0;
      const qPrev = physicalInvFn(qNext) & mask;
      return grayWord((Math.imul(decMul, qPrev) & mask) >>> 0);
    },
  };
}

/**
 * Exact uniform packer matching staged `runtime/kernels/wgsl/pass_h.wgsl` (`PassHUniforms`).
 */
export function packPassHUniformsBrowser(
  passH: PassHTables,
  params: { n: number; stepU: number; bp: number; bl: number; ks: number; useVessel: boolean }
): ArrayBuffer {
  const buf = new ArrayBuffer(112);
  const f32v = new Float32Array(buf);
  const u32v = new Uint32Array(buf);
  f32v[0] = passH.polyOm[0]; f32v[1] = passH.polyOm[1]; f32v[2] = passH.polyOm[2]; f32v[3] = passH.polyOm[3];
  f32v[4] = passH.polyOm[4]; f32v[5] = passH.rParams[0]; f32v[6] = passH.rParams[1]; f32v[7] = 0;
  for (let i = 0; i < 10; i++) f32v[8 + i] = passH.scales[i];
  f32v[18] = 0; f32v[19] = 0;
  u32v[20] = params.n >>> 0;
  u32v[21] = params.stepU >>> 0;
  u32v[22] = params.bp >>> 0;
  u32v[23] = params.bl >>> 0;
  u32v[24] = params.ks >>> 0;
  u32v[25] = params.useVessel ? 1 : 0;
  u32v[26] = 0;
  u32v[27] = 0;
  return buf;
}
