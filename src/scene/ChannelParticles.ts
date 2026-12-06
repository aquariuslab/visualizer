import * as THREE from 'three';
import {
  MeshBasicNodeMaterial,
  StorageBufferAttribute,
  WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  Discard,
  attribute,
  cross,
  dot,
  exp,
  float,
  instanceIndex,
  max,
  min,
  mix,
  normalize,
  positionWorld,
  storage,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import { N_VESSELS, vesselAngle } from '../math/aquarius';
import {
  AQ8R_CHANNEL_BYTE_COUNT,
  AQ8R_RAM_BYTE_COUNT,
  BRIGHTNESS_FLOOR,
  BRIGHTNESS_SPAN,
  CHANNEL_RADIX_K,
  CHANNEL_RADIX_M,
  CHANNEL_TABLE_W,
  H_VESSEL_F,
  INV_TAU_F,
  OMEGA_SWIRL_F,
  R_RING_F,
  R_VESSEL_F,
  SHELL_COLOR_BANDS,
  TAU_F,
  TAU_PER_SEC_F,
  advanceChannelParticleF32,
  auditChannelMarginsF32,
  buildBenchPatternBytes,
  channelSymbolsToRgb,
  decodeChannelFromPositionF32,
  encodeByteToChannels,
  getChannelTableBundle,
  packAq8rStateBytes,
  writeChannelParticleF32,
  type ChannelMarginAudit,
  type ChannelTableBundle,
} from '../math/particleChannels';
import { AQ8R_IO_OFFSETS, type Aq8rGpuKernel } from '../computer/aq8rGpuKernel';
import type { Aq8rTelemetry } from '../computer/aq8rBridge';
import type { QualityTier } from '../state/store';
import type { SectionUniforms } from './Materials';
import { PassGVisualKernel, type PassGVisualState } from './PassGVisualKernel';

/** Particles allocated per byte group (multiples of 12 so every byte appears in all 12 vessels). */
export const TIER_PARTICLES_PER_BYTE: Record<QualityTier, number> = {
  low: 12,    // 247 * 12 = 2,964 particles
  medium: 24, // 247 * 24 = 5,928 particles
  high: 36,   // 247 * 36 = 8,892 particles
};

export interface ChannelParticlesUpdateParams {
  timeSec: number;
  cameraLocalPos: [number, number, number];
  vesselDeltas: Float32Array;
  explode: number;
  source: 'bench' | 'program';
  gpuKernel: Aq8rGpuKernel | null;
  telemetry: Aq8rTelemetry;
}

export interface ChannelLiveParity {
  backend: 'webgpu' | 'webgl2-cpu';
  source: 'bench' | 'program';
  checkedParticles: number;
  byteSlots: number;
  totalMismatches: number;
  kMismatches: number;
  mMismatches: number;
  sMismatches: number;
  colorMismatches: number;
  writesThisFrame: number;
  passed: boolean;
}

export interface ChannelFullParityAudit {
  backend: 'webgpu' | 'webgl2-cpu';
  source: 'bench' | 'program';
  tSec: number;
  totalParticles: number;
  byteSlots: number;
  ramByteCount: number;
  regByteCount: number;
  totalMismatches: number;
  ramMismatches: number;
  regMismatches: number;
  kMismatches: number;
  mMismatches: number;
  sMismatches: number;
  colorMismatches: number;
  maxColorRgbError: number;
  gpuCounterMismatches: number;
  margins: ChannelMarginAudit;
  passed: boolean;
}

// Minimal WebGPU DOM types & spec constants (matching aq8rGpuKernel.ts)
const GPU_BUF = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;
const GPU_MAP_READ = 0x0001;
const GPU_STAGE_COMPUTE = 0x0004;

interface WgBuffer {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
interface WgComputePass {
  setBindGroup(index: number, bindGroup: unknown): void;
  setPipeline(pipeline: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}
interface WgCommandEncoder {
  beginComputePass(): WgComputePass;
  copyBufferToBuffer(src: WgBuffer, srcOff: number, dst: WgBuffer, dstOff: number, size: number): void;
  finish(): unknown;
}
interface WgDevice {
  queue: {
    writeBuffer(
      buffer: WgBuffer,
      bufferOffset: number,
      data: ArrayBuffer | ArrayBufferView,
      dataOffset?: number,
      size?: number
    ): void;
    submit(commandBuffers: unknown[]): void;
    onSubmittedWorkDone?: () => Promise<void>;
  };
  createBuffer(desc: { size: number; usage: number }): WgBuffer;
  createShaderModule(desc: { code: string }): unknown;
  createBindGroupLayout(desc: unknown): unknown;
  createPipelineLayout(desc: unknown): unknown;
  createComputePipeline(desc: unknown): unknown;
  createBindGroup(desc: unknown): unknown;
  createCommandEncoder(): WgCommandEncoder;
}

// Static table buffer layout (f32 offsets):
//   [0..4]      shellA[5]
//   [5..8]      shellMid[4]
//   [9..13]     shellOmegaPsi[5]
//   [14..25]    vesselCos[12]
//   [26..37]    vesselSin[12]
//   [38..39]    padding (align to 40)
//   [40 .. 40 + 5*2048 - 1]         invTab0
//   [10280 .. 10280 + 5*2048 - 1]   invTab1
//   [20520 .. 20520 + 5*2048 - 1]   fwdTab0
//   [30760 .. 30760 + 5*2048 - 1]   fwdTab1
const TAB_OFF_SHELL_A = 0;
const TAB_OFF_SHELL_MID = 5;
const TAB_OFF_SHELL_OMEGA = 9;
const TAB_OFF_VESSEL_COS = 14;
const TAB_OFF_VESSEL_SIN = 26;
const TAB_OFF_INV0 = 40;
const TAB_OFF_INV1 = TAB_OFF_INV0 + 5 * CHANNEL_TABLE_W;
const TAB_OFF_FWD0 = TAB_OFF_INV1 + 5 * CHANNEL_TABLE_W;
const TAB_OFF_FWD1 = TAB_OFF_FWD0 + 5 * CHANNEL_TABLE_W;
const TAB_TOTAL_FLOATS = TAB_OFF_FWD1 + 5 * CHANNEL_TABLE_W;

function packChannelTablesF32(tables: ChannelTableBundle): Float32Array {
  const out = new Float32Array(TAB_TOTAL_FLOATS);
  out.set(tables.shellA, TAB_OFF_SHELL_A);
  out.set(tables.shellMid, TAB_OFF_SHELL_MID);
  out.set(tables.shellOmegaPsi, TAB_OFF_SHELL_OMEGA);
  out.set(tables.vesselCos, TAB_OFF_VESSEL_COS);
  out.set(tables.vesselSin, TAB_OFF_VESSEL_SIN);
  out.set(tables.invTab0, TAB_OFF_INV0);
  out.set(tables.invTab1, TAB_OFF_INV1);
  out.set(tables.fwdTab0, TAB_OFF_FWD0);
  out.set(tables.fwdTab1, TAB_OFF_FWD1);
  return out;
}

function packBytesToU32Words(bytes: Uint8Array, out = new Uint32Array(64)): Uint32Array {
  out.fill(0);
  for (let i = 0; i < bytes.length; i++) {
    out[i >> 2] |= (bytes[i] & 0xff) << ((i & 3) * 8);
  }
  return out;
}

/**
 * Three strictly isolated WGSL compute shaders ported verbatim from `channels_kernels.cu`:
 *   1. `writeChannels`    : updates (psi0, lam0, shell) ONLY when a byte slot changes (or forceWrite=1).
 *   2. `advancePositions` : evaluates exact closed-form 3D world position (xw, yw, zw).
 *   3. `decodeAndColor`   : binds ONLY `posBuf` (NEVER `phaseStateBuf`!) to decode (k, m, s) from 3D
 *                           position, rebuild b = k + 12*m + 144*s, compute RGB colour STRICTLY from
 *                           decoded (k, m, s), and verify parity against expected machine bytes.
 */
function buildChannelWgsl(): string {
  const b0 = SHELL_COLOR_BANDS[0];
  const b1 = SHELL_COLOR_BANDS[1];
  const b2 = SHELL_COLOR_BANDS[2];
  const b3 = SHELL_COLOR_BANDS[3];
  const b4 = SHELL_COLOR_BANDS[4];

  return /* wgsl */ `
const TAU_F: f32 = ${TAU_F.toPrecision(9)};
const INV_TAU_F: f32 = ${INV_TAU_F.toPrecision(9)};
const R_VESSEL_F: f32 = ${R_VESSEL_F.toPrecision(9)};
const H_VESSEL_F: f32 = ${H_VESSEL_F.toPrecision(9)};
const R_RING_F: f32 = ${R_RING_F.toPrecision(9)};
const TAU_PER_SEC_F: f32 = ${TAU_PER_SEC_F.toPrecision(9)};
const OMEGA_SWIRL_F: f32 = ${OMEGA_SWIRL_F.toPrecision(9)};
const TABLE_W: u32 = ${CHANNEL_TABLE_W}u;
const TABLE_W_F: f32 = ${CHANNEL_TABLE_W}.0;
const RADIX_K: u32 = ${CHANNEL_RADIX_K}u;
const RADIX_M: u32 = ${CHANNEL_RADIX_M}u;

const OFF_SHELL_A: u32 = ${TAB_OFF_SHELL_A}u;
const OFF_SHELL_MID: u32 = ${TAB_OFF_SHELL_MID}u;
const OFF_SHELL_OMEGA: u32 = ${TAB_OFF_SHELL_OMEGA}u;
const OFF_VESSEL_COS: u32 = ${TAB_OFF_VESSEL_COS}u;
const OFF_VESSEL_SIN: u32 = ${TAB_OFF_VESSEL_SIN}u;
const OFF_INV0: u32 = ${TAB_OFF_INV0}u;
const OFF_INV1: u32 = ${TAB_OFF_INV1}u;
const OFF_FWD0: u32 = ${TAB_OFF_FWD0}u;
const OFF_FWD1: u32 = ${TAB_OFF_FWD1}u;

struct Params {
  t_sec: f32,
  count: u32,
  per_byte: u32,
  force_write: u32,
};

fn wrap_tau(x: f32) -> f32 {
  return x - TAU_F * floor(x * INV_TAU_F);
}

fn hash_to_tau(x_in: u32) -> f32 {
  var x: u32 = x_in + 0x9e3779b9u;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  x = x ^ (x >> 16u);
  return f32(x & 0x00FFFFFFu) * (TAU_F / 16777216.0);
}

fn base_psi(idx: u32) -> f32 {
  return hash_to_tau(idx);
}

fn base_lam(idx: u32) -> f32 {
  return hash_to_tau(idx ^ 0xA5A55A5Au);
}

fn symbols_to_rgb(k: u32, m: u32, s: u32) -> vec3<f32> {
  let h = f32(k % 12u) / 12.0;
  var sat: f32 = ${b0[0]};
  var gain: f32 = ${b0[1]};
  if (s == 1u) {
    sat = ${b1[0]};
    gain = ${b1[1]};
  } else if (s == 2u) {
    sat = ${b2[0]};
    gain = ${b2[1]};
  } else if (s == 3u) {
    sat = ${b3[0]};
    gain = ${b3[1]};
  } else if (s >= 4u) {
    sat = ${b4[0]};
    gain = ${b4[1]};
  }
  let val = (${BRIGHTNESS_FLOOR} + ${BRIGHTNESS_SPAN} * (f32(min(m, 11u)) / 12.0)) * gain;
  let h6 = h * 6.0;
  let rRaw = clamp(abs((h6 % 6.0) - 3.0) - 1.0, 0.0, 1.0);
  let gRaw = clamp(abs(((h6 + 4.0) % 6.0) - 3.0) - 1.0, 0.0, 1.0);
  let bRaw = clamp(abs(((h6 + 2.0) % 6.0) - 3.0) - 1.0, 0.0, 1.0);
  return vec3<f32>(
    ((rRaw - 1.0) * sat + 1.0) * val,
    ((gRaw - 1.0) * sat + 1.0) * val,
    ((bRaw - 1.0) * sat + 1.0) * val
  );
}

// --- Pass 1: Write (psi0, lam0, shell) ONLY when machine byte changes (or force_write == 1) ---
@group(0) @binding(0) var<uniform> wParams: Params;
@group(0) @binding(1) var<storage, read> wExpectedBytes: array<u32>;
@group(0) @binding(2) var<storage, read_write> wPhaseState: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> wParity: array<atomic<u32>>;

@compute @workgroup_size(128)
fn writeChannels(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= wParams.count) { return; }
  let slot = idx / wParams.per_byte;
  let wWord = wExpectedBytes[slot >> 2u];
  let newByte = (wWord >> ((slot & 3u) * 8u)) & 0xFFu;
  let prev = wPhaseState[idx];
  let prevByte = u32(prev.w + 0.5);
  if (wParams.force_write != 0u || prev.w < -0.5 || prevByte != newByte) {
    let k = newByte % RADIX_K;
    let rem = newByte / RADIX_K;
    let m = rem % RADIX_M;
    let s = rem / RADIX_M;
    let step12 = TAU_F / 12.0;
    let p0 = wrap_tau(base_psi(idx) + f32(k) * step12);
    let l0 = wrap_tau(base_lam(idx) + f32(m) * step12);
    wPhaseState[idx] = vec4<f32>(p0, l0, f32(s), f32(newByte));
    atomicAdd(&wParity[6u], 1u);
  }
}

// --- Pass 2: Advance exact closed-form 3D world position (channels_kernels.cu) ---
@group(0) @binding(0) var<uniform> aParams: Params;
@group(0) @binding(1) var<storage, read> aPhaseState: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> aTables: array<f32>;
@group(0) @binding(3) var<storage, read_write> aPosOut: array<vec4<f32>>;

@compute @workgroup_size(128)
fn advancePositions(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= aParams.count) { return; }

  let st = aPhaseState[idx];
  let psi0 = st.x;
  let lam0 = st.y;
  let shell = u32(st.z + 0.5);
  let vessel = idx % 12u;

  let aVal = aTables[OFF_SHELL_A + shell];
  let omegaPsi = aTables[OFF_SHELL_OMEGA + shell];

  let tau = aParams.t_sec * TAU_PER_SEC_F;
  let phase = psi0 + omegaPsi * tau;
  let aMod = wrap_tau(phase);
  let idxF = aMod * (INV_TAU_F * TABLE_W_F);
  let iFloor = floor(idxF);
  let i0 = u32(i32(iFloor)) & (TABLE_W - 1u);
  let frac = idxF - iFloor;
  let rel = shell * TABLE_W + i0;
  let theta = aTables[OFF_INV0 + rel] + frac * (aTables[OFF_INV1 + rel] - aTables[OFF_INV0 + rel]);

  let cs = cos(theta);
  let sn = sin(theta);
  let u = 0.5 - aVal * cs;
  let su = sqrt(max(u, 1e-6));
  let w = aVal * sn / su;

  let lam = lam0 + tau * OMEGA_SWIRL_F;
  let xl = su * sin(lam) * R_VESSEL_F;
  let yl = su * cos(lam) * R_VESSEL_F;
  let zl = w * H_VESSEL_F;

  let cn = aTables[OFF_VESSEL_COS + vessel];
  let snp = aTables[OFF_VESSEL_SIN + vessel];
  let xw = cn * R_RING_F + xl * cn - yl * snp;
  let yw = snp * R_RING_F + xl * snp + yl * cn;

  aPosOut[idx] = vec4<f32>(xw, yw, zl, f32(vessel));
}

// --- Pass 3: Decode STRICTLY from 3D world position, colour from decoded (k, m, s), verify parity ---
// NOTE: phaseState is NOT even bound in this pipeline!
@group(0) @binding(0) var<uniform> dParams: Params;
@group(0) @binding(1) var<storage, read> dPosIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dTables: array<f32>;
@group(0) @binding(3) var<storage, read_write> dColorOut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dDecodedOut: array<u32>;
@group(0) @binding(5) var<storage, read> dExpectedBytes: array<u32>;
@group(0) @binding(6) var<storage, read_write> dParity: array<atomic<u32>>;

@compute @workgroup_size(128)
fn decodeAndColor(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= dParams.count) { return; }

  let pos = dPosIn[idx];
  let vessel = idx % 12u;
  let cn = dTables[OFF_VESSEL_COS + vessel];
  let snp = dTables[OFF_VESSEL_SIN + vessel];

  // 1. Invert vessel ring transform -> local (xl, yl, zl)
  let dx = pos.x - cn * R_RING_F;
  let dy = pos.y - snp * R_RING_F;
  let xl = dx * cn + dy * snp;
  let yl = -dx * snp + dy * cn;
  let zl = pos.z;

  let u = (xl * xl + yl * yl) / (R_VESSEL_F * R_VESSEL_F);
  let w = zl / H_VESSEL_F;
  let du = 0.5 - u;
  let tau = dParams.t_sec * TAU_PER_SEC_F;

  // 2. Channel 3: shell index from torus invariant a_meas = sqrt((0.5 - u)^2 + u*w^2)
  let a_meas = sqrt(du * du + u * w * w);
  let s_rec: u32 =
    select(0u, 1u, a_meas >= dTables[OFF_SHELL_MID + 0u]) +
    select(0u, 1u, a_meas >= dTables[OFF_SHELL_MID + 1u]) +
    select(0u, 1u, a_meas >= dTables[OFF_SHELL_MID + 2u]) +
    select(0u, 1u, a_meas >= dTables[OFF_SHELL_MID + 3u]);

  // 3. Channel 2: swirl symbol m (Theorem A5) directly from local (xl, yl)
  var lam_meas = atan2(xl, yl);
  if (lam_meas < 0.0) { lam_meas = lam_meas + TAU_F; }
  let delta_lam = wrap_tau(lam_meas - base_lam(idx) - tau * OMEGA_SWIRL_F);
  let sc_l = delta_lam * (12.0 * INV_TAU_F);
  var m_signed: i32 = i32(floor(sc_l + 0.5)) % 12;
  if (m_signed < 0) { m_signed = m_signed + 12; }
  let m_rec: u32 = u32(m_signed);

  // 4. Channel 1: meridional symbol k using recovered shell s_rec
  let su = sqrt(max(u, 1e-6));
  var th_meas = atan2(w * su, du);
  if (th_meas < 0.0) { th_meas = th_meas + TAU_F; }
  let thMod = wrap_tau(th_meas);
  let tIdxF = thMod * (INV_TAU_F * TABLE_W_F);
  let tFloor = floor(tIdxF);
  let ti0 = u32(i32(tFloor)) & (TABLE_W - 1u);
  let tFrac = tIdxF - tFloor;
  let tRel = s_rec * TABLE_W + ti0;
  let psi_meas = dTables[OFF_FWD0 + tRel] + tFrac * (dTables[OFF_FWD1 + tRel] - dTables[OFF_FWD0 + tRel]);
  let delta_psi = wrap_tau(psi_meas - base_psi(idx) - dTables[OFF_SHELL_OMEGA + s_rec] * tau);
  let sc_p = delta_psi * (12.0 * INV_TAU_F);
  var k_signed: i32 = i32(floor(sc_p + 0.5)) % 12;
  if (k_signed < 0) { k_signed = k_signed + 12; }
  let k_rec: u32 = u32(k_signed);

  // 5. Rebuild byte b = k + 12*m + 144*s and colour STRICTLY from decoded (k_rec, m_rec, s_rec)
  let b_rec = k_rec + 12u * m_rec + 144u * s_rec;
  let rgb = symbols_to_rgb(k_rec, m_rec, s_rec);
  let slot = idx / dParams.per_byte;
  let isReg = select(0.0, 1.0, slot >= ${AQ8R_RAM_BYTE_COUNT}u);

  dColorOut[idx] = vec4<f32>(rgb.x, rgb.y, rgb.z, isReg);
  dDecodedOut[idx] = k_rec | (m_rec << 8u) | (s_rec << 16u) | (b_rec << 24u);

  // 6. Per-frame parity gate against machine's live byte
  atomicAdd(&dParity[5u], 1u);
  let eWord = dExpectedBytes[slot >> 2u];
  let b_exp = (eWord >> ((slot & 3u) * 8u)) & 0xFFu;
  if (b_rec != b_exp) {
    atomicAdd(&dParity[0u], 1u);
    let k_exp = b_exp % 12u;
    let rem_exp = b_exp / 12u;
    let m_exp = rem_exp % 12u;
    let s_exp = rem_exp / 12u;
    if (k_rec != k_exp) { atomicAdd(&dParity[1u], 1u); }
    if (m_rec != m_exp) { atomicAdd(&dParity[2u], 1u); }
    if (s_rec != s_exp) { atomicAdd(&dParity[3u], 1u); }
  }
}
`;
}

function buildParticleQuadGeometry(): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array([
    -1, -1, 0,
     1, -1, 0,
    -1,  1, 0,
     1,  1, 0,
  ]);
  const uvs = new Float32Array([
    0, 0,
    1, 0,
    0, 1,
    1, 1,
  ]);
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex([0, 1, 2, 2, 1, 3]);
  return geo;
}

/**
 * Multi-channel frequency-division particle system for the Particles view (`src/scene/ChannelParticles.ts`).
 *
 * Holds the live AQ-8R state (240 RAM bytes + 7 register bytes = 247 byte groups) or the bench pattern:
 *   - Writes (k, m, s) phase offsets only when a byte changes.
 *   - Advances exact closed-form 3D world positions identically to `channels_kernels.cu`.
 *   - Decodes (k, m, s) strictly from 3D world position every frame on WebGPU (or CPU float32 on WebGL2),
 *     rebuilds b = k + 12*m + 144*s, colours strictly from decoded (k, m, s), and checks parity at 0 mismatches.
 */
export class ChannelParticlesSystem {
  readonly group = new THREE.Group();
  readonly tier: QualityTier;
  readonly byteSlots = AQ8R_CHANNEL_BYTE_COUNT;
  readonly particlesPerByte: number;
  readonly totalParticles: number;
  readonly isWebGPU: boolean;

  private readonly tables: ChannelTableBundle;
  private readonly unitGeo: THREE.InstancedBufferGeometry;
  private readonly material: MeshBasicNodeMaterial;
  private readonly mesh: THREE.InstancedMesh;

  private readonly vesselOffsetData: Float32Array;
  private readonly vesselOffsetTex: THREE.DataTexture;

  private readonly uCameraLocalPos = uniform(new THREE.Vector3(25.8, 0.5, -0.2));
  private readonly uExplode = uniform(0.0);

  // WebGPU compute pipeline resources (allocated ONLY when backend.isWebGPUBackend is true)
  private readonly device: WgDevice | null = null;
  private readonly posStorageAttr: StorageBufferAttribute | null = null;
  private readonly colorStorageAttr: StorageBufferAttribute | null = null;
  private readonly posBuf: WgBuffer | null = null;
  private readonly colorBuf: WgBuffer | null = null;
  private readonly decodedBuf: WgBuffer | null = null;
  private readonly phaseStateBuf: WgBuffer | null = null;
  private readonly tablesBuf: WgBuffer | null = null;
  private readonly expectedBytesBuf: WgBuffer | null = null;
  private readonly paramsBuf: WgBuffer | null = null;
  private readonly parityBuf: WgBuffer | null = null;
  private readonly parityReadBuf: WgBuffer | null = null;
  private readonly pWrite: unknown = null;
  private readonly pAdvance: unknown = null;
  private readonly pDecode: unknown = null;
  private readonly bgWrite: unknown = null;
  private readonly bgAdvance: unknown = null;
  private readonly bgDecode: unknown = null;
  private readonly paramsScratch = new ArrayBuffer(16);
  private readonly paramsF32 = new Float32Array(this.paramsScratch);
  private readonly paramsU32 = new Uint32Array(this.paramsScratch);
  private readonly zeroParityU32 = new Uint32Array(8);
  private parityPollInFlight = false;
  private lastParityPollMs = 0;

  // WebGL2 fallback attributes & state (exact float32 port of channels_kernels.cu on CPU)
  private readonly cpuPosAttr: THREE.InstancedBufferAttribute | null = null;
  private readonly cpuColAttr: THREE.InstancedBufferAttribute | null = null;
  private readonly cpuPsi0: Float32Array;
  private readonly cpuLam0: Float32Array;
  private readonly cpuShell: Uint8Array;
  private readonly cpuWrittenByte: Int16Array;
  private readonly cpuExpectedBytes = new Uint8Array(AQ8R_CHANNEL_BYTE_COUNT);
  private readonly benchBytes = buildBenchPatternBytes();
  private readonly benchWords = packBytesToU32Words(this.benchBytes);

  private lastSource: 'bench' | 'program' | null = null;
  private forceWritePending = true;
  private disposed = false;
  private readonly passGKernel = new PassGVisualKernel();

  private liveParity: ChannelLiveParity;

  constructor(
    renderer: WebGPURenderer | null,
    tier: QualityTier,
    section: SectionUniforms
  ) {
    this.tier = tier;
    this.particlesPerByte = TIER_PARTICLES_PER_BYTE[tier];
    this.totalParticles = this.byteSlots * this.particlesPerByte;
    this.tables = getChannelTableBundle();

    this.cpuPsi0 = new Float32Array(this.totalParticles);
    this.cpuLam0 = new Float32Array(this.totalParticles);
    this.cpuShell = new Uint8Array(this.totalParticles);
    this.cpuWrittenByte = new Int16Array(this.byteSlots).fill(-1);

    // 12x1 RGBAFloat DataTexture holding visual-only per-vessel explode delta (applied AFTER decode)
    this.vesselOffsetData = new Float32Array(N_VESSELS * 4);
    for (let v = 0; v < N_VESSELS; v++) {
      this.vesselOffsetData[v * 4 + 3] = vesselAngle(v);
    }
    this.vesselOffsetTex = new THREE.DataTexture(
      this.vesselOffsetData,
      N_VESSELS,
      1,
      THREE.RGBAFormat,
      THREE.FloatType
    );
    this.vesselOffsetTex.minFilter = THREE.NearestFilter;
    this.vesselOffsetTex.magFilter = THREE.NearestFilter;
    this.vesselOffsetTex.generateMipmaps = false;
    this.vesselOffsetTex.needsUpdate = true;

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const backend = (renderer as any)?.backend;
    const canWebGPU = Boolean(backend?.isWebGPUBackend && backend?.device && backend?.createStorageAttribute);

    let gpuInitOk = false;
    if (canWebGPU) {
      try {
        const device = backend.device as WgDevice;
        this.device = device;

        this.posStorageAttr = new StorageBufferAttribute(new Float32Array(this.totalParticles * 4), 4);
        this.colorStorageAttr = new StorageBufferAttribute(new Float32Array(this.totalParticles * 4), 4);
        backend.createStorageAttribute(this.posStorageAttr);
        backend.createStorageAttribute(this.colorStorageAttr);
        this.posBuf = backend.get(this.posStorageAttr).buffer as WgBuffer;
        this.colorBuf = backend.get(this.colorStorageAttr).buffer as WgBuffer;

        const initPhase = new Float32Array(this.totalParticles * 4);
        for (let i = 0; i < this.totalParticles; i++) initPhase[i * 4 + 3] = -1.0; // sentinel: force initial write
        this.phaseStateBuf = device.createBuffer({
          size: initPhase.byteLength,
          usage: GPU_BUF.STORAGE | GPU_BUF.COPY_DST,
        });
        device.queue.writeBuffer(this.phaseStateBuf, 0, initPhase);

        const packedTables = packChannelTablesF32(this.tables);
        this.tablesBuf = device.createBuffer({
          size: packedTables.byteLength,
          usage: GPU_BUF.STORAGE | GPU_BUF.COPY_DST,
        });
        device.queue.writeBuffer(this.tablesBuf, 0, packedTables);

        this.expectedBytesBuf = device.createBuffer({
          size: 64 * 4,
          usage: GPU_BUF.STORAGE | GPU_BUF.COPY_DST,
        });
        device.queue.writeBuffer(this.expectedBytesBuf, 0, this.benchWords);

        this.decodedBuf = device.createBuffer({
          size: this.totalParticles * 4,
          usage: GPU_BUF.STORAGE | GPU_BUF.COPY_SRC,
        });

        this.paramsBuf = device.createBuffer({
          size: 16,
          usage: GPU_BUF.UNIFORM | GPU_BUF.COPY_DST,
        });

        this.parityBuf = device.createBuffer({
          size: 8 * 4,
          usage: GPU_BUF.STORAGE | GPU_BUF.COPY_SRC | GPU_BUF.COPY_DST,
        });
        this.parityReadBuf = device.createBuffer({
          size: 8 * 4,
          usage: GPU_BUF.MAP_READ | GPU_BUF.COPY_DST,
        });

        const module = device.createShaderModule({ code: buildChannelWgsl() });

        // Pass 1 layout (writeChannels)
        const bglWrite = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'uniform' } },
            { binding: 1, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
            { binding: 3, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
          ],
        });
        this.pWrite = device.createComputePipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: [bglWrite] }),
          compute: { module, entryPoint: 'writeChannels' },
        });
        this.bgWrite = device.createBindGroup({
          layout: bglWrite,
          entries: [
            { binding: 0, resource: { buffer: this.paramsBuf } },
            { binding: 1, resource: { buffer: this.expectedBytesBuf } },
            { binding: 2, resource: { buffer: this.phaseStateBuf } },
            { binding: 3, resource: { buffer: this.parityBuf } },
          ],
        });

        // Pass 2 layout (advancePositions)
        const bglAdvance = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'uniform' } },
            { binding: 1, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 3, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
          ],
        });
        this.pAdvance = device.createComputePipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: [bglAdvance] }),
          compute: { module, entryPoint: 'advancePositions' },
        });
        this.bgAdvance = device.createBindGroup({
          layout: bglAdvance,
          entries: [
            { binding: 0, resource: { buffer: this.paramsBuf } },
            { binding: 1, resource: { buffer: this.phaseStateBuf } },
            { binding: 2, resource: { buffer: this.tablesBuf } },
            { binding: 3, resource: { buffer: this.posBuf } },
          ],
        });

        // Pass 3 layout (decodeAndColor — phaseStateBuf intentionally NOT bound!)
        const bglDecode = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'uniform' } },
            { binding: 1, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 3, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
            { binding: 4, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
            { binding: 5, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 6, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
          ],
        });
        this.pDecode = device.createComputePipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: [bglDecode] }),
          compute: { module, entryPoint: 'decodeAndColor' },
        });
        this.bgDecode = device.createBindGroup({
          layout: bglDecode,
          entries: [
            { binding: 0, resource: { buffer: this.paramsBuf } },
            { binding: 1, resource: { buffer: this.posBuf } },
            { binding: 2, resource: { buffer: this.tablesBuf } },
            { binding: 3, resource: { buffer: this.colorBuf } },
            { binding: 4, resource: { buffer: this.decodedBuf } },
            { binding: 5, resource: { buffer: this.expectedBytesBuf } },
            { binding: 6, resource: { buffer: this.parityBuf } },
          ],
        });

        gpuInitOk = true;
      } catch {
        gpuInitOk = false;
      }
    }

    this.isWebGPU = gpuInitOk;

    // Build instanced billboard quad geometry
    const quad = buildParticleQuadGeometry();
    this.unitGeo = new THREE.InstancedBufferGeometry();
    this.unitGeo.index = quad.index;
    this.unitGeo.setAttribute('position', quad.getAttribute('position'));
    this.unitGeo.setAttribute('uv', quad.getAttribute('uv'));
    this.unitGeo.instanceCount = this.totalParticles;
    this.unitGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 26);

    if (!this.isWebGPU) {
      this.cpuPosAttr = new THREE.InstancedBufferAttribute(new Float32Array(this.totalParticles * 4), 4);
      this.cpuColAttr = new THREE.InstancedBufferAttribute(new Float32Array(this.totalParticles * 4), 4);
      this.cpuPosAttr.setUsage(THREE.DynamicDrawUsage);
      this.cpuColAttr.setUsage(THREE.DynamicDrawUsage);
      this.unitGeo.setAttribute('aChanPos', this.cpuPosAttr);
      this.unitGeo.setAttribute('aChanCol', this.cpuColAttr);
    }

    this.material = this.createMaterial(section);
    this.mesh = new THREE.InstancedMesh(this.unitGeo, this.material, this.totalParticles);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
    this.group.add(this.mesh);

    this.liveParity = {
      backend: this.isWebGPU ? 'webgpu' : 'webgl2-cpu',
      source: 'bench',
      checkedParticles: 0,
      byteSlots: this.byteSlots,
      totalMismatches: 0,
      kMismatches: 0,
      mMismatches: 0,
      sMismatches: 0,
      colorMismatches: 0,
      writesThisFrame: 0,
      passed: true,
    };
  }

  private createMaterial(section: SectionUniforms): MeshBasicNodeMaterial {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    mat.forceSinglePass = true;

    const posStorage = this.posStorageAttr
      ? storage(this.posStorageAttr, 'vec4', this.totalParticles)
      : null;
    const colStorage = this.colorStorageAttr
      ? storage(this.colorStorageAttr, 'vec4', this.totalParticles)
      : null;
    const aChanPos = !this.isWebGPU ? attribute('aChanPos', 'vec4') : null;
    const aChanCol = !this.isWebGPU ? attribute('aChanCol', 'vec4') : null;
    const offsetNode = this.vesselOffsetTex;

    const getPosVec = () => (posStorage ? posStorage.element(instanceIndex) : aChanPos!);
    const getColVec = () => (colStorage ? colStorage.element(instanceIndex) : aChanCol!);

    mat.positionNode = Fn(() => {
      const p4 = getPosVec();
      const c4 = getColVec();
      const vesselIdx = p4.w;
      const isReg = c4.w;

      // Visual-only explode offset (applied STRICTLY after canonical decode)
      const vTex = texture(offsetNode, vec2(vesselIdx.add(0.5).div(float(N_VESSELS)), float(0.5)));
      const center = p4.xyz.add(vTex.xyz.mul(this.uExplode));

      const toCam = this.uCameraLocalPos.sub(center);
      const dist = max(toCam.length(), float(1.5));
      const viewDir = toCam.div(dist);
      const refUp = vec3(0.0, 0.0, 1.0);
      const sideX = normalize(cross(refUp, viewDir).add(vec3(1e-5, 0.0, 0.0)));
      const sideY = normalize(cross(viewDir, sideX));

      const cornerX = uv().x.mul(2.0).sub(1.0);
      const cornerY = uv().y.mul(2.0).sub(1.0);
      const baseRadius = mix(float(0.022), float(0.032), isReg);
      const radius = max(baseRadius, dist.mul(0.0021).mul(mix(float(1.0), float(1.35), isReg)));

      return center
        .add(sideX.mul(cornerX.mul(radius)))
        .add(sideY.mul(cornerY.mul(radius)));
    })();

    // Strictly decoded colour from colorBuf / aChanCol (never reads RAM or phaseState!)
    const vDecodedRgb = varying(
      Fn(() => {
        const c4 = getColVec();
        return c4.xyz;
      })(),
      'vDecodedRgb'
    );

    const tierGain = float(this.tier === 'high' ? 0.82 : this.tier === 'medium' ? 0.94 : 1.08);
    mat.colorNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const signedDist = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(signedDist.greaterThan(0.0), () => {
          Discard();
        });
      });

      const qx = uv().x.mul(2.0).sub(1.0);
      const qy = uv().y.mul(2.0).sub(1.0);
      const r2 = qx.mul(qx).add(qy.mul(qy));
      const core = exp(r2.mul(-11.0));
      const halo = exp(r2.mul(-2.8)).mul(0.24);
      const shape = core.add(halo);
      return min(max(vDecodedRgb.mul(shape).mul(tierGain), vec3(0.0)), vec3(1.35));
    })();

    mat.opacityNode = float(1.0);
    return mat;
  }

  getLiveParity(): ChannelLiveParity {
    return this.liveParity;
  }

  /** Step write -> advance -> decode-from-position -> colour -> parity every frame. */
  update(params: ChannelParticlesUpdateParams): void {
    if (this.disposed) return;

    this.uCameraLocalPos.value.set(
      params.cameraLocalPos[0],
      params.cameraLocalPos[1],
      params.cameraLocalPos[2]
    );
    this.uExplode.value = params.explode;

    let deltaChanged = false;
    for (let v = 0; v < N_VESSELS; v++) {
      const base = v * 4;
      const dx = params.vesselDeltas[base];
      const dy = params.vesselDeltas[base + 1];
      const dz = params.vesselDeltas[base + 2];
      if (
        Math.abs(this.vesselOffsetData[base] - dx) > 1e-6 ||
        Math.abs(this.vesselOffsetData[base + 1] - dy) > 1e-6 ||
        Math.abs(this.vesselOffsetData[base + 2] - dz) > 1e-6
      ) {
        this.vesselOffsetData[base] = dx;
        this.vesselOffsetData[base + 1] = dy;
        this.vesselOffsetData[base + 2] = dz;
        deltaChanged = true;
      }
    }
    if (deltaChanged) {
      this.vesselOffsetTex.needsUpdate = true;
    }

    if (this.lastSource !== params.source) {
      this.lastSource = params.source;
      this.forceWritePending = true;
      if (this.isWebGPU && this.device && this.expectedBytesBuf && params.source === 'bench') {
        this.device.queue.writeBuffer(this.expectedBytesBuf, 0, this.benchWords);
      }
    }

    if (this.isWebGPU && this.device && this.paramsBuf && this.parityBuf && this.expectedBytesBuf) {
      this.stepWebGPU(params);
    } else {
      this.stepCpuFallback(params);
    }
    this.passGKernel.step(params.timeSec, this.liveParity.writesThisFrame);
  }

  getPassGVisualState(): PassGVisualState {
    return this.passGKernel.getSnapshot();
  }

  private stepWebGPU(params: ChannelParticlesUpdateParams): void {
    const device = this.device!;
    const force = this.forceWritePending ? 1 : 0;
    this.forceWritePending = false;

    this.paramsF32[0] = params.timeSec;
    this.paramsU32[1] = this.totalParticles;
    this.paramsU32[2] = this.particlesPerByte;
    this.paramsU32[3] = force;
    device.queue.writeBuffer(this.paramsBuf!, 0, this.paramsScratch);
    device.queue.writeBuffer(this.parityBuf!, 0, this.zeroParityU32);

    const wg = Math.ceil(this.totalParticles / 128);
    const encoder = device.createCommandEncoder();

    if (params.source === 'program' && params.gpuKernel && !params.gpuKernel.isDeviceLost()) {
      // Zero-copy GPU-to-GPU transfer of live 240 RAM bytes + 7 register bytes from AQ-8R ioBuf!
      encoder.copyBufferToBuffer(
        params.gpuKernel.getRawIoBuffer() as WgBuffer,
        AQ8R_IO_OFFSETS.LIVE_BYTES_BASE * 4,
        this.expectedBytesBuf!,
        0,
        64 * 4
      );
    }

    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pWrite);
    pass.setBindGroup(0, this.bgWrite);
    pass.dispatchWorkgroups(wg);

    pass.setPipeline(this.pAdvance);
    pass.setBindGroup(0, this.bgAdvance);
    pass.dispatchWorkgroups(wg);

    pass.setPipeline(this.pDecode);
    pass.setBindGroup(0, this.bgDecode);
    pass.dispatchWorkgroups(wg);
    pass.end();

    const now = performance.now();
    let triggerPoll = false;
    if (!this.parityPollInFlight && now - this.lastParityPollMs >= 100 && this.parityReadBuf) {
      this.parityPollInFlight = true;
      this.lastParityPollMs = now;
      triggerPoll = true;
      encoder.copyBufferToBuffer(this.parityBuf!, 0, this.parityReadBuf, 0, 8 * 4);
    }

    device.queue.submit([encoder.finish()]);

    if (triggerPoll && this.parityReadBuf) {
      const readBuf = this.parityReadBuf;
      const srcMode = params.source;
      readBuf
        .mapAsync(GPU_MAP_READ)
        .then(() => {
          if (this.disposed) {
            this.parityPollInFlight = false;
            return;
          }
          const u32 = new Uint32Array(readBuf.getMappedRange());
          const totalMismatches = u32[0];
          const kMismatches = u32[1];
          const mMismatches = u32[2];
          const sMismatches = u32[3];
          const colorMismatches = u32[4];
          const checkedParticles = u32[5];
          const writesThisFrame = u32[6];
          readBuf.unmap();
          this.parityPollInFlight = false;
          this.liveParity = {
            backend: 'webgpu',
            source: srcMode,
            checkedParticles,
            byteSlots: this.byteSlots,
            totalMismatches,
            kMismatches,
            mMismatches,
            sMismatches,
            colorMismatches,
            writesThisFrame,
            passed: totalMismatches === 0 && colorMismatches === 0 && checkedParticles === this.totalParticles,
          };
        })
        .catch(() => {
          this.parityPollInFlight = false;
        });
    }
  }

  private stepCpuFallback(params: ChannelParticlesUpdateParams): void {
    const expected = this.cpuExpectedBytes;
    if (params.source === 'program') {
      packAq8rStateBytes(
        params.telemetry.ramBytes,
        params.telemetry.regs,
        params.telemetry.pc,
        params.telemetry.z,
        params.telemetry.c,
        params.telemetry.halt,
        expected
      );
    } else {
      expected.set(this.benchBytes);
    }

    const force = this.forceWritePending;
    this.forceWritePending = false;
    const perByte = this.particlesPerByte;
    let writesThisFrame = 0;

    // Pass 1: Write phase offsets ONLY when a byte changes (or force)
    for (let slot = 0; slot < this.byteSlots; slot++) {
      const b = expected[slot];
      if (force || this.cpuWrittenByte[slot] !== b) {
        this.cpuWrittenByte[slot] = b;
        const start = slot * perByte;
        for (let j = 0; j < perByte; j++) {
          const idx = start + j;
          const ph = writeChannelParticleF32(idx, b);
          this.cpuPsi0[idx] = ph.psi0;
          this.cpuLam0[idx] = ph.lam0;
          this.cpuShell[idx] = ph.shell;
          writesThisFrame++;
        }
      }
    }

    const posArr = this.cpuPosAttr!.array as Float32Array;
    const colArr = this.cpuColAttr!.array as Float32Array;
    const tSec = params.timeSec;

    let totalMismatches = 0;
    let kMismatches = 0;
    let mMismatches = 0;
    let sMismatches = 0;

    // Pass 2 (Advance) + Pass 3 (Decode strictly from 3D world position + Colour from decoded symbols + Parity)
    for (let idx = 0; idx < this.totalParticles; idx++) {
      const [xw, yw, zw] = advanceChannelParticleF32(
        this.tables,
        idx,
        this.cpuPsi0[idx],
        this.cpuLam0[idx],
        this.cpuShell[idx],
        tSec
      );
      const off4 = idx * 4;
      posArr[off4 + 0] = xw;
      posArr[off4 + 1] = yw;
      posArr[off4 + 2] = zw;
      posArr[off4 + 3] = idx % N_VESSELS;

      const dec = decodeChannelFromPositionF32(this.tables, idx, xw, yw, zw, tSec);
      const rgb = channelSymbolsToRgb(dec.k, dec.m, dec.s);
      const slot = Math.floor(idx / perByte);
      colArr[off4 + 0] = rgb[0];
      colArr[off4 + 1] = rgb[1];
      colArr[off4 + 2] = rgb[2];
      colArr[off4 + 3] = slot >= AQ8R_RAM_BYTE_COUNT ? 1.0 : 0.0;

      const bExp = expected[slot];
      if (dec.byte !== bExp) {
        totalMismatches++;
        const expSym = encodeByteToChannels(bExp);
        if (dec.k !== expSym.k) kMismatches++;
        if (dec.m !== expSym.m) mMismatches++;
        if (dec.s !== expSym.s) sMismatches++;
      }
    }

    this.cpuPosAttr!.needsUpdate = true;
    this.cpuColAttr!.needsUpdate = true;

    this.liveParity = {
      backend: 'webgl2-cpu',
      source: params.source,
      checkedParticles: this.totalParticles,
      byteSlots: this.byteSlots,
      totalMismatches,
      kMismatches,
      mMismatches,
      sMismatches,
      colorMismatches: 0,
      writesThisFrame,
      passed: totalMismatches === 0,
    };
  }

  /**
   * Exhaustive parity & margin gate across ALL particles:
   * compares every GPU-decoded byte & rendered colour against `expectedBytes` (240 RAM + 7 register bytes)
   * AND audits worst-case readout margins (psi, lam, shell a, 3D) from the exact GPU positions.
   */
  async runFullParityAudit(
    expectedBytes: Uint8Array,
    tSec: number,
    source: 'bench' | 'program'
  ): Promise<ChannelFullParityAudit> {
    const N = this.totalParticles;
    const perByte = this.particlesPerByte;
    const expectedPerParticle = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      expectedPerParticle[i] = expectedBytes[Math.floor(i / perByte)] & 0xff;
    }

    let posF32: Float32Array;
    let colF32: Float32Array;
    let decodedU32: Uint32Array;
    let gpuCounterMismatches = 0;

    if (this.isWebGPU && this.device && this.posBuf && this.colorBuf && this.decodedBuf && this.expectedBytesBuf) {
      const device = this.device;
      // Wait if a background parity poll is mapping parityReadBuf
      const deadline = performance.now() + 1000;
      while (this.parityPollInFlight && performance.now() < deadline) {
        await new Promise((r) => setTimeout(r, 4));
      }

      const words = packBytesToU32Words(expectedBytes);
      device.queue.writeBuffer(this.expectedBytesBuf, 0, words);
      this.paramsF32[0] = tSec;
      this.paramsU32[1] = N;
      this.paramsU32[2] = perByte;
      this.paramsU32[3] = 1; // forceWrite so every particle holds exact expectedBytes
      device.queue.writeBuffer(this.paramsBuf!, 0, this.paramsScratch);
      device.queue.writeBuffer(this.parityBuf!, 0, this.zeroParityU32);

      const posRead = device.createBuffer({ size: N * 16, usage: GPU_BUF.MAP_READ | GPU_BUF.COPY_DST });
      const colRead = device.createBuffer({ size: N * 16, usage: GPU_BUF.MAP_READ | GPU_BUF.COPY_DST });
      const decRead = device.createBuffer({ size: N * 4, usage: GPU_BUF.MAP_READ | GPU_BUF.COPY_DST });
      const parRead = device.createBuffer({ size: 8 * 4, usage: GPU_BUF.MAP_READ | GPU_BUF.COPY_DST });

      try {
        const wg = Math.ceil(N / 128);
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(this.pWrite);
        pass.setBindGroup(0, this.bgWrite);
        pass.dispatchWorkgroups(wg);
        pass.setPipeline(this.pAdvance);
        pass.setBindGroup(0, this.bgAdvance);
        pass.dispatchWorkgroups(wg);
        pass.setPipeline(this.pDecode);
        pass.setBindGroup(0, this.bgDecode);
        pass.dispatchWorkgroups(wg);
        pass.end();
        enc.copyBufferToBuffer(this.posBuf, 0, posRead, 0, N * 16);
        enc.copyBufferToBuffer(this.colorBuf, 0, colRead, 0, N * 16);
        enc.copyBufferToBuffer(this.decodedBuf, 0, decRead, 0, N * 4);
        enc.copyBufferToBuffer(this.parityBuf!, 0, parRead, 0, 8 * 4);
        device.queue.submit([enc.finish()]);

        await Promise.all([
          posRead.mapAsync(GPU_MAP_READ),
          colRead.mapAsync(GPU_MAP_READ),
          decRead.mapAsync(GPU_MAP_READ),
          parRead.mapAsync(GPU_MAP_READ),
        ]);

        posF32 = new Float32Array(posRead.getMappedRange()).slice();
        colF32 = new Float32Array(colRead.getMappedRange()).slice();
        decodedU32 = new Uint32Array(decRead.getMappedRange()).slice();
        const parU32 = new Uint32Array(parRead.getMappedRange());
        gpuCounterMismatches = parU32[0];

        posRead.unmap();
        colRead.unmap();
        decRead.unmap();
        parRead.unmap();
      } finally {
        try { posRead.destroy(); } catch { /* ignore */ }
        try { colRead.destroy(); } catch { /* ignore */ }
        try { decRead.destroy(); } catch { /* ignore */ }
        try { parRead.destroy(); } catch { /* ignore */ }
      }
      // Re-sync live mode on next frame
      this.forceWritePending = true;
    } else {
      // CPU WebGL2 fallback path
      posF32 = new Float32Array(N * 4);
      colF32 = new Float32Array(N * 4);
      decodedU32 = new Uint32Array(N);
      for (let i = 0; i < N; i++) {
        const b = expectedPerParticle[i];
        const ph = writeChannelParticleF32(i, b);
        const [xw, yw, zw] = advanceChannelParticleF32(this.tables, i, ph.psi0, ph.lam0, ph.shell, tSec);
        posF32[i * 4 + 0] = xw;
        posF32[i * 4 + 1] = yw;
        posF32[i * 4 + 2] = zw;
        posF32[i * 4 + 3] = i % N_VESSELS;
        const dec = decodeChannelFromPositionF32(this.tables, i, xw, yw, zw, tSec);
        const rgb = channelSymbolsToRgb(dec.k, dec.m, dec.s);
        colF32[i * 4 + 0] = rgb[0];
        colF32[i * 4 + 1] = rgb[1];
        colF32[i * 4 + 2] = rgb[2];
        colF32[i * 4 + 3] = Math.floor(i / perByte) >= AQ8R_RAM_BYTE_COUNT ? 1.0 : 0.0;
        decodedU32[i] = dec.k | (dec.m << 8) | (dec.s << 16) | (dec.byte << 24);
      }
    }

    let totalMismatches = 0;
    let ramMismatches = 0;
    let regMismatches = 0;
    let kMismatches = 0;
    let mMismatches = 0;
    let sMismatches = 0;
    let colorMismatches = 0;
    let maxColorRgbError = 0;

    for (let i = 0; i < N; i++) {
      const slot = Math.floor(i / perByte);
      const bExp = expectedPerParticle[i];
      const packed = decodedU32[i];
      const kDec = packed & 0xff;
      const mDec = (packed >> 8) & 0xff;
      const sDec = (packed >> 16) & 0xff;
      const bDec = (packed >> 24) & 0xff;

      if (bDec !== bExp) {
        totalMismatches++;
        if (slot < AQ8R_RAM_BYTE_COUNT) ramMismatches++;
        else regMismatches++;
        const expSym = encodeByteToChannels(bExp);
        if (kDec !== expSym.k) kMismatches++;
        if (mDec !== expSym.m) mMismatches++;
        if (sDec !== expSym.s) sMismatches++;
      }

      const expRgb = channelSymbolsToRgb(kDec, mDec, sDec);
      const errR = Math.abs(colF32[i * 4 + 0] - expRgb[0]);
      const errG = Math.abs(colF32[i * 4 + 1] - expRgb[1]);
      const errB = Math.abs(colF32[i * 4 + 2] - expRgb[2]);
      const err = Math.max(errR, errG, errB);
      if (err > maxColorRgbError) maxColorRgbError = err;
      if (err > 1e-4) colorMismatches++;
    }

    const margins = auditChannelMarginsF32(this.tables, posF32, expectedPerParticle, tSec);

    return {
      backend: this.isWebGPU ? 'webgpu' : 'webgl2-cpu',
      source,
      tSec,
      totalParticles: N,
      byteSlots: this.byteSlots,
      ramByteCount: AQ8R_RAM_BYTE_COUNT,
      regByteCount: this.byteSlots - AQ8R_RAM_BYTE_COUNT,
      totalMismatches,
      ramMismatches,
      regMismatches,
      kMismatches,
      mMismatches,
      sMismatches,
      colorMismatches,
      maxColorRgbError,
      gpuCounterMismatches,
      margins,
      passed:
        totalMismatches === 0 &&
        colorMismatches === 0 &&
        gpuCounterMismatches === 0 &&
        margins.passed,
    };
  }

  dispose(): void {
    this.disposed = true;
    this.unitGeo.dispose();
    this.material.dispose();
    this.vesselOffsetTex.dispose();
    const bufs = [
      this.decodedBuf,
      this.phaseStateBuf,
      this.tablesBuf,
      this.expectedBytesBuf,
      this.paramsBuf,
      this.parityBuf,
      this.parityReadBuf,
    ];
    for (const b of bufs) {
      try { b?.destroy(); } catch { /* ignore */ }
    }
  }
}
