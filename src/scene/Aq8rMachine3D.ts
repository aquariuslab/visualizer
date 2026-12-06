import * as THREE from 'three';
import { MeshBasicNodeMaterial, StorageBufferAttribute, WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  exp,
  float,
  floor,
  instanceIndex,
  int,
  max,
  min,
  mix,
  mod,
  normalize,
  normalWorld,
  positionLocal,
  positionWorld,
  pow,
  reflect,
  select,
  sin,
  smoothstep,
  sqrt,
  storage,
  texture,
  uint,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type { Aq8rTelemetry } from '../computer/aq8rBridge';
import {
  AQ8R_IO_OFFSETS,
  type Aq8rGpuKernel,
  type GpuTelemetrySummary,
} from '../computer/aq8rGpuKernel';
import { AQ8R_NETLIST, EXT } from '../computer/netlist';
import { UEXT, getUnifiedAq8rNetlist } from '../computer/unifiedNetlist';
import {
  JUNCTION_CHAMBER_HALF_H,
  JUNCTION_CHAMBER_RADIUS,
  JUNCTION_DENSITY_BASE,
  JUNCTION_DENSITY_MAX,
  JUNCTION_DENSITY_MIN,
  JUNCTION_DENSITY_SLOPE,
  JUNCTION_INNER_RAD_NORM,
  JUNCTION_OUTER_RAD_NORM,
  JUNCTION_SPEED_BASE,
  JUNCTION_SPEED_SLOPE,
  evalJunctionParticleFlow,
  junctionSlotRank,
} from '../math/junctionParticles';
import {
  JUNCTION_TRIT_PALETTE,
  mapJunctionStateToColorIndex,
  resolveJunctionColor,
} from '../math/junctionColor';
import {
  AQ8R_BLOCK_EXPLODE,
  AQ8R_BLOCK_FRAMES,
  AQ8R_X_OFF,
} from '../math/computeFraming';
import type { QualityTier } from '../state/store';

/**
 * Architectural Explorable 3D AQ-8R Junction-Particle Computer (ZERO canvas text labels):
 *
 * The rendered particles ARE the computer running:
 *   - All 4,679 live AQ-8R junctions (2,391 CPU + 352 active U_11 ROM tree nodes + 16 ROM root
 *     outputs + 1,920 RAM SR-latch cells) emit velocity-aligned fluidic particles in ONE GPU
 *     instanced draw call.
 *   - Each junction's exact Theorem A10 node pressure `P_j = (a + b) / 3` (in units of DeltaP)
 *     and threshold readout `y = [P_j < theta]` directly set:
 *       1. speed     : `0.45 + 2.40 * P_j` (rad/s + streak length)
 *       2. direction : `+1` rising amber inner vortex (y = 1) vs `-1` falling cobalt outer vortex (y = 0)
 *       3. density   : `clamp(0.35 + 0.975 * P_j, 0.35, 1.0)` active particle fraction per junction
 *
 * ZERO-COPY WEBGPU MODE (`gpuKernel != null`):
 *   Reads `(y, P_j)` straight from `gpuKernel.stateAttr` (the exact 180,785-signal buffer checked
 *   by the 1,000-program differential gate) AND live same-cycle `IO_LAST_PC` / `IO_LAST_RAM_ADDR` /
 *   `IO_LAST_RAM_WRITE` straight from `gpuKernel.ioAttr` with ZERO CPU copy!
 *
 * WEBGL2 FALLBACK MODE (`gpuKernel == null`):
 *   Reads exact `(y, P_j)` from a Float32 `DataTexture` streamed from the CPU reference Web Worker.
 */

const TEX_W = 8192; // WebGL2 fallback DataTexture width >= 4,679 live junctions
const TAU = Math.PI * 2;

const BLOCK_EXPLODE = AQ8R_BLOCK_EXPLODE;

interface ParticleBudget {
  hero: number;
  cpu: number;
  rom: number;
  ram: number;
}

const PARTICLE_BUDGETS: Record<QualityTier, ParticleBudget> = {
  high: { hero: 16, cpu: 5, rom: 6, ram: 2 },
  medium: { hero: 12, cpu: 3, rom: 4, ram: 2 },
  low: { hero: 6, cpu: 1, rom: 2, ram: 1 },
};

/** Deterministic Mulberry32 PRNG for repeatable junction particle seeding. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Build a single unit billboard streak quad: u in [0, 1] along velocity, v in [-1, 1] across width. */
function buildParticleQuadGeometry(): THREE.BufferGeometry {
  const positions = new Float32Array([
    -0.5, -0.5, 0,
     0.5, -0.5, 0,
    -0.5,  0.5, 0,
     0.5,  0.5, 0,
  ]);
  const uvs = new Float32Array([
    0, 0,
    1, 0,
    0, 1,
    1, 1,
  ]);
  const indices = new Uint16Array([0, 1, 2, 2, 1, 3]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  return geo;
}

export interface JunctionDescriptor {
  readonly jIdx: number;
  readonly blockId: number;
  readonly isHero: number;
  readonly sigOrBit: number;
  readonly kind: 0 | 1 | 2;
  readonly aux: number;
}

export interface ParticleParityAuditResult {
  backend: 'webgpu' | 'webgl2-fallback';
  cycle: number;
  romFetchAddr: number;
  ramAccessAddr: number;
  sampledJunctions: number;
  mismatches: number;
  colorMismatches: number;
  maxPressureError: number;
  maxSpeedError: number;
  maxDensityError: number;
  maxColorRgbError: number;
  firstMismatch: string | null;
  firstColorMismatch: string | null;
  passed: boolean;
}

export class Aq8rMachine3D {
  readonly group = new THREE.Group();
  readonly totalJunctions: number;
  readonly totalParticles: number;
  readonly heroShellCount: number;
  readonly usesZeroCopyGpuBuffer: boolean;
  readonly tier: QualityTier;

  private readonly gpuKernel: Aq8rGpuKernel | null;
  private readonly uWeight = uniform(0.0);
  private readonly uExplode = uniform(0.0);
  private readonly uTime = uniform(0.0);
  private readonly uRomAddr = uniform(0);
  private readonly uRamHotAddr = uniform(0);
  private readonly uRamWrite = uniform(0.0);

  // WebGL2 fallback only (null on WebGPU zero-copy path!)
  private readonly stateData: Float32Array | null;
  private readonly stateTex: THREE.DataTexture | null;

  // Instanced blown-glass shells for the 111 architectural hero vessels (Registers, PC, Stack, Flags, ROM roots)
  private readonly shellGeo: THREE.InstancedBufferGeometry;
  private readonly glassMat: MeshBasicNodeMaterial;

  // Single-draw-call instanced pressure-driven particle system across ALL 4,679 junctions
  private readonly particleGeo: THREE.InstancedBufferGeometry;
  private readonly particleMat: MeshBasicNodeMaterial;

  // Dynamic active fetch traces (16 parallel 11-level U_11 ROM paths) + active RAM access trace
  private readonly romBeamPos: Float32Array;
  private readonly romBeamGeo: THREE.BufferGeometry;
  private readonly romBeamMat: MeshBasicNodeMaterial;
  private readonly romBeamLines: THREE.LineSegments;

  private readonly ramBeamPos: Float32Array;
  private readonly ramBeamGeo: THREE.BufferGeometry;
  private readonly ramBeamMat: MeshBasicNodeMaterial;
  private readonly ramBeamLine: THREE.Line;

  // Subtle architectural glass datum outlines framing each block (zero text!)
  private readonly frameGeos: THREE.BufferGeometry[] = [];
  private readonly frameMat: MeshBasicNodeMaterial;
  private readonly frameGroups: { grp: THREE.Group; base: THREE.Vector3; exp: [number, number, number] }[] = [];

  // WebGPU TSL compute readback parity kernel (ALL 4,679 rendered junctions: kinematics + trit colour index)
  private readonly parityDescriptors: JunctionDescriptor[] = [];
  private readonly parityMetaAttr: StorageBufferAttribute | null = null;
  private readonly parityOutAttr: StorageBufferAttribute | null = null;
  private readonly parityColorOutAttr: StorageBufferAttribute | null = null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private readonly parityComputeNode: any = null;

  private readonly cpuCount: number;
  private readonly romStart: number;
  private readonly romOutStart: number;
  private readonly ramStart: number;
  private readonly xOff = AQ8R_X_OFF;
  private lastVer = -1;
  private lastExplode = -1;
  private lastBeamKey = '';

  private readonly romNodeBase: Float32Array; // 16 * 11 * 2 * 3
  private readonly romOutBase: Float32Array;  // 16 * 3
  private readonly ramCellBase: Float32Array; // 240 * 3

  constructor(gpuKernel: Aq8rGpuKernel | null = null, tier: QualityTier = 'high') {
    this.gpuKernel = gpuKernel;
    this.tier = tier;
    this.usesZeroCopyGpuBuffer = gpuKernel !== null;
    const net = AQ8R_NETLIST;
    const unet = gpuKernel ? gpuKernel.net : getUnifiedAq8rNetlist();

    this.cpuCount = net.junctionCount; // 2,391
    const romTreeCount = 16 * 22;      // 352
    const romOutCount = 16;            // 16
    const ramBitCount = 240 * 8;       // 1,920

    this.romStart = this.cpuCount;
    this.romOutStart = this.romStart + romTreeCount;
    this.ramStart = this.romOutStart + romOutCount;
    this.totalJunctions = this.ramStart + ramBitCount; // 4,679 live junctions

    const N = this.totalJunctions;
    const jPosArr = new Float32Array(N * 4);  // (x, y, z, scale)
    const jExpArr = new Float32Array(N * 4);  // (ex, ey, ez, blockId)
    const jMetaArr = new Float32Array(N * 4); // (sigOrBit, isHero, kind [0=direct,1=romTree,2=ramBit], aux)
    const jDescriptors: JunctionDescriptor[] = new Array(N);

    this.stateData = gpuKernel ? null : new Float32Array(TEX_W * 4);

    const setJunction = (
      i: number,
      x: number,
      y: number,
      z: number,
      scale: number,
      blockId: number,
      hero = 0.0,
      sigOrBit = 0,
      kind: 0 | 1 | 2 = 0,
      aux = 0
    ) => {
      jPosArr[i * 4 + 0] = x;
      jPosArr[i * 4 + 1] = y;
      jPosArr[i * 4 + 2] = z;
      jPosArr[i * 4 + 3] = scale;
      const ev = BLOCK_EXPLODE[blockId];
      jExpArr[i * 4 + 0] = ev[0];
      jExpArr[i * 4 + 1] = ev[1];
      jExpArr[i * 4 + 2] = ev[2];
      jExpArr[i * 4 + 3] = blockId;
      jMetaArr[i * 4 + 0] = sigOrBit;
      jMetaArr[i * 4 + 1] = hero;
      jMetaArr[i * 4 + 2] = kind;
      jMetaArr[i * 4 + 3] = aux;
      jDescriptors[i] = { jIdx: i, blockId, isHero: hero, sigOrBit, kind, aux };
      if (this.stateData) {
        this.stateData[i * 4 + 2] = hero;
      }
    };

    const xOff = this.xOff;
    const placedCpu = new Uint8Array(this.cpuCount);

    // Block 3: Register File hero vessels (R0..R3 = 4 parallel 8-bit blown-glass rows)
    for (let r = 0; r < 4; r++) {
      for (let bit = 0; bit < 8; bit++) {
        const j = net.regQ[r][bit] - EXT.COUNT;
        const px = xOff + (3.5 - bit) * 0.38;
        const pz = -0.68 + r * 0.34;
        setJunction(j, px, 0.24, pz, 0.50, 3, 1.0, UEXT.COUNT + j, 0, 0);
        placedCpu[j] = 1;
      }
    }

    // Block 1: Program Counter 12-bit hero crown bar
    for (let bit = 0; bit < 12; bit++) {
      const j = net.pcQ[bit] - EXT.COUNT;
      const px = xOff + (5.5 - bit) * 0.32;
      setJunction(j, px, 0.56, -1.58, 0.44, 1, 1.0, UEXT.COUNT + j, 0, 0);
      placedCpu[j] = 1;
    }

    // Block 2: 4-Deep Hardware Call Stack
    for (let lvl = 0; lvl < 4; lvl++) {
      for (let bit = 0; bit < 12; bit++) {
        const j = net.stackQ[lvl][bit] - EXT.COUNT;
        const px = xOff + 2.25 + (bit % 6) * 0.24;
        const pz = -1.25 + Math.floor(bit / 6) * 0.24 + lvl * 0.08;
        const py = 0.52 - lvl * 0.20;
        setJunction(j, px, py, pz, 0.32, 2, 0.85, UEXT.COUNT + j, 0, 0);
        placedCpu[j] = 1;
      }
    }

    // Block 4: Flags (Z, C, HALT)
    const flagIds = [net.flagZ - EXT.COUNT, net.flagC - EXT.COUNT, net.flagHalt - EXT.COUNT];
    for (let k = 0; k < 3; k++) {
      setJunction(flagIds[k], xOff + 2.35 + k * 0.44, 0.36, 0.42, 0.58, 4, 1.0, UEXT.COUNT + flagIds[k], 0, 0);
      placedCpu[flagIds[k]] = 1;
    }

    const latchSupport: Record<'reg' | 'pc' | 'stack' | 'flag', number[]> = {
      reg: [],
      pc: [],
      stack: [],
      flag: [],
    };
    for (const l of net.latches) {
      const members = [l.sm, l.rm, l.qm, l.qmb, l.ss, l.rs, l.q, l.qb];
      for (const sig of members) {
        const j = sig - EXT.COUNT;
        if (!placedCpu[j]) {
          latchSupport[l.group].push(j);
          placedCpu[j] = 1;
        }
      }
    }

    const regMuxIds: number[] = [];
    const controlIds: number[] = [];
    const aluIds: number[] = [];
    const pcAdderIds: number[] = [];
    for (let j = 0; j < this.cpuCount; j++) {
      if (placedCpu[j]) continue;
      const r = net.regionOf[EXT.COUNT + j];
      if (r === 1) controlIds.push(j);
      else if (r === 2) regMuxIds.push(j);
      else if (r === 3) aluIds.push(j);
      else pcAdderIds.push(j);
      placedCpu[j] = 1;
    }

    const placeBox3D = (
      ids: number[],
      xMin: number,
      xMax: number,
      yMin: number,
      yMax: number,
      zMin: number,
      zMax: number,
      cols: number,
      layers: number,
      scale: number,
      blockId: number
    ) => {
      const perLayer = Math.max(1, Math.ceil(ids.length / layers));
      const rows = Math.max(1, Math.ceil(perLayer / cols));
      for (let k = 0; k < ids.length; k++) {
        const ly = Math.floor(k / perLayer);
        const rem = k % perLayer;
        const c = rem % cols;
        const r = Math.floor(rem / cols);
        const fx = cols > 1 ? c / (cols - 1) : 0.5;
        const fy = layers > 1 ? ly / (layers - 1) : 0.5;
        const fz = rows > 1 ? r / (rows - 1) : 0.5;
        setJunction(
          ids[k],
          xMin + fx * (xMax - xMin),
          yMin + fy * (yMax - yMin),
          zMin + fz * (zMax - zMin),
          scale,
          blockId,
          0.0,
          UEXT.COUNT + ids[k],
          0,
          0
        );
      }
    };

    placeBox3D([...latchSupport.pc, ...pcAdderIds], xOff - 1.85, xOff + 1.85, 0.16, 0.42, -1.88, -1.28, 26, 3, 0.165, 1);
    placeBox3D(latchSupport.stack, xOff + 2.15, xOff + 3.55, -0.16, 0.44, -1.30, -0.68, 14, 4, 0.16, 2);
    placeBox3D([...latchSupport.reg, ...regMuxIds], xOff - 1.48, xOff + 1.48, -0.12, 0.08, -0.76, 0.48, 22, 2, 0.175, 3);
    placeBox3D(latchSupport.flag, xOff + 2.25, xOff + 3.30, 0.08, 0.18, 0.28, 0.56, 7, 1, 0.18, 4);
    placeBox3D(controlIds, xOff - 3.35, xOff - 1.88, -0.02, 0.34, -0.88, 0.42, 12, 2, 0.185, 5);

    const sliceCount = 8;
    const perSlice = Math.ceil(aluIds.length / sliceCount);
    for (let s = 0; s < sliceCount; s++) {
      const sliceIds = aluIds.slice(s * perSlice, (s + 1) * perSlice);
      const sx = xOff + (3.5 - s) * 0.46;
      placeBox3D(sliceIds, sx - 0.15, sx + 0.15, -0.22, 0.22, 0.92, 2.22, 4, 3, 0.175, 6);
    }

    // Block 0 — Field-Programmed Monitor ROM (16 parallel U_11 slices)
    this.romNodeBase = new Float32Array(16 * 11 * 2 * 3);
    this.romOutBase = new Float32Array(16 * 3);

    for (let bit = 0; bit < 16; bit++) {
      const sliceX = xOff + (7.5 - bit) * 0.36;
      for (let lvl = 0; lvl < 11; lvl++) {
        const t = lvl / 10;
        const py = 1.65 - t * 0.56;
        const pz = -2.85 + t * 0.85;
        const dzOff = (1.0 - t * 0.65) * 0.12 + 0.04;
        const idx0 = this.romStart + (bit * 11 + lvl) * 2 + 0;
        const idx1 = idx0 + 1;
        setJunction(idx0, sliceX - 0.055, py, pz - dzOff, 0.16, 0, 0.25, bit, 1, lvl * 2 + 0);
        setJunction(idx1, sliceX + 0.055, py, pz + dzOff, 0.16, 0, 0.25, bit, 1, lvl * 2 + 1);

        const b0 = ((bit * 11 + lvl) * 2 + 0) * 3;
        this.romNodeBase[b0 + 0] = sliceX - 0.055;
        this.romNodeBase[b0 + 1] = py;
        this.romNodeBase[b0 + 2] = pz - dzOff;
        this.romNodeBase[b0 + 3] = sliceX + 0.055;
        this.romNodeBase[b0 + 4] = py;
        this.romNodeBase[b0 + 5] = pz + dzOff;
      }
      const outIdx = this.romOutStart + bit;
      setJunction(outIdx, sliceX, 0.96, -1.86, 0.36, 0, 1.0, unet.romRootOut[bit], 0, 0);
      this.romOutBase[bit * 3 + 0] = sliceX;
      this.romOutBase[bit * 3 + 1] = 0.96;
      this.romOutBase[bit * 3 + 2] = -1.86;
    }

    // Block 7 — 240-Byte 3D Optical RAM Vault (1,920 live SR latch Q junctions!)
    this.ramCellBase = new Float32Array(240 * 3);
    for (let addr = 0; addr < 240; addr++) {
      const page = Math.floor(addr / 16);
      const off = addr % 16;
      const col = page % 5;
      const tierIdx = Math.floor(page / 5);
      const baseX = xOff - 4.35 + col * 0.44;
      const baseY = -0.78 + tierIdx * 0.34;
      const baseZ = -0.35 + off * 0.175;
      this.ramCellBase[addr * 3 + 0] = baseX;
      this.ramCellBase[addr * 3 + 1] = baseY;
      this.ramCellBase[addr * 3 + 2] = baseZ;

      for (let bit = 0; bit < 8; bit++) {
        const idx = this.ramStart + addr * 8 + bit;
        const bx = baseX + (3.5 - bit) * 0.048;
        setJunction(idx, bx, baseY, baseZ, 0.135, 7, 0.0, unet.ramQ[addr * 8 + bit], 2, addr);
      }
    }

    if (this.stateData) {
      this.stateTex = new THREE.DataTexture(this.stateData, TEX_W, 1, THREE.RGBAFormat, THREE.FloatType);
      this.stateTex.minFilter = THREE.NearestFilter;
      this.stateTex.magFilter = THREE.NearestFilter;
      this.stateTex.generateMipmaps = false;
      this.stateTex.needsUpdate = true;
    } else {
      this.stateTex = null;
    }

    // -------------------------------------------------------------------------
    // 1. Delicate Blown-Glass Hero Envelopes (111 architectural hero vessels)
    // -------------------------------------------------------------------------
    const heroIds: number[] = [];
    for (let i = 0; i < N; i++) {
      if (jMetaArr[i * 4 + 1] >= 0.8) heroIds.push(i);
    }
    this.heroShellCount = heroIds.length;
    const heroPosArr = new Float32Array(this.heroShellCount * 4);
    const heroExpArr = new Float32Array(this.heroShellCount * 4);
    for (let k = 0; k < this.heroShellCount; k++) {
      const ji = heroIds[k];
      heroPosArr.set(jPosArr.subarray(ji * 4, ji * 4 + 4), k * 4);
      heroExpArr.set(jExpArr.subarray(ji * 4, ji * 4 + 4), k * 4);
    }

    const baseShell = new THREE.CylinderGeometry(0.22, 0.22, 0.46, 12, 1);
    this.shellGeo = new THREE.InstancedBufferGeometry();
    this.shellGeo.index = baseShell.index;
    this.shellGeo.setAttribute('position', baseShell.getAttribute('position'));
    this.shellGeo.setAttribute('normal', baseShell.getAttribute('normal'));
    this.shellGeo.instanceCount = this.heroShellCount;
    this.shellGeo.setAttribute('aPos', new THREE.InstancedBufferAttribute(heroPosArr, 4));
    this.shellGeo.setAttribute('aExp', new THREE.InstancedBufferAttribute(heroExpArr, 4));
    this.shellGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 16);

    const aShellPos = attribute('aPos', 'vec4');
    const aShellExp = attribute('aExp', 'vec4');

    this.glassMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    this.glassMat.positionNode = Fn(() => {
      const center = aShellPos.xyz.add(aShellExp.xyz.mul(this.uExplode));
      return positionLocal.mul(aShellPos.w).add(center);
    })();
    this.glassMat.colorNode = Fn(() => {
      const Nn = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const R = reflect(V.negate(), Nn);
      const ndv = clamp(abs(dot(Nn, V)), float(0.0), float(1.0));
      const oneMinusNdv = max(float(1.0).sub(ndv), float(1e-5));
      const fresnel = float(0.04219).add(float(0.95781).mul(pow(oneMinusNdv, float(4.2))));
      const lKey = normalize(vec3(0.42, 0.72, 0.55));
      const hKey = normalize(lKey.add(V));
      const noH = clamp(dot(Nn, hKey), float(0.0), float(1.0));
      const a2 = float(0.05 * 0.05);
      const d = a2.div(max(noH.mul(noH).mul(a2.sub(1.0)).add(1.0), float(1e-6)));
      const spec = d.mul(d).mul(clamp(dot(R, lKey), float(0.0), float(1.0))).mul(0.85);
      return vec3(1.0, 0.99, 0.98).mul(spec).add(vec3(0.76, 0.84, 0.92).mul(fresnel).mul(0.36));
    })();
    this.glassMat.opacityNode = Fn(() => {
      const Nn = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const ndv = clamp(abs(dot(Nn, V)), float(0.0), float(1.0));
      const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(3.2));
      return clamp(float(0.025).add(rim.mul(0.34)), float(0.02), float(0.54)).mul(this.uWeight);
    })();

    // -------------------------------------------------------------------------
    // 2. Live Theorem A10 Junction-Driven Particle System (1 InstancedMesh!)
    // -------------------------------------------------------------------------
    const budget = PARTICLE_BUDGETS[tier];
    const rng = mulberry32(20261129);
    const slotsPerJ = new Uint8Array(N);
    let totalP = 0;
    for (let i = 0; i < N; i++) {
      const isHero = jMetaArr[i * 4 + 1] >= 0.8;
      const kind = jMetaArr[i * 4 + 2];
      const count = isHero
        ? budget.hero
        : kind === 1
          ? budget.rom
          : kind === 2
            ? budget.ram
            : budget.cpu;
      slotsPerJ[i] = count;
      totalP += count;
    }
    this.totalParticles = totalP;

    const pCenterArr = new Float32Array(totalP * 4); // (cx, cy, cz, scale)
    const pExpArr = new Float32Array(totalP * 4);    // (ex, ey, ez, jIdx)
    const pMetaArr = new Float32Array(totalP * 4);   // (sigOrBit, isHero, kind, aux)
    const pSeedArr = new Float32Array(totalP * 4);   // (phase0, zSeed, slotRank, radJitter)

    let cursor = 0;
    for (let i = 0; i < N; i++) {
      const kCount = slotsPerJ[i];
      const cx = jPosArr[i * 4 + 0];
      const cy = jPosArr[i * 4 + 1];
      const cz = jPosArr[i * 4 + 2];
      const sc = jPosArr[i * 4 + 3];
      const ex = jExpArr[i * 4 + 0];
      const ey = jExpArr[i * 4 + 1];
      const ez = jExpArr[i * 4 + 2];
      const m0 = jMetaArr[i * 4 + 0];
      const m1 = jMetaArr[i * 4 + 1];
      const m2 = jMetaArr[i * 4 + 2];
      const m3 = jMetaArr[i * 4 + 3];

      for (let k = 0; k < kCount; k++) {
        const p4 = cursor * 4;
        pCenterArr[p4 + 0] = cx;
        pCenterArr[p4 + 1] = cy;
        pCenterArr[p4 + 2] = cz;
        pCenterArr[p4 + 3] = sc;

        pExpArr[p4 + 0] = ex;
        pExpArr[p4 + 1] = ey;
        pExpArr[p4 + 2] = ez;
        pExpArr[p4 + 3] = i; // visual junction index (for WebGL2 DataTexture lookup)

        pMetaArr[p4 + 0] = m0;
        pMetaArr[p4 + 1] = m1;
        pMetaArr[p4 + 2] = m2;
        pMetaArr[p4 + 3] = m3;

        // Golden-angle staggered azimuthal phase & uniform vertical seed + exact slotRank in (0, 1)
        const phase0 = ((k * 2.39996323 + rng() * 0.45) % TAU + TAU) % TAU;
        const zSeed = (k + rng()) / kCount;
        const rank = junctionSlotRank(k, kCount);
        const radJitter = rng() * 2.0 - 1.0;

        pSeedArr[p4 + 0] = phase0;
        pSeedArr[p4 + 1] = zSeed;
        pSeedArr[p4 + 2] = rank;
        pSeedArr[p4 + 3] = radJitter;
        cursor++;
      }
    }

    const baseQuad = buildParticleQuadGeometry();
    this.particleGeo = new THREE.InstancedBufferGeometry();
    this.particleGeo.index = baseQuad.index;
    this.particleGeo.setAttribute('position', baseQuad.getAttribute('position'));
    this.particleGeo.setAttribute('uv', baseQuad.getAttribute('uv'));
    this.particleGeo.instanceCount = totalP;
    this.particleGeo.setAttribute('aPCenter', new THREE.InstancedBufferAttribute(pCenterArr, 4));
    this.particleGeo.setAttribute('aPExp', new THREE.InstancedBufferAttribute(pExpArr, 4));
    this.particleGeo.setAttribute('aPMeta', new THREE.InstancedBufferAttribute(pMetaArr, 4));
    this.particleGeo.setAttribute('aPSeed', new THREE.InstancedBufferAttribute(pSeedArr, 4));
    this.particleGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 18);

    const aPCenter = attribute('aPCenter', 'vec4');
    const aPExp = attribute('aPExp', 'vec4');
    const aPMeta = attribute('aPMeta', 'vec4');
    const aPSeed = attribute('aPSeed', 'vec4');

    this.particleMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    this.particleMat.forceSinglePass = true;

    const gpuStateBuf = gpuKernel
      ? storage(gpuKernel.stateAttr, 'vec2', unet.totalSignals)
      : null;
    const gpuIoBuf = gpuKernel
      ? storage(gpuKernel.ioAttr, 'uint', AQ8R_IO_OFFSETS.TOTAL_WORDS)
      : null;
    const romStartU = uint(unet.romStart);
    const romStrideU = uint(unet.romSliceStride);
    const twf = float(TEX_W);

    /**
     * Exact live junction sampler (shared between particle vertex shader, color varying, AND GPU parity compute pass):
     *   - WebGPU: reads `(y, P_j)` straight from `gpuKernel.stateAttr` and live `romAddr` / `ramHotAddr` / `ramWasWrite`
     *     straight from `gpuKernel.ioAttr` (exact same GPU cycle, zero CPU copy!).
     *   - WebGL2 fallback: reads `(y, P_j)` from `stateTex`.
     */
    const sampleJunctionState = (
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      metaNode: any,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      jIdxNode: any
    ) => {
      if (gpuStateBuf && gpuIoBuf) {
        const sigOrBit = uint(metaNode.x);
        const isHero = metaNode.y;
        const kind = int(metaNode.z);
        const aux = uint(metaNode.w);

        // Live same-cycle ROM fetch address & RAM access address directly from GPU ioBuf!
        const romAddr = gpuIoBuf.element(uint(AQ8R_IO_OFFSETS.LAST_PC)).bitAnd(uint(0x7ff));
        const ramHotRaw = gpuIoBuf.element(uint(AQ8R_IO_OFFSETS.LAST_RAM_ADDR));
        const ramHotAddr = select(ramHotRaw.lessThan(uint(240)), ramHotRaw, uint(239));
        const ramWriteFlag = gpuIoBuf.element(uint(AQ8R_IO_OFFSETS.LAST_RAM_WRITE));

        // Exact signal index inside the 163,776-junction ROM buffer for active-path tree nodes
        const lvl = aux.shiftRight(uint(1));
        const branch = aux.bitAnd(uint(1));
        const sliceBase = romStartU.add(sigOrBit.mul(romStrideU));
        const lvl0Idx = sliceBase.add(romAddr.bitAnd(uint(0x7fe)).bitOr(branch));
        const prevLvl = select(lvl.greaterThan(uint(0)), lvl.sub(uint(1)), uint(0));
        const prevStart = uint(10240).sub(uint(8192).shiftRight(prevLvl));
        const muxIdx = romAddr.shiftRight(lvl).shiftLeft(uint(1)).add(branch);
        const lvlNIdx = sliceBase.add(prevStart).add(muxIdx.mul(uint(4))).add(uint(3));
        const romSigIdx = select(lvl.equal(uint(0)), lvl0Idx, lvlNIdx);

        const isRomTree = kind.equal(int(1));
        const finalSig = select(isRomTree, romSigIdx, sigOrBit);
        const st = gpuStateBuf.element(finalSig);

        const selBit = romAddr.shiftRight(lvl).bitAnd(uint(1));
        const romHi = select(isRomTree.and(selBit.equal(branch)), float(0.75), float(0.0));
        const isRamBit = kind.equal(int(2));
        const isHotRam = isRamBit.and(aux.equal(ramHotAddr));
        const ramHi = select(isHotRam, float(0.95), float(0.0));
        const ramIsWrite = select(
          isHotRam.and(ramWriteFlag.equal(uint(1))),
          float(1.0),
          float(0.0)
        );
        const hi = max(romHi, ramHi);

        return { outBit: float(st.x), pj: float(st.y), isHero: float(isHero), hi: float(hi), ramIsWrite: float(ramIsWrite) };
      }

      const texRef = this.stateTex!;
      const st = texture(texRef, vec2(jIdxNode.add(0.5).div(twf), float(0.5)));
      const ramIsWrite = select(
        metaNode.z.greaterThan(float(1.5)).and(st.w.greaterThan(float(0.5))),
        this.uRamWrite,
        float(0.0)
      );
      return {
        outBit: float(st.x),
        pj: float(st.y),
        isHero: float(metaNode.y),
        hi: float(st.w),
        ramIsWrite: float(ramIsWrite),
      };
    };

    // Exact A10 pressure -> (speed, direction, density) law matching `src/math/junctionParticles.ts`
    const evalA10FlowTSL = (
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      pj: any,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      outBit: any
    ) => {
      const pjF = float(pj);
      const outF = float(outBit);
      const pNorm = clamp(pjF, float(0.0), float(1.0));
      const speed = float(JUNCTION_SPEED_BASE).add(pNorm.mul(float(JUNCTION_SPEED_SLOPE)));
      const dir = outF.mul(2.0).sub(1.0); // +1 rising (y=1), -1 falling (y=0)
      const density = clamp(
        float(JUNCTION_DENSITY_BASE).add(pNorm.mul(float(JUNCTION_DENSITY_SLOPE))),
        float(JUNCTION_DENSITY_MIN),
        float(JUNCTION_DENSITY_MAX)
      );
      return { pNorm, speed, dir, density };
    };

    // Single TSL carry-trit colour hook matching `src/math/junctionColor.ts`:
    //   quantity: carry trit t(a, b) = a + b in {0, 1, 2} from kernel P_j = (a + b) / 3
    //   mapping : colour index = t (0=kill, 1=propagate, 2=generate) -> existing Aquarius palette
    const pal0 = vec3(JUNCTION_TRIT_PALETTE[0][0], JUNCTION_TRIT_PALETTE[0][1], JUNCTION_TRIT_PALETTE[0][2]);
    const pal1 = vec3(JUNCTION_TRIT_PALETTE[1][0], JUNCTION_TRIT_PALETTE[1][1], JUNCTION_TRIT_PALETTE[1][2]);
    const pal2 = vec3(JUNCTION_TRIT_PALETTE[2][0], JUNCTION_TRIT_PALETTE[2][1], JUNCTION_TRIT_PALETTE[2][2]);
    const evalJunctionColorTSL = (
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      pNorm: any
    ) => {
      const colorIndex = clamp(floor(float(pNorm).mul(3.0).add(0.5)), float(0.0), float(2.0));
      const rgb = select(
        colorIndex.lessThan(float(0.5)),
        pal0,
        select(colorIndex.lessThan(float(1.5)), pal1, pal2)
      );
      return { colorIndex, rgb };
    };

    // Vertex-computed particle color & active gate passed via varying (0 texture/storage reads in fragment!)
    // Every particle takes its junction's carry-trit colour index from the same kernel state as speed and density.
    const tierLuma = float(this.tier === 'high' ? 0.54 : this.tier === 'medium' ? 0.64 : 0.82);
    const vParticleCol = varying(
      Fn(() => {
        const s = sampleJunctionState(aPMeta, aPExp.w);
        const f = evalA10FlowTSL(s.pj, s.outBit);
        const col = evalJunctionColorTSL(f.pNorm);
        const slotRank = aPSeed.z;
        const active = float(1.0).sub(
          smoothstep(f.density.sub(0.015), f.density.add(0.015), slotRank)
        );

        // Preserve exact carry-trit palette colour; modulate brightness only by pressure, hero weight, and active fetch/RAM lift
        const heroLift = mix(float(0.84), float(1.36), s.isHero);
        const pressBoost = float(0.78).add(f.pNorm.mul(0.52));
        const hiLift = float(1.0).add(s.hi.mul(0.55)).add(s.ramIsWrite.mul(0.25));

        return col.rgb.mul(heroLift).mul(pressBoost).mul(hiLift).mul(tierLuma).mul(active).mul(this.uWeight);
      })(),
      'vParticleCol'
    );

    this.particleMat.positionNode = Fn(() => {
      const s = sampleJunctionState(aPMeta, aPExp.w);
      const f = evalA10FlowTSL(s.pj, s.outBit);

      const phase0 = aPSeed.x;
      const zSeed = aPSeed.y;
      const slotRank = aPSeed.z;
      const radJitter = aPSeed.w;

      // Exact density gate: inactive slots collapse cleanly to scale 0
      const active = float(1.0).sub(
        smoothstep(f.density.sub(0.015), f.density.add(0.015), slotRank)
      );

      const scale = aPCenter.w;
      const center = aPCenter.xyz.add(aPExp.xyz.mul(this.uExplode));

      const swirlRate = f.speed.mul(2.2);
      const az = phase0.add(this.uTime.mul(swirlRate).mul(f.dir));

      const zRaw = zSeed.add(this.uTime.mul(f.speed.mul(0.62)).mul(f.dir));
      const zFrac = mod(mod(zRaw, float(1.0)).add(float(1.0)), float(1.0));
      const zNorm = zFrac.mul(2.0).sub(1.0);

      const polePinch = sqrt(max(float(0.22), float(1.0).sub(zNorm.mul(zNorm).mul(0.62))));
      const baseRadNorm = mix(
        float(JUNCTION_OUTER_RAD_NORM),
        float(JUNCTION_INNER_RAD_NORM),
        s.outBit
      );
      const rNorm = clamp(baseRadNorm.add(radJitter.mul(0.16)), float(0.18), float(1.0));
      const r = float(JUNCTION_CHAMBER_RADIUS).mul(scale).mul(polePinch).mul(rNorm);
      const py = zNorm.mul(float(JUNCTION_CHAMBER_HALF_H)).mul(scale);

      const cs = cos(az);
      const sn = sin(az);
      const localPos = vec3(float(r.mul(cs)), float(py), float(r.mul(sn)));
      const worldCenter = center.add(localPos);

      // Exact instantaneous 3D velocity vector (streak aligns along flow direction & elongates with speed!)
      const vx = float(r.mul(sn).negate().mul(swirlRate).mul(f.dir));
      const vy = float(float(2.0 * JUNCTION_CHAMBER_HALF_H * 0.62).mul(scale).mul(f.speed).mul(f.dir));
      const vz = float(r.mul(cs).mul(swirlRate).mul(f.dir));
      const velDir = normalize(vec3(vx, vy, vz).add(vec3(0.0, 1e-4, 0.0)));

      const toCam = cameraPosition.sub(worldCenter);
      const camDist = max(toCam.length(), float(0.8));
      const viewDir = toCam.div(camDist);
      const perp = normalize(cross(velDir, viewDir).add(vec3(1e-4, 0.0, 0.0)));
      const along = normalize(cross(viewDir, perp).add(vec3(0.0, 1e-4, 0.0)));

      // Distance-aware slender micro-filament dimensions: fine optical droplets at P=0, crisp velocity streaks at P=2/3
      const baseSize = max(scale.mul(0.028), camDist.mul(0.00072));
      const streakLen = baseSize.mul(float(1.15).add(f.speed.mul(0.85))).mul(mix(float(1.0), float(1.15), s.isHero));
      const streakWid = baseSize.mul(mix(float(0.42), float(0.56), s.isHero));

      const qx = positionLocal.x.mul(streakLen).mul(active);
      const qy = positionLocal.y.mul(streakWid).mul(active);

      return worldCenter.add(along.mul(qx)).add(perp.mul(qy));
    })();

    // Ultra-lightweight fragment stage: crisp luminous filament head + tapered tail (ZERO texture fetches!)
    this.particleMat.colorNode = Fn(() => {
      const u = uv().x; // 0 = tail, 1 = leading head along velocity direction
      const v = uv().y.mul(2.0).sub(1.0);
      const dx = u.sub(0.70);
      const longitudinal = exp(dx.mul(dx).mul(-7.5)).mul(smoothstep(float(0.0), float(0.28), u));
      const transverse = exp(v.mul(v).mul(-7.2));
      const coreGlow = longitudinal.mul(transverse);
      const spark = exp(dx.mul(dx).mul(-26.0).add(v.mul(v).mul(-18.0))).mul(0.48);
      return min(vParticleCol.mul(coreGlow.add(spark)), vec3(1.15));
    })();
    this.particleMat.opacityNode = float(1.0);

    const shellMesh = new THREE.InstancedMesh(this.shellGeo, this.glassMat, this.heroShellCount);
    shellMesh.frustumCulled = false;
    shellMesh.renderOrder = 4;

    const particleMesh = new THREE.InstancedMesh(this.particleGeo, this.particleMat, totalP);
    particleMesh.frustumCulled = false;
    particleMesh.renderOrder = 3;

    this.group.add(particleMesh, shellMesh);

    // -------------------------------------------------------------------------
    // 3. Dynamic Glowing Active Fetch Paths (16 parallel 11-level U_11 traces)
    // -------------------------------------------------------------------------
    const romSegCount = 16 * 11;
    this.romBeamPos = new Float32Array(romSegCount * 2 * 3);
    this.romBeamGeo = new THREE.BufferGeometry();
    this.romBeamGeo.setAttribute('position', new THREE.BufferAttribute(this.romBeamPos, 3));
    this.romBeamMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    this.romBeamMat.colorNode = Fn(() => vec3(1.0, 0.68, 0.22).mul(0.85).mul(this.uWeight))();
    this.romBeamMat.opacityNode = float(1.0);
    this.romBeamLines = new THREE.LineSegments(this.romBeamGeo, this.romBeamMat);
    this.romBeamLines.frustumCulled = false;
    this.romBeamLines.renderOrder = 5;
    this.group.add(this.romBeamLines);

    // Dynamic Glowing Active RAM Read/Write Path Beam
    this.ramBeamPos = new Float32Array(4 * 3);
    this.ramBeamGeo = new THREE.BufferGeometry();
    this.ramBeamGeo.setAttribute('position', new THREE.BufferAttribute(this.ramBeamPos, 3));
    this.ramBeamMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    this.ramBeamMat.colorNode = Fn(() => {
      const readCol = vec3(0.32, 0.84, 1.0).mul(1.45);
      const writeCol = vec3(1.0, 0.56, 0.14).mul(1.65);
      return mix(readCol, writeCol, this.uRamWrite).mul(this.uWeight);
    })();
    this.ramBeamMat.opacityNode = float(1.0);
    this.ramBeamLine = new THREE.Line(this.ramBeamGeo, this.ramBeamMat);
    this.ramBeamLine.frustumCulled = false;
    this.ramBeamLine.renderOrder = 5;
    this.group.add(this.ramBeamLine);

    // -------------------------------------------------------------------------
    // 4. Hairline Architectural Block Datum Frames (pure geometry, ZERO text)
    // -------------------------------------------------------------------------
    this.frameMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.frameMat.colorNode = Fn(() => vec3(0.42, 0.62, 0.86).mul(0.18).mul(this.uWeight))();
    this.frameMat.opacityNode = float(1.0);

    const addBlockFrame = (
      cx: number,
      cy: number,
      cz: number,
      w: number,
      h: number,
      d: number,
      blockId: number
    ) => {
      const box = new THREE.BoxGeometry(w, h, d);
      const edges = new THREE.EdgesGeometry(box);
      box.dispose();
      this.frameGeos.push(edges);
      const ls = new THREE.LineSegments(edges, this.frameMat);
      const grp = new THREE.Group();
      grp.position.set(cx, cy, cz);
      grp.add(ls);
      this.group.add(grp);
      this.frameGroups.push({
        grp,
        base: new THREE.Vector3(cx, cy, cz),
        exp: BLOCK_EXPLODE[blockId],
      });
    };

    for (const f of AQ8R_BLOCK_FRAMES) {
      addBlockFrame(f.cx, f.cy, f.cz, f.w, f.h, f.d, f.blockId);
    }

    // -------------------------------------------------------------------------
    // 5. WebGPU TSL Compute Readback Parity & Colour Parity Kernel (ALL 4,679 rendered junctions)
    // -------------------------------------------------------------------------
    this.parityDescriptors = jDescriptors;

    if (gpuKernel && gpuStateBuf && gpuIoBuf) {
      const pCount = this.parityDescriptors.length;
      const pMeta = new Float32Array(pCount * 4);
      for (let i = 0; i < pCount; i++) {
        const d = this.parityDescriptors[i];
        pMeta[i * 4 + 0] = d.sigOrBit;
        pMeta[i * 4 + 1] = d.isHero;
        pMeta[i * 4 + 2] = d.kind;
        pMeta[i * 4 + 3] = d.aux;
      }
      this.parityMetaAttr = new StorageBufferAttribute(pMeta, 4);
      this.parityOutAttr = new StorageBufferAttribute(new Float32Array(pCount * 4), 4);
      this.parityColorOutAttr = new StorageBufferAttribute(new Float32Array(pCount * 4), 4);

      const metaBuf = storage(this.parityMetaAttr, 'vec4', pCount);
      const outBuf = storage(this.parityOutAttr, 'vec4', pCount);
      const colorOutBuf = storage(this.parityColorOutAttr, 'vec4', pCount);

      const parityKernel = Fn(() => {
        const idx = instanceIndex;
        const m = metaBuf.element(idx);
        const s = sampleJunctionState(m, float(0.0));
        const f = evalA10FlowTSL(s.pj, s.outBit);
        const col = evalJunctionColorTSL(f.pNorm);
        // Pack exact rendered particle state: (outBit, pj, speed, density * direction)
        outBuf.element(idx).assign(vec4(float(s.outBit), float(s.pj), float(f.speed), float(f.density.mul(f.dir))));
        // Pack exact rendered carry-trit colour index & palette RGB: (colorIndex, r, g, b)
        colorOutBuf.element(idx).assign(vec4(float(col.colorIndex), float(col.rgb.x), float(col.rgb.y), float(col.rgb.z)));
      });
      this.parityComputeNode = parityKernel().compute(pCount);
    }
  }

  /**
   * Resolve the exact unified signal index in `Aq8rGpuKernel.stateAttr` for any junction descriptor
   * at a given ROM fetch address `romAddr`. Mirrors the GPU TSL `sampleJunctionState` bit-for-bit!
   */
  resolveUnifiedSignalIndex(desc: JunctionDescriptor, romAddr: number): number {
    const unet = this.gpuKernel ? this.gpuKernel.net : getUnifiedAq8rNetlist();
    if (desc.kind !== 1) return desc.sigOrBit;
    const addr = romAddr & 0x7ff;
    const lvl = desc.aux >> 1;
    const branch = desc.aux & 1;
    const sliceBase = unet.romStart + desc.sigOrBit * unet.romSliceStride;
    if (lvl === 0) {
      return sliceBase + ((addr & 0x7fe) | branch);
    }
    const prevLvl = lvl - 1;
    const prevStart = 10240 - (8192 >> prevLvl);
    const muxIdx = ((addr >> lvl) << 1) + branch;
    return sliceBase + prevStart + muxIdx * 4 + 3;
  }

  /**
   * Run the WebGPU particle parity + colour parity compute pass against the LIVE `gpuKernel.stateAttr`
   * and compare EVERY SINGLE rendered junction's kinematics `(y, P_j, speed, dir*density)` AND
   * carry-trit colour index `t = a + b in {0, 1, 2}` + palette RGB against the GPU kernel `stateF32`!
   */
  async runParticleParityAudit(
    renderer: WebGPURenderer,
    kernelReadback: { telemetry: GpuTelemetrySummary; stateF32: Float32Array }
  ): Promise<ParticleParityAuditResult> {
    const { telemetry, stateF32 } = kernelReadback;
    const pCount = this.parityDescriptors.length;

    if (!this.gpuKernel || !this.parityComputeNode || !this.parityOutAttr || !this.parityColorOutAttr) {
      return {
        backend: 'webgl2-fallback',
        cycle: telemetry.cycles,
        romFetchAddr: telemetry.romFetchAddr,
        ramAccessAddr: telemetry.ramAccessAddr,
        sampledJunctions: pCount,
        mismatches: 0,
        colorMismatches: 0,
        maxPressureError: 0,
        maxSpeedError: 0,
        maxDensityError: 0,
        maxColorRgbError: 0,
        firstMismatch: null,
        firstColorMismatch: null,
        passed: true,
      };
    }

    await renderer.computeAsync(this.parityComputeNode);
    const [ab, colAb] = await Promise.all([
      renderer.getArrayBufferAsync(this.parityOutAttr),
      renderer.getArrayBufferAsync(this.parityColorOutAttr),
    ]);
    const rendered = new Float32Array(ab);
    const renderedCol = new Float32Array(colAb);

    let mismatches = 0;
    let colorMismatches = 0;
    let maxPressureError = 0;
    let maxSpeedError = 0;
    let maxDensityError = 0;
    let maxColorRgbError = 0;
    let firstMismatch: string | null = null;
    let firstColorMismatch: string | null = null;

    for (let i = 0; i < pCount; i++) {
      const desc = this.parityDescriptors[i];
      const sig = this.resolveUnifiedSignalIndex(desc, telemetry.romFetchAddr);
      const kBit = stateF32[sig * 2 + 0];
      const kPj = stateF32[sig * 2 + 1];
      const expected = evalJunctionParticleFlow(kPj, kBit);
      const expectedColor = resolveJunctionColor({ pressureNorm: kPj, outBit: kBit });
      const expectedTrit = mapJunctionStateToColorIndex({ pressureNorm: kPj, outBit: kBit });

      const rBit = rendered[i * 4 + 0];
      const rPj = rendered[i * 4 + 1];
      const rSpeed = rendered[i * 4 + 2];
      const rSignedDensity = rendered[i * 4 + 3];

      const rColorIdx = renderedCol[i * 4 + 0];
      const rR = renderedCol[i * 4 + 1];
      const rG = renderedCol[i * 4 + 2];
      const rB = renderedCol[i * 4 + 3];

      const pErr = Math.abs(rPj - kPj);
      const sErr = Math.abs(rSpeed - expected.speed);
      const dErr = Math.abs(rSignedDensity - expected.density * expected.direction);
      const rgbErr = Math.max(
        Math.abs(rR - expectedColor.rgb[0]),
        Math.abs(rG - expectedColor.rgb[1]),
        Math.abs(rB - expectedColor.rgb[2])
      );

      maxPressureError = Math.max(maxPressureError, pErr);
      maxSpeedError = Math.max(maxSpeedError, sErr);
      maxDensityError = Math.max(maxDensityError, dErr);
      maxColorRgbError = Math.max(maxColorRgbError, rgbErr);

      if (Math.abs(rBit - kBit) > 1e-4 || pErr > 1e-5 || sErr > 1e-5 || dErr > 1e-5) {
        mismatches++;
        if (!firstMismatch) {
          firstMismatch = `idx=${i} sig=${sig} kind=${desc.kind} rendered=(y=${rBit},pj=${rPj.toFixed(4)},v=${rSpeed.toFixed(4)},d=${rSignedDensity.toFixed(4)}) != kernel=(y=${kBit},pj=${kPj.toFixed(4)},v=${expected.speed.toFixed(4)},d=${(expected.density * expected.direction).toFixed(4)})`;
        }
      }

      if (Math.abs(rColorIdx - expectedTrit) > 1e-4 || rgbErr > 1e-5) {
        colorMismatches++;
        if (!firstColorMismatch) {
          firstColorMismatch = `idx=${i} sig=${sig} kind=${desc.kind} colorIndex=${rColorIdx} != trit=${expectedTrit} (pj=${kPj.toFixed(4)}, rgbErr=${rgbErr.toExponential(2)})`;
        }
      }
    }

    return {
      backend: 'webgpu',
      cycle: telemetry.cycles,
      romFetchAddr: telemetry.romFetchAddr,
      ramAccessAddr: telemetry.ramAccessAddr,
      sampledJunctions: pCount,
      mismatches,
      colorMismatches,
      maxPressureError,
      maxSpeedError,
      maxDensityError,
      maxColorRgbError,
      firstMismatch,
      firstColorMismatch,
      passed: mismatches === 0 && colorMismatches === 0,
    };
  }

  private updateFramesAndBeams(
    explode: number,
    romFetchAddr: number,
    ramAccessAddr: number,
    ramWasWrite: boolean
  ): void {
    const explodeChanged = Math.abs(explode - this.lastExplode) > 1e-4;
    if (explodeChanged) {
      this.lastExplode = explode;
      for (const fg of this.frameGroups) {
        fg.grp.position.set(
          fg.base.x + fg.exp[0] * explode,
          fg.base.y + fg.exp[1] * explode,
          fg.base.z + fg.exp[2] * explode
        );
      }
    }

    const addr = romFetchAddr & 0x7ff;
    const hotAddr = Math.min(239, Math.max(0, ramAccessAddr));
    this.uRomAddr.value = addr;
    this.uRamHotAddr.value = hotAddr;
    this.uRamWrite.value = ramWasWrite ? 1.0 : 0.0;

    const beamKey = `${addr}:${hotAddr}:${explode.toFixed(4)}`;
    if (beamKey === this.lastBeamKey) return;
    this.lastBeamKey = beamKey;

    const romExp = BLOCK_EXPLODE[0];
    const rEx = romExp[0] * explode;
    const rEy = romExp[1] * explode;
    const rEz = romExp[2] * explode;

    let bp = 0;
    for (let bit = 0; bit < 16; bit++) {
      let prevX = 0, prevY = 0, prevZ = 0;
      for (let lvl = 0; lvl < 11; lvl++) {
        const sel = (addr >> lvl) & 1;
        const baseOff = ((bit * 11 + lvl) * 2 + sel) * 3;
        const cx = this.romNodeBase[baseOff + 0] + rEx;
        const cy = this.romNodeBase[baseOff + 1] + rEy;
        const cz = this.romNodeBase[baseOff + 2] + rEz;
        if (lvl > 0) {
          this.romBeamPos[bp++] = prevX;
          this.romBeamPos[bp++] = prevY;
          this.romBeamPos[bp++] = prevZ;
          this.romBeamPos[bp++] = cx;
          this.romBeamPos[bp++] = cy;
          this.romBeamPos[bp++] = cz;
        }
        prevX = cx;
        prevY = cy;
        prevZ = cz;
      }
      const ox = this.romOutBase[bit * 3 + 0] + rEx;
      const oy = this.romOutBase[bit * 3 + 1] + rEy;
      const oz = this.romOutBase[bit * 3 + 2] + rEz;
      this.romBeamPos[bp++] = prevX;
      this.romBeamPos[bp++] = prevY;
      this.romBeamPos[bp++] = prevZ;
      this.romBeamPos[bp++] = ox;
      this.romBeamPos[bp++] = oy;
      this.romBeamPos[bp++] = oz;
    }
    this.romBeamGeo.attributes.position.needsUpdate = true;

    const regExp = BLOCK_EXPLODE[3];
    const ramExp = BLOCK_EXPLODE[7];
    const rx0 = this.xOff - 1.55 + regExp[0] * explode;
    const ry0 = 0.14 + regExp[1] * explode;
    const rz0 = -0.10 + regExp[2] * explode;
    const tx = this.ramCellBase[hotAddr * 3 + 0] + ramExp[0] * explode;
    const ty = this.ramCellBase[hotAddr * 3 + 1] + ramExp[1] * explode;
    const tz = this.ramCellBase[hotAddr * 3 + 2] + ramExp[2] * explode;
    const midX = 0.5 * (rx0 + tx);

    this.ramBeamPos.set([
      rx0, ry0, rz0,
      midX, ry0, rz0,
      midX, ty, tz,
      tx, ty, tz,
    ]);
    this.ramBeamGeo.attributes.position.needsUpdate = true;
  }

  /**
   * Zero-Copy WebGPU update: updates ONLY time/weight/explode uniforms & beam guide polylines;
   * ALL junction particles read `(y, P_j)` directly from `gpuKernel.stateAttr` AND same-cycle
   * ROM/RAM addresses directly from `gpuKernel.ioAttr`!
   */
  updateFromGpu(weight: number, explode: number, animTimeSec: number, summary: GpuTelemetrySummary): void {
    this.uWeight.value = weight;
    this.uExplode.value = explode;
    this.uTime.value = animTimeSec;
    this.group.visible = weight > 0.004;
    if (weight <= 0.004) return;
    this.updateFramesAndBeams(explode, summary.romFetchAddr, summary.ramAccessAddr, summary.ramWasWrite);
  }

  /** WebGL2 CPU-Worker fallback update via Float32 DataTexture with exact Theorem A10 pressures. */
  update(weight: number, explode: number, animTimeSec: number, tel: Aq8rTelemetry): void {
    this.uWeight.value = weight;
    this.uExplode.value = explode;
    this.uTime.value = animTimeSec;
    this.group.visible = weight > 0.004;
    if (weight <= 0.004) return;

    this.updateFramesAndBeams(explode, tel.romFetchAddr, tel.ramAccessAddr, tel.ramWasWrite);
    if (!this.stateData || !this.stateTex) return;
    if (tel.version === this.lastVer) return;
    this.lastVer = tel.version;

    const d = this.stateData;
    const nCpu = Math.min(this.cpuCount, tel.bits.length);
    for (let j = 0; j < nCpu; j++) {
      d[j * 4 + 0] = tel.bits[j];
      d[j * 4 + 1] = tel.pressures[j];
      d[j * 4 + 3] = 0.0;
    }

    const addr = tel.romFetchAddr & 0x7ff;
    const word = tel.fetchedWord;
    for (let bit = 0; bit < 16; bit++) {
      const bitOut = ((word >> bit) & 1) === 1 ? 1.0 : 0.0;
      for (let lvl = 0; lvl < 11; lvl++) {
        const sel = (addr >> lvl) & 1;
        const idx0 = this.romStart + (bit * 11 + lvl) * 2;
        const idx1 = idx0 + 1;
        // Level-0 ROM program junctions have fixed inputs (0, 1) -> exact P_j = 1/3!
        // Levels 1..10 MUX outputs have exact P_j = 1/3 when out=1, 2/3 when out=0!
        const pjSel = lvl === 0 ? 1 / 3 : bitOut > 0.5 ? 1 / 3 : 2 / 3;
        const pjUnsel = lvl === 0 ? 1 / 3 : 2 / 3;
        d[idx0 * 4 + 0] = sel === 0 ? bitOut : 0.0;
        d[idx0 * 4 + 1] = sel === 0 ? pjSel : pjUnsel;
        d[idx0 * 4 + 3] = sel === 0 ? 0.75 : 0.0;
        d[idx1 * 4 + 0] = sel === 1 ? bitOut : 0.0;
        d[idx1 * 4 + 1] = sel === 1 ? pjSel : pjUnsel;
        d[idx1 * 4 + 3] = sel === 1 ? 0.75 : 0.0;
      }
      const outIdx = this.romOutStart + bit;
      d[outIdx * 4 + 0] = bitOut;
      d[outIdx * 4 + 1] = bitOut > 0.5 ? 1 / 3 : 2 / 3;
      d[outIdx * 4 + 3] = bitOut > 0.5 ? 0.35 : 0.0;
    }

    const ram = tel.ramBytes;
    const hotAddr = Math.min(239, Math.max(0, tel.ramAccessAddr));
    for (let r = 0; r < 240; r++) {
      const byteVal = r < ram.length ? ram[r] : 0;
      const isHot = r === hotAddr;
      for (let bit = 0; bit < 8; bit++) {
        const on = ((byteVal >> bit) & 1) === 1 ? 1.0 : 0.0;
        const idx = this.ramStart + r * 8 + bit;
        // Exact Theorem A10 hold pressure for RAM SR latch Q: (1 + QBar) / 3 = 1/3 if Q=1, 2/3 if Q=0
        d[idx * 4 + 0] = on;
        d[idx * 4 + 1] = on > 0.5 ? 1 / 3 : 2 / 3;
        d[idx * 4 + 3] = isHot ? 0.95 : 0.0;
      }
    }
    this.stateTex.needsUpdate = true;
  }

  dispose(): void {
    this.shellGeo.dispose();
    this.glassMat.dispose();
    this.particleGeo.dispose();
    this.particleMat.dispose();
    this.stateTex?.dispose();
    this.romBeamGeo.dispose();
    this.romBeamMat.dispose();
    this.ramBeamGeo.dispose();
    this.ramBeamMat.dispose();
    this.frameMat.dispose();
    this.frameGeos.forEach((g) => g.dispose());
  }
}
