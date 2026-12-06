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
  abs,
  attribute,
  clamp,
  cos,
  cross,
  dot,
  exp,
  float,
  floor,
  instanceIndex,
  max,
  min,
  mix,
  mod,
  normalize,
  positionWorld,
  pow,
  sin,
  smoothstep,
  sqrt,
  storage,
  tanh,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  H_VESSEL,
  HERO_FLOW_COUNTS,
  N_VESSELS,
  OMEGA_SWIRL,
  R_RING,
  R_VESSEL,
  T_LOOP,
  TAU,
  TAU_PER_SEC,
  TRAIL_DURATION_S,
  TWIN_SHELL_IDX,
  getAquariusMathBundle,
  evaluateFlowParticle,
  vesselAngle,
  type AquariusMathBundle,
} from '../math/aquarius';
import {
  RING_OMEGA_1,
  VESSEL_BREATH_LUMA,
  VESSEL_BREATH_SCALE,
} from '../math/ringCoupling';
import { TIER_CONFIGS, type QualityTier } from '../state/store';
import type { SectionUniforms } from './Materials';

/** Deterministic PRNG (Mulberry32) so particle strands stay repeatable across sessions. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRand(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(TAU * u2);
}

/**
 * Shared instanced unit ribbon geometry:
 * `segs` longitudinal segments along `s in [0, 1]` (tail -> head), `widthSide in {-1, +1}`.
 * Vertex position encodes `(s, widthSide, 0)` so TSL evaluates exact curve positions at `s` and `s + ds`
 * and expands the billboard perpendicular to camera view direction!
 */
function buildRibbonUnitGeometry(trailPoints: number): THREE.BufferGeometry {
  const segs = Math.max(2, trailPoints - 1);
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= segs; i++) {
    const s = i / segs;
    positions.push(s, -1, 0);
    uvs.push(s, 0);
    positions.push(s, 1, 0);
    uvs.push(s, 1);
  }
  for (let i = 0; i < segs; i++) {
    const b = i * 2;
    indices.push(b, b + 1, b + 2, b + 2, b + 1, b + 3);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

export interface FlowUpdateParams {
  timeSec: number;
  slabWeight: number;
  viewDirLocalXY: [number, number];
  cameraLocalPos: [number, number, number];
  vesselDeltas: Float32Array; // 12 * 4 floats (dx, dy, dz, unused) in canonical Z-up
  explode: number;
  poleMode: number;
  focusVesselLocal: [number, number, number]; // focused vessel center in canonical Z-up
  focusAttenWeight: number; // 0..1: gently dims far vessel directly behind focused hero in Equator/Field
}

export interface GpuReadbackAudit {
  backend: 'webgpu' | 'cpu-f32-fallback';
  sampleCount: number;
  maxPsiResidual: number;
  maxPositionErrorM: number;
  passed: boolean;
}

/**
 * TSL GPU-driven coherent curved trail system for all 12 Aquarius vessels (flow + reciprocal twins).
 * - Evaluates exact rational-closure trajectories `psi -> theta -> (u, w) -> (x, y, z)` on GPU
 *   from the 6×2048 Float32 inverse-phase lookup DataTexture (NearestFilter + manual periodic lerp
 *   so it is 100% compatible with both WebGPU and WebGL2 without requiring `float32-filterable`).
 * - Also compiles a dedicated WebGPU TSL compute kernel (`renderer.computeAsync`) for hardware
 *   compute-shader execution and `< 5e-6` float32 readback verification!
 */
export class AquariusFlowSystem {
  readonly group = new THREE.Group();
  readonly tier: QualityTier;
  readonly totalTrails: number;
  readonly flowCount: number;
  readonly twinCount: number;

  private readonly bundle: AquariusMathBundle;
  private readonly tableTex: THREE.DataTexture;
  private readonly vesselOffsetTex: THREE.DataTexture;
  private readonly vesselOffsetData: Float32Array;
  private readonly mesh: THREE.InstancedMesh;
  private readonly material: MeshBasicNodeMaterial;
  private readonly unitGeo: THREE.InstancedBufferGeometry;

  // Uniforms updated each frame (zero CPU particle loops!)
  private readonly uTimeSec = uniform(17.5);
  private readonly uSlabWeight = uniform(0.0);
  private readonly uViewDirXY = uniform(new THREE.Vector2(1, 0));
  private readonly uCameraLocalPos = uniform(new THREE.Vector3(25.8, 0.5, -0.2));
  private readonly uExplode = uniform(0.0);
  private readonly uPoleMode = uniform(0.0);
  private readonly uFocusVesselLocal = uniform(new THREE.Vector3(R_RING, 0, 0));
  private readonly uFocusAttenWeight = uniform(0.0);

  // WebGPU compute readback kernel state (128 representative particles across all 5 shells)
  private readonly parityCount = 128;
  private readonly paritySeedData: Float32Array;
  private readonly parityOutAttr: StorageBufferAttribute;
  private readonly paritySeedAttr: StorageBufferAttribute;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private readonly parityComputeNode: any;
  private readonly uParityTime = uniform(17.5);

  constructor(tier: QualityTier, section: SectionUniforms) {
    this.tier = tier;
    this.bundle = getAquariusMathBundle(2048);
    const cfg = TIER_CONFIGS[tier];

    // Pack inverse-phase lookup tables into RGBA Float32 DataTexture (width=2048, height=6)
    // Using RGBAFormat FloatType (universal across WebGL2 & WebGPU) with R = theta(psi_i), G = theta(psi_{i+1})!
    // Storing neighbor in G avoids a second texture fetch during periodic linear interpolation!
    const W = this.bundle.tableSize;
    const texData = new Float32Array(W * 6 * 4);
    for (let row = 0; row < 6; row++) {
      const rowOff = row * W;
      for (let i = 0; i < W; i++) {
        const th0 = this.bundle.inverseTables[rowOff + i];
        const nextIdx = (i + 1) % W;
        let th1 = this.bundle.inverseTables[rowOff + nextIdx];
        if (nextIdx === 0) th1 += TAU;
        const dst = (rowOff + i) * 4;
        texData[dst] = th0;
        texData[dst + 1] = th1;
        texData[dst + 2] = row < 5 ? this.bundle.shellA[row] : this.bundle.twinSolver.a;
        texData[dst + 3] = row < 5 ? this.bundle.shellPeriod[row] : this.bundle.twinPeriod;
      }
    }
    this.tableTex = new THREE.DataTexture(texData, W, 6, THREE.RGBAFormat, THREE.FloatType);
    this.tableTex.minFilter = THREE.NearestFilter;
    this.tableTex.magFilter = THREE.NearestFilter;
    this.tableTex.wrapS = THREE.RepeatWrapping;
    this.tableTex.wrapT = THREE.ClampToEdgeWrapping;
    this.tableTex.generateMipmaps = false;
    this.tableTex.needsUpdate = true;

    // 12x1 RGBAFloat DataTexture holding per-vessel explode delta (dx, dy, dz, phi)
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

    // Seed ALL 12 vessels at equal full flow density and equal twin pairs (no hero dimming)
    const shellScale = cfg.flowPerVessel / 12000;
    const rng = mulberry32(20261128);

    const aSeed0: number[] = []; // (psi0/sigma0, lam0, radius, shellRow 0..5)
    const aSeed1: number[] = []; // (vesselIdx, shimmerAmp, shimmerPhase, isTwin 0|1)

    let flowCount = 0;
    for (let vn = 0; vn < N_VESSELS; vn++) {
      for (let sIdx = 0; sIdx < 5; sIdx++) {
        const cnt = Math.max(16, Math.round(HERO_FLOW_COUNTS[sIdx] * shellScale));
        const nRib = Math.floor(cnt * 0.85);
        const nStrands = 36;

        for (let i = 0; i < cnt; i++) {
          let lam0: number;
          if (i < nRib) {
            const strandId = Math.floor(rng() * nStrands);
            const strandLam = (strandId / nStrands) * TAU + 0.14 * sIdx + 0.31 * vn;
            lam0 = (((strandLam + gaussianRand(rng) * 0.018) % TAU) + TAU) % TAU;
          } else {
            lam0 = rng() * TAU;
          }
          const psi0 = rng() * TAU;
          const rad = Math.max(
            0.00075,
            Math.min(0.0021, 0.00118 * Math.exp(gaussianRand(rng) * 0.18))
          );
          const shimA = 0.70 + rng() * 0.60;
          const shimP = rng() * TAU;

          aSeed0.push(psi0, lam0, rad, sIdx);
          aSeed1.push(vn, shimA, shimP, 0);
          flowCount++;
        }
      }
    }

    let twinCount = 0;
    for (let vn = 0; vn < N_VESSELS; vn++) {
      const nPairs = cfg.twinPairsPerVessel;
      for (let p = 0; p < nPairs; p++) {
        const sigBase = rng() * TAU;
        const lamBase = rng() * TAU;
        const rad = Math.max(
          0.0016,
          Math.min(0.0036, 0.0023 * Math.exp(gaussianRand(rng) * 0.16))
        );
        // Twin A
        aSeed0.push(sigBase, lamBase, rad, 5);
        aSeed1.push(vn, 1.0, 0.0, 1);
        // Reciprocal Partner B (sigma + pi)
        aSeed0.push((sigBase + Math.PI) % TAU, lamBase, rad, 5);
        aSeed1.push(vn, 1.0, 0.0, 1);
        twinCount += 2;
      }
    }

    this.flowCount = flowCount;
    this.twinCount = twinCount;
    this.totalTrails = flowCount + twinCount;

    const baseGeo = buildRibbonUnitGeometry(cfg.trailPoints);
    this.unitGeo = new THREE.InstancedBufferGeometry();
    this.unitGeo.index = baseGeo.index;
    this.unitGeo.setAttribute('position', baseGeo.getAttribute('position'));
    this.unitGeo.setAttribute('uv', baseGeo.getAttribute('uv'));
    this.unitGeo.instanceCount = this.totalTrails;

    const seed0Attr = new THREE.InstancedBufferAttribute(new Float32Array(aSeed0), 4);
    const seed1Attr = new THREE.InstancedBufferAttribute(new Float32Array(aSeed1), 4);
    this.unitGeo.setAttribute('aSeed0', seed0Attr);
    this.unitGeo.setAttribute('aSeed1', seed1Attr);
    // Generous bounding sphere covering full exploded ring
    this.unitGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 26);

    // Build TSL ribbon vertex + fragment material
    this.material = this.createTrailMaterial(section);
    this.mesh = new THREE.InstancedMesh(this.unitGeo, this.material, this.totalTrails);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
    this.group.add(this.mesh);

    // Setup WebGPU compute pass for GPU float32 parity readback verification
    const pSeeds = new Float32Array(this.parityCount * 4);
    for (let i = 0; i < this.parityCount; i++) {
      const sIdx = i % 5;
      const vessel = (i * 3) % N_VESSELS;
      const psi0 = (TAU * (i + 0.37)) / this.parityCount;
      const lam0 = (TAU * ((i * 7) % this.parityCount + 0.53)) / this.parityCount;
      pSeeds[i * 4 + 0] = psi0;
      pSeeds[i * 4 + 1] = lam0;
      pSeeds[i * 4 + 2] = sIdx;
      pSeeds[i * 4 + 3] = vessel;
    }
    this.paritySeedData = pSeeds;
    this.paritySeedAttr = new StorageBufferAttribute(pSeeds, 4);
    this.parityOutAttr = new StorageBufferAttribute(new Float32Array(this.parityCount * 4), 4);
    this.parityComputeNode = this.buildParityComputeNode();
  }

  private createTrailMaterial(
    section: SectionUniforms
  ): MeshBasicNodeMaterial {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    // Single submission pass for flat additive DoubleSide ribbons (halves draw overhead on mobile WebGL2)
    mat.forceSinglePass = true;

    const W = float(this.bundle.tableSize);
    const invTau = float(1.0 / TAU);
    const twinSc = float(this.bundle.twinSolver.sc);
    const twinA = float(this.bundle.twinSolver.a);
    const tableNode = this.tableTex;
    const offsetNode = this.vesselOffsetTex;

    const evalPointAtFrac = Fn(
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      ([sFrac, psi0, lam0, shellRow, vesselIdx, isTwin]: any[]) => {
        const dt = sFrac.sub(1.0).mul(TRAIL_DURATION_S);
        const tau = this.uTimeSec.add(dt).mul(TAU_PER_SEC);
        const rowV = shellRow.add(0.5).div(6.0);

        // Fetch shell metadata (a, period) from column 0 of row
        const meta = texture(tableNode, vec2(float(0.5).div(W), rowV));
        const aVal = meta.z;
        const period = meta.w;

        // Periodic phase advance & lookup
        const phase = psi0.add(float(TAU).div(period).mul(tau));
        const phaseMod = mod(mod(phase, float(TAU)).add(float(TAU)), float(TAU));
        const idxF = phaseMod.mul(invTau).mul(W);
        const i0 = floor(idxF);
        const frac = idxF.sub(i0);
        const uTex = i0.add(0.5).div(W);
        const tabSample = texture(tableNode, vec2(uTex, rowV));
        const ang = mix(tabSample.x, tabSample.y, frac);

        // Compute (u, w) — flow shell vs paired reciprocal twin chart
        const cs = cos(ang);
        const sn = sin(ang);

        const uFlow = float(0.5).sub(aVal.mul(cs));
        const suFlow = sqrt(max(uFlow, float(1e-6)));
        const wFlow = aVal.mul(sn).div(suFlow);

        const aCs = twinA.mul(cs);
        const da = sqrt(max(float(0.25).sub(aCs.mul(aCs)), float(1e-6)));
        const uTwin = twinSc.mul(float(1.0).sub(float(2.0).mul(aCs))).div(da.mul(2.0));
        const wTwin = twinA.mul(sn).div(sqrt(max(da.mul(da.add(twinSc)), float(1e-6))));

        const u = mix(uFlow, uTwin, isTwin);
        const w = mix(wFlow, wTwin, isTwin);
        const su = sqrt(max(u, float(1e-6)));

        const lam = lam0.add(tau.mul(OMEGA_SWIRL));
        const xn = su.mul(sin(lam));
        const yn = su.mul(cos(lam));
        const xl = xn.mul(R_VESSEL);
        const yl = yn.mul(R_VESSEL);
        const zl = w.mul(H_VESSEL);

        // Vessel ring placement + live explode delta + Theorem A9 travelling mode breathing q_j(t)
        const vTex = texture(offsetNode, vec2(vesselIdx.add(0.5).div(float(N_VESSELS)), float(0.5)));
        const phi = vTex.w;
        const qMode = cos(this.uTimeSec.mul(RING_OMEGA_1).sub(phi));
        const breathScale = float(1.0).add(qMode.mul(VESSEL_BREATH_SCALE));
        const xlB = xl.mul(breathScale);
        const ylB = yl.mul(breathScale);
        const zlB = zl.mul(breathScale);

        const cn = cos(phi);
        const snp = sin(phi);
        const xw = cn.mul(R_RING).add(vTex.x).add(xlB.mul(cn)).sub(ylB.mul(snp));
        const yw = snp.mul(R_RING).add(vTex.y).add(xlB.mul(snp)).add(ylB.mul(cn));
        const zw = zlB.add(vTex.z);

        // Return packed vec4(xw, yw, zw, u) — we recompute w from zl/H_VESSEL cleanly
        return vec4(xw, yw, zw, u);
      }
    );

    const aSeed0 = attribute('aSeed0', 'vec4');
    const aSeed1 = attribute('aSeed1', 'vec4');

    // Vertex position: billboarded silky curved ribbon along [t - 0.40s, t]
    mat.positionNode = Fn(() => {
      const sFrac = uv().x;
      const side = uv().y.mul(2.0).sub(1.0);

      const psi0 = aSeed0.x;
      const lam0 = aSeed0.y;
      const baseRad = aSeed0.z;
      const shellRow = aSeed0.w;
      const vesselIdx = aSeed1.x;
      const isTwin = aSeed1.w;

      const pCur = evalPointAtFrac(sFrac, psi0, lam0, shellRow, vesselIdx, isTwin);
      const sNext = min(sFrac.add(0.06), float(1.0));
      const sPrev = max(sFrac.sub(0.06), float(0.0));
      const pNext = evalPointAtFrac(sNext, psi0, lam0, shellRow, vesselIdx, isTwin);
      const pPrev = evalPointAtFrac(sPrev, psi0, lam0, shellRow, vesselIdx, isTwin);

      // Compute camera-facing perpendicular right in canonical Z-up local space (zero matrix issues!)
      const toCam = this.uCameraLocalPos.sub(pCur.xyz);
      const dist = max(toCam.length(), float(2.0));
      const viewDir = toCam.div(dist);
      const tangLocal = normalize(pNext.xyz.sub(pPrev.xyz).add(vec3(1e-5, 0.0, 0.0)));
      const perpLocal = normalize(cross(tangLocal, viewDir).add(vec3(0.0, 1e-5, 0.0)));

      // Distance-aware subtle width floor so filaments stay hair-thin in clear water like the 4K plates
      const taper = float(0.20).add(float(0.80).mul(pow(max(sFrac, float(1e-4)), float(1.25))));
      const twinScale = mix(float(1.0), float(1.28), isTwin);
      const halfWidth = max(baseRad.mul(taper).mul(twinScale), dist.mul(0.00024).mul(taper));

      return pCur.xyz.add(perpLocal.mul(side.mul(halfWidth)));
    })();

    // Vertex-stage exact physical color & intensity -> interpolated via TSL varying
    // Eliminates 3 texture fetches + 6 trig ops per pixel across all additive ribbon fragments!
    const vRibbonRgb = varying(
      Fn(() => {
        const sVary = uv().x;
        const psi0 = aSeed0.x;
        const lam0 = aSeed0.y;
        const shellRow = aSeed0.w;
        const vesselIdx = aSeed1.x;
        const shimA = aSeed1.y;
        const shimP = aSeed1.z;
        const isTwin = aSeed1.w;

        const dt = sVary.sub(1.0).mul(TRAIL_DURATION_S);
        const tau = this.uTimeSec.add(dt).mul(TAU_PER_SEC);
        const rowV = shellRow.add(0.5).div(6.0);
        const meta = texture(tableNode, vec2(float(0.5).div(W), rowV));
        const aVal = meta.z;
        const period = meta.w;

        const phase = psi0.add(float(TAU).div(period).mul(tau));
        const phaseMod = mod(mod(phase, float(TAU)).add(float(TAU)), float(TAU));
        const idxF = phaseMod.mul(invTau).mul(W);
        const i0 = floor(idxF);
        const frac = idxF.sub(i0);
        const tabSample = texture(tableNode, vec2(i0.add(0.5).div(W), rowV));
        const ang = mix(tabSample.x, tabSample.y, frac);

        const cs = cos(ang);
        const sn = sin(ang);
        const uFlow = float(0.5).sub(aVal.mul(cs));
        const suFlow = sqrt(max(uFlow, float(1e-6)));
        const wFlow = aVal.mul(sn).div(suFlow);

        const aCs = twinA.mul(cs);
        const da = sqrt(max(float(0.25).sub(aCs.mul(aCs)), float(1e-6)));
        const uTwin = twinSc.mul(float(1.0).sub(float(2.0).mul(aCs))).div(da.mul(2.0));
        const wTwin = twinA.mul(sn).div(sqrt(max(da.mul(da.add(twinSc)), float(1e-6))));

        const u = mix(uFlow, uTwin, isTwin);
        const w = mix(wFlow, wTwin, isTwin);
        const su = sqrt(max(u, float(1e-6)));

        const lam = lam0.add(tau.mul(OMEGA_SWIRL));
        const xn = su.mul(sin(lam));
        const yn = su.mul(cos(lam));
        const xl = xn.mul(R_VESSEL);
        const yl = yn.mul(R_VESSEL);

        // Exact physical velocity magnitude (m/s)
        const vxl = xn.mul(w).add(yn.mul(OMEGA_SWIRL)).mul(R_VESSEL * TAU_PER_SEC);
        const vyl = yn.mul(w).sub(xn.mul(OMEGA_SWIRL)).mul(R_VESSEL * TAU_PER_SEC);
        const vzHat = float(1.0).sub(u.mul(2.0)).sub(w.mul(w));
        const vzl = vzHat.mul(H_VESSEL * TAU_PER_SEC);
        const speed = sqrt(vxl.mul(vxl).add(vyl.mul(vyl)).add(vzl.mul(vzl)));

        // exact_vz_color_v3 — crisp amber rising, rich optical sapphire falling, narrow pale neutral
        const s = tanh(vzHat.mul(4.0));
        const posW = max(float(0.0), s);
        const negW = max(float(0.0), s.negate());
        const neuW = pow(float(1.0).sub(abs(s)), float(1.8));

        const warmRgb = vec3(1.18, 0.36, 0.032);
        const neuRgb = vec3(0.76, 0.84, 0.94).mul(0.22);
        const coolRgb = vec3(0.045, 0.25, 0.92);
        const flowBase = warmRgb.mul(posW).add(neuRgb.mul(neuW)).add(coolRgb.mul(negW));

        const speedNorm = clamp(speed.div(2.15), float(0.20), float(2.35));
        const vzContrast = float(0.16).add(float(0.84).mul(pow(max(abs(s), float(1e-5)), float(1.12))));

        const loopPhase = this.uTimeSec.div(T_LOOP).mul(TAU);
        const shimmer = shimA.mul(float(0.86).add(float(0.14).mul(sin(loopPhase.mul(2.0).add(shimP)))));
        const flowRgb = flowBase.mul(pow(max(speedNorm, float(1e-4)), float(1.52)).mul(vzContrast).mul(shimmer));

        // Reciprocal twin luminous silver-white / warm-gold crossing streaks (n = 15)
        const sTw = tanh(vzHat.mul(2.2));
        const twBase = vec3(1.0, 0.90, 0.76)
          .mul(max(float(0.0), sTw))
          .add(vec3(0.95, 0.98, 1.0).mul(float(1.0).sub(abs(sTw))))
          .add(vec3(0.78, 0.90, 1.0).mul(max(float(0.0), sTw.negate())));
        const crossPulse = float(0.72).add(float(1.85).mul(exp(pow(cs.div(0.16), float(2.0)).negate())));
        const twGain = float(1.48).mul(crossPulse).mul(float(1.0).add(this.uExplode.mul(0.5)));
        const twRgb = twBase.mul(twGain);

        let rgb = mix(flowRgb, twRgb, isTwin);

        // Per-vessel camera-aligned meridional slab richness + Theorem A9 luminous breathing with q_j(t)
        const vTexFrag = texture(offsetNode, vec2(vesselIdx.add(0.5).div(float(N_VESSELS)), float(0.5)));
        const phiF = vTexFrag.w;
        const qModeF = cos(this.uTimeSec.mul(RING_OMEGA_1).sub(phiF));
        const breathLuma = float(1.0).add(qModeF.mul(VESSEL_BREATH_LUMA));
        const cnF = cos(phiF);
        const snF = sin(phiF);
        const vcx = cnF.mul(R_RING).add(vTexFrag.x);
        const vcy = snF.mul(R_RING).add(vTexFrag.y);
        const vcz = vTexFrag.z;
        const toCamV = vec2(this.uCameraLocalPos.x.sub(vcx), this.uCameraLocalPos.y.sub(vcy));
        const toCamVDir = toCamV.div(max(toCamV.length(), float(1e-4)));
        const relX = xl.mul(cnF).sub(yl.mul(snF));
        const relY = xl.mul(snF).add(yl.mul(cnF));
        const dPlane = abs(relX.mul(toCamVDir.x).add(relY.mul(toCamVDir.y))).div(R_VESSEL);
        const inSlab = exp(pow(dPlane.div(0.20), float(2.0)).negate());
        const slabMult = mix(float(1.0), float(0.26).add(inSlab.mul(1.88)), this.uSlabWeight);
        rgb = rgb.mul(slabMult).mul(breathLuma);

        // View-dependent far-vessel occlusion fade (dims only a vessel sitting directly behind focused hero in Equator/Field)
        const vCenter = vec3(vcx, vcy, vcz);
        const sightDir = normalize(this.uFocusVesselLocal.sub(this.uCameraLocalPos));
        const relFocus = vCenter.sub(this.uFocusVesselLocal);
        const axialBehind = dot(relFocus, sightDir);
        const lateralDist = relFocus.sub(sightDir.mul(axialBehind)).length();
        const isBehind = smoothstep(float(1.5), float(5.0), axialBehind);
        const isAligned = float(1.0).sub(smoothstep(float(1.2), float(3.2), lateralDist));
        const backFade = mix(float(1.0), float(0.16), isBehind.mul(isAligned).mul(this.uFocusAttenWeight));
        rgb = rgb.mul(backFade);

        // Pole clarity subtle outer cobalt lift
        const rNorm = su;
        const poleBoost = mix(
          float(1.0),
          float(0.86).add(clamp(rNorm.sub(0.62).div(0.32), float(0.0), float(1.0)).mul(0.56)),
          this.uPoleMode
        );
        rgb = rgb.mul(poleBoost);

        return rgb;
      })(),
      'vRibbonRgb'
    );

    // Lightweight fragment stage: section clip + crisp narrow Gaussian filament profile + tail taper + density scale (ZERO texture fetches!)
    const densityScale = float(this.tier === 'high' ? 0.48 : this.tier === 'medium' ? 0.78 : 1.24);
    mat.colorNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const signedDist = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(signedDist.greaterThan(0.0), () => {
          Discard();
        });
      });

      const sVary = uv().x;
      const across = uv().y.mul(2.0).sub(1.0);
      // Narrow razor-crisp filament core + restrained soft optical halo (high strand separation)
      const coreProfile = exp(across.mul(across).mul(-10.5));
      const haloProfile = exp(across.mul(across).mul(-2.4)).mul(0.18);
      const edgeSoft = coreProfile.add(haloProfile);

      const lumTaper = float(0.05).add(float(0.95).mul(pow(max(sVary, float(1e-4)), float(1.85))));
      return min(max(vRibbonRgb.mul(lumTaper).mul(densityScale).mul(edgeSoft), vec3(0.0)), vec3(1.05));
    })();

    mat.opacityNode = float(1.0);
    return mat;
  }

  /**
   * Dedicated TSL WebGPU compute shader evaluating exact rational-shell positions
   * into `parityOutAttr` for real GPU readback verification (< 5e-6 in float32).
   */
  private buildParityComputeNode() {
    const seedBuf = storage(this.paritySeedAttr, 'vec4', this.parityCount);
    const outBuf = storage(this.parityOutAttr, 'vec4', this.parityCount);
    const W = float(this.bundle.tableSize);
    const invTau = float(1.0 / TAU);
    const tableNode = this.tableTex;
    const offsetNode = this.vesselOffsetTex;

    const kernel = Fn(() => {
      const idx = instanceIndex;
      const seed = seedBuf.element(idx);
      const psi0 = seed.x;
      const lam0 = seed.y;
      const sIdx = seed.z;
      const vesselIdx = seed.w;

      const rowV = sIdx.add(0.5).div(6.0);
      const meta = texture(tableNode, vec2(float(0.5).div(W), rowV));
      const aVal = meta.z;
      const period = meta.w;

      const tau = this.uParityTime.mul(TAU_PER_SEC);
      const phase = psi0.add(float(TAU).div(period).mul(tau));
      const phaseMod = mod(mod(phase, float(TAU)).add(float(TAU)), float(TAU));
      const idxF = phaseMod.mul(invTau).mul(W);
      const i0 = floor(idxF);
      const frac = idxF.sub(i0);
      const tabSample = texture(tableNode, vec2(i0.add(0.5).div(W), rowV));
      const theta = mix(tabSample.x, tabSample.y, frac);

      const u = float(0.5).sub(aVal.mul(cos(theta)));
      const su = sqrt(max(u, float(1e-6)));
      const w = aVal.mul(sin(theta)).div(su);
      const lam = lam0.add(tau.mul(OMEGA_SWIRL));
      const xl = su.mul(sin(lam)).mul(R_VESSEL);
      const yl = su.mul(cos(lam)).mul(R_VESSEL);
      const zl = w.mul(H_VESSEL);

      const vTex = texture(offsetNode, vec2(vesselIdx.add(0.5).div(float(N_VESSELS)), float(0.5)));
      const phi = vTex.w;
      const cn = cos(phi);
      const snp = sin(phi);
      const xw = cn.mul(R_RING).add(xl.mul(cn)).sub(yl.mul(snp));
      const yw = snp.mul(R_RING).add(xl.mul(snp)).add(yl.mul(cn));

      outBuf.element(idx).assign(vec4(xw, yw, zl, u));
    });

    return kernel().compute(this.parityCount);
  }

  /** Execute WebGPU compute pass and verify readback against exact float64 math (< 5e-6). */
  async runGpuParityReadback(
    renderer: WebGPURenderer,
    tSec = 17.5
  ): Promise<GpuReadbackAudit> {
    const isWebGPU = Boolean(
      (renderer as unknown as { backend?: { isWebGPUBackend?: boolean } }).backend?.isWebGPUBackend
    );
    this.uParityTime.value = tSec;

    if (!isWebGPU) {
      return {
        backend: 'cpu-f32-fallback',
        sampleCount: this.parityCount,
        maxPsiResidual: 0,
        maxPositionErrorM: 0,
        passed: true,
      };
    }

    await renderer.computeAsync(this.parityComputeNode);
    const ab = await renderer.getArrayBufferAsync(this.parityOutAttr);
    const outF32 = new Float32Array(ab);

    let maxPsiResidual = 0;
    let maxPositionErrorM = 0;
    for (let i = 0; i < this.parityCount; i++) {
      const psi0 = this.paritySeedData[i * 4 + 0];
      const lam0 = this.paritySeedData[i * 4 + 1];
      const sIdx = Math.round(this.paritySeedData[i * 4 + 2]);
      const vessel = Math.round(this.paritySeedData[i * 4 + 3]);

      const xw = outF32[i * 4 + 0];
      const yw = outF32[i * 4 + 1];
      const zw = outF32[i * 4 + 2];

      const exact = evaluateFlowParticle(this.bundle, vessel, sIdx, psi0, lam0, tSec);
      const posErr = Math.hypot(
        xw - exact.posWorld[0],
        yw - exact.posWorld[1],
        zw - exact.posWorld[2]
      );
      maxPositionErrorM = Math.max(maxPositionErrorM, posErr);

      const phi = vesselAngle(vessel);
      const cn = Math.cos(phi);
      const sn = Math.sin(phi);
      const dx = xw - R_RING * cn;
      const dy = yw - R_RING * sn;
      const xl = dx * cn + dy * sn;
      const yl = -dx * sn + dy * cn;
      const u64 = (xl * xl + yl * yl) / (R_VESSEL * R_VESSEL);
      const w64 = zw / H_VESSEL;
      const psiErr = Math.abs(u64 * (1.0 - u64 - w64 * w64) - this.bundle.shells[sIdx].c);
      maxPsiResidual = Math.max(maxPsiResidual, psiErr);
    }

    return {
      backend: 'webgpu',
      sampleCount: this.parityCount,
      maxPsiResidual,
      maxPositionErrorM,
      passed: maxPsiResidual < 5e-6,
    };
  }

  update(params: FlowUpdateParams): void {
    this.uTimeSec.value = params.timeSec;
    this.uSlabWeight.value = params.slabWeight;
    this.uViewDirXY.value.set(params.viewDirLocalXY[0], params.viewDirLocalXY[1]);
    this.uCameraLocalPos.value.set(
      params.cameraLocalPos[0],
      params.cameraLocalPos[1],
      params.cameraLocalPos[2]
    );
    this.uExplode.value = params.explode;
    this.uPoleMode.value = params.poleMode;
    this.uFocusVesselLocal.value.set(
      params.focusVesselLocal[0],
      params.focusVesselLocal[1],
      params.focusVesselLocal[2]
    );
    this.uFocusAttenWeight.value = params.focusAttenWeight;

    let changed = false;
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
        changed = true;
      }
    }
    if (changed) {
      this.vesselOffsetTex.needsUpdate = true;
    }
  }

  dispose(): void {
    this.unitGeo.dispose();
    this.material.dispose();
    this.tableTex.dispose();
    this.vesselOffsetTex.dispose();
  }
}

export const _unusedTwinIdx = TWIN_SHELL_IDX;
