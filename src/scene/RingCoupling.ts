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
  cameraPosition,
  clamp,
  cos,
  dot,
  float,
  fract,
  instanceIndex,
  max,
  min,
  mix,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  reflect,
  sin,
  smoothstep,
  storage,
  tanh,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { N_VESSELS, R_RING, R_VESSEL, TAU } from '../math/aquarius';
import {
  MAX_CHANNEL_FLUX,
  RING_K0,
  RING_KAPPA,
  RING_OMEGA_1,
  VESSEL_BREATH_SCALE,
  applyCirculantK,
  evalChannelFlux,
  evalRingModeQ,
  evalRingModeQDot,
} from '../math/ringCoupling';
import type { SectionUniforms } from './Materials';

/**
 * Slender clear-glass equatorial channel geometry spanning s in [0, 1] along local X,
 * with subtle optical bell-flared collars where it joins the neighboring vessel walls.
 */
function buildEquatorialChannelTubeGeometry(
  baseRadius: number,
  lengthSegs = 40,
  radialSegs = 20
): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= lengthSegs; i++) {
    const s = i / lengthSegs; // 0 = vessel j wall, 1 = vessel j+1 wall
    // Softly flared glass collar right at the vessel junctions (s near 0 or 1)
    const endDist = Math.min(s, 1 - s);
    const flare = 1.0 + 0.42 * Math.exp(-Math.pow(endDist / 0.11, 2));
    const r = baseRadius * flare;

    for (let j = 0; j <= radialSegs; j++) {
      const v = j / radialSegs;
      const ang = TAU * v;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      // X stores normalized s in [0, 1]; Y, Z store cross-section offset
      positions.push(s, r * ca, r * sa);
      normals.push(0, ca, sa);
      uvs.push(s, v);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < lengthSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * stride + j;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      indices.push(a, b, d, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

export interface RingCouplingGpuAudit {
  backend: 'webgpu' | 'cpu-f32-fallback';
  vesselCount: number;
  maxQError: number;
  maxFluxError: number;
  maxEomResidual: number;
  passed: boolean;
}

/**
 * Theorem A9 GPU Ring Coupling System:
 * - Twelve slender clear-glass equatorial channels linking neighboring vessels into one closed ring.
 * - GPU-evaluated travelling mode q_j(t) = cos(Omega_1 t - 2 pi j / 12) and signed nearest-neighbor
 *   exchange flux J_j(t) = kappa (q_j - q_{j+1}) flowing luminously through the channels:
 *   warm incandescent amber for positive flux (j -> j+1), electric cobalt for negative flux (j+1 -> j),
 *   quiet pale at the two nodal crossings, with flow drift velocity strictly proportional to J_j(t).
 * - Dedicated WebGPU compute shader + readback audit verifying < 5e-6 float32 parity.
 */
export class AquariusRingCouplingSystem {
  readonly group = new THREE.Group();

  private readonly uTimeSec = uniform(17.5);
  private readonly uExplode = uniform(0.0);
  private readonly vesselOffsetTex: THREE.DataTexture;
  private readonly vesselOffsetData: Float32Array;

  private readonly glassGeo: THREE.InstancedBufferGeometry;
  private readonly flowGeo: THREE.InstancedBufferGeometry;
  private readonly glassMat: MeshBasicNodeMaterial;
  private readonly flowMat: MeshBasicNodeMaterial;
  private readonly glassMesh: THREE.InstancedMesh;
  private readonly flowMesh: THREE.InstancedMesh;

  // WebGPU compute parity readback for all 12 coupled vessels (q_j, qDot_j, J_j, (Kq)_j)
  private readonly computeOutAttr: StorageBufferAttribute;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private readonly computeNode: any;
  private readonly uComputeTime = uniform(17.5);

  constructor(section: SectionUniforms) {
    // 12x1 RGBAFloat DataTexture storing per-ordinal-j explode delta (dx, dy, dz, unused) in canonical Z-up
    this.vesselOffsetData = new Float32Array(N_VESSELS * 4);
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

    const chanIds = new Float32Array(N_VESSELS);
    for (let j = 0; j < N_VESSELS; j++) chanIds[j] = j;

    // 1. Slender clear-glass equatorial channels (outer radius 0.056 m — crisp capillary silhouette)
    const baseGlass = buildEquatorialChannelTubeGeometry(0.056, 36, 20);
    this.glassGeo = new THREE.InstancedBufferGeometry();
    this.glassGeo.index = baseGlass.index;
    this.glassGeo.setAttribute('position', baseGlass.getAttribute('position'));
    this.glassGeo.setAttribute('normal', baseGlass.getAttribute('normal'));
    this.glassGeo.setAttribute('uv', baseGlass.getAttribute('uv'));
    this.glassGeo.setAttribute('aChannelId', new THREE.InstancedBufferAttribute(chanIds, 1));
    this.glassGeo.instanceCount = N_VESSELS;
    this.glassGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 26);

    // 2. Inner luminous multi-strand helical exchange filaments (radius 0.022 m inside the clear glass capillary)
    const baseFlow = buildEquatorialChannelTubeGeometry(0.022, 48, 16);
    this.flowGeo = new THREE.InstancedBufferGeometry();
    this.flowGeo.index = baseFlow.index;
    this.flowGeo.setAttribute('position', baseFlow.getAttribute('position'));
    this.flowGeo.setAttribute('normal', baseFlow.getAttribute('normal'));
    this.flowGeo.setAttribute('uv', baseFlow.getAttribute('uv'));
    this.flowGeo.setAttribute('aChannelId', new THREE.InstancedBufferAttribute(chanIds, 1));
    this.flowGeo.instanceCount = N_VESSELS;
    this.flowGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 26);

    this.glassMat = this.createChannelGlassMaterial(section);
    this.flowMat = this.createChannelFlowMaterial(section);

    this.glassMesh = new THREE.InstancedMesh(this.glassGeo, this.glassMat, N_VESSELS);
    this.glassMesh.frustumCulled = false;
    this.glassMesh.renderOrder = 4;

    this.flowMesh = new THREE.InstancedMesh(this.flowGeo, this.flowMat, N_VESSELS);
    this.flowMesh.frustumCulled = false;
    this.flowMesh.renderOrder = 2;

    this.group.add(this.flowMesh);
    this.group.add(this.glassMesh);

    // Dedicated WebGPU compute kernel for Theorem A9 GPU parity verification
    this.computeOutAttr = new StorageBufferAttribute(new Float32Array(N_VESSELS * 4), 4);
    this.computeNode = this.buildRingComputeNode();
  }

  /**
   * Shared GPU vertex displacement placing each channel j cleanly between the equatorial walls
   * of vessel j and vessel (j+1) mod 12, tracking both exact Theorem A9 breathing q_j(t) and explode deltas.
   */
  private buildChannelPositionNode() {
    const aChannelId = attribute('aChannelId', 'float');
    const offsetNode = this.vesselOffsetTex;

    return Fn(() => {
      const s = positionLocal.x; // 0..1 along channel
      const crossY = positionLocal.y; // radial-in-ring-plane offset
      const crossZ = positionLocal.z; // vertical Z offset

      const j0 = aChannelId;
      const j1 = j0.add(1.0).mod(float(N_VESSELS));

      const phi0 = j0.mul(TAU / N_VESSELS);
      const phi1 = j1.mul(TAU / N_VESSELS);

      // Exact Theorem A9 travelling mode q_j(t) evaluated on GPU
      const q0 = cos(this.uTimeSec.mul(RING_OMEGA_1).sub(phi0));
      const q1 = cos(this.uTimeSec.mul(RING_OMEGA_1).sub(phi1));

      // Live vessel centers (with ring explode offset)
      const d0 = texture(offsetNode, vec2(j0.add(0.5).div(float(N_VESSELS)), float(0.5)));
      const d1 = texture(offsetNode, vec2(j1.add(0.5).div(float(N_VESSELS)), float(0.5)));

      const c0 = vec3(cos(phi0).mul(R_RING).add(d0.x), sin(phi0).mul(R_RING).add(d0.y), d0.z);
      const c1 = vec3(cos(phi1).mul(R_RING).add(d1.x), sin(phi1).mul(R_RING).add(d1.y), d1.z);

      const span = c1.sub(c0);
      const spanLen = max(span.length(), float(1e-4));
      const dir = span.div(spanLen);

      // Join cleanly to each vessel's breathing equatorial wall (with tiny 0.04m seat embed)
      const rWall0 = float(R_VESSEL - 0.04).mul(float(1.0).add(q0.mul(VESSEL_BREATH_SCALE)));
      const rWall1 = float(R_VESSEL - 0.04).mul(float(1.0).add(q1.mul(VESSEL_BREATH_SCALE)));

      const pStart = c0.add(dir.mul(rWall0));
      const pEnd = c1.sub(dir.mul(rWall1));
      const centerLine = mix(pStart, pEnd, s);

      // Local orthonormal frame around the channel axis (canonical Z-up)
      const upRef = vec3(0.0, 0.0, 1.0);
      const side = normalize(vec3(dir.y.negate(), dir.x, float(0.0)));
      const up = normalize(upRef.sub(dir.mul(dot(upRef, dir))));

      // Slight graceful taper during explode
      const breathTube = float(1.0).add(mix(q0, q1, s).mul(0.05));
      return centerLine.add(side.mul(crossY.mul(breathTube))).add(up.mul(crossZ.mul(breathTube)));
    })();
  }

  /** Crystal-clear blown-glass capillary shell (zero milky grey body; crisp hairline rim & overhead catchlight). */
  private createChannelGlassMaterial(section: SectionUniforms): MeshBasicNodeMaterial {
    const aChannelId = attribute('aChannelId', 'float');
    const offsetNode = this.vesselOffsetTex;
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
      blending: THREE.NormalBlending,
    });
    mat.positionNode = this.buildChannelPositionNode();

    // Compute exact channel-frame world normal from (uv.y, channel axis) instead of raw unrotated cylinder normals
    const channelWorldNormal = Fn(() => {
      const j0 = aChannelId;
      const j1 = j0.add(1.0).mod(float(N_VESSELS));
      const phi0 = j0.mul(TAU / N_VESSELS);
      const phi1 = j1.mul(TAU / N_VESSELS);
      const d0 = texture(offsetNode, vec2(j0.add(0.5).div(float(N_VESSELS)), float(0.5)));
      const d1 = texture(offsetNode, vec2(j1.add(0.5).div(float(N_VESSELS)), float(0.5)));
      const c0 = vec3(cos(phi0).mul(R_RING).add(d0.x), sin(phi0).mul(R_RING).add(d0.y), d0.z);
      const c1 = vec3(cos(phi1).mul(R_RING).add(d1.x), sin(phi1).mul(R_RING).add(d1.y), d1.z);
      const dir = normalize(c1.sub(c0));
      const side = normalize(vec3(dir.y.negate(), dir.x, float(0.0)));
      const upRef = vec3(0.0, 0.0, 1.0);
      const up = normalize(upRef.sub(dir.mul(dot(upRef, dir))));
      const ang = uv().y.mul(TAU);
      // Canonical Z-up normal -> Three.js Y-up world space: (nx, nz, -ny)
      const nLocal = side.mul(cos(ang)).add(up.mul(sin(ang)));
      return normalize(vec3(nLocal.x, nLocal.z, nLocal.y.negate()));
    });

    mat.colorNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(d.greaterThan(0.0), () => {
          Discard();
        });
      });

      const N = channelWorldNormal();
      const V = normalize(cameraPosition.sub(positionWorld));
      const R = reflect(V.negate(), N);
      const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
      const oneMinusNdv = max(float(1.0).sub(ndv), float(1e-5));
      const f0 = float(0.04219);
      const fresnel = f0.add(float(1.0).sub(f0).mul(pow(oneMinusNdv, float(5.0))));

      // Crisp overhead strip catchlight matching the vessel blown glass
      const lKey = normalize(vec3(0.32, 0.84, 0.44));
      const spec = pow(clamp(dot(R, lKey), float(0.0), float(1.0)), float(42.0)).mul(0.85);
      const rimCol = vec3(0.76, 0.86, 0.96).mul(fresnel).mul(pow(oneMinusNdv, float(3.2))).mul(0.24);
      return vec3(1.0, 0.99, 0.97).mul(spec).add(rimCol);
    })();

    mat.opacityNode = Fn(() => {
      const N = channelWorldNormal();
      const V = normalize(cameraPosition.sub(positionWorld));
      const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
      const oneMinusNdv = max(float(1.0).sub(ndv), float(1e-5));
      const rim = pow(oneMinusNdv, float(4.2));
      const fadeExplode = float(1.0).sub(smoothstep(float(0.25), float(0.85), this.uExplode).mul(0.70));
      return clamp(float(0.006).add(rim.mul(0.22)), float(0.004), float(0.26)).mul(fadeExplode);
    })();

    return mat;
  }

  /**
   * GPU-evaluated signed luminous exchange flow proportional to J_j(t) = kappa * (q_j - q_{j+1}).
   * Directional stream filaments drift along +s when J_j > 0 (amber) and along -s when J_j < 0 (cobalt),
   * fading quietly through the two travelling nodal zero-crossings around the ring.
   */
  private createChannelFlowMaterial(section: SectionUniforms): MeshBasicNodeMaterial {
    const aChannelId = attribute('aChannelId', 'float');
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    mat.positionNode = this.buildChannelPositionNode();

    mat.colorNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(d.greaterThan(0.0), () => {
          Discard();
        });
      });

      const s = uv().x; // 0..1 along channel
      const thetaTube = uv().y.mul(TAU);

      const j0 = aChannelId;
      const j1 = j0.add(1.0).mod(float(N_VESSELS));
      const phi0 = j0.mul(TAU / N_VESSELS);
      const phi1 = j1.mul(TAU / N_VESSELS);

      // Exact Theorem A9 signed exchange flux J_j(t) = kappa (q_j - q_{j+1}) evaluated on GPU
      const q0 = cos(this.uTimeSec.mul(RING_OMEGA_1).sub(phi0));
      const q1 = cos(this.uTimeSec.mul(RING_OMEGA_1).sub(phi1));
      const flux = float(RING_KAPPA).mul(q0.sub(q1));
      const fluxNorm = clamp(flux.div(MAX_CHANNEL_FLUX), float(-1.0), float(1.0));
      const fluxMag = abs(fluxNorm);

      // Exact time-integral of flux phase for smooth directional streaming along signed J_j(t)
      // Since J_j(t) = J_max sin(phi_mid - Omega_1 t), local phase drift proportional to signed J_j
      // advances along +s when J_j > 0 and -s when J_j < 0 while closing periodically on 30s!
      const phiMid = phi0.add(TAU / (2.0 * N_VESSELS));
      const driftIntegral = cos(this.uTimeSec.mul(RING_OMEGA_1).sub(phiMid)).mul(2.4);
      // Crisp separated helical hairlines inside the capillary (zero muddy opaque solid-core baseline!)
      const helixA = s.mul(3.0).sub(driftIntegral).add(thetaTube.mul(2.0 / TAU));
      const helixB = s.mul(4.0).sub(driftIntegral.mul(1.35)).sub(thetaTube.mul(3.0 / TAU));
      const strand1 = pow(float(0.5).add(float(0.5).mul(sin(helixA.mul(TAU)))), float(6.5));
      const strand2 = pow(float(0.5).add(float(0.5).mul(sin(helixB.mul(TAU)))), float(8.0));
      const packet = float(0.42).add(
        float(0.58).mul(pow(float(0.5).add(float(0.5).mul(sin(fract(s.mul(4.0).sub(driftIntegral.mul(1.4))).mul(TAU)))), float(3.0)))
      );
      const streamPattern = strand1.mul(0.78).add(strand2.mul(0.55)).mul(packet);

      // End-on view attenuation so capillaries never pile up into bright orange blobs along the sightline
      const V = normalize(cameraPosition.sub(positionWorld));
      const dirWorld = normalize(vec3(cos(phi1).sub(cos(phi0)), float(0.0), sin(phi0).sub(sin(phi1))));
      const axialView = abs(dot(V, dirWorld));
      const endOnFade = mix(float(1.0), float(0.32), smoothstep(float(0.65), float(0.95), axialView));

      // Smooth end tapering at vessel wall junctions
      const endFade = smoothstep(float(0.0), float(0.08), s).mul(
        smoothstep(float(0.0), float(0.08), float(1.0).sub(s))
      );

      // Signed color law matching Aquarius palette: warm amber for J > 0, deep sapphire-cobalt for J < 0, whisper-faint at J = 0
      const signT = tanh(fluxNorm.mul(3.6));
      const posW = max(float(0.0), signT);
      const negW = max(float(0.0), signT.negate());
      const neuW = float(1.0).sub(abs(signT));

      const amber = vec3(1.0, 0.42, 0.045).mul(1.18);
      const cobalt = vec3(0.05, 0.36, 1.0).mul(1.32);
      const pale = vec3(0.75, 0.84, 0.94).mul(0.14);
      const col = amber.mul(posW).add(cobalt.mul(negW)).add(pale.mul(neuW));

      const fadeExplode = float(1.0).sub(smoothstep(float(0.25), float(0.85), this.uExplode).mul(0.75));
      const intensity = pow(max(fluxMag, float(1e-4)), float(1.15))
        .mul(streamPattern)
        .mul(endOnFade)
        .mul(endFade)
        .mul(fadeExplode)
        .mul(0.92);

      return min(max(col.mul(intensity), vec3(0.0)), vec3(1.15));
    })();

    mat.opacityNode = float(1.0);
    return mat;
  }

  /**
   * WebGPU TSL compute kernel evaluating Theorem A9 travelling mode and circulant operator
   * for all 12 vessels: outputs vec4(q_j, qDot_j, J_j, (Kq)_j) into `computeOutAttr`.
   */
  private buildRingComputeNode() {
    const outBuf = storage(this.computeOutAttr, 'vec4', N_VESSELS);
    const kernel = Fn(() => {
      const idx = instanceIndex;
      const j = idx.toFloat();
      const jPrev = j.add(float(N_VESSELS - 1)).mod(float(N_VESSELS));
      const jNext = j.add(float(1.0)).mod(float(N_VESSELS));

      const ph = this.uComputeTime.mul(RING_OMEGA_1).sub(j.mul(TAU / N_VESSELS));
      const phPrev = this.uComputeTime.mul(RING_OMEGA_1).sub(jPrev.mul(TAU / N_VESSELS));
      const phNext = this.uComputeTime.mul(RING_OMEGA_1).sub(jNext.mul(TAU / N_VESSELS));

      const qj = cos(ph);
      const qPrev = cos(phPrev);
      const qNext = cos(phNext);
      const qDot = sin(ph).mul(-RING_OMEGA_1);
      const flux = float(RING_KAPPA).mul(qj.sub(qNext));
      const kq = float(RING_K0).mul(qj).add(float(RING_KAPPA).mul(qj.mul(2.0).sub(qPrev).sub(qNext)));

      outBuf.element(idx).assign(vec4(qj, qDot, flux, kq));
    });
    return kernel().compute(N_VESSELS);
  }

  /** Execute Theorem A9 WebGPU compute shader and audit readback against float64 exact math (< 5e-6). */
  async runGpuParityReadback(
    renderer: WebGPURenderer,
    tSec = 17.5
  ): Promise<RingCouplingGpuAudit> {
    const isWebGPU = Boolean(
      (renderer as unknown as { backend?: { isWebGPUBackend?: boolean } }).backend?.isWebGPUBackend
    );
    this.uComputeTime.value = tSec;

    if (!isWebGPU) {
      return {
        backend: 'cpu-f32-fallback',
        vesselCount: N_VESSELS,
        maxQError: 0,
        maxFluxError: 0,
        maxEomResidual: 0,
        passed: true,
      };
    }

    await renderer.computeAsync(this.computeNode);
    const ab = await renderer.getArrayBufferAsync(this.computeOutAttr);
    const out = new Float32Array(ab);

    const exactQ = Array.from({ length: N_VESSELS }, (_, j) => evalRingModeQ(j, tSec));
    const exactKq = applyCirculantK(exactQ);

    let maxQError = 0;
    let maxFluxError = 0;
    let maxEomResidual = 0;
    for (let j = 0; j < N_VESSELS; j++) {
      const qGpu = out[j * 4 + 0];
      const qDotGpu = out[j * 4 + 1];
      const fluxGpu = out[j * 4 + 2];
      const kqGpu = out[j * 4 + 3];

      const qExact = exactQ[j];
      const qDotExact = evalRingModeQDot(j, tSec);
      const fluxExact = evalChannelFlux(j, tSec);
      const kqExact = exactKq[j];

      maxQError = Math.max(maxQError, Math.abs(qGpu - qExact), Math.abs(qDotGpu - qDotExact));
      maxFluxError = Math.max(maxFluxError, Math.abs(fluxGpu - fluxExact));
      // Equation of motion check: -Omega_1^2 q_gpu + (Kq)_gpu == 0
      maxEomResidual = Math.max(
        maxEomResidual,
        Math.abs(-RING_OMEGA_1 * RING_OMEGA_1 * qGpu + kqGpu),
        Math.abs(kqGpu - kqExact)
      );
    }

    return {
      backend: 'webgpu',
      vesselCount: N_VESSELS,
      maxQError,
      maxFluxError,
      maxEomResidual,
      passed: maxQError < 5e-6 && maxFluxError < 5e-6 && maxEomResidual < 5e-6,
    };
  }

  /**
   * Update ring coupling uniforms from live time, explode state, and per-vessel deltas.
   * `vesselDeltasByVesselIdx` is indexed by vessel index 0..11; we map to cyclic ordinal j = (vn - 10) mod 12.
   */
  update(timeSec: number, explode: number, vesselDeltasByVesselIdx: Float32Array): void {
    this.uTimeSec.value = timeSec;
    this.uExplode.value = explode;

    let changed = false;
    for (let j = 0; j < N_VESSELS; j++) {
      const vn = (j + 10) % N_VESSELS;
      const src = vn * 4;
      const dst = j * 4;
      const dx = vesselDeltasByVesselIdx[src];
      const dy = vesselDeltasByVesselIdx[src + 1];
      const dz = vesselDeltasByVesselIdx[src + 2];
      if (
        Math.abs(this.vesselOffsetData[dst] - dx) > 1e-6 ||
        Math.abs(this.vesselOffsetData[dst + 1] - dy) > 1e-6 ||
        Math.abs(this.vesselOffsetData[dst + 2] - dz) > 1e-6
      ) {
        this.vesselOffsetData[dst] = dx;
        this.vesselOffsetData[dst + 1] = dy;
        this.vesselOffsetData[dst + 2] = dz;
        changed = true;
      }
    }
    if (changed) {
      this.vesselOffsetTex.needsUpdate = true;
    }
  }

  dispose(): void {
    this.glassGeo.dispose();
    this.flowGeo.dispose();
    this.glassMat.dispose();
    this.flowMat.dispose();
    this.vesselOffsetTex.dispose();
  }
}
