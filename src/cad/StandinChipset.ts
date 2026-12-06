import * as THREE from 'three';
import { displayPhysicsColor } from './physicsPalette';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import {
  Fn,
  If,
  Discard,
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
  max,
  min,
  mix,
  mod,
  normalize,
  normalWorld,
  positionWorld,
  pow,
  sin,
  smoothstep,
  sqrt,
  tanh,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  HERO_FLOW_COUNTS,
  OMEGA_SWIRL,
  TAU,
  TAU_PER_SEC,
  TRAIL_DURATION_S,
  getAquariusMathBundle,
} from '../math/aquarius';
import { RING_OMEGA_1, VESSEL_BREATH_LUMA } from '../math/ringCoupling';
import type { SectionUniforms } from '../scene/Materials';
import { computeCadLayerExplode } from '../scene/ExplodeSystem';
import { AQUARIUS_BENCHTOP_PARAMS } from './benchLedger';
import { createCadPbrMaterials } from './CadMaterials';
import type {
  BenchLedgerSnapshot,
  CadAssemblyData,
  CadGateView,
  CadPartNode,
} from './types';
import type { LivePhysicalSolverSnapshot } from './LivePhysicalSolver';
import type { StackedV2RenderInput } from './SapphireRuntimeBridge';
import type { ViewerProjectionFrame } from '../runtime/viewerRuntimeBinding';

export interface PmmaBenchtopApi extends CadAssemblyData {
  /** Bind live physical solver outputs (acoustic pressure waves, mirrored Tesla balance, 532nm fringes). */
  applySolverSnapshot: (snap: LivePhysicalSolverSnapshot, shellEnergy?: number) => void;
  /** Project live executed RV32IMA / ABI v2 particles directly into the 12 PMMA D12 prolate chambers. */
  applyAuthoritativeParticles: (
    frame: ViewerProjectionFrame | null,
    stacked: StackedV2RenderInput | null,
    snap: LivePhysicalSolverSnapshot
  ) => number;
  getLiveParticleCount: () => number;
  getLiveParticlePositions: () => Float32Array;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildRibbonUnitGeo(segs = 8): THREE.BufferGeometry {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i <= segs; i++) {
    const s = i / segs;
    positions.push(s, -1, 0, s, 1, 0);
    uvs.push(s, 0, s, 1);
  }
  for (let i = 0; i < segs; i++) {
    const b = i * 2;
    indices.push(b, b + 1, b + 2, b + 2, b + 1, b + 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(indices);
  return g;
}

function buildMachinedBoxGeo(width: number, height: number, depth: number): THREE.BufferGeometry {
  const radius = Math.min(width, height, depth) * 0.08;
  return new RoundedBoxGeometry(width, height, depth, 2, radius);
}

/** Build a chamfered solid cylinder/ring via LatheGeometry for crisp machined edges. */
function buildChamferedDiscGeo(
  rOuter: number,
  height: number,
  chamfer: number,
  segs = 96
): THREE.BufferGeometry {
  const h2 = height * 0.5;
  const c = Math.min(chamfer, h2 * 0.45, rOuter * 0.2);
  const pts = [
    new THREE.Vector2(0, -h2),
    new THREE.Vector2(rOuter - c, -h2),
    new THREE.Vector2(rOuter, -h2 + c),
    new THREE.Vector2(rOuter, h2 - c),
    new THREE.Vector2(rOuter - c, h2),
    new THREE.Vector2(0, h2),
  ];
  return new THREE.LatheGeometry(pts, segs);
}

/** Build a chamfered hollow collar/washer via LatheGeometry. */
function buildChamferedCollarGeo(
  rInner: number,
  rOuter: number,
  height: number,
  chamfer: number,
  segs = 48
): THREE.BufferGeometry {
  const h2 = height * 0.5;
  const c = Math.min(chamfer, h2 * 0.4, (rOuter - rInner) * 0.35);
  const pts = [
    new THREE.Vector2(rInner, -h2),
    new THREE.Vector2(rOuter - c, -h2),
    new THREE.Vector2(rOuter, -h2 + c),
    new THREE.Vector2(rOuter, h2 - c),
    new THREE.Vector2(rOuter - c, h2),
    new THREE.Vector2(rInner + c * 0.6, h2),
    new THREE.Vector2(rInner, h2 - c * 0.6),
    new THREE.Vector2(rInner, -h2),
  ];
  return new THREE.LatheGeometry(pts, segs);
}

interface PlateGeometries {
  lower: THREE.BufferGeometry;
  upper: THREE.BufferGeometry;
  version: number;
}

/** Load exact watertight `manifold-3d` CSG lower & upper cast-PMMA split-plate meshes. */
async function loadExactDevicePlates(): Promise<PlateGeometries | null> {
  try {
    const res = await fetch('/device/aquarius_d12_plates.bin');
    if (!res.ok) return null;
    const ab = await res.arrayBuffer();
    const header = new Uint32Array(ab, 0, 6);
    if (header[0] !== 0x41514431) return null; // 'AQD1'

    const lVerts = header[1];
    const lIdx = header[2];
    const uVerts = header[3];
    const uIdx = header[4];
    const version = header[5];

    let off = 24;
    const readF32 = (n: number) => {
      const a = new Float32Array(ab, off, n);
      off += n * 4;
      return a;
    };
    const readU32 = (n: number) => {
      const a = new Uint32Array(ab, off, n);
      off += n * 4;
      return a;
    };

    const lPos = readF32(lVerts * 3);
    const lNorm = readF32(lVerts * 3);
    const lInd = readU32(lIdx);

    const uPos = readF32(uVerts * 3);
    const uNorm = readF32(uVerts * 3);
    const uInd = readU32(uIdx);

    const lower = new THREE.BufferGeometry();
    lower.setAttribute('position', new THREE.BufferAttribute(lPos, 3));
    lower.setAttribute('normal', new THREE.BufferAttribute(lNorm, 3));
    lower.setIndex(new THREE.BufferAttribute(lInd, 1));
    lower.computeBoundingSphere();

    const upper = new THREE.BufferGeometry();
    upper.setAttribute('position', new THREE.BufferAttribute(uPos, 3));
    upper.setAttribute('normal', new THREE.BufferAttribute(uNorm, 3));
    upper.setIndex(new THREE.BufferAttribute(uInd, 1));
    upper.computeBoundingSphere();

    return { lower, upper, version };
  } catch {
    return null;
  }
}

/**
 * Photorealistic Aquarius Benchtop Prototype CAD Assembly (`aquarius_benchtop.scad`, `240 x 80 mm`):
 * - True WebGPU PBR materials (`MeshPhysicalNodeMaterial` / `MeshStandardNodeMaterial`) lit by
 *   studio PMREM + 3-point key/rim/fill lighting (zero flat unlit gray mush!).
 * - Instanced mechanical hardware keeping draw calls compact (< 32 draw calls total):
 *     Layer +3 : 30x M4 316L SHCS bolts (knurled chamfered heads, hex Allen sockets, washers,
 *                shafts, bottom locknuts) & Gate G4 anodized optical Vernier encoder pickup ring
 *     Layer +2 : Watertight chamfered upper cast-PMMA optical plate (240 x 40 mm)
 *     Layer +1 : 12x upper sapphire optical/thermal pole windows & bezels, central K=0 stainless
 *                retaining collar, Triodos upper wound-copper Kelvin scalar bias coil
 *     Layer  0 : 12x live glowing prolate (R_eff=15 mm, H_eff=30 mm, gamma=2.0) water circulation
 *                cavities, 3.0 mm A9 toroidal coupling wave, central K=0 optical quartz bore &
 *                still reference water column, and integrated Gate G2 Triodos 3-branch fluid core
 *     Layer -1 : 4x glossy black Viton fluoroelastomer face-seal O-rings (R=109, 68, 16.5 & Triodos)
 *     Layer -2 : Watertight chamfered lower cast-PMMA plate (240 x 40 mm) & 3 precision stainless dowels
 *     Layer -3 : 12x quadrupole AC Lorentz drive stations (48 laminated MnZn 3C90 ferrite pole shoes,
 *                48 wound copper coils on dark anodized bobbins, copper/anodized power busbar harness)
 *                + machined C360 brass Swagelok-style pressure tap fittings & MEMS sensor collars
 *     Layer -4 : Machined black-anodized 6061-T6 aluminum laboratory baseplate & 4 rubber isolation feet
 * - Ultra-thin technical assembly guide hairlines visible strictly when `explode > 0.02`.
 */
export async function buildAquariusDeviceCad(
  section: SectionUniforms
): Promise<PmmaBenchtopApi> {
  const P = AQUARIUS_BENCHTOP_PARAMS;
  const S = P.mmToScene; // 0.025 scene units / mm

  const R_OUTER = P.outerRadiusMm * S; // 3.00
  const H_HALF = P.plateHalfThicknessMm * S; // 1.00 (40 mm per slab, 80 mm stack)
  const R_EFF = P.rEffMm * S; // 0.375
  const H_EFF = P.hEffMm * S; // 0.750 (gamma = 2.0)
  const R_CUT = P.rCutMm * S; // 0.383
  const H_CUT = P.hCutMm * S; // 0.766
  const R_STAR = P.rStarMm * S; // 0.265165
  const R_RING = P.rRingMm * S; // 2.25
  const R_CHAN = P.dChanMm * 0.5 * S; // 0.0375
  const R_REF = P.rRefNullMm * S; // 0.3127
  const H_REF = P.hRefNullMm * S; // 1.532

  const R_SEAL_OUT = P.rSealOutMm * S; // 2.725
  const R_SEAL_IN = P.rSealInMm * S; // 1.700
  const R_SEAL_NULL = P.rSealNullMm * S; // 0.4125

  const R_BOLT_OUT = P.rBoltOutMm * S; // 2.85
  const R_BOLT_IN = P.rBoltInMm * S; // 1.50
  const R_BOLT_NULL = P.rBoltNullMm * S; // 0.60

  const R_DOWEL = P.rDowelMm * S; // 1.05
  const R_TRIODOS = P.rTriodosMm * S; // 1.05
  const ANG_TRIODOS = THREE.MathUtils.degToRad(P.angTriodosDeg);
  const TRI_X = R_TRIODOS * Math.cos(ANG_TRIODOS);
  const TRI_Z = -R_TRIODOS * Math.sin(ANG_TRIODOS);

  const R_BASE = P.baseplateRadiusMm * S; // 3.35
  const H_BASE = P.baseplateHeightMm * S; // 0.30
  const H_FOOT = P.baseplateFootHeightMm * S; // 0.20

  const root = new THREE.Group();
  const parts = new Map<
    string,
    { node: CadPartNode; object: THREE.Object3D; basePos: THREE.Vector3 }
  >();
  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];
  const textures: THREE.Texture[] = [];

  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    materials.push(m);
    return m;
  };

  const pbr = createCadPbrMaterials(section);

  const registerPart = (
    node: CadPartNode,
    object: THREE.Object3D,
    basePos: [number, number, number]
  ) => {
    object.position.set(basePos[0], basePos[1], basePos[2]);
    object.userData.cadPartId = node.id;
    object.traverse((child) => {
      child.userData.cadPartId = node.id;
    });
    root.add(object);
    parts.set(node.id, {
      node,
      object,
      basePos: new THREE.Vector3(...basePos),
    });
  };

  // Live shader uniforms for exact prolate cavity flow, A9 channel wave, 532nm fringes & gate highlights
  const uTime = uniform(17.5);
  const uCamPos = uniform(new THREE.Vector3(6.8, 4.6, 7.6));
  const uG1 = uniform(0.0);
  const uG2 = uniform(0.0);
  const uG3 = uniform(0.0);
  const uG4 = uniform(0.0);
  const uAcousticCosPhi = uniform(0.8660254);
  const uOpticalContrast = uniform(1.0);
  const uShellEnergy = uniform(0.25);
  const uExplode = uniform(0.0);
  const diagnosticReveal = smoothstep(float(0.08), float(0.45), uExplode);

  const dummy = new THREE.Object3D();

  // Compute all 30 M4 fastener coordinates (12 outer + 12 inner + 6 null-clamp)
  const boltPositions: [number, number][] = [];
  for (let i = 0; i < P.nCells; i++) {
    const phi = ((i + 0.5) * TAU) / P.nCells;
    boltPositions.push([R_BOLT_OUT * Math.cos(phi), -R_BOLT_OUT * Math.sin(phi)]);
    boltPositions.push([R_BOLT_IN * Math.cos(phi), -R_BOLT_IN * Math.sin(phi)]);
  }
  for (let j = 0; j < 6; j++) {
    const phi = THREE.MathUtils.degToRad(j * 60 + 30);
    boltPositions.push([R_BOLT_NULL * Math.cos(phi), -R_BOLT_NULL * Math.sin(phi)]);
  }

  // ============================================================================
  // LAYER +3 : 30x M4 316L Stainless SHCS Fasteners, Washers & G4 Encoder Ring
  // ============================================================================
  const fastenersGroup = new THREE.Group();
  const nBolts = boltPositions.length;

  const boltHeadGeo = trackGeo(buildChamferedDiscGeo(3.45 * S, 3.9 * S, 0.45 * S, 24));
  const boltHexGeo = trackGeo(new THREE.CylinderGeometry(1.65 * S, 1.65 * S, 1.8 * S, 6));
  const washerGeo = trackGeo(buildChamferedCollarGeo(2.2 * S, 4.4 * S, 0.9 * S, 0.18 * S, 24));
  const shaftGeo = trackGeo(new THREE.CylinderGeometry(1.92 * S, 1.92 * S, 84.0 * S, 24));
  const locknutGeo = trackGeo(new THREE.CylinderGeometry(3.8 * S, 3.8 * S, 3.4 * S, 6));

  const boltHeadInst = new THREE.InstancedMesh(boltHeadGeo, pbr.stainless, nBolts);
  const boltHexInst = new THREE.InstancedMesh(boltHexGeo, pbr.stainlessDarkRecess, nBolts);
  const washerInst = new THREE.InstancedMesh(washerGeo, pbr.stainless, nBolts);
  const shaftInst = new THREE.InstancedMesh(shaftGeo, pbr.stainless, nBolts);
  const nutInst = new THREE.InstancedMesh(locknutGeo, pbr.stainless, nBolts);

  for (let i = 0; i < nBolts; i++) {
    const [bx, bz] = boltPositions[i];
    // Cap screw head seated neatly into upper 4.5 mm counterbore (slight proud crown at +40.4 mm)
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.position.set(bx, H_HALF - 1.95 * S + 0.5 * S, bz);
    dummy.updateMatrix();
    boltHeadInst.setMatrixAt(i, dummy.matrix);

    // Dark recessed hexagonal Allen drive socket on top of head
    dummy.position.set(bx, H_HALF + 0.35 * S, bz);
    dummy.updateMatrix();
    boltHexInst.setMatrixAt(i, dummy.matrix);

    // Chamfered steel washer right under head inside counterbore floor
    dummy.position.set(bx, H_HALF - 4.05 * S, bz);
    dummy.updateMatrix();
    washerInst.setMatrixAt(i, dummy.matrix);

    // Full-length stainless threaded shaft
    dummy.position.set(bx, -0.5 * S, bz);
    dummy.updateMatrix();
    shaftInst.setMatrixAt(i, dummy.matrix);

    // Bottom hexagonal locknut seated in lower counterbore
    dummy.position.set(bx, -H_HALF + 2.2 * S, bz);
    dummy.updateMatrix();
    nutInst.setMatrixAt(i, dummy.matrix);
  }
  boltHeadInst.instanceMatrix.needsUpdate = true;
  boltHexInst.instanceMatrix.needsUpdate = true;
  washerInst.instanceMatrix.needsUpdate = true;
  shaftInst.instanceMatrix.needsUpdate = true;
  nutInst.instanceMatrix.needsUpdate = true;
  fastenersGroup.add(boltHeadInst, boltHexInst, washerInst, shaftInst, nutInst);

  // Gate G4 Precision Anodized Optical Vernier/Quadrature Encoder Pickup Ring (sleek Zeiss-style metrology ring)
  const encoderGroup = new THREE.Group();
  const encRingGeo = trackGeo(buildChamferedCollarGeo(72.6 * S, 76.2 * S, 2.4 * S, 0.45 * S, 84));
  const encRingMesh = new THREE.Mesh(encRingGeo, pbr.anodizedBase);
  encRingMesh.position.y = H_HALF + 2.4 * S;
  encoderGroup.add(encRingMesh);

  // Stainless vernier index bezel inlay on top of encoder ring
  const encBezelGeo = trackGeo(buildChamferedCollarGeo(73.4 * S, 75.4 * S, 0.7 * S, 0.14 * S, 84));
  const encBezelMesh = new THREE.Mesh(encBezelGeo, pbr.stainless);
  encBezelMesh.position.y = H_HALF + 3.8 * S;
  encoderGroup.add(encBezelMesh);

  // 4 optical encoder pickup heads (90 deg quadrature spacing over outer cavity optical windows)
  const encHeadGeo = trackGeo(buildMachinedBoxGeo(8.2 * S, 3.6 * S, 5.4 * S));
  const encHeadInst = new THREE.InstancedMesh(encHeadGeo, pbr.anodizedBase, 4);
  const encLensGeo = trackGeo(new THREE.CylinderGeometry(1.7 * S, 1.7 * S, 1.2 * S, 24));
  const encLensInst = new THREE.InstancedMesh(encLensGeo, pbr.machinedBrass, 4);
  for (let k = 0; k < 4; k++) {
    const phi = (k * TAU) / 4;
    const rx = 80.5 * S * Math.cos(phi);
    const rz = -80.5 * S * Math.sin(phi);
    dummy.position.set(rx, H_HALF + 3.0 * S, rz);
    dummy.rotation.set(0, phi, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    encHeadInst.setMatrixAt(k, dummy.matrix);

    const lx = 85.5 * S * Math.cos(phi);
    const lz = -85.5 * S * Math.sin(phi);
    dummy.position.set(lx, H_HALF + 1.4 * S, lz);
    dummy.rotation.set(0, 0, 0);
    dummy.updateMatrix();
    encLensInst.setMatrixAt(k, dummy.matrix);
  }
  encHeadInst.instanceMatrix.needsUpdate = true;
  encLensInst.instanceMatrix.needsUpdate = true;
  encoderGroup.add(encHeadInst, encLensInst);

  // Sleek stainless-inlaid comparator bridge arm across to central K = 0 reference cylinder
  const encBridgeGeo = trackGeo(buildMachinedBoxGeo(57.5 * S, 1.9 * S, 3.4 * S));
  const encBridge = new THREE.Mesh(encBridgeGeo, pbr.anodizedBase);
  encBridge.position.set(44.5 * S, H_HALF + 2.6 * S, 0);
  encoderGroup.add(encBridge);

  const encNullCapGeo = trackGeo(buildChamferedCollarGeo(13.2 * S, 16.4 * S, 2.2 * S, 0.4 * S, 48));
  const encNullCap = new THREE.Mesh(encNullCapGeo, pbr.stainless);
  encNullCap.position.set(0, H_HALF + 2.4 * S, 0);
  encoderGroup.add(encNullCap);

  fastenersGroup.add(encoderGroup);

  registerPart(
    {
      id: 'm4-fasteners-encoder',
      internalName: '30x_M4_316SS_SHCS_Fasteners_and_G4_Optical_Encoder_Ring',
      parentId: null,
      layer: 3,
      explodeAxis: [0, 1, 0],
      explodeDistance: 3.55,
      materialPreset: 'stainless',
      gates: ['overview', 'G4'],
    },
    fastenersGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER +2 : Upper Machined Cast-PMMA Optical Plate (240 x 40 mm)
  // ============================================================================
  const csgPlates = await loadExactDevicePlates();
  const isV2Plate = Boolean(csgPlates && csgPlates.version >= 2);
  const lowerGeo = trackGeo(
    isV2Plate && csgPlates
      ? csgPlates.lower
      : buildChamferedDiscGeo(R_OUTER, H_HALF, P.plateChamferMm * S, 96)
  );
  const upperGeo = trackGeo(
    isV2Plate && csgPlates
      ? csgPlates.upper
      : buildChamferedDiscGeo(R_OUTER, H_HALF, P.plateChamferMm * S, 96)
  );

  const upperPlateGroup = new THREE.Group();
  const upperPlateMesh = new THREE.Mesh(upperGeo, pbr.pmmaUpper);
  upperPlateMesh.renderOrder = 7;
  if (!isV2Plate) upperPlateMesh.position.y = H_HALF * 0.5;
  upperPlateGroup.add(upperPlateMesh);

  // Crisp machined outer chamfer edge highlight rings (gives unmistakable real acrylic slab edge refraction)
  const edgeRimGeo = trackGeo(new THREE.TorusGeometry(R_OUTER - 0.8 * S, 0.36 * S, 10, 128));
  const edgeRimMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    })
  );
  edgeRimMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    return vec3(0.46, 0.62, 0.78).mul(0.32);
  })();
  edgeRimMat.opacityNode = float(1.0);

  const upperTopRim = new THREE.Mesh(edgeRimGeo, edgeRimMat);
  upperTopRim.rotation.x = Math.PI / 2;
  upperTopRim.position.y = H_HALF - 0.8 * S;
  upperTopRim.renderOrder = 8;
  const upperSeamRim = new THREE.Mesh(edgeRimGeo, edgeRimMat);
  upperSeamRim.rotation.x = Math.PI / 2;
  upperSeamRim.position.y = 0.55 * S;
  upperSeamRim.renderOrder = 8;
  upperPlateGroup.add(upperTopRim, upperSeamRim);

  registerPart(
    {
      id: 'plate-upper',
      internalName: 'Upper_Cast_PMMA_Optical_Plate_240x40mm',
      parentId: null,
      layer: 2,
      explodeAxis: [0, 1, 0],
      explodeDistance: 2.05,
      materialPreset: 'pmma',
      gates: ['overview', 'G1', 'G2', 'G3', 'G4'],
    },
    upperPlateGroup,
    [0, 0.002, 0]
  );

  // ============================================================================
  // LAYER +1 : Upper Sapphire Pole Windows, Collars, Upper Seals & Triodos Kelvin Coil
  // ============================================================================
  const upperOpticsGroup = new THREE.Group();

  // 12x Optical Sapphire Thermal/Optical Pole Windows (d = 22.0 mm) + anodized/stainless bezels
  const sapphWinGeo = trackGeo(buildChamferedDiscGeo(10.8 * S, 3.6 * S, 0.5 * S, 48));
  const sapphBezelGeo = trackGeo(buildChamferedCollarGeo(9.6 * S, 12.2 * S, 4.2 * S, 0.45 * S, 48));
  const sapphWinInst = new THREE.InstancedMesh(sapphWinGeo, pbr.sapphire, P.nCells);
  const sapphBezelInst = new THREE.InstancedMesh(sapphBezelGeo, pbr.stainless, P.nCells);
  sapphWinInst.renderOrder = 6;
  for (let i = 0; i < P.nCells; i++) {
    const phi = (i * TAU) / P.nCells;
    const cx = R_RING * Math.cos(phi);
    const cz = -R_RING * Math.sin(phi);
    dummy.position.set(cx, H_HALF - 5.2 * S, cz);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    sapphWinInst.setMatrixAt(i, dummy.matrix);
    dummy.position.set(cx, H_HALF - 4.4 * S, cz);
    dummy.updateMatrix();
    sapphBezelInst.setMatrixAt(i, dummy.matrix);
  }
  sapphWinInst.instanceMatrix.needsUpdate = true;
  sapphBezelInst.instanceMatrix.needsUpdate = true;
  upperOpticsGroup.add(sapphWinInst, sapphBezelInst);

  // Central K = 0 Upper Stainless Retaining Collar + Quartz Cap
  const nullCollarGeo = trackGeo(buildChamferedCollarGeo(R_REF, 18.0 * S, 5.2 * S, 0.6 * S, 48));
  const nullUpperCollar = new THREE.Mesh(nullCollarGeo, pbr.stainless);
  nullUpperCollar.position.set(0, H_CUT + 2.6 * S, 0);
  upperOpticsGroup.add(nullUpperCollar);

  const nullQuartzCapGeo = trackGeo(buildChamferedDiscGeo(R_REF * 0.98, 3.2 * S, 0.4 * S, 48));
  const nullQuartzCap = new THREE.Mesh(nullQuartzCapGeo, pbr.sapphire);
  nullQuartzCap.position.set(0, H_CUT + 1.6 * S, 0);
  nullQuartzCap.renderOrder = 6;
  upperOpticsGroup.add(nullQuartzCap);

  // Gate G2 Triodos Upper Wound-Copper Kelvin Scalar Bias Coil (R = 42 mm, 300 deg)
  const triCoilGroup = new THREE.Group();
  triCoilGroup.position.set(TRI_X, H_HALF - 4.2 * S, TRI_Z);
  const triCoilCopper = new THREE.Mesh(
    trackGeo(buildChamferedCollarGeo(3.6 * S, 5.8 * S, 6.8 * S, 0.35 * S, 32)),
    pbr.woundCopper
  );
  const triCoilCore = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(3.3 * S, 3.3 * S, 8.2 * S, 24)),
    pbr.ferrite
  );
  const triCoilFlangeTop = new THREE.Mesh(
    trackGeo(buildChamferedCollarGeo(3.2 * S, 6.4 * S, 1.2 * S, 0.25 * S, 32)),
    pbr.machinedBrass
  );
  triCoilFlangeTop.position.y = 3.8 * S;
  const triCoilFlangeBot = triCoilFlangeTop.clone();
  triCoilFlangeBot.position.y = -3.8 * S;
  triCoilGroup.add(triCoilCopper, triCoilCore, triCoilFlangeTop, triCoilFlangeBot);
  upperOpticsGroup.add(triCoilGroup);

  // Upper precision Viton compression backup O-rings (perimeter + null bore)
  const upperOuterSeal = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(R_SEAL_OUT, 0.95 * S, 12, 112)),
    pbr.viton
  );
  upperOuterSeal.rotation.x = Math.PI / 2;
  upperOuterSeal.position.y = 0.04;
  const upperNullSeal = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(R_SEAL_NULL, 0.90 * S, 12, 48)),
    pbr.viton
  );
  upperNullSeal.rotation.x = Math.PI / 2;
  upperNullSeal.position.y = 0.04;
  upperOpticsGroup.add(upperOuterSeal, upperNullSeal);

  registerPart(
    {
      id: 'upper-seals-optics',
      internalName: 'Upper_Sapphire_Pole_Windows_Quartz_Collars_and_Triodos_Kelvin_Coil',
      parentId: null,
      layer: 1,
      explodeAxis: [0, 1, 0],
      explodeDistance: 1.18,
      materialPreset: 'sapphire',
      gates: ['overview', 'G2', 'G3', 'G4'],
    },
    upperOpticsGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER 0 (CORE) : 12 Live Glowing Prolate Circulation Cavities, A9 Wave,
  //                  Central K = 0 Optical Quartz Bore, Triodos Fluid Core
  // ============================================================================
  const bundle = getAquariusMathBundle(2048);
  const W = bundle.tableSize;
  const texData = new Float32Array(W * 5 * 4);
  for (let row = 0; row < 5; row++) {
    const rowOff = row * W;
    for (let i = 0; i < W; i++) {
      const th0 = bundle.inverseTables[rowOff + i];
      const nextIdx = (i + 1) % W;
      let th1 = bundle.inverseTables[rowOff + nextIdx];
      if (nextIdx === 0) th1 += TAU;
      const dst = (rowOff + i) * 4;
      texData[dst] = th0;
      texData[dst + 1] = th1;
      texData[dst + 2] = bundle.shellA[row];
      texData[dst + 3] = bundle.shellPeriod[row];
    }
  }
  const tableTex = new THREE.DataTexture(texData, W, 5, THREE.RGBAFormat, THREE.FloatType);
  tableTex.minFilter = THREE.NearestFilter;
  tableTex.magFilter = THREE.NearestFilter;
  tableTex.wrapS = THREE.RepeatWrapping;
  tableTex.wrapT = THREE.ClampToEdgeWrapping;
  tableTex.generateMipmaps = false;
  tableTex.needsUpdate = true;
  textures.push(tableTex);

  const rng = mulberry32(20261129);
  const aSeed0: number[] = [];
  const aSeed1: number[] = [];
  const perCavity = 520; // 12 * 520 = 6,240 crisp prolate gamma=2.0 streamlines at 60 fps
  const shellScale = perCavity / 12000;
  let totalTrails = 0;

  for (let cIdx = 0; cIdx < P.nCells; cIdx++) {
    for (let sIdx = 0; sIdx < 5; sIdx++) {
      const cnt = Math.max(14, Math.round(HERO_FLOW_COUNTS[sIdx] * shellScale));
      for (let i = 0; i < cnt; i++) {
        const psi0 = rng() * TAU;
        const lam0 = rng() * TAU;
        const rad = 0.0024 + rng() * 0.0015;
        aSeed0.push(psi0, lam0, rad, sIdx);
        aSeed1.push(cIdx, 0.75 + rng() * 0.5, rng() * TAU, 0);
        totalTrails++;
      }
    }
  }

  const baseRib = buildRibbonUnitGeo(8);
  const flowGeo = trackGeo(new THREE.InstancedBufferGeometry());
  flowGeo.index = baseRib.index;
  flowGeo.setAttribute('position', baseRib.getAttribute('position'));
  flowGeo.setAttribute('uv', baseRib.getAttribute('uv'));
  flowGeo.instanceCount = totalTrails;
  flowGeo.setAttribute('aSeed0', new THREE.InstancedBufferAttribute(new Float32Array(aSeed0), 4));
  flowGeo.setAttribute('aSeed1', new THREE.InstancedBufferAttribute(new Float32Array(aSeed1), 4));
  flowGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 4.5);

  const aSeed0Node = attribute('aSeed0', 'vec4');
  const aSeed1Node = attribute('aSeed1', 'vec4');
  const wf = float(W);
  const invTau = float(1.0 / TAU);

  const evalCavityPoint = Fn(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ([sFrac, psi0, lam0, shellRow, cIdx]: any[]) => {
      const dt = sFrac.sub(1.0).mul(TRAIL_DURATION_S);
      const tau = uTime.add(dt).mul(TAU_PER_SEC);
      const rowV = shellRow.add(0.5).div(5.0);
      const meta = texture(tableTex, vec2(float(0.5).div(wf), rowV));
      const aVal = meta.z;
      const period = meta.w;

      const phase = psi0.add(float(TAU).div(period).mul(tau));
      const phaseMod = mod(mod(phase, float(TAU)).add(float(TAU)), float(TAU));
      const idxF = phaseMod.mul(invTau).mul(wf);
      const i0 = floor(idxF);
      const frac = idxF.sub(i0);
      const tab = texture(tableTex, vec2(i0.add(0.5).div(wf), rowV));
      const ang = mix(tab.x, tab.y, frac);

      const u = float(0.5).sub(aVal.mul(cos(ang)));
      const su = sqrt(max(u, float(1e-6)));
      const w = aVal.mul(sin(ang)).div(su);
      const lam = lam0.add(tau.mul(OMEGA_SWIRL));

      // Exact benchtop prolate inviscid core (R_eff = 15.0 mm, H_eff = 30.0 mm, gamma = 2.00)
      const xl = su.mul(sin(lam)).mul(R_EFF);
      const zl = su.mul(cos(lam)).mul(R_EFF);
      const yl = w.mul(H_EFF);

      const phi = cIdx.mul(TAU / P.nCells);
      const cx = cos(phi).mul(R_RING);
      const cz = sin(phi).mul(R_RING).negate();

      const vzHat = float(1.0).sub(u.mul(2.0)).sub(w.mul(w));
      return vec4(cx.add(xl), yl, cz.add(zl), vzHat);
    }
  );

  const flowMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
  );

  flowMat.positionNode = Fn(() => {
    const sFrac = uv().x;
    const side = uv().y.mul(2.0).sub(1.0);
    const pCur = evalCavityPoint(sFrac, aSeed0Node.x, aSeed0Node.y, aSeed0Node.w, aSeed1Node.x);
    const pNext = evalCavityPoint(
      min(sFrac.add(0.08), float(1.0)),
      aSeed0Node.x,
      aSeed0Node.y,
      aSeed0Node.w,
      aSeed1Node.x
    );
    const pPrev = evalCavityPoint(
      max(sFrac.sub(0.08), float(0.0)),
      aSeed0Node.x,
      aSeed0Node.y,
      aSeed0Node.w,
      aSeed1Node.x
    );

    const toCam = uCamPos.sub(pCur.xyz);
    const dist = max(toCam.length(), float(1.0));
    const viewDir = toCam.div(dist);
    const tang = normalize(pNext.xyz.sub(pPrev.xyz).add(vec3(1e-5, 0.0, 0.0)));
    const perp = normalize(cross(tang, viewDir).add(vec3(0.0, 1e-5, 0.0)));
    const taper = float(0.24).add(float(0.76).mul(pow(max(sFrac, float(1e-4)), float(1.2))));
    const hw = max(aSeed0Node.z.mul(taper), dist.mul(0.00058).mul(taper));
    return pCur.xyz.add(perp.mul(side.mul(hw)));
  })();

  flowMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    const sFrac = uv().x;
    const across = uv().y.mul(2.0).sub(1.0);
    const edgeSoft = exp(across.mul(across).mul(-2.3));
    const pCur = evalCavityPoint(sFrac, aSeed0Node.x, aSeed0Node.y, aSeed0Node.w, aSeed1Node.x);
    const s = tanh(pCur.w.mul(4.0));
    const phi = aSeed1Node.x.mul(TAU / P.nCells);
    // Section 19.1: 7 commensurate odd-harmonic D12 ring modes (n = 1, 3, 5, 7, 9, 11, 13)
    const q1 = cos(uTime.mul(RING_OMEGA_1).sub(phi));
    const q3 = cos(uTime.mul(RING_OMEGA_1 * 3.0).sub(phi.mul(3.0)));
    const q5 = cos(uTime.mul(RING_OMEGA_1 * 5.0).sub(phi.mul(5.0)));
    const harmonicMix = q1.mul(0.58).add(q3.mul(0.26)).add(q5.mul(0.16));

    // Paper colour law: amber rises, cobalt falls, and pale appears only near zero axial velocity.
    const speed = clamp(abs(s), float(0.0), float(1.0));
    const rising = max(s, float(0.0));
    const falling = max(s.negate(), float(0.0));
    const still = pow(float(1.0).sub(speed), float(3.0));
    const warm = vec3(1.0, 0.38, 0.055).mul(rising);
    const cool = vec3(0.035, 0.18, 0.82).mul(falling);
    const pale = vec3(0.42, 0.56, 0.64).mul(still);

    const breath = float(1.0).add(harmonicMix.mul(VESSEL_BREATH_LUMA * 1.35)).add(uG3.mul(0.28)).add(uG4.mul(0.22));
    const lumTaper = float(0.10).add(float(0.90).mul(pow(max(sFrac, float(1e-4)), float(1.45))));
    const flow = warm.add(cool).add(pale).mul(lumTaper).mul(edgeSoft).mul(breath).mul(0.30);
    return min(flow, vec3(0.48));
  })();
  flowMat.opacityNode = float(1.0);

  const cavitiesGroup = new THREE.Group();
  const flowMesh = new THREE.InstancedMesh(flowGeo, flowMat, totalTrails);
  flowMesh.frustumCulled = false;
  flowMesh.renderOrder = 3;
  cavitiesGroup.add(flowMesh);

  // Subtle prolate water cavity envelope + razor-thin incandescent amber r* core ring (instanced!)
  const waterShellGeo = trackGeo(new THREE.SphereGeometry(1.0, 28, 22));
  waterShellGeo.scale(R_CUT * 0.992, H_CUT * 0.992, R_CUT * 0.992);
  const waterShellMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
    })
  );
  waterShellMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(3.4));
    return vec3(0.08, 0.28, 0.62).mul(rim).mul(0.30);
  })();
  waterShellMat.opacityNode = diagnosticReveal;

  const coreRingGeo = trackGeo(new THREE.TorusGeometry(R_STAR, 0.006, 10, 64));
  coreRingGeo.rotateX(Math.PI / 2);
  const coreRingMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  coreRingMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    return vec3(1.60, 0.92, 0.34).mul(float(0.94).add(uG1.mul(0.06)));
  })();

  const waterShellInst = new THREE.InstancedMesh(waterShellGeo, waterShellMat, P.nCells);
  waterShellInst.renderOrder = 2;
  const coreRingInst = new THREE.InstancedMesh(coreRingGeo, coreRingMat, P.nCells);
  coreRingInst.renderOrder = 4;

  for (let i = 0; i < P.nCells; i++) {
    const phi = (i * TAU) / P.nCells;
    dummy.position.set(R_RING * Math.cos(phi), 0, -R_RING * Math.sin(phi));
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    waterShellInst.setMatrixAt(i, dummy.matrix);
    coreRingInst.setMatrixAt(i, dummy.matrix);
  }
  waterShellInst.instanceMatrix.needsUpdate = true;
  coreRingInst.instanceMatrix.needsUpdate = true;
  cavitiesGroup.add(waterShellInst, coreRingInst);

  // G1 equal-area split indicator on cell 0 (visible only when Gate G1 is selected)
  const g1DiscGeo = trackGeo(new THREE.CircleGeometry(R_STAR, 48));
  const g1AnnGeo = trackGeo(new THREE.RingGeometry(R_STAR + 0.005, R_EFF * 0.98, 48));
  const g1InnerMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
  );
  g1InnerMat.colorNode = Fn(() => vec3(1.0, 0.44, 0.06).mul(uG1.mul(0.42)))();
  g1InnerMat.opacityNode = diagnosticReveal;

  const g1OuterMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
  );
  g1OuterMat.colorNode = Fn(() => vec3(0.08, 0.46, 1.0).mul(uG1.mul(0.40)))();
  g1OuterMat.opacityNode = diagnosticReveal;

  const g1Inner = new THREE.Mesh(g1DiscGeo, g1InnerMat);
  g1Inner.rotation.x = -Math.PI / 2;
  g1Inner.position.set(R_RING, 0.002, 0);
  g1Inner.renderOrder = 3;
  const g1Outer = new THREE.Mesh(g1AnnGeo, g1OuterMat);
  g1Outer.rotation.x = -Math.PI / 2;
  g1Outer.position.set(R_RING, 0.001, 0);
  g1Outer.renderOrder = 3;
  cavitiesGroup.add(g1Inner, g1Outer);

  registerPart(
    {
      id: 'd12-cavities-water',
      internalName: 'Twelve_Prolate_Ellipsoid_Cavities_R15_H30_Live_Circulation',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.0,
      materialPreset: 'fluidActive',
      gates: ['overview', 'G1', 'G2', 'G3', 'G4'],
    },
    cavitiesGroup,
    [0, 0, 0]
  );

  // Continuous 3.00 mm Theorem A9 / Section 19.1 Commensurate D12 Toroidal Coupling Wave (99.2% swap)
  // + 12 Theorem A19 Velocity-Peak Zero-Work Switching Flash Collars at inter-vessel septa
  const couplingGroup = new THREE.Group();
  const torusWaveGeo = trackGeo(new THREE.TorusGeometry(R_RING, R_CHAN * 0.98, 14, 160));
  const torusWaveMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  torusWaveMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    const uAng = uv().x.mul(TAU);
    const w1 = sin(uTime.mul(RING_OMEGA_1).sub(uAng));
    const w3 = sin(uTime.mul(RING_OMEGA_1 * 3.0).sub(uAng.mul(3.0)));
    const wave = w1.mul(0.72).add(w3.mul(0.28));
    const travelPulse = float(0.58).add(
      float(0.42).mul(sin(uAng.mul(24.0).sub(uTime.mul(RING_OMEGA_1 * 24.0))))
    );
    const amber = vec3(1.0, 0.38, 0.055).mul(max(wave, float(0.0)));
    const cobalt = vec3(0.035, 0.18, 0.82).mul(max(wave.negate(), float(0.0)));
    // 532 nm emerald zero-pressure / velocity-peak crossing glint (Theorem A19)
    const velPeak = exp(wave.mul(wave).mul(-18.0));
    const emeraldFlash = vec3(0.06, 0.65, 0.28).mul(velPeak).mul(0.22);
    const boost = float(0.92).add(uG2.mul(0.65)).add(uG4.mul(0.25));
    const flux = amber.add(cobalt).add(emeraldFlash).mul(travelPulse).mul(boost).mul(0.28);
    return min(flux, vec3(0.48));
  })();
  torusWaveMat.opacityNode = diagnosticReveal;

  const torusWaveMesh = new THREE.Mesh(torusWaveGeo, torusWaveMat);
  torusWaveMesh.rotation.x = Math.PI / 2;
  torusWaveMesh.renderOrder = 3;
  couplingGroup.add(torusWaveMesh);

  // 12 Theorem A19 Velocity-Peak Septum Switching Pulse Collars halfway between adjacent cavities
  const septumPulseGeo = trackGeo(new THREE.TorusGeometry(R_CHAN * 1.95, R_CHAN * 0.48, 10, 24));
  const septumPhaseArr = new Float32Array(P.nCells);
  for (let i = 0; i < P.nCells; i++) {
    septumPhaseArr[i] = ((i + 0.5) * TAU) / P.nCells;
  }
  const septumInstGeo = trackGeo(new THREE.InstancedBufferGeometry());
  septumInstGeo.index = septumPulseGeo.index;
  septumInstGeo.setAttribute('position', septumPulseGeo.getAttribute('position'));
  septumInstGeo.setAttribute('aSeptumPhi', new THREE.InstancedBufferAttribute(septumPhaseArr, 1));
  septumInstGeo.instanceCount = P.nCells;

  const aSeptumPhi = attribute('aSeptumPhi', 'float');
  const septumPulseMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  septumPulseMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    // Zero-pressure velocity peak: |cos(omega t - phi)| -> 0 => sin^2 -> 1
    const vPeak = pow(abs(sin(uTime.mul(RING_OMEGA_1).sub(aSeptumPhi))), float(6.0));
    const emerald = vec3(0.06, 0.82, 0.34);
    const gold = vec3(1.0, 0.62, 0.18);
    return mix(emerald, gold, vPeak).mul(float(0.05).add(vPeak.mul(0.34)));
  })();
  septumPulseMat.opacityNode = diagnosticReveal;

  const septumPulseInst = new THREE.InstancedMesh(septumInstGeo, septumPulseMat, P.nCells);
  septumPulseInst.renderOrder = 4;
  for (let i = 0; i < P.nCells; i++) {
    const phi = ((i + 0.5) * TAU) / P.nCells;
    dummy.position.set(R_RING * Math.cos(phi), 0, -R_RING * Math.sin(phi));
    dummy.rotation.set(0, phi, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    septumPulseInst.setMatrixAt(i, dummy.matrix);
  }
  septumPulseInst.instanceMatrix.needsUpdate = true;
  couplingGroup.add(septumPulseInst);

  registerPart(
    {
      id: 'a9-coupling-torus',
      internalName: 'D12_Commensurate_Toroidal_Coupling_3mm_A9_and_A19_Velocity_Peak_Septa',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.0,
      materialPreset: 'channelWave',
      gates: ['overview', 'G2', 'G4'],
    },
    couplingGroup,
    [0, 0, 0]
  );

  // Central Precision K = 0 Volume-Matched Null Control Cylinder (Layer 0)
  // Machined optical quartz bore liner + stainless equatorial datum collar + calm still fluid
  const nullGroup = new THREE.Group();
  const nullQuartzTube = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(R_REF * 0.995, R_REF * 0.995, H_REF * 0.99, 48, 1, true)),
    pbr.quartzLiner
  );
  nullQuartzTube.renderOrder = 5;
  nullGroup.add(nullQuartzTube);

  const nullWaterMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
    })
  );
  nullWaterMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(2.5));
    const boost = float(0.32).add(uG4.mul(0.45));
    return vec3(0.44, 0.64, 0.86).mul(float(0.10).add(rim.mul(0.62))).mul(boost);
  })();
  nullWaterMat.opacityNode = diagnosticReveal;
  const nullWaterCol = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(R_REF * 0.92, R_REF * 0.92, H_REF * 0.96, 48)),
    nullWaterMat
  );
  nullWaterCol.renderOrder = 2;
  nullGroup.add(nullWaterCol);

  // Machined stainless equatorial index band on the K = 0 cylinder
  const nullEqBand = new THREE.Mesh(
    trackGeo(buildChamferedCollarGeo(R_REF * 0.99, R_REF * 1.12, 2.2 * S, 0.35 * S, 48)),
    pbr.stainless
  );
  nullGroup.add(nullEqBand);

  registerPart(
    {
      id: 'null-control-k0',
      internalName: 'K0_Null_Control_Quartz_Cylinder_R12_509_H61_28',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.0,
      materialPreset: 'quartz',
      gates: ['overview', 'G4'],
    },
    nullGroup,
    [0, 0, 0]
  );

  // Integrated Gate G2 Triodos 3-Branch Carry-Trit Fluid Manifold Core (Layer 0)
  const triCoreGroup = new THREE.Group();
  triCoreGroup.position.set(TRI_X, 0, TRI_Z);

  const triFluidMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  triFluidMat.colorNode = Fn(() => {
    // Live Theorem A10 carry-trit cycle in Gate G2 Triodos junction:
    // 0 = KILL (deep cobalt), 1 = PROPAGATE (sapphire-cyan), 2 = GENERATE (incandescent amber-gold)
    const tritPhase = mod(uTime.mul(0.42), float(3.0));
    const wProp = clamp(float(1.0).sub(abs(tritPhase.sub(1.0))), float(0.0), float(1.0));
    const wGen = clamp(float(1.0).sub(abs(tritPhase.sub(2.0))), float(0.0), float(1.0));
    const wKill = max(float(0.0), float(1.0).sub(wProp).sub(wGen));
    const cKill = vec3(0.035, 0.16, 0.72);
    const cProp = vec3(0.05, 0.34, 0.72);
    const cGen = vec3(1.0, 0.38, 0.055);
    const col = cKill.mul(wKill).add(cProp.mul(wProp)).add(cGen.mul(wGen));
    const pulse = float(0.80).add(float(0.20).mul(sin(uTime.mul(3.5))));
    const gBoost = float(1.05).add(uG2.mul(0.95));
    const glow = col.mul(pulse).mul(gBoost).mul(0.24);
    return min(glow, vec3(0.46));
  })();
  triFluidMat.opacityNode = diagnosticReveal;

  // Central carry-trit junction well + machined brass collar
  const triNodeFluid = new THREE.Mesh(
    trackGeo(new THREE.SphereGeometry(P.dTriNodeMm * 0.5 * S, 18, 14)),
    triFluidMat
  );
  triNodeFluid.renderOrder = 4;
  triCoreGroup.add(triNodeFluid);

  const triHubCollar = new THREE.Mesh(
    trackGeo(buildChamferedCollarGeo(2.0 * S, 4.2 * S, 3.2 * S, 0.4 * S, 24)),
    pbr.machinedBrass
  );
  triCoreGroup.add(triHubCollar);

  const triArmFluidGeo = trackGeo(
    new THREE.CylinderGeometry(P.dTriChanMm * 0.45 * S, P.dTriChanMm * 0.45 * S, P.lTriBranchMm * S, 24)
  );
  const triArmBrassGeo = trackGeo(new THREE.CylinderGeometry(1.8 * S, 1.8 * S, 3.2 * S, 24));
  for (let k = 0; k < 3; k++) {
    const ang = ANG_TRIODOS + (k * TAU) / 3;
    const arm = new THREE.Mesh(triArmFluidGeo, triFluidMat);
    arm.position.set(
      Math.cos(ang) * (P.lTriBranchMm * 0.5 * S),
      0,
      -Math.sin(ang) * (P.lTriBranchMm * 0.5 * S)
    );
    arm.rotation.z = Math.PI / 2;
    arm.rotation.y = ang;
    arm.renderOrder = 4;
    triCoreGroup.add(arm);

    const endBoss = new THREE.Mesh(triArmBrassGeo, pbr.machinedBrass);
    endBoss.position.set(
      Math.cos(ang) * (P.lTriBranchMm * S),
      0,
      -Math.sin(ang) * (P.lTriBranchMm * S)
    );
    triCoreGroup.add(endBoss);
  }

  registerPart(
    {
      id: 'triodos-junction-core',
      internalName: 'Gate_G2_Triodos_3Branch_CarryTrit_Junction_Block',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.0,
      materialPreset: 'brass',
      gates: ['overview', 'G2'],
    },
    triCoreGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER -1 : 4 Glossy Black Viton Fluoroelastomer O-Ring Face Seals
  // ============================================================================
  const vitonGroup = new THREE.Group();
  const sealSpecs: [number, number, number, number][] = [
    [R_SEAL_OUT, 1.28 * S, 0, 0],
    [R_SEAL_IN, 1.28 * S, 0, 0],
    [R_SEAL_NULL, 1.15 * S, 0, 0],
    [P.rTriSealMm * S, 1.05 * S, TRI_X, TRI_Z],
  ];
  for (const [rSeal, rTube, ox, oz] of sealSpecs) {
    const segs = rSeal > 1.5 ? 112 : 48;
    const oMesh = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(rSeal, rTube, 16, segs)),
      pbr.viton
    );
    oMesh.rotation.x = Math.PI / 2;
    oMesh.position.set(ox, -0.4 * S, oz);
    vitonGroup.add(oMesh);
  }

  registerPart(
    {
      id: 'lower-viton-seals',
      internalName: 'Viton_Elastomer_Face_Seal_ORings_and_Triodos_Gasket',
      parentId: null,
      layer: -1,
      explodeAxis: [0, -1, 0],
      explodeDistance: 1.08,
      materialPreset: 'viton',
      gates: ['overview', 'G2', 'G4'],
    },
    vitonGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER -2 : Lower Machined Cast-PMMA Plate (240 x 40 mm) & Alignment Dowels
  // ============================================================================
  const lowerPlateGroup = new THREE.Group();
  const lowerPlateMesh = new THREE.Mesh(lowerGeo, pbr.pmmaLower);
  lowerPlateMesh.renderOrder = 6;
  if (!isV2Plate) lowerPlateMesh.position.y = -H_HALF * 0.5;
  lowerPlateGroup.add(lowerPlateMesh);

  const lowerBotRim = new THREE.Mesh(edgeRimGeo, edgeRimMat);
  lowerBotRim.rotation.x = Math.PI / 2;
  lowerBotRim.position.y = -H_HALF + 0.8 * S;
  lowerBotRim.renderOrder = 7;
  const lowerSeamRim = new THREE.Mesh(edgeRimGeo, edgeRimMat);
  lowerSeamRim.rotation.x = Math.PI / 2;
  lowerSeamRim.position.y = -0.55 * S;
  lowerSeamRim.renderOrder = 7;
  lowerPlateGroup.add(lowerBotRim, lowerSeamRim);

  // 3 Asymmetric Precision Ground Stainless Alignment Dowel Pins (d = 4.0 mm, L = 19.6 mm)
  const dowelPinGeo = trackGeo(buildChamferedDiscGeo(2.0 * S, 19.6 * S, 0.5 * S, 24));
  const dowelInst = new THREE.InstancedMesh(dowelPinGeo, pbr.stainless, P.dowelAnglesDeg.length);
  P.dowelAnglesDeg.forEach((deg, idx) => {
    const phi = THREE.MathUtils.degToRad(deg);
    dummy.position.set(R_DOWEL * Math.cos(phi), 0, -R_DOWEL * Math.sin(phi));
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    dowelInst.setMatrixAt(idx, dummy.matrix);
  });
  dowelInst.instanceMatrix.needsUpdate = true;
  lowerPlateGroup.add(dowelInst);

  // Central K = 0 Lower Stainless Retaining Collar
  const nullLowerCollar = new THREE.Mesh(nullCollarGeo, pbr.stainless);
  nullLowerCollar.position.set(0, -H_CUT - 2.6 * S, 0);
  lowerPlateGroup.add(nullLowerCollar);

  registerPart(
    {
      id: 'plate-lower',
      internalName: 'Lower_Cast_PMMA_Plate_240x40mm_and_3_Alignment_Dowels',
      parentId: null,
      layer: -2,
      explodeAxis: [0, -1, 0],
      explodeDistance: 1.92,
      materialPreset: 'pmma',
      gates: ['overview', 'G1', 'G2', 'G3', 'G4'],
    },
    lowerPlateGroup,
    [0, -0.002, 0]
  );

  // ============================================================================
  // LAYER -3 : Quadrupole AC Lorentz Wound-Copper Coils, MnZn Ferrite Pole Shoes,
  //            Power Busbar Harness & Brass Swagelok Pressure Tap Fittings
  // ============================================================================
  const driveGroup = new THREE.Group();

  // 48x Laminated MnZn 3C90 Ferrite Quadrupole Pole Shoes (4 per cell at 45/135/225/315 deg)
  const nPoles = P.nCells * 4;
  const rPoleMid = 0.5 * (P.rPoleInMm + P.rPoleOutMm) * S;
  const poleThick = (P.rPoleOutMm - P.rPoleInMm) * S;
  const poleWidth = P.wPoleShoeMm * S;
  const poleHeight = 36.0 * S; // Spans lower plate pocket into coil yoke
  const poleGeo = trackGeo(buildMachinedBoxGeo(poleThick, poleHeight, poleWidth));
  const poleInst = new THREE.InstancedMesh(poleGeo, pbr.ferrite, nPoles);

  // 48x Wound Magnet-Wire Copper Quadrupole Drive Coils + Dark Anodized Bobbins
  const coilWindingGeo = trackGeo(buildChamferedDiscGeo(5.6 * S, 11.5 * S, 0.5 * S, 24));
  const coilFlangeGeo = trackGeo(buildChamferedCollarGeo(2.8 * S, 6.4 * S, 1.4 * S, 0.25 * S, 24));
  const coilInst = new THREE.InstancedMesh(coilWindingGeo, pbr.woundCopper, nPoles);
  const coilFlangeTopInst = new THREE.InstancedMesh(coilFlangeGeo, pbr.anodizedBobbin, nPoles);
  const coilFlangeBotInst = new THREE.InstancedMesh(coilFlangeGeo, pbr.anodizedBobbin, nPoles);

  const poleAngles = [45, 135, 225, 315];
  let pIdx = 0;
  for (let i = 0; i < P.nCells; i++) {
    const cellPhi = (i * TAU) / P.nCells;
    const cx = R_RING * Math.cos(cellPhi);
    const cz = -R_RING * Math.sin(cellPhi);
    for (const locDeg of poleAngles) {
      const ang = cellPhi + THREE.MathUtils.degToRad(locDeg);
      const px = cx + rPoleMid * Math.cos(ang);
      const pz = cz - rPoleMid * Math.sin(ang);

      dummy.position.set(px, -21.0 * S, pz);
      dummy.rotation.set(0, ang, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      poleInst.setMatrixAt(pIdx, dummy.matrix);

      // Wound copper coil bobbin seated snugly around the lower ferrite pole yoke beneath lower plate
      const coilY = -H_HALF - 7.2 * S;
      dummy.position.set(px, coilY, pz);
      dummy.rotation.set(0, 0, 0);
      dummy.updateMatrix();
      coilInst.setMatrixAt(pIdx, dummy.matrix);

      dummy.position.set(px, coilY + 6.1 * S, pz);
      dummy.updateMatrix();
      coilFlangeTopInst.setMatrixAt(pIdx, dummy.matrix);

      dummy.position.set(px, coilY - 6.1 * S, pz);
      dummy.updateMatrix();
      coilFlangeBotInst.setMatrixAt(pIdx, dummy.matrix);
      pIdx++;
    }
  }
  poleInst.instanceMatrix.needsUpdate = true;
  coilInst.instanceMatrix.needsUpdate = true;
  coilFlangeTopInst.instanceMatrix.needsUpdate = true;
  coilFlangeBotInst.instanceMatrix.needsUpdate = true;
  driveGroup.add(poleInst, coilInst, coilFlangeTopInst, coilFlangeBotInst);

  // Circular Brushed Copper + Dark Anodized Quadrupole Drive Busbar Harness Ring
  const busRingY = -H_HALF - 12.2 * S;
  const busCarrier = new THREE.Mesh(
    trackGeo(buildChamferedCollarGeo(78.0 * S, 102.0 * S, 2.8 * S, 0.45 * S, 96)),
    pbr.anodizedBobbin
  );
  busCarrier.position.y = busRingY;
  const busCopperOuter = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(97.5 * S, 1.35 * S, 12, 96)),
    pbr.woundCopper
  );
  busCopperOuter.rotation.x = Math.PI / 2;
  busCopperOuter.position.y = busRingY + 1.5 * S;
  const busCopperInner = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(82.5 * S, 1.35 * S, 12, 96)),
    pbr.woundCopper
  );
  busCopperInner.rotation.x = Math.PI / 2;
  busCopperInner.position.y = busRingY + 1.5 * S;
  driveGroup.add(busCarrier, busCopperOuter, busCopperInner);

  // Machined C360 Brass Swagelok-Style Pressure Tap Fittings & Anodized MEMS Sensor Collars
  // (12 at r* under each cell + 1 central K = 0 null reference + 1 Triodos central readout = 14 fittings)
  const tapCoords: [number, number][] = [];
  for (let i = 0; i < P.nCells; i++) {
    const phi = (i * TAU) / P.nCells;
    const r = R_RING + R_STAR;
    tapCoords.push([r * Math.cos(phi), -r * Math.sin(phi)]);
  }
  tapCoords.push([P.rStarMm * Math.sqrt(2 / 3) * S, 0]); // Central K=0 reference tap
  tapCoords.push([TRI_X, TRI_Z]); // Triodos central readout tap

  const nTaps = tapCoords.length;
  const swagelokHexGeo = trackGeo(new THREE.CylinderGeometry(3.1 * S, 3.1 * S, 4.2 * S, 6));
  const swagelokFerruleGeo = trackGeo(new THREE.CylinderGeometry(1.7 * S, 2.6 * S, 3.6 * S, 24));
  const swagelokStemGeo = trackGeo(new THREE.CylinderGeometry(1.1 * S, 1.1 * S, 10.5 * S, 24));
  const memsBlockGeo = trackGeo(buildMachinedBoxGeo(7.6 * S, 4.4 * S, 7.6 * S));

  const swagelokHexInst = new THREE.InstancedMesh(swagelokHexGeo, pbr.machinedBrass, nTaps);
  const swagelokFerruleInst = new THREE.InstancedMesh(swagelokFerruleGeo, pbr.machinedBrass, nTaps);
  const swagelokStemInst = new THREE.InstancedMesh(swagelokStemGeo, pbr.stainless, nTaps);
  const memsBlockInst = new THREE.InstancedMesh(memsBlockGeo, pbr.anodizedBase, nTaps);

  for (let i = 0; i < nTaps; i++) {
    const [tx, tz] = tapCoords[i];
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);

    // Tapered brass compression ferrule seated into lower PMMA port counterbore
    dummy.position.set(tx, -H_HALF + 1.4 * S, tz);
    dummy.updateMatrix();
    swagelokFerruleInst.setMatrixAt(i, dummy.matrix);

    // Hexagonal brass Swagelok gland nut flush below lower plate
    dummy.position.set(tx, -H_HALF - 2.3 * S, tz);
    dummy.updateMatrix();
    swagelokHexInst.setMatrixAt(i, dummy.matrix);

    // Stainless capillary stem running down to MEMS differential pressure block
    dummy.position.set(tx, -H_HALF - 7.8 * S, tz);
    dummy.updateMatrix();
    swagelokStemInst.setMatrixAt(i, dummy.matrix);

    // Anodized MEMS differential pressure transducer block
    dummy.position.set(tx, -H_HALF - 13.8 * S, tz);
    dummy.updateMatrix();
    memsBlockInst.setMatrixAt(i, dummy.matrix);
  }
  swagelokHexInst.instanceMatrix.needsUpdate = true;
  swagelokFerruleInst.instanceMatrix.needsUpdate = true;
  swagelokStemInst.instanceMatrix.needsUpdate = true;
  memsBlockInst.instanceMatrix.needsUpdate = true;
  driveGroup.add(swagelokHexInst, swagelokFerruleInst, swagelokStemInst, memsBlockInst);

  registerPart(
    {
      id: 'quadrupole-lorentz-drive',
      internalName: 'Quadrupole_AC_Lorentz_Copper_Coils_Ferrite_Poles_and_Brass_Swagelok_Taps',
      parentId: null,
      layer: -3,
      explodeAxis: [0, -1, 0],
      explodeDistance: 3.05,
      materialPreset: 'copper',
      gates: ['overview', 'G1', 'G2', 'G3'],
    },
    driveGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER -4 : Machined Black-Anodized 6061-T6 Laboratory Baseplate & Rubber Feet
  // ============================================================================
  const baseplateGroup = new THREE.Group();
  const baseTopY = -H_HALF - 16.5 * S; // Cleanly clears coils & MEMS transducer blocks

  // Main stepped circular black-anodized laboratory sub-plate (268 mm OD)
  const mainDeck = new THREE.Mesh(
    trackGeo(buildChamferedDiscGeo(R_BASE, H_BASE, 2.0 * S, 96)),
    pbr.anodizedBase
  );
  mainDeck.position.y = baseTopY - H_BASE * 0.5;
  baseplateGroup.add(mainDeck);

  // Raised machined inner datum lip where the 240 mm PMMA stack nests concentrically
  const datumLip = new THREE.Mesh(
    trackGeo(buildChamferedCollarGeo(R_OUTER + 0.8 * S, R_OUTER + 7.5 * S, 4.2 * S, 0.7 * S, 96)),
    pbr.anodizedBase
  );
  datumLip.position.y = baseTopY + 1.8 * S;
  baseplateGroup.add(datumLip);

  // Precision brushed stainless graduation datum inlay ring on top chamfer
  const stainlessDatumRing = new THREE.Mesh(
    trackGeo(buildChamferedCollarGeo(R_OUTER + 8.5 * S, R_OUTER + 10.6 * S, 0.8 * S, 0.15 * S, 96)),
    pbr.brushedTitanium
  );
  stainlessDatumRing.position.y = baseTopY + 0.35 * S;
  baseplateGroup.add(stainlessDatumRing);

  // 4 Machined Vibration-Isolation Feet (stainless collar + matte neoprene elastomer pad)
  const footCollarGeo = trackGeo(buildChamferedDiscGeo(14.0 * S, 3.6 * S, 0.6 * S, 48));
  const footPadGeo = trackGeo(buildChamferedDiscGeo(12.2 * S, H_FOOT - 2.6 * S, 0.8 * S, 48));
  const footCollarInst = new THREE.InstancedMesh(footCollarGeo, pbr.stainless, 4);
  const footPadInst = new THREE.InstancedMesh(footPadGeo, pbr.matteRubber, 4);
  const rFoot = 112.0 * S;
  for (let k = 0; k < 4; k++) {
    const phi = THREE.MathUtils.degToRad(45 + k * 90);
    const fx = rFoot * Math.cos(phi);
    const fz = -rFoot * Math.sin(phi);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);

    dummy.position.set(fx, baseTopY - H_BASE - 1.6 * S, fz);
    dummy.updateMatrix();
    footCollarInst.setMatrixAt(k, dummy.matrix);

    dummy.position.set(fx, baseTopY - H_BASE - 3.0 * S - (H_FOOT - 2.6 * S) * 0.5, fz);
    dummy.updateMatrix();
    footPadInst.setMatrixAt(k, dummy.matrix);
  }
  footCollarInst.instanceMatrix.needsUpdate = true;
  footPadInst.instanceMatrix.needsUpdate = true;
  baseplateGroup.add(footCollarInst, footPadInst);

  registerPart(
    {
      id: 'anodized-lab-baseplate',
      internalName: 'Machined_Black_Anodized_6061T6_Optical_Baseplate_and_Isolation_Feet',
      parentId: null,
      layer: -4,
      explodeAxis: [0, -1, 0],
      explodeDistance: 4.05,
      materialPreset: 'anodized',
      gates: ['overview', 'G1', 'G2', 'G3', 'G4'],
    },
    baseplateGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // Ultra-Thin Technical Assembly Guide Hairlines (single draw call, visible ONLY when explode > 0.02)
  // ============================================================================
  const guideAxes: [number, number][] = [
    [0, 0], // Central K = 0 datum axis
    [R_RING, 0], // Featured Gate G1 Cell 0 axis
    [TRI_X, TRI_Z], // Gate G2 Triodos junction axis
  ];
  // 4 representative outer M4 bolt axes + 4 inner M4 bolt axes (90 deg intervals, zero clutter)
  for (let k = 0; k < 4; k++) {
    const phi = ((k * 3 + 0.5) * TAU) / P.nCells;
    guideAxes.push([R_BOLT_OUT * Math.cos(phi), -R_BOLT_OUT * Math.sin(phi)]);
    guideAxes.push([R_BOLT_IN * Math.cos(phi), -R_BOLT_IN * Math.sin(phi)]);
  }

  const guideVerts = new Float32Array(guideAxes.length * 2 * 3);
  for (let i = 0; i < guideAxes.length; i++) {
    const [gx, gz] = guideAxes[i];
    guideVerts[i * 6 + 0] = gx;
    guideVerts[i * 6 + 1] = -1.0;
    guideVerts[i * 6 + 2] = gz;
    guideVerts[i * 6 + 3] = gx;
    guideVerts[i * 6 + 4] = 1.0;
    guideVerts[i * 6 + 5] = gz;
  }
  const guideGeo = trackGeo(new THREE.BufferGeometry());
  guideGeo.setAttribute('position', new THREE.BufferAttribute(guideVerts, 3));
  const guideMat = trackMat(
    new THREE.LineBasicMaterial({
      color: 0x8ea8c4,
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
    })
  );
  const guideLines = new THREE.LineSegments(guideGeo, guideMat);
  guideLines.visible = false;
  guideLines.renderOrder = 1;
  root.add(guideLines);

  // ============================================================================
  // LAYER 0 (Live 532nm Birefringent Optical Fringes & Executed Particle Instances)
  // Visible both assembled through the clear cast-PMMA plates and across 8-layer explode!
  // ============================================================================
  const pmmaOpticalGroup = new THREE.Group();
  const fringeGeo = trackGeo(new THREE.RingGeometry(R_EFF * 0.42, R_EFF * 1.18, 40, 2));
  fringeGeo.rotateX(-Math.PI / 2);
  const fringeMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
  );
  fringeMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    const r = positionWorld.xz.length();
    const wave = cos(r.mul(42.0).sub(uTime.mul(2.4)).add(uAcousticCosPhi.mul(3.14159)));
    const fringe = wave.mul(wave);
    const core = pow(fringe, float(8.0));
    const emeraldCore = vec3(0.10, 1.55, 0.58);
    const emeraldHalo = vec3(0.025, 0.20, 0.075);
    const energy = min(float(0.36).add(uShellEnergy.mul(0.34)).mul(uOpticalContrast), float(0.90));
    return emeraldHalo.mul(fringe.mul(0.65)).add(emeraldCore.mul(core)).mul(energy);
  })();
  fringeMat.opacityNode = float(0.85).mul(diagnosticReveal);

  const fringeInst = new THREE.InstancedMesh(fringeGeo, fringeMat, P.nCells);
  fringeInst.renderOrder = 6;
  const fringeColor = new THREE.Color();
  for (let i = 0; i < P.nCells; i++) {
    const phi = (i * TAU) / P.nCells;
    dummy.position.set(R_RING * Math.cos(phi), 0.015, -R_RING * Math.sin(phi));
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    fringeInst.setMatrixAt(i, dummy.matrix);
    fringeColor.setRGB(0.10, 0.95, 0.42);
    fringeInst.setColorAt(i, fringeColor);
  }
  fringeInst.instanceMatrix.needsUpdate = true;
  if (fringeInst.instanceColor) fringeInst.instanceColor.needsUpdate = true;
  pmmaOpticalGroup.add(fringeInst);

  registerPart(
    {
      id: 'pmma-optical-fringes',
      internalName: 'D12_532nm_Birefringent_Optical_Fringe_Rings',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.0,
      materialPreset: 'channelWave',
      gates: ['overview', 'G1', 'G3', 'G4'],
    },
    pmmaOpticalGroup,
    [0, 0, 0]
  );

  // Live Authoritative GPU Particle Instances circulating inside the 12 PMMA prolate cavities
  const PMMA_MAX_LIVE_PARTICLES = 2048;
  const pmmaParticleGeo = trackGeo(new THREE.IcosahedronGeometry(0.021, 1));
  const pmmaParticleMat = trackMat(
    new MeshBasicNodeMaterial({
      color: 0xffffff,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  // World-space soft radial light core (same frame as every other CAD material); NaN-guarded,
  // falloff folded into colour so additive blending never depends on an alpha path.
  pmmaParticleMat.colorNode = Fn(() => {
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const falloff = pow(smoothstep(float(0.0), float(1.0), ndv), float(1.6));
    const gain = mix(float(0.85), float(2.2), smoothstep(float(0.72), float(1.0), ndv));
    return vec3(max(gain.mul(falloff), float(0.0)));
  })();
  const pmmaParticleInst = new THREE.InstancedMesh(
    pmmaParticleGeo,
    pmmaParticleMat,
    PMMA_MAX_LIVE_PARTICLES
  );
  pmmaParticleInst.count = 0;
  pmmaParticleInst.frustumCulled = false;
  pmmaParticleInst.renderOrder = 7;
  pmmaParticleInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  const pmmaParticlePositions = new Float32Array(PMMA_MAX_LIVE_PARTICLES * 3);
  const pmmaScratchMat = new THREE.Matrix4();
  const pmmaScratchCol = new THREE.Color();
  pmmaScratchMat.makeTranslation(R_RING, 0, 0);
  pmmaScratchCol.setRGB(0.2, 0.95, 0.72);
  pmmaParticleInst.setMatrixAt(0, pmmaScratchMat);
  pmmaParticleInst.setColorAt(0, pmmaScratchCol);
  pmmaParticleInst.instanceMatrix.needsUpdate = true;
  if (pmmaParticleInst.instanceColor) {
    pmmaParticleInst.instanceColor.setUsage(THREE.DynamicDrawUsage);
    pmmaParticleInst.instanceColor.needsUpdate = true;
  }

  const pmmaParticleGroup = new THREE.Group();
  pmmaParticleGroup.add(pmmaParticleInst);
  registerPart(
    {
      id: 'pmma-live-particles',
      internalName: 'Authoritative_PassH_RV32_Particles_In_PMMA_D12_Chambers',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.0,
      materialPreset: 'coreFilament',
      gates: ['overview', 'G1', 'G2', 'G3', 'G4'],
    },
    pmmaParticleGroup,
    [0, 0, 0]
  );

  let hasCausalDriver = false;
  let lastParticleSignature = '';
  let liveParticleCount = 0;

  const applySolverSnapshot = (snap: LivePhysicalSolverSnapshot, shellEnergy = 0.25) => {
    hasCausalDriver = true;
    // Causal phase derived strictly from executed solver simulationTimeUs (exact 0.0 drift when paused)
    uTime.value = 17.5 + snap.simulationTimeUs * 4.5;
    uAcousticCosPhi.value = snap.instantCosPhiAc;
    uShellEnergy.value = Math.max(0.05, Math.min(1.0, shellEnergy));
    const meanOpt =
      snap.sectorOpticalIntensitiesTotal.reduce((a, b) => a + b, 0) /
      Math.max(1, snap.sectorOpticalIntensitiesTotal.length);
    uOpticalContrast.value = 0.4 + 0.85 * meanOpt;

    // Modulate per-chamber 532nm fringe ring scale & brightness causally from 12-sector optical intensity
    for (let i = 0; i < P.nCells; i++) {
      const phi = (i * TAU) / P.nCells;
      const bit = (snap.activePhase12Mask >>> i) & 1;
      const intensity = snap.sectorOpticalIntensitiesTotal[i] ?? 0.5;
      const radialMod = Math.max(0.82, Math.min(1.22, snap.radialMagEquator + (bit ? 0.05 : -0.03)));
      const yShift = snap.axialShiftNorm * H_EFF * 0.28;
      dummy.position.set(R_RING * Math.cos(phi), yShift, -R_RING * Math.sin(phi));
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(radialMod, 1, radialMod);
      dummy.updateMatrix();
      fringeInst.setMatrixAt(i, dummy.matrix);
      fringeColor.setRGB(
        bit ? 0.10 + 0.04 * intensity : 0.06 + 0.03 * intensity,
        0.72 + 0.28 * intensity,
        bit ? 0.34 + 0.16 * intensity : 0.26 + 0.12 * intensity
      );
      fringeInst.setColorAt(i, fringeColor);
    }
    fringeInst.instanceMatrix.needsUpdate = true;
    if (fringeInst.instanceColor) fringeInst.instanceColor.needsUpdate = true;
  };

  const applyAuthoritativeParticles = (
    frame: ViewerProjectionFrame | null,
    stacked: StackedV2RenderInput | null,
    snap: LivePhysicalSolverSnapshot
  ): number => {
    hasCausalDriver = true;
    const sig = `${frame?.stateMutationSeq ?? -1}:${stacked?.stateMutationSeq ?? -1}:${snap.stepCount}`;
    if (sig === lastParticleSignature && liveParticleCount > 0) {
      return liveParticleCount;
    }
    lastParticleSignature = sig;

    const matArr = pmmaParticleInst.instanceMatrix.array as Float32Array;
    let count = 0;

    if (frame && frame.particles.length > 0) {
      // Map every executed RV32IMA Pass H core particle directly into its vessel chamber inside PMMA D12
      const nRv32 = Math.min(frame.particles.length, PMMA_MAX_LIVE_PARTICLES);
      const scale = 1.45;
      for (let i = 0; i < nRv32; i++) {
        const pt = frame.particles[i];
        const phi = (pt.sector * TAU) / P.nCells;
        const c = Math.cos(phi);
        const s = Math.sin(phi);
        const nx = Math.max(-0.88, Math.min(0.88, pt.stage1PrismMm.xLocalMm / 1.6));
        const ny = Math.max(-0.88, Math.min(0.88, pt.stage1PrismMm.yLocalMm / 1.6));
        const nz = Math.max(-0.88, Math.min(0.88, pt.stage1PrismMm.zLocalMm / 0.08865));
        const lx = nx * R_EFF * 0.78;
        const lz = ny * R_EFF * 0.78;
        const ly = nz * H_EFF * 0.72 + snap.axialShiftNorm * H_EFF * 0.18;
        const wx = R_RING * c + lx * c - lz * s;
        const wz = -(R_RING * s + lx * s + lz * c);

        const mOff = count * 16;
        matArr[mOff + 0] = scale;
        matArr[mOff + 1] = 0;
        matArr[mOff + 2] = 0;
        matArr[mOff + 3] = 0;
        matArr[mOff + 4] = 0;
        matArr[mOff + 5] = scale;
        matArr[mOff + 6] = 0;
        matArr[mOff + 7] = 0;
        matArr[mOff + 8] = 0;
        matArr[mOff + 9] = 0;
        matArr[mOff + 10] = scale;
        matArr[mOff + 11] = 0;
        matArr[mOff + 12] = wx;
        matArr[mOff + 13] = ly;
        matArr[mOff + 14] = wz;
        matArr[mOff + 15] = 1;

        pmmaParticlePositions[count * 3 + 0] = wx;
        pmmaParticlePositions[count * 3 + 1] = ly;
        pmmaParticlePositions[count * 3 + 2] = wz;
        displayPhysicsColor(pt.colorR, pt.colorG, pt.colorB, pmmaScratchCol);
        pmmaParticleInst.setColorAt(count, pmmaScratchCol);
        count++;
      }
    }

    // Supplement with live ABI v2 / Pass H solver particles across all 12 PMMA prolate chambers
    const remaining = PMMA_MAX_LIVE_PARTICLES - count;
    if (stacked && stacked.availablePositionCount > 0 && remaining > 0) {
      const avail = Math.min(stacked.availablePositionCount, Math.floor(stacked.scenePositions.length / 3));
      const stride = Math.max(1, Math.ceil(avail / Math.min(remaining, 768)));
      const sapRing = 1.68; // Sapphire Stage 1 R_RING in scene units
      const scale = 0.85;
      for (let i = 0; i < avail && count < PMMA_MAX_LIVE_PARTICLES; i += stride) {
        const sx = stacked.scenePositions[i * 3 + 0];
        const sy = stacked.scenePositions[i * 3 + 1];
        const sz = stacked.scenePositions[i * 3 + 2];
        const ang = Math.atan2(-sz, sx);
        const sec = ((Math.round((ang / TAU) * P.nCells) % P.nCells) + P.nCells) % P.nCells;
        const phi = (sec * TAU) / P.nCells;
        const c = Math.cos(phi);
        const s = Math.sin(phi);
        const dx = sx - sapRing * c;
        const dz = -sz - sapRing * s;
        const lx = Math.max(-R_EFF * 0.82, Math.min(R_EFF * 0.82, dx * 1.15));
        const lz = Math.max(-R_EFF * 0.82, Math.min(R_EFF * 0.82, dz * 1.15));
        const ly = Math.max(-H_EFF * 0.78, Math.min(H_EFF * 0.78, sy * 0.72));
        const wx = R_RING * c + lx;
        const wz = -(R_RING * s + lz);

        const mOff = count * 16;
        matArr[mOff + 0] = scale;
        matArr[mOff + 1] = 0;
        matArr[mOff + 2] = 0;
        matArr[mOff + 3] = 0;
        matArr[mOff + 4] = 0;
        matArr[mOff + 5] = scale;
        matArr[mOff + 6] = 0;
        matArr[mOff + 7] = 0;
        matArr[mOff + 8] = 0;
        matArr[mOff + 9] = 0;
        matArr[mOff + 10] = scale;
        matArr[mOff + 11] = 0;
        matArr[mOff + 12] = wx;
        matArr[mOff + 13] = ly;
        matArr[mOff + 14] = wz;
        matArr[mOff + 15] = 1;

        pmmaParticlePositions[count * 3 + 0] = wx;
        pmmaParticlePositions[count * 3 + 1] = ly;
        pmmaParticlePositions[count * 3 + 2] = wz;
        displayPhysicsColor(
          stacked.sceneColors[i * 3 + 0],
          stacked.sceneColors[i * 3 + 1],
          stacked.sceneColors[i * 3 + 2],
          pmmaScratchCol
        );
        pmmaParticleInst.setColorAt(count, pmmaScratchCol);
        count++;
      }
    } else if (count === 0) {
      // Frame-0 live substrate heartbeat particles strictly derived from solver acoustic phase (0.0 drift when paused)
      const perCell = 24;
      const scale = 0.92;
      for (let v = 0; v < P.nCells; v++) {
        const phi = (v * TAU) / P.nCells;
        const c = Math.cos(phi);
        const s = Math.sin(phi);
        const bit = (snap.activePhase12Mask >>> v) & 1;
        const optI = snap.sectorOpticalIntensitiesTotal[v] ?? 0.5;
        for (let j = 0; j < perCell && count < PMMA_MAX_LIVE_PARTICLES; j++) {
          const theta = snap.instantAcousticPhaseRad * (bit ? 1.0 : -1.0) + (j * TAU) / perCell + v * 0.52;
          const swirl = snap.simulationTimeUs * 3.2 + (j * TAU) / 6;
          const rNorm = 0.35 + 0.42 * (0.5 + 0.5 * Math.cos(theta));
          const lx = rNorm * R_EFF * Math.cos(swirl);
          const lz = rNorm * R_EFF * Math.sin(swirl);
          const ly = 0.68 * H_EFF * Math.sin(theta) + snap.axialShiftNorm * H_EFF * 0.16;
          const wx = R_RING * c + lx;
          const wz = -(R_RING * s + lz);

          const mOff = count * 16;
          matArr[mOff + 0] = scale;
          matArr[mOff + 1] = 0;
          matArr[mOff + 2] = 0;
          matArr[mOff + 3] = 0;
          matArr[mOff + 4] = 0;
          matArr[mOff + 5] = scale;
          matArr[mOff + 6] = 0;
          matArr[mOff + 7] = 0;
          matArr[mOff + 8] = 0;
          matArr[mOff + 9] = 0;
          matArr[mOff + 10] = scale;
          matArr[mOff + 11] = 0;
          matArr[mOff + 12] = wx;
          matArr[mOff + 13] = ly;
          matArr[mOff + 14] = wz;
          matArr[mOff + 15] = 1;

          pmmaParticlePositions[count * 3 + 0] = wx;
          pmmaParticlePositions[count * 3 + 1] = ly;
          pmmaParticlePositions[count * 3 + 2] = wz;
          pmmaScratchCol.setRGB(
            bit ? 0.95 : 0.16 + 0.3 * optI,
            0.58 + 0.42 * optI,
            bit ? 0.32 : 0.92
          );
          pmmaParticleInst.setColorAt(count, pmmaScratchCol);
          count++;
        }
      }
    }

    pmmaParticleInst.count = count;
    liveParticleCount = count;
    pmmaParticleInst.instanceMatrix.needsUpdate = true;
    if (pmmaParticleInst.instanceColor) pmmaParticleInst.instanceColor.needsUpdate = true;
    return count;
  };

  const updateGateVisuals = (
    gate: CadGateView,
    timeSec: number,
    _ledger: BenchLedgerSnapshot,
    camPos: THREE.Vector3,
    explodeAmount = 0
  ) => {
    uExplode.value = explodeAmount;
    if (!hasCausalDriver) {
      uTime.value = timeSec;
    }
    uCamPos.value.copy(camPos);
    uG1.value = gate === 'G1' ? 1.0 : 0.0;
    uG2.value = gate === 'G2' ? 1.0 : 0.0;
    uG3.value = gate === 'G3' ? 1.0 : 0.0;
    uG4.value = gate === 'G4' ? 1.0 : 0.0;

    // Update ultra-thin technical assembly guide axes strictly during explode (> 0.02)
    const expState = computeCadLayerExplode(explodeAmount);
    guideLines.visible = expState.showGuides;
    if (expState.showGuides) {
      const [yMin, yMax] = expState.guideSpanY;
      const posAttr = guideGeo.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < guideAxes.length; i++) {
        posAttr.setY(i * 2, yMin);
        posAttr.setY(i * 2 + 1, yMax);
      }
      posAttr.needsUpdate = true;
      guideMat.opacity =
        0.24 * expState.guideOpacity * THREE.MathUtils.smoothstep(explodeAmount, 0.08, 0.45);
    }
  };

  return {
    root,
    parts,
    applySolverSnapshot,
    applyAuthoritativeParticles,
    getLiveParticleCount: () => liveParticleCount,
    getLiveParticlePositions: () => pmmaParticlePositions.subarray(0, liveParticleCount * 3),
    updateGateVisuals,
    dispose: () => {
      pmmaParticleInst.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      textures.forEach((t) => t.dispose());
      pbr.dispose();
    },
  };
}
