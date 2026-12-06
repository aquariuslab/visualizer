import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { displayPhysicsColor } from './physicsPalette';
import {
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
} from 'three/webgpu';
import {
  Fn,
  If,
  Discard,
  abs,
  atan,
  attribute,
  cameraPosition,
  clamp,
  cos,
  dot,
  exp,
  float,
  max,
  mix,
  mod,
  normalize,
  normalWorld,
  positionLocal,
  positionWorld,
  pow,
  sin,
  smoothstep,
  uniform,
  uv,
  vec3,
} from 'three/tsl';
import { TAU } from '../math/aquarius';
import { RING_OMEGA_1 } from '../math/ringCoupling';
import type { SectionUniforms } from '../scene/Materials';
import { computeSapphireLayerExplode } from '../scene/ExplodeSystem';
import { AQUARIUS_SAPPHIRE_PARAMS } from './benchLedger';
import { createCadPbrMaterials } from './CadMaterials';
import {
  SAPPHIRE_DEFAULT_RENDERED_INSTANCES,
  SAPPHIRE_MAX_RENDERED_INSTANCES,
  SapphireAuthoritativeParticleBuffer,
  type AdaptiveSamplingOptions,
  type SapphireBufferSyncResult,
  type StackedV2RenderInput,
} from './SapphireRuntimeBridge';
import type { LivePhysicalSolverSnapshot } from './LivePhysicalSolver';
import {
  PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  SAPPHIRE_PHYSICAL_ABI_V2,
} from '../shared/physicalParameterAbiV2';
import type { ViewerProjectionFrame } from '../runtime/viewerRuntimeBinding';
import type {
  BenchLedgerSnapshot,
  CadAssemblyData,
  CadGateView,
  CadPartNode,
  SapphireStageKind,
} from './types';

function buildChamferedHexPrism(
  radius: number,
  height: number,
  bevel: number
): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  for (let i = 0; i < 6; i++) {
    const a = (i * TAU) / 6;
    const x = radius * Math.cos(a);
    const y = radius * Math.sin(a);
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();

  const extrudeDepth = Math.max(0.02, height - 2 * bevel);
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: extrudeDepth,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
    curveSegments: 1,
  });
  // Center along Z, then rotate -90 deg around X so hex axis aligns with Three.js Y-up (c-axis)
  geo.translate(0, 0, -extrudeDepth * 0.5);
  geo.rotateX(-Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

function buildHexRingGeo(
  rInner: number,
  rOuter: number,
  height: number
): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  for (let i = 0; i < 6; i++) {
    const a = (i * TAU) / 6;
    const x = rOuter * Math.cos(a);
    const y = rOuter * Math.sin(a);
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();
  const hole = new THREE.Path();
  for (let i = 0; i < 6; i++) {
    const a = (i * TAU) / 6;
    const x = rInner * Math.cos(a);
    const y = rInner * Math.sin(a);
    if (i === 0) hole.moveTo(x, y);
    else hole.lineTo(x, y);
  }
  hole.closePath();
  shape.holes.push(hole);

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: height,
    bevelEnabled: false,
  });
  geo.translate(0, 0, -height * 0.5);
  geo.rotateX(-Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

function buildChamferedCollar(
  rInner: number,
  rOuter: number,
  height: number,
  chamfer: number,
  segs = 48
): THREE.BufferGeometry {
  const h2 = height * 0.5;
  const c = Math.min(chamfer, h2 * 0.4, (rOuter - rInner) * 0.35);
  return new THREE.LatheGeometry(
    [
      new THREE.Vector2(rInner, -h2),
      new THREE.Vector2(rOuter - c, -h2),
      new THREE.Vector2(rOuter, -h2 + c),
      new THREE.Vector2(rOuter, h2 - c),
      new THREE.Vector2(rOuter - c, h2),
      new THREE.Vector2(rInner + c * 0.5, h2),
      new THREE.Vector2(rInner, h2 - c * 0.5),
      new THREE.Vector2(rInner, -h2),
    ],
    segs
  );
}

/**
 * Calibrated low-saturation WDM ramp: sapphire cyan -> 532 nm emerald -> warm amber.
 */
function wdmChannelColor(idx: number, total = 12): [number, number, number] {
  const t = Math.max(0, Math.min(1, total > 1 ? idx / (total - 1) : 0));
  const ramp = (
    a: [number, number, number],
    b: [number, number, number],
    k: number
  ): [number, number, number] => {
    const e = k * k * (3 - 2 * k);
    return [
      a[0] + (b[0] - a[0]) * e,
      a[1] + (b[1] - a[1]) * e,
      a[2] + (b[2] - a[2]) * e,
    ];
  };
  return t < 0.5
    ? ramp([0.20, 0.42, 0.56], [0.18, 0.50, 0.32], t * 2)
    : ramp([0.18, 0.50, 0.32], [0.56, 0.40, 0.18], (t - 0.5) * 2);
}

/**
 * Section 19 / Theorem A18 Monocrystalline Sapphire Shadow-Hologram Core (`sapphire_shadow_core.scad`):
 * - Exact hexagonal c-plane alpha-Al2O3 crystal prism (`30.0 mm` flat-to-flat x `15.0 mm` height,
 *   3 alternating `3bar-m` alignment bevels, `IOR = 1.768`, subtle crystalline dispersion & clear facets).
 * - Interactive Stage 1 (`Shadow Prism`): fs-inscribed 12-sector pi-phase seams (`h_pi = 177.33 um`),
 *   12 equal-area r* vortex rings, central 120 deg carry-trit blades (`h_{2pi/3} = 118.22 um`),
 *   4 stacked hexagonal volume Bragg parallax planes, active 532 nm coherent emerald laser probe beam,
 *   and LIVE dark-port shadow-hologram interference detector plate showing razor-sharp pitch-dark pi-seams!
 * - Interactive Stage 2 (`SLE 12-Vessel Micro-Core`): monolithic SLE-etched 12-vessel dual-rail prolate
 *   cavity pairs separated by compliant sapphire/Si septa with live 99.2% odd-harmonic spectral swap &
 *   Theorem A19 velocity-peak flashes, central K=0 null cylinder, c-axis Fabry-Perot optical resonance bore,
 *   and 12 multi-wavelength WDM spectral optical fibers exiting through machined brass FC/APC ferrules!
 * - Full 7-layer optical crystal explode (`computeSapphireLayerExplode`) + ultra-thin guide hairlines.
 */
export interface SapphirePhysicalAnnotation {
  readonly partId: string;
  readonly label: string;
  readonly dimensions: string;
  readonly material: string;
  readonly physicalSpec: string;
  readonly schema: typeof PHYSICAL_PARAMETER_ABI_V2_SCHEMA;
}

export const SAPPHIRE_PHYSICAL_ANNOTATIONS: readonly SapphirePhysicalAnnotation[] = Object.freeze([
  {
    partId: 'sapphire-boule-upper',
    label: 'Monocrystalline Hexagonal Sapphire Prism',
    dimensions: `${SAPPHIRE_PHYSICAL_ABI_V2.prism.flatToFlatMm.toFixed(1)} x ${SAPPHIRE_PHYSICAL_ABI_V2.prism.heightMm.toFixed(1)} mm (bevel ${SAPPHIRE_PHYSICAL_ABI_V2.prism.bevelChamferMm} mm)`,
    material: `${SAPPHIRE_PHYSICAL_ABI_V2.material.formula} (c-plane 3bar-m, n_o=${SAPPHIRE_PHYSICAL_ABI_V2.material.nOrdinary}, n_e=${SAPPHIRE_PHYSICAL_ABI_V2.material.nExtraordinary})`,
    physicalSpec: `Q_m=${SAPPHIRE_PHYSICAL_ABI_V2.material.qMechanical.toExponential(1)}, F=${SAPPHIRE_PHYSICAL_ABI_V2.material.finesse}, L_beat=${SAPPHIRE_PHYSICAL_ABI_V2.stage1.lBeatUm.toFixed(3)} um`,
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  },
  {
    partId: 'sapphire-optical-core',
    label: 'Stage 1 & Stage 2 12-Vessel Core',
    dimensions: `Stage 1 R=${SAPPHIRE_PHYSICAL_ABI_V2.stage1.ringRadiusMm.toFixed(1)} mm (${SAPPHIRE_PHYSICAL_ABI_V2.stage1.vesselCount} vessels); Stage 2 SLE R_ring=${SAPPHIRE_PHYSICAL_ABI_V2.stage2.ringRadiusUm.toFixed(0)} um, cavity R=${SAPPHIRE_PHYSICAL_ABI_V2.stage2.cavityRadiusUm.toFixed(0)} um x H=${SAPPHIRE_PHYSICAL_ABI_V2.stage2.cavityHeightUm.toFixed(0)} um`,
    material: `fs-written alpha-Al2O3 (h_pi=${SAPPHIRE_PHYSICAL_ABI_V2.stage1.hPiUm.toFixed(3)} um) & ${SAPPHIRE_PHYSICAL_ABI_V2.stage2.compliantSeptumUm.toFixed(0)} um compliant septum`,
    physicalSpec: `P_pi=${SAPPHIRE_PHYSICAL_ABI_V2.stage2.pPiPa.toFixed(1)} Pa, water mode ${SAPPHIRE_PHYSICAL_ABI_V2.stage2.waterModeMHz} MHz`,
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  },
  {
    partId: 'sapphire-disc-layers',
    label: 'Internal Prime-Grouped Disc Layering',
    dimensions: `Axial span z in [-0.85, +0.85] across 12 vessel stations`,
    material: `Optical phase-layered alpha-Al2O3 (lambda=${SAPPHIRE_PHYSICAL_ABI_V2.material.probeWavelengthNm.toFixed(0)} nm)`,
    physicalSpec: `CRT moduli [1048571, 262139, 1048573] + 12 vessels = 61.585 structural bits`,
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  },
  {
    partId: 'sapphire-phase-bubbles',
    label: 'Prime-Grouped Phase Domain Bubbles',
    dimensions: `36 sub-domain phase bubbles (3 prime clusters x 12 vessels)`,
    material: `Photoelastic modulated fluid-sapphire domains`,
    physicalSpec: `12-channel Theorem A17 S3 reversible phase exchange`,
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  },
  {
    partId: 'sapphire-acoustic-lens',
    label: 'Acoustic Standing-Wave Modulation Lens',
    dimensions: `Concentric ring R=${SAPPHIRE_PHYSICAL_ABI_V2.stage1.ringRadiusMm.toFixed(1)} mm`,
    material: `Acoustic piezo-driven sapphire cavity lens (v_L=${SAPPHIRE_PHYSICAL_ABI_V2.material.vLongitudinalMs} m/s)`,
    physicalSpec: `M(z) = 1 + eps_r cos(phi_ac)(1 - alpha_z z^2), dz = eps_z cos(phi_ac)`,
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  },
  {
    partId: 'sapphire-mirrored-tesla',
    label: 'Symmetrical Mirrored Tesla-Valve Exchange Channels',
    dimensions: `12 paired forward/reverse exchange loops linking adjacent vessels`,
    material: `SLE-etched sapphire micro-fluidic channels`,
    physicalSpec: `Conditional net-volume symmetry with finite viscous dissipation & A14 modal swap`,
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  },
  {
    partId: 'sapphire-gimbal-detector',
    label: 'Optical Shadow-Holographic Readout Plane',
    dimensions: `Dark-port detector aperture beneath c-plane basal face`,
    material: `532 nm coherent dark-port detector with brass bezel & 3-point kinematic gimbal`,
    physicalSpec: `Theorem A18 seam law I(dphi) = |U0|^2 cos^2(dphi/2), birefringent o+e channels`,
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  },
]);

export interface SapphireShadowCoreApi extends CadAssemblyData {
  readonly schema: typeof PHYSICAL_PARAMETER_ABI_V2_SCHEMA;
  setStage: (stage: SapphireStageKind) => void;
  /**
   * Bind authoritative Theorem A18(c) projected RV32IMA particle coordinates directly into the
   * adaptive instanced mesh and dark-port detector phase uniform (zero wall-clock drift when stopped).
   */
  applyAuthoritativeFrame: (
    frame: ViewerProjectionFrame,
    opts?: AdaptiveSamplingOptions
  ) => SapphireBufferSyncResult;
  /**
   * Bind authoritative ABI v2 live computation particles (N = 64 .. 1,048,576, adaptive render
   * up to 65,536 instances) directly into the 3D sapphire prototype.
   */
  applyStackedV2Frame: (
    frame: StackedV2RenderInput,
    opts?: AdaptiveSamplingOptions
  ) => SapphireBufferSyncResult;
  /**
   * Bind live calculated physical solver outputs (acoustic modulation lens, mirrored Tesla flow
   * balance, disc-layer curvature, 12-sector optical readout intensity, S3 phase domain bubbles).
   */
  applySolverSnapshot: (snap: LivePhysicalSolverSnapshot) => void;
  getPhysicalAnnotations: () => readonly SapphirePhysicalAnnotation[];
  getAuthoritativeBuffer: () => SapphireAuthoritativeParticleBuffer;
  getLastSyncResult: () => SapphireBufferSyncResult | null;
  getAuthoritativeMesh: () => THREE.InstancedMesh;
}

export function buildSapphireShadowCoreCad(
  section: SectionUniforms,
  initialStage: SapphireStageKind = 'stage1',
  initialMaxInstances: number = SAPPHIRE_DEFAULT_RENDERED_INSTANCES
): SapphireShadowCoreApi {
  const ABI = SAPPHIRE_PHYSICAL_ABI_V2;
  const P = AQUARIUS_SAPPHIRE_PARAMS;
  const S = ABI.prism.mmToScene; // 0.16 scene units / mm (30 mm -> 4.80 u)

  const R_PRISM = ABI.prism.circumradiusMm * S; // 2.7713 u
  const FLAT_HALF = ABI.prism.flatToFlatMm * 0.5 * S; // 2.40 u
  const H_PRISM = ABI.prism.heightMm * S; // 2.40 u
  const H_HALF = H_PRISM * 0.5; // 1.20 u
  const R_RING = ABI.stage1.ringRadiusMm * S; // 1.68 u

  const root = new THREE.Group();
  const parts = new Map<
    string,
    { node: CadPartNode; object: THREE.Object3D; basePos: THREE.Vector3 }
  >();
  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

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

  const uTime = uniform(0.0);
  const uStage2 = uniform(initialStage === 'stage2' ? 1.0 : 0.0);
  const uAcousticCosPhi = uniform(0.8660254);
  const uEpsRadialMag = uniform(0.015);
  const uAlphaZCurv = uniform(0.12);
  const uEpsAxialShift = uniform(0.002);
  const uOpticalContrast = uniform(1.0);
  const uTeslaForward = uniform(0.5);
  const uTeslaReverse = uniform(-0.5);
  const uExplode = uniform(0.0);
  const uDiagnosticFade = smoothstep(float(0.08), float(0.45), uExplode);

  // --- Monocrystalline alpha-Al2O3 Hexagonal Sapphire Crystal Material (IOR 1.768 + prismatic dispersion) ---
  const makeCrystalBouleMat = (isUpper: boolean) => {
    const mat = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(isUpper ? 0x0c1014 : 0x0b0f13), // glass carries no diffuse albedo
      metalness: 0.0,
      roughness: 0.02,
      ior: 1.768,
      clearcoat: 0.0,
      clearcoatRoughness: 0.02,
      envMapIntensity: 1.0,
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    mat.opacityNode = Fn(() => {
      const N = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
      const oneMinus = max(float(1.0).sub(ndv), float(1e-5));
      // Schlick F0 = ((1.768 - 1)/(1.768 + 1))^2 = 0.077; face-on remains optically clear.
      const fresnel = float(0.077).add(float(0.923).mul(pow(oneMinus, float(5.0))));
      const rimFresnel = max(fresnel.sub(float(0.077)), float(0.0));
      return clamp(
        float(isUpper ? 0.052 : 0.058).add(rimFresnel.mul(0.48)),
        float(0.05),
        float(0.50)
      );
    })();
    // Whisper-thin dispersion confined to grazing rims: cyan -> 532 nm emerald -> faint violet.
    mat.emissiveNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(d.greaterThan(0.0), () => {
          Discard();
        });
      });
      const N = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
      const oneMinus = max(float(1.0).sub(ndv), float(1e-5));
      const rim = pow(oneMinus, float(6.5));
      const spectral = clamp(
        oneMinus.mul(1.25).add(positionWorld.y.mul(0.04)),
        float(0.0),
        float(1.0)
      );
      const cyanEmerald = mix(
        vec3(0.20, 0.72, 1.0),
        vec3(0.12, 0.82, 0.42),
        smoothstep(float(0.0), float(0.62), spectral)
      );
      const dispCol = mix(
        cyanEmerald,
        vec3(0.32, 0.24, 0.52),
        smoothstep(float(0.68), float(1.0), spectral).mul(0.55)
      );
      return dispCol.mul(rim).mul(0.06);
    })();
    return trackMat(mat);
  };

  const crystalUpperMat = makeCrystalBouleMat(true);
  const crystalLowerMat = makeCrystalBouleMat(false);

  // Crisp luminous crystalline facet highlight edges
  const facetEdgeMat = trackMat(
    new THREE.LineBasicMaterial({
      color: 0x9fd8ff,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
    })
  );

  // Dichroic 532 nm HR dielectric mirror coating material (ultra-clear optical film, crisp emerald-gold Fresnel rim)
  const dichroicMirrorMat = trackMat(
    new MeshPhysicalNodeMaterial({
      color: new THREE.Color(0x070b09), // thin-film coating: reflection only, no diffuse tint
      metalness: 0.0,
      roughness: 0.03,
      ior: 1.77,
      clearcoat: 1.0,
      clearcoatRoughness: 0.02,
      envMapIntensity: 2.2,
      transparent: true,
      depthWrite: false,
    })
  );
  dichroicMirrorMat.opacityNode = Fn(() => {
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(3.2));
    return clamp(float(0.022).add(rim.mul(0.36)), float(0.02), float(0.4));
  })();
  dichroicMirrorMat.emissiveNode = Fn(() => {
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const rim = pow(max(float(1.0).sub(clamp(abs(dot(N, V)), float(0.0), float(1.0))), float(1e-5)), float(2.8));
    return mix(vec3(0.03, 0.24, 0.14), vec3(0.26, 0.85, 0.62), rim).mul(0.32);
  })();

  const dummy = new THREE.Object3D();

  // ============================================================================
  // LAYER +3 : Top HR Dielectric Mirror Cap & 532 nm Emerald Laser Optical Launcher
  // ============================================================================
  const topOpticsGroup = new THREE.Group();

  // Hexagonal HR dielectric mirror cap + delicate machined brass coating bezel on top basal c-plane face
  const hrCapGeo = trackGeo(buildChamferedHexPrism(R_PRISM * 0.96, 0.06, 0.015));
  const hrCapMesh = new THREE.Mesh(hrCapGeo, dichroicMirrorMat);
  hrCapMesh.position.y = H_HALF + 0.04;
  hrCapMesh.renderOrder = 8;
  const hrCapBezel = new THREE.Mesh(
    trackGeo(buildHexRingGeo(R_PRISM * 0.91, R_PRISM * 0.965, 0.055)),
    pbr.machinedBrass
  );
  hrCapBezel.position.y = H_HALF + 0.04;
  topOpticsGroup.add(hrCapMesh, hrCapBezel);

  // Machined black-anodized & brass 532 nm DPSS Coherent Laser Collimator Barrel above the c-axis
  const barrelY = H_HALF + 0.95;
  const laserBarrel = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.42, 0.46, 0.92, 64)),
    pbr.anodizedBase
  );
  laserBarrel.position.y = barrelY;
  const laserBrassRing = new THREE.Mesh(
    trackGeo(buildChamferedCollar(0.43, 0.52, 0.16, 0.03, 64)),
    pbr.machinedBrass
  );
  laserBrassRing.position.y = barrelY - 0.12;
  const laserNozzle = new THREE.Mesh(
    trackGeo(buildChamferedCollar(0.24, 0.38, 0.22, 0.04, 48)),
    pbr.stainless
  );
  laserNozzle.position.y = barrelY - 0.50;
  // Restrained 532 nm emerald exit aperture; only the beam core is an HDR emitter.
  const laserApertureMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  laserApertureMat.colorNode = vec3(0.09, 0.42, 0.18);
  const laserAperture = new THREE.Mesh(
    trackGeo(new THREE.CircleGeometry(0.23, 48)),
    laserApertureMat
  );
  laserAperture.rotation.x = Math.PI / 2;
  laserAperture.position.y = barrelY - 0.61;
  topOpticsGroup.add(laserBarrel, laserBrassRing, laserNozzle, laserAperture);

  registerPart(
    {
      id: 'sapphire-top-optics',
      internalName: 'HR_Dielectric_Mirror_Cap_and_532nm_Laser_Collimator',
      parentId: null,
      layer: 3,
      explodeAxis: [0, 1, 0],
      explodeDistance: 2.95,
      materialPreset: 'anodized',
    },
    topOpticsGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER +2 : Upper Monocrystalline Hexagonal Sapphire Boule Half (3bar-m bevels)
  // ============================================================================
  const upperBouleGroup = new THREE.Group();
  const halfBouleGeo = trackGeo(buildChamferedHexPrism(R_PRISM, H_HALF, P.chamferMm * S));
  const upperBouleMesh = new THREE.Mesh(halfBouleGeo, crystalUpperMat);
  upperBouleMesh.position.y = H_HALF * 0.5;
  upperBouleMesh.renderOrder = 7;
  upperBouleGroup.add(upperBouleMesh);

  const upperEdges = new THREE.LineSegments(trackGeo(new THREE.EdgesGeometry(halfBouleGeo, 24)), facetEdgeMat);
  upperEdges.position.y = H_HALF * 0.5;
  upperEdges.renderOrder = 8;
  upperBouleGroup.add(upperEdges);

  // 3 alternating 3bar-m crystallographic alignment bevel index tabs on upper basal rim (30, 150, 270 deg)
  const bevelTabGeo = trackGeo(new RoundedBoxGeometry(0.14, 0.14, 0.96, 2, 0.025));
  const bevelTabInst = new THREE.InstancedMesh(bevelTabGeo, pbr.machinedBrass, 3);
  for (let j = 0; j < 3; j++) {
    const ang = THREE.MathUtils.degToRad(j * 120 + 30);
    dummy.position.set(
      (FLAT_HALF - 0.04) * Math.cos(ang),
      H_HALF - 0.06,
      -(FLAT_HALF - 0.04) * Math.sin(ang)
    );
    dummy.rotation.set(0, ang, Math.PI / 4);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    bevelTabInst.setMatrixAt(j, dummy.matrix);
  }
  bevelTabInst.instanceMatrix.needsUpdate = true;
  upperBouleGroup.add(bevelTabInst);

  registerPart(
    {
      id: 'sapphire-boule-upper',
      internalName: 'Upper_Hexagonal_Monocrystalline_Sapphire_Boule_3bar_m',
      parentId: null,
      layer: 2,
      explodeAxis: [0, 1, 0],
      explodeDistance: 1.85,
      materialPreset: 'sapphire',
    },
    upperBouleGroup,
    [0, 0.002, 0]
  );

  // ============================================================================
  // LAYER +1 : Upper Volume Bragg Parallax Planes (+2, +4 mm) & Upper Vortex Blades
  // ============================================================================
  const upperBraggGroup = new THREE.Group();
  const braggRingGeo = trackGeo(buildHexRingGeo((P.stage1RingRadiusMm + 1.8) * S, (P.stage1RingRadiusMm + 2.6) * S, 0.025));
  const braggMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  braggMat.colorNode = Fn(() => {
    const shimmer = float(0.65).add(float(0.35).mul(sin(positionWorld.x.mul(3.5).add(uTime.mul(1.8)))));
    return mix(vec3(0.10, 0.42, 0.34), vec3(0.20, 0.38, 0.58), shimmer)
      .mul(0.62)
      .mul(uDiagnosticFade);
  })();
  braggMat.opacityNode = uDiagnosticFade;

  for (const zMm of [2.0, 4.0]) {
    const bragg = new THREE.Mesh(braggRingGeo, braggMat);
    bragg.position.y = zMm * S;
    bragg.renderOrder = 5;
    upperBraggGroup.add(bragg);
  }

  // Central threefold 120 deg carry-trit vortex blades (h_{2pi/3} = 118.22 um, glowing live carry-trit colors!)
  const tritBladeGeo = trackGeo(new RoundedBoxGeometry(4.4 * S, 0.08, 0.045, 2, 0.012));
  const tritBladeMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  tritBladeMat.colorNode = Fn(() => {
    const tritPhase = mod(uTime.mul(0.45), float(3.0));
    const wProp = clamp(float(1.0).sub(abs(tritPhase.sub(1.0))), float(0.0), float(1.0));
    const wGen = clamp(float(1.0).sub(abs(tritPhase.sub(2.0))), float(0.0), float(1.0));
    const wKill = max(float(0.0), float(1.0).sub(wProp).sub(wGen));
    const cKill = vec3(0.10, 0.32, 0.48);
    const cProp = vec3(0.12, 0.48, 0.30);
    const cGen = vec3(0.50, 0.32, 0.10);
    return cKill.mul(wKill).add(cProp.mul(wProp)).add(cGen.mul(wGen))
      .mul(0.82)
      .mul(uDiagnosticFade);
  })();
  tritBladeMat.opacityNode = uDiagnosticFade;

  for (let j = 0; j < 3; j++) {
    const ang = THREE.MathUtils.degToRad(j * 120);
    const blade = new THREE.Mesh(tritBladeGeo, tritBladeMat);
    blade.position.set(2.2 * S * Math.cos(ang), 0.8 * S, -2.2 * S * Math.sin(ang));
    blade.rotation.y = ang;
    blade.renderOrder = 5;
    upperBraggGroup.add(blade);
  }

  registerPart(
    {
      id: 'sapphire-upper-bragg',
      internalName: 'Upper_Volume_Bragg_Parallax_Planes_and_CarryTrit_Vortex_Blades',
      parentId: null,
      layer: 1,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.95,
      materialPreset: 'sapphire',
    },
    upperBraggGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER 0 (STATIONARY CORE) : Stage 1 Shadow Prism + Stage 2 SLE 12-Vessel Core
  // ============================================================================
  const coreGroup = new THREE.Group();

  // --- Stage 1 Sub-Assembly: 12-Sector fs-Inscribed pi-Phase Seams, r* Vortex Rings & 532nm Emerald Laser ---
  const stage1Group = new THREE.Group();

  const seamMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  seamMat.colorNode = Fn(() => {
    const r = positionLocal.x.add(R_RING * 0.5);
    const pulse = float(0.68).add(float(0.32).mul(sin(r.mul(12.0).sub(uTime.mul(3.4)))));
    const spokeMask = smoothstep(float(0.03), float(0.22), r);
    return vec3(0.05, 0.30, 0.16).mul(pulse).mul(spokeMask);
  })();
  seamMat.opacityNode = float(1.0);

  const seamSpokeGeo = trackGeo(new THREE.BoxGeometry(R_RING, 0.065, 0.032));
  const seamSpokeInst = new THREE.InstancedMesh(seamSpokeGeo, seamMat, P.vesselNum);
  seamSpokeInst.renderOrder = 4;

  // 12 equal-area r* vortex rings around the basal circle (R = 10.5 mm)
  const vortexRingGeo = trackGeo(new THREE.TorusGeometry(1.36 * S, 0.036, 24, 64));
  vortexRingGeo.rotateX(Math.PI / 2);
  const vortexPhiArr = new Float32Array(P.vesselNum);
  for (let i = 0; i < P.vesselNum; i++) vortexPhiArr[i] = (i * TAU) / P.vesselNum;
  const vortexInstGeo = trackGeo(new THREE.InstancedBufferGeometry());
  vortexInstGeo.index = vortexRingGeo.index;
  vortexInstGeo.setAttribute('position', vortexRingGeo.getAttribute('position'));
  vortexInstGeo.setAttribute('uv', vortexRingGeo.getAttribute('uv'));
  vortexInstGeo.setAttribute('aVortexPhi', new THREE.InstancedBufferAttribute(vortexPhiArr, 1));
  vortexInstGeo.instanceCount = P.vesselNum;

  const aVortexPhi = attribute('aVortexPhi', 'float');
  const vortexMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  vortexMat.colorNode = Fn(() => {
    const q = cos(uTime.mul(RING_OMEGA_1).sub(aVortexPhi));
    const emerald = vec3(0.10, 0.42, 0.22);
    const cyan = vec3(0.10, 0.32, 0.48);
    const gold = vec3(0.48, 0.32, 0.10);
    const col = mix(cyan, mix(emerald, gold, clamp(q.mul(0.5).add(0.5), float(0.0), float(1.0))), float(0.75));
    return col.mul(float(0.4).add(q.mul(0.12)));
  })();
  vortexMat.opacityNode = float(1.0);

  const vortexInst = new THREE.InstancedMesh(vortexInstGeo, vortexMat, P.vesselNum);
  vortexInst.renderOrder = 5;

  for (let k = 0; k < P.vesselNum; k++) {
    const ang = (k * TAU) / P.vesselNum;
    dummy.position.set(R_RING * 0.5 * Math.cos(ang), 0, -R_RING * 0.5 * Math.sin(ang));
    dummy.rotation.set(0, ang, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    seamSpokeInst.setMatrixAt(k, dummy.matrix);

    dummy.position.set(R_RING * Math.cos(ang), 0, -R_RING * Math.sin(ang));
    dummy.rotation.set(0, 0, 0);
    dummy.updateMatrix();
    vortexInst.setMatrixAt(k, dummy.matrix);
  }
  seamSpokeInst.instanceMatrix.needsUpdate = true;
  vortexInst.instanceMatrix.needsUpdate = true;
  stage1Group.add(seamSpokeInst, vortexInst);

  // The single beam/seam crossing is the only seam feature calibrated above the bloom threshold.
  const seamCrossingGeo = trackGeo(new THREE.CircleGeometry(0.18, 48));
  seamCrossingGeo.rotateX(-Math.PI / 2);
  const seamCrossingR2 = positionLocal.x.mul(positionLocal.x).add(positionLocal.z.mul(positionLocal.z));
  const seamCrossingFalloff = exp(seamCrossingR2.mul(-180.0));
  const seamCrossingMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
  );
  seamCrossingMat.colorNode = vec3(0.42, 1.40, 0.588).mul(seamCrossingFalloff);
  seamCrossingMat.opacityNode = seamCrossingFalloff;
  const seamCrossing = new THREE.Mesh(seamCrossingGeo, seamCrossingMat);
  seamCrossing.position.y = 0.004;
  seamCrossing.renderOrder = 6;
  stage1Group.add(seamCrossing);

  // Active 532 nm Coherent Emerald-Green Laser Probe Beam passing cleanly along the c-axis
  // from top collimator (+1.55) straight down through crystal to detector plate (-2.12)!
  const beamGeo = trackGeo(new THREE.CylinderGeometry(0.17, 0.34, 3.72, 48, 16, true));
  const beamCoreGeo = trackGeo(new THREE.CylinderGeometry(0.045, 0.085, 3.72, 24, 8, true));
  const beamOuterMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
  );
  beamOuterMat.colorNode = Fn(() => {
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const facing = pow(clamp(abs(dot(N, V)), float(0.0), float(1.0)), float(1.9));
    const v = uv().y;
    const wave = float(0.76).add(float(0.24).mul(sin(v.mul(36.0).add(uTime.mul(6.5)))));
    return vec3(0.045, 0.22, 0.092).mul(facing).mul(wave);
  })();
  beamOuterMat.opacityNode = float(1.0);

  const beamCoreMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
  );
  beamCoreMat.colorNode = Fn(() => {
    const v = uv().y;
    const wave = float(0.84).add(float(0.16).mul(sin(v.mul(48.0).add(uTime.mul(9.0)))));
    return vec3(0.90, 3.0, 1.26).mul(wave);
  })();
  beamCoreMat.opacityNode = float(1.0);

  const beamOuter = new THREE.Mesh(beamGeo, beamOuterMat);
  beamOuter.position.y = -0.28;
  beamOuter.renderOrder = 6;
  const beamCore = new THREE.Mesh(beamCoreGeo, beamCoreMat);
  beamCore.position.y = -0.28;
  beamCore.renderOrder = 6;
  stage1Group.add(beamOuter, beamCore);

  // --- Stage 2 Sub-Assembly: Monolithic SLE-Etched 12-Vessel Dual-Rail Micro-Core + Fabry-Perot + WDM Fibers ---
  const stage2Group = new THREE.Group();

  // 12 Dual-Rail Prolate Ellipsoidal Cavity Pairs (24 cavities) separated by thin compliant sapphire/Si septa!
  const sleCavGeo = trackGeo(new THREE.SphereGeometry(1.0, 32, 24));
  const cavR = 0.19;
  const cavH = 0.38; // gamma = 2.00 prolate
  sleCavGeo.scale(cavR, cavH, cavR);

  const dualCount = P.vesselNum * 2;
  const dualMetaArr = new Float32Array(dualCount * 4); // (cellPhi, railSign +/-1, harmonicIdx, unused)
  const dualInstGeo = trackGeo(new THREE.InstancedBufferGeometry());
  dualInstGeo.index = sleCavGeo.index;
  dualInstGeo.setAttribute('position', sleCavGeo.getAttribute('position'));
  dualInstGeo.setAttribute('normal', sleCavGeo.getAttribute('normal'));
  dualInstGeo.setAttribute('aDualMeta', new THREE.InstancedBufferAttribute(dualMetaArr, 4));
  dualInstGeo.instanceCount = dualCount;

  const aDualMeta = attribute('aDualMeta', 'vec4');
  const dualCavMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  dualCavMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const rim = float(0.24).add(pow(max(float(1.0).sub(ndv), float(1e-5)), float(2.0)).mul(0.46));

    const phi = aDualMeta.x;
    const railSign = aDualMeta.y;
    // Live Section 19.1 99.2% dual-rail energy swap across the compliant septum
    const swap = sin(uTime.mul(RING_OMEGA_1 * 1.4).sub(phi)).mul(railSign);
    const energy = float(0.45).add(clamp(swap.mul(0.5).add(0.5), float(0.0), float(1.0)).mul(0.95));

    // Restrained station spectrum; live energy exchange remains authoritative.
    const channelT = clamp(sin(phi).mul(0.5).add(0.5), float(0.0), float(1.0));
    const spectral = mix(
      mix(
        vec3(0.10, 0.32, 0.46),
        vec3(0.10, 0.42, 0.24),
        smoothstep(float(0.0), float(0.58), channelT)
      ),
      vec3(0.46, 0.30, 0.10),
      smoothstep(float(0.58), float(1.0), channelT)
    );
    return spectral.mul(rim).mul(energy);
  })();
  dualCavMat.opacityNode = float(1.0);

  const dualCavInst = new THREE.InstancedMesh(dualInstGeo, dualCavMat, dualCount);
  dualCavInst.renderOrder = 4;

  // 12 Thin Compliant Sapphire/Si Septa Membranes separating each dual-rail pair (flashing at Theorem A19 velocity peak!)
  const septumGeo = trackGeo(new THREE.BoxGeometry(0.28, cavH * 1.32, 0.018));
  const septumPhiArr = new Float32Array(P.vesselNum);
  const septumInstGeo = trackGeo(new THREE.InstancedBufferGeometry());
  septumInstGeo.index = septumGeo.index;
  septumInstGeo.setAttribute('position', septumGeo.getAttribute('position'));
  septumInstGeo.setAttribute('aSepPhi', new THREE.InstancedBufferAttribute(septumPhiArr, 1));
  septumInstGeo.instanceCount = P.vesselNum;

  const aSepPhi = attribute('aSepPhi', 'float');
  const septumMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  septumMat.colorNode = Fn(() => {
    const vPeak = pow(abs(cos(uTime.mul(RING_OMEGA_1 * 1.4).sub(aSepPhi))), float(8.0));
    return mix(vec3(0.10, 0.48, 0.78), vec3(0.22, 1.25, 0.76), vPeak)
      .mul(float(0.22).add(vPeak.mul(0.75)))
      .mul(0.32)
      .mul(uDiagnosticFade);
  })();
  septumMat.opacityNode = uDiagnosticFade;

  const septumInst = new THREE.InstancedMesh(septumInstGeo, septumMat, P.vesselNum);
  septumInst.renderOrder = 5;

  for (let k = 0; k < P.vesselNum; k++) {
    const phi = (k * TAU) / P.vesselNum;
    const cx = R_RING * Math.cos(phi);
    const cz = -R_RING * Math.sin(phi);
    const tx = -Math.sin(phi);
    const tz = -Math.cos(phi);
    const offset = cavR + 0.032;

    // Rail A (-1) & Rail B (+1) separated tangentially by compliant septum
    for (let rail = 0; rail < 2; rail++) {
      const idx = k * 2 + rail;
      const sign = rail === 0 ? -1 : 1;
      dualMetaArr[idx * 4 + 0] = phi;
      dualMetaArr[idx * 4 + 1] = sign;
      dualMetaArr[idx * 4 + 2] = k % 7;
      dualMetaArr[idx * 4 + 3] = 0;

      dummy.position.set(cx + tx * offset * sign, 0, cz + tz * offset * sign);
      dummy.rotation.set(0, phi, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      dualCavInst.setMatrixAt(idx, dummy.matrix);
    }

    septumPhiArr[k] = phi;
    dummy.position.set(cx, 0, cz);
    dummy.rotation.set(0, phi, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    septumInst.setMatrixAt(k, dummy.matrix);
  }
  dualInstGeo.getAttribute('aDualMeta').needsUpdate = true;
  septumInstGeo.getAttribute('aSepPhi').needsUpdate = true;
  dualCavInst.instanceMatrix.needsUpdate = true;
  septumInst.instanceMatrix.needsUpdate = true;
  stage2Group.add(dualCavInst, septumInst);

  // Central Volume-Matched K = 0 Null Control Cylinder + Vertical c-Axis Fabry-Perot Optical Resonance Bore
  const sleNullCyl = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.32, 0.32, 0.85, 48, 1, true)),
    pbr.quartzLiner
  );
  sleNullCyl.renderOrder = 5;
  const fpBoreMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  fpBoreMat.colorNode = Fn(() => {
    const y = positionLocal.y;
    // Fabry-Perot standing-wave antinode beads along the c-axis
    const standing = pow(sin(y.mul(18.0)).mul(0.5).add(0.5), float(2.5));
    const breathe = float(0.75).add(float(0.25).mul(sin(uTime.mul(4.5))));
    return mix(vec3(0.08, 0.36, 0.18), vec3(0.42, 0.34, 0.12), standing).mul(breathe).mul(0.9);
  })();
  fpBoreMat.opacityNode = float(1.0);
  const fpBore = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.075, 0.075, H_PRISM * 1.04, 24, 24)),
    fpBoreMat
  );
  fpBore.renderOrder = 6;
  stage2Group.add(sleNullCyl, fpBore);

  // 12 Multi-Wavelength WDM Optical Fiber Readout Channels exiting through machined brass FC/APC ferrules!
  const ferruleGeo = trackGeo(buildChamferedCollar(0.04, 0.11, 0.34, 0.025, 24));
  const ferruleInst = new THREE.InstancedMesh(ferruleGeo, pbr.machinedBrass, P.vesselNum);
  const bootGeo = trackGeo(new THREE.CylinderGeometry(0.055, 0.08, 0.24, 24));
  const bootInst = new THREE.InstancedMesh(bootGeo, pbr.anodizedBase, P.vesselNum);

  for (let k = 0; k < P.vesselNum; k++) {
    const phi = (k * TAU) / P.vesselNum;
    const cosP = Math.cos(phi);
    const sinP = Math.sin(phi);
    // Position ferrule cleanly on the hexagonal prism perimeter
    const rWall = FLAT_HALF * 1.05;
    dummy.position.set(rWall * cosP, 0, -rWall * sinP);
    dummy.rotation.set(0, phi, Math.PI / 2);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    ferruleInst.setMatrixAt(k, dummy.matrix);

    dummy.position.set((rWall + 0.24) * cosP, 0, -(rWall + 0.24) * sinP);
    dummy.updateMatrix();
    bootInst.setMatrixAt(k, dummy.matrix);

    // Graceful arched optical fiber waveguide fanning outward with live multi-wavelength WDM color pulse
    const pStart = new THREE.Vector3(R_RING * cosP, 0, -R_RING * sinP);
    const pWall = new THREE.Vector3((rWall + 0.32) * cosP, 0, -(rWall + 0.32) * sinP);
    const pArc = new THREE.Vector3((rWall + 1.15) * cosP, -0.35, -(rWall + 1.15) * sinP);
    const pEnd = new THREE.Vector3((rWall + 1.85) * cosP, -1.25, -(rWall + 1.85) * sinP);
    const curve = new THREE.CatmullRomCurve3([pStart, pWall, pArc, pEnd]);
    const fiberGeo = trackGeo(new THREE.TubeGeometry(curve, 28, 0.026, 8, false));

    const [cr, cg, cb] = wdmChannelColor(k, P.vesselNum);
    const fiberMat = trackMat(
      new MeshBasicNodeMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        toneMapped: false,
      })
    );
    fiberMat.colorNode = Fn(() => {
      const u = uv().x;
      const pulse = float(0.55).add(float(0.45).mul(sin(u.mul(22.0).sub(uTime.mul(5.2)).add(float(k * 0.8)))));
      const tailFade = smoothstep(float(1.0), float(0.76), u);
      return vec3(cr, cg, cb).mul(pulse).mul(tailFade).mul(0.42);
    })();
    fiberMat.opacityNode = float(1.0);
    const fiberMesh = new THREE.Mesh(fiberGeo, fiberMat);
    fiberMesh.renderOrder = 5;
    stage2Group.add(fiberMesh);
  }
  ferruleInst.instanceMatrix.needsUpdate = true;
  bootInst.instanceMatrix.needsUpdate = true;
  stage2Group.add(ferruleInst, bootInst);

  stage1Group.visible = initialStage === 'stage1';
  stage2Group.visible = initialStage === 'stage2';
  coreGroup.add(stage1Group, stage2Group);

  registerPart(
    {
      id: 'sapphire-optical-core',
      internalName: 'Sapphire_Stage1_PiSeams_532nm_Laser_and_Stage2_SLE_12Vessel_WDM_Core',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.0,
      materialPreset: 'fluidActive',
    },
    coreGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER -1 : Lower Volume Bragg Parallax Planes (-2, -4 mm) & Septum Datum Ring
  // ============================================================================
  const lowerBraggGroup = new THREE.Group();
  for (const zMm of [-2.0, -4.0]) {
    const bragg = new THREE.Mesh(braggRingGeo, braggMat);
    bragg.position.y = zMm * S;
    bragg.renderOrder = 5;
    lowerBraggGroup.add(bragg);
  }
  const lowerDatumRing = new THREE.Mesh(
    trackGeo(buildChamferedCollar(R_RING - 0.08, R_RING + 0.08, 0.04, 0.01, 64)),
    pbr.stainless
  );
  lowerDatumRing.position.y = -0.35;
  lowerBraggGroup.add(lowerDatumRing);

  registerPart(
    {
      id: 'sapphire-lower-bragg',
      internalName: 'Lower_Volume_Bragg_Parallax_Planes_and_Compliant_Septum_Datum',
      parentId: null,
      layer: -1,
      explodeAxis: [0, -1, 0],
      explodeDistance: 0.92,
      materialPreset: 'sapphire',
    },
    lowerBraggGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER -2 : Lower Monocrystalline Hexagonal Sapphire Clock Body
  // ============================================================================
  const lowerBouleGroup = new THREE.Group();
  const lowerBouleMesh = new THREE.Mesh(halfBouleGeo, crystalLowerMat);
  lowerBouleMesh.position.y = -H_HALF * 0.5;
  lowerBouleMesh.renderOrder = 6;
  lowerBouleGroup.add(lowerBouleMesh);

  const lowerEdges = new THREE.LineSegments(trackGeo(new THREE.EdgesGeometry(halfBouleGeo, 24)), facetEdgeMat);
  lowerEdges.position.y = -H_HALF * 0.5;
  lowerEdges.renderOrder = 7;
  lowerBouleGroup.add(lowerEdges);

  registerPart(
    {
      id: 'sapphire-boule-lower',
      internalName: 'Lower_Hexagonal_Monocrystalline_Sapphire_Clock_Body',
      parentId: null,
      layer: -2,
      explodeAxis: [0, -1, 0],
      explodeDistance: 1.80,
      materialPreset: 'sapphire',
    },
    lowerBouleGroup,
    [0, -0.002, 0]
  );

  // ============================================================================
  // LAYER -3 : Matte-Black 3-Point Kinematic Optical Gimbal Mount &
  //            LIVE Theorem A18 Dark-Port Shadow-Hologram Detector Plate!
  // ============================================================================
  const mountGroup = new THREE.Group();
  const mountBaseY = -H_HALF - 0.95;

  // Heavy precision black-anodized circular optical mount base with brushed stainless datum ring
  const mountDeck = new THREE.Mesh(
    trackGeo(buildChamferedCollar(2.15, 3.45, 0.34, 0.06, 72)),
    pbr.anodizedBase
  );
  mountDeck.position.y = mountBaseY;
  const mountFloor = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(3.38, 3.44, 0.16, 72)),
    pbr.anodizedBase
  );
  mountFloor.position.y = mountBaseY - 0.18;
  const mountTrim = new THREE.Mesh(
    trackGeo(buildChamferedCollar(3.26, 3.36, 0.04, 0.01, 72)),
    pbr.anodizedBase
  );
  mountTrim.position.y = mountBaseY + 0.18;
  mountGroup.add(mountDeck, mountFloor, mountTrim);

  // 3-Point Nodal-Ring Flexural Gimbal Stanchions & Brass Micrometer Adjusters (120 deg symmetry)
  const jawGeo = trackGeo(new RoundedBoxGeometry(0.42, 0.96, 0.28, 2, 0.035));
  const thumbGeo = trackGeo(new THREE.CylinderGeometry(0.18, 0.18, 0.26, 24));
  const screwGeo = trackGeo(new THREE.CylinderGeometry(0.065, 0.065, 0.56, 24));
  for (let j = 0; j < 3; j++) {
    const ang = THREE.MathUtils.degToRad(j * 120 + 60);
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);

    const jaw = new THREE.Mesh(jawGeo, pbr.anodizedBase);
    jaw.position.set(2.88 * cosA, mountBaseY + 0.58, -2.88 * sinA);
    jaw.rotation.y = ang;
    mountGroup.add(jaw);

    const screw = new THREE.Mesh(screwGeo, pbr.stainless);
    screw.position.set(3.05 * cosA, mountBaseY + 0.78, -3.05 * sinA);
    screw.rotation.set(0, ang, Math.PI / 2);
    mountGroup.add(screw);

    const thumb = new THREE.Mesh(thumbGeo, pbr.machinedBrass);
    thumb.position.set(3.42 * cosA, mountBaseY + 0.78, -3.42 * sinA);
    thumb.rotation.set(0, ang, Math.PI / 2);
    mountGroup.add(thumb);
  }

  // Precision Dark Optical Shadow-Hologram Detector Plate (seated right in the gimbal center below crystal!)
  const detBezel = new THREE.Mesh(
    trackGeo(buildChamferedCollar(1.96, 2.22, 0.12, 0.025, 64)),
    pbr.machinedBrass
  );
  detBezel.position.y = mountBaseY + 0.06;
  mountGroup.add(detBezel);

  // LIVE Theorem A18 Dark-Port Shadow-Hologram Interference Pattern Shader!
  // Projects real-time 532nm emerald/cyan/gold fringes with pitch-dark topological pi-seam dark ports!
  const hologramMat = trackMat(
    new MeshBasicNodeMaterial({
      toneMapped: false,
    })
  );
  hologramMat.colorNode = Fn(() => {
    const p = uv().mul(2.0).sub(1.0); // [-1, 1]^2 across detector aperture
    const r = p.length();
    const theta = atan(p.y, p.x);

    // 1. Exact 12-sector pi-phase seam dark-port extinction lines: |sin(6 * theta)| -> 0 stays PITCH DARK!
    const seamFactor = abs(sin(theta.mul(6.0)));
    const piDarkPort = smoothstep(float(0.025), float(0.16), seamFactor);

    // 2. Central topological vortex dark core (Table 19.5d: m=1..11 dark filament core staying pitch black!)
    const coreDarkPort = smoothstep(float(0.055), float(0.14), r);

    // 3. Central 120-degree carry-trit dark interference notch
    const tritSeam = smoothstep(float(0.03), float(0.14), abs(sin(theta.mul(1.5).add(uTime.mul(0.25)))));
    const innerMask = smoothstep(float(0.45), float(0.22), r);
    const totalDarkMask = piDarkPort.mul(coreDarkPort).mul(mix(float(1.0), tritSeam, innerMask.mul(0.85)));

    // 4. Coherent 532 nm Fresnel diffraction fringes surrounding the pitch-dark pi-seams
    const fresnelRings = pow(cos(r.mul(26.0).sub(uTime.mul(2.6))).mul(0.5).add(0.5), float(1.4));
    const flankingBoost = exp(seamFactor.sub(0.16).mul(seamFactor.sub(0.16)).mul(-24.0)).mul(0.85);
    const apertureFade = smoothstep(float(0.98), float(0.42), r);
    const ringBand = exp(r.sub(0.62).mul(r.sub(0.62)).mul(-16.0)).mul(0.75);

    // Stage 1: coherent 532nm emerald + cyan/gold interference; Stage 2: adds multi-wavelength WDM spectral dispersion!
    const emerald532 = vec3(0.06, 0.42, 0.20);
    const cyanFringe = vec3(0.06, 0.28, 0.42);
    const amberFringe = vec3(0.42, 0.28, 0.08);
    const wdmPhase = theta.add(uTime.mul(0.4));
    const wdmT = clamp(sin(wdmPhase).mul(0.5).add(0.5), float(0.0), float(1.0));
    const wdmRamp = mix(
      mix(cyanFringe, emerald532, smoothstep(float(0.0), float(0.58), wdmT)),
      amberFringe,
      smoothstep(float(0.58), float(1.0), wdmT)
    );

    const stage1Col = mix(
      mix(cyanFringe, emerald532, fresnelRings),
      amberFringe,
      ringBand.mul(0.45)
    );
    const baseHue = mix(stage1Col, mix(emerald532, wdmRamp, float(0.72)), uStage2);

    const intensity = fresnelRings
      .mul(0.55)
      .add(flankingBoost)
      .add(ringBand)
      .mul(apertureFade)
      .mul(totalDarkMask)
      .mul(uOpticalContrast);
    // Deep matte-black detector substrate outside fringes so the pitch-dark pi-seams pop with 40+ dB contrast!
    const fringeColor = baseHue.mul(intensity).mul(0.15);
    return clamp(
      vec3(0.012, 0.016, 0.022).add(fringeColor),
      vec3(0.0, 0.0, 0.0),
      vec3(0.48, 0.48, 0.48)
    );
  })();

  const detectorDisc = new THREE.Mesh(
    trackGeo(new THREE.CircleGeometry(1.96, 64)),
    hologramMat
  );
  detectorDisc.rotation.x = -Math.PI / 2;
  detectorDisc.position.y = mountBaseY + 0.065;
  detectorDisc.renderOrder = 3;
  mountGroup.add(detectorDisc);

  registerPart(
    {
      id: 'sapphire-gimbal-detector',
      internalName: 'Black_Anodized_3Point_Kinematic_Gimbal_and_Live_DarkPort_Hologram_Detector',
      parentId: null,
      layer: -3,
      explodeAxis: [0, -1, 0],
      explodeDistance: 2.85,
      materialPreset: 'anodized',
    },
    mountGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // Ultra-Thin Technical Assembly Guide Hairlines (single draw call, explode > 0.02)
  // ============================================================================
  const guideAxes: [number, number][] = [[0, 0]];
  for (let i = 0; i < 6; i++) {
    const a = (i * TAU) / 6;
    guideAxes.push([R_PRISM * Math.cos(a), -R_PRISM * Math.sin(a)]);
  }
  const guideVerts = new Float32Array(guideAxes.length * 2 * 3);
  for (let i = 0; i < guideAxes.length; i++) {
    const [gx, gz] = guideAxes[i];
    guideVerts[i * 6 + 0] = gx;
    guideVerts[i * 6 + 1] = -1.5;
    guideVerts[i * 6 + 2] = gz;
    guideVerts[i * 6 + 3] = gx;
    guideVerts[i * 6 + 4] = 1.5;
    guideVerts[i * 6 + 5] = gz;
  }
  const guideGeo = trackGeo(new THREE.BufferGeometry());
  guideGeo.setAttribute('position', new THREE.BufferAttribute(guideVerts, 3));
  const guideMat = trackMat(
    new THREE.LineBasicMaterial({
      color: 0x6ad4b8,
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
  // S09 PHYSICAL SUB-ASSEMBLIES BOUND TO `physicalParameterAbiV2.ts`:
  //   1. Internal Prime-Grouped Disc Layering (`sapphire-disc-layers`)
  //   2. Prime-Grouped Phase Domain Bubbles (`sapphire-phase-bubbles`)
  //   3. Acoustic Standing-Wave Modulation Lens (`sapphire-acoustic-lens`)
  //   4. Symmetrical Mirrored Tesla-Valve Exchange Channels (`sapphire-mirrored-tesla`)
  // ============================================================================

  // 1. Internal Prime-Grouped Disc Layering (7 representative axial disc planes in [-0.85, +0.85])
  const discLayerGroup = new THREE.Group();
  const discLayerCount = 7;
  const discLayerRings: THREE.Mesh[] = [];
  const discLayerBaseY: number[] = [];
  const discLayerMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    })
  );
  discLayerMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    const pulse = float(0.65).add(uAcousticCosPhi.mul(0.25));
    return vec3(0.14, 0.72, 1.05).mul(pulse).mul(0.32).mul(uDiagnosticFade);
  })();
  discLayerMat.opacityNode = uDiagnosticFade;

  for (let l = 0; l < discLayerCount; l++) {
    const zNorm = -0.85 + (1.7 * l) / (discLayerCount - 1);
    const rFactor = Math.sqrt(Math.max(0.15, 1.0 - zNorm * zNorm));
    const rOuter = R_RING * 0.86 * rFactor;
    const rInner = Math.max(0.18, rOuter - 0.14);
    const ringGeo = trackGeo(new THREE.RingGeometry(rInner, rOuter, 48));
    ringGeo.rotateX(-Math.PI / 2);
    const ringMesh = new THREE.Mesh(ringGeo, discLayerMat);
    const yBase = zNorm * H_HALF * 0.52;
    ringMesh.position.y = yBase;
    ringMesh.renderOrder = 4;
    discLayerRings.push(ringMesh);
    discLayerBaseY.push(yBase);
    discLayerGroup.add(ringMesh);
  }
  registerPart(
    {
      id: 'sapphire-disc-layers',
      internalName: 'Internal_Prime_Grouped_Disc_Layering',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.45,
      materialPreset: 'sapphire',
    },
    discLayerGroup,
    [0, 0, 0]
  );

  // 2. Prime-Grouped Phase Domain Bubbles (36 bubbles: 3 prime sub-domains x 12 vessels)
  const bubbleCount = ABI.stage1.vesselCount * 3;
  const bubbleGeo = trackGeo(new THREE.SphereGeometry(0.068, 24, 16));
  const bubbleMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  // Live 12-channel phase-domain state (solver-driven colour): visible assembled, quietly calibrated
  bubbleMat.colorNode = vec3(0.62, 0.62, 0.62);
  bubbleMat.opacityNode = float(0.55);
  const phaseBubbleMesh = new THREE.InstancedMesh(bubbleGeo, bubbleMat, bubbleCount);
  phaseBubbleMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  phaseBubbleMesh.renderOrder = 6;
  const bubbleScratchColor = new THREE.Color();
  for (let v = 0; v < ABI.stage1.vesselCount; v++) {
    const basePhi = (v * TAU) / ABI.stage1.vesselCount;
    for (let sub = 0; sub < 3; sub++) {
      const idx = v * 3 + sub;
      const subAng = basePhi + (sub - 1) * 0.14;
      const rSub = R_RING * (0.86 + sub * 0.08);
      const ySub = (sub - 1) * 0.16;
      dummy.position.set(rSub * Math.cos(subAng), ySub, -rSub * Math.sin(subAng));
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      phaseBubbleMesh.setMatrixAt(idx, dummy.matrix);
      const [cr, cg, cb] = wdmChannelColor(v, ABI.stage1.vesselCount);
      bubbleScratchColor.setRGB(cr, cg, cb);
      phaseBubbleMesh.setColorAt(idx, bubbleScratchColor);
    }
  }
  phaseBubbleMesh.instanceMatrix.needsUpdate = true;
  if (phaseBubbleMesh.instanceColor) phaseBubbleMesh.instanceColor.needsUpdate = true;
  registerPart(
    {
      id: 'sapphire-phase-bubbles',
      internalName: 'Prime_Grouped_Phase_Domain_Bubbles_12ch_S3',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.25,
      materialPreset: 'fluidActive',
    },
    phaseBubbleMesh,
    [0, 0, 0]
  );

  // 3. Acoustic Standing-Wave Modulation Lens (concentric transducer lens collar + standing-wave toroid)
  const acousticLensGroup = new THREE.Group();
  const acousticLensGeo = trackGeo(new THREE.TorusGeometry(R_RING * 1.12, 0.055, 24, 72));
  acousticLensGeo.rotateX(Math.PI / 2);
  const acousticLensMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  acousticLensMat.colorNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    const modAmp = float(0.6).add(uAcousticCosPhi.mul(0.35)).add(uEpsRadialMag.mul(4.0));
    const curvTint = clamp(uAlphaZCurv.mul(2.5), float(0.0), float(1.0));
    return mix(vec3(0.12, 0.42, 0.58), vec3(0.58, 0.38, 0.12), curvTint)
      .mul(modAmp)
      .mul(0.32)
      .mul(uDiagnosticFade);
  })();
  acousticLensMat.opacityNode = uDiagnosticFade;
  const acousticLensRing = new THREE.Mesh(acousticLensGeo, acousticLensMat);
  acousticLensRing.renderOrder = 5;
  const acousticLensInnerRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(R_RING * 0.62, 0.032, 24, 64)).rotateX(Math.PI / 2),
    acousticLensMat
  );
  acousticLensInnerRing.renderOrder = 5;
  acousticLensGroup.add(acousticLensRing, acousticLensInnerRing);
  registerPart(
    {
      id: 'sapphire-acoustic-lens',
      internalName: 'Acoustic_Standing_Wave_Modulation_Lens',
      parentId: null,
      layer: 1,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.68,
      materialPreset: 'channelWave',
    },
    acousticLensGroup,
    [0, 0, 0]
  );

  // 4. Symmetrical Mirrored Tesla-Valve Exchange Channels (12 forward + 12 mirrored reverse loops)
  const teslaGroup = new THREE.Group();
  const teslaForwardMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  teslaForwardMat.colorNode = Fn(() => {
    const flowGlow = float(0.55).add(clamp(abs(uTeslaForward), float(0.0), float(1.5)).mul(0.55));
    return vec3(0.10, 0.46, 0.34).mul(flowGlow).mul(0.32).mul(uDiagnosticFade);
  })();
  teslaForwardMat.opacityNode = uDiagnosticFade;

  const teslaReverseMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  teslaReverseMat.colorNode = Fn(() => {
    const flowGlow = float(0.55).add(clamp(abs(uTeslaReverse), float(0.0), float(1.5)).mul(0.55));
    return vec3(0.52, 0.32, 0.10).mul(flowGlow).mul(0.32).mul(uDiagnosticFade);
  })();
  teslaReverseMat.opacityNode = uDiagnosticFade;

  for (let k = 0; k < ABI.stage1.vesselCount; k++) {
    const a0 = (k * TAU) / ABI.stage1.vesselCount;
    const a1 = ((k + 1) * TAU) / ABI.stage1.vesselCount;
    const aMid = 0.5 * (a0 + a1);
    const rIn = R_RING * 0.90;
    const rOut = R_RING * 1.10;

    // Forward Tesla-valve curved branch (+y arch)
    const fwdCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(R_RING * Math.cos(a0), 0.04, -R_RING * Math.sin(a0)),
      new THREE.Vector3(rOut * Math.cos(a0 + 0.16), 0.11, -rOut * Math.sin(a0 + 0.16)),
      new THREE.Vector3(rIn * Math.cos(aMid), 0.08, -rIn * Math.sin(aMid)),
      new THREE.Vector3(R_RING * Math.cos(a1), 0.04, -R_RING * Math.sin(a1)),
    ]);
    const fwdMesh = new THREE.Mesh(
      trackGeo(new THREE.TubeGeometry(fwdCurve, 14, 0.018, 6, false)),
      teslaForwardMat
    );
    fwdMesh.renderOrder = 5;

    // Mirrored reverse Tesla-valve branch (-y symmetric reflection)
    const revCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(R_RING * Math.cos(a1), -0.04, -R_RING * Math.sin(a1)),
      new THREE.Vector3(rOut * Math.cos(a1 - 0.16), -0.11, -rOut * Math.sin(a1 - 0.16)),
      new THREE.Vector3(rIn * Math.cos(aMid), -0.08, -rIn * Math.sin(aMid)),
      new THREE.Vector3(R_RING * Math.cos(a0), -0.04, -R_RING * Math.sin(a0)),
    ]);
    const revMesh = new THREE.Mesh(
      trackGeo(new THREE.TubeGeometry(revCurve, 14, 0.018, 6, false)),
      teslaReverseMat
    );
    revMesh.renderOrder = 5;

    teslaGroup.add(fwdMesh, revMesh);
  }
  registerPart(
    {
      id: 'sapphire-mirrored-tesla',
      internalName: 'Symmetrical_Mirrored_Tesla_Valve_Exchange_Channels',
      parentId: null,
      layer: -1,
      explodeAxis: [0, -1, 0],
      explodeDistance: 0.55,
      materialPreset: 'channelWave',
    },
    teslaGroup,
    [0, 0, 0]
  );

  // ============================================================================
  // LAYER 0 (Authoritative Adaptive Particle Projection — Cap Lifted to 65,536!)
  // Supports full computational populations N = 64 .. 1,048,576 via adaptive
  // instanced rendering (`SapphireAuthoritativeParticleBuffer`) with dynamic resize.
  // ============================================================================
  const authoritativeBuffer = new SapphireAuthoritativeParticleBuffer(
    Math.min(SAPPHIRE_MAX_RENDERED_INSTANCES, Math.max(64, initialMaxInstances))
  );
  const authParticleGeo = trackGeo(new THREE.IcosahedronGeometry(0.03, 1));
  const authParticleMat = trackMat(
    new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    })
  );
  // World-space soft radial light core (same frame as every other CAD material); NaN-guarded,
  // falloff folded into colour so additive blending never depends on an alpha path.
  authParticleMat.colorNode = Fn(() => {
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const falloff = pow(smoothstep(float(0.0), float(1.0), ndv), float(1.6));
    const gain = mix(float(0.85), float(2.3), smoothstep(float(0.72), float(1.0), ndv));
    return vec3(max(gain.mul(falloff), float(0.0)));
  })();

  const authParticleHolder = new THREE.Group();
  const scratchMatrix = new THREE.Matrix4();
  const scratchColor = new THREE.Color();

  const createInstancedParticleMesh = (capacity: number): THREE.InstancedMesh => {
    const mesh = new THREE.InstancedMesh(authParticleGeo, authParticleMat, capacity);
    mesh.count = 0;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.renderOrder = 8;
    mesh.userData.cadPartId = 'sapphire-authoritative-particles';
    scratchMatrix.makeTranslation(0, 0, 0);
    scratchColor.setRGB(0.2, 0.85, 0.7);
    mesh.setMatrixAt(0, scratchMatrix);
    mesh.setColorAt(0, scratchColor);
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) {
      mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
      mesh.instanceColor.needsUpdate = true;
    }
    return mesh;
  };

  let authoritativeParticleMesh = createInstancedParticleMesh(authoritativeBuffer.maxParticles);
  let currentMeshCapacity = authoritativeBuffer.maxParticles;
  authParticleHolder.add(authoritativeParticleMesh);

  const ensureMeshCapacity = (neededCapacity: number) => {
    if (neededCapacity <= currentMeshCapacity) return;
    authParticleHolder.remove(authoritativeParticleMesh);
    authoritativeParticleMesh.dispose();
    const nextCap = Math.min(SAPPHIRE_MAX_RENDERED_INSTANCES, neededCapacity);
    authoritativeParticleMesh = createInstancedParticleMesh(nextCap);
    currentMeshCapacity = nextCap;
    authParticleHolder.add(authoritativeParticleMesh);
  };

  registerPart(
    {
      id: 'sapphire-authoritative-particles',
      internalName: 'Authoritative_Adaptive_ABI_V2_and_RV32_Particle_Population',
      parentId: null,
      layer: 0,
      explodeAxis: [0, 1, 0],
      explodeDistance: 0.0,
      materialPreset: 'coreFilament',
    },
    authParticleHolder,
    [0, 0, 0]
  );

  let hasAuthoritativeFrame = false;
  let lastSyncResult: SapphireBufferSyncResult | null = null;

  const uploadBufferToInstancedMesh = (sync: SapphireBufferSyncResult) => {
    ensureMeshCapacity(authoritativeBuffer.maxParticles);
    const count = Math.min(sync.renderedParticleCount, currentMeshCapacity);
    authoritativeParticleMesh.count = count;

    // Scale instance particle size smoothly so dense 16k-65k clouds stay crisp while small 51-64 sets remain readable
    const scale = count <= 128 ? 1.65 : count <= 2048 ? 0.95 : count <= 16384 ? 0.58 : 0.40;
    const matArr = authoritativeParticleMesh.instanceMatrix.array as Float32Array;
    const posArr = authoritativeBuffer.positionArray;
    const colArr = authoritativeBuffer.colorArray;

    for (let i = 0; i < count; i++) {
      const mOff = i * 16;
      const pOff = i * 3;
      const isSelected = sync.selectedParticleRenderedSlot === i;
      const s = isSelected ? scale * 2.2 : scale;
      matArr[mOff + 0] = s;
      matArr[mOff + 1] = 0;
      matArr[mOff + 2] = 0;
      matArr[mOff + 3] = 0;
      matArr[mOff + 4] = 0;
      matArr[mOff + 5] = s;
      matArr[mOff + 6] = 0;
      matArr[mOff + 7] = 0;
      matArr[mOff + 8] = 0;
      matArr[mOff + 9] = 0;
      matArr[mOff + 10] = s;
      matArr[mOff + 11] = 0;
      matArr[mOff + 12] = posArr[pOff + 0];
      matArr[mOff + 13] = posArr[pOff + 1];
      matArr[mOff + 14] = posArr[pOff + 2];
      matArr[mOff + 15] = 1;

      if (isSelected) {
        scratchColor.setRGB(1.0, 0.98, 0.55);
      } else {
        displayPhysicsColor(colArr[pOff + 0], colArr[pOff + 1], colArr[pOff + 2], scratchColor);
      }
      authoritativeParticleMesh.setColorAt(i, scratchColor);
    }

    authoritativeParticleMesh.instanceMatrix.needsUpdate = true;
    if (authoritativeParticleMesh.instanceColor) {
      authoritativeParticleMesh.instanceColor.needsUpdate = true;
    }

    // Authoritative hologram phase derives strictly from executed state (NEVER wall-clock time)
    uTime.value = sync.authoritativePhaseRad;
    hasAuthoritativeFrame = true;
    lastSyncResult = sync;
  };

  const applyAuthoritativeFrame = (
    frame: ViewerProjectionFrame,
    opts?: AdaptiveSamplingOptions
  ): SapphireBufferSyncResult => {
    const sync = authoritativeBuffer.syncFromProjectionFrame(frame, opts);
    uploadBufferToInstancedMesh(sync);
    return sync;
  };

  const applyStackedV2Frame = (
    frame: StackedV2RenderInput,
    opts?: AdaptiveSamplingOptions
  ): SapphireBufferSyncResult => {
    const sync = authoritativeBuffer.syncFromStackedV2Frame(frame, opts);
    uploadBufferToInstancedMesh(sync);
    return sync;
  };

  const applySolverSnapshot = (snap: LivePhysicalSolverSnapshot) => {
    uAcousticCosPhi.value = snap.instantCosPhiAc;
    uEpsRadialMag.value = snap.parameters.epsRadialMag;
    uAlphaZCurv.value = snap.parameters.alphaZCurv;
    uEpsAxialShift.value = snap.parameters.epsAxialShift;
    uTeslaForward.value = snap.mirroredTesla.branchForwardFlow;
    uTeslaReverse.value = snap.mirroredTesla.branchReverseFlow;
    // Drive hologram detector contrast directly from calculated Theorem A18 optical intensity
    const meanIntensity =
      snap.sectorOpticalIntensitiesTotal.reduce((a, b) => a + b, 0) /
      Math.max(1, snap.sectorOpticalIntensitiesTotal.length);
    uOpticalContrast.value = 0.35 + 0.85 * meanIntensity;
    uTime.value = snap.instantAcousticPhaseRad;
    hasAuthoritativeFrame = true;

    // Physically deform acoustic modulation lens & internal disc layers from calculated solver outputs
    const magScale = Math.max(0.72, Math.min(1.28, snap.radialMagEquator));
    acousticLensGroup.scale.set(magScale, 1.0, magScale);
    const axialSceneShift = snap.axialShiftNorm * H_HALF * 0.52;
    for (let l = 0; l < discLayerRings.length; l++) {
      const zNorm = -0.85 + (1.7 * l) / (discLayerRings.length - 1);
      const localMag =
        1.0 +
        snap.parameters.epsRadialMag *
          snap.instantCosPhiAc *
          (1.0 - snap.parameters.alphaZCurv * zNorm * zNorm);
      discLayerRings[l].scale.set(localMag, 1.0, localMag);
      discLayerRings[l].position.y = discLayerBaseY[l] + axialSceneShift;
    }

    // Color 36 prime-grouped phase domain bubbles from live 12-channel S3 bitmask & sector optical readout
    for (let v = 0; v < ABI.stage1.vesselCount; v++) {
      const bit = (snap.activePhase12Mask >>> v) & 1;
      const optI = snap.sectorOpticalIntensitiesTotal[v] ?? 0.5;
      const [cr, cg, cb] = wdmChannelColor(v, ABI.stage1.vesselCount);
      for (let sub = 0; sub < 3; sub++) {
        const idx = v * 3 + sub;
        const boost = bit ? 0.85 + 0.5 * optI : 0.32 + 0.35 * optI;
        bubbleScratchColor.setRGB(
          Math.min(1.0, cr * boost + (bit ? 0.15 : 0.0)),
          Math.min(1.0, cg * boost + (bit ? 0.25 : 0.05)),
          Math.min(1.0, cb * boost + (bit ? 0.08 : 0.22))
        );
        phaseBubbleMesh.setColorAt(idx, bubbleScratchColor);
      }
    }
    if (phaseBubbleMesh.instanceColor) phaseBubbleMesh.instanceColor.needsUpdate = true;
  };

  const setStage = (stage: SapphireStageKind) => {
    stage1Group.visible = stage === 'stage1';
    stage2Group.visible = stage === 'stage2';
    uStage2.value = stage === 'stage2' ? 1.0 : 0.0;
  };

  const updateGateVisuals = (
    _gate: CadGateView,
    _timeSec: number,
    _ledger: BenchLedgerSnapshot,
    _camPos: THREE.Vector3,
    explodeAmount = 0
  ) => {
    uExplode.value = explodeAmount;
    // Zero decorative wall-clock drift in Sapphire prototype mode: uTime updates ONLY from solver/engine state
    void hasAuthoritativeFrame;
    const expState = computeSapphireLayerExplode(explodeAmount);
    const diagnosticsVisible = explodeAmount > 0.06;
    upperBraggGroup.visible = diagnosticsVisible;
    lowerBraggGroup.visible = diagnosticsVisible;
    discLayerGroup.visible = diagnosticsVisible;
    acousticLensGroup.visible = diagnosticsVisible;
    teslaGroup.visible = diagnosticsVisible;
    septumInst.visible = diagnosticsVisible;

    const fadeT = Math.max(0, Math.min(1, (expState.explode - 0.08) / 0.37));
    const diagnosticFade = fadeT * fadeT * (3 - 2 * fadeT);
    guideLines.visible = expState.showGuides && diagnosticsVisible;
    if (guideLines.visible) {
      const [yMin, yMax] = expState.guideSpanY;
      const posAttr = guideGeo.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < guideAxes.length; i++) {
        posAttr.setY(i * 2, yMin);
        posAttr.setY(i * 2 + 1, yMax);
      }
      posAttr.needsUpdate = true;
      guideMat.opacity = 0.25 * expState.guideOpacity * diagnosticFade;
    }
  };

  return {
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
    root,
    parts,
    setStage,
    applyAuthoritativeFrame,
    applyStackedV2Frame,
    applySolverSnapshot,
    getPhysicalAnnotations: () => SAPPHIRE_PHYSICAL_ANNOTATIONS,
    getAuthoritativeBuffer: () => authoritativeBuffer,
    getLastSyncResult: () => lastSyncResult,
    getAuthoritativeMesh: () => authoritativeParticleMesh,
    updateGateVisuals,
    dispose: () => {
      authoritativeParticleMesh.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      pbr.dispose();
    },
  };
}
