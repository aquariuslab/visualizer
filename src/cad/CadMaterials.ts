import * as THREE from 'three';
import {
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  PMREMGenerator,
  WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  Discard,
  abs,
  cameraPosition,
  clamp,
  dot,
  exp,
  float,
  max,
  mix,
  normalize,
  normalWorld,
  positionLocal,
  positionWorld,
  pow,
  sin,
  smoothstep,
  vec3,
} from 'three/tsl';
import type { SectionUniforms } from '../scene/Materials';

/**
 * Shared TSL meridional clipping node for CAD PBR materials.
 * Attached to `opacityNode` or `emissiveNode` so PBR lighting/IBL remains untouched.
 */
function applyCadSectionClip(
  mat: MeshStandardNodeMaterial | MeshPhysicalNodeMaterial,
  section: SectionUniforms,
  baseEmissive: [number, number, number] = [0, 0, 0]
): void {
  mat.emissiveNode = Fn(() => {
    If(section.uSectionEnabled.greaterThan(0.5), () => {
      const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
      If(d.greaterThan(0.0), () => {
        Discard();
      });
    });
    return vec3(baseEmissive[0], baseEmissive[1], baseEmissive[2]);
  })();
}

/** Section clipping plus a restrained optical rim; the glass face itself stays non-emissive. */
function applyCadOpticalSectionClip(
  mat: MeshPhysicalNodeMaterial,
  section: SectionUniforms,
  rimEmissive: [number, number, number],
  rimPower: number
): void {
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
    const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(rimPower));
    return vec3(rimEmissive[0], rimEmissive[1], rimEmissive[2]).mul(rim);
  })();
}

/**
 * High-contrast dark photographic product-studio PMREM environment for precision hardware CAD.
 * A single narrow grazing key and two small rim sources leave deep negative fill between crisp
 * metallic highlights; the almost-black bounce only keeps downward chamfers legible.
 */
export function createCadStudioEnvironment(renderer: WebGPURenderer): THREE.Texture {
  const pmrem = new PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x030508);

  const disposables: { dispose: () => void }[] = [];
  const addLightStrip = (
    w: number,
    h: number,
    pos: [number, number, number],
    col: [number, number, number]
  ) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new MeshBasicNodeMaterial({ side: THREE.DoubleSide, toneMapped: false });
    mat.colorNode = vec3(col[0], col[1], col[2]);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.lookAt(0, 0, 0);
    envScene.add(mesh);
    disposables.push(geo, mat);
  };

  // Tight warm-white overhead key, set back to rake top facets rather than flood the instrument.
  addLightStrip(18, 0.85, [2.5, 15.5, -7.5], [3.2, 3.13, 3.0]);
  // Crystalline behind-left rim: 0.75 : 0.90 : 1.00 at 1.6 peak radiance.
  addLightStrip(12, 1.0, [-13.5, 5.0, -10.0], [1.2, 1.44, 1.6]);
  // Low right amber micro-kicker for copper and instrument brass.
  addLightStrip(7, 0.55, [13.0, 1.8, 5.5], [1.0, 0.62, 0.34]);
  // Negative-fill floor with only a trace of cool bounce.
  addLightStrip(24, 24, [0, -14, 0], [0.022, 0.026, 0.03]);

  const rt = pmrem.fromScene(envScene, 0.018);
  disposables.forEach((d) => d.dispose());
  pmrem.dispose();
  return rt.texture;
}

export interface CadPbrMaterialSet {
  pmmaUpper: MeshPhysicalNodeMaterial;
  pmmaLower: MeshPhysicalNodeMaterial;
  stainless: MeshPhysicalNodeMaterial;
  brushedTitanium: MeshPhysicalNodeMaterial;
  stainlessDarkRecess: MeshStandardNodeMaterial;
  anodizedBase: MeshPhysicalNodeMaterial;
  anodizedBobbin: MeshStandardNodeMaterial;
  woundCopper: MeshPhysicalNodeMaterial;
  machinedBrass: MeshPhysicalNodeMaterial;
  viton: MeshPhysicalNodeMaterial;
  ferrite: MeshStandardNodeMaterial;
  sapphire: MeshPhysicalNodeMaterial;
  quartzLiner: MeshPhysicalNodeMaterial;
  matteRubber: MeshStandardNodeMaterial;
  dispose: () => void;
}

/**
 * Create the complete physically-based CAD material library (100% PBR NodeMaterials,
 * zero MeshBasicNodeMaterial mush, full WebGPU + WebGL2 compatibility).
 */
export function createCadPbrMaterials(section: SectionUniforms): CadPbrMaterialSet {
  // 1. Cast Optical PMMA (IOR 1.49): diamond-polished acrylic with crystal-clear interior view
  // and razor-sharp Fresnel machined-edge definition (never milky gray soup!).
  const makePmma = (isUpper: boolean) => {
    const mat = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(isUpper ? 0x0d1116 : 0x0c1015), // clear acrylic: no diffuse albedo
      metalness: 0.0,
      roughness: 0.055,
      ior: 1.49,
      reflectivity: 0.5,
      clearcoat: 1.0,
      clearcoatRoughness: 0.035,
      envMapIntensity: 1.1,
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
    });

    // Normal incidence remains almost invisible. Opacity is reserved for grazing rims and bevels.
    const baseOpacity = isUpper ? 0.04 : 0.045;
    mat.opacityNode = Fn(() => {
      const N = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
      const oneMinus = max(float(1.0).sub(ndv), float(1e-5));
      const rim = pow(oneMinus, float(3.8));
      const bevel = clamp(float(1.0).sub(abs(N.y)), float(0.0), float(1.0));
      const rimOpacity = rim.mul(float(0.38).add(bevel.mul(0.06)));
      return clamp(float(baseOpacity).add(rimOpacity), float(baseOpacity), float(0.5));
    })();

    applyCadOpticalSectionClip(mat, section, [0.018, 0.032, 0.05], 4.2);
    return mat;
  };

  const pmmaUpper = makePmma(true);
  const pmmaLower = makePmma(false);

  // 2. Brushed 316L Stainless Steel (M4 cap screws, washers, dowels, retaining collars)
  const stainless = new MeshPhysicalNodeMaterial({
    color: new THREE.Color(0xd2d8df),
    metalness: 1.0,
    roughness: 0.34,
    clearcoat: 0.12,
    clearcoatRoughness: 0.20,
    envMapIntensity: 0.5,
  });
  stainless.anisotropy = 0.35;
  stainless.anisotropyRotation = Math.PI * 0.5;
  stainless.roughnessNode = Fn(() => {
    const p = positionLocal;
    const brush = sin(p.y.mul(180.0).add(p.x.mul(35.0))).mul(0.008);
    return clamp(float(0.34).add(brush), float(0.32), float(0.36));
  })();
  applyCadSectionClip(stainless, section);

  // Cooler brushed titanium for instrument-grade turned fasteners and collars.
  const brushedTitanium = new MeshPhysicalNodeMaterial({
    color: new THREE.Color(0x9aa3ad),
    metalness: 1.0,
    roughness: 0.4,
    envMapIntensity: 0.5,
  });
  brushedTitanium.anisotropy = 0.35;
  brushedTitanium.anisotropyRotation = Math.PI * 0.5;
  applyCadSectionClip(brushedTitanium, section);

  // 3. Dark recessed steel (hex Allen socket cavities inside M4 SHCS heads)
  const stainlessDarkRecess = new MeshStandardNodeMaterial({
    color: new THREE.Color(0x181c22),
    metalness: 0.85,
    roughness: 0.55,
    envMapIntensity: 0.65,
  });
  applyCadSectionClip(stainlessDarkRecess, section);

  // 4. Bead-Blasted Black-Anodized 6061-T6 Aluminum (optical baseplate, encoder ring, sensor blocks)
  // Bead-blasted black anodize is a dyed oxide: low, soft specular and a deep body (art-director pass)
  const anodizedBase = new MeshPhysicalNodeMaterial({
    color: new THREE.Color(0x101318),
    metalness: 0.25,
    roughness: 0.6,
    clearcoat: 0.0,
    envMapIntensity: 0.8,
  });
  anodizedBase.roughnessNode = Fn(() => {
    const p = positionLocal;
    const radial = sin(p.x.mul(90.0)).mul(sin(p.z.mul(90.0))).mul(0.02);
    return clamp(float(0.6).add(radial), float(0.54), float(0.66));
  })();
  applyCadSectionClip(anodizedBase, section);

  // 5. Dark Anodized Coil Bobbins & Retaining Bezels
  const anodizedBobbin = new MeshStandardNodeMaterial({
    color: new THREE.Color(0x171b21),
    metalness: 0.45,
    roughness: 0.42,
    envMapIntensity: 0.9,
  });
  applyCadSectionClip(anodizedBobbin, section);

  // 6. Warm machined magnet-wire copper. Fine, shallow turning marks merge into a soft sheen
  // at normal viewing distance instead of reading as high-contrast painted stripes.
  const copperBase = new THREE.Color(0xb9764c);
  const woundCopper = new MeshPhysicalNodeMaterial({
    color: copperBase,
    metalness: 1.0,
    roughness: 0.27,
    clearcoat: 0.0,
    envMapIntensity: 0.75,
  });
  woundCopper.colorNode = Fn(() => {
    const p = positionLocal;
    const turn = sin(p.y.mul(840.0)).mul(0.5).add(0.5);
    const wireCrown = pow(turn, float(0.75));
    const brightWire = vec3(copperBase.r, copperBase.g, copperBase.b);
    const darkGroove = brightWire.mul(0.62);
    return mix(darkGroove, brightWire, wireCrown);
  })();
  woundCopper.roughnessNode = Fn(() => {
    const p = positionLocal;
    const turn = sin(p.y.mul(840.0)).mul(0.5).add(0.5);
    return mix(float(0.285), float(0.255), pow(turn, float(0.75)));
  })();
  applyCadSectionClip(woundCopper, section);

  // 7. Muted machined C360 Instrument Brass (Swagelok fittings, manifold bosses)
  const machinedBrass = new MeshPhysicalNodeMaterial({
    color: new THREE.Color(0xc4a15e),
    metalness: 1.0,
    roughness: 0.26,
    clearcoat: 0.0,
    envMapIntensity: 0.7,
  });
  applyCadSectionClip(machinedBrass, section);

  // 8. Glossy Black Viton Fluoroelastomer O-Rings
  const viton = new MeshPhysicalNodeMaterial({
    color: new THREE.Color(0x0d1014),
    metalness: 0.04,
    roughness: 0.30,
    clearcoat: 0.72,
    clearcoatRoughness: 0.15,
    envMapIntensity: 1.55,
  });
  applyCadSectionClip(viton, section);

  // 9. Laminated MnZn 3C90 Sintered Ferrite Quadrupole Pole Shoes
  const ferrite = new MeshStandardNodeMaterial({
    color: new THREE.Color(0x2d333d),
    metalness: 0.58,
    roughness: 0.35,
    envMapIntensity: 1.25,
  });
  ferrite.colorNode = Fn(() => {
    const p = positionLocal;
    const lam = sin(p.x.mul(360.0).add(p.z.mul(360.0))).mul(0.5).add(0.5);
    return mix(vec3(0.13, 0.15, 0.19), vec3(0.24, 0.27, 0.32), lam);
  })();
  applyCadSectionClip(ferrite, section);

  // 10. Optical Sapphire Thermal/Optical Pole Windows (IOR 1.77, subtle blue-violet AR sheen)
  const sapphire = new MeshPhysicalNodeMaterial({
    color: new THREE.Color(0x0b0f15),
    metalness: 0.0,
    roughness: 0.04,
    ior: 1.77,
    clearcoat: 1.0,
    clearcoatRoughness: 0.03,
    envMapIntensity: 1.05,
    transparent: true,
    depthWrite: false,
  });
  sapphire.opacityNode = Fn(() => {
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(3.4));
    return clamp(float(0.045).add(rim.mul(0.40)), float(0.045), float(0.48));
  })();
  applyCadOpticalSectionClip(sapphire, section, [0.014, 0.026, 0.05], 4.0);

  // 11. Precision Optical Quartz Reference Bore Liner (central K = 0 null cylinder)
  const quartzLiner = new MeshPhysicalNodeMaterial({
    color: new THREE.Color(0x0c1014),
    metalness: 0.0,
    roughness: 0.05,
    ior: 1.46,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
    envMapIntensity: 1.1,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  quartzLiner.opacityNode = Fn(() => {
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(3.2));
    return clamp(float(0.04).add(rim.mul(0.42)), float(0.04), float(0.48));
  })();
  applyCadOpticalSectionClip(quartzLiner, section, [0.012, 0.022, 0.04], 4.0);

  // 12. Matte Neoprene Vibration-Isolation Feet
  const matteRubber = new MeshStandardNodeMaterial({
    color: new THREE.Color(0x111418),
    metalness: 0.02,
    roughness: 0.78,
    envMapIntensity: 0.65,
  });
  applyCadSectionClip(matteRubber, section);

  const allMats = [
    pmmaUpper,
    pmmaLower,
    stainless,
    brushedTitanium,
    stainlessDarkRecess,
    anodizedBase,
    anodizedBobbin,
    woundCopper,
    machinedBrass,
    viton,
    ferrite,
    sapphire,
    quartzLiner,
    matteRubber,
  ];

  return {
    pmmaUpper,
    pmmaLower,
    stainless,
    brushedTitanium,
    stainlessDarkRecess,
    anodizedBase,
    anodizedBobbin,
    woundCopper,
    machinedBrass,
    viton,
    ferrite,
    sapphire,
    quartzLiner,
    matteRubber,
    dispose: () => {
      allMats.forEach((m) => m.dispose());
    },
  };
}

/** Matte architectural obsidian with a soft clearcoat reflection and microscopic roughness variation. */
export function createObsidianPlinthMaterial(): MeshPhysicalNodeMaterial {
  const mat = new MeshPhysicalNodeMaterial({
    color: new THREE.Color(0x040507),
    metalness: 0.0,
    roughness: 0.5,
    clearcoat: 0.16,
    clearcoatRoughness: 0.34,
    envMapIntensity: 0.18,
  });
  mat.roughnessNode = Fn(() => {
    const p = positionLocal;
    const broad = sin(p.x.mul(37.0).add(p.z.mul(29.0)).add(p.y.mul(17.0)));
    const fine = sin(p.z.mul(43.0).sub(p.x.mul(13.0)));
    const variation = broad.mul(fine).mul(0.004);
    return clamp(float(0.5).add(variation), float(0.496), float(0.504));
  })();
  return mat;
}

/**
 * Centered void-floor disc: black contact occlusion, a very faint cool reflected pool, and
 * an exactly zero outer field. Alpha also reaches zero before the geometry boundary.
 */
export function createVoidFloorMaterial(radius: number): MeshBasicNodeMaterial {
  const safeRadius = Math.max(radius, 1e-4);
  const mat = new MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    toneMapped: false,
  });

  mat.colorNode = Fn(() => {
    const r = positionLocal.length();
    const r2 = r.mul(r);
    const poolRadius = safeRadius * 0.16;
    const contactRadius = safeRadius * 0.045;

    const pool = exp(r2.div(float(poolRadius * poolRadius)).mul(-1.0));
    const contactCore = exp(r2.div(float(contactRadius * contactRadius)).mul(-1.0));
    const contactShadow = float(1.0).sub(contactCore.mul(0.92));
    const edgeFade = float(1.0).sub(
      smoothstep(float(safeRadius * 0.46), float(safeRadius * 0.78), r)
    );

    return vec3(0.0035, 0.008, 0.02).mul(pool).mul(contactShadow).mul(edgeFade);
  })();

  mat.opacityNode = Fn(() => {
    const r = positionLocal.length();
    return float(1.0).sub(
      smoothstep(float(safeRadius * 0.52), float(safeRadius * 0.82), r)
    );
  })();

  return mat;
}
