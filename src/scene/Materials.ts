import * as THREE from 'three';
import {
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  PMREMGenerator,
  UniformNode,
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
  dot,
  exp,
  float,
  mix,
  max,
  normalize,
  normalWorld,
  positionWorld,
  pow,
  reflect,
  reflector,
  sin,
  smoothstep,
  tanh,
  texture,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { gaussianBlur } from 'three/addons/tsl/display/GaussianBlurNode.js';
import { VESSEL_BREATH_SCALE } from '../math/ringCoupling';
import { TIER_CONFIGS, type QualityTier } from '../state/store';

export interface SectionUniforms {
  /** 0 = disabled, 1 = active meridional clipping plane through focused vessel */
  uSectionEnabled: UniformNode<'float', number>;
  /** Plane normal in world space (Y-up) */
  uSectionNormal: UniformNode<'vec3', THREE.Vector3>;
  /** Plane origin in world space (focused vessel center in Y-up) */
  uSectionOrigin: UniformNode<'vec3', THREE.Vector3>;
}

export function createSectionUniforms(): SectionUniforms {
  return {
    uSectionEnabled: uniform(0.0),
    uSectionNormal: uniform(new THREE.Vector3(0, 0, 1)),
    uSectionOrigin: uniform(new THREE.Vector3(8.4, 0, 0)),
  };
}

/** Shared TSL meridional clipping discard node. */
function makeSectionClipNode(sec: SectionUniforms) {
  return Fn(() => {
    If(sec.uSectionEnabled.greaterThan(0.5), () => {
      const signedDist = dot(positionWorld.sub(sec.uSectionOrigin), sec.uSectionNormal);
      If(signedDist.greaterThan(0.0), () => {
        Discard();
      });
    });
  });
}

/**
 * Dark-zenith studio PMREM environment:
 * Keeps overhead completely dark so `MeshPhysicalNodeMaterial` transmission glass NEVER shows
 * a blurry gray zenith rectangle in Pole or Oblique views, while low-angle cool/warm rim panels
 * give Program breadboard metals (titanium, brass, copper) crisp horizon reflections!
 */
export function createStudioEnvironment(renderer: WebGPURenderer): THREE.Texture {
  const pmrem = new PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x000000);

  const makeLightMat = (r: number, g: number, b: number) => {
    const m = new MeshBasicNodeMaterial({ side: THREE.DoubleSide });
    m.colorNode = vec3(r, g, b);
    return m;
  };

  // Low-angle side rim panels only (no overhead blob over the glass poles!)
  const coolMat = makeLightMat(0.65, 1.05, 1.75);
  const rimL = new THREE.Mesh(new THREE.PlaneGeometry(18, 2.8), coolMat);
  rimL.position.set(-16, 3.2, -3.5);
  rimL.lookAt(0, 0, 0);
  envScene.add(rimL);

  const warmMat = makeLightMat(1.35, 0.92, 0.52);
  const rimR = new THREE.Mesh(new THREE.PlaneGeometry(18, 2.8), warmMat);
  rimR.position.set(16, 3.2, 4.5);
  rimR.lookAt(0, 0, 0);
  envScene.add(rimR);

  const rt = pmrem.fromScene(envScene, 0.06);
  coolMat.dispose();
  warmMat.dispose();
  rimL.geometry.dispose();
  rimR.geometry.dispose();
  pmrem.dispose();
  return rt.texture;
}

/**
 * Analytic studio blown-glass fixture reflections in TSL matching the UE5 4K reference plates
 * (`04-aquarius-equator.png`, `05-aquarius-pole.png`, `06-aquarius-oblique.png`):
 * - Crisp, taut curved overhead studio softbox arc hugging the upper glass crown
 * - Dual sharp elliptical studio accent catchlights (signature optical polish of 05-pole / 06-oblique)
 * - Ultra-clean crystal face with razor-thin optical crown-glass Fresnel rim (zero milky lower haze!)
 */
export function studioGlassHighlightsNode() {
  return Fn(() => {
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const R = reflect(V.negate(), N);
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const oneMinusNdv = max(float(1.0).sub(ndv), float(1e-5));

    // Exact Schlick F0 for air -> optical crown glass (IOR 1.517)
    const f0 = float(0.04219);
    const fresnel = f0.add(float(1.0).sub(f0).mul(pow(oneMinusNdv, float(5.0))));
    // Keep normal-incidence center crystal clear (matches 05-aquarius-pole.png zero center glare!)
    // while building bright razor-crisp white studio reflections on the curved glass shoulders
    const shoulderWeight = float(0.14).add(pow(oneMinusNdv, float(1.35)).mul(1.15)).add(fresnel.mul(1.85));

    // 1. Primary taut curved studio softbox angled 48 deg off-zenith onto the upper-right shoulder
    // (never sits dead-center in Pole view — wraps gracefully along the shoulder in Pole, Equator, Oblique & Ring!)
    const stripNorm = normalize(vec3(0.46, 0.66, -0.59));
    const stripTang = normalize(vec3(0.74, -0.14, 0.66));
    const stripBi = normalize(vec3(-0.48, 0.74, 0.47));

    const rN = dot(R, stripNorm);
    const rT = dot(R, stripTang);
    const rB = dot(R, stripBi);

    const frontFace = smoothstep(float(0.46), float(0.62), rN);
    const invRN = float(1.0).div(max(rN, float(0.25)));
    const uStrip = rT.mul(invRN);
    const vStrip = rB.mul(invRN);

    // Taut curved studio softbox window (sharp photographic edge, pure luminous white like 05-pole)
    const stripU = smoothstep(float(0.0), float(0.085), float(0.40).sub(abs(uStrip)));
    const stripV = smoothstep(float(0.0), float(0.026), float(0.056).sub(abs(vStrip)));
    const stripCore = exp(vStrip.mul(vStrip).mul(-1200.0)).mul(stripU);
    const stripMask = stripU.mul(stripV.mul(0.65).add(stripCore.mul(0.35))).mul(frontFace);

    // 2. Dual crisp elliptical studio softbox catchlights on the upper curved shoulder (matches 05-pole & 06-oblique)
    // Positioned high enough in Y so Equator & Particles views keep the core ring 100% unobstructed!
    const spot1Dir = normalize(vec3(-0.38, 0.72, -0.58));
    const spot1 = smoothstep(float(0.986), float(0.994), clamp(dot(R, spot1Dir), float(0.0), float(1.0)));

    const spot2Dir = normalize(vec3(0.64, 0.68, 0.36));
    const spot2 = smoothstep(float(0.987), float(0.995), clamp(dot(R, spot2Dir), float(0.0), float(1.0)));

    // Tiny pinpoint studio glint near the primary curved softbox
    const pinDir = normalize(vec3(0.56, 0.68, -0.47));
    const pinSpark = pow(clamp(dot(R, pinDir), float(0.0), float(1.0)), float(520.0)).mul(1.85);

    // 3. Razor-fine optical crown-glass grazing Fresnel edge (eliminates milky wide grey haze!)
    const rimEdge = fresnel.mul(pow(oneMinusNdv, float(4.4)));
    const hairlineRim = pow(oneMinusNdv, float(12.0)).mul(0.32);

    const keyCol = vec3(1.35, 1.34, 1.30).mul(stripMask).mul(shoulderWeight);
    const spotsCol = vec3(1.22, 1.26, 1.32).mul(spot1.mul(0.85).add(spot2.mul(0.75)).add(pinSpark)).mul(shoulderWeight);
    const rimCol = vec3(0.64, 0.80, 0.98).mul(rimEdge.mul(0.34).add(hairlineRim));

    const specCol = keyCol.add(spotsCol).add(rimCol);
    return vec4(specCol, float(1.0));
  });
}

/**
 * Optical blown-glass material per tier:
 * - High: `MeshPhysicalNodeMaterial` with crystal-clear water/glass transmission (IOR 1.517),
 *   zero envMap/direct-light blob doubling (`envMapIntensity: 0.0`), leaving the curved studio
 *   softbox strip and fine neutral Fresnel rim to `createGlassSpecularCoatMaterial`.
 * - Medium / Low: Lightweight additive TSL Fresnel glass with the same analytic studio softbox arc.
 */
export function createGlassMaterial(
  tier: QualityTier,
  isHero: boolean,
  section: SectionUniforms
): MeshPhysicalNodeMaterial | MeshBasicNodeMaterial {
  const clipNode = makeSectionClipNode(section);

  if (TIER_CONFIGS[tier].physicalGlass) {
    const mat = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(0xffffff),
      roughness: 0.008,
      metalness: 0.0,
      ior: 1.517,
      transmission: 0.985,
      thickness: isHero ? 0.045 : 0.035,
      attenuationColor: new THREE.Color(0xf6faff),
      attenuationDistance: 42.0,
      clearcoat: 0.0,
      reflectivity: 0.0,
      envMapIntensity: 0.0,
      transparent: false,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    mat.emissiveNode = Fn(() => {
      clipNode();
      return vec3(0.0, 0.0, 0.0);
    })();
    return mat;
  }

  // Medium & Low tiers: additive optical specular + Fresnel rim (crystal clear face, zero grey blotches!)
  const mat = new MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    blending: THREE.AdditiveBlending,
  });
  const hlFn = studioGlassHighlightsNode();
  mat.colorNode = Fn(() => {
    clipNode();
    const hl = hlFn();
    return hl.xyz.mul(isHero ? 0.88 : 0.68);
  })();
  mat.opacityNode = float(1.0);
  return mat;
}

/**
 * Authoritative front-surface blown-glass specular + hairline Fresnel rim layer (high tier).
 * Uses AdditiveBlending so studio softbox reflections optically glaze the curved glass dome
 * without ever dimming or grey-washing the internal circulation!
 */
export function createGlassSpecularCoatMaterial(
  isHero: boolean,
  section: SectionUniforms
): MeshBasicNodeMaterial {
  const clipNode = makeSectionClipNode(section);
  const hlFn = studioGlassHighlightsNode();
  const mat = new MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
  });
  mat.colorNode = Fn(() => {
    clipNode();
    const hl = hlFn();
    return hl.xyz.mul(isHero ? 0.90 : 0.70);
  })();
  mat.opacityNode = float(1.0);
  return mat;
}

/** Razor-thin incandescent warm-gold-white core ring filament at exact r* = R / sqrt(2). */
export function createCoreFilamentMaterial(
  isHero: boolean,
  section: SectionUniforms,
  uCoreBoost: UniformNode<'float', number>
): MeshBasicNodeMaterial {
  const clipNode = makeSectionClipNode(section);
  const mat = new MeshBasicNodeMaterial({
    toneMapped: false,
    side: THREE.FrontSide,
  });
  const baseStrength = isHero ? 1.0 : 0.78;
  mat.colorNode = Fn(() => {
    clipNode();
    // Crisp incandescent white-gold core without chalky blowout
    return vec3(2.15, 1.62, 0.94).mul(float(baseStrength).mul(uCoreBoost));
  })();
  return mat;
}

/** Tight pure amber-orange heat halo sheathing the razor-thin incandescent core filament. */
export function createCoreHaloMaterial(
  isHero: boolean,
  section: SectionUniforms,
  uCoreBoost: UniformNode<'float', number>
): MeshBasicNodeMaterial {
  const clipNode = makeSectionClipNode(section);
  const mat = new MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    toneMapped: false,
    side: THREE.FrontSide,
  });
  const strength = isHero ? 0.44 : 0.26;
  mat.colorNode = Fn(() => {
    clipNode();
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const facing = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const falloff = pow(max(facing, float(1e-5)), float(4.2));
    return vec3(1.0, 0.40, 0.03).mul(float(strength).mul(falloff).mul(uCoreBoost));
  })();
  mat.opacityNode = float(1.0);
  return mat;
}

/**
 * Translucent nested stream tori (`Psi(u, w) = c_a`):
 * Invisible when assembled (`explode = 0`), gracefully separating into translucent refractive shells
 * as the Explode slider opens.
 */
export function createStreamTorusMaterial(
  shellIdx: number,
  uTorusOpacity: UniformNode<'float', number>,
  section: SectionUniforms
): MeshBasicNodeMaterial {
  const clipNode = makeSectionClipNode(section);
  const mat = new MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  const shellTintScale = shellIdx === 0 ? 0.56 : shellIdx === 1 ? 0.46 : 0.38;
  mat.colorNode = Fn(() => {
    clipNode();
    const N = normalize(normalWorld);
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
    const fresnel = pow(max(float(1.0).sub(ndv), float(1e-5)), float(2.6));
    const vz = attribute('aVzHat', 'float');
    const s = tanh(vz.mul(3.4));
    const warm = vec3(1.0, 0.38, 0.05).mul(max(s, float(0.0)));
    const cool = vec3(0.05, 0.32, 1.0).mul(max(s.negate(), float(0.0)));
    const neu = vec3(0.70, 0.82, 0.96).mul(float(1.0).sub(abs(s))).mul(0.24);
    const col = warm.add(cool).add(neu);
    return col.mul(fresnel.mul(0.85).add(0.10)).mul(uTorusOpacity).mul(shellTintScale);
  })();
  mat.opacityNode = float(1.0);
  return mat;
}

export interface FloorBundle {
  material: MeshBasicNodeMaterial | MeshStandardNodeMaterial;
  reflectorTarget: THREE.Object3D | null;
  vesselStateTex: THREE.DataTexture;
  vesselStateData: Float32Array;
  updateVessels: (
    centersWorldYUp: Float32Array,
    qModes: Float32Array,
    floorPresence: number
  ) => void;
  dispose: () => void;
}

/**
 * Analytic 12-vessel reflection pools on the dark satin obsidian floor (`y = -1.30`):
 * Evaluates soft, camera-elongated warm/cool pools under every vessel using live vessel centers
 * and exact Theorem A9 breathing `q_j(t)` with ZERO extra render pass (runs at full 60fps on phones!).
 */
function analyticVesselPoolsNode(
  vesselStateTex: THREE.DataTexture,
  uFloorPresence: UniformNode<'float', number>
) {
  return Fn(() => {
    const p = positionWorld;
    const toCamFloor = cameraPosition.sub(p);
    const V = normalize(toCamFloor);
    // Vanishes cleanly in straight-down Pole view; rich soft pools in Equator, Oblique, and Ring!
    const grazing = clamp(float(1.0).sub(abs(V.y)), float(0.0), float(1.0));
    const viewMask = pow(max(grazing, float(1e-5)), float(1.65)).mul(uFloorPresence);

    const pools = vec3(0.0).toVar();

    for (let j = 0; j < 12; j++) {
      const state = texture(vesselStateTex, vec2(float(j + 0.5).div(12.0), float(0.5)));
      const C = state.xyz;
      const q = state.w;

      const delta = p.xz.sub(C.xz);
      const toCam = cameraPosition.xz.sub(C.xz);
      const camDir = toCam.div(max(toCam.length(), float(1e-4)));
      const sideDir = vec2(camDir.y.negate(), camDir.x);

      const along = dot(delta, camDir);
      const across = dot(delta, sideDir);

      // Slight forward shift along camera view ray matches physical specular reflection of floating ellipsoids
      const alongShifted = along.sub(0.78);

      const breath = float(1.0).add(q.mul(VESSEL_BREATH_SCALE));
      const aLong = float(3.25).mul(breath);
      const bWide = float(0.86).mul(breath);

      const e = alongShifted.mul(alongShifted).div(aLong.mul(aLong))
        .add(across.mul(across).div(bWide.mul(bWide)));

      const corePool = exp(e.mul(-2.45));
      const mistPool = exp(e.mul(-0.62)).mul(0.62);

      // Soft contact height attenuation above the satin obsidian floor
      const heightAbove = max(C.y.sub(-1.30), float(0.0));
      const heightFade = exp(heightAbove.mul(-0.18));
      const breatheLight = float(0.92).add(q.mul(0.16));

      // Rich UE5 03-plate satin reflection pools: warm golden-amber core column + deep sapphire-cobalt outer halo
      const warmWeight = clamp(q.mul(0.55).add(0.45), float(0.08), float(1.0));
      const coolWeight = clamp(float(1.0).sub(q.mul(0.45)), float(0.28), float(1.25));
      const warmCenter = vec3(0.68, 0.38, 0.11).mul(corePool).mul(warmWeight);
      const coolMist = vec3(0.04, 0.26, 0.68).mul(mistPool).mul(coolWeight);

      pools.addAssign(warmCenter.add(coolMist).mul(heightFade).mul(breatheLight));
    }

    return pools.mul(viewMask).mul(0.50);
  });
}

/**
 * Dark satin obsidian floor (`y = -1.30`):
 * - High: real Gaussian-blurred `reflector()` + analytic 12-vessel reflection pools + velvet grazing sheen
 *   matching the grounded studio reflections in `03-aquarius-plate.jpg` and `04-aquarius-equator.jpg`.
 * - Medium / Low (including phones): zero-extra-pass analytic 12-vessel reflection pools + satin obsidian
 *   grazing sheen so mobile devices keep full grounded presence at 60fps!
 */
export function createObsidianFloorMaterial(tier: QualityTier): FloorBundle {
  const vesselStateData = new Float32Array(12 * 4);
  const vesselStateTex = new THREE.DataTexture(
    vesselStateData,
    12,
    1,
    THREE.RGBAFormat,
    THREE.FloatType
  );
  vesselStateTex.minFilter = THREE.NearestFilter;
  vesselStateTex.magFilter = THREE.NearestFilter;
  vesselStateTex.generateMipmaps = false;
  vesselStateTex.needsUpdate = true;

  const uFloorPresence = uniform(1.0);
  const poolsFn = analyticVesselPoolsNode(vesselStateTex, uFloorPresence);

  const updateVessels = (
    centersWorldYUp: Float32Array,
    qModes: Float32Array,
    floorPresence: number
  ) => {
    uFloorPresence.value = floorPresence;
    let dirty = false;
    for (let j = 0; j < 12; j++) {
      const b3 = j * 3;
      const b4 = j * 4;
      const cx = centersWorldYUp[b3];
      const cy = centersWorldYUp[b3 + 1];
      const cz = centersWorldYUp[b3 + 2];
      const q = qModes[j];
      if (
        Math.abs(vesselStateData[b4] - cx) > 1e-5 ||
        Math.abs(vesselStateData[b4 + 1] - cy) > 1e-5 ||
        Math.abs(vesselStateData[b4 + 2] - cz) > 1e-5 ||
        Math.abs(vesselStateData[b4 + 3] - q) > 1e-4
      ) {
        vesselStateData[b4] = cx;
        vesselStateData[b4 + 1] = cy;
        vesselStateData[b4 + 2] = cz;
        vesselStateData[b4 + 3] = q;
        dirty = true;
      }
    }
    if (dirty) {
      vesselStateTex.needsUpdate = true;
    }
  };

  if (TIER_CONFIGS[tier].planarReflection) {
    const reflection = reflector({ resolutionScale: 0.30 });
    reflection.target.rotateX(-Math.PI / 2);

    // Satin-blurred optical floor reflections — soft luminous pools grounding every vessel
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const blurredRefl: any = gaussianBlur(reflection as any, vec2(2.8, 2.8), 7);

    const mat = new MeshBasicNodeMaterial();
    mat.colorNode = Fn(() => {
      const p = positionWorld;
      const toCamera = cameraPosition.sub(p);
      const V = normalize(toCamera);

      const grazing = clamp(float(1.0).sub(abs(V.y)), float(0.0), float(1.0));
      const viewFade = pow(max(grazing, float(1e-5)), float(1.85));

      const radialDist = p.xz.length();
      const radialFade = exp(radialDist.mul(radialDist).mul(-0.0024));

      const viewDistance = toCamera.length();
      const distanceFade = exp(viewDistance.mul(viewDistance).mul(-0.00024));

      // Subtle velvet satin micro-variation (no visible banding)
      const satinNoise = sin(p.x.mul(1.4).add(sin(p.z.mul(1.1)))).mul(0.5).add(0.5);
      const velvet = mix(float(0.93), float(1.0), satinNoise);

      const reflMask = viewFade.mul(radialFade).mul(distanceFade).mul(velvet).mul(0.40);

      // Soft HDR compression so core-ring reflections glow warmly without clipping to harsh white
      const positiveRefl = max(blurredRefl.rgb, vec3(0.0));
      const safeRefl = positiveRefl.div(vec3(1.0).add(positiveRefl.mul(0.75)));

      // Subtle dark slate-obsidian sheen matching 04-aquarius-equator.jpg
      const baseObsidian = vec3(0.0045, 0.0062, 0.0092)
        .mul(radialFade)
        .mul(viewFade)
        .mul(uFloorPresence);

      const analyticPools = poolsFn().mul(0.68);
      return baseObsidian.add(safeRefl.mul(reflMask)).add(analyticPools);
    })();

    return {
      material: mat,
      reflectorTarget: reflection.target,
      vesselStateTex,
      vesselStateData,
      updateVessels,
      dispose: () => {
        mat.dispose();
        vesselStateTex.dispose();
      },
    };
  }

  // Medium & Low tiers (including phones): zero extra render pass, grounded analytic reflection pools!
  const mat = new MeshBasicNodeMaterial();
  mat.colorNode = Fn(() => {
    const p = positionWorld;
    const V = normalize(cameraPosition.sub(p));
    const grazing = clamp(float(1.0).sub(abs(V.y)), float(0.0), float(1.0));
    const viewFade = pow(max(grazing, float(1e-5)), float(1.75));
    const dist = p.xz.length();
    const radialFade = exp(dist.mul(dist).mul(-0.0026));
    const baseObsidian = vec3(0.0042, 0.0058, 0.0088)
      .mul(radialFade)
      .mul(viewFade)
      .mul(uFloorPresence);
    return baseObsidian.add(poolsFn().mul(1.15));
  })();

  return {
    material: mat,
    reflectorTarget: null,
    vesselStateTex,
    vesselStateData,
    updateVessels,
    dispose: () => {
      mat.dispose();
      vesselStateTex.dispose();
    },
  };
}
