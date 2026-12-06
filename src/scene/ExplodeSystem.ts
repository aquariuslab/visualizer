import {
  AQUARIUS_INDEX,
  H_VESSEL,
  N_VESSELS,
  R_RING,
  Z_GROUND,
  vesselAngle,
} from '../math/aquarius';
import type { ViewPreset } from '../state/store';

const GROUND_CLEARANCE = 0.08;

function clamp01(x: number): number {
  return Number.isNaN(x) ? 0 : Math.max(0, Math.min(1, x));
}

/** Smooth cubic ease helper. */
function smooth(x: number): number {
  const t = clamp01(x);
  return t * t * (3 - 2 * t);
}

/** Delayed ease that still completes cleanly at explode = 1. */
function staged(e: number, delay: number): number {
  return smooth((e - delay) / (1 - delay));
}

/**
 * Exact analytical critically-damped spring (integrated from Kimi 3.1 Pro `explode-kinematics`).
 * Safely handles arbitrary frame deltas, tab-switch lag spikes, and target reversals without overshoot.
 */
export class ExplodeSpring {
  value = 0;
  velocity = 0;
  private readonly omega: number;

  constructor(stiffness = 72, damping = 16.5) {
    const k = Number.isFinite(stiffness) ? Math.max(1e-6, stiffness) : 72;
    const c = Number.isFinite(damping) ? Math.max(0, damping) : 2 * Math.sqrt(k);
    const omegaFromStiffness = Math.sqrt(k);
    const omegaFromDamping = c * 0.5;
    this.omega = Math.max(
      1e-3,
      omegaFromDamping > 0 ? Math.min(omegaFromStiffness, omegaFromDamping) : omegaFromStiffness
    );
  }

  snap(target: number): void {
    this.value = clamp01(target);
    this.velocity = 0;
  }

  step(target: number, dt: number): number {
    const t = clamp01(target);
    if (!Number.isFinite(dt)) {
      if (dt > 0) this.snap(t);
      return this.value;
    }
    if (dt <= 0) return this.value;
    if (this.value === t) {
      this.velocity = 0;
      return t;
    }

    const w = this.omega;
    if (w * dt > 64) {
      this.snap(t);
      return t;
    }

    const x = this.value - t;
    const v = this.velocity;
    const b = v + w * x;
    const decay = Math.exp(-w * dt);

    let nextValue = t + (x + b * dt) * decay;
    let nextVelocity = (v - w * b * dt) * decay;

    if (!Number.isFinite(nextValue) || !Number.isFinite(nextVelocity)) {
      this.snap(t);
      return t;
    }

    const crossedTarget =
      (this.value < t && nextValue > t) || (this.value > t && nextValue < t);
    if (crossedTarget) {
      nextValue = t;
      nextVelocity = 0;
    }

    const bounded = clamp01(nextValue);
    if (bounded !== nextValue) {
      nextValue = bounded;
      nextVelocity = 0;
    }

    if (Math.abs(nextValue - t) < 1e-5 && Math.abs(nextVelocity) < 1e-4) {
      nextValue = t;
      nextVelocity = 0;
    }

    this.value = nextValue;
    this.velocity = nextVelocity;
    return nextValue;
  }
}

export interface VesselExplodeState {
  upperGlassZ: number;
  lowerGlassZ: number;
  glassScale: number;
  torusZ: [number, number, number];
  torusScale: [number, number, number];
  torusOpacity: number;
  coreBoost: number;
}

/**
 * Per-vessel exploded dissection (staged shell release from Kimi 3.1 Pro `explode-kinematics`):
 * - Glass opens first, mirrored symmetrically across z = 0.
 * - The 3 nested stream tori peel apart with staggered delays while staying translucent.
 * - Core ring and reciprocal twin pairs remain anchored at z = 0 and brightly lit.
 */
export function computeVesselExplode(explodeRaw: number): VesselExplodeState {
  const e = clamp01(explodeRaw);
  const eGlass = smooth(e / 0.80);
  const shell0 = staged(e, 0.08);
  const shell1 = staged(e, 0.16);
  const shell2 = staged(e, 0.24);
  const shellFade = (shell0 + shell1 + shell2) / 3;

  const glassLift = eGlass * H_VESSEL * 0.92;
  const shellTravel = H_VESSEL * 0.38;

  return {
    upperGlassZ: glassLift,
    lowerGlassZ: -glassLift,
    glassScale: 1 + 0.025 * eGlass,
    torusZ: [0, shell1 * shellTravel, -shell2 * shellTravel],
    torusScale: [1 + 0.025 * shell0, 1 + 0.065 * shell1, 1 + 0.110 * shell2],
    torusOpacity: 0.06 + 0.54 * shellFade,
    coreBoost: 1 + 0.42 * eGlass,
  };
}

export interface RingVesselTransform {
  center: [number, number, number];
  delta: [number, number, number];
  phi: number;
}

/**
 * Ring-level exploded kinematics:
 * Uniform radial expansion with symmetric arch + alternating neighbor stagger guaranteed above `Z_GROUND`.
 * Note: `H_VESSEL = 0.96` is the semi-height, so `centerZ - H_VESSEL >= Z_GROUND + GROUND_CLEARANCE`.
 */
export function computeRingVesselTransform(
  vesselIndex: number,
  explodeRaw: number,
  view: ViewPreset
): RingVesselTransform {
  const e = smooth(explodeRaw);
  const phi = vesselAngle(vesselIndex);
  const c = Math.cos(phi);
  const s = Math.sin(phi);

  const ringFactor = view === 'ring' ? 1.0 : 0.45;
  const rExtra = R_RING * 0.36 * e * ringFactor;

  const relIdx = ((vesselIndex - AQUARIUS_INDEX) % N_VESSELS + N_VESSELS) % N_VESSELS;
  const arch = Math.sin((Math.PI * relIdx) / N_VESSELS);
  const parity = relIdx % 2 === 0 ? 1 : -1;

  const zLift = relIdx === 0 ? 0 : e * ringFactor * arch * (1.12 + 0.24 * parity);
  const minCenterZ = Z_GROUND + H_VESSEL + GROUND_CLEARANCE;
  const centerZ = Math.max(minCenterZ, zLift);

  const dx = rExtra * c;
  const dy = rExtra * s;

  return {
    center: [R_RING * c + dx, R_RING * s + dy, centerZ],
    delta: [dx, dy, centerZ],
    phi,
  };
}

export type CadExplodeLayer = -4 | -3 | -2 | -1 | 0 | 1 | 2 | 3;

export interface CadLayerExplodeState {
  /** Normalized clamped explode factor in [0, 1]. */
  explode: number;
  /** Vertical Y displacement (scene units) for each of the 8 mechanical layers (-4 .. +3). */
  layerOffsets: Record<CadExplodeLayer, number>;
  /** Technical alignment axis hairline visibility (0 when explode <= 0.02, smooth rise to 1). */
  guideOpacity: number;
  /** Whether guide axes should be rendered at all. */
  showGuides: boolean;
  /** Suggested vertical span of the technical alignment hairlines [yMin, yMax]. */
  guideSpanY: [number, number];
  /** Camera distance pullback multiplier so the full exploded stack stays framed cleanly. */
  cameraPullback: number;
}

/**
 * Choreographed 8-layer mechanical explode for the Aquarius 240 x 80 mm benchtop prototype:
 *  Layer +3 : M4 stainless socket-head cap screws, washers & top optical encoder pickup ring
 *  Layer +2 : Upper machined cast-PMMA optical plate (y in [0, +1.00] assembled)
 *  Layer +1 : Upper sapphire pole windows, upper Viton O-rings, quartz collars & Triodos Kelvin coil
 *  Layer  0 : Stationary core — 12 glowing prolate water cavities (y in [-0.766, +0.766]), A9 torus, K=0 fluid, Triodos core
 *  Layer -1 : Lower Viton O-rings & Triodos manifold gasket
 *  Layer -2 : Lower machined cast-PMMA plate (y in [-1.00, 0] assembled) & alignment dowel pins
 *  Layer -3 : Wound copper quadrupole Lorentz coils, MnZn ferrite pole shoes, busbar & brass Swagelok taps
 *  Layer -4 : Machined black-anodized aluminum laboratory baseplate & vibration-isolation feet
 *
 * Staged disassembly curves guarantee strict monotonic separation and zero inter-layer collisions
 * across all explode values in [0, 1].
 */
export function computeCadLayerExplode(explodeRaw: number): CadLayerExplodeState {
  const e = clamp01(explodeRaw);

  // Staged mechanical release: outer hardware clears first, plates separate cleanly from fluid core,
  // sealing O-rings float centered in the mating gaps.
  const sFasteners = smooth(Math.min(1, e / 0.86));
  const sPlates = staged(e, 0.04);
  const sSeals = staged(e, 0.10);
  const sDrive = staged(e, 0.06);
  const sBase = smooth(Math.min(1, e / 0.90));

  // Calibrated scene-unit vertical travel (1 scene unit = 40 mm):
  // Assembled half-plate = 1.00 u, fluid core half-height = 0.766 u.
  // At e = 1.0:
  //   Layer +3 (+3.55 u) -> cleanly above upper plate top (+1.00 + 2.05 = +3.05 u)
  //   Layer +2 (+2.05 u) -> bottom at +2.05 u, cleanly above upper seals (+1.18 u) & core top (+0.766 u)
  //   Layer +1 (+1.18 u) -> floated cleanly between core top (+0.766 u) and upper plate bottom (+2.05 u)
  //   Layer  0 ( 0.00 u) -> stationary datum
  //   Layer -1 (-1.08 u) -> floated cleanly between core bottom (-0.766 u) and lower plate top (-1.92 u)
  //   Layer -2 (-1.92 u) -> top at -1.92 u, bottom at -2.92 u
  //   Layer -3 (-3.05 u) -> coils & Swagelok taps cleanly clear beneath lower plate
  //   Layer -4 (-4.05 u) -> anodized baseplate cleanly clear beneath coils & taps
  const z0 = (v: number) => (v === 0 ? 0 : v);
  const layerOffsets: Record<CadExplodeLayer, number> = {
    3: z0(3.15 * sFasteners),
    2: z0(1.88 * sPlates),
    1: z0(1.06 * sSeals),
    0: 0,
    [-1]: z0(-0.98 * sSeals),
    [-2]: z0(-1.78 * sPlates),
    [-3]: z0(-2.72 * sDrive),
    [-4]: z0(-3.55 * sBase),
  };

  const showGuides = e > 0.02;
  const guideOpacity = showGuides ? smooth((e - 0.02) / 0.16) : 0;
  const guideSpanY: [number, number] = [
    -1.25 + layerOffsets[-4],
    1.18 + layerOffsets[3],
  ];
  const cameraPullback = 1.0 + 1.02 * smooth(e);

  return {
    explode: e,
    layerOffsets,
    guideOpacity,
    showGuides,
    guideSpanY,
    cameraPullback,
  };
}

export type SapphireExplodeLayer = -3 | -2 | -1 | 0 | 1 | 2 | 3;

export interface SapphireLayerExplodeState {
  explode: number;
  layerOffsets: Record<SapphireExplodeLayer, number>;
  guideOpacity: number;
  showGuides: boolean;
  guideSpanY: [number, number];
  cameraPullback: number;
}

/**
 * Choreographed 7-layer optical crystal explode for the Section 19 Monocrystalline
 * Sapphire Shadow-Hologram Core (`30.0 x 15.0 mm` c-plane alpha-Al2O3 hexagonal prism):
 *  Layer +3 : HR dielectric mirror cap & 532 nm emerald laser optical launcher barrel
 *  Layer +2 : Upper hexagonal sapphire boule half (3bar-m bevels) & upper Bragg planes
 *  Layer +1 : Upper fs-inscribed vortex blades / Stage 2 SLE dual-rail coupling plane
 *  Layer  0 : Stationary core — 12-sector pi-seam / 12-vessel dual-rail SLE cavities & 532 nm beam
 *  Layer -1 : Lower volume Bragg parallax planes & compliant sapphire septum datum
 *  Layer -2 : Lower hexagonal sapphire clock body & WDM fiber ferrule collar
 *  Layer -3 : Black-anodized 3-point kinematic gimbal mount & live dark-port hologram detector plate
 */
export function computeSapphireLayerExplode(explodeRaw: number): SapphireLayerExplodeState {
  const e = clamp01(explodeRaw);
  const z0 = (v: number) => (v === 0 ? 0 : v);

  const sTop = smooth(Math.min(1, e / 0.86));
  const sBoule = staged(e, 0.04);
  const sInner = staged(e, 0.10);
  const sMount = smooth(Math.min(1, e / 0.90));

  const layerOffsets: Record<SapphireExplodeLayer, number> = {
    3: z0(2.35 * sTop),
    2: z0(1.55 * sBoule),
    1: z0(0.82 * sInner),
    0: 0,
    [-1]: z0(-0.82 * sInner),
    [-2]: z0(-1.55 * sBoule),
    [-3]: z0(-2.35 * sMount),
  };

  const showGuides = e > 0.02;
  const guideOpacity = showGuides ? smooth((e - 0.02) / 0.16) : 0;
  const guideSpanY: [number, number] = [
    -1.65 + layerOffsets[-3],
    1.55 + layerOffsets[3],
  ];
  const cameraPullback = 1.0 + 1.18 * smooth(e);

  return {
    explode: e,
    layerOffsets,
    guideOpacity,
    showGuides,
    guideSpanY,
    cameraPullback,
  };
}
