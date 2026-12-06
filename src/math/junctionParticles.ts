import { DELTA_P, type Bit } from './junction';
import {
  mapJunctionStateToColorIndex,
  type JunctionCarryTrit,
} from './junctionColor';

/**
 * Exact Theorem A10 Junction-to-Particle Kinematics (`src/math/junctionParticles.ts`).
 *
 * Shared mathematical law between the TypeScript exactness oracle/tests and the
 * Three.js TSL WebGPU/WebGL2 instanced particle shader in `Aq8rMachine3D.ts`.
 *
 * For every Aquarius Theorem A10 junction:
 *   P_j - P_0 = ((a + b) / 3) * DeltaP   in { 0, DeltaP/3, 2*DeltaP/3 }
 *   y         = [ P_j - P_0 < theta ]    in { 0, 1 }
 *
 * The live node pressure `p = (P_j - P_0) / DeltaP = (a + b) / 3` and threshold
 * readout `y` uniquely determine the flow of the junction's particles:
 *   - speed     : angular/helical flow speed `v(p) = SPEED_BASE + SPEED_SLOPE * p`
 *                 (0.45 rad/s at 0, 1.25 rad/s at 1/3, 2.05 rad/s at 2/3)
 *   - direction : signed vertical + azimuthal sense `d = 2*y - 1`
 *                 (+1 rising amber inner vortex when P_j < theta;
 *                  -1 falling cobalt outer vortex when P_j >= theta)
 *   - density   : active particle slot fraction `rho(p) = clamp(DENSITY_BASE + DENSITY_SLOPE * p, 0.35, 1.0)`
 *                 (35.0% active at 0, 67.5% at 1/3, 100.0% at 2/3)
 */

export const JUNCTION_SPEED_BASE = 0.45;
export const JUNCTION_SPEED_SLOPE = 2.40;
export const JUNCTION_DENSITY_BASE = 0.35;
export const JUNCTION_DENSITY_SLOPE = 0.975;
export const JUNCTION_DENSITY_MIN = 0.35;
export const JUNCTION_DENSITY_MAX = 1.0;

/** Radial shell normalized positions inside each junction chamber (rising inner core vs falling outer sheath). */
export const JUNCTION_INNER_RAD_NORM = 0.44;
export const JUNCTION_OUTER_RAD_NORM = 0.84;

/** Vertical half-extent and base radius of a unit-scale junction chamber (matching Aq8rMachine3D shell). */
export const JUNCTION_CHAMBER_RADIUS = 0.175;
export const JUNCTION_CHAMBER_HALF_H = 0.195;

export interface JunctionParticleFlow {
  /** Normalized node pressure p = (a + b) / 3 in [0, 2/3]. */
  readonly pressureNorm: number;
  /** Threshold detector readout y = [P_j < theta] in {0, 1}. */
  readonly outBit: Bit;
  /** Carry-trit colour index t = a + b in {0, 1, 2} (0=kill, 1=propagate, 2=generate). */
  readonly colorIndex: JunctionCarryTrit;
  /** Exact particle angular/circulation speed driven by pressure (rad/s). */
  readonly speed: number;
  /** Signed axial & swirl direction: +1 (rising, y=1) or -1 (falling, y=0). */
  readonly direction: 1 | -1;
  /** Active particle density fraction in [0.35, 1.0] driven by pressure. */
  readonly density: number;
}

/**
 * Evaluate exact particle flow parameters (speed, direction, density, colour index) from a junction's
 * live Theorem A10 node pressure `pj` (in units of DeltaP) and readout bit `outBit`.
 */
export function evalJunctionParticleFlow(
  pj: number,
  outBit: number,
  deltaP = DELTA_P
): JunctionParticleFlow {
  const pNorm = Math.max(0, Math.min(1, pj / deltaP));
  const bit: Bit = outBit >= 0.5 ? 1 : 0;
  const colorIndex = mapJunctionStateToColorIndex({ pressureNorm: pNorm, outBit: bit });
  const speed = JUNCTION_SPEED_BASE + JUNCTION_SPEED_SLOPE * pNorm;
  const direction: 1 | -1 = bit === 1 ? 1 : -1;
  const density = Math.max(
    JUNCTION_DENSITY_MIN,
    Math.min(JUNCTION_DENSITY_MAX, JUNCTION_DENSITY_BASE + JUNCTION_DENSITY_SLOPE * pNorm)
  );
  return {
    pressureNorm: pNorm,
    outBit: bit,
    colorIndex,
    speed,
    direction,
    density,
  };
}

/**
 * Exact slot rank in (0, 1) for particle slot `slotIdx` out of `slotsPerJunction`.
 * A particle is active (visible & flowing) iff `slotRank <= density`.
 */
export function junctionSlotRank(slotIdx: number, slotsPerJunction: number): number {
  return (slotIdx + 0.5) / Math.max(1, slotsPerJunction);
}

/** Whether a particle slot is active at the given junction pressure density. */
export function isJunctionParticleActive(
  slotRank: number,
  pj: number,
  deltaP = DELTA_P
): boolean {
  const pNorm = Math.max(0, Math.min(1, pj / deltaP));
  const density = Math.max(
    JUNCTION_DENSITY_MIN,
    Math.min(JUNCTION_DENSITY_MAX, JUNCTION_DENSITY_BASE + JUNCTION_DENSITY_SLOPE * pNorm)
  );
  return slotRank <= density + 1e-6;
}

/** Count how many of a junction's `slotsPerJunction` particles are active at pressure `pj`. */
export function countActiveJunctionParticles(
  pj: number,
  slotsPerJunction: number,
  deltaP = DELTA_P
): number {
  let count = 0;
  for (let k = 0; k < slotsPerJunction; k++) {
    if (isJunctionParticleActive(junctionSlotRank(k, slotsPerJunction), pj, deltaP)) {
      count++;
    }
  }
  return count;
}

/**
 * Compute exact local 3D particle position & instantaneous velocity vector inside a junction chamber
 * at animation time `timeSec`, matching the GPU TSL vertex shader in `Aq8rMachine3D.ts`.
 */
export function evalJunctionParticleKinematics(
  pj: number,
  outBit: number,
  phase0: number,
  zSeed: number,
  radialJitter: number,
  scale: number,
  timeSec: number
): {
  active: boolean;
  flow: JunctionParticleFlow;
  localPos: [number, number, number];
  velocity: [number, number, number];
} {
  const flow = evalJunctionParticleFlow(pj, outBit);
  const swirlRate = flow.speed * 2.2;
  const az = phase0 + timeSec * swirlRate * flow.direction;

  // Periodic vertical circulation in [-1, +1] moving upward (+1) for y=1 or downward (-1) for y=0
  const zCycleRaw = zSeed + timeSec * (flow.speed * 0.62) * flow.direction;
  const zFrac = ((zCycleRaw % 1) + 1) % 1;
  const zNorm = zFrac * 2.0 - 1.0;

  // Inner rising column vs outer descending sheath, pinched slightly at chamber poles (toroidal feel)
  const polePinch = Math.sqrt(Math.max(0.22, 1.0 - 0.62 * zNorm * zNorm));
  const baseRadNorm =
    flow.outBit === 1 ? JUNCTION_INNER_RAD_NORM : JUNCTION_OUTER_RAD_NORM;
  const r =
    JUNCTION_CHAMBER_RADIUS *
    scale *
    polePinch *
    Math.max(0.18, Math.min(1.0, baseRadNorm + radialJitter * 0.16));
  const y = zNorm * JUNCTION_CHAMBER_HALF_H * scale;

  const cs = Math.cos(az);
  const sn = Math.sin(az);
  const px = r * cs;
  const pz = r * sn;

  // Exact tangent velocity (dx/dt, dy/dt, dz/dt) for velocity-aligned filament streaks
  const vx = -r * sn * swirlRate * flow.direction;
  const vy = 2.0 * JUNCTION_CHAMBER_HALF_H * scale * (flow.speed * 0.62) * flow.direction;
  const vz = r * cs * swirlRate * flow.direction;

  return {
    active: true,
    flow,
    localPos: [px, y, pz],
    velocity: [vx, vy, vz],
  };
}
