import { DELTA_P } from './junction';

/**
 * Theorem A10(a) carry-trit colour mapping hook (`src/math/junctionColor.ts`).
 *
 * Current form (junction machine):
 *   - Quantity: each junction's carry trit t(a, b) = a + b in {0, 1, 2}, which the kernel
 *     already holds as normalized node pressure P_j - P_0 = (t / 3) * DeltaP = (a + b) / 3.
 *   - Mapping: colour index = t.
 *       0 -> kill      (both inputs 0, P_j = 0)
 *       1 -> propagate (one input 1,  P_j = DeltaP/3)
 *       2 -> generate  (both inputs 1, P_j = 2*DeltaP/3)
 *   - Palette: three entries of the existing Aquarius optical palette (cobalt, silver, amber).
 *     The hook maps junction state to a palette index rather than inventing a hue encoding,
 *     leaving a single plug-in seam for future multi-channel state forms.
 */

export type JunctionCarryTrit = 0 | 1 | 2;
export type JunctionTritName = 'kill' | 'propagate' | 'generate';

export const JUNCTION_TRIT_NAMES: readonly [JunctionTritName, JunctionTritName, JunctionTritName] = [
  'kill',
  'propagate',
  'generate',
] as const;

/**
 * Three entries from the existing Aquarius optical palette (FlowParticles exact_vz_color_v3
 * cool sapphire, pale neutral silver, and warm amber), indexed strictly by carry trit t in {0, 1, 2}.
 */
export const JUNCTION_TRIT_PALETTE: readonly [
  readonly [number, number, number],
  readonly [number, number, number],
  readonly [number, number, number],
] = [
  [0.055, 0.28, 0.98],  // index 0: kill      (cobalt)
  [0.76, 0.88, 0.98],   // index 1: propagate (silver)
  [1.22, 0.44, 0.045],  // index 2: generate  (amber)
] as const;

export interface JunctionColorStateInput {
  /** Normalized Theorem A10 node pressure (P_j - P_0) / DeltaP = (a + b) / 3 in {0, 1/3, 2/3}. */
  readonly pressureNorm: number;
  /** Threshold detector bit y = [P_j - P_0 < theta] (unused by carry-trit colour index). */
  readonly outBit?: number;
}

export interface JunctionColorMapping {
  readonly colorIndex: JunctionCarryTrit;
  readonly tritName: JunctionTritName;
  readonly rgb: readonly [number, number, number];
}

export type JunctionStateToColorIndexHook = (
  state: JunctionColorStateInput
) => JunctionCarryTrit;

/**
 * Recover exact Theorem A10(a) carry trit t = a + b in {0, 1, 2} from the kernel's
 * normalized junction pressure P_j = (a + b) / 3 (in units of DeltaP).
 */
export function carryTritFromPressure(pj: number, deltaP = DELTA_P): JunctionCarryTrit {
  const pNorm = Math.max(0, Math.min(1, pj / deltaP));
  const t = Math.floor(pNorm * 3 + 0.5);
  if (t <= 0) return 0;
  if (t >= 2) return 2;
  return 1;
}

/**
 * Default junction-state-to-colour-index hook: colour index = carry trit t = a + b in {0, 1, 2}.
 * Maps state to a palette index (not a hue), ready for future channel-indexed mappers to plug in.
 */
export const mapJunctionStateToColorIndex: JunctionStateToColorIndexHook = (
  state: JunctionColorStateInput
): JunctionCarryTrit => carryTritFromPressure(state.pressureNorm, 1.0);

/**
 * Resolve a junction's palette index, Theorem A10(a) name, and existing-palette RGB entry
 * through the single colour mapping hook.
 */
export function resolveJunctionColor(
  state: JunctionColorStateInput,
  indexHook: JunctionStateToColorIndexHook = mapJunctionStateToColorIndex,
  palette: readonly (readonly [number, number, number])[] = JUNCTION_TRIT_PALETTE
): JunctionColorMapping {
  const colorIndex = indexHook(state);
  const rgb = palette[colorIndex] ?? JUNCTION_TRIT_PALETTE[colorIndex];
  return {
    colorIndex,
    tritName: JUNCTION_TRIT_NAMES[colorIndex],
    rgb,
  };
}
