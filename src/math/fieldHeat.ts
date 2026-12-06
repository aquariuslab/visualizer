/**
 * Exact Field & Heat mathematics (Theorems A6, A7, and A8 of `aquarius/paper.tex`).
 *
 * - Theorem A6: Uniform-susceptibility Kelvin pressure p_eff = p_mu - (chi_m / (2 mu_0)) |B|^2 (curl-free).
 * - Theorem A7: Crossed axisymmetric thermal & magnetic gradients:
 *     nabla x f_K = (1 / (mu_0 R^2)) (d_z chi * d_u phi - d_u chi * d_z phi) (-y, x, 0),
 *   aligned with meridional vorticity and bounded by Carnot efficiency 1 - T_c / T_h.
 * - Theorem A8: Radial current J_e = j_e(u, z)(x, y, 0) in axial field B = (0, 0, B_0):
 *     f_L = J_e x B = B_0 j_e(u, z)(y, -x, 0),
 *   strictly orthogonal to grad(Psi) and grad(B_wall) and solenoidal (div f_L = 0).
 *   For steady swirl (Theorem A5), mirror-odd radial current j_e = (2 rho U^2 omega z) / (B_0 H^3)
 *   supplies the exact azimuthal Lorentz torsion holding the swirl.
 */

import { H_VESSEL, OMEGA_SWIRL, R_VESSEL, U_VEL, type Vec3Tuple } from './aquarius';

export const MU_0 = 4.0 * Math.PI * 1e-7;
export const CHI_WATER = -9.05e-6; // diamagnetic water susceptibility
export const RHO_WATER = 998.0; // kg/m^3
export const B0_AXIAL = 1.0; // Tesla reference axial field

/** Theorem A6: effective hydrostatic + Kelvin magnetic pressure p_eff = p_mu - (chi_m / (2 mu_0)) |B|^2. */
export function kelvinEffectivePressureA6(
  pMu: number,
  bSquared: number,
  chiM = CHI_WATER,
  mu0 = MU_0
): number {
  return pMu - (chiM / (2.0 * mu0)) * bSquared;
}

/**
 * Theorem A7(a): axisymmetric thermomagnetic Kelvin curl
 *   nabla x f_K = (1 / (mu_0 R^2)) (d_z chi * d_u phi - d_u chi * d_z phi) (-y, x, 0).
 */
export function thermomagneticCurlA7(
  x: number,
  y: number,
  dzChi: number,
  duChi: number,
  dzPhi: number,
  duPhi: number,
  R = R_VESSEL,
  mu0 = MU_0
): Vec3Tuple {
  const coeff = (dzChi * duPhi - duChi * dzPhi) / (mu0 * R * R);
  return [-coeff * y, coeff * x, 0.0];
}

/** Theorem A7(b): strict Carnot efficiency bound 1 - T_c / T_h. */
export function carnotBoundA7(tColdK: number, tHotK: number): number {
  if (!(tColdK > 0 && tHotK > tColdK)) {
    throw new Error('Requires 0 < T_c < T_h');
  }
  return 1.0 - tColdK / tHotK;
}

/**
 * Theorem A8(a): exact mirror-odd radial conduction current profile holding steady swirl omega
 *   j_e(z) = (2 rho U^2 omega z) / (B_0 H^3).
 */
export function steadySwirlCurrentProfileA8(
  z: number,
  rho = RHO_WATER,
  U = U_VEL,
  omega = OMEGA_SWIRL,
  b0 = B0_AXIAL,
  H = H_VESSEL
): number {
  return (2.0 * rho * U * U * omega * z) / (b0 * H * H * H);
}

/** Theorem A8(a): azimuthal Lorentz torsion body force f_L = B_0 j_e(u, z) (y, -x, 0). */
export function lorentzTorsionA8(
  x: number,
  y: number,
  z: number,
  b0 = B0_AXIAL
): Vec3Tuple {
  const je = steadySwirlCurrentProfileA8(z, RHO_WATER, U_VEL, OMEGA_SWIRL, b0, H_VESSEL);
  const coeff = b0 * je;
  return [coeff * y, -coeff * x, 0.0];
}

/** Gradient of ellipsoid boundary envelope B(x,y,z) = (x^2+y^2)/R^2 + z^2/H^2 - 1. */
export function gradWallEnvelope(x: number, y: number, z: number, R = R_VESSEL, H = H_VESSEL): Vec3Tuple {
  return [(2.0 * x) / (R * R), (2.0 * y) / (R * R), (2.0 * z) / (H * H)];
}

/** Gradient of streamfunction Psi(u,w) = u(1 - u - w^2) in Cartesian coordinates. */
export function gradStreamfunction(x: number, y: number, z: number, R = R_VESSEL, H = H_VESSEL): Vec3Tuple {
  const u = (x * x + y * y) / (R * R);
  const w = z / H;
  const dPsiDu = 1.0 - 2.0 * u - w * w;
  const dPsiDw = -2.0 * u * w;
  return [dPsiDu * ((2.0 * x) / (R * R)), dPsiDu * ((2.0 * y) / (R * R)), dPsiDw / H];
}

/** Theorem A8(b): centrifugal curl nabla x a_cent = -(d_z S(u, z)) (-y, x, 0). */
export function centrifugalCurlA8(x: number, y: number, dzSquaredSpin: number): Vec3Tuple {
  return [dzSquaredSpin * y, -dzSquaredSpin * x, 0.0];
}
