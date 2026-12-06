import * as THREE from 'three';

const PHYSICS_TRIAD: readonly [number, number, number][] = [
  [0.16, 0.62, 1.0], // sapphire cyan
  [0.22, 1.0, 0.5], // 532 nm emerald
  [1.0, 0.6, 0.2], // warm amber vortex gold
];

/**
 * Display-only colour law for live particles: the executed-state colour keeps its brightness and
 * its hue order, but the hue is carried onto the sapphire cyan -> 532 nm emerald -> amber triad so
 * the instrument never shows magenta or rainbow. The authoritative buffer itself is untouched.
 */
export function displayPhysicsColor(r: number, g: number, b: number, out: THREE.Color): THREE.Color {
  const mx = Math.max(r, g, b);
  const mn = Math.min(r, g, b);
  const lum = Math.max(0.0, Math.min(1.0, 0.2126 * r + 0.7152 * g + 0.0722 * b));
  let h = 0;
  const d = mx - mn;
  if (d > 1e-6) {
    if (mx === r) h = ((g - b) / d + 6) % 6;
    else if (mx === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h /= 6;
  }
  // hue circle -> position on the triad ring (cyan -> emerald -> amber -> cyan)
  const t = (((0.55 - h) % 1) + 1) % 1;
  const seg = t * 3;
  const i0 = Math.floor(seg) % 3;
  const i1 = (i0 + 1) % 3;
  const f = seg - Math.floor(seg);
  const e = f * f * (3 - 2 * f);
  const a = PHYSICS_TRIAD[i0];
  const c = PHYSICS_TRIAD[i1];
  const k = 0.55 + 0.75 * lum;
  const sat = Math.min(1, d / Math.max(1e-6, mx) + 0.25);
  const rr = (a[0] + (c[0] - a[0]) * e) * k;
  const gg = (a[1] + (c[1] - a[1]) * e) * k;
  const bb = (a[2] + (c[2] - a[2]) * e) * k;
  const grey = (rr + gg + bb) / 3;
  return out.setRGB(grey + (rr - grey) * sat, grey + (gg - grey) * sat, grey + (bb - grey) * sat);
}
