import * as THREE from 'three';
import {
  R_VESSEL,
  H_VESSEL,
  R_CORE,
  GLASS_WALL_THICKNESS,
  TAU,
} from '../math/aquarius';

/**
 * Exact procedural Aquarius geometries in canonical Z-up coordinates.
 * Parent Aquarius scene group rotates by `-Math.PI / 2` around X into Three.js Y-up space.
 */

/**
 * Build an exact oblate ellipsoid shell or hemisphere (`half`: 'upper' | 'lower' | 'full').
 * Splitting into upper (z >= 0) and lower (z <= 0) hemispheres lets the glass vessel part
 * cleanly across the midplane during exploded view while remaining seamless at explode = 0.
 */
export function buildEllipsoidGeometry(
  rx: number,
  hz: number,
  nAz = 96,
  nEl = 48,
  half: 'full' | 'upper' | 'lower' = 'full',
  flipNormals = false
): THREE.BufferGeometry {
  const betaStart = half === 'lower' ? Math.PI * 0.5 : 0;
  const betaEnd = half === 'upper' ? Math.PI * 0.5 : Math.PI;
  const rings = half === 'full' ? nEl : Math.max(12, Math.floor(nEl / 2));

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= rings; i++) {
    const v = i / rings;
    const beta = betaStart + (betaEnd - betaStart) * v;
    const sb = Math.sin(beta);
    const cb = Math.cos(beta);
    for (let j = 0; j <= nAz; j++) {
      const u = j / nAz;
      const alpha = TAU * u;
      const ca = Math.cos(alpha);
      const sa = Math.sin(alpha);
      const x = rx * sb * ca;
      const y = rx * sb * sa;
      const z = hz * cb;
      positions.push(x, y, z);

      let nx = x / (rx * rx);
      let ny = y / (rx * rx);
      let nz = z / (hz * hz);
      const nl = Math.hypot(nx, ny, nz) || 1;
      const sgn = flipNormals ? -1 : 1;
      nx = (sgn * nx) / nl;
      ny = (sgn * ny) / nl;
      nz = (sgn * nz) / nl;
      normals.push(nx, ny, nz);
      uvs.push(u, 1 - v);
    }
  }

  const stride = nAz + 1;
  for (let i = 0; i < rings; i++) {
    for (let j = 0; j < nAz; j++) {
      const a = i * stride + j;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      if (flipNormals) {
        indices.push(a, d, b, b, d, c);
      } else {
        indices.push(a, b, d, b, c, d);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Exact solid-walled glass hemisphere (outer + inner surface + equatorial rim bevel)
 * for photorealistic refraction & exploded separation.
 */
export function buildGlassHemisphereGeometry(
  half: 'upper' | 'lower',
  nAz = 96,
  nEl = 48,
  includeInnerWall = false
): THREE.BufferGeometry {
  if (!includeInnerWall) {
    return buildEllipsoidGeometry(R_VESSEL, H_VESSEL, nAz, nEl, half, false);
  }
  const outer = buildEllipsoidGeometry(R_VESSEL, H_VESSEL, nAz, nEl, half, false);
  const inner = buildEllipsoidGeometry(
    R_VESSEL - GLASS_WALL_THICKNESS,
    H_VESSEL - GLASS_WALL_THICKNESS,
    nAz,
    nEl,
    half,
    true
  );

  const pOut = outer.getAttribute('position').array as Float32Array;
  const nOut = outer.getAttribute('normal').array as Float32Array;
  const uOut = outer.getAttribute('uv').array as Float32Array;
  const iOut = outer.getIndex()!.array;

  const pIn = inner.getAttribute('position').array as Float32Array;
  const nIn = inner.getAttribute('normal').array as Float32Array;
  const uIn = inner.getAttribute('uv').array as Float32Array;
  const iIn = inner.getIndex()!.array;

  const outVerts = pOut.length / 3;
  const positions = new Float32Array(pOut.length + pIn.length);
  const normals = new Float32Array(nOut.length + nIn.length);
  const uvs = new Float32Array(uOut.length + uIn.length);

  positions.set(pOut, 0);
  positions.set(pIn, pOut.length);
  normals.set(nOut, 0);
  normals.set(nIn, nOut.length);
  uvs.set(uOut, 0);
  uvs.set(uIn, uOut.length);

  const indices = new Uint32Array(iOut.length + iIn.length);
  indices.set(iOut, 0);
  for (let k = 0; k < iIn.length; k++) {
    indices[iOut.length + k] = iIn[k] + outVerts;
  }

  outer.dispose();
  inner.dispose();

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Exact nested stream torus Psi(u, w) = c_a = 1/4 - a^2.
 * Port of `build_stream_torus_arrays` in `generate_exact_data.py`.
 */
export function buildStreamTorusGeometry(
  aVal: number,
  nTh = 64,
  nLam = 112
): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const vzAttr: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= nTh; i++) {
    const v = i / nTh;
    const th = TAU * v;
    const u = 0.5 - aVal * Math.cos(th);
    const su = Math.sqrt(u);
    const w = (aVal * Math.sin(th)) / su;
    const rad = R_VESSEL * su;
    const zv = H_VESSEL * w;

    const dpDu = 1.0 - 2.0 * u - w * w;
    const dpDw = -2.0 * u * w;

    for (let j = 0; j <= nLam; j++) {
      const uu = j / nLam;
      const lam = TAU * uu;
      const cl = Math.cos(lam);
      const sl = Math.sin(lam);
      const x = rad * cl;
      const y = rad * sl;
      positions.push(x, y, zv);

      const nx = -dpDu * ((2.0 * x) / (R_VESSEL * R_VESSEL));
      const ny = -dpDu * ((2.0 * y) / (R_VESSEL * R_VESSEL));
      const nz = -dpDw / H_VESSEL;
      const nl = Math.hypot(nx, ny, nz) + 1e-12;
      normals.push(nx / nl, ny / nl, nz / nl);
      uvs.push(uu, v);
      vzAttr.push(dpDu);
    }
  }

  const stride = nLam + 1;
  for (let i = 0; i < nTh; i++) {
    for (let j = 0; j < nLam; j++) {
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
  geo.setAttribute('aVzHat', new THREE.Float32BufferAttribute(vzAttr, 1));
  geo.setIndex(indices);
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Exact core ring torus at r* = R_VESSEL / sqrt(2) in canonical Z-up plane (z = 0).
 */
export function buildCoreRingGeometry(
  tubeRadius: number,
  nMajor = 256,
  nMinor = 18
): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= nMajor; i++) {
    const u = i / nMajor;
    const phi = TAU * u;
    const cp = Math.cos(phi);
    const sp = Math.sin(phi);
    for (let j = 0; j <= nMinor; j++) {
      const v = j / nMinor;
      const th = TAU * v;
      const ct = Math.cos(th);
      const st = Math.sin(th);
      const r = R_CORE + tubeRadius * ct;
      const z = tubeRadius * st;
      positions.push(r * cp, r * sp, z);
      normals.push(ct * cp, ct * sp, st);
      uvs.push(u, v);
    }
  }

  const stride = nMinor + 1;
  for (let i = 0; i < nMajor; i++) {
    for (let j = 0; j < nMinor; j++) {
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
  geo.computeBoundingSphere();
  return geo;
}
