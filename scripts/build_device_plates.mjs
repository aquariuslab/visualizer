#!/usr/bin/env node
/**
 * Parametric CSG mesh builder using `manifold-3d` WASM.
 * Builds the exact watertight, outer-chamfered lower and upper cast-PMMA optical half-plates
 * matching `aquariuslab/aquarius prototype/cad/aquarius_benchtop.scad` (240.0 x 80.0 mm split stack:
 * two 40.0 mm slabs, 12 prolate R_cut=15.32 mm / H_cut=30.64 mm cavities on R_ring=90 mm,
 * 3.00 mm toroidal coupling groove, central volume-matched K=0 null cylinder R_ref=12.509 mm,
 * 30 counterbored M4 fastener holes at R=114/60/24 mm, 3 alignment dowel sockets at R=42 mm,
 * Viton O-ring face-seal grooves at R=109/68/16.5 mm, Gate G2 Triodos 3-branch carry-trit
 * junction at (R=42 mm, 300 deg), upper sapphire window recesses, and lower pressure tap ports).
 *
 * Exports compact little-endian binary (`public/device/aquarius_d12_plates.bin`):
 *   Uint32 header[6]:
 *     [0] magic 0x41514431 ('AQD1')
 *     [1] lowerVertCount
 *     [2] lowerIndexCount
 *     [3] upperVertCount
 *     [4] upperIndexCount
 *     [5] version (2 = 240x80mm benchtop prototype)
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import Module from 'manifold-3d';

const MM_TO_SCENE = 0.025; // 240 mm -> 6.00 scene units

// Exact aquarius_benchtop.scad parametric dimensions (mm)
const R_EFF = 15.0;
const DELTA_COMP = 0.32;
const R_CAV = R_EFF + DELTA_COMP; // 15.32
const GAMMA_AR = 2.0;
const H_CAV = R_CAV * GAMMA_AR; // 30.64
const R_STAR = R_EFF / Math.SQRT2; // 10.6066
const A_SHELL = Math.sqrt(0.25 - 0.10);
const R_SHELL_OUT = R_EFF * Math.sqrt(0.5 + A_SHELL); // 14.1295

const N_CELLS = 12;
const R_RING = 90.0;
const D_CHAN = 3.0;
const R_OUTER = 120.0;
const PLATE_HALF_THK = 40.0;
const CHAMFER = 1.6;

const R_REF_CYL = R_CAV * Math.sqrt(2 / 3); // 12.5087
const D_PORT_BORE = 1.2;
const D_PORT_CBORE = 3.6;
const H_PORT_CBORE = 5.2;

const D_SAPPHIRE_WIN = 22.0;
const H_SAPPHIRE_PKT = 7.5;

const W_ORING = 2.5;
const H_ORING = 1.8;
const R_SEAL_OUT = 109.0;
const R_SEAL_IN = 68.0;
const R_SEAL_NULL = 16.5;

const D_M4_CLEAR = 4.3;
const D_M4_CBORE = 7.6;
const H_M4_CBORE = 4.5;
const R_BOLT_OUT = 114.0;
const R_BOLT_IN = 60.0;
const R_BOLT_NULL = 24.0;

const R_DOWEL = 42.0;
const D_DOWEL = 4.0;
const DOWEL_ANGLES = [15.0, 135.0, 240.0];

const R_TRIODOS = 42.0;
const ANG_TRIODOS = 300.0;
const L_TRI_BRANCH = 11.0;
const D_TRI_CHAN = 2.2;
const D_TRI_NODE = 3.4;
const D_TRI_COIL = 12.0;
const R_TRI_SEAL = L_TRI_BRANCH + 4.5;

/**
 * Convert a Manifold mesh (Z-up mm) into Three.js Y-up scene-unit buffers
 * with crisp crease-angle split normals (flat faces & chamfers razor-sharp,
 * ellipsoidal cavities & bores silky smooth).
 */
function buildCreaseSplitBuffers(manifoldMesh, creaseDeg = 34) {
  const { numProp, vertProperties, triVerts } = manifoldMesh;
  const numVerts = vertProperties.length / numProp;
  const numTris = triVerts.length / 3;
  const cosThresh = Math.cos((creaseDeg * Math.PI) / 180);

  const rawPos = new Float32Array(numVerts * 3);
  for (let i = 0; i < numVerts; i++) {
    const x = vertProperties[i * numProp + 0] * MM_TO_SCENE;
    const y = vertProperties[i * numProp + 1] * MM_TO_SCENE;
    const z = vertProperties[i * numProp + 2] * MM_TO_SCENE;
    rawPos[i * 3 + 0] = x;
    rawPos[i * 3 + 1] = z;
    rawPos[i * 3 + 2] = -y;
  }

  const faceNormals = new Float32Array(numTris * 3);
  const vertTris = Array.from({ length: numVerts }, () => []);

  for (let t = 0; t < numTris; t++) {
    const i0 = triVerts[t * 3 + 0];
    const i1 = triVerts[t * 3 + 1];
    const i2 = triVerts[t * 3 + 2];

    const ax = rawPos[i0 * 3], ay = rawPos[i0 * 3 + 1], az = rawPos[i0 * 3 + 2];
    const bx = rawPos[i1 * 3], by = rawPos[i1 * 3 + 1], bz = rawPos[i1 * 3 + 2];
    const cx = rawPos[i2 * 3], cy = rawPos[i2 * 3 + 1], cz = rawPos[i2 * 3 + 2];

    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    faceNormals[t * 3 + 0] = nx;
    faceNormals[t * 3 + 1] = ny;
    faceNormals[t * 3 + 2] = nz;

    vertTris[i0].push(t);
    vertTris[i1].push(t);
    vertTris[i2].push(t);
  }

  const outPos = [];
  const outNorm = [];
  const outIdx = new Uint32Array(numTris * 3);
  const vertCache = Array.from({ length: numVerts }, () => []);

  for (let t = 0; t < numTris; t++) {
    const fnx = faceNormals[t * 3 + 0];
    const fny = faceNormals[t * 3 + 1];
    const fnz = faceNormals[t * 3 + 2];

    for (let k = 0; k < 3; k++) {
      const rv = triVerts[t * 3 + k];
      let sx = 0, sy = 0, sz = 0;
      const adj = vertTris[rv];
      for (let j = 0; j < adj.length; j++) {
        const at = adj[j];
        const anx = faceNormals[at * 3 + 0];
        const any = faceNormals[at * 3 + 1];
        const anz = faceNormals[at * 3 + 2];
        if (fnx * anx + fny * any + fnz * anz >= cosThresh) {
          sx += anx;
          sy += any;
          sz += anz;
        }
      }
      const sl = Math.hypot(sx, sy, sz) || 1;
      sx /= sl;
      sy /= sl;
      sz /= sl;

      const bucket = vertCache[rv];
      let matched = -1;
      for (let b = 0; b < bucket.length; b++) {
        const entry = bucket[b];
        if (entry.nx * sx + entry.ny * sy + entry.nz * sz > 0.9999) {
          matched = entry.idx;
          break;
        }
      }
      if (matched < 0) {
        matched = outPos.length / 3;
        outPos.push(rawPos[rv * 3 + 0], rawPos[rv * 3 + 1], rawPos[rv * 3 + 2]);
        outNorm.push(sx, sy, sz);
        bucket.push({ idx: matched, nx: sx, ny: sy, nz: sz });
      }
      outIdx[t * 3 + k] = matched;
    }
  }

  return {
    positions: new Float32Array(outPos),
    normals: new Float32Array(outNorm),
    indices: outIdx,
    vertCount: outPos.length / 3,
    indexCount: outIdx.length,
  };
}

function makeChamferedBlank(Manifold, CrossSection, zBottom, zTop, rOuter, chOuter, chMating) {
  // 2D revolved profile in (r, z): crisp bevel on outer face and subtle 0.6 mm relief chamfer on mating seam
  const pts = [
    [0, zBottom],
    [rOuter - chBottomVal(zBottom, chOuter, chMating), zBottom],
    [rOuter, zBottom + chBottomVal(zBottom, chOuter, chMating)],
    [rOuter, zTop - chTopVal(zTop, chOuter, chMating)],
    [rOuter - chTopVal(zTop, chOuter, chMating), zTop],
    [0, zTop],
  ];
  const cs = new CrossSection([pts]);
  const solid = Manifold.revolve(cs, 96, 360);
  cs.delete();
  return solid;
}

function chBottomVal(zBottom, chOuter, chMating) {
  return zBottom < -1 ? chOuter : chMating;
}
function chTopVal(zTop, chOuter, chMating) {
  return zTop > 1 ? chOuter : chMating;
}

function makeOringGroove(Manifold, CrossSection, rSeal, segs = 72) {
  const cs = CrossSection.square([W_ORING, H_ORING + 0.3], false).translate([
    rSeal - W_ORING * 0.5,
    -H_ORING,
  ]);
  const g = Manifold.revolve(cs, segs, 360);
  cs.delete();
  return g;
}

async function main() {
  const t0 = Date.now();
  const wasm = await Module();
  wasm.setup();
  const { Manifold, CrossSection } = wasm;

  const commonCutters = [];

  // 1. 12 Prolate ellipsoidal cavities (R_cut = 15.32 mm, H_cut = 30.64 mm, gamma = 2.00)
  const unitSphere = Manifold.sphere(1.0, 32);
  const ellipsoid = unitSphere.scale([R_CAV, R_CAV, H_CAV]);
  unitSphere.delete();

  for (let i = 0; i < N_CELLS; i++) {
    const deg = (i * 360) / N_CELLS;
    commonCutters.push(ellipsoid.translate([R_RING, 0, 0]).rotate([0, 0, deg]));
  }
  ellipsoid.delete();

  // 2. Corner-free 3.00 mm D12 toroidal coupling channel
  const chanCircle = CrossSection.circle(D_CHAN * 0.5, 16).translate([R_RING, 0]);
  commonCutters.push(Manifold.revolve(chanCircle, 84, 360));
  chanCircle.delete();

  // 3. Central volume-matched K = 0 constant-inertia null cylinder (R_ref = 12.509 mm, 2H = 61.28 mm)
  commonCutters.push(Manifold.cylinder(2 * H_CAV, R_REF_CYL, R_REF_CYL, 44, true));

  // 4. 30 M4 fastener through-bores (12 outer R=114, 12 inner R=60, 6 null-clamp R=24)
  const boltClearBase = Manifold.cylinder(2 * PLATE_HALF_THK + 6.0, D_M4_CLEAR * 0.5, D_M4_CLEAR * 0.5, 14, true);
  for (let i = 0; i < N_CELLS; i++) {
    const deg = ((i + 0.5) * 360) / N_CELLS;
    commonCutters.push(boltClearBase.translate([R_BOLT_OUT, 0, 0]).rotate([0, 0, deg]));
    commonCutters.push(boltClearBase.translate([R_BOLT_IN, 0, 0]).rotate([0, 0, deg]));
  }
  for (let j = 0; j < 6; j++) {
    commonCutters.push(boltClearBase.translate([R_BOLT_NULL, 0, 0]).rotate([0, 0, j * 60 + 30]));
  }
  boltClearBase.delete();

  // 5. 3 Asymmetric alignment dowel sockets (10 mm deep into each mating face at z = 0)
  const dowelBase = Manifold.cylinder(20.0, D_DOWEL * 0.5, D_DOWEL * 0.5, 14, true);
  for (const deg of DOWEL_ANGLES) {
    commonCutters.push(dowelBase.translate([R_DOWEL, 0, 0]).rotate([0, 0, deg]));
  }
  dowelBase.delete();

  // 6. Integrated Gate G2 Triodos 3-branch junction channels on z = 0 split plane
  const triParts = [];
  triParts.push(Manifold.sphere(D_TRI_NODE * 0.5, 16));
  const triArmBase = Manifold.cylinder(L_TRI_BRANCH, D_TRI_CHAN * 0.5, D_TRI_CHAN * 0.5, 12, false).rotate([0, 90, 0]);
  for (let k = 0; k < 3; k++) {
    triParts.push(triArmBase.rotate([0, 0, k * 120]));
  }
  triArmBase.delete();
  const triCommon = Manifold.union(triParts).translate([R_TRIODOS, 0, 0]).rotate([0, 0, ANG_TRIODOS]);
  for (const tp of triParts) tp.delete();
  commonCutters.push(triCommon);

  const commonUnion = Manifold.union(commonCutters);
  for (const c of commonCutters) c.delete();

  // --- LOWER-PLATE-ONLY CUTTERS ---
  const lowerOnly = [];

  // Counterbores for 30 M4 bottom locknuts/heads
  const cbLowerBase = Manifold.cylinder(H_M4_CBORE + 0.6, D_M4_CBORE * 0.5, D_M4_CBORE * 0.5, 16, false).translate([
    0,
    0,
    -PLATE_HALF_THK - 0.6,
  ]);
  for (let i = 0; i < N_CELLS; i++) {
    const deg = ((i + 0.5) * 360) / N_CELLS;
    lowerOnly.push(cbLowerBase.translate([R_BOLT_OUT, 0, 0]).rotate([0, 0, deg]));
    lowerOnly.push(cbLowerBase.translate([R_BOLT_IN, 0, 0]).rotate([0, 0, deg]));
  }
  for (let j = 0; j < 6; j++) {
    lowerOnly.push(cbLowerBase.translate([R_BOLT_NULL, 0, 0]).rotate([0, 0, j * 60 + 30]));
  }
  cbLowerBase.delete();

  // Viton O-ring face-seal grooves on z = 0 mating plane (outer, inner, null, triodos)
  lowerOnly.push(makeOringGroove(Manifold, CrossSection, R_SEAL_OUT, 84));
  lowerOnly.push(makeOringGroove(Manifold, CrossSection, R_SEAL_IN, 64));
  lowerOnly.push(makeOringGroove(Manifold, CrossSection, R_SEAL_NULL, 40));
  lowerOnly.push(
    makeOringGroove(Manifold, CrossSection, R_TRI_SEAL, 36)
      .translate([R_TRIODOS, 0, 0])
      .rotate([0, 0, ANG_TRIODOS])
  );

  // Lower sensor ports at r* (0 deg) and r_out (+35 deg) with outer ferrule counterbores
  const boreBase = Manifold.cylinder(PLATE_HALF_THK + 1.0, D_PORT_BORE * 0.5, D_PORT_BORE * 0.5, 10, false).translate([
    0,
    0,
    -PLATE_HALF_THK - 0.6,
  ]);
  const cbPortBase = Manifold.cylinder(H_PORT_CBORE + 0.6, D_PORT_CBORE * 0.5, D_PORT_CBORE * 0.5, 12, false).translate([
    0,
    0,
    -PLATE_HALF_THK - 0.6,
  ]);
  for (let i = 0; i < N_CELLS; i++) {
    const deg = (i * 360) / N_CELLS;
    // r* pressure tap at local 0 deg
    lowerOnly.push(boreBase.translate([R_RING + R_STAR, 0, 0]).rotate([0, 0, deg]));
    lowerOnly.push(cbPortBase.translate([R_RING + R_STAR, 0, 0]).rotate([0, 0, deg]));
    // Psi=0.10 outer shell tap at local +35 deg
    const rad35 = (35 * Math.PI) / 180;
    const px = R_RING + R_SHELL_OUT * Math.cos(rad35);
    const py = R_SHELL_OUT * Math.sin(rad35);
    lowerOnly.push(boreBase.translate([px, py, 0]).rotate([0, 0, deg]));
    lowerOnly.push(cbPortBase.translate([px, py, 0]).rotate([0, 0, deg]));
  }
  // Triodos lower inlet & central readout taps
  lowerOnly.push(boreBase.translate([R_TRIODOS, 0, 0]).rotate([0, 0, ANG_TRIODOS]));
  lowerOnly.push(cbPortBase.translate([R_TRIODOS, 0, 0]).rotate([0, 0, ANG_TRIODOS]));
  boreBase.delete();
  cbPortBase.delete();

  const lowerOnlyUnion = Manifold.union(lowerOnly);
  for (const c of lowerOnly) c.delete();

  // --- UPPER-PLATE-ONLY CUTTERS ---
  const upperOnly = [];

  // Counterbores for 30 M4 socket-head cap screws on top face z = +40 mm
  const cbUpperBase = Manifold.cylinder(H_M4_CBORE + 0.6, D_M4_CBORE * 0.5, D_M4_CBORE * 0.5, 16, false).translate([
    0,
    0,
    PLATE_HALF_THK - H_M4_CBORE,
  ]);
  for (let i = 0; i < N_CELLS; i++) {
    const deg = ((i + 0.5) * 360) / N_CELLS;
    upperOnly.push(cbUpperBase.translate([R_BOLT_OUT, 0, 0]).rotate([0, 0, deg]));
    upperOnly.push(cbUpperBase.translate([R_BOLT_IN, 0, 0]).rotate([0, 0, deg]));
  }
  for (let j = 0; j < 6; j++) {
    upperOnly.push(cbUpperBase.translate([R_BOLT_NULL, 0, 0]).rotate([0, 0, j * 60 + 30]));
  }
  cbUpperBase.delete();

  // 12 Upper sapphire thermal/optical pole window recesses (d = 22.0 mm, h = 7.5 mm)
  const sapphBase = Manifold.cylinder(H_SAPPHIRE_PKT + 0.6, D_SAPPHIRE_WIN * 0.5, D_SAPPHIRE_WIN * 0.5, 24, false).translate([
    R_RING,
    0,
    PLATE_HALF_THK - H_SAPPHIRE_PKT,
  ]);
  for (let i = 0; i < N_CELLS; i++) {
    upperOnly.push(sapphBase.rotate([0, 0, (i * 360) / N_CELLS]));
  }
  sapphBase.delete();

  // Triodos upper Kelvin scalar bias coil recess (d = 12.0 mm, h = 8.0 mm)
  upperOnly.push(
    Manifold.cylinder(8.6, D_TRI_COIL * 0.5, D_TRI_COIL * 0.5, 20, false)
      .translate([R_TRIODOS, 0, PLATE_HALF_THK - 8.0])
      .rotate([0, 0, ANG_TRIODOS])
  );

  const upperOnlyUnion = Manifold.union(upperOnly);
  for (const c of upperOnly) c.delete();

  // Build chamfered cast-PMMA blanks & subtract
  const lowerBlank = makeChamferedBlank(Manifold, CrossSection, -PLATE_HALF_THK, 0, R_OUTER, CHAMFER, 0.55);
  const lowerStep = lowerBlank.subtract(commonUnion);
  const lowerPlate = lowerStep.subtract(lowerOnlyUnion);
  lowerBlank.delete();
  lowerStep.delete();
  lowerOnlyUnion.delete();

  const upperBlank = makeChamferedBlank(Manifold, CrossSection, 0, PLATE_HALF_THK, R_OUTER, CHAMFER, 0.55);
  const upperStep = upperBlank.subtract(commonUnion);
  const upperPlate = upperStep.subtract(upperOnlyUnion);
  upperBlank.delete();
  upperStep.delete();
  upperOnlyUnion.delete();
  commonUnion.delete();

  const lowerMesh = lowerPlate.getMesh();
  const upperMesh = upperPlate.getMesh();
  const lowerVol = lowerPlate.volume();
  const upperVol = upperPlate.volume();
  const lowerBBox = lowerPlate.boundingBox();
  const upperBBox = upperPlate.boundingBox();

  lowerPlate.delete();
  upperPlate.delete();

  const lowerBuf = buildCreaseSplitBuffers(lowerMesh, 34);
  const upperBuf = buildCreaseSplitBuffers(upperMesh, 34);

  const headerBytes = 6 * 4;
  const totalBytes =
    headerBytes +
    lowerBuf.positions.byteLength +
    lowerBuf.normals.byteLength +
    lowerBuf.indices.byteLength +
    upperBuf.positions.byteLength +
    upperBuf.normals.byteLength +
    upperBuf.indices.byteLength;

  const out = new ArrayBuffer(totalBytes);
  const u32 = new Uint32Array(out, 0, 6);
  u32[0] = 0x41514431; // 'AQD1'
  u32[1] = lowerBuf.vertCount;
  u32[2] = lowerBuf.indexCount;
  u32[3] = upperBuf.vertCount;
  u32[4] = upperBuf.indexCount;
  u32[5] = 2; // version 2: 240x80mm chamfered benchtop stack

  const bytes = new Uint8Array(out);
  let off = headerBytes;
  const writeChunk = (arr) => {
    bytes.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), off);
    off += arr.byteLength;
  };
  writeChunk(lowerBuf.positions);
  writeChunk(lowerBuf.normals);
  writeChunk(lowerBuf.indices);
  writeChunk(upperBuf.positions);
  writeChunk(upperBuf.normals);
  writeChunk(upperBuf.indices);

  const outPath = resolve('public/device/aquarius_d12_plates.bin');
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, bytes);

  console.log(
    JSON.stringify(
      {
        outPath,
        elapsedMs: Date.now() - t0,
        fileSizeKB: Number((totalBytes / 1024).toFixed(1)),
        lower: {
          verts: lowerBuf.vertCount,
          tris: lowerBuf.indexCount / 3,
          volumeMm3: Number(lowerVol.toFixed(2)),
          bboxMm: lowerBBox,
        },
        upper: {
          verts: upperBuf.vertCount,
          tris: upperBuf.indexCount / 3,
          volumeMm3: Number(upperVol.toFixed(2)),
          bboxMm: upperBBox,
        },
      },
      null,
      2
    )
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
