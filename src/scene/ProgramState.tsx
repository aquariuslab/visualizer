import { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import {
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
} from 'three/webgpu';
import {
  Fn,
  abs,
  cameraPosition,
  clamp,
  dot,
  float,
  max,
  min,
  mix,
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
import type { Bit } from '../math/junction';
import { U2_CANONICAL_PROGRAMS, traceU2A13 } from '../math/program';
import { useAquariusStore } from '../state/store';

interface NodeSpec {
  id: string;
  pos: [number, number, number];
  kind: 'program' | 'mux' | 'input' | 'output';
  progIdx?: 0 | 1 | 2 | 3;
  inputIdx?: 0 | 1;
}

type SignalKey =
  | 'p0'
  | 'p1'
  | 'p2'
  | 'p3'
  | 'a0'
  | 'a1'
  | 'mL_not'
  | 'mL_g0'
  | 'mL_g1'
  | 'mL_out'
  | 'mR_not'
  | 'mR_g0'
  | 'mR_g1'
  | 'mR_out'
  | 'mRoot_not'
  | 'mRoot_g0'
  | 'mRoot_g1'
  | 'out';

interface RoutedPipeSpec {
  waypoints: [number, number, number][];
  signalKey: SignalKey;
  elevated?: boolean;
}

/** Build a smooth rounded-corner 3D CurvePath through architectural waypoints (zero sharp kinks). */
function buildRoundedPipeCurve(waypoints: [number, number, number][], cornerRadius = 0.18): THREE.CurvePath<THREE.Vector3> {
  const pts = waypoints.map((w) => new THREE.Vector3(w[0], w[1], w[2]));
  const path = new THREE.CurvePath<THREE.Vector3>();
  if (pts.length < 2) return path;
  if (pts.length === 2) {
    path.add(new THREE.LineCurve3(pts[0], pts[1]));
    return path;
  }

  let curStart = pts[0].clone();
  for (let i = 1; i < pts.length - 1; i++) {
    const prev = pts[i - 1];
    const curr = pts[i];
    const next = pts[i + 1];
    const vIn = curr.clone().sub(prev);
    const vOut = next.clone().sub(curr);
    const lenIn = vIn.length();
    const lenOut = vOut.length();
    const r = Math.min(cornerRadius, lenIn * 0.42, lenOut * 0.42);
    if (r < 0.01) {
      path.add(new THREE.LineCurve3(curStart, curr));
      curStart = curr.clone();
      continue;
    }
    const pBefore = curr.clone().addScaledVector(vIn.normalize(), -r);
    const pAfter = curr.clone().addScaledVector(vOut.normalize(), r);
    if (curStart.distanceTo(pBefore) > 1e-4) {
      path.add(new THREE.LineCurve3(curStart, pBefore));
    }
    path.add(new THREE.QuadraticBezierCurve3(pBefore, curr, pAfter));
    curStart = pAfter;
  }
  const last = pts[pts.length - 1];
  if (curStart.distanceTo(last) > 1e-4) {
    path.add(new THREE.LineCurve3(curStart, last));
  }
  return path;
}

/** Chamfered machined cylinder/disc profile via LatheGeometry. */
function buildMachinedDisc(rOuter: number, height: number, chamfer: number, segs = 64): THREE.BufferGeometry {
  const h2 = height * 0.5;
  const c = Math.min(chamfer, h2 * 0.45, rOuter * 0.15);
  return new THREE.LatheGeometry(
    [
      new THREE.Vector2(0, -h2),
      new THREE.Vector2(rOuter - c, -h2),
      new THREE.Vector2(rOuter, -h2 + c),
      new THREE.Vector2(rOuter, h2 - c),
      new THREE.Vector2(rOuter - c, h2),
      new THREE.Vector2(0, h2),
    ],
    segs
  );
}

/** Chamfered hollow machined collar via LatheGeometry. */
function buildMachinedCollar(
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
 * State 5 — The Program (Theorem A13 of `aquarius/paper.tex`), ZERO text labels:
 * Precision physical optical/fluidic universal computer U_2 (16 junctions) mounted on a
 * dark machined anodized-titanium circular optical breadboard inside the 12-vessel ring:
 *   - 4 clickable field-biased program junctions (p_00..p_11) with machined brass/copper
 *     Kelvin magnetic bias collars gliding on twin stainless guide rods (NOR <-> NAND)
 *   - 3 four-junction NAND multiplexers (12 machined titanium/sapphire optical junctions)
 *   - Clean non-crossing architectural sapphire light-pipes (elevated selector bridge tier
 *     so zero conduits ever collide) terminating in machined C360 brass bulkhead ferrules.
 */
export function ProgramState() {
  const groupRef = useRef<THREE.Group>(null);
  const hemiLightRef = useRef<THREE.HemisphereLight>(null);
  const keyLightRef = useRef<THREE.DirectionalLight>(null);
  const rimLightRef = useRef<THREE.DirectionalLight>(null);
  const warmLightRef = useRef<THREE.PointLight>(null);
  const weightRef = useRef(0);
  const uWeight = useMemo(() => uniform(0.0), []);
  const uTime = useMemo(() => uniform(0.0), []);

  const toggleProgramBit = useAquariusStore((s) => s.toggleProgramBit);
  const toggleProgramInput = useAquariusStore((s) => s.toggleProgramInput);

  // Per-signal live uniforms (18 signal channels across the 16-junction fixed-wiring U_2 network)
  const sigUniforms = useMemo(
    () => ({
      p0: uniform(0.0),
      p1: uniform(1.0),
      p2: uniform(1.0),
      p3: uniform(0.0),
      a0: uniform(1.0),
      a1: uniform(0.0),
      mL_not: uniform(0.0),
      mL_g0: uniform(1.0),
      mL_g1: uniform(0.0),
      mL_out: uniform(1.0),
      mR_not: uniform(0.0),
      mR_g0: uniform(1.0),
      mR_g1: uniform(1.0),
      mR_out: uniform(0.0),
      mRoot_not: uniform(1.0),
      mRoot_g0: uniform(0.0),
      mRoot_g1: uniform(1.0),
      out: uniform(1.0),
    }),
    []
  );

  // Precision planar optical breadboard layout (y = 0.0 is breadboard deck surface; zero overlapping pipes!)
  const { nodes, pipes, pipeGeos, ferruleMatrices, stanchionPositions } = useMemo(() => {
    const yData = 0.14; // Primary fluidic/optical signal pipe height above breadboard deck
    const yBus = 0.44; // Elevated selector bridge tier (clears every data pipe cleanly!)

    // 4 Program junctions (top arc, symmetrical)
    const p0: [number, number, number] = [-2.70, 0.0, -2.15];
    const p1: [number, number, number] = [-0.92, 0.0, -2.15];
    const p2: [number, number, number] = [0.92, 0.0, -2.15];
    const p3: [number, number, number] = [2.70, 0.0, -2.15];

    // Left 4-junction NAND MUX
    const mL_not: [number, number, number] = [-1.81, 0.0, -1.10];
    const mL_g0: [number, number, number] = [-2.52, 0.0, -0.32];
    const mL_g1: [number, number, number] = [-1.10, 0.0, -0.32];
    const mL_out: [number, number, number] = [-1.81, 0.0, 0.56];

    // Right 4-junction NAND MUX
    const mR_not: [number, number, number] = [1.81, 0.0, -1.10];
    const mR_g0: [number, number, number] = [1.10, 0.0, -0.32];
    const mR_g1: [number, number, number] = [2.52, 0.0, -0.32];
    const mR_out: [number, number, number] = [1.81, 0.0, 0.56];

    // Root 4-junction NAND MUX
    const mRoot_not: [number, number, number] = [0.0, 0.0, 0.68];
    const mRoot_g0: [number, number, number] = [-0.92, 0.0, 1.50];
    const mRoot_g1: [number, number, number] = [0.92, 0.0, 1.50];
    const mRoot_out: [number, number, number] = [0.0, 0.0, 2.38];

    // Input selector turrets (a0, a1) & final output optical collector
    const inA0: [number, number, number] = [-3.65, 0.0, -1.10];
    const inA1: [number, number, number] = [-3.65, 0.0, 0.68];
    const outPort: [number, number, number] = [0.0, 0.0, 3.35];

    const nList: NodeSpec[] = [
      { id: 'p0', pos: p0, kind: 'program', progIdx: 0 },
      { id: 'p1', pos: p1, kind: 'program', progIdx: 1 },
      { id: 'p2', pos: p2, kind: 'program', progIdx: 2 },
      { id: 'p3', pos: p3, kind: 'program', progIdx: 3 },
      { id: 'mL_not', pos: mL_not, kind: 'mux' },
      { id: 'mL_g0', pos: mL_g0, kind: 'mux' },
      { id: 'mL_g1', pos: mL_g1, kind: 'mux' },
      { id: 'mL_out', pos: mL_out, kind: 'mux' },
      { id: 'mR_not', pos: mR_not, kind: 'mux' },
      { id: 'mR_g0', pos: mR_g0, kind: 'mux' },
      { id: 'mR_g1', pos: mR_g1, kind: 'mux' },
      { id: 'mR_out', pos: mR_out, kind: 'mux' },
      { id: 'mRoot_not', pos: mRoot_not, kind: 'mux' },
      { id: 'mRoot_g0', pos: mRoot_g0, kind: 'mux' },
      { id: 'mRoot_g1', pos: mRoot_g1, kind: 'mux' },
      { id: 'mRoot_out', pos: mRoot_out, kind: 'mux' },
      { id: 'inA0', pos: inA0, kind: 'input', inputIdx: 0 },
      { id: 'inA1', pos: inA1, kind: 'input', inputIdx: 1 },
      { id: 'outPort', pos: outPort, kind: 'output' },
    ];

    const atY = (p: [number, number, number], y: number): [number, number, number] => [p[0], y, p[2]];

    // Clean orthogonal/45-deg non-crossing pipe routes (data on yData=0.14, selector buses cleanly arched on yBus=0.44!)
    const pList: RoutedPipeSpec[] = [
      // Program junctions -> Layer 1 MUX gates (clean direct vertical-chamfered channels on deck tier)
      { waypoints: [atY(p0, yData), [p0[0], yData, -1.25], [mL_g0[0], yData, -1.02], atY(mL_g0, yData)], signalKey: 'p0' },
      { waypoints: [atY(p1, yData), [p1[0], yData, -1.25], [mL_g1[0], yData, -1.02], atY(mL_g1, yData)], signalKey: 'p1' },
      { waypoints: [atY(p2, yData), [p2[0], yData, -1.25], [mR_g0[0], yData, -1.02], atY(mR_g0, yData)], signalKey: 'p2' },
      { waypoints: [atY(p3, yData), [p3[0], yData, -1.25], [mR_g1[0], yData, -1.02], atY(mR_g1, yData)], signalKey: 'p3' },

      // Internal Layer 1 MUX channels (deck tier, zero crossing)
      { waypoints: [atY(mL_not, yData), [mL_g0[0] + 0.12, yData, -0.82], atY(mL_g0, yData)], signalKey: 'mL_not' },
      { waypoints: [atY(mR_not, yData), [mR_g0[0] + 0.12, yData, -0.82], atY(mR_g0, yData)], signalKey: 'mR_not' },
      { waypoints: [atY(mL_g0, yData), [mL_g0[0], yData, 0.20], atY(mL_out, yData)], signalKey: 'mL_g0' },
      { waypoints: [atY(mL_g1, yData), [mL_g1[0], yData, 0.20], atY(mL_out, yData)], signalKey: 'mL_g1' },
      { waypoints: [atY(mR_g0, yData), [mR_g0[0], yData, 0.20], atY(mR_out, yData)], signalKey: 'mR_g0' },
      { waypoints: [atY(mR_g1, yData), [mR_g1[0], yData, 0.20], atY(mR_out, yData)], signalKey: 'mR_g1' },

      // Layer 1 outputs -> Root MUX gates (clean symmetric chamfered conduits)
      { waypoints: [atY(mL_out, yData), [-1.81, yData, 1.15], [-1.32, yData, 1.50], atY(mRoot_g0, yData)], signalKey: 'mL_out' },
      { waypoints: [atY(mR_out, yData), [1.81, yData, 1.15], [1.32, yData, 1.50], atY(mRoot_g1, yData)], signalKey: 'mR_out' },

      // Root MUX internal -> Output collector
      { waypoints: [atY(mRoot_not, yData), [-0.52, yData, 1.05], atY(mRoot_g0, yData)], signalKey: 'mRoot_not' },
      { waypoints: [atY(mRoot_g0, yData), [-0.92, yData, 2.02], atY(mRoot_out, yData)], signalKey: 'mRoot_g0' },
      { waypoints: [atY(mRoot_g1, yData), [0.92, yData, 2.02], atY(mRoot_out, yData)], signalKey: 'mRoot_g1' },
      { waypoints: [atY(mRoot_out, yData), atY(outPort, yData)], signalKey: 'out' },

      // Elevated Selector Bus a0 (cleanly bridges above p0/p1/p2/p3 conduits on yBus = 0.44!)
      {
        waypoints: [
          atY(inA0, yData),
          [inA0[0] + 0.35, yBus, -1.10],
          [mL_not[0], yBus, -1.10],
          atY(mL_not, yData + 0.08),
        ],
        signalKey: 'a0',
        elevated: true,
      },
      {
        waypoints: [
          [mL_not[0], yBus, -1.10],
          [mR_not[0], yBus, -1.10],
          atY(mR_not, yData + 0.08),
        ],
        signalKey: 'a0',
        elevated: true,
      },
      {
        waypoints: [
          [-1.42, yBus, -1.10],
          [mL_g1[0], yBus, -0.78],
          [mL_g1[0], yBus, -0.32],
          atY(mL_g1, yData + 0.08),
        ],
        signalKey: 'a0',
        elevated: true,
      },
      {
        waypoints: [
          [mR_not[0], yBus, -1.10],
          [mR_g1[0], yBus, -0.78],
          [mR_g1[0], yBus, -0.32],
          atY(mR_g1, yData + 0.08),
        ],
        signalKey: 'a0',
        elevated: true,
      },

      // Elevated Selector Bus a1 (cleanly bridges above mL_out -> mRoot_g0 conduit on yBus = 0.44!)
      {
        waypoints: [
          atY(inA1, yData),
          [inA1[0] + 0.35, yBus, 0.68],
          [mRoot_not[0], yBus, 0.68],
          atY(mRoot_not, yData + 0.08),
        ],
        signalKey: 'a1',
        elevated: true,
      },
      {
        waypoints: [
          [-0.45, yBus, 0.68],
          [0.92, yBus, 0.92],
          [0.92, yBus, 1.50],
          atY(mRoot_g1, yData + 0.08),
        ],
        signalKey: 'a1',
        elevated: true,
      },
    ];

    const geos: { glass: THREE.TubeGeometry; core: THREE.TubeGeometry }[] = [];
    const ferrules: THREE.Matrix4[] = [];
    const tmpDummy = new THREE.Object3D();
    const upVec = new THREE.Vector3(0, 1, 0);

    for (const p of pList) {
      const curve = buildRoundedPipeCurve(p.waypoints, 0.22);
      const tubularSegs = Math.max(20, Math.round(curve.getLength() * 14));
      geos.push({
        glass: new THREE.TubeGeometry(curve, tubularSegs, 0.044, 12, false),
        core: new THREE.TubeGeometry(curve, tubularSegs, 0.017, 8, false),
      });

      // Place machined brass bulkhead ferrules near the start and end of deck-level entries
      const addFerruleAt = (t: number) => {
        const pt = curve.getPoint(t);
        const tan = curve.getTangent(t).normalize();
        tmpDummy.position.copy(pt);
        tmpDummy.quaternion.setFromUnitVectors(upVec, tan);
        tmpDummy.scale.set(1, 1, 1);
        tmpDummy.updateMatrix();
        ferrules.push(tmpDummy.matrix.clone());
      };
      addFerruleAt(0.08);
      addFerruleAt(0.92);
    }

    // Stainless micro-stanchions supporting the elevated selector bridges at clean intervals
    const stanchions: [number, number, number][] = [
      [-3.15, 0.22, -1.10],
      [0.0, 0.22, -1.10],
      [-3.15, 0.22, 0.68],
      [-1.05, 0.22, 0.68],
    ];

    return {
      nodes: nList,
      pipes: pList,
      pipeGeos: geos,
      ferruleMatrices: ferrules,
      stanchionPositions: stanchions,
    };
  }, []);

  // --- Physical PBR Materials matching the museum-grade obsidian/titanium/brass instrument palette ---
  const pbrMats = useMemo(() => {
    // 1. Dark bead-blasted anodized titanium optical breadboard & junction pedestals
    const titanium = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(0x181d25),
      metalness: 0.84,
      roughness: 0.30,
      clearcoat: 0.30,
      clearcoatRoughness: 0.22,
      envMapIntensity: 1.5,
    });

    // 2. Machined C360 instrument brass (ferrules, bezels, Kelvin bias collar rings)
    const brass = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(0xd1a84e),
      metalness: 0.92,
      roughness: 0.22,
      clearcoat: 0.32,
      clearcoatRoughness: 0.18,
      envMapIntensity: 1.65,
    });

    // 3. Brushed 316L stainless steel (twin vertical guide rods, breadboard datum inlay, stanchions)
    const stainless = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(0xd2d8e0),
      metalness: 0.94,
      roughness: 0.20,
      clearcoat: 0.22,
      clearcoatRoughness: 0.20,
      envMapIntensity: 1.55,
    });

    // 4. Wound magnet-wire copper (field-held Kelvin bias coils on the 4 program junctions)
    const copperCoil = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(0xd8743a),
      metalness: 0.92,
      roughness: 0.24,
      clearcoat: 0.45,
      clearcoatRoughness: 0.16,
      envMapIntensity: 1.65,
    });
    copperCoil.colorNode = Fn(() => {
      const turn = sin(positionLocal.y.mul(220.0)).mul(0.5).add(0.5);
      return mix(vec3(0.45, 0.19, 0.07), vec3(0.92, 0.48, 0.23), pow(turn, float(0.8)));
    })();

    // 5. Recessed dark obsidian optical breadboard surface with subtle precision M6 metrology grid
    const deckSurface = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(0x070a0f),
      metalness: 0.45,
      roughness: 0.44,
      clearcoat: 0.25,
      clearcoatRoughness: 0.28,
      envMapIntensity: 0.72,
    });
    deckSurface.colorNode = Fn(() => {
      const p = positionLocal;
      const gx = abs(sin(p.x.mul(Math.PI / 0.45)));
      const gz = abs(sin(p.z.mul(Math.PI / 0.45)));
      const gridLine = smoothstep(float(0.035), float(0.0), min(gx, gz)).mul(0.018);
      return vec3(0.026, 0.034, 0.048).add(vec3(gridLine, gridLine.mul(1.12), gridLine.mul(1.3)));
    })();

    // 6. Optical blown-glass / sapphire sleeves & junction chambers (crystal clear Fresnel, zero milky soup!)
    const sapphireGlass = new MeshPhysicalNodeMaterial({
      color: new THREE.Color(0xd8e8fa),
      metalness: 0.0,
      roughness: 0.04,
      ior: 1.77,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
      envMapIntensity: 2.0,
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    sapphireGlass.opacityNode = Fn(() => {
      const N = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
      const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(3.0));
      return clamp(float(0.07).add(rim.mul(0.62)), float(0.05), float(0.76)).mul(uWeight);
    })();

    // 7. Matte anodized dark collar accent
    const darkAnodized = new MeshStandardNodeMaterial({
      color: new THREE.Color(0x11151b),
      metalness: 0.72,
      roughness: 0.42,
      envMapIntensity: 1.1,
    });

    return {
      titanium,
      brass,
      stainless,
      copperCoil,
      deckSurface,
      sapphireGlass,
      darkAnodized,
    };
  }, [uWeight]);

  // Refined laminar optical pulse materials (deep cobalt 0 vs crisp amber 1 — NEVER blown-out yellow sticks!)
  const signalMats = useMemo(() => {
    const map: Record<string, MeshBasicNodeMaterial> = {};
    for (const [key, uBit] of Object.entries(sigUniforms)) {
      const mat = new MeshBasicNodeMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        toneMapped: false,
        side: THREE.DoubleSide,
      });
      mat.colorNode = Fn(() => {
        const uCoord = uv().x;
        const pulse = float(0.68).add(float(0.32).mul(sin(uCoord.mul(18.0).sub(uTime.mul(4.2)))));
        const cobalt = vec3(0.06, 0.38, 1.05).mul(0.95);
        const amber = vec3(1.15, 0.50, 0.08).mul(1.20);
        return mix(cobalt, amber, uBit).mul(pulse).mul(uWeight);
      })();
      mat.opacityNode = float(1.0);
      map[key] = mat;
    }
    return map;
  }, [sigUniforms, uTime, uWeight]);

  // Shared procedural geometries for breadboard & junction assemblies
  const sharedGeos = useMemo(() => {
    const breadboardDeck = buildMachinedDisc(4.65, 0.22, 0.055, 96);
    const breadboardRim = buildMachinedCollar(4.48, 4.72, 0.26, 0.04, 96);
    const breadboardInlay = buildMachinedCollar(4.36, 4.44, 0.03, 0.008, 96);
    const breadboardSubFeet = buildMachinedDisc(0.28, 0.14, 0.03, 20);

    const progBase = buildMachinedDisc(0.36, 0.14, 0.03, 32);
    const progCap = buildMachinedCollar(0.18, 0.34, 0.08, 0.02, 32);
    const progGlass = new THREE.CylinderGeometry(0.23, 0.23, 0.48, 28, 1, true);
    const progCore = new THREE.CylinderGeometry(0.105, 0.105, 0.40, 20, 4);
    const progCollar = buildMachinedCollar(0.27, 0.39, 0.12, 0.022, 32);
    const progCollarTrim = buildMachinedCollar(0.26, 0.405, 0.025, 0.006, 32);
    const guideRod = new THREE.CylinderGeometry(0.018, 0.018, 0.62, 10);

    const muxBase = buildMachinedDisc(0.25, 0.12, 0.025, 28);
    const muxCap = buildMachinedCollar(0.12, 0.24, 0.065, 0.015, 28);
    const muxGlass = new THREE.CylinderGeometry(0.165, 0.165, 0.32, 24, 1, true);
    const muxCore = new THREE.CylinderGeometry(0.075, 0.075, 0.26, 16, 4);

    const portBase = buildMachinedDisc(0.28, 0.14, 0.03, 28);
    const portBezel = buildMachinedCollar(0.16, 0.27, 0.07, 0.015, 28);
    const portDome = new THREE.SphereGeometry(0.18, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.6);
    const portJewel = new THREE.SphereGeometry(0.095, 18, 14);

    const ferrule = buildMachinedCollar(0.044, 0.072, 0.075, 0.012, 14);
    const stanchion = new THREE.CylinderGeometry(0.022, 0.030, 0.44, 10);

    return {
      breadboardDeck,
      breadboardRim,
      breadboardInlay,
      breadboardSubFeet,
      progBase,
      progCap,
      progGlass,
      progCore,
      progCollar,
      progCollarTrim,
      guideRod,
      muxBase,
      muxCap,
      muxGlass,
      muxCore,
      portBase,
      portBezel,
      portDome,
      portJewel,
      ferrule,
      stanchion,
    };
  }, []);

  const ferruleInstRef = useRef<THREE.InstancedMesh | null>(null);
  const progCollarRefs = useRef<(THREE.Group | null)[]>([null, null, null, null]);

  useEffect(() => {
    const inst = ferruleInstRef.current;
    if (!inst) return;
    ferruleMatrices.forEach((m, i) => inst.setMatrixAt(i, m));
    inst.instanceMatrix.needsUpdate = true;
  }, [ferruleMatrices]);

  useEffect(() => {
    return () => {
      Object.values(pbrMats).forEach((m) => m.dispose());
      Object.values(signalMats).forEach((m) => m.dispose());
      Object.values(sharedGeos).forEach((g) => g.dispose());
      pipeGeos.forEach((pg) => {
        pg.glass.dispose();
        pg.core.dispose();
      });
    };
  }, [pbrMats, signalMats, sharedGeos, pipeGeos]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const st = useAquariusStore.getState();
    const targetWeight = st.systemState === 'program' ? 1.0 : 0.0;
    const rate = targetWeight > weightRef.current ? 10.0 : 22.0;
    weightRef.current += (targetWeight - weightRef.current) * (1 - Math.exp(-rate * dt));
    const w = weightRef.current;
    uWeight.value = w;
    uTime.value = st.timeSec;

    if (groupRef.current) {
      groupRef.current.visible = w > 0.004;
      groupRef.current.scale.setScalar(0.94 + 0.06 * w);
    }
    if (hemiLightRef.current) hemiLightRef.current.intensity = 0.65 * w;
    if (keyLightRef.current) keyLightRef.current.intensity = 2.8 * w;
    if (rimLightRef.current) rimLightRef.current.intensity = 1.9 * w;
    if (warmLightRef.current) warmLightRef.current.intensity = 1.35 * w;

    if (w <= 0.004) return;

    let tt: [Bit, Bit, Bit, Bit] = st.programBits;
    let a0: Bit = st.programA0;
    let a1: Bit = st.programA1;

    if (!st.programManual) {
      const progIdx =
        Math.floor((st.timeSec / 30.0) * U2_CANONICAL_PROGRAMS.length) %
        U2_CANONICAL_PROGRAMS.length;
      tt = [...U2_CANONICAL_PROGRAMS[progIdx]] as [Bit, Bit, Bit, Bit];
      const subIdx = Math.floor(((st.timeSec % 5.0) / 5.0) * 4) % 4;
      a0 = (subIdx & 1) as Bit;
      a1 = ((subIdx >> 1) & 1) as Bit;
    }

    const tr = traceU2A13(tt, a0, a1);
    sigUniforms.p0.value = tr.programBits[0];
    sigUniforms.p1.value = tr.programBits[1];
    sigUniforms.p2.value = tr.programBits[2];
    sigUniforms.p3.value = tr.programBits[3];
    sigUniforms.a0.value = a0;
    sigUniforms.a1.value = a1;
    sigUniforms.mL_not.value = tr.muxLeft.notS;
    sigUniforms.mL_g0.value = tr.muxLeft.g0;
    sigUniforms.mL_g1.value = tr.muxLeft.g1;
    sigUniforms.mL_out.value = tr.muxLeft.out;
    sigUniforms.mR_not.value = tr.muxRight.notS;
    sigUniforms.mR_g0.value = tr.muxRight.g0;
    sigUniforms.mR_g1.value = tr.muxRight.g1;
    sigUniforms.mR_out.value = tr.muxRight.out;
    sigUniforms.mRoot_not.value = tr.muxRoot.notS;
    sigUniforms.mRoot_g0.value = tr.muxRoot.g0;
    sigUniforms.mRoot_g1.value = tr.muxRoot.g1;
    sigUniforms.out.value = tr.output;

    // Physically glide each of the 4 copper/brass Kelvin magnetic bias collars on twin stainless rods
    for (let i = 0; i < 4; i++) {
      const collar = progCollarRefs.current[i];
      if (collar) {
        const tgtY = tr.programBits[i] === 1 ? 0.46 : 0.24;
        collar.position.y += (tgtY - collar.position.y) * (1 - Math.exp(-11.0 * dt));
      }
    }
  });

  const nodeSignalKey = (n: NodeSpec): SignalKey => {
    if (n.id === 'inA0') return 'a0';
    if (n.id === 'inA1') return 'a1';
    if (n.id === 'outPort' || n.id === 'mRoot_out') return 'out';
    return n.id as SignalKey;
  };

  return (
    <group ref={groupRef} position={[0, -0.45, 0]} visible={false}>
      {/* Dedicated crisp studio lights for the machined optical breadboard (scaled to 0 when inactive) */}
      <hemisphereLight ref={hemiLightRef} args={['#b8d2ee', '#0a0e14', 0]} />
      <directionalLight ref={keyLightRef} position={[5.5, 9.5, 6.0]} intensity={0} color="#fff6e8" />
      <directionalLight ref={rimLightRef} position={[-7.0, 4.5, -5.5]} intensity={0} color="#86baff" />
      <pointLight ref={warmLightRef} position={[0, 2.2, -1.8]} intensity={0} distance={10} decay={2} color="#ffaa55" />

      {/* Machined Dark-Anodized Titanium / Obsidian Circular Optical Breadboard Baseplate */}
      <group position={[0, -0.11, 0]}>
        <mesh geometry={sharedGeos.breadboardDeck} material={pbrMats.deckSurface} />
        <mesh geometry={sharedGeos.breadboardRim} material={pbrMats.titanium} />
        <mesh position={[0, 0.125, 0]} geometry={sharedGeos.breadboardInlay} material={pbrMats.stainless} />
        {[45, 135, 225, 315].map((deg) => {
          const rad = THREE.MathUtils.degToRad(deg);
          return (
            <mesh
              key={deg}
              position={[Math.cos(rad) * 4.05, -0.18, -Math.sin(rad) * 4.05]}
              geometry={sharedGeos.breadboardSubFeet}
              material={pbrMats.darkAnodized}
            />
          );
        })}
      </group>

      {/* Instanced Machined C360 Brass Bulkhead Ferrules on all pipe terminations */}
      <instancedMesh
        ref={ferruleInstRef}
        args={[sharedGeos.ferrule, pbrMats.brass, ferruleMatrices.length]}
      />

      {/* Precision Stainless Micro-Stanchions supporting the elevated selector bus tier */}
      {stanchionPositions.map((pos, idx) => (
        <mesh
          key={idx}
          position={pos}
          geometry={sharedGeos.stanchion}
          material={pbrMats.stainless}
        />
      ))}

      {/* Non-Crossing Sapphire Optical Light-Pipes & Laminar Fluidic Signal Cores */}
      {pipes.map((pipe, idx) => {
        const pg = pipeGeos[idx];
        const sigMat = signalMats[pipe.signalKey];
        return (
          <group key={idx}>
            <mesh geometry={pg.core} material={sigMat} renderOrder={2} />
            <mesh geometry={pg.glass} material={pbrMats.sapphireGlass} renderOrder={4} />
          </group>
        );
      })}

      {/* 16 Precision Machined Optical/Fluidic Junctions + 3 Manifold Ports */}
      {nodes.map((n) => {
        const isProg = n.kind === 'program';
        const isPort = n.kind === 'input' || n.kind === 'output';
        const sigMat = signalMats[nodeSignalKey(n)];

        return (
          <group
            key={n.id}
            position={n.pos}
            onClick={(ev) => {
              if (n.progIdx !== undefined) {
                ev.stopPropagation();
                toggleProgramBit(n.progIdx);
              } else if (n.inputIdx !== undefined) {
                ev.stopPropagation();
                toggleProgramInput(n.inputIdx);
              }
            }}
          >
            {isPort ? (
              <>
                <mesh position={[0, 0.07, 0]} geometry={sharedGeos.portBase} material={pbrMats.titanium} />
                <mesh position={[0, 0.16, 0]} geometry={sharedGeos.portBezel} material={pbrMats.brass} />
                <mesh position={[0, 0.19, 0]} geometry={sharedGeos.portJewel} material={sigMat} renderOrder={2} />
                <mesh position={[0, 0.17, 0]} geometry={sharedGeos.portDome} material={pbrMats.sapphireGlass} renderOrder={4} />
              </>
            ) : isProg ? (
              <>
                {/* Machined titanium base + brass bezel + clear sapphire chamber + twin stainless guide rods */}
                <mesh position={[0, 0.07, 0]} geometry={sharedGeos.progBase} material={pbrMats.titanium} />
                <mesh position={[0, 0.62, 0]} geometry={sharedGeos.progCap} material={pbrMats.brass} />
                <mesh position={[0, 0.36, 0]} geometry={sharedGeos.progCore} material={sigMat} renderOrder={2} />
                <mesh position={[0, 0.36, 0]} geometry={sharedGeos.progGlass} material={pbrMats.sapphireGlass} renderOrder={4} />
                {/* Twin vertical stainless steel actuator guide rods */}
                <mesh position={[-0.31, 0.36, 0]} geometry={sharedGeos.guideRod} material={pbrMats.stainless} />
                <mesh position={[0.31, 0.36, 0]} geometry={sharedGeos.guideRod} material={pbrMats.stainless} />
                {/* Physical sliding wound-copper & brass Kelvin magnetic bias collar (NOR low <-> NAND high) */}
                {n.progIdx !== undefined && (
                  <group
                    ref={(el) => {
                      progCollarRefs.current[n.progIdx!] = el;
                    }}
                    position={[0, 0.36, 0]}
                  >
                    <mesh geometry={sharedGeos.progCollar} material={pbrMats.copperCoil} />
                    <mesh position={[0, 0.068, 0]} geometry={sharedGeos.progCollarTrim} material={pbrMats.brass} />
                    <mesh position={[0, -0.068, 0]} geometry={sharedGeos.progCollarTrim} material={pbrMats.brass} />
                    <mesh rotation={[Math.PI / 2, 0, 0]} material={sigMat} renderOrder={3}>
                      <torusGeometry args={[0.405, 0.012, 8, 40]} />
                    </mesh>
                  </group>
                )}
              </>
            ) : (
              <>
                {/* Machined titanium & brass MUX junction housing with recessed sapphire optical chamber */}
                <mesh position={[0, 0.06, 0]} geometry={sharedGeos.muxBase} material={pbrMats.titanium} />
                <mesh position={[0, 0.42, 0]} geometry={sharedGeos.muxCap} material={pbrMats.brass} />
                <mesh position={[0, 0.24, 0]} geometry={sharedGeos.muxCore} material={sigMat} renderOrder={2} />
                <mesh position={[0, 0.24, 0]} geometry={sharedGeos.muxGlass} material={pbrMats.sapphireGlass} renderOrder={4} />
              </>
            )}
          </group>
        );
      })}
    </group>
  );
}
