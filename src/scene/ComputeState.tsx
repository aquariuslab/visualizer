import { useEffect, useMemo, useRef, type MutableRefObject } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  Fn,
  abs,
  attribute,
  cameraPosition,
  clamp,
  dot,
  float,
  max,
  mix,
  normalize,
  normalWorld,
  positionLocal,
  positionWorld,
  pow,
  reflect,
  sin,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import {
  FIB_MACHINE_SPEC,
  U3_CANONICAL_PROGRAMS,
  createFibonacciState,
  evaluateU3JunctionLevel,
  settleNetlistPhase,
  type NetlistState,
} from '../math/computeMachine';
import { aq8rBridge } from '../computer/aq8rBridge';
import type { Aq8rGpuKernel } from '../computer/aq8rGpuKernel';
import { Aq8rMachine3D } from './Aq8rMachine3D';
import { ExplodeSpring } from './ExplodeSystem';
import type { Bit } from '../math/junction';
import { useAquariusStore, TIER_CONFIGS, type QualityTier } from '../state/store';

/**
 * State 6 — Compute ("The computer within the computer"), ZERO text labels on the canvas:
 * Two live junction-level sub-modes built 100% from Theorem A10 Aquarius junctions:
 *   1. `fib` (The Machine): 200-junction 8-bit Fibonacci processor — Register A (64 NAND junctions),
 *      Register B (64 NAND junctions), and 8-bit Ripple-Carry Adder (72 A10(d) 4-NAND XOR + carry
 *      recovery junctions). Steps `(A, B) -> (B, (A+B) mod 256)` live on a two-phase clock (`Phi1, Phi2`).
 *      Numbers show purely as the glowing lit bits of the blown-glass register vessels themselves!
 *   2. `u3` (Programs in the Field): 36-junction fixed-wiring universal network `U_3` (8 clickable
 *      field-biased program junctions + 7 four-junction NAND multiplexers + 3 clickable inputs)
 *      where every single junction settles to exact `(a+b)dP/3` and detector readout `y = [P_j < theta]`.
 */
export function ComputeState({
  gpuKernel = null,
  tier = 'high',
  aq8rMachineRef,
}: {
  gpuKernel?: Aq8rGpuKernel | null;
  tier?: QualityTier;
  aq8rMachineRef?: MutableRefObject<Aq8rMachine3D | null>;
}) {
  const rootRef = useRef<THREE.Group>(null);
  const fibGroupRef = useRef<THREE.Group>(null);
  const u3GroupRef = useRef<THREE.Group>(null);
  const explodeSpringRef = useRef(new ExplodeSpring());

  const weightRef = useRef(0);
  const uWeight = useMemo(() => uniform(0.0), []);
  const uTime = useMemo(() => uniform(0.0), []);
  const uPhi1 = useMemo(() => uniform(0.0), []);
  const uPhi2 = useMemo(() => uniform(0.0), []);

  // Live 200-junction Fibonacci processor state (starts at F(0)=0, F(1)=1)
  const fibStateRef = useRef<NetlistState>(createFibonacciState(0, 1));
  const lastStepTokenRef = useRef(0);
  const lastResetTokenRef = useRef(0);
  const clockAccumRef = useRef(0);
  const subPhaseRef = useRef(0); // 0: Phi1 sample, 1: dead, 2: Phi2 latch, 3: ripple/hold

  const toggleU3Bit = useAquariusStore((s) => s.toggleU3ProgramBit);
  const toggleU3Input = useAquariusStore((s) => s.toggleU3Input);

  // Shared clear blown-glass material (single GGX highlight + neutral Fresnel rim)
  const glassMat = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    mat.colorNode = Fn(() => {
      const N = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const R = reflect(V.negate(), N);
      const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
      const oneMinusNdv = max(float(1.0).sub(ndv), float(1e-5));
      const fresnel = float(0.04219).add(float(0.95781).mul(pow(oneMinusNdv, float(4.8))));
      const lKey = normalize(vec3(0.42, 0.72, 0.55));
      const hKey = normalize(lKey.add(V));
      const noH = clamp(dot(N, hKey), float(0.0), float(1.0));
      const a2 = float(0.048 * 0.048);
      const d = a2.div(max(noH.mul(noH).mul(a2.sub(1.0)).add(1.0), float(1e-6)));
      const spec = d.mul(d).mul(clamp(dot(R, lKey), float(0.0), float(1.0))).mul(0.95);
      return vec3(1.0, 0.99, 0.98).mul(spec).add(vec3(0.76, 0.84, 0.92).mul(fresnel).mul(0.45));
    })();
    mat.opacityNode = Fn(() => {
      const N = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const ndv = clamp(abs(dot(N, V)), float(0.0), float(1.0));
      const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(3.4));
      return clamp(float(0.04).add(rim.mul(0.48)), float(0.03), float(0.78)).mul(uWeight);
    })();
    return mat;
  }, [uWeight]);

  // =========================================================================
  // SUB-MODE 0: EXPLORABLE 8-BLOCK 3D AQ-8R MACHINE (ZERO-COPY WEBGPU BUFFER)
  // =========================================================================
  const aq8rMachine = useMemo(() => new Aq8rMachine3D(gpuKernel, tier), [gpuKernel, tier]);

  useEffect(() => {
    if (aq8rMachineRef) {
      aq8rMachineRef.current = aq8rMachine;
    }
    return () => {
      if (aq8rMachineRef && aq8rMachineRef.current === aq8rMachine) {
        aq8rMachineRef.current = null;
      }
    };
  }, [aq8rMachine, aq8rMachineRef]);

  // =========================================================================
  // SUB-MODE A: 200-JUNCTION AQUARIUS FIBONACCI PROCESSOR (INSTANCED GPU)
  // =========================================================================
  const fibBundle = useMemo(() => {
    const spec = FIB_MACHINE_SPEC;
    const N = spec.junctionCount; // 200

    // Spatial coordinates (world XZ) for all 200 junctions:
    // 8 bit columns: bit 7 (MSB) on LEFT (-3.5) -> bit 0 (LSB) on RIGHT (+3.5) for natural binary reading!
    const colX = (bit: number) => (3.5 - bit) * 1.02;
    const positions = new Float32Array(N * 4); // (x, y, z, scale)

    // Register A (0..63): top bank z = -2.45 (slave Q hero vessel at z = -2.15, latch cluster behind at z = -2.70)
    for (let bit = 0; bit < 8; bit++) {
      const cx = colX(bit);
      const base = bit * 8;
      // Master 4-NAND latch (Sm, Rm, Qm, QmBar)
      positions.set([cx - 0.24, 0.14, -2.92, 0.42], (base + 0) * 4);
      positions.set([cx - 0.08, 0.14, -2.92, 0.42], (base + 1) * 4);
      positions.set([cx + 0.08, 0.16, -2.74, 0.48], (base + 2) * 4);
      positions.set([cx + 0.24, 0.14, -2.74, 0.42], (base + 3) * 4);
      // Slave 4-NAND latch (Ss, Rs, Q hero register bit!, QBar)
      positions.set([cx - 0.24, 0.14, -2.48, 0.42], (base + 4) * 4);
      positions.set([cx - 0.08, 0.14, -2.48, 0.42], (base + 5) * 4);
      positions.set([cx + 0.0, 0.28, -2.06, 1.08], (base + 6) * 4); // HERO Register A[bit] vessel!
      positions.set([cx + 0.26, 0.12, -2.48, 0.40], (base + 7) * 4);
    }

    // Register B (64..127): middle bank z = -0.65 (hero Register B[bit] vessel at z = -0.45)
    for (let bit = 0; bit < 8; bit++) {
      const cx = colX(bit);
      const base = 64 + bit * 8;
      positions.set([cx - 0.24, 0.12, -1.26, 0.42], (base + 0) * 4);
      positions.set([cx - 0.08, 0.12, -1.26, 0.42], (base + 1) * 4);
      positions.set([cx + 0.08, 0.14, -1.08, 0.48], (base + 2) * 4);
      positions.set([cx + 0.24, 0.12, -1.08, 0.42], (base + 3) * 4);
      positions.set([cx - 0.24, 0.12, -0.84, 0.42], (base + 4) * 4);
      positions.set([cx - 0.08, 0.12, -0.84, 0.42], (base + 5) * 4);
      positions.set([cx + 0.0, 0.26, -0.42, 1.08], (base + 6) * 4); // HERO Register B[bit] vessel!
      positions.set([cx + 0.26, 0.10, -0.84, 0.40], (base + 7) * 4);
    }

    // 8-bit Ripple-Carry Adder (128..199): lower bank z = +0.55 .. +2.55 (9 NAND junctions per bit)
    for (let bit = 0; bit < 8; bit++) {
      const cx = colX(bit);
      const base = 128 + bit * 9;
      // Half-Adder 1 (A10(d) 4-NAND XOR): g1, g2, g3, s1
      positions.set([cx, 0.08, 0.45, 0.48], (base + 0) * 4);
      positions.set([cx - 0.22, 0.08, 0.78, 0.44], (base + 1) * 4);
      positions.set([cx + 0.22, 0.08, 0.78, 0.44], (base + 2) * 4);
      positions.set([cx, 0.10, 1.12, 0.52], (base + 3) * 4);
      // Half-Adder 2 (4-NAND XOR with c_in): g5, g6, g7, sum
      positions.set([cx, 0.08, 1.48, 0.48], (base + 4) * 4);
      positions.set([cx - 0.22, 0.08, 1.82, 0.44], (base + 5) * 4);
      positions.set([cx + 0.22, 0.08, 1.82, 0.44], (base + 6) * 4);
      positions.set([cx, 0.20, 2.38, 0.84], (base + 7) * 4); // Adder Sum[bit] output vessel!
      // Carry recovery (1-NAND): cout positioned cleanly on the horizontal carry-ripple rail!
      positions.set([cx - 0.44, 0.12, 1.48, 0.56], (base + 8) * 4);
    }

    // 200x1 RGBAFloat DataTexture updated live from settled Theorem A10 junction state:
    // (outBit, pressurePj, isHeroBit, unused)
    const stateData = new Float32Array(N * 4);
    const stateTex = new THREE.DataTexture(stateData, N, 1, THREE.RGBAFormat, THREE.FloatType);
    stateTex.minFilter = THREE.NearestFilter;
    stateTex.magFilter = THREE.NearestFilter;
    stateTex.generateMipmaps = false;
    stateTex.needsUpdate = true;

    // Instanced blown-glass shells for all 200 junctions (1 draw call!)
    const baseShell = new THREE.CylinderGeometry(0.22, 0.22, 0.46, 20, 1);
    const shellGeo = new THREE.InstancedBufferGeometry();
    shellGeo.index = baseShell.index;
    shellGeo.setAttribute('position', baseShell.getAttribute('position'));
    shellGeo.setAttribute('normal', baseShell.getAttribute('normal'));
    shellGeo.setAttribute('uv', baseShell.getAttribute('uv'));
    shellGeo.instanceCount = N;
    shellGeo.setAttribute('aJPos', new THREE.InstancedBufferAttribute(positions, 4));

    const idxArr = new Float32Array(N);
    for (let i = 0; i < N; i++) idxArr[i] = i;
    shellGeo.setAttribute('aJIdx', new THREE.InstancedBufferAttribute(idxArr, 1));
    shellGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 10);

    // Instanced luminous inner fluid columns for all 200 junctions (1 draw call!)
    const baseCore = new THREE.CylinderGeometry(0.145, 0.145, 0.36, 16, 1);
    const coreGeo = new THREE.InstancedBufferGeometry();
    coreGeo.index = baseCore.index;
    coreGeo.setAttribute('position', baseCore.getAttribute('position'));
    coreGeo.setAttribute('uv', baseCore.getAttribute('uv'));
    coreGeo.instanceCount = N;
    coreGeo.setAttribute('aJPos', new THREE.InstancedBufferAttribute(positions, 4));
    coreGeo.setAttribute('aJIdx', new THREE.InstancedBufferAttribute(idxArr, 1));
    coreGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 10);

    const aJPos = attribute('aJPos', 'vec4');
    const aJIdx = attribute('aJIdx', 'float');
    const nf = float(N);

    const instGlassMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    instGlassMat.positionNode = Fn(() => {
      return positionLocal.mul(aJPos.w).add(aJPos.xyz);
    })();
    instGlassMat.colorNode = Fn(() => {
      const Nn = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const R = reflect(V.negate(), Nn);
      const ndv = clamp(abs(dot(Nn, V)), float(0.0), float(1.0));
      const oneMinusNdv = max(float(1.0).sub(ndv), float(1e-5));
      const fresnel = float(0.04219).add(float(0.95781).mul(pow(oneMinusNdv, float(4.2))));
      const lKey = normalize(vec3(0.42, 0.72, 0.55));
      const hKey = normalize(lKey.add(V));
      const noH = clamp(dot(Nn, hKey), float(0.0), float(1.0));
      const a2 = float(0.055 * 0.055);
      const d = a2.div(max(noH.mul(noH).mul(a2.sub(1.0)).add(1.0), float(1e-6)));
      const spec = d.mul(d).mul(clamp(dot(R, lKey), float(0.0), float(1.0))).mul(0.85);
      return vec3(1.0, 0.99, 0.98).mul(spec).add(vec3(0.76, 0.84, 0.92).mul(fresnel).mul(0.48));
    })();
    instGlassMat.opacityNode = Fn(() => {
      const Nn = normalize(normalWorld);
      const V = normalize(cameraPosition.sub(positionWorld));
      const ndv = clamp(abs(dot(Nn, V)), float(0.0), float(1.0));
      const rim = pow(max(float(1.0).sub(ndv), float(1e-5)), float(3.2));
      return clamp(float(0.04).add(rim.mul(0.48)), float(0.03), float(0.76)).mul(uWeight);
    })();

    const instCoreMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    instCoreMat.positionNode = Fn(() => {
      const st = texture(stateTex, vec2(aJIdx.add(0.5).div(nf), float(0.5)));
      const outBit = st.x;
      const pj = st.y;
      // Scale fluid height physically by settled Theorem A10 pressure P_j + output intensity
      const hScale = float(0.32).add(pj.mul(0.75)).add(outBit.mul(0.28));
      const pScaled = vec3(positionLocal.x, positionLocal.y.mul(hScale), positionLocal.z);
      return pScaled.mul(aJPos.w).add(aJPos.xyz);
    })();
    instCoreMat.colorNode = Fn(() => {
      const st = texture(stateTex, vec2(aJIdx.add(0.5).div(nf), float(0.5)));
      const outBit = st.x;
      const isHero = st.z;
      const cobalt = vec3(0.04, 0.26, 0.88).mul(mix(float(0.42), float(0.72), isHero));
      const amber = vec3(1.0, 0.44, 0.04).mul(mix(float(1.15), float(1.85), isHero));
      return mix(cobalt, amber, outBit).mul(uWeight);
    })();
    instCoreMat.opacityNode = float(1.0);

    // Key fluidic bus pipes connecting Reg A -> Adder, Reg B -> Reg A & Adder, Carry Ripple Chain, Sum -> Reg B
    interface PipeDef {
      from: [number, number, number];
      to: [number, number, number];
      sigIdx: number;
      radius: number;
    }
    const pipes: PipeDef[] = [];
    const posOf = (id: number): [number, number, number] => [
      positions[id * 4 + 0],
      positions[id * 4 + 1],
      positions[id * 4 + 2],
    ];

    for (let bit = 0; bit < 8; bit++) {
      const aQ = spec.regAQ[bit];
      const bQ = spec.regBQ[bit];
      const g1 = 128 + bit * 9 + 0;
      const s1 = 128 + bit * 9 + 3;
      const g5 = 128 + bit * 9 + 4;
      const sum = spec.adderSum[bit];
      const cout = spec.adderCarryOut[bit];

      // Reg B[bit] -> Reg A master latch (A <- B)
      pipes.push({ from: posOf(bQ), to: posOf(aQ), sigIdx: bQ, radius: 0.024 });
      // Reg B[bit] -> Adder g1
      pipes.push({ from: posOf(bQ), to: posOf(g1), sigIdx: bQ, radius: 0.024 });
      // Adder internal chain g1 -> s1 -> g5 -> sum
      pipes.push({ from: posOf(g1), to: posOf(s1), sigIdx: g1, radius: 0.018 });
      pipes.push({ from: posOf(s1), to: posOf(g5), sigIdx: s1, radius: 0.018 });
      pipes.push({ from: posOf(g5), to: posOf(sum), sigIdx: sum, radius: 0.022 });
      // Carry ripple chain bit i -> bit i+1 (horizontal amber carry wave!)
      if (bit < 7) {
        const nextG5 = 128 + (bit + 1) * 9 + 4;
        pipes.push({ from: posOf(cout), to: posOf(nextG5), sigIdx: cout, radius: 0.028 });
      }
      // Adder Sum[bit] -> carry/feedback rail back up toward Reg B
      const pSum = posOf(sum);
      const pBm = posOf(64 + bit * 8 + 0);
      pipes.push({ from: pSum, to: [pSum[0] + 0.36, 0.04, pSum[2]], sigIdx: sum, radius: 0.016 });
      pipes.push({
        from: [pSum[0] + 0.36, 0.04, pSum[2]],
        to: [pBm[0] + 0.36, 0.04, pBm[2]],
        sigIdx: sum,
        radius: 0.016,
      });
    }

    // Build instanced pipe geometry for all buses (1 draw call!)
    const basePipe = new THREE.CylinderGeometry(1.0, 1.0, 1.0, 8, 6, true);
    const pipeGeo = new THREE.InstancedBufferGeometry();
    pipeGeo.index = basePipe.index;
    pipeGeo.setAttribute('position', basePipe.getAttribute('position'));
    pipeGeo.setAttribute('uv', basePipe.getAttribute('uv'));
    pipeGeo.instanceCount = pipes.length;

    const pFrom = new Float32Array(pipes.length * 4); // (x, y, z, radius)
    const pTo = new Float32Array(pipes.length * 4);   // (x, y, z, sigIdx)
    for (let i = 0; i < pipes.length; i++) {
      const pf = pipes[i];
      pFrom.set([pf.from[0], pf.from[1], pf.from[2], pf.radius], i * 4);
      pTo.set([pf.to[0], pf.to[1], pf.to[2], pf.sigIdx], i * 4);
    }
    pipeGeo.setAttribute('aPFrom', new THREE.InstancedBufferAttribute(pFrom, 4));
    pipeGeo.setAttribute('aPTo', new THREE.InstancedBufferAttribute(pTo, 4));
    pipeGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 10);

    const aPFrom = attribute('aPFrom', 'vec4');
    const aPTo = attribute('aPTo', 'vec4');

    const pipeMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
      side: THREE.DoubleSide,
    });
    pipeMat.positionNode = Fn(() => {
      const fPos = aPFrom.xyz;
      const tPos = aPTo.xyz;
      const rad = aPFrom.w;
      const diff = tPos.sub(fPos);
      const len = max(diff.length(), float(1e-4));
      const upDir = diff.div(len);
      // Robust orthonormal frame around segment axis
      const refAxis = vec3(0.0, 1.0, 0.0);
      const altAxis = vec3(1.0, 0.0, 0.0);
      const useAlt = abs(dot(upDir, refAxis)).greaterThan(0.95);
      const pick = mix(refAxis, altAxis, useAlt.toFloat());
      const sideX = normalize(
        vec3(
          upDir.y.mul(pick.z).sub(upDir.z.mul(pick.y)),
          upDir.z.mul(pick.x).sub(upDir.x.mul(pick.z)),
          upDir.x.mul(pick.y).sub(upDir.y.mul(pick.x))
        )
      );
      const sideZ = normalize(
        vec3(
          upDir.y.mul(sideX.z).sub(upDir.z.mul(sideX.y)),
          upDir.z.mul(sideX.x).sub(upDir.x.mul(sideX.z)),
          upDir.x.mul(sideX.y).sub(upDir.y.mul(sideX.x))
        )
      );
      const mid = fPos.add(tPos).mul(0.5);
      return mid
        .add(sideX.mul(positionLocal.x.mul(rad)))
        .add(upDir.mul(positionLocal.y.mul(len)))
        .add(sideZ.mul(positionLocal.z.mul(rad)));
    })();
    pipeMat.colorNode = Fn(() => {
      const sigIdx = aPTo.w;
      const st = texture(stateTex, vec2(sigIdx.add(0.5).div(nf), float(0.5)));
      const outBit = st.x;
      const v = uv().y;
      const pulse = float(0.62).add(float(0.38).mul(sin(v.mul(14.0).sub(uTime.mul(4.5)))));
      const cobalt = vec3(0.04, 0.24, 0.82).mul(0.45);
      const amber = vec3(1.0, 0.42, 0.04).mul(1.15);
      return mix(cobalt, amber, outBit).mul(pulse).mul(uWeight);
    })();
    pipeMat.opacityNode = float(1.0);

    // Clock pulse rail materials (Phi1 = Master sample, Phi2 = Slave latch)
    const makeClockMat = (uClk: typeof uPhi1, rgb: [number, number, number]) => {
      const m = new MeshBasicNodeMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        toneMapped: false,
      });
      m.colorNode = Fn(() => {
        const lvl = float(0.18).add(uClk.mul(1.45));
        return vec3(rgb[0], rgb[1], rgb[2]).mul(lvl).mul(uWeight);
      })();
      m.opacityNode = float(1.0);
      return m;
    };
    const phi1Mat = makeClockMat(uPhi1, [1.0, 0.68, 0.22]);
    const phi2Mat = makeClockMat(uPhi2, [0.46, 0.84, 1.0]);

    return {
      N,
      stateData,
      stateTex,
      shellGeo,
      coreGeo,
      pipeGeo,
      instGlassMat,
      instCoreMat,
      pipeMat,
      phi1Mat,
      phi2Mat,
      pipeCount: pipes.length,
    };
  }, [uWeight, uTime, uPhi1, uPhi2]);

  // =========================================================================
  // SUB-MODE B: 36-JUNCTION UNIVERSAL NETWORK U_3 (PROGRAMS IN THE FIELD)
  // =========================================================================
  const u3Bundle = useMemo(() => {
    // 36 junctions: 0..7 = program junctions P0..P7, 8..23 = Layer 1 (4 MUXes), 24..31 = Layer 2 (2 MUXes), 32..35 = Root MUX
    const nodePos: [number, number, number][] = [];
    // Row 0: 8 field-biased program junctions P0..P7 across top (z = -2.8)
    for (let i = 0; i < 8; i++) {
      nodePos.push([(i - 3.5) * 1.12, 0.34, -2.75]);
    }
    // Helper to lay out each 4-junction NAND MUX (notS, g0, g1, out) cleanly in a diamond
    const pushMux4 = (cx: number, cy: number, cz: number, sx: number) => {
      nodePos.push([cx, cy + 0.04, cz - 0.32]);          // notS
      nodePos.push([cx - sx, cy, cz + 0.05]);            // g0
      nodePos.push([cx + sx, cy, cz + 0.05]);            // g1
      nodePos.push([cx, cy - 0.04, cz + 0.44]);          // out
    };
    // Layer 1: 4 MUXes (select a0) at z = -1.25
    const l1X = [-3.36, -1.12, 1.12, 3.36];
    for (const cx of l1X) pushMux4(cx, 0.22, -1.25, 0.38);
    // Layer 2: 2 MUXes (select a1) at z = +0.40
    const l2X = [-2.24, 2.24];
    for (const cx of l2X) pushMux4(cx, 0.12, 0.40, 0.54);
    // Layer 3: Root MUX (select a2) at z = +1.95
    pushMux4(0.0, 0.04, 1.95, 0.72);

    const inputPos: [number, number, number][] = [
      [-4.65, 0.22, -1.25], // a0
      [-4.65, 0.12, 0.40],  // a1
      [-4.65, 0.04, 1.95],  // a2
    ];
    const outPos: [number, number, number] = [0.0, 0.0, 3.05];

    // 40 signal slots: 0..35 = 36 junctions, 36=a0, 37=a1, 38=a2, 39=out
    const u3StateData = new Float32Array(40 * 4);
    const u3StateTex = new THREE.DataTexture(u3StateData, 40, 1, THREE.RGBAFormat, THREE.FloatType);
    u3StateTex.minFilter = THREE.NearestFilter;
    u3StateTex.magFilter = THREE.NearestFilter;
    u3StateTex.generateMipmaps = false;
    u3StateTex.needsUpdate = true;

    // Edges between all 36 junctions + 3 input buses + output port
    const edges: { from: [number, number, number]; to: [number, number, number]; sigIdx: number }[] = [];
    // Program junctions -> Layer 1 MUXes
    for (let m = 0; m < 4; m++) {
      const mBase = 8 + m * 4;
      edges.push({ from: nodePos[m * 2], to: nodePos[mBase + 1], sigIdx: m * 2 });
      edges.push({ from: nodePos[m * 2 + 1], to: nodePos[mBase + 2], sigIdx: m * 2 + 1 });
      edges.push({ from: nodePos[mBase + 0], to: nodePos[mBase + 1], sigIdx: mBase + 0 });
      edges.push({ from: nodePos[mBase + 1], to: nodePos[mBase + 3], sigIdx: mBase + 1 });
      edges.push({ from: nodePos[mBase + 2], to: nodePos[mBase + 3], sigIdx: mBase + 2 });
    }
    // Selector a0 bus across Layer 1
    edges.push({ from: inputPos[0], to: nodePos[8], sigIdx: 36 });
    edges.push({ from: nodePos[8], to: nodePos[12], sigIdx: 36 });
    edges.push({ from: nodePos[12], to: nodePos[16], sigIdx: 36 });
    edges.push({ from: nodePos[16], to: nodePos[20], sigIdx: 36 });
    // Layer 1 outputs -> Layer 2 MUXes
    for (let m = 0; m < 2; m++) {
      const l1Out0 = 8 + (m * 2) * 4 + 3;
      const l1Out1 = 8 + (m * 2 + 1) * 4 + 3;
      const mBase = 24 + m * 4;
      edges.push({ from: nodePos[l1Out0], to: nodePos[mBase + 1], sigIdx: l1Out0 });
      edges.push({ from: nodePos[l1Out1], to: nodePos[mBase + 2], sigIdx: l1Out1 });
      edges.push({ from: nodePos[mBase + 0], to: nodePos[mBase + 1], sigIdx: mBase + 0 });
      edges.push({ from: nodePos[mBase + 1], to: nodePos[mBase + 3], sigIdx: mBase + 1 });
      edges.push({ from: nodePos[mBase + 2], to: nodePos[mBase + 3], sigIdx: mBase + 2 });
    }
    // Selector a1 bus across Layer 2
    edges.push({ from: inputPos[1], to: nodePos[24], sigIdx: 37 });
    edges.push({ from: nodePos[24], to: nodePos[28], sigIdx: 37 });
    // Layer 2 outputs -> Root MUX (32..35)
    edges.push({ from: nodePos[27], to: nodePos[33], sigIdx: 27 });
    edges.push({ from: nodePos[31], to: nodePos[34], sigIdx: 31 });
    edges.push({ from: inputPos[2], to: nodePos[32], sigIdx: 38 });
    edges.push({ from: nodePos[32], to: nodePos[33], sigIdx: 32 });
    edges.push({ from: nodePos[33], to: nodePos[35], sigIdx: 33 });
    edges.push({ from: nodePos[34], to: nodePos[35], sigIdx: 34 });
    edges.push({ from: nodePos[35], to: outPos, sigIdx: 35 });

    // Signal-indexed glowing material helper for U_3 junctions & pipes
    const makeU3SigMat = (slotIdx: number) => {
      const m = new MeshBasicNodeMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        toneMapped: false,
        side: THREE.DoubleSide,
      });
      const uSlot = float((slotIdx + 0.5) / 40.0);
      m.colorNode = Fn(() => {
        const st = texture(u3StateTex, vec2(uSlot, float(0.5)));
        const outBit = st.x;
        const v = uv().y;
        const pulse = float(0.65).add(float(0.35).mul(sin(v.mul(12.0).sub(uTime.mul(4.2)))));
        const cobalt = vec3(0.04, 0.28, 0.90).mul(0.65);
        const amber = vec3(1.0, 0.44, 0.04).mul(1.42);
        return mix(cobalt, amber, outBit).mul(pulse).mul(uWeight);
      })();
      m.opacityNode = float(1.0);
      return m;
    };

    const slotMats = Array.from({ length: 40 }, (_, i) => makeU3SigMat(i));

    return { nodePos, inputPos, outPos, edges, u3StateData, u3StateTex, slotMats };
  }, [uWeight, uTime]);

  const u3RingRefs = useRef<(THREE.Mesh | null)[]>(Array(8).fill(null));

  useEffect(() => {
    return () => {
      aq8rMachine.dispose();
    };
  }, [aq8rMachine]);

  useEffect(() => {
    return () => {
      glassMat.dispose();
      fibBundle.shellGeo.dispose();
      fibBundle.coreGeo.dispose();
      fibBundle.pipeGeo.dispose();
      fibBundle.instGlassMat.dispose();
      fibBundle.instCoreMat.dispose();
      fibBundle.pipeMat.dispose();
      fibBundle.phi1Mat.dispose();
      fibBundle.phi2Mat.dispose();
      fibBundle.stateTex.dispose();
      u3Bundle.u3StateTex.dispose();
      u3Bundle.slotMats.forEach((m) => m.dispose());
    };
  }, [glassMat, fibBundle, u3Bundle]);

  // Sync settled 200-junction state into GPU DataTexture
  const uploadFibTexture = () => {
    const st = fibStateRef.current;
    const spec = FIB_MACHINE_SPEC;
    const d = fibBundle.stateData;
    for (let j = 0; j < spec.junctionCount; j++) {
      const isHero =
        (j < 64 && j % 8 === 6) ||
        (j >= 64 && j < 128 && (j - 64) % 8 === 6) ||
        (j >= 128 && (j - 128) % 9 === 7);
      d[j * 4 + 0] = st.outputs[j];
      d[j * 4 + 1] = st.pressures[j];
      d[j * 4 + 2] = isHero ? 1.0 : 0.0;
      d[j * 4 + 3] = 0.0;
    }
    fibBundle.stateTex.needsUpdate = true;
  };

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.05);
    const animTime = state.clock.elapsedTime;
    const st = useAquariusStore.getState();
    const targetWeight = st.systemState === 'compute' ? 1.0 : 0.0;
    const rate = targetWeight > weightRef.current ? 10.0 : 22.0;
    weightRef.current += (targetWeight - weightRef.current) * (1 - Math.exp(-rate * dt));
    const w = weightRef.current;
    uWeight.value = w;
    uTime.value = st.timeSec;

    if (rootRef.current) {
      rootRef.current.visible = w > 0.004;
      rootRef.current.scale.setScalar(0.93 + 0.07 * w);
    }
    if (w <= 0.004) return;

    const isAq8r = st.computeSubMode === 'aq8r';
    const isFib = st.computeSubMode === 'fib';
    const expVal = explodeSpringRef.current.step(st.explode, dt);
    if (fibGroupRef.current) fibGroupRef.current.visible = isFib;
    if (u3GroupRef.current) u3GroupRef.current.visible = !isAq8r && !isFib;

    if (st.watchdogPaused || !st.canvasVisible || (typeof document !== 'undefined' && document.hidden)) {
      return;
    }

    if (isAq8r) {
      if (gpuKernel && !gpuKernel.isDeviceLost()) {
        // Run the full 180,737-junction AQ-8R netlist directly on WebGPU, capped by tier & 8 ms GPU budget!
        const burst = aq8rBridge.isBurstActive();
        if ((st.playing || burst) && !gpuKernel.isDispatchInFlight()) {
          const cfg = TIER_CONFIGS[st.tier];
          let cyclesThisFrame = burst ? cfg.aq8rBurstCyclesPerFrame : cfg.aq8rCyclesPerFrame;
          // Back off dynamically if the last GPU dispatch exceeded the 8 ms frame budget
          const lastMs = gpuKernel.getLastDispatchMs();
          if (lastMs > 8) {
            cyclesThisFrame = Math.max(1, Math.floor(cyclesThisFrame * (8 / lastMs)));
          }
          const maxByCap = Math.max(1, Math.floor(cfg.aq8rMaxJunctionEvalsPerFrame / gpuKernel.net.totalJunctions));
          cyclesThisFrame = Math.min(cyclesThisFrame, maxByCap);
          gpuKernel.stepInteractive(cyclesThisFrame);
        }
        aq8rMachine.updateFromGpu(w, expVal, animTime, gpuKernel.getTelemetry());
      } else {
        // WebGL2 fallback: CPU Web Worker reference + DataTexture
        aq8rBridge.ensureStarted();
        aq8rBridge.setPaused(!st.playing && !aq8rBridge.isBurstActive());
        aq8rMachine.update(w, expVal, animTime, aq8rBridge.getTelemetry());
      }
      return;
    } else if (gpuKernel && !gpuKernel.isDeviceLost()) {
      aq8rMachine.updateFromGpu(0, expVal, animTime, gpuKernel.getTelemetry());
    } else {
      aq8rBridge.setPaused(true);
      aq8rMachine.update(0, expVal, animTime, aq8rBridge.getTelemetry());
    }

    if (isFib) {
      // Handle explicit Reset or Single-Step tokens from store/debug
      if (st.computeResetToken !== lastResetTokenRef.current) {
        lastResetTokenRef.current = st.computeResetToken;
        fibStateRef.current = createFibonacciState(0, 1);
        clockAccumRef.current = 0;
        subPhaseRef.current = 0;
        uPhi1.value = 0;
        uPhi2.value = 0;
        uploadFibTexture();
      }
      if (st.computeStepToken !== lastStepTokenRef.current) {
        const diff = st.computeStepToken - lastStepTokenRef.current;
        lastStepTokenRef.current = st.computeStepToken;
        const stepsToRun = Math.min(Math.max(1, diff), 256);
        for (let k = 0; k < stepsToRun; k++) {
          settleNetlistPhase(FIB_MACHINE_SPEC, fibStateRef.current, 1, 0, 24);
          settleNetlistPhase(FIB_MACHINE_SPEC, fibStateRef.current, 0, 0, 6);
          settleNetlistPhase(FIB_MACHINE_SPEC, fibStateRef.current, 0, 1, 24);
          settleNetlistPhase(FIB_MACHINE_SPEC, fibStateRef.current, 0, 0, 24);
        }
        uPhi1.value = 0;
        uPhi2.value = 1;
        uploadFibTexture();
      } else if (st.playing) {
        // Live two-phase clock running continuously (~1.2s per full Fibonacci tick: 0.3s per phase!)
        clockAccumRef.current += dt;
        const phaseDur = 0.30;
        if (clockAccumRef.current >= phaseDur) {
          clockAccumRef.current -= phaseDur;
          const ph = subPhaseRef.current;
          if (ph === 0) {
            settleNetlistPhase(FIB_MACHINE_SPEC, fibStateRef.current, 1, 0, 24);
            uPhi1.value = 1;
            uPhi2.value = 0;
          } else if (ph === 1) {
            settleNetlistPhase(FIB_MACHINE_SPEC, fibStateRef.current, 0, 0, 6);
            uPhi1.value = 0;
            uPhi2.value = 0;
          } else if (ph === 2) {
            settleNetlistPhase(FIB_MACHINE_SPEC, fibStateRef.current, 0, 1, 24);
            uPhi1.value = 0;
            uPhi2.value = 1;
          } else {
            settleNetlistPhase(FIB_MACHINE_SPEC, fibStateRef.current, 0, 0, 24);
            uPhi1.value = 0;
            uPhi2.value = 0;
          }
          subPhaseRef.current = (ph + 1) % 4;
          uploadFibTexture();
        }
      } else {
        // Ensure texture reflects current settled state even when paused
        uploadFibTexture();
      }
    } else {
      // Sub-mode B: Live 36-junction U_3 evaluation (Theorems A10 & A13)
      let tt: readonly Bit[] = st.u3ProgramBits;
      let a0: Bit = st.u3Inputs[0];
      let a1: Bit = st.u3Inputs[1];
      let a2: Bit = st.u3Inputs[2];

      if (!st.u3Manual) {
        const pIdx =
          Math.floor((st.timeSec / 30.0) * U3_CANONICAL_PROGRAMS.length) %
          U3_CANONICAL_PROGRAMS.length;
        tt = U3_CANONICAL_PROGRAMS[pIdx].truthTable;
        const sub = Math.floor(((st.timeSec % 5.0) / 5.0) * 8) % 8;
        a0 = (sub & 1) as Bit;
        a1 = ((sub >> 1) & 1) as Bit;
        a2 = ((sub >> 2) & 1) as Bit;
      }

      const ev = evaluateU3JunctionLevel(tt, a0, a1, a2);
      const d = u3Bundle.u3StateData;
      for (let j = 0; j < 36; j++) {
        d[j * 4 + 0] = ev.junctions[j].out;
        d[j * 4 + 1] = ev.junctions[j].pressure;
      }
      d[36 * 4 + 0] = a0;
      d[37 * 4 + 0] = a1;
      d[38 * 4 + 0] = a2;
      d[39 * 4 + 0] = ev.output;
      u3Bundle.u3StateTex.needsUpdate = true;

      for (let i = 0; i < 8; i++) {
        const ring = u3RingRefs.current[i];
        if (ring) {
          const tgtY = tt[i] === 1 ? 0.14 : -0.14;
          ring.position.y += (tgtY - ring.position.y) * (1 - Math.exp(-10.0 * dt));
        }
      }
    }
  });

  return (
    <group ref={rootRef} position={[0, 0.0, 0]} visible={false}>
      {/* Sub-mode 0: Explorable 8-Block 3D AQ-8R Computer (4,679 live instanced junctions) */}
      <primitive object={aq8rMachine.group} />

      {/* Sub-mode A: 200-Junction Aquarius Fibonacci Processor */}
      <group ref={fibGroupRef}>
        <instancedMesh
          args={[fibBundle.shellGeo, fibBundle.instGlassMat, fibBundle.N]}
          frustumCulled={false}
          renderOrder={4}
        />
        <instancedMesh
          args={[fibBundle.coreGeo, fibBundle.instCoreMat, fibBundle.N]}
          frustumCulled={false}
          renderOrder={2}
        />
        <instancedMesh
          args={[fibBundle.pipeGeo, fibBundle.pipeMat, fibBundle.pipeCount]}
          frustumCulled={false}
          renderOrder={2}
        />
        {/* Two-phase non-overlapping clock rails flanking Register A & B master/slave banks */}
        <mesh position={[0, 0.04, -2.84]} rotation={[0, 0, Math.PI / 2]} material={fibBundle.phi1Mat} renderOrder={3}>
          <cylinderGeometry args={[0.014, 0.014, 7.9, 10, 1]} />
        </mesh>
        <mesh position={[0, 0.04, -1.18]} rotation={[0, 0, Math.PI / 2]} material={fibBundle.phi1Mat} renderOrder={3}>
          <cylinderGeometry args={[0.014, 0.014, 7.9, 10, 1]} />
        </mesh>
        <mesh position={[0, 0.04, -2.44]} rotation={[0, 0, Math.PI / 2]} material={fibBundle.phi2Mat} renderOrder={3}>
          <cylinderGeometry args={[0.014, 0.014, 7.9, 10, 1]} />
        </mesh>
        <mesh position={[0, 0.04, -0.80]} rotation={[0, 0, Math.PI / 2]} material={fibBundle.phi2Mat} renderOrder={3}>
          <cylinderGeometry args={[0.014, 0.014, 7.9, 10, 1]} />
        </mesh>
      </group>

      {/* Sub-mode B: 36-Junction Field-Programmable U_3 Network (Theorems A10 & A13) */}
      <group ref={u3GroupRef} visible={false}>
        {u3Bundle.edges.map((e, idx) => {
          const p0 = new THREE.Vector3(...e.from);
          const p1 = new THREE.Vector3(...e.to);
          const mid = p0.clone().add(p1).multiplyScalar(0.5);
          const dir = p1.clone().sub(p0);
          const len = dir.length();
          const quat = new THREE.Quaternion().setFromUnitVectors(
            new THREE.Vector3(0, 1, 0),
            dir.clone().normalize()
          );
          return (
            <group key={idx} position={mid} quaternion={quat}>
              <mesh material={glassMat} renderOrder={4}>
                <cylinderGeometry args={[0.044, 0.044, len, 10, 1, true]} />
              </mesh>
              <mesh material={u3Bundle.slotMats[e.sigIdx]} renderOrder={2}>
                <cylinderGeometry args={[0.022, 0.022, len, 8, 8, true]} />
              </mesh>
            </group>
          );
        })}

        {/* 36 optical glass junctions (8 clickable program junctions + 28 MUX junctions) */}
        {u3Bundle.nodePos.map((pos, idx) => {
          const isProg = idx < 8;
          const r = isProg ? 0.25 : 0.16;
          const h = isProg ? 0.54 : 0.34;
          const sigMat = u3Bundle.slotMats[idx];
          return (
            <group
              key={idx}
              position={pos}
              onClick={(ev) => {
                if (!isProg) return;
                ev.stopPropagation();
                toggleU3Bit(idx);
              }}
            >
              <mesh material={glassMat} renderOrder={4}>
                <cylinderGeometry args={[r, r, h, 22, 1, true]} />
              </mesh>
              <mesh position={[0, h * 0.5, 0]} material={glassMat} renderOrder={4}>
                <sphereGeometry args={[r, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2]} />
              </mesh>
              <mesh position={[0, -h * 0.5, 0]} material={glassMat} renderOrder={4}>
                <sphereGeometry args={[r, 20, 10, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2]} />
              </mesh>
              <mesh material={sigMat} renderOrder={2}>
                <cylinderGeometry args={[r * 0.62, r * 0.62, h * 0.72, 16, 4]} />
              </mesh>
              {isProg && (
                <mesh
                  ref={(el) => {
                    u3RingRefs.current[idx] = el;
                  }}
                  rotation={[Math.PI / 2, 0, 0]}
                  material={sigMat}
                  renderOrder={3}
                >
                  <torusGeometry args={[r * 1.32, 0.017, 10, 40]} />
                </mesh>
              )}
            </group>
          );
        })}

        {/* 3 clickable input orbs (a0, a1, a2) + final restored output orb */}
        {u3Bundle.inputPos.map((pos, idx) => (
          <group
            key={`in-${idx}`}
            position={pos}
            onClick={(ev) => {
              ev.stopPropagation();
              toggleU3Input(idx as 0 | 1 | 2);
            }}
          >
            <mesh material={glassMat} renderOrder={4}>
              <sphereGeometry args={[0.22, 22, 16]} />
            </mesh>
            <mesh material={u3Bundle.slotMats[36 + idx]} renderOrder={2}>
              <sphereGeometry args={[0.125, 16, 12]} />
            </mesh>
          </group>
        ))}

        <group position={u3Bundle.outPos}>
          <mesh material={glassMat} renderOrder={4}>
            <sphereGeometry args={[0.26, 24, 18]} />
          </mesh>
          <mesh material={u3Bundle.slotMats[39]} renderOrder={2}>
            <sphereGeometry args={[0.15, 18, 14]} />
          </mesh>
        </group>
      </group>
    </group>
  );
}
