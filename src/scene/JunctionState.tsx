import { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  Fn,
  If,
  Discard,
  clamp,
  dot,
  float,
  mix,
  positionWorld,
  sin,
  smoothstep,
  uniform,
  uv,
  vec3,
} from 'three/tsl';
import {
  DELTA_P,
  THETA_NAND_OPTIMAL,
  THETA_NOR_OPTIMAL,
  type Bit,
  junctionPressureA10,
  junctionReadoutA10,
} from '../math/junction';
import { useAquariusStore } from '../state/store';
import { studioGlassHighlightsNode, type SectionUniforms } from './Materials';

/**
 * State 4 — The Junction (Theorem A10 of `aquarius/paper.tex`), ZERO text labels:
 * - Strictly THREE equal-conductance water branches meet at exact 120 deg (`triodos`) symmetry:
 *     Arm A (front-left, +150 deg, clickable)  : P_0 + a * dP
 *     Arm B (front-right, +30 deg, clickable)  : P_0 + b * dP
 *     Reference arm (rear, -90 deg)            : P_0
 * - Central clear blown-glass chamber settles physically to the exact carry-trit plateau:
 *     P_j - P_0 = ((a + b) / 3) dP in { 0, dP/3, 2 dP/3 }.
 * - Subtle optical window bands mark the NOR window (0, dP/3] and NAND window (dP/3, 2 dP/3];
 *   the glowing diamagnetic Kelvin bias ring theta = P_c - Delta P_B slides smoothly across both.
 * - Distinct from the three waters, a fine vertical capillary detector probe rises from the chamber
 *   apex to a hairline optical comparator line & readout jewel emitting y = [ P_j - P_0 < theta ].
 */
export function JunctionState({ section }: { section: SectionUniforms }) {
  const groupRef = useRef<THREE.Group>(null);
  const weightRef = useRef(0);
  const colHeightRef = useRef(1 / 3);
  const biasHeightRef = useRef(THETA_NAND_OPTIMAL);

  const uWeight = useMemo(() => uniform(0.0), []);
  const uTime = useMemo(() => uniform(0.0), []);
  const uA = useMemo(() => uniform(1.0), []);
  const uB = useMemo(() => uniform(0.0), []);
  const uOut = useMemo(() => uniform(1.0), []);
  const uPjNorm = useMemo(() => uniform(1 / 3), []);
  const uTheta = useMemo(() => uniform(THETA_NAND_OPTIMAL), []);

  const columnMeshRef = useRef<THREE.Mesh>(null);
  const meniscusRingRef = useRef<THREE.Mesh>(null);
  const biasRingGroupRef = useRef<THREE.Group>(null);

  const toggleA = useAquariusStore((s) => s.toggleJunctionA);
  const toggleB = useAquariusStore((s) => s.toggleJunctionB);

  const CHAMBER_H = 1.68;
  const CHAMBER_R = 0.56;
  const ARM_LEN = 2.25;

  // Clear blown-glass material matching the twelve vessels' additive curved studio softbox reflections
  const glassMat = useMemo(() => {
    const hlFn = studioGlassHighlightsNode();
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
    });
    mat.colorNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(d.greaterThan(0.0), () => {
          Discard();
        });
      });
      const hl = hlFn();
      return hl.xyz.mul(0.82).mul(uWeight);
    })();
    mat.opacityNode = float(1.0);
    return mat;
  }, [section, uWeight]);

  // Luminous water branch shader (amber for bit=1, deep sapphire for bit=0, flowing into the triodos node)
  const makeWaterBranchMat = (uBit: typeof uA) => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
      side: THREE.DoubleSide,
    });
    mat.colorNode = Fn(() => {
      const v = uv().y; // 0..1 along branch toward central node
      const pulse = float(0.62).add(float(0.38).mul(sin(v.mul(16.0).sub(uTime.mul(3.6)))));
      const cobalt = vec3(0.04, 0.24, 0.82).mul(0.78);
      const amber = vec3(1.0, 0.36, 0.035).mul(1.25);
      const col = mix(cobalt, amber, uBit);
      const endSoft = smoothstep(float(0.0), float(0.07), v).mul(
        smoothstep(float(0.0), float(0.07), float(1.0).sub(v))
      );
      return col.mul(pulse).mul(endSoft).mul(uWeight);
    })();
    mat.opacityNode = float(1.0);
    return mat;
  };

  const armAMat = useMemo(() => makeWaterBranchMat(uA), [uA, uTime, uWeight]);
  const armBMat = useMemo(() => makeWaterBranchMat(uB), [uB, uTime, uWeight]);
  const armRefMat = useMemo(() => {
    const uZero = uniform(0.0);
    return makeWaterBranchMat(uZero);
  }, [uTime, uWeight]);

  // Distinct thin optical/capillary detector line & readout jewel (clearly a sensor signal, NOT a water branch!)
  const detectorLineMat = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    mat.colorNode = Fn(() => {
      const v = uv().y;
      const pulse = float(0.72).add(float(0.28).mul(sin(v.mul(22.0).sub(uTime.mul(7.0)))));
      const lowCol = vec3(0.18, 0.50, 0.96).mul(1.05);
      const highCol = vec3(1.0, 0.72, 0.24).mul(1.95);
      return mix(lowCol, highCol, uOut).mul(pulse).mul(uWeight);
    })();
    mat.opacityNode = float(1.0);
    return mat;
  }, [uOut, uTime, uWeight]);

  // Central carry-trit luminous water column settling at {0, dP/3, 2 dP/3}
  const columnMat = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    mat.colorNode = Fn(() => {
      const v = uv().y;
      const tritNorm = clamp(uPjNorm.mul(1.5), float(0.0), float(1.0)); // 0, 0.5, 1.0 for t=0,1,2
      const cobalt = vec3(0.05, 0.28, 0.88);
      const gold = vec3(1.0, 0.54, 0.12);
      const amber = vec3(1.0, 0.30, 0.03);
      const cLow = mix(cobalt, gold, clamp(tritNorm.mul(2.0), float(0.0), float(1.0)));
      const col = mix(cLow, amber, clamp(tritNorm.sub(0.5).mul(2.0), float(0.0), float(1.0)));
      const crest = float(0.58).add(smoothstep(float(0.84), float(1.0), v).mul(0.88));
      return col.mul(crest).mul(uWeight).mul(0.88);
    })();
    mat.opacityNode = float(1.0);
    return mat;
  }, [uPjNorm, uWeight]);

  // Crisp luminous meniscus ring sitting exactly on the settled node pressure P_j - P_0
  const meniscusMat = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    mat.colorNode = Fn(() => {
      const tritNorm = clamp(uPjNorm.mul(1.5), float(0.0), float(1.0));
      const cobalt = vec3(0.32, 0.68, 1.0).mul(1.45);
      const amber = vec3(1.0, 0.72, 0.28).mul(1.75);
      return mix(cobalt, amber, tritNorm).mul(uWeight);
    })();
    mat.opacityNode = float(1.0);
    return mat;
  }, [uPjNorm, uWeight]);

  // Subtle translucent NOR (0..dP/3) & NAND (dP/3..2 dP/3) operating-window bands on the chamber wall
  const norWindowMat = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    mat.colorNode = Fn(() => {
      const inNor = float(1.0).sub(smoothstep(float(0.31), float(0.36), uTheta));
      const gain = float(0.045).add(inNor.mul(0.11));
      return vec3(0.24, 0.68, 1.0).mul(gain).mul(uWeight);
    })();
    mat.opacityNode = float(1.0);
    return mat;
  }, [uTheta, uWeight]);

  const nandWindowMat = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    mat.colorNode = Fn(() => {
      const inNand = smoothstep(float(0.31), float(0.36), uTheta).mul(
        float(1.0).sub(smoothstep(float(0.66), float(0.70), uTheta))
      );
      const gain = float(0.045).add(inNand.mul(0.11));
      return vec3(1.0, 0.58, 0.14).mul(gain).mul(uWeight);
    })();
    mat.opacityNode = float(1.0);
    return mat;
  }, [uTheta, uWeight]);

  // Glowing Kelvin magnetic field-bias threshold ring theta = P_c - Delta P_B
  const biasRingMat = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    mat.colorNode = Fn(() => {
      const isNand = smoothstep(float(0.31), float(0.36), uTheta);
      const norCol = vec3(0.54, 0.88, 1.0).mul(2.1);
      const nandCol = vec3(1.0, 0.84, 0.52).mul(2.2);
      return mix(norCol, nandCol, isNand).mul(uWeight);
    })();
    mat.opacityNode = float(1.0);
    return mat;
  }, [uTheta, uWeight]);

  // Subtle etched pressure plateau ticks at 0, dP/3, 2 dP/3, dP (zero text)
  const tickMat = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    mat.colorNode = Fn(() => vec3(0.68, 0.78, 0.90).mul(0.34).mul(uWeight))();
    mat.opacityNode = float(1.0);
    return mat;
  }, [uWeight]);

  // Detector vertical-to-horizontal curved optical capillary probe geometry (clearly a thin detector line)
  const detectorCurveGeo = useMemo(() => {
    const topY = CHAMBER_H * 0.5 + CHAMBER_R;
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, topY - 0.04, 0),
      new THREE.Vector3(0, topY + 0.52, 0),
      new THREE.Vector3(0.42, topY + 0.78, 0.08),
      new THREE.Vector3(1.25, topY + 0.78, 0.14),
    ]);
    return new THREE.TubeGeometry(curve, 36, 0.017, 10, false);
  }, []);

  const detectorJacketGeo = useMemo(() => {
    const topY = CHAMBER_H * 0.5 + CHAMBER_R;
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, topY - 0.04, 0),
      new THREE.Vector3(0, topY + 0.52, 0),
      new THREE.Vector3(0.42, topY + 0.78, 0.08),
      new THREE.Vector3(1.25, topY + 0.78, 0.14),
    ]);
    return new THREE.TubeGeometry(curve, 36, 0.036, 10, false);
  }, []);

  useEffect(() => {
    return () => {
      glassMat.dispose();
      armAMat.dispose();
      armBMat.dispose();
      armRefMat.dispose();
      detectorLineMat.dispose();
      columnMat.dispose();
      meniscusMat.dispose();
      norWindowMat.dispose();
      nandWindowMat.dispose();
      biasRingMat.dispose();
      tickMat.dispose();
      detectorCurveGeo.dispose();
      detectorJacketGeo.dispose();
    };
  }, [
    glassMat,
    armAMat,
    armBMat,
    armRefMat,
    detectorLineMat,
    columnMat,
    meniscusMat,
    norWindowMat,
    nandWindowMat,
    biasRingMat,
    tickMat,
    detectorCurveGeo,
    detectorJacketGeo,
  ]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const st = useAquariusStore.getState();
    const targetWeight = st.systemState === 'junction' ? 1.0 : 0.0;
    const rate = targetWeight > weightRef.current ? 10.0 : 22.0;
    weightRef.current += (targetWeight - weightRef.current) * (1 - Math.exp(-rate * dt));
    const w = weightRef.current;
    uWeight.value = w;
    uTime.value = st.timeSec;

    if (groupRef.current) {
      groupRef.current.visible = w > 0.004;
      const scalePop = 0.92 + 0.08 * w;
      groupRef.current.scale.setScalar(scalePop);
    }
    if (w <= 0.004) return;

    // Auto-cycle all 4 input pairs across BOTH NAND and NOR windows over the 30s loop unless manually interacted
    // Offset so canonical t = 17.5s displays (a=1, b=0) -> P_j = dP/3 inside NAND window (theta = dP/2, y = 1)
    let a: Bit = st.junctionA;
    let b: Bit = st.junctionB;
    let theta = st.junctionTheta;

    if (!st.junctionManual) {
      const shiftedT = (st.timeSec + 18.75) % 30.0;
      const phaseIdx = Math.floor((shiftedT / 30.0) * 8) % 8;
      const pairIdx = phaseIdx % 4;
      a = ((pairIdx >> 1) & 1) as Bit;
      b = (pairIdx & 1) as Bit;
      theta = phaseIdx < 4 ? THETA_NAND_OPTIMAL : THETA_NOR_OPTIMAL;
    }
    if (st.explode > 0.005) {
      // Direct continuous sweep of Kelvin field bias across NOR (0, dP/3] and NAND (dP/3, 2 dP/3]
      theta = 0.08 + st.explode * 0.56;
    }

    const pj = junctionPressureA10(a, b, DELTA_P);
    const outBit = junctionReadoutA10(a, b, theta, DELTA_P);

    uA.value = a;
    uB.value = b;
    uOut.value = outBit;
    uPjNorm.value = pj;
    uTheta.value = theta;

    const k = 1 - Math.exp(-10.0 * dt);
    colHeightRef.current += (pj - colHeightRef.current) * k;
    biasHeightRef.current += (theta - biasHeightRef.current) * k;

    const yBase = -CHAMBER_H * 0.5;
    const yLevel = yBase + colHeightRef.current * CHAMBER_H;
    if (columnMeshRef.current) {
      const h = Math.max(0.04, colHeightRef.current * CHAMBER_H);
      columnMeshRef.current.scale.set(1, h, 1);
      columnMeshRef.current.position.y = yBase + h * 0.5;
    }
    if (meniscusRingRef.current) {
      meniscusRingRef.current.position.y = yLevel;
    }
    if (biasRingGroupRef.current) {
      biasRingGroupRef.current.position.y = yBase + biasHeightRef.current * CHAMBER_H;
    }
  });

  // Exact 120-degree triodos symmetry in the horizontal XZ plane:
  // Arm A (+150 deg, front-left), Arm B (+30 deg, front-right), Reference P_0 (-90 deg, rear)
  const triodosAngles = {
    a: (5 * Math.PI) / 6,
    b: Math.PI / 6,
    ref: -Math.PI / 2,
  };

  const renderWaterBranch = (
    angle: number,
    mat: THREE.Material,
    onClick?: () => void
  ) => {
    const cx = Math.cos(angle) * (CHAMBER_R + ARM_LEN * 0.5 - 0.04);
    const cz = Math.sin(angle) * (CHAMBER_R + ARM_LEN * 0.5 - 0.04);
    const endX = Math.cos(angle) * (CHAMBER_R + ARM_LEN);
    const endZ = Math.sin(angle) * (CHAMBER_R + ARM_LEN);
    return (
      <group
        onClick={(ev) => {
          if (!onClick) return;
          ev.stopPropagation();
          onClick();
        }}
      >
        {/* Outer clear-glass equal-conductance water channel */}
        <mesh
          position={[cx, 0, cz]}
          rotation={[0, -angle, Math.PI / 2]}
          material={glassMat}
          renderOrder={4}
        >
          <cylinderGeometry args={[0.145, 0.145, ARM_LEN, 24, 1, true]} />
        </mesh>
        {/* Inner luminous water current */}
        <mesh
          position={[cx, 0, cz]}
          rotation={[0, -angle, Math.PI / 2]}
          material={mat}
          renderOrder={2}
        >
          <cylinderGeometry args={[0.072, 0.072, ARM_LEN, 16, 16, true]} />
        </mesh>
        {/* Terminal blown-glass reservoir bulb */}
        <mesh position={[endX, 0, endZ]} material={glassMat} renderOrder={4}>
          <sphereGeometry args={[0.24, 24, 18]} />
        </mesh>
        <mesh position={[endX, 0, endZ]} material={mat} renderOrder={2}>
          <sphereGeometry args={[0.135, 18, 14]} />
        </mesh>
      </group>
    );
  };

  const topApexY = CHAMBER_H * 0.5 + CHAMBER_R;
  const bandH = CHAMBER_H / 3;

  return (
    <group ref={groupRef} position={[0, 0.08, 0]} visible={false}>
      {/* Central optical glass pressure chamber (the 120-deg triodos node) */}
      <mesh material={glassMat} renderOrder={4}>
        <cylinderGeometry args={[CHAMBER_R, CHAMBER_R, CHAMBER_H, 48, 1, true]} />
      </mesh>
      <mesh position={[0, CHAMBER_H * 0.5, 0]} material={glassMat} renderOrder={4}>
        <sphereGeometry args={[CHAMBER_R, 40, 20, 0, Math.PI * 2, 0, Math.PI / 2]} />
      </mesh>
      <mesh position={[0, -CHAMBER_H * 0.5, 0]} material={glassMat} renderOrder={4}>
        <sphereGeometry args={[CHAMBER_R, 40, 20, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2]} />
      </mesh>

      {/* Subtle NOR window band (0..dP/3) and NAND window band (dP/3..2 dP/3) */}
      <mesh
        position={[0, -CHAMBER_H * 0.5 + bandH * 0.5, 0]}
        material={norWindowMat}
        renderOrder={2}
      >
        <cylinderGeometry args={[CHAMBER_R * 0.97, CHAMBER_R * 0.97, bandH * 0.94, 40, 1, true]} />
      </mesh>
      <mesh
        position={[0, -CHAMBER_H * 0.5 + bandH * 1.5, 0]}
        material={nandWindowMat}
        renderOrder={2}
      >
        <cylinderGeometry args={[CHAMBER_R * 0.97, CHAMBER_R * 0.97, bandH * 0.94, 40, 1, true]} />
      </mesh>

      {/* Settled water pressure column P_j - P_0 in {0, dP/3, 2 dP/3} + crisp meniscus ring */}
      <mesh ref={columnMeshRef} material={columnMat} renderOrder={2}>
        <cylinderGeometry args={[CHAMBER_R * 0.76, CHAMBER_R * 0.76, 1.0, 36, 12]} />
      </mesh>
      <mesh
        ref={meniscusRingRef}
        rotation={[Math.PI / 2, 0, 0]}
        material={meniscusMat}
        renderOrder={3}
      >
        <torusGeometry args={[CHAMBER_R * 0.78, 0.014, 10, 64]} />
      </mesh>

      {/* Geometric carry-trit plateau tick rings at 0, dP/3, 2 dP/3, dP (zero text) */}
      {[0, 1 / 3, 2 / 3, 1].map((frac, idx) => (
        <mesh
          key={idx}
          position={[0, -CHAMBER_H * 0.5 + frac * CHAMBER_H, 0]}
          rotation={[Math.PI / 2, 0, 0]}
          material={tickMat}
          renderOrder={3}
        >
          <torusGeometry args={[CHAMBER_R * 1.02, 0.0065, 8, 64]} />
        </mesh>
      ))}

      {/* Sliding diamagnetic Kelvin field-bias ring theta = P_c - Delta P_B */}
      <group ref={biasRingGroupRef}>
        <mesh rotation={[Math.PI / 2, 0, 0]} material={biasRingMat} renderOrder={3}>
          <torusGeometry args={[CHAMBER_R * 1.24, 0.015, 12, 96]} />
        </mesh>
        <mesh rotation={[Math.PI / 2, 0, 0]} material={glassMat} renderOrder={4}>
          <torusGeometry args={[CHAMBER_R * 1.24, 0.048, 14, 72]} />
        </mesh>
      </group>

      {/* Strictly THREE equal-conductance water branches at exact 120-degree triodos symmetry */}
      {renderWaterBranch(triodosAngles.a, armAMat, toggleA)}
      {renderWaterBranch(triodosAngles.b, armBMat, toggleB)}
      {renderWaterBranch(triodosAngles.ref, armRefMat)}

      {/* Distinct top-mounted pressure detector capillary + hairline signal fibre + comparator readout jewel */}
      <group>
        {/* Precision sensor collar seated on top dome apex */}
        <mesh position={[0, topApexY + 0.03, 0]} rotation={[Math.PI / 2, 0, 0]} material={tickMat} renderOrder={3}>
          <torusGeometry args={[0.14, 0.012, 10, 36]} />
        </mesh>
        {/* Hairline optical readout fibre & slender quartz jacket */}
        <mesh geometry={detectorCurveGeo} material={detectorLineMat} renderOrder={3} />
        <mesh geometry={detectorJacketGeo} material={glassMat} renderOrder={4} />
        {/* Restored binary readout jewel (amber = 1 when P_j - P_0 < theta, deep sapphire = 0 otherwise) */}
        <mesh position={[1.34, topApexY + 0.78, 0.14]} material={glassMat} renderOrder={4}>
          <octahedronGeometry args={[0.20, 2]} />
        </mesh>
        <mesh position={[1.34, topApexY + 0.78, 0.14]} material={detectorLineMat} renderOrder={3}>
          <octahedronGeometry args={[0.105, 2]} />
        </mesh>
      </group>
    </group>
  );
}
