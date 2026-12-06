import { forwardRef, useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  Fn,
  abs,
  exp,
  float,
  max,
  normalWorld,
  positionWorld,
  smoothstep,
  vec3,
} from 'three/tsl';
import type { CadHardwareKind } from './types';
import { createObsidianPlinthMaterial } from './CadMaterials';

/**
 * Chiaroscuro product-studio stage for the CAD prototypes.
 * One tight overhead grazing key, one cool crystalline rim, one warm amber micro-kicker on the
 * copper and brass, a faint sky fill so shadowed metal never reads as a hole, and a matte
 * obsidian architectural plinth whose edges dissolve into the #040608 void.
 */
export function CadLightRig({ hardware }: { hardware: CadHardwareKind }) {
  const sapphire = hardware === 'sapphire';
  return (
    <>
      <hemisphereLight args={['#8fa6c2', '#000000', 0.07]} />
      {/* Overhead grazing key: high, slightly behind the instrument so it rakes the top facets */}
      <directionalLight position={[-3.0, 13.5, -5.0]} intensity={2.3} color="#fff3e4" />
      {/* The cool crystalline rim comes from the studio environment's rear strip (no direct light), */}
      {/* so it outlines glass silhouettes without mirroring into the camera off horizontal metal. */}
      {/* Warm amber micro-kicker, low right, for copper and brass */}
      <pointLight
        position={sapphire ? [4.6, 0.4, 3.4] : [5.2, 0.2, 3.8]}
        intensity={sapphire ? 3.2 : 2.2}
        distance={6.5}
        decay={2}
        color="#ffae5e"
      />
    </>
  );
}

function buildPlinthGeometry(radius: number, height: number, chamfer: number): THREE.LatheGeometry {
  // Lathe profile (x = radius, y = height), top face at y = 0
  const pts = [
    new THREE.Vector2(0, -height),
    new THREE.Vector2(radius - chamfer * 0.6, -height),
    new THREE.Vector2(radius, -height + chamfer * 0.6),
    new THREE.Vector2(radius, -chamfer),
    new THREE.Vector2(radius - chamfer, 0),
    new THREE.Vector2(0, 0),
  ];
  return new THREE.LatheGeometry(pts, 128);
}

export interface CadPlinthProps {
  hardware: CadHardwareKind;
  baseY: number;
  onDoubleClick?: () => void;
}

/**
 * Matte obsidian plinth (top face at local y = 0) plus an invisible-edged void floor below it.
 * The group's y is driven by the explode system through the forwarded ref.
 */
export const CadPlinth = forwardRef<THREE.Group, CadPlinthProps>(function CadPlinth(
  { hardware, baseY, onDoubleClick },
  ref
) {
  const radius = hardware === 'sapphire' ? 3.95 : 4.0;
  const height = 0.34;

  const geometry = useMemo(() => buildPlinthGeometry(radius, height, 0.07), [radius]);
  const floorGeometry = useMemo(() => new THREE.CircleGeometry(radius * 3.2, 96), [radius]);

  const plinthMaterial = useMemo(() => {
    // k3 obsidian plinth material, plus a reflected pool of the instrument's own light
    const mat = createObsidianPlinthMaterial();
    // A blurred, dark reflected pool of the instrument's own light on the top face only
    mat.emissiveNode = Fn(() => {
      const r = positionWorld.xz.length();
      const top = smoothstep(0.85, 0.98, normalWorld.y);
      const pool = exp(r.mul(r).mul(-0.42)).mul(top);
      return vec3(0.004, 0.012, 0.014).mul(pool);
    })();
    return mat;
  }, []);

  const floorMaterial = useMemo(() => {
    const mat = new MeshBasicNodeMaterial({ transparent: false, depthWrite: true });
    mat.colorNode = Fn(() => {
      const r = positionWorld.xz.length();
      // Faint cool spill that falls to exactly zero well before the disc edge
      const spill = exp(max(r.sub(radius * 0.92), float(0.0)).mul(-1.6)).mul(
        float(1.0).sub(smoothstep(radius * 1.05, radius * 2.4, r))
      );
      const rim = exp(abs(r.sub(radius)).mul(-14.0)).mul(0.6);
      return vec3(0.0016, 0.0026, 0.0036).mul(spill.add(rim));
    })();
    return mat;
  }, [radius]);

  useEffect(
    () => () => {
      geometry.dispose();
      floorGeometry.dispose();
      plinthMaterial.dispose();
      floorMaterial.dispose();
    },
    [geometry, floorGeometry, plinthMaterial, floorMaterial]
  );

  return (
    <group ref={ref} position={[0, baseY, 0]}>
      <mesh geometry={geometry} material={plinthMaterial} onDoubleClick={onDoubleClick} />
      <mesh
        geometry={floorGeometry}
        material={floorMaterial}
        position={[0, -height - 0.002, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
      />
    </group>
  );
});
