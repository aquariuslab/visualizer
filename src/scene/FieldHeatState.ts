import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  Fn,
  If,
  Discard,
  abs,
  attribute,
  clamp,
  dot,
  exp,
  float,
  max,
  min,
  mix,
  positionLocal,
  positionWorld,
  pow,
  sin,
  smoothstep,
  uniform,
  uv,
  vec3,
} from 'three/tsl';
import { H_VESSEL, R_VESSEL, TAU } from '../math/aquarius';
import type { SectionUniforms } from './Materials';

/**
 * State 2 — Field and Heat (Theorems A6–A8 of `aquarius/paper.tex`), GPU-driven in TSL:
 * 1. Faint slender axial magnetic field lines B = (0, 0, B_0) threading vertically through the vessel.
 * 2. Subtle crossed axisymmetric thermal stratification aura (warm base/core -> cool upper cap)
 *    driving the azimuthal thermomagnetic curl nabla x f_K aligned with vorticity (Theorem A7).
 * 3. Mirror-odd azimuthal Lorentz torsion ribbons f_L = B_0 j_e(u, z)(y, -x, 0) (Theorem A8)
 *    counter-twisting above (+z) and below (-z) the midplane to hold the swirl while staying
 *    strictly orthogonal to grad(Psi) and grad(B_wall).
 *
 * Cross-fades seamlessly over any focused vessel via `uWeight in [0, 1]` with ZERO text labels.
 */
export class FieldHeatSystem {
  readonly group = new THREE.Group();

  private readonly uWeight = uniform(0.0);
  private readonly uTimeSec = uniform(0.0);

  private readonly fieldGeo: THREE.InstancedBufferGeometry;
  private readonly fieldMat: MeshBasicNodeMaterial;
  private readonly fieldMesh: THREE.InstancedMesh;

  private readonly torsionGeo: THREE.InstancedBufferGeometry;
  private readonly torsionMat: MeshBasicNodeMaterial;
  private readonly torsionMesh: THREE.InstancedMesh;

  private readonly thermalGeo: THREE.BufferGeometry;
  private readonly thermalMat: MeshBasicNodeMaterial;
  private readonly thermalMesh: THREE.Mesh;

  constructor(section: SectionUniforms) {
    // 1. Axial magnetic field lines B = (0, 0, B_0): 36 slender tapered filaments fitted cleanly to the ellipsoid envelope
    const fieldLineCount = 36;
    const baseLine = new THREE.CylinderGeometry(0.0038, 0.0038, 1.0, 6, 24, true);
    // Rotate cylinder from Y-axis to canonical Z-axis
    baseLine.rotateX(Math.PI / 2);

    this.fieldGeo = new THREE.InstancedBufferGeometry();
    this.fieldGeo.index = baseLine.index;
    this.fieldGeo.setAttribute('position', baseLine.getAttribute('position'));
    this.fieldGeo.setAttribute('uv', baseLine.getAttribute('uv'));
    this.fieldGeo.instanceCount = fieldLineCount;

    const fieldSeeds = new Float32Array(fieldLineCount * 4); // (x, y, phase, halfLen)
    let fi = 0;
    const rings: [number, number][] = [
      [0.32 * R_VESSEL, 8],
      [0.64 * R_VESSEL, 12],
      [0.88 * R_VESSEL, 16],
    ];
    for (const [rad, count] of rings) {
      const rNorm = rad / R_VESSEL;
      // Fit length gracefully to ellipsoid envelope z_wall = H * sqrt(1 - r^2/R^2) + subtle 0.28m axial extension
      const halfLen = H_VESSEL * Math.sqrt(Math.max(0.08, 1.0 - rNorm * rNorm)) + 0.28;
      for (let k = 0; k < count; k++) {
        const ang = (TAU * k) / count + rad * 0.4;
        fieldSeeds[fi * 4 + 0] = rad * Math.cos(ang);
        fieldSeeds[fi * 4 + 1] = rad * Math.sin(ang);
        fieldSeeds[fi * 4 + 2] = (k / count) * TAU;
        fieldSeeds[fi * 4 + 3] = halfLen * 2.0;
        fi++;
      }
    }
    this.fieldGeo.setAttribute('aFieldSeed', new THREE.InstancedBufferAttribute(fieldSeeds, 4));

    const aFieldSeed = attribute('aFieldSeed', 'vec4');
    this.fieldMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    this.fieldMat.positionNode = Fn(() => {
      const p = positionLocal;
      const v = uv().y;
      // Taper radius smoothly to fine needle tips so axial field threads dissolve cleanly in space
      const tipTaper = smoothstep(float(0.0), float(0.26), v).mul(
        smoothstep(float(0.0), float(0.26), float(1.0).sub(v))
      );
      return vec3(
        p.x.mul(tipTaper).add(aFieldSeed.x),
        p.y.mul(tipTaper).add(aFieldSeed.y),
        p.z.mul(aFieldSeed.w)
      );
    })();
    this.fieldMat.colorNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(d.greaterThan(0.0), () => {
          Discard();
        });
      });
      const v = uv().y; // 0..1 along Z
      const endFade = smoothstep(float(0.0), float(0.28), v).mul(
        smoothstep(float(0.0), float(0.28), float(1.0).sub(v))
      );
      // Gentle upward pulse along axial B_0 lines
      const wave = float(0.62).add(
        float(0.38).mul(sin(v.mul(TAU * 2.5).sub(this.uTimeSec.mul(2.1)).add(aFieldSeed.z)))
      );
      const col = vec3(0.46, 0.78, 1.0);
      return col.mul(endFade).mul(wave).mul(this.uWeight).mul(0.28);
    })();
    this.fieldMat.opacityNode = float(1.0);

    this.fieldMesh = new THREE.InstancedMesh(this.fieldGeo, this.fieldMat, fieldLineCount);
    this.fieldMesh.frustumCulled = false;
    this.fieldMesh.renderOrder = 2;
    this.group.add(this.fieldMesh);

    // 2. Mirror-odd azimuthal Lorentz torsion ribbons f_L = B_0 j_e(u, z)(y, -x, 0) (Theorem A8)
    // 10 concentric horizontal torsion bands (5 in upper +z hemisphere, 5 mirrored in lower -z hemisphere)
    const torsionCount = 10;
    const baseArc = new THREE.TorusGeometry(1.0, 0.011, 8, 96);
    this.torsionGeo = new THREE.InstancedBufferGeometry();
    this.torsionGeo.index = baseArc.index;
    this.torsionGeo.setAttribute('position', baseArc.getAttribute('position'));
    this.torsionGeo.setAttribute('uv', baseArc.getAttribute('uv'));
    this.torsionGeo.instanceCount = torsionCount;

    const torSeeds = new Float32Array(torsionCount * 4); // (radius, z, signZ, phase)
    const zFracs = [0.24, 0.42, 0.58, 0.72, 0.84];
    for (let i = 0; i < 5; i++) {
      const w = zFracs[i];
      // Stay cleanly inside the ellipsoid envelope r <= R * sqrt(1 - w^2)
      const rMax = R_VESSEL * Math.sqrt(Math.max(0.05, 1.0 - w * w)) * 0.86;
      const zVal = H_VESSEL * w;
      // Upper (+z)
      torSeeds[i * 4 + 0] = rMax;
      torSeeds[i * 4 + 1] = zVal;
      torSeeds[i * 4 + 2] = 1.0;
      torSeeds[i * 4 + 3] = i * 1.1;
      // Mirror lower (-z)
      torSeeds[(i + 5) * 4 + 0] = rMax;
      torSeeds[(i + 5) * 4 + 1] = -zVal;
      torSeeds[(i + 5) * 4 + 2] = -1.0;
      torSeeds[(i + 5) * 4 + 3] = i * 1.1 + Math.PI;
    }
    this.torsionGeo.setAttribute('aTorSeed', new THREE.InstancedBufferAttribute(torSeeds, 4));

    const aTorSeed = attribute('aTorSeed', 'vec4');
    this.torsionMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    this.torsionMat.positionNode = Fn(() => {
      const p = positionLocal;
      // Scale unit torus major radius cleanly to aTorSeed.x, place at z = aTorSeed.y
      const rScale = aTorSeed.x;
      const lenXY = max(vec3(p.x, p.y, float(0.0)).length(), float(1e-5));
      const dirX = p.x.div(lenXY);
      const dirY = p.y.div(lenXY);
      const tubeR = lenXY.sub(1.0);
      return vec3(
        dirX.mul(rScale.add(tubeR)),
        dirY.mul(rScale.add(tubeR)),
        p.z.add(aTorSeed.y)
      );
    })();
    this.torsionMat.colorNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(d.greaterThan(0.0), () => {
          Discard();
        });
      });
      const u = uv().x; // 0..1 around azimuth
      const sgn = aTorSeed.z; // +1 upper, -1 lower -> mirror-odd counter-twisting Lorentz torsion!
      // Azimuthal travelling dashes proportional to |z| * sign(z)
      const zMag = abs(aTorSeed.y).div(H_VESSEL);
      const drift = this.uTimeSec.mul(0.85).mul(sgn).mul(float(0.5).add(zMag));
      const dash = pow(
        float(0.5).add(float(0.5).mul(sin(u.mul(TAU * 6.0).sub(drift.mul(TAU)).add(aTorSeed.w)))),
        float(3.2)
      );
      // Subtle cyan-gold torsion tint reflecting mirror-odd z polarity
      const upperCol = vec3(1.0, 0.56, 0.16);
      const lowerCol = vec3(0.24, 0.68, 1.0);
      const col = mix(lowerCol, upperCol, sgn.mul(0.5).add(0.5));
      return col.mul(float(0.14).add(dash.mul(0.86))).mul(zMag).mul(this.uWeight).mul(0.75);
    })();
    this.torsionMat.opacityNode = float(1.0);

    this.torsionMesh = new THREE.InstancedMesh(this.torsionGeo, this.torsionMat, torsionCount);
    this.torsionMesh.frustumCulled = false;
    this.torsionMesh.renderOrder = 3;
    this.group.add(this.torsionMesh);

    // 3. Subtle crossed axisymmetric thermal gradient shell (Theorem A7: d_z chi * d_u phi)
    this.thermalGeo = new THREE.SphereGeometry(1.0, 48, 32);
    this.thermalGeo.scale(R_VESSEL * 0.94, R_VESSEL * 0.94, H_VESSEL * 0.94);
    this.thermalMat = new MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.BackSide,
      toneMapped: false,
    });
    this.thermalMat.colorNode = Fn(() => {
      If(section.uSectionEnabled.greaterThan(0.5), () => {
        const d = dot(positionWorld.sub(section.uSectionOrigin), section.uSectionNormal);
        If(d.greaterThan(0.0), () => {
          Discard();
        });
      });
      const zNorm = clamp(positionLocal.z.div(H_VESSEL), float(-1.0), float(1.0));
      const rNorm = clamp(
        vec3(positionLocal.x, positionLocal.y, float(0.0)).length().div(R_VESSEL),
        float(0.0),
        float(1.0)
      );
      // Clean warm-gold lower thermal source crossing cool-sapphire upper rim (zero muddy brown fill)
      const hotMask = exp(pow(zNorm.add(0.68).div(0.52), float(2.0)).negate()).mul(
        float(1.0).sub(rNorm.mul(0.62))
      );
      const coldMask = exp(pow(zNorm.sub(0.68).div(0.52), float(2.0)).negate());
      const rimLift = float(0.35).add(rNorm.mul(0.65));
      const col = vec3(1.0, 0.44, 0.12)
        .mul(hotMask.mul(0.13))
        .add(vec3(0.08, 0.42, 1.0).mul(coldMask.mul(0.11)))
        .mul(rimLift);
      return min(col.mul(this.uWeight), vec3(0.28));
    })();
    this.thermalMat.opacityNode = float(1.0);

    this.thermalMesh = new THREE.Mesh(this.thermalGeo, this.thermalMat);
    this.thermalMesh.renderOrder = 1;
    this.group.add(this.thermalMesh);
  }

  update(timeSec: number, weight: number, centerZUp: [number, number, number]): void {
    this.uTimeSec.value = timeSec;
    this.uWeight.value = weight;
    this.group.visible = weight > 0.004;
    this.group.position.set(centerZUp[0], centerZUp[1], centerZUp[2]);
  }

  dispose(): void {
    this.fieldGeo.dispose();
    this.fieldMat.dispose();
    this.torsionGeo.dispose();
    this.torsionMat.dispose();
    this.thermalGeo.dispose();
    this.thermalMat.dispose();
  }
}
