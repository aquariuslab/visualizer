import { useEffect, useRef, useState } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import * as THREE from 'three';
import {
  evalPeriodicCameraAt,
  lensMmToVerticalFovDeg,
  mathToWorld,
  R_RING,
  vesselAngle,
} from '../math/aquarius';
import {
  estimateComputeFreeRect,
  fitComputeCamera,
  measureComputeFreeRect,
  type FreeRect,
} from '../math/computeFraming';
import {
  useAquariusStore,
  type ComputeSubMode,
  type SystemState,
  type ViewPreset,
} from '../state/store';

export interface CameraPresetPose {
  position: THREE.Vector3;
  target: THREE.Vector3;
  fov: number;
}

export interface ComputePoseOptions {
  viewportWidth?: number;
  viewportHeight?: number;
  computeSubMode?: ComputeSubMode;
  explode?: number;
  freeRect?: FreeRect;
}

/**
 * Compute target world-space (Y-up) camera pose for a system state, view preset & focused vessel.
 * Uses a consistent natural cinema prime FOV (~58mm = ~19.8 deg vertical) across views
 * so camera moves glide gracefully along spatial arcs without mechanical lens zooming.
 */
export function getPresetPose(
  view: ViewPreset,
  focusedVessel: number,
  aspect = 16 / 10,
  systemState: SystemState = 'vessel',
  computeOpts?: ComputePoseOptions
): CameraPresetPose {
  const phi = vesselAngle(focusedVessel);
  const c = Math.cos(phi);
  const s = Math.sin(phi);
  const vc = new THREE.Vector3(R_RING * c, 0, -R_RING * s);
  const radial = new THREE.Vector3(c, 0, -s).normalize();
  const tangent = new THREE.Vector3(s, 0, c).normalize();
  const up = new THREE.Vector3(0, 1, 0);

  const portraitScale =
    aspect < 0.78 ? Math.max(1.55, 1.08 / Math.max(0.38, aspect)) : aspect < 1.15 ? 1.18 : 1.0;

  // Consistent cinema prime FOV (no abrupt mechanical focal-length zoom between views)
  const primeFov = lensMmToVerticalFovDeg(aspect < 0.78 ? 50 : 58);

  if (systemState === 'junction') {
    const pos = new THREE.Vector3(0.45 * portraitScale, 3.35 * portraitScale, 10.8 * portraitScale);
    return { position: pos, target: new THREE.Vector3(0.15, 0.48, 0), fov: primeFov };
  }

  if (systemState === 'program') {
    const pos = new THREE.Vector3(0.0, 13.6 * portraitScale, 16.2 * portraitScale);
    return { position: pos, target: new THREE.Vector3(-0.14, -0.38, 0.22), fov: primeFov };
  }

  if (systemState === 'compute') {
    const subMode = computeOpts?.computeSubMode ?? 'aq8r';
    const explode = computeOpts?.explode ?? 0;
    const freeRect =
      computeOpts?.freeRect ??
      (computeOpts?.viewportWidth && computeOpts?.viewportHeight
        ? measureComputeFreeRect(computeOpts.viewportWidth, computeOpts.viewportHeight, subMode)
        : estimateComputeFreeRect(Math.max(320, Math.round(aspect * 900)), 900, subMode));
    return fitComputeCamera(freeRect, subMode, explode, primeFov);
  }

  if (systemState === 'ring' || view === 'ring') {
    const scale = (R_RING / 14.5) * 1.18 * portraitScale;
    const posM: [number, number, number] = [57.32 * scale, -23.16 * scale, 16.56 * scale];
    const tgtM: [number, number, number] = [-0.45 * scale, 0.25 * scale, 2.75 * scale];
    const [px, py, pz] = mathToWorld(posM);
    const [tx, ty, tz] = mathToWorld(tgtM);
    return {
      position: new THREE.Vector3(px, py, pz),
      target: new THREE.Vector3(tx, ty, tz),
      fov: primeFov,
    };
  }

  if (view === 'pole') {
    const dist = (systemState === 'particles' ? 12.8 : 10.6) * portraitScale;
    const pos = vc.clone().addScaledVector(up, dist).addScaledVector(radial, 0.02);
    return { position: pos, target: vc.clone(), fov: primeFov };
  }

  if (view === 'oblique') {
    const elev = THREE.MathUtils.degToRad(systemState === 'field' ? 28.0 : 35.0);
    const azOff = THREE.MathUtils.degToRad(systemState === 'field' ? -20.0 : -24.0);
    const dist = (systemState === 'field' ? 10.8 : 9.8) * portraitScale;
    const horiz = dist * Math.cos(elev);
    const pos = vc
      .clone()
      .addScaledVector(radial, horiz * Math.cos(azOff))
      .addScaledVector(tangent, -horiz * Math.sin(azOff))
      .addScaledVector(up, dist * Math.sin(elev));
    return { position: pos, target: vc.clone().add(new THREE.Vector3(0, -0.06, 0)), fov: primeFov };
  }

  // 'equator' (and initial pose for 'free'): 14 deg azimuth / 9 deg elevation off the ring diameter
  // so the hero interior smoke-ring cells read cleanly against pure obsidian with flanking neighbors
  // and grounded floor reflections (matching 04-aquarius-equator.jpg without opposite-vessel overlap).
  const isParticles = systemState === 'particles';
  const dist = (isParticles ? 11.4 : 10.6) * portraitScale;
  const az = THREE.MathUtils.degToRad(-14.0);
  const el = THREE.MathUtils.degToRad(isParticles ? 11.0 : 9.0);
  const horiz = dist * Math.cos(el);
  const pos = vc
    .clone()
    .addScaledVector(radial, horiz * Math.cos(az))
    .addScaledVector(tangent, -horiz * Math.sin(az))
    .addScaledVector(up, dist * Math.sin(el));
  const target = vc
    .clone()
    .addScaledVector(tangent, 0.10)
    .addScaledVector(up, isParticles ? -0.24 : -0.04);
  return { position: pos, target, fov: primeFov };
}

/** C^2-continuous septic smoothstep (zero acceleration & zero jerk at both ends of every glide). */
export function smoothGlide(t: number): number {
  const u = Math.max(0, Math.min(1, t));
  return u * u * u * u * (35 - 84 * u + 70 * u * u - 20 * u * u * u);
}

interface TransitionState {
  active: boolean;
  elapsed: number;
  duration: number;
  isIntroGlide: boolean;
  startPos: THREE.Vector3;
  ctrlPos: THREE.Vector3;
  endPos: THREE.Vector3;
  startTgt: THREE.Vector3;
  endTgt: THREE.Vector3;
  startFov: number;
  endFov: number;
}

const _qPos = new THREE.Vector3();
const _qTgt = new THREE.Vector3();
const _idleOffset = new THREE.Vector3();
const _idleSph = new THREE.Spherical();

function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
}

export function CameraRig({
  onFocusDistance,
  snapRef,
  snapPoseRef,
}: {
  onFocusDistance?: (d: number) => void;
  snapRef?: React.MutableRefObject<((view: ViewPreset, systemState?: SystemState) => void) | null>;
  snapPoseRef?: React.MutableRefObject<
    ((pos: [number, number, number], target: [number, number, number]) => void) | null
  >;
}) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera, size } = useThree();

  const systemState = useAquariusStore((s) => s.systemState);
  const computeSubMode = useAquariusStore((s) => s.computeSubMode);
  const view = useAquariusStore((s) => s.view);
  const focusedVessel = useAquariusStore((s) => s.focusedVessel);
  const cinemaLoop = useAquariusStore((s) => s.cinemaLoop);
  const introPhase = useAquariusStore((s) => s.introPhase);
  const cameraTransitionId = useAquariusStore((s) => s.cameraTransitionId);

  const [computeLayoutTick, setComputeLayoutTick] = useState(0);
  const lastFreeRectRef = useRef<FreeRect | null>(null);
  const prevNavKeyRef = useRef<string>('');
  const userOrbitedInComputeRef = useRef(false);

  const trans = useRef<TransitionState>({
    active: false,
    elapsed: 0,
    duration: 1.55,
    isIntroGlide: false,
    startPos: new THREE.Vector3(),
    ctrlPos: new THREE.Vector3(),
    endPos: new THREE.Vector3(),
    startTgt: new THREE.Vector3(),
    endTgt: new THREE.Vector3(),
    startFov: 20,
    endFov: 20,
  });

  // Bounded ambient breathing state (never cumulative; resets on any user orbit or transition)
  const idleBasePosRef = useRef(new THREE.Vector3());
  const idleBaseTgtRef = useRef(new THREE.Vector3());
  const idleBaseValidRef = useRef(false);
  const idleElapsedRef = useRef(0);
  const userDraggingRef = useRef(false);

  const initializedRef = useRef(false);

  const resetIdleBase = () => {
    idleElapsedRef.current = 0;
    idleBaseValidRef.current = false;
  };

  // Opening choreography: poster -> live Pole (hold 250ms) -> smooth 3.2s crane glide into Equator
  useEffect(() => {
    if (introPhase !== 'hold') return;
    if (prefersReducedMotion()) {
      useAquariusStore.getState().finishIntro();
      return;
    }
    const timer = window.setTimeout(() => {
      useAquariusStore.getState().beginIntroGlide();
    }, 250);
    return () => window.clearTimeout(timer);
  }, [introPhase]);

  // Capture-phase interruption: any deliberate canvas input cancels the opening glide immediately
  // without racing against bottom-bar or overlay UI button clicks on the first press.
  useEffect(() => {
    const interrupt = (e: Event) => {
      if (e.type === 'keydown') {
        const ke = e as KeyboardEvent;
        if (ke.metaKey || ke.ctrlKey || ke.altKey || ke.key === 'Shift') return;
      }
      const target = e.target as HTMLElement | null;
      if (target?.closest?.('.aq-bar, .aq-inspector, .aq-term, .bar')) {
        resetIdleBase();
        return;
      }
      const st = useAquariusStore.getState();
      if (st.introPhase === 'hold' || st.introPhase === 'glide') {
        trans.current.active = false;
        trans.current.isIntroGlide = false;
        st.finishIntro();
      }
      resetIdleBase();
    };
    window.addEventListener('pointerdown', interrupt, { capture: true, passive: true });
    window.addEventListener('touchstart', interrupt, { capture: true, passive: true });
    window.addEventListener('wheel', interrupt, { capture: true, passive: true });
    window.addEventListener('keydown', interrupt, { capture: true });
    return () => {
      window.removeEventListener('pointerdown', interrupt, true);
      window.removeEventListener('touchstart', interrupt, true);
      window.removeEventListener('wheel', interrupt, true);
      window.removeEventListener('keydown', interrupt, true);
    };
  }, []);

  // Observe live overlay DOM rects in Compute so framing adapts to actual top bar, terminal, legend & control bar
  useEffect(() => {
    if (systemState !== 'compute') {
      lastFreeRectRef.current = null;
      userOrbitedInComputeRef.current = false;
      return;
    }

    const checkRect = () => {
      if (userOrbitedInComputeRef.current) return;
      const next = measureComputeFreeRect(size.width, size.height, computeSubMode);
      const prev = lastFreeRectRef.current;
      if (
        !prev ||
        Math.abs(prev.left - next.left) > 1.5 ||
        Math.abs(prev.top - next.top) > 1.5 ||
        Math.abs(prev.right - next.right) > 1.5 ||
        Math.abs(prev.bottom - next.bottom) > 1.5
      ) {
        lastFreeRectRef.current = next;
        setComputeLayoutTick((t) => t + 1);
      }
    };

    let ro: ResizeObserver | null = null;
    const observed = new Set<Element>();
    const attachObservers = () => {
      if (!ro) return;
      const selectors = ['.bar', '.aq-term', '.aq-compute-legend', '.aq-bar'];
      for (const sel of selectors) {
        const el = document.querySelector(sel);
        if (el && !observed.has(el)) {
          observed.add(el);
          ro.observe(el);
        }
      }
    };
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(checkRect);
      attachObservers();
    }

    const raf1 = window.requestAnimationFrame(() => {
      attachObservers();
      checkRect();
    });
    const raf2 = window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        attachObservers();
        checkRect();
      });
    });
    window.addEventListener('resize', checkRect);
    window.addEventListener('orientationchange', checkRect);

    return () => {
      window.cancelAnimationFrame(raf1);
      window.cancelAnimationFrame(raf2);
      ro?.disconnect();
      window.removeEventListener('resize', checkRect);
      window.removeEventListener('orientationchange', checkRect);
    };
  }, [systemState, computeSubMode, size.width, size.height]);

  // Instant snap helper for deterministic screenshot capture
  useEffect(() => {
    if (!snapRef) return;
    snapRef.current = (targetView: ViewPreset, targetState?: SystemState) => {
      const st = useAquariusStore.getState();
      const resolvedState = targetState ?? st.systemState;
      const aspect = size.width / Math.max(1, size.height);
      const freeRect =
        resolvedState === 'compute'
          ? measureComputeFreeRect(size.width, size.height, st.computeSubMode)
          : undefined;
      if (freeRect) lastFreeRectRef.current = freeRect;
      const pose = getPresetPose(targetView, st.focusedVessel, aspect, resolvedState, {
        viewportWidth: size.width,
        viewportHeight: size.height,
        computeSubMode: st.computeSubMode,
        explode: st.explode,
        freeRect,
      });
      trans.current.active = false;
      trans.current.isIntroGlide = false;
      if (st.introPhase !== 'done') st.finishIntro();
      resetIdleBase();
      camera.position.copy(pose.position);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.fov = pose.fov;
        camera.updateProjectionMatrix();
      }
      if (controlsRef.current) {
        controlsRef.current.target.copy(pose.target);
        controlsRef.current.update();
      } else {
        camera.lookAt(pose.target);
      }
    };
    return () => {
      snapRef.current = null;
    };
  }, [snapRef, camera, size.width, size.height]);

  useEffect(() => {
    if (!snapPoseRef) return;
    snapPoseRef.current = (pos: [number, number, number], target: [number, number, number]) => {
      const st = useAquariusStore.getState();
      trans.current.active = false;
      trans.current.isIntroGlide = false;
      if (st.introPhase !== 'done') st.finishIntro();
      resetIdleBase();
      camera.position.set(pos[0], pos[1], pos[2]);
      if (controlsRef.current) {
        controlsRef.current.target.set(target[0], target[1], target[2]);
        controlsRef.current.update();
      } else {
        camera.lookAt(target[0], target[1], target[2]);
      }
    };
    return () => {
      snapPoseRef.current = null;
    };
  }, [snapPoseRef, camera]);

  // Graceful quadratic Bezier spatial crane glide on state, preset, or vessel-focus changes
  useEffect(() => {
    if (cinemaLoop) {
      trans.current.active = false;
      trans.current.isIntroGlide = false;
      resetIdleBase();
      return;
    }
    const navKey = `${systemState}|${view}|${focusedVessel}|${computeSubMode}|${cameraTransitionId}`;
    const isNavChange = prevNavKeyRef.current !== navKey;
    prevNavKeyRef.current = navKey;

    if (isNavChange) {
      userOrbitedInComputeRef.current = false;
    } else if (systemState === 'compute' && userOrbitedInComputeRef.current) {
      return;
    }

    const aspect = size.width / Math.max(1, size.height);
    const stNow = useAquariusStore.getState();
    const freeRect =
      systemState === 'compute'
        ? measureComputeFreeRect(size.width, size.height, computeSubMode)
        : undefined;
    if (freeRect) lastFreeRectRef.current = freeRect;
    const pose = getPresetPose(view, focusedVessel, aspect, systemState, {
      viewportWidth: size.width,
      viewportHeight: size.height,
      computeSubMode,
      explode: stNow.explode,
      freeRect,
    });

    if (!initializedRef.current) {
      initializedRef.current = true;
      camera.position.copy(pose.position);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.fov = pose.fov;
        camera.updateProjectionMatrix();
      }
      if (controlsRef.current) {
        controlsRef.current.target.copy(pose.target);
        controlsRef.current.update();
      } else {
        camera.lookAt(pose.target);
      }
      resetIdleBase();
      return;
    }

    if (view === 'free' && (systemState === 'vessel' || systemState === 'field' || systemState === 'particles')) {
      trans.current.active = false;
      trans.current.isIntroGlide = false;
      return;
    }

    // If a glide into Compute is already in flight and the DOM terminal/legend finished laying out
    // one frame later, retarget the endpoint seamlessly in place without restarting the arc.
    if (!isNavChange && systemState === 'compute' && trans.current.active) {
      trans.current.endPos.copy(pose.position);
      trans.current.endTgt.copy(pose.target);
      trans.current.endFov = pose.fov;
      return;
    }

    const startPos = camera.position.clone();
    const curTgt = controlsRef.current
      ? controlsRef.current.target.clone()
      : pose.target.clone();

    // Outward-curved midpoint control point so transitions arc gracefully around the vessels
    const mid = startPos.clone().add(pose.position).multiplyScalar(0.5);
    const midTgt = curTgt.clone().add(pose.target).multiplyScalar(0.5);
    const dStart = startPos.distanceTo(curTgt);
    const dEnd = pose.position.distanceTo(pose.target);
    const desiredMidDist = 0.5 * (dStart + dEnd) * (isNavChange ? 1.09 : 1.0);
    const midDir = mid.clone().sub(midTgt);
    if (midDir.lengthSq() > 1e-4) {
      midDir.normalize();
      mid.copy(midTgt).addScaledVector(midDir, desiredMidDist);
    }
    mid.y = Math.max(mid.y, 0.35);

    const isIntro = stNow.introPhase === 'glide';
    const travel = startPos.distanceTo(pose.position);
    const duration = isIntro
      ? 3.2
      : !isNavChange && systemState === 'compute'
        ? 0.35
        : THREE.MathUtils.clamp(1.25 + travel * 0.022, 1.30, 2.05);

    resetIdleBase();
    trans.current = {
      active: true,
      elapsed: 0,
      duration,
      isIntroGlide: isIntro,
      startPos,
      ctrlPos: mid,
      endPos: pose.position.clone(),
      startTgt: curTgt,
      endTgt: pose.target.clone(),
      startFov: camera instanceof THREE.PerspectiveCamera ? camera.fov : pose.fov,
      endFov: pose.fov,
    };
  }, [
    systemState,
    computeSubMode,
    view,
    focusedVessel,
    cinemaLoop,
    cameraTransitionId,
    computeLayoutTick,
    camera,
    size.width,
    size.height,
  ]);

  useFrame((_, delta) => {
    const stNow = useAquariusStore.getState();
    if (
      stNow.watchdogPaused ||
      stNow.deviceLost ||
      !stNow.canvasVisible ||
      (typeof document !== 'undefined' && document.hidden)
    ) {
      return;
    }
    const dt = Math.min(delta, 0.05);
    const controls = controlsRef.current;

    if (cinemaLoop) {
      const tSec = useAquariusStore.getState().timeSec;
      const rec = evalPeriodicCameraAt(tSec);
      const [px, py, pz] = mathToWorld(rec.pos);
      const [tx, ty, tz] = mathToWorld(rec.target);
      // Smooth exponential follow into the C^2 curve so toggling cinemaLoop never jerks
      const alpha = 1 - Math.exp(-5.0 * dt);
      camera.position.lerp(_qPos.set(px, py, pz), alpha);
      if (camera instanceof THREE.PerspectiveCamera) {
        const tgtFov = lensMmToVerticalFovDeg(rec.lensMm);
        camera.fov = THREE.MathUtils.lerp(camera.fov, tgtFov, alpha);
        camera.updateProjectionMatrix();
      }
      if (controls) {
        controls.target.lerp(_qTgt.set(tx, ty, tz), alpha);
        controls.update();
      } else {
        camera.lookAt(tx, ty, tz);
      }
      onFocusDistance?.(rec.focusDist);
      return;
    }

    if (trans.current.active) {
      trans.current.elapsed += dt;
      const u = Math.min(1, trans.current.elapsed / trans.current.duration);
      const e = smoothGlide(u);
      const oneMinusE = 1 - e;

      // Quadratic Bezier spatial arc: B(e) = (1-e)^2 P0 + 2(1-e)e P1 + e^2 P2
      _qPos
        .copy(trans.current.startPos)
        .multiplyScalar(oneMinusE * oneMinusE)
        .addScaledVector(trans.current.ctrlPos, 2 * oneMinusE * e)
        .addScaledVector(trans.current.endPos, e * e);

      camera.position.copy(_qPos);
      _qTgt.lerpVectors(trans.current.startTgt, trans.current.endTgt, e);

      if (controls) {
        controls.target.copy(_qTgt);
        controls.update();
      } else {
        camera.lookAt(_qTgt);
      }

      if (camera instanceof THREE.PerspectiveCamera) {
        const nextFov = THREE.MathUtils.lerp(trans.current.startFov, trans.current.endFov, e);
        if (Math.abs(camera.fov - nextFov) > 1e-4) {
          camera.fov = nextFov;
          camera.updateProjectionMatrix();
        }
      }

      if (u >= 1) {
        const wasIntro = trans.current.isIntroGlide;
        trans.current.active = false;
        trans.current.isIntroGlide = false;
        resetIdleBase();
        if (wasIntro) {
          useAquariusStore.getState().finishIntro();
        }
      }
    } else {
      // Subtle bounded ambient breathing when idle (>= 5s) in Vessel, Field, or Ring
      const st = useAquariusStore.getState();
      const eligible =
        st.introPhase === 'done' &&
        st.playing &&
        !userDraggingRef.current &&
        (st.systemState === 'vessel' || st.systemState === 'field' || st.systemState === 'ring' || st.systemState === 'particles') &&
        !prefersReducedMotion() &&
        !(typeof document !== 'undefined' && document.hidden);

      if (eligible && controls) {
        idleElapsedRef.current += dt;
        if (idleElapsedRef.current >= 5.0) {
          if (!idleBaseValidRef.current) {
            idleBasePosRef.current.copy(camera.position);
            idleBaseTgtRef.current.copy(controls.target);
            idleBaseValidRef.current = true;
          }
          const tIdle = idleElapsedRef.current - 5.0;
          const ramp = Math.min(1, tIdle / 2.0);
          const rampEase = ramp * ramp * (3 - 2 * ramp);

          _idleOffset.copy(idleBasePosRef.current).sub(idleBaseTgtRef.current);
          _idleSph.setFromVector3(_idleOffset);
          _idleSph.theta += Math.sin((tIdle * Math.PI * 2) / 19.0) * THREE.MathUtils.degToRad(0.18) * rampEase;
          _idleSph.phi = THREE.MathUtils.clamp(
            _idleSph.phi + Math.sin((tIdle * Math.PI * 2) / 27.0) * THREE.MathUtils.degToRad(0.10) * rampEase,
            0.004,
            Math.PI * 0.51
          );
          _idleSph.radius *= 1.0 + Math.sin((tIdle * Math.PI * 2) / 31.0) * 0.0012 * rampEase;
          _idleOffset.setFromSpherical(_idleSph);
          camera.position.copy(idleBaseTgtRef.current).add(_idleOffset);
          controls.target.copy(idleBaseTgtRef.current);
          controls.update();
        }
      }
    }

    // Never clip below the satin obsidian floor (y = -1.30)
    if (camera.position.y < -1.02) {
      camera.position.y = -1.02;
    }

    if (controls) {
      onFocusDistance?.(camera.position.distanceTo(controls.target));
    }
  });

  const handleStart = () => {
    userDraggingRef.current = true;
    trans.current.active = false;
    trans.current.isIntroGlide = false;
    resetIdleBase();
    const st = useAquariusStore.getState();
    if (st.systemState === 'compute') {
      userOrbitedInComputeRef.current = true;
    }
    if (st.introPhase === 'hold' || st.introPhase === 'glide') {
      st.finishIntro();
    }
    if (st.cinemaLoop) {
      st.setCinemaLoop(false);
    }
  };

  const handleEnd = () => {
    userDraggingRef.current = false;
    resetIdleBase();
  };

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.045}
      rotateSpeed={0.58}
      zoomSpeed={0.68}
      panSpeed={0.55}
      minDistance={systemState === 'compute' ? 0.35 : 3.2}
      maxDistance={systemState === 'compute' ? 120 : 68}
      minPolarAngle={0.002}
      maxPolarAngle={systemState === 'compute' ? Math.PI * 0.62 : Math.PI * 0.515}
      onStart={handleStart}
      onEnd={handleEnd}
    />
  );
}
