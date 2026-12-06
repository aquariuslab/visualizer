import { describe, expect, it, beforeEach } from 'vitest';
import controlBarSrc from '../src/ui/ControlBar.tsx?raw';
import cameraRigSrc from '../src/scene/CameraRig.tsx?raw';
import { getPresetPose, smoothGlide } from '../src/scene/CameraRig';
import { FrameTimeMonitor } from '../src/perf/AdaptiveQuality';
import { useAquariusStore } from '../src/state/store';
import { AQUARIUS_INDEX, R_RING, vesselAngle } from '../src/math/aquarius';

describe('Job 31 visualizer opening, camera framing, inspector & adaptive DPR', () => {
  beforeEach(() => {
    useAquariusStore.setState({
      systemState: 'vessel',
      view: 'pole',
      focusedVessel: AQUARIUS_INDEX,
      cinemaLoop: false,
      timeSec: 17.5,
      playing: true,
      introPhase: 'poster',
      inspectorOpen: false,
      junctionManual: false,
      programManual: false,
    });
  });

  it('opens on Pole matching the poster, freezes time until hold, then glides to Equator', () => {
    const st0 = useAquariusStore.getState();
    expect(st0.view).toBe('pole');
    expect(st0.introPhase).toBe('poster');

    // Time stays locked to match poster while introPhase === 'poster'
    st0.advanceTime(0.5);
    expect(useAquariusStore.getState().timeSec).toBe(17.5);

    // Hold releases live circulation on Pole
    st0.beginIntroHold();
    expect(useAquariusStore.getState().introPhase).toBe('hold');
    useAquariusStore.getState().advanceTime(0.25);
    expect(useAquariusStore.getState().timeSec).toBeCloseTo(17.75, 6);

    // Glide transitions Pole -> Equator
    useAquariusStore.getState().beginIntroGlide();
    expect(useAquariusStore.getState().introPhase).toBe('glide');
    expect(useAquariusStore.getState().view).toBe('equator');

    // User interaction cancels intro cleanly
    useAquariusStore.getState().setView('oblique');
    expect(useAquariusStore.getState().introPhase).toBe('done');
    expect(useAquariusStore.getState().view).toBe('oblique');
  });

  it('frames Equator off the ring diameter so the opposite vessel clears the hero silhouette', () => {
    const pose = getPresetPose('equator', AQUARIUS_INDEX, 16 / 10, 'vessel');
    const oppIdx = (AQUARIUS_INDEX + 6) % 12;
    const oppPhi = vesselAngle(oppIdx);
    const oppPos = [R_RING * Math.cos(oppPhi), 0, -R_RING * Math.sin(oppPhi)];

    // Distance from opposite vessel center to the camera->target ray
    const dir = pose.target.clone().sub(pose.position).normalize();
    const toOpp = pose.position
      .clone()
      .set(oppPos[0] - pose.position.x, oppPos[1] - pose.position.y, oppPos[2] - pose.position.z);
    const axial = toOpp.dot(dir);
    const lateral = toOpp.sub(dir.multiplyScalar(axial)).length();

    // Must clear the hero vessel radius (R=1.6) comfortably so opposite vessel does not double the core ring
    expect(axial).toBeGreaterThan(15);
    expect(lateral).toBeGreaterThan(4.5);
  });

  it('evaluates smoothGlide monotonically with C^2 endpoints', () => {
    expect(smoothGlide(0)).toBe(0);
    expect(smoothGlide(0.5)).toBeCloseTo(0.5, 10);
    expect(smoothGlide(1)).toBe(1);
    let prev = 0;
    for (let i = 1; i <= 20; i++) {
      const v = smoothGlide(i / 20);
      expect(v).toBeGreaterThanOrEqual(prev);
      prev = v;
    }
  });

  it('supports Tour auto-play, Inspector toggle, Program presets, and clamped Junction theta', () => {
    const st = useAquariusStore.getState();
    st.setPlaying(false);
    st.setCinemaLoop(true);
    expect(useAquariusStore.getState().cinemaLoop).toBe(true);
    expect(useAquariusStore.getState().playing).toBe(true);
    expect(useAquariusStore.getState().introPhase).toBe('done');

    st.toggleInspector();
    expect(useAquariusStore.getState().inspectorOpen).toBe(true);

    st.setProgramPreset([0, 0, 0, 1]);
    expect(useAquariusStore.getState().programBits).toEqual([0, 0, 0, 1]);
    expect(useAquariusStore.getState().programManual).toBe(true);

    st.setJunctionTheta(0.01);
    expect(useAquariusStore.getState().junctionTheta).toBe(0.05);
    st.setJunctionTheta(0.99);
    expect(useAquariusStore.getState().junctionTheta).toBe(0.80);
  });

  it('steps DPR scale progressively down under sustained low FPS before downgrading tier', () => {
    const monitor = new FrameTimeMonitor();
    const dprEvents: number[] = [];
    const tierEvents: string[] = [];

    // Warmup 2.2s at 60fps
    for (let i = 0; i < 140; i++) {
      monitor.step(
        1 / 60,
        'high',
        false,
        (t) => tierEvents.push(t),
        () => {},
        (s) => dprEvents.push(s)
      );
    }
    expect(dprEvents).toHaveLength(0);

    // Sustained ~20fps load for 4s -> should step DPR down first (0.85) without dropping tier immediately
    for (let i = 0; i < 85; i++) {
      monitor.step(
        1 / 20,
        'high',
        false,
        (t) => tierEvents.push(t),
        () => {},
        (s) => dprEvents.push(s)
      );
    }
    expect(dprEvents.length).toBeGreaterThanOrEqual(1);
    expect(dprEvents[0]).toBeCloseTo(0.85, 2);
    expect(tierEvents).toHaveLength(0);
  });

  it('guarantees one click on a state button switches state during an active glide or idle fade', async () => {
    // 1. Opening glide -> single state switch (Vessel -> Field -> Compute) cancels glide & switches immediately
    useAquariusStore.getState().beginIntroHold();
    useAquariusStore.getState().beginIntroGlide();
    expect(useAquariusStore.getState().introPhase).toBe('glide');

    // Simulate capture-phase pointerdown finishing intro right before button click fires
    useAquariusStore.getState().finishIntro();
    useAquariusStore.getState().setSystemState('field');
    expect(useAquariusStore.getState().systemState).toBe('field');
    expect(useAquariusStore.getState().introPhase).toBe('done');

    // Mid-transition click (Field -> Compute) switches immediately on a single press
    const prevTransId = useAquariusStore.getState().cameraTransitionId;
    useAquariusStore.getState().setSystemState('compute');
    expect(useAquariusStore.getState().systemState).toBe('compute');
    expect(useAquariusStore.getState().cameraTransitionId).toBe(prevTransId + 1);

    // 2. CSS & handler invariants: idle bar must never drop pointer-events or shift vertically under a click,
    //    and capture-phase interrupt must never preventDefault/stopPropagation on pointerdown.
    const fsModuleName = 'node:fs';
    const fs = (await import(/* @vite-ignore */ fsModuleName)) as {
      readFileSync: (path: URL, enc: string) => string;
    };
    const stylesCss = fs.readFileSync(new URL('../src/ui/styles.css', import.meta.url), 'utf8');
    const idleRule = stylesCss.match(/\.aq-bar\.is-idle\s*\{[^}]*\}/)?.[0] ?? '';
    expect(idleRule).toContain('pointer-events: auto');
    expect(idleRule).not.toContain('pointer-events: none');
    expect(idleRule).not.toContain('translateY(8px)');

    expect(controlBarSrc).toContain("st.introPhase === 'done'");
    expect(controlBarSrc).toContain("introPhase !== 'done'");

    const interruptBlock =
      cameraRigSrc.match(/const interrupt =[\s\S]*?window\.addEventListener\('pointerdown', interrupt[^;]*;/)?.[0] ?? '';
    expect(interruptBlock).toContain('passive: true');
    expect(interruptBlock).not.toContain('preventDefault');
    expect(interruptBlock).not.toContain('stopPropagation');
  });
});
