import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  estimateComputeFreeRect,
  fitComputeCamera,
  getComputeBoundingPoints,
  measureProjectedFraming,
  type FreeRect,
} from '../src/math/computeFraming';
import { getPresetPose } from '../src/scene/CameraRig';
import { AQUARIUS_INDEX } from '../src/math/aquarius';

function verifyFit(
  freeRect: FreeRect,
  subMode: 'aq8r' | 'fib' | 'u3' = 'aq8r',
  explode = 0
) {
  const pose = fitComputeCamera(freeRect, subMode, explode);
  const cam = new THREE.PerspectiveCamera(
    pose.fov,
    freeRect.viewportWidth / freeRect.viewportHeight,
    0.04,
    400
  );
  cam.position.copy(pose.position);
  cam.lookAt(pose.target);
  cam.updateMatrixWorld(true);
  cam.updateProjectionMatrix();

  const pts = getComputeBoundingPoints(subMode, explode);
  return { pose, metrics: measureProjectedFraming(cam, pts, freeRect) };
}

describe('Compute view bounding-box + free-rect camera framing (Job 37b)', () => {
  const viewports: { name: string; w: number; h: number }[] = [
    { name: 'Safari macOS 1280x820 (1280x768 viewport)', w: 1280, h: 768 },
    { name: 'Safari macOS 1440x900 (1440x848 viewport)', w: 1440, h: 848 },
    { name: 'Desktop 1024x768', w: 1024, h: 768 },
    { name: 'Ultrawide 1920x1080', w: 1920, h: 1080 },
    { name: 'Phone portrait 390x844 (390x792 viewport)', w: 390, h: 792 },
    { name: 'Phone landscape 844x390', w: 844, h: 390 },
    { name: 'Phone landscape 812x375', w: 812, h: 375 },
    { name: 'Phone landscape 667x375', w: 667, h: 375 },
  ];

  for (const vp of viewports) {
    it(`fits and centers AQ-8R strictly inside the free rect on ${vp.name}`, () => {
      const freeRect = estimateComputeFreeRect(vp.w, vp.h, 'aq8r');
      const { metrics } = verifyFit(freeRect, 'aq8r', 0);

      expect(metrics.fitsInsideFreeRect).toBe(true);
      expect(metrics.margins.left).toBeGreaterThanOrEqual(13.5);
      expect(metrics.margins.right).toBeGreaterThanOrEqual(13.5);
      expect(metrics.margins.top).toBeGreaterThanOrEqual(13.5);
      expect(metrics.margins.bottom).toBeGreaterThanOrEqual(13.5);

      // Centered within sub-pixel precision inside the free area
      expect(Math.abs(metrics.centerOffsetPx.x)).toBeLessThan(0.5);
      expect(Math.abs(metrics.centerOffsetPx.y)).toBeLessThan(0.5);

      // Generous fill along the constraining axis (never tiny in a corner)
      const fillX = metrics.projectedRect.width / freeRect.width;
      const fillY = metrics.projectedRect.height / freeRect.height;
      expect(Math.max(fillX, fillY)).toBeGreaterThan(0.70);
    });
  }

  it('fits exploded AQ-8R (explode=1) strictly inside the free rect without clipping top bar or terminal', () => {
    const freeRect = estimateComputeFreeRect(1280, 768, 'aq8r');
    const { pose: pose0, metrics: m0 } = verifyFit(freeRect, 'aq8r', 0);
    const { pose: pose1, metrics: m1 } = verifyFit(freeRect, 'aq8r', 1);

    expect(m0.fitsInsideFreeRect).toBe(true);
    expect(m1.fitsInsideFreeRect).toBe(true);
    expect(m1.margins.top).toBeGreaterThanOrEqual(13.5);
    expect(m1.margins.right).toBeGreaterThanOrEqual(13.5);
    // Exploded machine has a larger bounding volume so fitted distance increases dynamically
    expect(pose1.position.distanceTo(pose1.target)).toBeGreaterThan(
      pose0.position.distanceTo(pose0.target)
    );
  });

  it('adapts dynamically to an arbitrary custom free rect (proving bbox+rect fit, not fixed distance)', () => {
    const smallRect: FreeRect = {
      left: 60,
      top: 120,
      right: 540,
      bottom: 440,
      width: 480,
      height: 320,
      viewportWidth: 1280,
      viewportHeight: 820,
    };
    const bigRect: FreeRect = {
      left: 0,
      top: 56,
      right: 1100,
      bottom: 720,
      width: 1100,
      height: 664,
      viewportWidth: 1280,
      viewportHeight: 820,
    };
    const rSmall = verifyFit(smallRect, 'aq8r', 0);
    const rBig = verifyFit(bigRect, 'aq8r', 0);

    expect(rSmall.metrics.fitsInsideFreeRect).toBe(true);
    expect(rBig.metrics.fitsInsideFreeRect).toBe(true);
    expect(Math.abs(rSmall.metrics.centerOffsetPx.x)).toBeLessThan(0.5);
    expect(Math.abs(rSmall.metrics.centerOffsetPx.y)).toBeLessThan(0.5);
    expect(rSmall.pose.position.distanceTo(rSmall.pose.target)).toBeGreaterThan(
      rBig.pose.position.distanceTo(rBig.pose.target) * 1.4
    );
  });

  it('fits fib and u3 Compute sub-modes cleanly in getPresetPose', () => {
    for (const subMode of ['fib', 'u3'] as const) {
      const freeRect = estimateComputeFreeRect(1280, 768, subMode);
      const pose = getPresetPose('equator', AQUARIUS_INDEX, 1280 / 768, 'compute', {
        viewportWidth: 1280,
        viewportHeight: 768,
        computeSubMode: subMode,
        freeRect,
      });
      const cam = new THREE.PerspectiveCamera(pose.fov, 1280 / 768, 0.04, 400);
      cam.position.copy(pose.position);
      cam.lookAt(pose.target);
      const metrics = measureProjectedFraming(
        cam,
        getComputeBoundingPoints(subMode, 0),
        freeRect
      );
      expect(metrics.fitsInsideFreeRect).toBe(true);
      expect(Math.abs(metrics.centerOffsetPx.x)).toBeLessThan(0.5);
      expect(Math.abs(metrics.centerOffsetPx.y)).toBeLessThan(0.5);
    }
  });
});
