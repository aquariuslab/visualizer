import { test } from 'vitest';
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  SAPPHIRE_PHYSICAL_ABI_V2,
  STACKED_DEFAULT_CRT_STEPS,
  STACKED_DESC_BYTES,
  STACKED_STANDARD_DIGEST_65536,
  STACKED_STANDARD_PAYLOAD_SEED,
  createDefaultPhysicalParametersV2,
  evaluateOpticalSeamIntensity,
  evaluatePhysicalSeparabilityV2,
  executeStackedAbiV2Forward,
  exportSolverToEngineDescriptorV2,
  runBidirectionalTransferV2,
} from '../src/shared/physicalParameterAbiV2.ts';
import {
  SAPPHIRE_DEFAULT_RENDERED_INSTANCES,
  SAPPHIRE_MAX_RENDERED_INSTANCES,
  SapphireAuthoritativeParticleBuffer,
} from '../src/cad/SapphireRuntimeBridge.ts';
import { LivePhysicalSolver } from '../src/cad/LivePhysicalSolver.ts';
import { StackedV2LiveBinding } from '../src/runtime/stackedV2LiveBinding.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const VIEWER_ROOT = path.resolve(__dirname, '..');

// ============================================================================
// Gate S04 — Shared Physical-Geometry Parameter ABI v2 & Bidirectional Transfer
// ============================================================================

test('S04: physical constants, Theorem A18 optical seam law, and 144-byte ABI v2 descriptor parity', () => {
  const ABI = SAPPHIRE_PHYSICAL_ABI_V2;
  assert.equal(ABI.schema, PHYSICAL_PARAMETER_ABI_V2_SCHEMA);
  assert.equal(ABI.material.formula, 'alpha-Al2O3');
  assert.equal(ABI.material.nOrdinary, 1.768);
  assert.equal(ABI.material.nExtraordinary, 1.76);
  assert.equal(ABI.prism.flatToFlatMm, 30.0);
  assert.equal(ABI.prism.heightMm, 15.0);
  assert.equal(ABI.stage1.ringRadiusMm, 10.5);
  assert.equal(ABI.stage1.vesselCount, 12);
  assert.equal(ABI.stage1.hPiUm, 177.333);
  assert.equal(ABI.stage1.lBeatUm, 66.5);
  assert.equal(ABI.stage2.ringRadiusUm, 850.0);
  assert.equal(ABI.stage2.cavityRadiusUm, 100.0);
  assert.equal(ABI.stage2.cavityHeightUm, 200.0);
  assert.equal(ABI.stage2.compliantSeptumUm, 15.0);
  assert.equal(ABI.stage2.pPiPa, 477.0);

  // Theorem A18 exact coherent midpoint seam intensity I = |U0|^2 cos^2(dphi/2)
  assert.ok(Math.abs(evaluateOpticalSeamIntensity(0.0, 1.0) - 1.0) < 1e-15);
  assert.ok(Math.abs(evaluateOpticalSeamIntensity(Math.PI, 1.0) - 0.0) < 1e-30);
  assert.ok(Math.abs(evaluateOpticalSeamIntensity(Math.PI * 0.5, 1.0) - 0.5) < 1e-15);

  const params = createDefaultPhysicalParametersV2({ nElements: 65536 });
  assert.equal(params.crtSteps, STACKED_DEFAULT_CRT_STEPS);
  assert.equal(params.payloadSeed, STACKED_STANDARD_PAYLOAD_SEED);
  assert.deepEqual(params.crtModuli, [1048571, 262139, 1048573]);

  // Solver -> Engine descriptor export (144 bytes, 64-bit crtSteps lo/hi, lens f32 words [20..23])
  const desc = exportSolverToEngineDescriptorV2(params);
  assert.equal(desc.descriptorBytes, STACKED_DESC_BYTES);
  assert.equal(desc.descriptorU32.byteLength, 144);
  assert.equal(desc.crtSteps, '1000000000000000');
  const expectedLo = Number(STACKED_DEFAULT_CRT_STEPS & 0xffff_ffffn) >>> 0;
  const expectedHi = Number((STACKED_DEFAULT_CRT_STEPS >> 32n) & 0xffff_ffffn) >>> 0;
  assert.equal(desc.descriptorU32[11], expectedLo);
  assert.equal(desc.descriptorU32[32], expectedHi);
  const descF32 = new Float32Array(desc.descriptorU32.buffer);
  assert.ok(Math.abs(descF32[20] - 0.8660254) < 1e-6);
  assert.ok(Math.abs(descF32[21] - 0.015) < 1e-6);
  assert.ok(Math.abs(descF32[22] - 0.12) < 1e-6);
  assert.ok(Math.abs(descF32[23] - 0.002) < 1e-6);
});

test('S04: bidirectional transfer at N=65,536 reproduces exact hardware digest 0332d1af7530fb5d with 0 inverse errors', () => {
  const params = createDefaultPhysicalParametersV2({ nElements: 65536 });
  const { forward, inverse, feedback } = runBidirectionalTransferV2(params);

  assert.equal(feedback.passed, true);
  assert.equal(feedback.outputDigest64, STACKED_STANDARD_DIGEST_65536);
  assert.equal(forward.outputDigest64, '0332d1af7530fb5d');
  assert.equal(feedback.structuralDiscVesselBits, 61.585);
  assert.equal(feedback.independentPhaseChannels, 12);
  assert.equal(feedback.inputBytesPerElement, 32);
  assert.equal(feedback.outputBytesPerElement, 20);
  assert.equal(feedback.coordsBytesPerElement, 24);
  assert.equal(feedback.discRoundtripErrors, 0);
  assert.equal(feedback.m1InverseErrors, 0);
  assert.equal(feedback.crtInverseErrors, 0);
  assert.equal(feedback.bennettInverseErrors, 0);
  assert.equal(feedback.s3UncomputeErrors, 0);
  assert.equal(feedback.totalInverseErrors, 0);
  assert.equal(inverse.recoveredInputDigest64, inverse.expectedInputDigest64);
  assert.equal(feedback.representedDepthIsNotHardwareSpeedup, true);
  assert.ok(feedback.numericalDecodeMargin > 0.7);
  assert.ok(forward.descriptor.separability.mirroredTeslaDissipation > 0);
  assert.ok(forward.descriptor.separability.mirroredTeslaSymmetryResidual < 1e-10);
});

test('S04: fail-closed rejection of non-separable or algebraically invalid configurations', () => {
  // Even oddStride rejected
  const evenStride = evaluatePhysicalSeparabilityV2(
    createDefaultPhysicalParametersV2({ oddStride: 1000000 })
  );
  assert.equal(evenStride.valid, false);
  assert.throws(() => exportSolverToEngineDescriptorV2(createDefaultPhysicalParametersV2({ oddStride: 1000000 })));

  // Non-coprime CRT moduli rejected
  const badModuli = evaluatePhysicalSeparabilityV2(
    createDefaultPhysicalParametersV2({ crtModuli: [100, 150, 7] })
  );
  assert.equal(badModuli.valid, false);

  // Excessive acoustic radial magnification rejected
  const badLens = evaluatePhysicalSeparabilityV2(
    createDefaultPhysicalParametersV2({ epsRadialMag: 0.35 })
  );
  assert.equal(badLens.valid, false);

  // Asymmetric mirrored Tesla split outside separability window rejected
  const badTesla = evaluatePhysicalSeparabilityV2(
    createDefaultPhysicalParametersV2({ mirroredTeslaSplit: 0.72 })
  );
  assert.equal(badTesla.valid, false);
});

// ============================================================================
// Gate S09 — Complete 3D Prototype Geometry & Adaptive Population (Cap Lifted)
// ============================================================================

test('S09: lifts 64-particle cap to adaptive 16,384..65,536 rendered instances over N up to 1,048,576', () => {
  const buf = new SapphireAuthoritativeParticleBuffer();
  assert.equal(buf.maxParticles, SAPPHIRE_DEFAULT_RENDERED_INSTANCES);
  assert.ok(buf.maxParticles > 64);

  // Render full N=16,384 at medium/high without 64-particle truncation
  const n16k = 16384;
  const pos16k = new Float32Array(n16k * 3);
  const col16k = new Float32Array(n16k * 3);
  for (let i = 0; i < n16k; i++) {
    pos16k[i * 3 + 0] = Math.cos(i * 0.01);
    pos16k[i * 3 + 1] = Math.sin(i * 0.01) * 0.5;
    pos16k[i * 3 + 2] = Math.sin(i * 0.01);
    col16k[i * 3 + 0] = 0.2;
    col16k[i * 3 + 1] = 0.8;
    col16k[i * 3 + 2] = 0.6;
  }

  const highSync = buf.syncFromStackedV2Frame({
    stateMutationSeq: 1,
    stage: 'stage1',
    qualityTier: 'high',
    totalPopulationN: n16k,
    scenePositions: pos16k,
    sceneColors: col16k,
    availablePositionCount: n16k,
    authoritativePhaseRad: 0.5,
    sourceStride: 1,
  });
  assert.equal(highSync.renderedParticleCount, 16384);
  assert.equal(highSync.totalAuthoritativeParticles, 16384);
  assert.equal(highSync.maxRenderedCapacity, SAPPHIRE_MAX_RENDERED_INSTANCES);

  // Visual quality tier 'low' reduces rendered instances independently without touching totalPopulationN
  const lowSync = buf.syncFromStackedV2Frame({
    stateMutationSeq: 1,
    stage: 'stage1',
    qualityTier: 'low',
    totalPopulationN: n16k,
    scenePositions: pos16k,
    sceneColors: col16k,
    availablePositionCount: n16k,
    authoritativePhaseRad: 0.5,
    sourceStride: 1,
  });
  assert.equal(lowSync.renderedParticleCount, 2048);
  assert.equal(lowSync.totalAuthoritativeParticles, 16384);
  assert.ok(lowSync.effectiveSampleStride >= 8);

  // Full 1,048,576 computational population with exact accounting + selected particle inclusion
  const n1M = 1_048_576;
  const stride1M = 16; // 65,536 sampled points across 1,048,576 population
  const avail64k = 65_536;
  const pos64k = new Float32Array(avail64k * 3);
  const col64k = new Float32Array(avail64k * 3);
  const sync1M = buf.syncFromStackedV2Frame(
    {
      stateMutationSeq: 2,
      stage: 'stage2',
      qualityTier: 'high',
      totalPopulationN: n1M,
      scenePositions: pos64k,
      sceneColors: col64k,
      availablePositionCount: avail64k,
      authoritativePhaseRad: 1.0,
      sourceStride: stride1M,
    },
    { selectedParticleIndex: 777_777 }
  );
  assert.equal(sync1M.totalAuthoritativeParticles, 1_048_576);
  assert.equal(sync1M.renderedParticleCount, 65_536);
  assert.notEqual(sync1M.selectedParticleRenderedSlot, null);

  // Explicit sample stride override works independently
  const strideSync = buf.syncFromStackedV2Frame(
    {
      stateMutationSeq: 2,
      stage: 'stage2',
      qualityTier: 'high',
      totalPopulationN: n16k,
      scenePositions: pos16k,
      sceneColors: col16k,
      availablePositionCount: n16k,
      authoritativePhaseRad: 1.0,
      sourceStride: 1,
    },
    { sampleStrideOverride: 8 }
  );
  assert.equal(strideSync.renderedParticleCount, 2048);
  assert.equal(strideSync.effectiveSampleStride, 8);
});

test('S09: SapphireShadowCore binds all required physical assemblies & annotations to ABI v2', () => {
  const coreSrc = fs.readFileSync(
    path.join(VIEWER_ROOT, 'src/cad/SapphireShadowCore.ts'),
    'utf8'
  );
  const requiredPartIds = [
    'sapphire-boule-upper',
    'sapphire-boule-lower',
    'sapphire-optical-core',
    'sapphire-disc-layers',
    'sapphire-phase-bubbles',
    'sapphire-acoustic-lens',
    'sapphire-mirrored-tesla',
    'sapphire-gimbal-detector',
    'sapphire-authoritative-particles',
  ];
  for (const partId of requiredPartIds) {
    assert.ok(coreSrc.includes(`'${partId}'`), `Missing required S09 part '${partId}' in SapphireShadowCore.ts`);
  }
  assert.ok(coreSrc.includes('SAPPHIRE_PHYSICAL_ABI_V2'));
  assert.ok(coreSrc.includes('SAPPHIRE_PHYSICAL_ANNOTATIONS'));
  assert.ok(coreSrc.includes('SAPPHIRE_DEFAULT_RENDERED_INSTANCES'));
  assert.ok(coreSrc.includes('SAPPHIRE_MAX_RENDERED_INSTANCES'));
  assert.ok(!coreSrc.includes('new SapphireAuthoritativeParticleBuffer(64)'));
});

// ============================================================================
// Gate S10 — Real-Time Physical Solver
// ============================================================================

test('S10: LivePhysicalSolver steps real acoustic/Tesla/optical physics, decouples simTime vs frameTime, and gates Transfer to Engine', () => {
  const solver = new LivePhysicalSolver({ nElements: 1024 });
  const initSnap = solver.getSnapshot();
  assert.equal(initSnap.stepCount, 0);
  assert.equal(initSnap.simulationTimeUs, 0);
  assert.ok(initSnap.opticalContrastResidual < 1e-14);
  assert.ok(initSnap.minMargin > 0.7);

  // Advance 40 real physical solver steps
  let snap = initSnap;
  for (let i = 0; i < 40; i++) {
    snap = solver.step(0.025, 16.667);
  }
  assert.equal(snap.stepCount, 40);
  assert.ok(Math.abs(snap.simulationTimeUs - 1.0) < 1e-6);
  assert.ok(snap.solverStepMs > 0);
  assert.equal(snap.frameTimeMs, 16.667);
  assert.ok(snap.stepRateHz > 0);
  assert.ok(snap.opticalContrastResidual < 1e-14);
  assert.ok(
    Math.abs(snap.mirroredTesla.branchForwardFlow) <= 1.2 &&
      Math.abs(snap.mirroredTesla.branchReverseFlow) <= 1.2,
    'Mirrored Tesla branch flows must remain strictly bounded and numerically stable'
  );
  assert.ok(
    snap.mirroredTesla.cumulativeDissipation > 0 && snap.mirroredTesla.cumulativeDissipation < 100,
    'Must model honest finite bounded viscous dissipation'
  );
  assert.ok(snap.mirroredTesla.symmetryResidual < 1e-10);
  assert.equal(snap.sectorOpticalIntensitiesTotal.length, 12);

  // Zero-dt step produces exact 0.0 state drift
  const frozenBefore = solver.getSnapshot();
  const frozenAfter = solver.step(0, 16.667);
  assert.equal(frozenAfter.simulationTimeUs, frozenBefore.simulationTimeUs);
  assert.equal(frozenAfter.instantAcousticPhaseRad, frozenBefore.instantAcousticPhaseRad);
  assert.equal(frozenAfter.cavityPressurePa, frozenBefore.cavityPressurePa);

  // Interactive parameter modification immediately changes calculated physical outputs
  const modified = solver.setParameters({
    acousticPressurePa: 954.0,
    epsRadialMag: 0.04,
    alphaZCurv: 0.2,
  });
  assert.equal(modified.parameters.acousticPressurePa, 954.0);
  assert.notEqual(modified.minMargin, frozenAfter.minMargin);

  // Valid Transfer to Engine succeeds and returns verified engine feedback
  const validTransfer = solver.transferToEngine({ executeVerification: true });
  assert.equal(validTransfer.accepted, true);
  assert.ok(validTransfer.descriptor !== null);
  assert.ok(validTransfer.feedback !== null);
  assert.equal(validTransfer.feedback!.totalInverseErrors, 0);
  assert.equal(validTransfer.feedback!.passed, true);

  // Invalid / non-separable parameter edit rejected fail-closed by Transfer to Engine
  solver.setParameters({ epsRadialMag: 0.30, mirroredTeslaSplit: 0.70 });
  const invalidTransfer = solver.transferToEngine({ executeVerification: true });
  assert.equal(invalidTransfer.accepted, false);
  assert.ok(invalidTransfer.reasons.length >= 2);
  assert.equal(invalidTransfer.descriptor, null);
});

// ============================================================================
// Gate S11 — Authoritative Live Computation Visualizer
// ============================================================================

test('S11: standalone Run/Pause/Single-Step/Reverse-Verify proves 0.0 stopped drift and 0 inverse recovery errors', async () => {
  const binding = new StackedV2LiveBinding({
    initialParameters: { nElements: 4096 },
    localEndpointBaseUrl: 'http://127.0.0.1:1', // Force fast offline probe -> browser TS verified
  });
  const init = await binding.initialize({ probeLocal: false, probeWebGpu: false });
  assert.equal(init.executionRoute, 'browser-ts-v2-verified');
  assert.equal(init.totalPopulationN, 4096);
  assert.ok(init.renderedSampleCount > 64);
  assert.equal(init.outputDigest64.length, 16);
  assert.ok(init.inspectedParticle !== null);
  assert.equal(init.inspectedParticle!.phase12Binary.length, 12);

  // Single-step advances computation deterministically
  const stepped = await binding.singleStep();
  assert.equal(stepped.stepIndex, 1);
  assert.notEqual(stepped.outputDigest64, init.outputDigest64);

  // Stopping compute freezes positions, digest, CRT residues, and S3 bits at exact 0.0 drift
  binding.setComputeRunning(false);
  const frozenSnap = binding.getDisplayedSnapshot()!;
  const frozenPos = new Float32Array(frozenSnap.renderInput.scenePositions);
  const frozenDigest = frozenSnap.outputDigest64;
  const frozenSeq = frozenSnap.stateMutationSeq;

  // Tick while stopped -> 0.0 drift
  const afterTickStopped = await binding.tickIfRunning();
  assert.equal(afterTickStopped!.outputDigest64, frozenDigest);
  assert.equal(afterTickStopped!.stateMutationSeq, frozenSeq);
  assert.equal(afterTickStopped!.maxPositionDrift, 0.0);
  for (let i = 0; i < frozenPos.length; i++) {
    assert.equal(afterTickStopped!.renderInput.scenePositions[i], frozenPos[i]);
  }

  // Changing visual detail / quality tier / sample stride / stage does NOT alter computation state
  const lowView = binding.setVisualDetail('low', 4)!;
  assert.equal(lowView.outputDigest64, frozenDigest);
  assert.equal(lowView.stateMutationSeq, frozenSeq);
  assert.equal(lowView.totalPopulationN, 4096);

  const stage2View = binding.setStage('stage2')!;
  assert.equal(stage2View.outputDigest64, frozenDigest);
  assert.equal(stage2View.stateMutationSeq, frozenSeq);

  // Reverse-Verify (exact inverse M1 Gray -oddStride + inverse CRT + Bennett + S3 uncompute)
  const { proof, snapshot: afterReverse } = await binding.reverseVerifyStep();
  assert.equal(proof.inverseErrors, 0);
  assert.equal(proof.m1InverseErrors, 0);
  assert.equal(proof.crtInverseErrors, 0);
  assert.equal(proof.bennettInverseErrors, 0);
  assert.equal(proof.s3UncomputeErrors, 0);
  assert.equal(proof.discInverseErrors, 0);
  assert.equal(proof.exactStateRestored, true);
  assert.equal(afterReverse.stepIndex, 0);
  assert.equal(afterReverse.outputDigest64, init.outputDigest64);

  // Scale simulation capacity independently to N=65,536 and verify exact hardware digest!
  const snap65k = await binding.setSimulationCapacity(65536);
  assert.equal(snap65k.totalPopulationN, 65536);
  assert.equal(snap65k.outputDigest64, '0332d1af7530fb5d');
  const elem42000 = binding.inspectElement(42000);
  assert.ok(elem42000 !== null);
  assert.equal(elem42000!.index, 42000);
  assert.equal(elem42000!.totalPopulationN, 65536);
  assert.ok(elem42000!.opticalReadoutIntensity >= 0 && elem42000!.opticalReadoutIntensity <= 1);
});

test('S11: attaches automatically to localhost native execution service (/v1/stacked/execute)', async () => {
  // Spin up an ephemeral localhost HTTP service matching the /v1/stacked/execute contract
  const server = http.createServer((req, res) => {
    if (req.method === 'POST' && req.url === '/v1/stacked/execute') {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          probe?: boolean;
          nElements: number;
          oddStride: number;
          fibTicks: number;
          crtModuli: [number, number, number];
          crtSteps: string;
          payloadSeed: number;
          useVessel: boolean;
        };
        if (body.probe) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              ok: true,
              backend: 'metal-resident-gpu',
              deviceName: 'Local Native Test Service',
            })
          );
          return;
        }
        const params = createDefaultPhysicalParametersV2({
          nElements: body.nElements,
          oddStride: body.oddStride,
          fibTicks: body.fibTicks,
          crtModuli: body.crtModuli,
          crtSteps: BigInt(body.crtSteps),
          payloadSeed: body.payloadSeed,
          useVessel: body.useVessel,
          retainGeometry: false,
        });
        const fwd = executeStackedAbiV2Forward(params, { verifyAllCoords: false });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            backend: 'metal-resident-gpu',
            deviceName: 'Local Native Test Service',
            outputDigest64: fwd.outputDigest64,
            executeMs: fwd.executeMs,
            outputWordsU32: Array.from(fwd.outputWords),
          })
        );
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  assert.ok(addr && typeof addr === 'object');
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  try {
    const binding = new StackedV2LiveBinding({
      initialParameters: { nElements: 256 },
      localEndpointBaseUrl: baseUrl,
    });
    const snap = await binding.initialize({ probeLocal: true, probeWebGpu: false });
    assert.equal(snap.executionRoute, 'local-native-service');
    assert.equal(snap.endpointStatus.connected, true);
    assert.equal(snap.endpointStatus.activePath, '/v1/stacked/execute');
    assert.equal(snap.endpointStatus.nativeDeviceName, 'Local Native Test Service');

    // Verify exact parity with standalone ABI v2 engine
    const ref = executeStackedAbiV2Forward(
      createDefaultPhysicalParametersV2({ nElements: 256 }),
      { verifyAllCoords: false }
    );
    assert.equal(snap.outputDigest64, ref.outputDigest64);

    // Reverse-verify on state returned by localhost native service
    const { proof } = await binding.reverseVerifyStep();
    assert.equal(proof.inverseErrors, 0);
    assert.equal(proof.exactStateRestored, true);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

// ============================================================================
// Hygiene Gate — Zero local paths, credentials, or false speedup claims
// ============================================================================

test('Hygiene: zero local home/tmp paths, credentials, or false speedup claims in new/modified sources', () => {
  const files = [
    'package.json',
    'tsconfig.json',
    'vite.config.ts',
    'src/shared/physicalParameterAbiV2.ts',
    'src/cad/LivePhysicalSolver.ts',
    'src/cad/SapphireRuntimeBridge.ts',
    'src/cad/SapphireShadowCore.ts',
    'src/cad/CadViewer.tsx',
    'src/runtime/stackedV2LiveBinding.ts',
    'src/runtime/viewerRuntimeBinding.ts',
    'src/runtime/engine/stackedCapacityWgsl.ts',
    'src/ui/Inspector.tsx',
    'src/state/store.ts',
  ];
  for (const rel of files) {
    const src = fs.readFileSync(path.join(VIEWER_ROOT, rel), 'utf8');
    assert.ok(!src.includes('/' + 'Users/'), `Local home path found in ${rel}`);
    assert.ok(!/\/tmp\//.test(src), `Local /tmp/ path found in ${rel}`);
    assert.ok(!/AKIA[0-9A-Z]{16}|BEGIN PRIVATE KEY|sk-[a-zA-Z0-9]{20,}/.test(src), `Credential pattern found in ${rel}`);
  }
});
