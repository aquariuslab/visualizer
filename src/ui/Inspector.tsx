import { useEffect, useState } from 'react';
import {
  stackedV2LiveBinding,
  viewerRuntimeBinding,
  type StackedV2LiveSnapshot,
  type ViewerProjectionFrame,
} from '../runtime/viewerRuntimeBinding';
import {
  livePhysicalSolver,
  type LivePhysicalSolverSnapshot,
} from '../cad/LivePhysicalSolver';
import { prototypeLiveMachine } from '../cad/PrototypeLiveMachine';
import { SAPPHIRE_SIMULATION_CAPACITY_PRESETS } from '../cad/SapphireRuntimeBridge';
import { SAPPHIRE_PHYSICAL_ANNOTATIONS } from '../cad/SapphireShadowCore';
import {
  COMPUTE_ACTIVE_RENDER_PAUSED_NOTE,
  COMPUTE_STOPPED_NOTE,
  PROJECTION_BOUNDARY_NOTE,
} from './AquariusTerminal';
import { useAquariusStore, type QualityTier, type VisualizerEngineMode } from '../state/store';
import { ExploreControls } from './ControlBar';

/**
 * Gates S09 / S10 / S11 Interactive Physical Solver & Authoritative Live Computation Inspector.
 *
 * Collapsed by default (`I` key) to preserve canvas negative space.
 * Connects directly to:
 *   - Shared `aquarius.physical-geometry-abi.v2` parameters (`LivePhysicalSolver`),
 *   - Live ABI v2 computation (`stackedV2LiveBinding` via localhost native service, WebGPU, or verified TS),
 *   - Optional RV32 compatibility mode (`viewerRuntimeBinding`).
 */
export function Inspector() {
  const inspectorOpen = useAquariusStore((s) => s.inspectorOpen);
  const toggleInspector = useAquariusStore((s) => s.toggleInspector);
  const tier = useAquariusStore((s) => s.tier);
  const setTier = useAquariusStore((s) => s.setTier);
  const renderBackend = useAquariusStore((s) => s.backend);
  const fps = useAquariusStore((s) => s.fps);
  const computeRunning = useAquariusStore((s) => s.computeRunning);
  const renderPaused = useAquariusStore((s) => s.renderPaused);
  const setComputeRunning = useAquariusStore((s) => s.setComputeRunning);
  const setRenderPaused = useAquariusStore((s) => s.setRenderPaused);
  const sapphireStage = useAquariusStore((s) => s.sapphireStage);
  const setSapphireStage = useAquariusStore((s) => s.setSapphireStage);
  const sectionEnabled = useAquariusStore((s) => s.sectionEnabled);
  const setSectionEnabled = useAquariusStore((s) => s.setSectionEnabled);
  const visualizerEngineMode = useAquariusStore((s) => s.visualizerEngineMode);
  const setVisualizerEngineMode = useAquariusStore((s) => s.setVisualizerEngineMode);
  const simulationCapacityN = useAquariusStore((s) => s.simulationCapacityN);
  const setSimulationCapacityN = useAquariusStore((s) => s.setSimulationCapacityN);
  const visualSampleStrideOverride = useAquariusStore((s) => s.visualSampleStrideOverride);
  const setVisualSampleStrideOverride = useAquariusStore((s) => s.setVisualSampleStrideOverride);
  const selectedParticleIndex = useAquariusStore((s) => s.selectedParticleIndex);
  const setSelectedParticleIndex = useAquariusStore((s) => s.setSelectedParticleIndex);
  const localNativeEndpoint = useAquariusStore((s) => s.localNativeEndpoint);
  const setLocalNativeEndpoint = useAquariusStore((s) => s.setLocalNativeEndpoint);

  const [frame, setFrame] = useState<ViewerProjectionFrame | null>(() =>
    viewerRuntimeBinding.getDisplayedFrame()
  );
  const [v2Snap, setV2Snap] = useState<StackedV2LiveSnapshot | null>(() =>
    stackedV2LiveBinding.getDisplayedSnapshot()
  );
  const [solverSnap, setSolverSnap] = useState<LivePhysicalSolverSnapshot>(() =>
    livePhysicalSolver.getSnapshot()
  );
  const [transferNotice, setTransferNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!inspectorOpen) return;
    const unsubRv32 = viewerRuntimeBinding.subscribeFrame(setFrame);
    const unsubV2 = stackedV2LiveBinding.subscribe(setV2Snap);
    const unsubSolver = livePhysicalSolver.subscribe(setSolverSnap);
    return () => {
      unsubRv32();
      unsubV2();
      unsubSolver();
    };
  }, [inspectorOpen]);

  if (!inspectorOpen) return null;

  const handleToggleCompute = () => {
    const next = !computeRunning;
    setComputeRunning(next);
    void prototypeLiveMachine.setComputeRunning(next);
  };

  const handleToggleRenderPause = () => {
    const next = !renderPaused;
    setRenderPaused(next);
    void prototypeLiveMachine.setRenderPaused(next);
  };

  const handleSingleStep = () => {
    livePhysicalSolver.step(0.025, 16.667);
    if (visualizerEngineMode === 'stacked-v2') {
      void stackedV2LiveBinding.singleStep();
    } else if (viewerRuntimeBinding.isBooted()) {
      void viewerRuntimeBinding.tickCompute(1);
    }
  };

  const handleReverseVerify = () => {
    void stackedV2LiveBinding.reverseVerifyStep().then(({ proof }) => {
      setTransferNotice(
        `Reverse-Verify step ${proof.verifiedAtStep}: inverseErrors=${proof.inverseErrors} (M1=${proof.m1InverseErrors}, CRT=${proof.crtInverseErrors}, S3=${proof.s3UncomputeErrors}, Bennett=${proof.bennettInverseErrors}) in ${proof.inverseMs} ms`
      );
    });
  };

  const handleQualityTier = (next: QualityTier) => {
    setTier(next, true);
    stackedV2LiveBinding.setVisualDetail(next, visualSampleStrideOverride);
    viewerRuntimeBinding.setQualityTier(next);
  };

  const handleStrideChange = (stride: number | null) => {
    setVisualSampleStrideOverride(stride);
    stackedV2LiveBinding.setVisualDetail(tier, stride);
  };

  const handleCapacityChange = (n: number) => {
    setSimulationCapacityN(n);
    livePhysicalSolver.setParameters({ nElements: n });
    void stackedV2LiveBinding.setSimulationCapacity(n).then((snap) => {
      livePhysicalSolver.recordEngineFeedback(snap.feedback);
    });
  };

  const handleStage = (stage: 'stage1' | 'stage2') => {
    setSapphireStage(stage);
    stackedV2LiveBinding.setStage(stage);
    void viewerRuntimeBinding.setStage(stage);
  };

  const handleEngineMode = (next: VisualizerEngineMode) => {
    setVisualizerEngineMode(next);
  };

  const handleAttachLocalEndpoint = () => {
    stackedV2LiveBinding.setLocalEndpointBaseUrl(localNativeEndpoint);
    void stackedV2LiveBinding.probeLocalNativeService(400).then((st) => {
      setTransferNotice(
        st.connected
          ? `Attached live to local native daemon at ${st.endpointBaseUrl}${st.activePath} (${st.nativeDeviceName})`
          : `Local service at ${st.endpointBaseUrl} unavailable (${st.lastError ?? 'offline'}); running browser ABI v2 engine`
      );
    });
  };

  const handleTransferToEngine = () => {
    const res = livePhysicalSolver.transferToEngine({ executeVerification: true });
    if (!res.accepted) {
      setTransferNotice(`Transfer rejected (fail-closed): ${res.reasons.join(' ')}`);
      return;
    }
    void stackedV2LiveBinding
      .applyParameters(livePhysicalSolver.getParameters())
      .then((applied) => {
        if (applied.accepted && applied.snapshot) {
          livePhysicalSolver.recordEngineFeedback(applied.snapshot.feedback);
          setTransferNotice(
            `Transferred to ABI v2 engine: N=${applied.snapshot.totalPopulationN}, digest=${applied.snapshot.outputDigest64}, minMargin=${solverSnap.minMargin.toFixed(4)}`
          );
        } else {
          setTransferNotice(`Engine rejected parameters: ${applied.reasons.join(' ')}`);
        }
      });
  };

  const computeLabel =
    visualizerEngineMode === 'stacked-v2'
      ? v2Snap
        ? `${v2Snap.executionRoute} (${v2Snap.deviceName})`
        : 'stacked-v2 (initializing)'
      : frame
        ? frame.isHardwareGpuCompute
          ? `${frame.computeBackend} (hardware WebGPU: ${frame.deviceName})`
          : frame.isSoftwareWebGpuFallback
            ? `${frame.computeBackend} (software WebGPU fallback: ${frame.deviceName})`
            : `${frame.computeBackend} (CPU FP32 host-typed-array)`
        : 'cpu-fp32-particle (CPU FP32 host-typed-array)';

  const inspected = v2Snap?.inspectedParticle ?? null;
  const p = solverSnap.parameters;

  return (
    <aside
      className="aq-inspector"
      aria-label="Single visual computer and physical solver inspector"
      data-r08-inspector
      data-s11-inspector
    >
      <div className="aq-insp-head">
        <span className="aq-insp-title">Sapphire Core · ABI v2 Live Visualizer</span>
        <button
          type="button"
          className="aq-insp-close"
          onClick={toggleInspector}
          aria-label="Close inspector"
        >
          ×
        </button>
      </div>

      <div className="aq-insp-body">
        <ExploreControls />
        <section className="aq-insp-sec" aria-label="Authoritative computation state">
          <div className="aq-insp-actions" role="group" aria-label="Execution engine mode">
            <button
              type="button"
              aria-pressed={visualizerEngineMode === 'stacked-v2'}
              onClick={() => handleEngineMode('stacked-v2')}
            >
              ABI v2 Live
            </button>
            <button
              type="button"
              aria-pressed={visualizerEngineMode === 'rv32-compat'}
              onClick={() => handleEngineMode('rv32-compat')}
            >
              RV32 Compat
            </button>
          </div>
          <div className="aq-insp-row">
            <span>Compute backend</span>
            <span data-inspector-compute-backend>{computeLabel}</span>
          </div>
          <div className="aq-insp-row">
            <span>Render / FPS</span>
            <span>
              {renderBackend} · {Math.round(fps)} fps
            </span>
          </div>
          <div className="aq-insp-row">
            <span>Solver rate / step</span>
            <span data-inspector-solver-rate>
              {solverSnap.stepRateHz.toFixed(1)} Hz · {solverSnap.solverStepMs.toFixed(3)} ms (frame{' '}
              {solverSnap.frameTimeMs.toFixed(1)} ms)
            </span>
          </div>
          <div className="aq-insp-row">
            <span>Sim time (us)</span>
            <span>{solverSnap.simulationTimeUs.toFixed(4)} us</span>
          </div>
          <div className="aq-insp-row">
            <span>Population (rendered / N)</span>
            <span data-inspector-population>
              {v2Snap
                ? `${v2Snap.renderedSampleCount.toLocaleString()} / ${v2Snap.totalPopulationN.toLocaleString()} (stride ${v2Snap.effectiveSampleStride})`
                : `${simulationCapacityN.toLocaleString()}`}
            </span>
          </div>
          <div className="aq-insp-row">
            <span>Live outputDigest64</span>
            <span data-inspector-digest>{v2Snap?.outputDigest64 ?? 'pending'}</span>
          </div>
          <div className="aq-insp-row">
            <span>Structural bits + S3</span>
            <span>
              {v2Snap
                ? `${v2Snap.structuralDiscVesselBits} b + ${v2Snap.independentPhaseChannels} ch`
                : '61.585 b + 12 ch'}
            </span>
          </div>
          <div className="aq-insp-row">
            <span>CRT depth (represented)</span>
            <span>{v2Snap?.crtDepthRepresented ?? '1000000000000000'}</span>
          </div>
          <div className="aq-insp-row">
            <span>Inverse verify</span>
            <span data-inspector-inverse>
              {v2Snap?.lastInverseProof
                ? `${v2Snap.lastInverseProof.inverseErrors} errors (step ${v2Snap.lastInverseProof.verifiedAtStep})`
                : 'ready'}
            </span>
          </div>
          {visualizerEngineMode === 'rv32-compat' && (
            <>
              <div className="aq-insp-row">
                <span>Schedule</span>
                <span data-inspector-schedule>
                  {frame?.schedule
                    ? `${frame.schedule.scheduleMode} · ${frame.schedule.combBarriersPerCycle}/${frame.schedule.baselineRawBarriers} (${frame.schedule.barrierReductionVs503}×) · wg=${frame.schedule.workgroupSize}`
                    : 'levelized-nand · 503/503'}
                </span>
              </div>
              <div className="aq-insp-row">
                <span>A18(c) parity</span>
                <span data-inspector-parity>
                  {frame
                    ? `${frame.parity.wordsChecked} words · ${frame.parity.bitMismatches} mismatches`
                    : 'awaiting cold boot'}
                </span>
              </div>
            </>
          )}
          <p className="aq-insp-note">
            {!computeRunning
              ? COMPUTE_STOPPED_NOTE
              : renderPaused
                ? COMPUTE_ACTIVE_RENDER_PAUSED_NOTE
                : PROJECTION_BOUNDARY_NOTE}
          </p>
        </section>

        <section className="aq-insp-sec" aria-label="Execution controls">
          <div className="aq-insp-actions">
            <button type="button" onClick={handleToggleCompute} data-toggle-compute>
              {computeRunning ? 'stop compute' : 'run compute'}
            </button>
            <button type="button" onClick={handleToggleRenderPause} data-toggle-render>
              {renderPaused ? 'resume render' : 'pause render'}
            </button>
            <button type="button" onClick={handleSingleStep} data-single-step>
              single step
            </button>
            <button type="button" onClick={handleReverseVerify} data-reverse-verify>
              reverse-verify
            </button>
          </div>

          <div className="aq-insp-slider-row">
            <label htmlFor="aq-local-endpoint">Local daemon</label>
            <input
              id="aq-local-endpoint"
              type="text"
              value={localNativeEndpoint}
              onChange={(e) => setLocalNativeEndpoint(e.target.value)}
              style={{ width: 135, fontSize: 10.5 }}
            />
            <button type="button" onClick={handleAttachLocalEndpoint}>
              attach
            </button>
          </div>
        </section>

        <section className="aq-insp-sec" aria-label="Adaptive capacity and visual detail">
          <div className="aq-insp-row">
            <span>Simulation Capacity N</span>
            <span>{simulationCapacityN.toLocaleString()}</span>
          </div>
          <div className="aq-insp-actions" role="group" aria-label="Simulation capacity presets">
            {SAPPHIRE_SIMULATION_CAPACITY_PRESETS.map((n) => (
              <button
                key={n}
                type="button"
                aria-pressed={simulationCapacityN === n}
                onClick={() => handleCapacityChange(n)}
              >
                {n >= 1024 ? `${n / 1024}k` : `${n}`}
              </button>
            ))}
          </div>

          <div className="aq-insp-actions" role="group" aria-label="Sapphire stage">
            <button
              type="button"
              aria-pressed={sapphireStage === 'stage1'}
              onClick={() => handleStage('stage1')}
            >
              Stage 1 (10.5 mm)
            </button>
            <button
              type="button"
              aria-pressed={sapphireStage === 'stage2'}
              onClick={() => handleStage('stage2')}
            >
              Stage 2 (850 um SLE)
            </button>
            <button
              type="button"
              aria-pressed={sectionEnabled}
              onClick={() => setSectionEnabled(!sectionEnabled)}
            >
              {sectionEnabled ? 'cutaway on' : 'cutaway off'}
            </button>
          </div>

          <div className="aq-insp-actions" role="group" aria-label="Visual quality tier">
            {(['low', 'medium', 'high'] as const).map((q) => (
              <button
                key={q}
                type="button"
                aria-pressed={tier === q}
                onClick={() => handleQualityTier(q)}
              >
                {q}
              </button>
            ))}
            {[null, 1, 4, 16].map((st) => (
              <button
                key={String(st)}
                type="button"
                aria-pressed={visualSampleStrideOverride === st}
                onClick={() => handleStrideChange(st)}
              >
                {st === null ? 'auto stride' : `1:${st}`}
              </button>
            ))}
          </div>
        </section>

        {inspected && (
          <section className="aq-insp-sec" aria-label="Decoded particle and S3 inspector">
            <div className="aq-insp-slider-row">
              <label htmlFor="aq-particle-idx">Inspect particle</label>
              <input
                id="aq-particle-idx"
                type="number"
                min={0}
                max={Math.max(0, (v2Snap?.totalPopulationN ?? 64) - 1)}
                value={selectedParticleIndex}
                onChange={(e) => {
                  const idx = Number(e.target.value) || 0;
                  setSelectedParticleIndex(idx);
                  stackedV2LiveBinding.setSelectedParticleIndex(idx);
                }}
                style={{ width: 88, fontSize: 10.5 }}
              />
            </div>
            <div className="aq-insp-row">
              <span>12-ch S3 phase bits</span>
              <span data-inspector-phase12>
                {inspected.phase12Binary} ({inspected.phase12Hex})
              </span>
            </div>
            <div className="aq-insp-row">
              <span>CRT (z / rho / phi / v)</span>
              <span>
                {inspected.z} / {inspected.rho} / {inspected.phi} / v{inspected.vessel}
              </span>
            </div>
            <div className="aq-insp-row">
              <span>Stage 1 pos (mm)</span>
              <span>
                ({inspected.stage1PositionMm.x}, {inspected.stage1PositionMm.y},{' '}
                {inspected.stage1PositionMm.z})
              </span>
            </div>
            <div className="aq-insp-row">
              <span>Stage 2 pos (um)</span>
              <span>
                ({inspected.stage2PositionUm.x}, {inspected.stage2PositionUm.y},{' '}
                {inspected.stage2PositionUm.z})
              </span>
            </div>
            <div className="aq-insp-row">
              <span>Optical readout I(dphi)</span>
              <span>
                {inspected.opticalReadoutIntensity.toFixed(4)} (dphi=
                {inspected.opticalPhaseDeltaRad.toFixed(3)} rad)
              </span>
            </div>
          </section>
        )}

        <section className="aq-insp-sec" aria-label="Real-time physical solver controls">
          <div className="aq-insp-slider-row">
            <label htmlFor="aq-ac-pressure">Acoustic P ({p.acousticPressurePa.toFixed(0)} Pa)</label>
            <input
              id="aq-ac-pressure"
              type="range"
              className="aq-insp-range"
              min={0}
              max={1500}
              step={10}
              value={p.acousticPressurePa}
              onChange={(e) =>
                livePhysicalSolver.setParameters({ acousticPressurePa: Number(e.target.value) })
              }
            />
          </div>
          <div className="aq-insp-slider-row">
            <label htmlFor="aq-ac-phase">
              Phase ({solverSnap.instantAcousticPhaseRad.toFixed(2)} rad)
            </label>
            <input
              id="aq-ac-phase"
              type="range"
              className="aq-insp-range"
              min={0}
              max={6.28}
              step={0.05}
              value={solverSnap.instantAcousticPhaseRad}
              onChange={(e) =>
                livePhysicalSolver.setParameters({ acousticPhaseRad: Number(e.target.value) })
              }
            />
          </div>
          <div className="aq-insp-slider-row">
            <label htmlFor="aq-lens-curv">Lens curv ({p.alphaZCurv.toFixed(3)})</label>
            <input
              id="aq-lens-curv"
              type="range"
              className="aq-insp-range"
              min={0}
              max={0.5}
              step={0.01}
              value={p.alphaZCurv}
              onChange={(e) =>
                livePhysicalSolver.setParameters({ alphaZCurv: Number(e.target.value) })
              }
            />
          </div>
          <div className="aq-insp-slider-row">
            <label htmlFor="aq-rad-mag">Radial mag ({p.epsRadialMag.toFixed(3)})</label>
            <input
              id="aq-rad-mag"
              type="range"
              className="aq-insp-range"
              min={-0.14}
              max={0.14}
              step={0.005}
              value={p.epsRadialMag}
              onChange={(e) =>
                livePhysicalSolver.setParameters({ epsRadialMag: Number(e.target.value) })
              }
            />
          </div>
          <div className="aq-insp-slider-row">
            <label htmlFor="aq-tesla-split">Tesla split ({p.mirroredTeslaSplit.toFixed(3)})</label>
            <input
              id="aq-tesla-split"
              type="range"
              className="aq-insp-range"
              min={0.4}
              max={0.6}
              step={0.005}
              value={p.mirroredTeslaSplit}
              onChange={(e) =>
                livePhysicalSolver.setParameters({ mirroredTeslaSplit: Number(e.target.value) })
              }
            />
          </div>

          <div className="aq-insp-row">
            <span>Decode margin (minMargin)</span>
            <span data-inspector-min-margin>{solverSnap.minMargin.toFixed(4)}</span>
          </div>
          <div className="aq-insp-row">
            <span>Optical contrast residual</span>
            <span>{solverSnap.opticalContrastResidual.toExponential(2)}</span>
          </div>
          <div className="aq-insp-row">
            <span>Tesla net / dissipation</span>
            <span>
              {solverSnap.mirroredTesla.netVolumeBalance.toExponential(2)} /{' '}
              {solverSnap.mirroredTesla.cumulativeDissipation.toFixed(3)}
            </span>
          </div>
          <div className="aq-insp-row">
            <span>Separability</span>
            <span>{solverSnap.separability.valid ? 'VALID' : 'REJECTED (fail-closed)'}</span>
          </div>
          <div className="aq-insp-actions">
            <button
              type="button"
              onClick={() => livePhysicalSolver.setParameters({ useVessel: !p.useVessel })}
              aria-pressed={p.useVessel}
            >
              {p.useVessel ? '12-vessel on' : '12-vessel off'}
            </button>
            <button type="button" onClick={handleTransferToEngine} data-transfer-to-engine>
              Transfer to Engine
            </button>
          </div>
          {(transferNotice || solverSnap.lastTransferStatus) && (
            <p className="aq-insp-note" data-transfer-status>
              {transferNotice ?? solverSnap.lastTransferStatus?.message}
            </p>
          )}
        </section>

        <section className="aq-insp-sec" aria-label="Physical prototype annotations">
          {SAPPHIRE_PHYSICAL_ANNOTATIONS.slice(0, 3).map((ann) => (
            <div key={ann.partId} className="aq-insp-row">
              <span>{ann.label}</span>
              <span>{ann.dimensions}</span>
            </div>
          ))}
        </section>
      </div>
    </aside>
  );
}
