import { useEffect, useMemo, useRef, useState } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { createSectionUniforms } from '../scene/Materials';
import {
  ExplodeSpring,
  computeCadLayerExplode,
  computeSapphireLayerExplode,
  type SapphireExplodeLayer,
} from '../scene/ExplodeSystem';
import { useAquariusStore } from '../state/store';
import {
  AQUARIUS_BENCHTOP_PARAMS,
  AQUARIUS_SAPPHIRE_PARAMS,
  BUNDLED_BENCH_LEDGER,
  loadLiveBenchLedger,
} from './benchLedger';
import { createCadStudioEnvironment } from './CadMaterials';
import { createCadPostFX, type CadPostFXController } from './CadPostFX';
import { CadLightRig, CadPlinth } from './CadStage';
import { buildAquariusDeviceCad, type PmmaBenchtopApi } from './StandinChipset';
import {
  buildSapphireShadowCoreCad,
  type SapphireShadowCoreApi,
} from './SapphireShadowCore';
import {
  livePhysicalSolver,
  type LivePhysicalSolverSnapshot,
} from './LivePhysicalSolver';
import {
  prototypeLiveMachine,
  type PrototypeLiveSnapshot,
} from './PrototypeLiveMachine';
import type { SapphireBufferSyncResult } from './SapphireRuntimeBridge';
import {
  stackedV2LiveBinding,
  viewerRuntimeBinding,
  type StackedV2LiveSnapshot,
  type ViewerProjectionFrame,
} from '../runtime/viewerRuntimeBinding';
import type {
  BenchLedgerSnapshot,
  CadAssemblyData,
  CadGateView,
  CadHardwareKind,
  CadPartNode,
  SapphireStageKind,
} from './types';

/**
 * A stacked-v2 frame whose every projected coordinate is exactly 0 carries no drawable geometry
 * (observed on the browser-webgpu-v2 route, where the coordinate readback arrives zeroed). Such a
 * frame would collapse every particle into the beam axis, so the viewer draws the other live
 * authoritative source (the RV32 machine frame) instead. The engine and its buffers are untouched.
 */
function usableStackedSnapshot(
  snap: StackedV2LiveSnapshot | null | undefined
): StackedV2LiveSnapshot | null {
  if (!snap) return null;
  const p = snap.renderInput.scenePositions;
  for (let i = 0; i < p.length; i += 3) {
    if (p[i] !== 0 || p[i + 1] !== 0 || p[i + 2] !== 0) return snap;
  }
  return null;
}

function smoothGlide(t: number): number {
  const u = Math.max(0, Math.min(1, t));
  return u * u * u * u * (35 - 84 * u + 70 * u * u - 20 * u * u * u);
}

/**
 * Museum-grade camera framing for the Aquarius 240 x 80 mm physical benchtop prototype
 * across Overview (All) and Gates G1..G4, with automatic pullback scaling when exploded.
 */
export function getCadGatePose(
  gate: CadGateView,
  aspect: number,
  explodeAmount = 0
): { position: THREE.Vector3; target: THREE.Vector3 } {
  const portraitScale =
    aspect < 0.78 ? Math.max(1.58, 1.10 / Math.max(0.38, aspect)) : aspect < 1.15 ? 1.18 : 1.0;
  const P = AQUARIUS_BENCHTOP_PARAMS;
  const S = P.mmToScene;
  const rRing = P.rRingMm * S; // 2.25
  const triAng = THREE.MathUtils.degToRad(P.angTriodosDeg);
  const triX = P.rTriodosMm * S * Math.cos(triAng);
  const triZ = -P.rTriodosMm * S * Math.sin(triAng);

  const expState = computeCadLayerExplode(explodeAmount);
  // Extra breathing room when the stack opens so the full exploded column never touches an edge
  const pull = expState.cameraPullback * (1 + 0.05 * expState.explode);
  const yCenterShift = -0.1 * expState.explode;

  switch (gate) {
    case 'G1':
      return {
        position: new THREE.Vector3(
          rRing + 2.45 * portraitScale * pull,
          1.25 * portraitScale * pull,
          2.75 * portraitScale * pull
        ),
        target: new THREE.Vector3(rRing * 0.92, -0.15 + yCenterShift, 0.0),
      };
    case 'G2':
      return {
        position: new THREE.Vector3(
          triX + 2.75 * portraitScale * pull,
          2.45 * portraitScale * pull,
          triZ + 3.25 * portraitScale * pull
        ),
        target: new THREE.Vector3(triX * 0.82, -0.05 + yCenterShift, triZ * 0.82),
      };
    case 'G3':
      return {
        position: new THREE.Vector3(
          5.9 * portraitScale * pull,
          1.75 * portraitScale * pull,
          6.3 * portraitScale * pull
        ),
        target: new THREE.Vector3(0.0, -0.22 + yCenterShift, 0.0),
      };
    case 'G4':
      return {
        position: new THREE.Vector3(
          1.4 * portraitScale * pull,
          7.1 * portraitScale * pull,
          6.0 * portraitScale * pull
        ),
        target: new THREE.Vector3(0.0, -0.08 + yCenterShift, 0.0),
      };
    default:
      // Architectural 3/4 elevation with generous breathing room on all four edges
      return {
        position: new THREE.Vector3(
          10.6 * portraitScale * pull,
          6.2 * portraitScale * pull,
          11.9 * portraitScale * pull
        ),
        target: new THREE.Vector3(0.0, -0.34 + yCenterShift, 0.0),
      };
  }
}

/**
 * Museum-grade macro optical-bench framing for the Section 19 Monocrystalline Sapphire
 * Shadow-Hologram Core (`30.0 x 15.0 mm`), highlighting Stage 1's 532 nm laser + dark-port
 * shadow hologram detector plate and Stage 2's SLE 12-vessel dual-rail + WDM fiber array.
 */
export function getSapphirePose(
  stage: SapphireStageKind,
  aspect: number,
  explodeAmount = 0
): { position: THREE.Vector3; target: THREE.Vector3 } {
  const portraitScale =
    aspect < 0.78 ? Math.max(1.62, 1.12 / Math.max(0.38, aspect)) : aspect < 1.15 ? 1.18 : 1.0;
  const expState = computeSapphireLayerExplode(explodeAmount);
  const pull = expState.cameraPullback * (1 + 0.12 * expState.explode);
  const yShift = -0.06 * expState.explode;

  if (stage === 'stage2') {
    // 3/4 optical-bench framing of the SLE 12-vessel dual-rail cavities and WDM fiber fan
    return {
      position: new THREE.Vector3(
        10.4 * portraitScale * pull,
        6.2 * portraitScale * pull,
        11.4 * portraitScale * pull
      ),
      target: new THREE.Vector3(0.0, -0.3 + yShift, 0.0),
    };
  }

  // Stage 1: elevated 3/4 view through the hexagonal crystal onto the live dark-port detector
  return {
    position: new THREE.Vector3(
      10.4 * portraitScale * pull,
      6.8 * portraitScale * pull,
      11.7 * portraitScale * pull
    ),
    target: new THREE.Vector3(0.0, -0.32 + yShift, 0.0),
  };
}

/**
 * Lazy-loaded Aquarius Dual-Architecture Physical Hardware CAD Viewer:
 * - `benchtop`: 240 x 80 mm cast-PMMA D12 split-stack ring (`aquarius_benchtop.scad`) with
 *   Section 19.1 live commensurate odd-harmonic spectral colors, Theorem A19 velocity-peak flashes,
 *   and 8-layer mechanical explode.
 * - `sapphire`: 30 x 15 mm monocrystalline alpha-Al2O3 Sapphire Shadow-Hologram Core
 *   (`sapphire_shadow_core.scad`) with Stage 1 532 nm dark-port hologram projection,
 *   Stage 2 SLE 12-vessel dual-rail micro-core + WDM spectral fiber array, and 7-layer crystal explode.
 */
export default function CadViewer() {
  const { gl, scene, camera, size } = useThree();
  const renderer = gl as unknown as WebGPURenderer;

  const cadAssetUrl = useAquariusStore((s) => s.cadAssetUrl);
  const cadHardware = useAquariusStore((s) => s.cadHardware);
  const sapphireStage = useAquariusStore((s) => s.sapphireStage);
  const cadGateView = useAquariusStore((s) => s.cadGateView);
  const isolatedId = useAquariusStore((s) => s.cadIsolatedPartId);
  const hiddenIds = useAquariusStore((s) => s.cadHiddenPartIds);
  const setIsolated = useAquariusStore((s) => s.setCadIsolatedPartId);
  const toggleHidden = useAquariusStore((s) => s.toggleCadHiddenPart);
  const resetVisibility = useAquariusStore((s) => s.resetCadVisibility);

  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const benchMeshRef = useRef<THREE.Group | null>(null);
  const postFxRef = useRef<CadPostFXController | null>(null);
  const grainFrameRef = useRef(0);
  const liveExplodeRef = useRef(0);
  const tier = useAquariusStore((s) => s.tier);
  const sectionUniforms = useMemo(() => createSectionUniforms(), []);
  const springRef = useRef(new ExplodeSpring(56, 15));
  const ledgerRef = useRef<BenchLedgerSnapshot>(BUNDLED_BENCH_LEDGER);

  const [assembly, setAssembly] = useState<CadAssemblyData | null>(null);
  const sapphireApiRef = useRef<SapphireShadowCoreApi | null>(null);
  const pmmaApiRef = useRef<PmmaBenchtopApi | null>(null);
  const stackedTickInFlightRef = useRef(false);
  const stackedTickCooldownRef = useRef(0);

  const camTrans = useRef({
    active: false,
    elapsed: 0,
    duration: 1.35,
    startPos: new THREE.Vector3(),
    endPos: new THREE.Vector3(),
    startTgt: new THREE.Vector3(),
    endTgt: new THREE.Vector3(),
  });
  const initializedCamRef = useRef(false);

  // Chiaroscuro CAD post pipeline: selective bloom, AgX, vignette, executed-state grain, #040608 void
  useEffect(() => {
    const prevToneMapping = renderer.toneMapping;
    const prevExposure = renderer.toneMappingExposure;
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = 1.0;
    const fx = createCadPostFX(renderer, scene, camera, tier);
    postFxRef.current = fx;
    return () => {
      fx.dispose();
      postFxRef.current = null;
      renderer.toneMapping = prevToneMapping;
      renderer.toneMappingExposure = prevExposure;
    };
  }, [renderer, scene, camera, tier]);

  useEffect(() => {
    let active = true;
    loadLiveBenchLedger().then((snap) => {
      if (active) ledgerRef.current = snap;
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const envTex = createCadStudioEnvironment(renderer);
    scene.environment = envTex;
    return () => {
      if (scene.environment === envTex) scene.environment = null;
      envTex.dispose();
    };
  }, [renderer, scene]);

  // Smoothly update Sapphire Stage 1 <-> Stage 2 without rebuilding crystal meshes
  useEffect(() => {
    if (cadHardware === 'sapphire') {
      sapphireApiRef.current?.setStage(sapphireStage);
      stackedV2LiveBinding.setStage(sapphireStage);
      void viewerRuntimeBinding.setStage(sapphireStage);
    }
  }, [cadHardware, sapphireStage]);

  // Bind complete Prototype 1.5.0 live machine (RV32IMA Linux 6.5.12 + BIOS + LivePhysicalSolver + ABI v2)
  // across BOTH Sapphire Shadow-Hologram Core and 240x80mm Cast-PMMA D12 Ring from frame 0
  useEffect(() => {
    let active = true;

    const applyLiveVisuals = () => {
      if (!active) return;
      const st = useAquariusStore.getState();
      if (st.renderPaused) return;
      const liveSnap = prototypeLiveMachine.getSnapshot();
      const solverSnap = liveSnap.solver;
      const rv32Frame = liveSnap.rv32Frame;
      const stackedSnap = usableStackedSnapshot(liveSnap.stackedV2);

      if (sapphireApiRef.current) {
        sapphireApiRef.current.applySolverSnapshot(solverSnap);
        if (st.visualizerEngineMode === 'rv32-compat' && rv32Frame) {
          sapphireApiRef.current.applyAuthoritativeFrame(rv32Frame, {
            sampleStrideOverride: st.visualSampleStrideOverride,
            selectedParticleIndex: st.selectedParticleIndex,
          });
        } else if (stackedSnap) {
          sapphireApiRef.current.applyStackedV2Frame(stackedSnap.renderInput, {
            sampleStrideOverride: st.visualSampleStrideOverride,
            selectedParticleIndex: st.selectedParticleIndex,
          });
        } else if (rv32Frame) {
          sapphireApiRef.current.applyAuthoritativeFrame(rv32Frame, {
            sampleStrideOverride: st.visualSampleStrideOverride,
            selectedParticleIndex: st.selectedParticleIndex,
          });
        }
      }

      if (pmmaApiRef.current) {
        pmmaApiRef.current.applySolverSnapshot(solverSnap, liveSnap.visualKernel.shellEnergy);
        pmmaApiRef.current.applyAuthoritativeParticles(
          rv32Frame,
          stackedSnap?.renderInput ?? null,
          solverSnap
        );
      }
    };

    const applyRv32Frame = (frame: ViewerProjectionFrame) => {
      if (!active) return;
      const st = useAquariusStore.getState();
      st.setComputeBackendInfo({
        computeBackend: frame.computeBackend,
        isGpuCompute: frame.isGpuCompute,
        isHardwareGpuCompute: frame.isHardwareGpuCompute,
        isSoftwareWebGpuFallback: frame.isSoftwareWebGpuFallback,
      });
      applyLiveVisuals();
    };

    const applyStackedSnap = (snap: StackedV2LiveSnapshot) => {
      if (!active) return;
      if (snap.inspectedParticle) {
        livePhysicalSolver.setActivePhase12Mask(snap.inspectedParticle.phase12);
      }
      applyLiveVisuals();
    };

    const applySolverSnap = (_solverSnap: LivePhysicalSolverSnapshot) => {
      if (!active) return;
      applyLiveVisuals();
    };

    const unsubProto = prototypeLiveMachine.subscribe(() => {
      if (active) applyLiveVisuals();
    });
    const unsubRv32 = viewerRuntimeBinding.subscribeFrame(applyRv32Frame);
    const unsubStacked = stackedV2LiveBinding.subscribe(applyStackedSnap);
    const unsubSolver = livePhysicalSolver.subscribe(applySolverSnap);

    // Start Prototype 1.5.0 live machine immediately on entry (Layer-0 probe + 50ms Pass H calibration + frame-0 heartbeat)
    const stInit = useAquariusStore.getState();
    stackedV2LiveBinding.setLocalEndpointBaseUrl(stInit.localNativeEndpoint);
    stackedV2LiveBinding.setStage(stInit.sapphireStage);
    stackedV2LiveBinding.setVisualDetail(stInit.tier, stInit.visualSampleStrideOverride);
    stackedV2LiveBinding.setComputeRunning(stInit.computeRunning);
    viewerRuntimeBinding.setRenderBackend(
      stInit.backend === 'webgpu' ? 'webgpu' : stInit.backend === 'webgl2' ? 'webgl2' : 'none'
    );
    viewerRuntimeBinding.setQualityTier(stInit.tier);
    void prototypeLiveMachine.start().then(() => {
      if (active) applyLiveVisuals();
    });

    const win = window as Window & {
      __aquariusViewerRuntime?: {
        isBooted: () => boolean;
        getDisplayedFrame: () => ViewerProjectionFrame | null;
        getStackedV2Snapshot: () => StackedV2LiveSnapshot | null;
        getSolverSnapshot: () => LivePhysicalSolverSnapshot;
        getPrototypeLiveSnapshot: () => PrototypeLiveSnapshot;
        getAuthoritativeObservation: () => ReturnType<
          typeof viewerRuntimeBinding.getAuthoritativeObservation
        >;
        getLastSyncResult: () => SapphireBufferSyncResult | null;
        getRenderedParticleCount: () => number;
        getParticlePositions: () => number[];
        getUartTranscript: () => string;
        writeUart: (text: string) => Promise<void>;
        computeStateSha256: () => Promise<string>;
        tickCompute: (n?: number) => ReturnType<typeof viewerRuntimeBinding.tickCompute>;
        singleStepStackedV2: () => ReturnType<typeof stackedV2LiveBinding.singleStep>;
        reverseVerifyStackedV2: () => ReturnType<typeof stackedV2LiveBinding.reverseVerifyStep>;
        setSimulationCapacity: (n: number) => ReturnType<typeof stackedV2LiveBinding.setSimulationCapacity>;
        transferSolverToEngine: () => ReturnType<typeof livePhysicalSolver.transferToEngine>;
        runGuestProgram: (
          bytes: number[],
          opts?: { entryPc?: number; maxInstructions?: number; stdinText?: string }
        ) => ReturnType<typeof viewerRuntimeBinding.runGuestProgram>;
        setComputeRunning: (running: boolean) => Promise<void>;
        setRenderPaused: (paused: boolean) => Promise<void>;
        setStage: (stage: SapphireStageKind) => Promise<void>;
        setQualityTier: (tier: 'low' | 'medium' | 'high') => void;
        enterBios: () => void;
        skipBiosSplash: () => void;
        triggerCrtPulse: () => ReturnType<typeof prototypeLiveMachine.triggerCrtPulse>;
      };
    };

    win.__aquariusViewerRuntime = {
      isBooted: () =>
        prototypeLiveMachine.getSnapshot().started &&
        (viewerRuntimeBinding.isBooted() || stackedV2LiveBinding.getDisplayedSnapshot() !== null),
      getDisplayedFrame: () => viewerRuntimeBinding.getDisplayedFrame(),
      getStackedV2Snapshot: () => stackedV2LiveBinding.getDisplayedSnapshot(),
      getSolverSnapshot: () => livePhysicalSolver.getSnapshot(),
      getPrototypeLiveSnapshot: () => prototypeLiveMachine.getSnapshot(),
      getAuthoritativeObservation: () => viewerRuntimeBinding.getAuthoritativeObservation(),
      getLastSyncResult: () => sapphireApiRef.current?.getLastSyncResult() ?? null,
      getRenderedParticleCount: () => {
        if (useAquariusStore.getState().cadHardware === 'benchtop' && pmmaApiRef.current) {
          return pmmaApiRef.current.getLiveParticleCount();
        }
        return sapphireApiRef.current?.getAuthoritativeMesh().count ?? 0;
      },
      getParticlePositions: () => {
        if (useAquariusStore.getState().cadHardware === 'benchtop' && pmmaApiRef.current) {
          return Array.from(pmmaApiRef.current.getLiveParticlePositions());
        }
        const buf = sapphireApiRef.current?.getAuthoritativeBuffer();
        if (!buf) return [];
        return Array.from(buf.positionArray.subarray(0, buf.getRenderedCount() * 3));
      },
      getUartTranscript: () => prototypeLiveMachine.getSnapshot().uartTranscript,
      writeUart: (text: string) => prototypeLiveMachine.sendShellCommand(text),
      computeStateSha256: () => viewerRuntimeBinding.computeStateSha256(),
      tickCompute: async (n = 8) => {
        const r = await viewerRuntimeBinding.tickCompute(n);
        if (r.frame && !useAquariusStore.getState().renderPaused) {
          applyLiveVisuals();
        }
        return r;
      },
      singleStepStackedV2: async () => {
        livePhysicalSolver.step(0.025, 16.667);
        const snap = await stackedV2LiveBinding.singleStep();
        applyStackedSnap(snap);
        return snap;
      },
      reverseVerifyStackedV2: async () => {
        const res = await stackedV2LiveBinding.reverseVerifyStep();
        applyStackedSnap(res.snapshot);
        return res;
      },
      setSimulationCapacity: async (n: number) => {
        useAquariusStore.getState().setSimulationCapacityN(n);
        livePhysicalSolver.setParameters({ nElements: n });
        const snap = await stackedV2LiveBinding.setSimulationCapacity(n);
        applyStackedSnap(snap);
        return snap;
      },
      transferSolverToEngine: () => {
        const res = livePhysicalSolver.transferToEngine({ executeVerification: true });
        if (res.accepted) {
          void stackedV2LiveBinding.applyParameters(livePhysicalSolver.getParameters());
        }
        return res;
      },
      runGuestProgram: async (bytes: number[], opts) => {
        const res = await viewerRuntimeBinding.runGuestProgram(new Uint8Array(bytes), opts);
        if (!useAquariusStore.getState().renderPaused) {
          applyLiveVisuals();
        }
        return res;
      },
      setComputeRunning: async (running: boolean) => {
        useAquariusStore.getState().setComputeRunning(running);
        await prototypeLiveMachine.setComputeRunning(running);
        if (!useAquariusStore.getState().renderPaused) {
          applyLiveVisuals();
        }
      },
      setRenderPaused: async (paused: boolean) => {
        useAquariusStore.getState().setRenderPaused(paused);
        await prototypeLiveMachine.setRenderPaused(paused);
      },
      setStage: async (stage: SapphireStageKind) => {
        useAquariusStore.getState().setSapphireStage(stage);
        sapphireApiRef.current?.setStage(stage);
        stackedV2LiveBinding.setStage(stage);
        await viewerRuntimeBinding.setStage(stage);
        applyLiveVisuals();
      },
      setQualityTier: (tier: 'low' | 'medium' | 'high') => {
        useAquariusStore.getState().setTier(tier, true);
        stackedV2LiveBinding.setVisualDetail(tier);
        viewerRuntimeBinding.setQualityTier(tier);
        applyLiveVisuals();
      },
      enterBios: () => {
        prototypeLiveMachine.enterBiosMenu();
      },
      skipBiosSplash: () => {
        prototypeLiveMachine.skipSplashAndBoot();
      },
      triggerCrtPulse: () => prototypeLiveMachine.triggerCrtPulse(),
    };

    return () => {
      active = false;
      unsubProto();
      unsubRv32();
      unsubStacked();
      unsubSolver();
      delete win.__aquariusViewerRuntime;
    };
  }, [cadHardware, assembly]);

  // Camera framing transition on hardware, gate, or sapphire stage change
  useEffect(() => {
    const aspect = size.width / Math.max(1, size.height);
    const curExplode = useAquariusStore.getState().explode;
    const pose =
      cadHardware === 'sapphire'
        ? getSapphirePose(sapphireStage, aspect, curExplode)
        : getCadGatePose(cadGateView, aspect, curExplode);

    if (!initializedCamRef.current) {
      initializedCamRef.current = true;
      camera.position.copy(pose.position);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.fov = 30;
        camera.updateProjectionMatrix();
      }
      if (controlsRef.current) {
        controlsRef.current.target.copy(pose.target);
        controlsRef.current.update();
      } else {
        camera.lookAt(pose.target);
      }
      return;
    }

    camTrans.current = {
      active: true,
      elapsed: 0,
      duration: 1.15,
      startPos: camera.position.clone(),
      endPos: pose.position.clone(),
      startTgt: controlsRef.current ? controlsRef.current.target.clone() : pose.target.clone(),
      endTgt: pose.target.clone(),
    };
  }, [cadHardware, cadGateView, sapphireStage, camera, size.width, size.height]);

  useEffect(() => {
    const bridge = window.__aquariusDebug;
    if (!bridge) return;
    bridge.snapCadGate = (gate: CadGateView, explode = 0) => {
      const aspect = size.width / Math.max(1, size.height);
      const pose = getCadGatePose(gate, aspect, explode);
      camTrans.current.active = false;
      springRef.current.snap(explode);
      useAquariusStore.setState({
        systemState: 'cad',
        mode: 'cad',
        cadHardware: 'benchtop',
        cadGateView: gate,
        explode,
        sectionEnabled: false,
      });
      camera.position.copy(pose.position);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.fov = 30;
        camera.updateProjectionMatrix();
      }
      if (controlsRef.current) {
        controlsRef.current.target.copy(pose.target);
        controlsRef.current.update();
      } else {
        camera.lookAt(pose.target);
      }
    };
    bridge.snapCadHardware = (
      hardware: CadHardwareKind,
      opts?: { gate?: CadGateView; stage?: SapphireStageKind; explode?: number; sectionEnabled?: boolean }
    ) => {
      const explode = opts?.explode ?? 0;
      const gate = opts?.gate ?? 'overview';
      const stage = opts?.stage ?? 'stage1';
      const aspect = size.width / Math.max(1, size.height);
      const pose =
        hardware === 'sapphire'
          ? getSapphirePose(stage, aspect, explode)
          : getCadGatePose(gate, aspect, explode);
      camTrans.current.active = false;
      springRef.current.snap(explode);
      useAquariusStore.setState({
        systemState: 'cad',
        mode: 'cad',
        cadHardware: hardware,
        cadGateView: gate,
        sapphireStage: stage,
        explode,
        sectionEnabled: opts?.sectionEnabled ?? false,
      });
      if (hardware === 'sapphire') {
        sapphireApiRef.current?.setStage(stage);
      }
      camera.position.copy(pose.position);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.fov = 30;
        camera.updateProjectionMatrix();
      }
      if (controlsRef.current) {
        controlsRef.current.target.copy(pose.target);
        controlsRef.current.update();
      } else {
        camera.lookAt(pose.target);
      }
    };
  }, [camera, size.width, size.height]);

  // Build active hardware assembly (Benchtop PMMA or Monocrystalline Sapphire Core)
  useEffect(() => {
    let cancelled = false;
    let built: CadAssemblyData | null = null;
    sapphireApiRef.current = null;
    pmmaApiRef.current = null;

    async function load() {
      if (cadHardware === 'sapphire') {
        const sap = buildSapphireShadowCoreCad(
          sectionUniforms,
          useAquariusStore.getState().sapphireStage
        );
        built = sap;
        sapphireApiRef.current = sap;
        const liveSnap = prototypeLiveMachine.getSnapshot();
        if (!useAquariusStore.getState().renderPaused) {
          sap.applySolverSnapshot(liveSnap.solver);
          const usable = usableStackedSnapshot(liveSnap.stackedV2);
          if (usable && useAquariusStore.getState().visualizerEngineMode === 'stacked-v2') {
            sap.applyStackedV2Frame(usable.renderInput);
          } else if (liveSnap.rv32Frame) {
            sap.applyAuthoritativeFrame(liveSnap.rv32Frame);
          }
        }
        if (!cancelled) setAssembly(sap);
        return;
      }

      if (!cadAssetUrl) {
        const pmma = await buildAquariusDeviceCad(sectionUniforms);
        built = pmma;
        pmmaApiRef.current = pmma;
        const liveSnap = prototypeLiveMachine.getSnapshot();
        if (!useAquariusStore.getState().renderPaused) {
          pmma.applySolverSnapshot(liveSnap.solver, liveSnap.visualKernel.shellEnergy);
          pmma.applyAuthoritativeParticles(
            liveSnap.rv32Frame,
            usableStackedSnapshot(liveSnap.stackedV2)?.renderInput ?? null,
            liveSnap.solver
          );
        }
        if (!cancelled) setAssembly(pmma);
        return;
      }

      const loader = new GLTFLoader();
      loader.setMeshoptDecoder(MeshoptDecoder);
      const ktx2 = new KTX2Loader();
      ktx2.setTranscoderPath('/basis/');
      ktx2.detectSupport(renderer as unknown as THREE.WebGLRenderer);
      loader.setKTX2Loader(ktx2);

      try {
        const gltf = await loader.loadAsync(cadAssetUrl);
        if (cancelled) return;
        const root = gltf.scene;
        const parts = new Map<
          string,
          { node: CadPartNode; object: THREE.Object3D; basePos: THREE.Vector3 }
        >();
        const box = new THREE.Box3().setFromObject(root);
        const center = box.getCenter(new THREE.Vector3());

        let idx = 0;
        root.traverse((obj) => {
          if (obj instanceof THREE.Mesh) {
            const id = `part-${idx++}`;
            const partBox = new THREE.Box3().setFromObject(obj);
            const pCenter = partBox.getCenter(new THREE.Vector3());
            const dir = pCenter.sub(center);
            if (dir.lengthSq() < 1e-4) dir.set(0, 1, 0);
            dir.normalize();
            obj.userData.cadPartId = id;
            parts.set(id, {
              node: {
                id,
                internalName: obj.name || id,
                parentId: obj.parent?.name || null,
                layer: 0,
                explodeAxis: [dir.x, dir.y, dir.z],
                explodeDistance: 1.65,
                materialPreset: 'pmma',
              },
              object: obj,
              basePos: obj.position.clone(),
            });
          }
        });

        built = {
          root,
          parts,
          dispose: () => {
            ktx2.dispose();
          },
        };
        setAssembly(built);
      } catch {
        built = await buildAquariusDeviceCad(sectionUniforms);
        if (!cancelled) setAssembly(built);
      }
    }

    load();
    return () => {
      cancelled = true;
      built?.dispose();
    };
  }, [cadHardware, cadAssetUrl, renderer, sectionUniforms]);

  useEffect(() => {
    if (!assembly) return;
    assembly.parts.forEach(({ object }, id) => {
      if (isolatedId) {
        object.visible = id === isolatedId;
      } else {
        object.visible = !hiddenIds.includes(id);
      }
    });
  }, [assembly, isolatedId, hiddenIds]);

  const benchBaseY =
    cadHardware === 'sapphire'
      ? -(AQUARIUS_SAPPHIRE_PARAMS.prismHeightMm * 0.5 * AQUARIUS_SAPPHIRE_PARAMS.mmToScene + 1.22)
      : -(AQUARIUS_BENCHTOP_PARAMS.plateHalfThicknessMm + 16.5 + 12.0 + 8.0) *
        AQUARIUS_BENCHTOP_PARAMS.mmToScene;

  useFrame((_, delta) => {
    const st = useAquariusStore.getState();
    if (
      st.watchdogPaused ||
      st.deviceLost ||
      !st.canvasVisible ||
      (typeof document !== 'undefined' && document.hidden)
    ) {
      return;
    }
    const dt = Math.min(delta, 0.05);
    const frameMs = Math.max(0.1, delta * 1000);
    const isSapphire = st.cadHardware === 'sapphire';

    if (camTrans.current.active) {
      camTrans.current.elapsed += dt;
      const u = Math.min(1, camTrans.current.elapsed / camTrans.current.duration);
      const ease = smoothGlide(u);
      camera.position.lerpVectors(camTrans.current.startPos, camTrans.current.endPos, ease);
      if (controlsRef.current) {
        controlsRef.current.target.lerpVectors(
          camTrans.current.startTgt,
          camTrans.current.endTgt,
          ease
        );
        controlsRef.current.update();
      } else {
        camera.lookAt(camTrans.current.endTgt);
      }
      if (u >= 1) camTrans.current.active = false;
    }

    const e = springRef.current.step(st.explode, dt);
    liveExplodeRef.current = e;

    // Advance complete Prototype 1.5.0 live machine strictly when computeRunning === true (0.0 drift when paused)
    if (st.computeRunning && prototypeLiveMachine.isComputeRunning()) {
      prototypeLiveMachine.stepFrame(dt, frameMs);
      if (st.visualizerEngineMode === 'stacked-v2' && stackedV2LiveBinding.isComputeRunning()) {
        stackedTickCooldownRef.current += dt;
        if (!stackedTickInFlightRef.current && stackedTickCooldownRef.current >= 0.08) {
          stackedTickCooldownRef.current = 0;
          stackedTickInFlightRef.current = true;
          void stackedV2LiveBinding
            .tickIfRunning()
            .catch(() => {
              // Keep render loop resilient on transient error
            })
            .finally(() => {
              stackedTickInFlightRef.current = false;
            });
        }
      }
    }

    const liveSnap = prototypeLiveMachine.getSnapshot();

    if (isSapphire) {
      const sExp = computeSapphireLayerExplode(e);
      if (benchMeshRef.current) {
        benchMeshRef.current.position.y = benchBaseY + sExp.layerOffsets[-3];
      }
      sectionUniforms.uSectionEnabled.value = st.sectionEnabled ? 1.0 : 0.0;
      sectionUniforms.uSectionOrigin.value.set(0, 0, 0);
      sectionUniforms.uSectionNormal.value.set(0, 0, 1);

      if (assembly) {
        assembly.parts.forEach(({ node, object, basePos }) => {
          const clampedLayer = Math.max(-3, Math.min(3, node.layer)) as SapphireExplodeLayer;
          const layerDy = sExp.layerOffsets[clampedLayer];
          object.position.set(basePos.x, basePos.y + layerDy, basePos.z);
        });
        if (!st.renderPaused) {
          sapphireApiRef.current?.applySolverSnapshot(liveSnap.solver);
          const usable = usableStackedSnapshot(liveSnap.stackedV2);
          if (st.visualizerEngineMode === 'stacked-v2' && usable) {
            sapphireApiRef.current?.applyStackedV2Frame(usable.renderInput, {
              sampleStrideOverride: st.visualSampleStrideOverride,
              selectedParticleIndex: st.selectedParticleIndex,
            });
          } else if (liveSnap.rv32Frame) {
            sapphireApiRef.current?.applyAuthoritativeFrame(liveSnap.rv32Frame, {
              sampleStrideOverride: st.visualSampleStrideOverride,
              selectedParticleIndex: st.selectedParticleIndex,
            });
          }
        }
        assembly.updateGateVisuals?.(
          st.cadGateView,
          liveSnap.solver.simulationTimeUs,
          ledgerRef.current,
          camera.position,
          e
        );
      }
      return;
    }

    const expState = computeCadLayerExplode(e);
    if (benchMeshRef.current) {
      benchMeshRef.current.position.y = benchBaseY + expState.layerOffsets[-4];
    }

    sectionUniforms.uSectionEnabled.value = st.sectionEnabled ? 1.0 : 0.0;
    sectionUniforms.uSectionOrigin.value.set(0, 0, 0);
    sectionUniforms.uSectionNormal.value.set(0, 0, 1);

    if (assembly) {
      assembly.parts.forEach(({ node, object, basePos }) => {
        const layerDy = expState.layerOffsets[node.layer];
        if (typeof layerDy === 'number') {
          object.position.set(basePos.x, basePos.y + layerDy, basePos.z);
        } else {
          const [ax, ay, az] = node.explodeAxis;
          const len = Math.hypot(ax, ay, az) || 1;
          const d = node.explodeDistance * e;
          object.position.set(
            basePos.x + (ax / len) * d,
            basePos.y + (ay / len) * d,
            basePos.z + (az / len) * d
          );
        }
      });
      if (!st.renderPaused && pmmaApiRef.current) {
        pmmaApiRef.current.applySolverSnapshot(liveSnap.solver, liveSnap.visualKernel.shellEnergy);
        pmmaApiRef.current.applyAuthoritativeParticles(
          liveSnap.rv32Frame,
          usableStackedSnapshot(liveSnap.stackedV2)?.renderInput ?? null,
          liveSnap.solver
        );
      }
      assembly.updateGateVisuals?.(
        st.cadGateView,
        liveSnap.solver.simulationTimeUs,
        ledgerRef.current,
        camera.position,
        e
      );
    }
  });

  // Priority-1 render pass (runs after the update loop above, including its early returns).
  // A vertical view offset seats the instrument in the upper-centre golden region while the
  // orbit pivot stays on the instrument itself.
  useFrame(() => {
    if (camera instanceof THREE.PerspectiveCamera) {
      const w = Math.max(1, Math.round(size.width));
      const h = Math.max(1, Math.round(size.height));
      const portrait = w / h < 0.8;
      // Golden-region lift fades as the stack opens (tall exploded columns need the full height)
      const lift = (portrait ? 0.05 : 0.075) * (1 - 0.75 * Math.min(1, liveExplodeRef.current));
      const offY = Math.round(h * lift);
      const v = camera.view;
      if (!v || !v.enabled || v.fullWidth !== w || v.fullHeight !== h || v.offsetY !== offY) {
        camera.setViewOffset(w, h, 0, offY, w, h);
      }
    }
    const st = useAquariusStore.getState();
    const fx = postFxRef.current;
    if (fx) {
      if (st.computeRunning && !st.renderPaused) {
        grainFrameRef.current += 1;
        fx.setGrainPhase(grainFrameRef.current);
      }
      fx.render();
    } else {
      gl.render(scene, camera);
    }
  }, 1);

  useEffect(() => {
    return () => {
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.clearViewOffset();
      }
    };
  }, [camera]);

  return (
    <>
      <OrbitControls
        ref={controlsRef}
        makeDefault
        enableDamping
        dampingFactor={0.05}
        rotateSpeed={0.6}
        zoomSpeed={0.7}
        minDistance={1.8}
        maxDistance={40}
        maxPolarAngle={Math.PI * 0.56}
        onStart={() => {
          camTrans.current.active = false;
        }}
      />

      <CadLightRig hardware={cadHardware} />
      <CadPlinth
        ref={benchMeshRef}
        hardware={cadHardware}
        baseY={benchBaseY}
        onDoubleClick={() => resetVisibility()}
      />

      {assembly && (
        <primitive
          object={assembly.root}
          onClick={(ev: { stopPropagation: () => void; shiftKey?: boolean; object: THREE.Object3D }) => {
            ev.stopPropagation();
            const id = ev.object.userData?.cadPartId as string | undefined;
            if (!id) return;
            if (ev.shiftKey) {
              toggleHidden(id);
            } else {
              setIsolated(isolatedId === id ? null : id);
            }
          }}
        />
      )}
    </>
  );
}
