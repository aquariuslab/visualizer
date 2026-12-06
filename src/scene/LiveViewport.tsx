import { Suspense, lazy, useEffect, useState, useCallback, useRef } from 'react';
import { Canvas } from '@react-three/fiber';
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { useAquariusStore, TIER_CONFIGS } from '../state/store';
import { probeInitialTier } from '../perf/AdaptiveQuality';
import { aq8rBridge } from '../computer/aq8rBridge';
import { viewerRuntimeBinding } from '../runtime/viewerRuntimeBinding';
import { AquariusScene } from './AquariusScene';

const CadViewer = lazy(() => import('../cad/CadViewer'));

export default function LiveViewport() {
  const tier = useAquariusStore((s) => s.tier);
  const dprScale = useAquariusStore((s) => s.dprScale);
  const mode = useAquariusStore((s) => s.mode);
  const watchdogPaused = useAquariusStore((s) => s.watchdogPaused);
  const canvasVisible = useAquariusStore((s) => s.canvasVisible);
  const deviceLost = useAquariusStore((s) => s.deviceLost);
  const watchdogResumeToken = useAquariusStore((s) => s.watchdogResumeToken);

  const setTier = useAquariusStore((s) => s.setTier);
  const setMaxAutoTier = useAquariusStore((s) => s.setMaxAutoTier);
  const setBackend = useAquariusStore((s) => s.setBackend);
  const setSceneReady = useAquariusStore((s) => s.setSceneReady);
  const setCanvasVisible = useAquariusStore((s) => s.setCanvasVisible);
  const setDeviceLost = useAquariusStore((s) => s.setDeviceLost);
  const pauseByWatchdog = useAquariusStore((s) => s.pauseByWatchdog);

  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [probeDone, setProbeDone] = useState(false);
  const [preferWebGPU, setPreferWebGPU] = useState(true);
  const [tabHidden, setTabHidden] = useState(
    () => typeof document !== 'undefined' && document.hidden
  );
  const [canvasKey, setCanvasKey] = useState(0);
  const prevResumeTokenRef = useRef(0);
  const contextCleanupRef = useRef<(() => void) | null>(null);

  // Keep base debug bridge mounted across both Aquarius & CAD scene modes
  useEffect(() => {
    const prev = window.__aquariusDebug;
    window.__aquariusDebug = {
      isReady: () => useAquariusStore.getState().sceneReady,
      getState: () => useAquariusStore.getState(),
      setState: (patch) => useAquariusStore.setState(patch),
      snapView: (view, opts) => {
        prev?.snapView?.(view, opts);
      },
      snapState: (systemState, opts) => {
        prev?.snapState?.(systemState, opts);
      },
      typeTerminal: (cmd: string) => {
        const st = useAquariusStore.getState();
        if (st.systemState === 'cad' && st.cadHardware === 'sapphire' && viewerRuntimeBinding.isBooted()) {
          void viewerRuntimeBinding.writeUart(cmd.endsWith('\n') ? cmd : `${cmd}\n`);
          return;
        }
        if (cmd.trim().length > 0) {
          st.setParticlesProgramActive(true);
        }
        aq8rBridge.submitCommandLine(cmd);
      },
      getTerminalText: () => {
        const st = useAquariusStore.getState();
        if (st.systemState === 'cad' && st.cadHardware === 'sapphire' && viewerRuntimeBinding.isBooted()) {
          return viewerRuntimeBinding.getUartTranscript();
        }
        return aq8rBridge.getTranscript();
      },
      verifyGpuReadback: async () => (prev?.verifyGpuReadback ? prev.verifyGpuReadback() : null),
    };
    return () => {
      delete window.__aquariusDebug;
    };
  }, []);

  // Low-end detection before any heavy GPU allocation
  useEffect(() => {
    let active = true;
    probeInitialTier().then((res) => {
      if (!active) return;
      const params = new URLSearchParams(window.location.search);
      const locked = params.has('tier');
      setTier(res.tier, locked);
      setMaxAutoTier(res.maxAutoTier);
      setPreferWebGPU(res.preferWebGPU);
      setProbeDone(true);
    });
    return () => {
      active = false;
    };
  }, [setTier, setMaxAutoTier]);

  // Pause rendering and background worker whenever tab is hidden
  useEffect(() => {
    if (typeof document === 'undefined') return;
    const onVis = () => {
      const hidden = document.hidden;
      setTabHidden(hidden);
      if (hidden) {
        aq8rBridge.setPaused(true);
      } else {
        const st = useAquariusStore.getState();
        if (
          st.canvasVisible &&
          !st.watchdogPaused &&
          !st.deviceLost &&
          st.systemState === 'compute' &&
          st.computeSubMode === 'aq8r' &&
          st.playing
        ) {
          aq8rBridge.setPaused(false);
        }
      }
    };
    document.addEventListener('visibilitychange', onVis);
    return () => document.removeEventListener('visibilitychange', onVis);
  }, []);

  // Pause rendering when canvas scrolls off-screen
  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const obs = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        const visible = entry.isIntersecting && entry.intersectionRatio > 0;
        setCanvasVisible(visible);
        if (!visible) {
          aq8rBridge.setPaused(true);
        } else {
          const st = useAquariusStore.getState();
          const hidden = typeof document !== 'undefined' && document.hidden;
          if (
            !hidden &&
            !st.watchdogPaused &&
            !st.deviceLost &&
            st.systemState === 'compute' &&
            st.computeSubMode === 'aq8r' &&
            st.playing
          ) {
            aq8rBridge.setPaused(false);
          }
        }
      },
      { threshold: [0, 0.01] }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, [probeDone, setCanvasVisible]);

  // Clean up any canvas context-lost listeners on unmount
  useEffect(() => {
    return () => {
      contextCleanupRef.current?.();
      contextCleanupRef.current = null;
    };
  }, []);

  // If the user clicked Resume after a GPU device loss, rebuild the canvas cleanly on WebGL2 low tier
  useEffect(() => {
    if (watchdogResumeToken === prevResumeTokenRef.current) return;
    prevResumeTokenRef.current = watchdogResumeToken;
    if (deviceLost) {
      setDeviceLost(false);
      setPreferWebGPU(false);
      setTier('low', false);
      setCanvasKey((k) => k + 1);
    }
  }, [watchdogResumeToken, deviceLost, setDeviceLost, setTier]);

  const nativeDpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
  const effectiveDpr = Math.max(
    0.75,
    Math.round(Math.min(nativeDpr, TIER_CONFIGS[tier].dprMax) * dprScale * 100) / 100
  );

  const createGl = useCallback(
    async (defaultProps: Record<string, unknown>) => {
      const canvas = defaultProps.canvas as HTMLCanvasElement;
      const forceWebGL = !preferWebGPU;

      contextCleanupRef.current?.();
      const onContextLost = (ev: Event) => {
        ev.preventDefault();
        aq8rBridge.setPaused(true);
        pauseByWatchdog('device-lost');
      };
      canvas.addEventListener('webglcontextlost', onContextLost, false);
      contextCleanupRef.current = () => {
        canvas.removeEventListener('webglcontextlost', onContextLost, false);
      };

      const initialTier = useAquariusStore.getState().tier;
      const renderer = new WebGPURenderer({
        canvas,
        antialias: initialTier !== 'low',
        powerPreference: initialTier === 'low' ? 'low-power' : undefined,
        forceWebGL,
      });
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.05;
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.setClearColor(0x000000, 1);

      try {
        await renderer.init();
      } catch {
        try {
          renderer.dispose();
        } catch {
          // ignore
        }
        // Per HTML Canvas spec, a canvas that attempted 'webgpu' cannot switch to 'webgl2' in-place.
        // Remount a fresh <Canvas> in WebGL2 low tier instead of reusing the tainted canvas.
        if (!forceWebGL) {
          setPreferWebGPU(false);
          setTier('low', false);
          setCanvasKey((k) => k + 1);
          return renderer;
        }
        pauseByWatchdog('device-lost');
        throw new Error('Renderer initialization failed');
      }

      const backend = (
        renderer as unknown as {
          backend?: {
            isWebGPUBackend?: boolean;
            device?: { lost?: Promise<{ reason?: string; message?: string }> };
          };
        }
      ).backend;
      const isWebGPU = Boolean(backend?.isWebGPUBackend);
      setBackend(isWebGPU ? 'webgpu' : 'webgl2');
      viewerRuntimeBinding.setRenderBackend(isWebGPU ? 'webgpu' : 'webgl2');

      // Watch WebGPU device.lost cleanly with zero hang
      const lostPromise = backend?.device?.lost;
      if (lostPromise && typeof lostPromise.then === 'function') {
        void lostPromise.then((info) => {
          if (info?.reason === 'destroyed') return;
          aq8rBridge.attachGpuKernel(null);
          aq8rBridge.stopWorker();
          pauseByWatchdog('device-lost');
        });
      }

      // Reveal live canvas once renderer is initialized and first frame renders
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          setSceneReady(true);
        });
      });
      return renderer;
    },
    [preferWebGPU, setBackend, setSceneReady, setDeviceLost, setTier, pauseByWatchdog]
  );

  if (!probeDone) {
    return null;
  }

  const shouldRunLoop = !watchdogPaused && !deviceLost && canvasVisible && !tabHidden;
  const frameloopMode: 'always' | 'demand' | 'never' =
    watchdogPaused || deviceLost ? 'never' : shouldRunLoop ? 'always' : 'demand';

  return (
    <div ref={wrapRef} className="aq-canvas-wrap">
      <Canvas
        key={canvasKey}
        frameloop={frameloopMode}
        dpr={effectiveDpr}
        camera={{ fov: 28, near: 0.04, far: 400, position: [25.8, -0.2, -0.5] }}
        gl={createGl as unknown as Parameters<typeof Canvas>[0]['gl']}
        shadows={false}
      >
        <color attach="background" args={['#000000']} />
        {mode === 'aquarius' ? (
          <AquariusScene />
        ) : (
          <Suspense fallback={null}>
            <CadViewer />
          </Suspense>
        )}
      </Canvas>
    </div>
  );
}
