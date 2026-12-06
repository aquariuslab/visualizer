import { Suspense, lazy, useEffect } from 'react';
import { useAquariusStore } from './state/store';
import { ControlBar } from './ui/ControlBar';
import { Inspector } from './ui/Inspector';
import { BiosOverlay } from './ui/BiosOverlay';

// Code-split Three.js WebGPU + R3F scene so the initial bundle stays tiny and poster paints immediately
const LiveViewport = lazy(() => import('./scene/LiveViewport'));

export default function App() {
  const sceneReady = useAquariusStore((s) => s.sceneReady);

  useEffect(() => {
    if (!sceneReady) return;
    const shell = document.getElementById('poster-shell');
    useAquariusStore.getState().beginIntroHold();
    if (!shell) return;
    shell.classList.add('hidden');
    const timer = window.setTimeout(() => {
      shell.style.display = 'none';
    }, 560);
    return () => window.clearTimeout(timer);
  }, [sceneReady]);

  return (
    <main className="aq-root">
      <Suspense fallback={null}>
        <LiveViewport />
      </Suspense>
      <BiosOverlay />
      <Inspector />
      <ControlBar />
      <footer className="aq-quiet-legal aq-viz-legal" aria-label="legal">
        <a href="https://aquariuslab.org/donate">donate</a>
        <a href="https://aquariuslab.org/terms">terms</a>
        <a href="https://aquariuslab.org/privacy">privacy</a>
      </footer>
    </main>
  );
}
