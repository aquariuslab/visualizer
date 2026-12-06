import { useEffect, useRef, useState } from 'react';
import {
  T_LOOP_SEC,
  useAquariusStore,
  type SystemState,
  type ViewPreset,
} from '../state/store';
import type { CadGateView } from '../cad/types';
import { aq8rBridge } from '../computer/aq8rBridge';
import { prototypeLiveMachine } from '../cad/PrototypeLiveMachine';
import { AquariusTerminal } from './AquariusTerminal';
import { useShellUi } from './shellUiStore';

const CAD_GATES: { id: CadGateView; short: string; label: string }[] = [
  { id: 'overview', short: 'all', label: 'device overview' },
  { id: 'G1', short: 'G1', label: 'gate G1' },
  { id: 'G2', short: 'G2', label: 'gate G2' },
  { id: 'G3', short: 'G3', label: 'gate G3' },
  { id: 'G4', short: 'G4', label: 'gate G4' },
];

const STATES: { id: SystemState; label: string }[] = [
  { id: 'vessel', label: 'vessel' },
  { id: 'field', label: 'field' },
  { id: 'ring', label: 'ring' },
  { id: 'junction', label: 'junction' },
  { id: 'program', label: 'program' },
  { id: 'compute', label: 'compute' },
  { id: 'particles', label: 'particles' },
  { id: 'cad', label: 'CAD' },
];

const VESSEL_VIEWS: { id: ViewPreset; label: string; keyHint: string }[] = [
  { id: 'equator', label: 'equator', keyHint: '2' },
  { id: 'pole', label: 'pole', keyHint: '3' },
  { id: 'oblique', label: 'oblique', keyHint: '4' },
  { id: 'free', label: 'free', keyHint: '5' },
];

const PARTICLES_VIEWS: { id: ViewPreset; label: string; keyHint: string }[] = [
  { id: 'ring', label: 'ring', keyHint: '1' },
  { id: 'equator', label: 'equator', keyHint: '2' },
  { id: 'pole', label: 'pole', keyHint: '3' },
  { id: 'oblique', label: 'oblique', keyHint: '4' },
  { id: 'free', label: 'free', keyHint: '5' },
];

function StateIcon({ id }: { id: SystemState }) {
  switch (id) {
    case 'vessel':
      return (
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.3">
          <ellipse cx="8" cy="8" rx="6.1" ry="3.8" />
          <line x1="2.4" y1="8" x2="13.6" y2="8" strokeWidth="1.15" />
        </svg>
      );
    case 'field':
      return (
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.25">
          <line x1="5" y1="2.2" x2="5" y2="13.8" />
          <line x1="8" y1="2.2" x2="8" y2="13.8" />
          <line x1="11" y1="2.2" x2="11" y2="13.8" />
          <ellipse cx="8" cy="8" rx="5.5" ry="2.6" strokeDasharray="2 1.6" />
        </svg>
      );
    case 'ring':
      return (
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.3">
          <ellipse cx="8" cy="8.4" rx="6.2" ry="3.2" />
          <circle cx="12.2" cy="10.2" r="1.15" fill="currentColor" stroke="none" />
        </svg>
      );
    case 'junction':
      return (
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.3">
          <circle cx="8" cy="8" r="2.6" />
          <path d="M3 4.2L5.9 6.3M3 11.8L5.9 9.7M10.6 8H13.8" strokeLinecap="round" />
        </svg>
      );
    case 'program':
      return (
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.25">
          <circle cx="4" cy="4" r="1.3" />
          <circle cx="12" cy="4" r="1.3" />
          <circle cx="8" cy="8.2" r="1.4" />
          <circle cx="8" cy="12.6" r="1.3" />
          <path d="M4.9 5.1L7.1 7.2M11.1 5.1L8.9 7.2M8 9.6V11.3" strokeLinecap="round" />
        </svg>
      );
    case 'compute':
      return (
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.25">
          <circle cx="3.8" cy="4.5" r="1.15" fill="currentColor" stroke="none" />
          <circle cx="8" cy="4.5" r="1.15" />
          <circle cx="12.2" cy="4.5" r="1.15" fill="currentColor" stroke="none" />
          <circle cx="3.8" cy="8.5" r="1.15" />
          <circle cx="8" cy="8.5" r="1.15" fill="currentColor" stroke="none" />
          <circle cx="12.2" cy="8.5" r="1.15" fill="currentColor" stroke="none" />
          <path d="M3.2 12.2h9.6" strokeLinecap="round" />
        </svg>
      );
    case 'particles':
      return (
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.2">
          <ellipse cx="8" cy="8" rx="6" ry="3.4" strokeDasharray="1.8 1.5" />
          <circle cx="4.2" cy="6.2" r="1.15" fill="currentColor" stroke="none" />
          <circle cx="8" cy="8" r="1.25" fill="currentColor" stroke="none" />
          <circle cx="11.8" cy="9.8" r="1.15" fill="currentColor" stroke="none" />
        </svg>
      );
    case 'cad':
      return (
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.3">
          <rect x="4.2" y="4.2" width="7.6" height="7.6" rx="1" />
          <path d="M6.2 2v2.2M9.8 2v2.2M6.2 11.8V14M9.8 11.8V14M2 6.2h2.2M2 9.8h2.2M11.8 6.2H14M11.8 9.8H14" strokeLinecap="round" />
        </svg>
      );
  }
}

function ViewIcon({ id }: { id: ViewPreset }) {
  switch (id) {
    case 'ring':
      return (
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.3">
          <ellipse cx="8" cy="8.2" rx="6.0" ry="3.0" />
          <circle cx="11.8" cy="9.8" r="1.05" fill="currentColor" stroke="none" />
        </svg>
      );
    case 'equator':
      return (
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.3">
          <ellipse cx="8" cy="8" rx="5.8" ry="3.4" />
          <line x1="2.8" y1="8" x2="13.2" y2="8" strokeWidth="1.1" />
        </svg>
      );
    case 'pole':
      return (
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.3">
          <circle cx="8" cy="8" r="5.5" />
          <circle cx="8" cy="8" r="3.0" strokeWidth="1.1" />
        </svg>
      );
    case 'oblique':
      return (
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.3">
          <ellipse cx="8" cy="8" rx="5.7" ry="4.4" />
          <ellipse cx="8" cy="8" rx="3.7" ry="2.0" strokeWidth="1.1" />
        </svg>
      );
    default:
      return (
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.3">
          <circle cx="8" cy="8" r="5.3" strokeDasharray="2.3 1.9" />
          <circle cx="8" cy="8" r="1.3" fill="currentColor" stroke="none" />
        </svg>
      );
  }
}

function TimeControls() {
  const playing = useAquariusStore((s) => s.playing);
  const timeSec = useAquariusStore((s) => s.timeSec);
  const togglePlaying = useAquariusStore((s) => s.togglePlaying);
  const setTimeSec = useAquariusStore((s) => s.setTimeSec);

  return (
    <div className="aq-group aq-time-group aq-explore-time">
      <button
        type="button"
        className="aq-icon-btn aq-explore-btn"
        onClick={togglePlaying}
        aria-label={playing ? 'pause (space)' : 'play (space)'}
      >
        {playing ? (
          <svg viewBox="0 0 16 16" width="13" height="13" fill="currentColor">
            <rect x="4" y="3" width="2.8" height="10" rx="0.6" />
            <rect x="9.2" y="3" width="2.8" height="10" rx="0.6" />
          </svg>
        ) : (
          <svg viewBox="0 0 16 16" width="13" height="13" fill="currentColor">
            <path d="M4.5 3.1L12.7 8L4.5 12.9Z" />
          </svg>
        )}
      </button>
      <input
        type="range"
        min={0}
        max={T_LOOP_SEC}
        step={0.05}
        value={timeSec}
        onChange={(e) => setTimeSec(parseFloat(e.target.value))}
        aria-label="loop time"
        aria-valuetext={`${timeSec.toFixed(1)} seconds`}
        className="aq-range aq-range-time"
      />
      <span className="aq-time-readout" aria-hidden="true">
        {timeSec.toFixed(1)}s
      </span>
    </div>
  );
}

export function ExploreControls() {
  const systemState = useAquariusStore((s) => s.systemState);
  const view = useAquariusStore((s) => s.view);
  const mode = useAquariusStore((s) => s.mode);
  const cadHardware = useAquariusStore((s) => s.cadHardware);
  const sapphireStage = useAquariusStore((s) => s.sapphireStage);
  const cadGateView = useAquariusStore((s) => s.cadGateView);
  const computeSubMode = useAquariusStore((s) => s.computeSubMode);
  const particlesProgramActive = useAquariusStore((s) => s.particlesProgramActive);
  const cinemaLoop = useAquariusStore((s) => s.cinemaLoop);

  const setSystemState = useAquariusStore((s) => s.setSystemState);
  const setView = useAquariusStore((s) => s.setView);
  const setSapphireStage = useAquariusStore((s) => s.setSapphireStage);
  const setCadGateView = useAquariusStore((s) => s.setCadGateView);
  const setComputeSubMode = useAquariusStore((s) => s.setComputeSubMode);
  const setParticlesProgramActive = useAquariusStore((s) => s.setParticlesProgramActive);
  const stepComputeFib = useAquariusStore((s) => s.stepComputeFib);
  const resetComputeFib = useAquariusStore((s) => s.resetComputeFib);
  const setU3Preset = useAquariusStore((s) => s.setU3Preset);
  const setCinemaLoop = useAquariusStore((s) => s.setCinemaLoop);

  const showVesselViews = systemState === 'vessel' || systemState === 'field';

  return (
    <div className="aq-explore" aria-label="Explore instrument controls">
      <div className="aq-explore-row">
        <div className="aq-group aq-states aq-explore-group" role="group" aria-label="system states">
          {STATES.map((st) => (
            <button
              key={st.id}
              type="button"
              className={`aq-btn aq-explore-btn ${systemState === st.id ? 'is-active' : ''}`}
              onClick={() => setSystemState(st.id)}
              aria-label={st.label}
              aria-pressed={systemState === st.id}
            >
              <StateIcon id={st.id} />
              <span className="aq-label">{st.label}</span>
            </button>
          ))}
        </div>
      </div>

      {showVesselViews && (
        <div className="aq-explore-row">
          <div className="aq-group aq-subviews aq-explore-group" role="group" aria-label="camera angles">
            {VESSEL_VIEWS.map((v) => (
              <button
                key={v.id}
                type="button"
                className={`aq-icon-btn aq-explore-btn ${view === v.id ? 'is-active' : ''}`}
                onClick={() => setView(v.id)}
                aria-label={`${v.label} (${v.keyHint})`}
                aria-pressed={view === v.id}
              >
                <ViewIcon id={v.id} />
                <span className="aq-explore-text">{v.label}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {systemState === 'particles' && (
        <div className="aq-explore-row">
          <div className="aq-group aq-subviews aq-explore-group" role="group" aria-label="particles view controls">
            {PARTICLES_VIEWS.map((v) => (
              <button
                key={v.id}
                type="button"
                className={`aq-icon-btn aq-explore-btn ${view === v.id ? 'is-active' : ''}`}
                onClick={() => setView(v.id)}
                aria-label={`${v.label} (${v.keyHint})`}
                aria-pressed={view === v.id}
              >
                <ViewIcon id={v.id} />
                <span className="aq-explore-text">{v.label}</span>
              </button>
            ))}
            {particlesProgramActive && (
              <button
                type="button"
                className="aq-btn aq-gate-btn aq-explore-btn"
                onClick={() => setParticlesProgramActive(false)}
                aria-label="return to bench pattern"
                data-return-bench
              >
                <span>bench</span>
              </button>
            )}
          </div>
        </div>
      )}

      {systemState === 'compute' && (
        <div className="aq-explore-row">
          <div className="aq-group aq-subviews aq-explore-group" role="group" aria-label="compute mode">
            <button
              type="button"
              className={`aq-btn aq-gate-btn aq-explore-btn ${computeSubMode === 'aq8r' ? 'is-active' : ''}`}
              onClick={() => setComputeSubMode('aq8r')}
              aria-label="AQ-8R computer"
              aria-pressed={computeSubMode === 'aq8r'}
            >
              <span>AQ-8R</span>
            </button>
            <button
              type="button"
              className={`aq-btn aq-gate-btn aq-explore-btn ${computeSubMode === 'fib' ? 'is-active' : ''}`}
              onClick={() => setComputeSubMode('fib')}
              aria-label="fibonacci machine"
              aria-pressed={computeSubMode === 'fib'}
            >
              <span>fib</span>
            </button>
            <button
              type="button"
              className={`aq-btn aq-gate-btn aq-explore-btn ${computeSubMode === 'u3' ? 'is-active' : ''}`}
              onClick={() => setComputeSubMode('u3')}
              aria-label="U3 field program"
              aria-pressed={computeSubMode === 'u3'}
            >
              <span>U3</span>
            </button>
            {computeSubMode === 'aq8r' ? (
              <button
                type="button"
                className="aq-icon-btn aq-explore-btn"
                onClick={() => aq8rBridge.reset()}
                aria-label="reset computer"
              >
                <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.35">
                  <path d="M3.5 8a4.5 4.5 0 1 1 1.3 3.2" strokeLinecap="round" />
                  <path d="M3.5 4.5v3.5h3.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </button>
            ) : computeSubMode === 'fib' ? (
              <>
                <button
                  type="button"
                  className="aq-icon-btn aq-explore-btn"
                  onClick={() => stepComputeFib(1)}
                  aria-label="step clock"
                >
                  <svg viewBox="0 0 16 16" width="13" height="13" fill="currentColor">
                    <path d="M3.5 3.2L9.8 8L3.5 12.8Z" />
                    <rect x="10.8" y="3.2" width="1.8" height="9.6" rx="0.5" />
                  </svg>
                </button>
                <button
                  type="button"
                  className="aq-icon-btn aq-explore-btn"
                  onClick={() => resetComputeFib()}
                  aria-label="reset registers"
                >
                  <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" strokeWidth="1.35">
                    <path d="M3.5 8a4.5 4.5 0 1 1 1.3 3.2" strokeLinecap="round" />
                    <path d="M3.5 4.5v3.5h3.5" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                </button>
              </>
            ) : (
              [0, 1, 2, 3, 4, 5].map((idx) => (
                <button
                  key={idx}
                  type="button"
                  className="aq-icon-btn aq-explore-btn"
                  onClick={() => setU3Preset(idx)}
                  aria-label={`U3 function ${idx + 1}`}
                >
                  <span style={{ fontSize: 10 }}>{idx + 1}</span>
                </button>
              ))
            )}
          </div>
        </div>
      )}

      {systemState === 'cad' && (
        <div className="aq-explore-row">
          {cadHardware === 'benchtop' ? (
            <div className="aq-group aq-subviews aq-explore-group" role="group" aria-label="gate views">
              {CAD_GATES.map((g) => (
                <button
                  key={g.id}
                  type="button"
                  className={`aq-btn aq-gate-btn aq-explore-btn ${cadGateView === g.id ? 'is-active' : ''}`}
                  onClick={() => setCadGateView(g.id)}
                  aria-label={g.label}
                  aria-pressed={cadGateView === g.id}
                >
                  <span>{g.short}</span>
                </button>
              ))}
            </div>
          ) : (
            <div className="aq-group aq-subviews aq-explore-group" role="group" aria-label="sapphire core stage">
              <button
                type="button"
                className={`aq-btn aq-gate-btn aq-explore-btn ${sapphireStage === 'stage1' ? 'is-active' : ''}`}
                onClick={() => setSapphireStage('stage1')}
                aria-label="stage 1 shadow prism"
                aria-pressed={sapphireStage === 'stage1'}
              >
                <span>Stage 1</span>
              </button>
              <button
                type="button"
                className={`aq-btn aq-gate-btn aq-explore-btn ${sapphireStage === 'stage2' ? 'is-active' : ''}`}
                onClick={() => setSapphireStage('stage2')}
                aria-label="stage 2 SLE 12-vessel micro-core"
                aria-pressed={sapphireStage === 'stage2'}
              >
                <span>Stage 2</span>
              </button>
            </div>
          )}
        </div>
      )}

      {mode === 'aquarius' && (
        <div className="aq-explore-row aq-explore-playback">
          <button
            type="button"
            className={`aq-icon-btn aq-explore-btn ${cinemaLoop ? 'is-active' : ''}`}
            onClick={() => setCinemaLoop(!cinemaLoop)}
            aria-label="30 second camera tour (l)"
            aria-pressed={cinemaLoop}
          >
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.25">
              <ellipse cx="8" cy="8.2" rx="5.8" ry="3.3" />
              <path d="M11.6 4.7l1.7-.2-.3 1.7" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <span className="aq-explore-text">tour</span>
          </button>
          <TimeControls />
        </div>
      )}
    </div>
  );
}

export function ControlBar() {
  const explode = useAquariusStore((s) => s.explode);
  const sectionEnabled = useAquariusStore((s) => s.sectionEnabled);
  const cadHardware = useAquariusStore((s) => s.cadHardware);
  const inspectorOpen = useAquariusStore((s) => s.inspectorOpen);
  const introPhase = useAquariusStore((s) => s.introPhase);
  const watchdogPaused = useAquariusStore((s) => s.watchdogPaused);

  const setSystemState = useAquariusStore((s) => s.setSystemState);
  const setView = useAquariusStore((s) => s.setView);
  const setCadHardware = useAquariusStore((s) => s.setCadHardware);
  const setExplode = useAquariusStore((s) => s.setExplode);
  const toggleExplode = useAquariusStore((s) => s.toggleExplode);
  const toggleSection = useAquariusStore((s) => s.toggleSection);
  const togglePlaying = useAquariusStore((s) => s.togglePlaying);
  const setCinemaLoop = useAquariusStore((s) => s.setCinemaLoop);
  const toggleInspector = useAquariusStore((s) => s.toggleInspector);
  const resumeFromWatchdog = useAquariusStore((s) => s.resumeFromWatchdog);

  const shellCollapsed = useShellUi((s) => s.collapsed);
  const toggleShell = useShellUi((s) => s.toggle);

  const [visible, setVisible] = useState(true);
  const barRef = useRef<HTMLElement | null>(null);
  const interactingRef = useRef(false);
  const timerRef = useRef<number | null>(null);
  const scheduleHideRef = useRef<(() => void) | null>(null);

  // Auto-hide quiet control bar when idle, wake instantly on pointer or keyboard activity.
  // Never hide during the opening glide so first clicks always land directly on the visible bar.
  useEffect(() => {
    const scheduleHide = () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(() => {
        const st = useAquariusStore.getState();
        if (
          !interactingRef.current &&
          !st.inspectorOpen &&
          st.introPhase === 'done' &&
          !barRef.current?.contains(document.activeElement)
        ) {
          setVisible(false);
        }
      }, 3400);
    };
    scheduleHideRef.current = scheduleHide;

    const wake = (e?: Event) => {
      const target = e?.target as Node | null;
      if (e?.type === 'pointerdown' && target && barRef.current?.contains(target)) {
        // Defer class flip past pointerdown so Safari never swallows the first click on an idle bar
        window.requestAnimationFrame(() => {
          setVisible(true);
          scheduleHide();
        });
        return;
      }
      setVisible(true);
      scheduleHide();
    };

    scheduleHide();
    window.addEventListener('pointermove', wake, { passive: true });
    window.addEventListener('pointerdown', wake, { capture: true, passive: true });
    window.addEventListener('keydown', wake);
    return () => {
      scheduleHideRef.current = null;
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      window.removeEventListener('pointermove', wake);
      window.removeEventListener('pointerdown', wake, true);
      window.removeEventListener('keydown', wake);
    };
  }, []);

  // Restart the idle fade timer once the opening glide finishes
  useEffect(() => {
    if (introPhase === 'done') {
      scheduleHideRef.current?.();
    } else {
      setVisible(true);
    }
  }, [introPhase]);

  // Keyboard shortcuts: 1-5 views, [ / ] state flow, F/J/P/C direct states, E explode, S section, Space play/pause, L cinema loop, # shell
  useEffect(() => {
    const order: SystemState[] = ['vessel', 'field', 'ring', 'junction', 'program', 'compute', 'particles', 'cad'];
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      switch (e.key) {
        case '1':
          setView('ring');
          break;
        case '2':
          setView('equator');
          break;
        case '3':
          setView('pole');
          break;
        case '4':
          setView('oblique');
          break;
        case '5':
          setView('free');
          break;
        case '[': {
          const cur = order.indexOf(useAquariusStore.getState().systemState);
          setSystemState(order[(cur - 1 + order.length) % order.length]);
          break;
        }
        case ']': {
          const cur = order.indexOf(useAquariusStore.getState().systemState);
          setSystemState(order[(cur + 1) % order.length]);
          break;
        }
        case 'f':
        case 'F':
          setSystemState('field');
          break;
        case 'j':
        case 'J':
          setSystemState('junction');
          break;
        case 'p':
        case 'P':
          setSystemState('program');
          break;
        case 't':
        case 'T':
          setSystemState('particles');
          break;
        case 'c':
        case 'C':
          setSystemState(useAquariusStore.getState().systemState === 'cad' ? 'vessel' : 'cad');
          break;
        case 'e':
        case 'E':
          toggleExplode();
          break;
        case 's':
        case 'S':
          toggleSection();
          break;
        case 'l':
        case 'L':
          setCinemaLoop(!useAquariusStore.getState().cinemaLoop);
          break;
        case 'i':
        case 'I':
          toggleInspector();
          break;
        case '#':
          toggleShell();
          break;
        case ' ':
          if (target?.closest('button, a') || e.repeat) return;
          e.preventDefault();
          if (useAquariusStore.getState().systemState === 'cad') {
            const nextRun = !useAquariusStore.getState().computeRunning;
            useAquariusStore.getState().setComputeRunning(nextRun);
            void prototypeLiveMachine.setComputeRunning(nextRun);
          } else {
            togglePlaying();
          }
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [setSystemState, setView, toggleExplode, toggleSection, togglePlaying, setCinemaLoop, toggleInspector, toggleShell]);

  const chooseHardware = (hardware: 'sapphire' | 'benchtop') => {
    if (useAquariusStore.getState().systemState !== 'cad') {
      setSystemState('cad');
    }
    setCadHardware(hardware);
  };

  return (
    <>
      <AquariusTerminal />

      {watchdogPaused && (
        <div
          className="aq-watchdog-banner"
          role="status"
          aria-live="polite"
          data-watchdog-banner
        >
          <span>paused to keep this device responsive</span>
          <button
            type="button"
            className="aq-watchdog-resume"
            onClick={resumeFromWatchdog}
            data-watchdog-resume
          >
            resume
          </button>
        </div>
      )}

      <nav
        ref={barRef}
        aria-label="scene controls"
        className={`aq-bar ${visible || inspectorOpen || introPhase !== 'done' ? 'is-visible' : 'is-idle'}`}
        onClickCapture={() => {
          setVisible(true);
          scheduleHideRef.current?.();
        }}
        onFocusCapture={() => {
          interactingRef.current = true;
          setVisible(true);
        }}
        onBlurCapture={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            interactingRef.current = false;
            scheduleHideRef.current?.();
          }
        }}
        onPointerEnter={() => {
          interactingRef.current = true;
          setVisible(true);
        }}
        onPointerLeave={() => {
          interactingRef.current = false;
          scheduleHideRef.current?.();
        }}
      >
        <div className="aq-group aq-prototype-toggle" role="group" aria-label="hardware architecture">
          <button
            type="button"
            className={`aq-btn aq-prototype-word ${cadHardware === 'sapphire' ? 'is-active' : ''}`}
            onClick={() => chooseHardware('sapphire')}
            aria-label="monocrystalline sapphire shadow-hologram core"
            aria-pressed={cadHardware === 'sapphire'}
          >
            Sapphire
          </button>
          <span className="aq-prototype-slash" aria-hidden="true">/</span>
          <button
            type="button"
            className={`aq-btn aq-prototype-word ${cadHardware === 'benchtop' ? 'is-active' : ''}`}
            onClick={() => chooseHardware('benchtop')}
            aria-label="benchtop 240x80mm cast PMMA D12 ring"
            aria-pressed={cadHardware === 'benchtop'}
          >
            PMMA
          </button>
        </div>

        <div className="aq-group aq-slider-group">
          <button
            type="button"
            className={`aq-icon-btn ${sectionEnabled ? 'is-active' : ''}`}
            onClick={toggleSection}
            aria-label="section plane (s)"
            aria-pressed={sectionEnabled}
          >
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.35">
              <path d="M8 2.2A5.8 5.8 0 0 0 8 13.8Z" fill="currentColor" fillOpacity="0.18" />
              <line x1="8" y1="1.6" x2="8" y2="14.4" strokeDasharray="2 1.6" />
            </svg>
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.005}
            value={explode}
            onChange={(e) => setExplode(parseFloat(e.target.value))}
            aria-label="explode amount"
            aria-valuetext={`${Math.round(explode * 100)} percent`}
            className="aq-range aq-range-explode"
          />
        </div>

        <button
          type="button"
          className={`aq-icon-btn aq-shell-toggle ${!shellCollapsed ? 'is-active' : ''}`}
          onClick={toggleShell}
          aria-label="shell (#)"
          aria-pressed={!shellCollapsed}
        >
          #
        </button>

        <button
          type="button"
          className="aq-btn aq-f2-btn"
          onClick={() => prototypeLiveMachine.enterBiosMenu()}
          aria-label="Aquarius BIOS setup and OS sideloader (F2)"
          data-controlbar-bios
        >
          F2
        </button>

        <button
          type="button"
          className={`aq-icon-btn ${inspectorOpen ? 'is-active' : ''}`}
          onClick={toggleInspector}
          aria-label="equations and live state (i)"
          aria-pressed={inspectorOpen}
        >
          <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.3">
            <circle cx="8" cy="8" r="5.8" />
            <line x1="8" y1="7.2" x2="8" y2="11" strokeLinecap="round" />
            <circle cx="8" cy="5.1" r="0.65" fill="currentColor" stroke="none" />
          </svg>
        </button>
      </nav>
    </>
  );
}
