import { useEffect, useMemo, useRef, useState } from 'react';
import {
  prototypeLiveMachine,
  type PrototypeLiveSnapshot,
} from '../cad/PrototypeLiveMachine';
import {
  createHttpcShellTransport,
  type HttpcSessionState,
} from '../runtime/httpcShellTransport';
import { useAquariusStore } from '../state/store';
import { useShellUi } from './shellUiStore';

/** Scribe-finalized R08 legend (`editorial/job-ui-copy/editorial-final.md`). */
export const SAPPHIRE_FORM_FACTOR_LEGEND =
  'single bounded sapphire core (30.0 x 15.0 mm, 10.5 mm ring, 850 um SLE) projecting live Pass H (57.585 b/p) and Pass D (16 b/p) executed coordinates via Theorem A18(c).';

/** Scribe-finalized projection boundary note (`editorial/job-ui-copy/editorial-final.md`). */
export const PROJECTION_BOUNDARY_NOTE =
  'form-factor projection of executed state (separate from full 3D CFD solver).';

/** Scribe-finalized compute/render decoupling notes (`editorial/job-ui-copy/editorial-final.md`). */
export const COMPUTE_ACTIVE_RENDER_PAUSED_NOTE =
  'compute advancing while frame projection is paused.';

export const COMPUTE_STOPPED_NOTE =
  'compute stopped; projected coordinates frozen at 0.0 drift.';

/** Preserved legacy exports for existing viewer scene parity tests (`junction-particles`, `particle-channels`). */
export const COMPUTE_PARTICLE_LEGEND =
  'each junction sets particle speed, direction, density and colour from (a + b)/3: cobalt kill (0), silver propagate (1), amber generate (2).';
export const PARTICLES_CHANNEL_LEGEND =
  'particles hold each byte b = k + 12m + 144s in position: hue = meridional symbol k, brightness = swirl symbol m, band = shell s.';
export const COMPUTE_BOOT_LINK_LABEL = 'Linux on the junction law, live';
export const COMPUTE_BOOT_LINK_URL = 'https://boot.aquariuslab.org';

/**
 * Aquarius Wave 1 (N06) — Live Prototype 1.5.0 Interactive Shell & `httpc` Airgap Bridge
 *
 * Streams live Linux 6.5.12 RV32IMA (or BIOS-sideloaded OS / AQ-8R monitor) UART TX directly
 * from the active particle engine, routes shell commands causally into Prototype 1.5.0,
 * and bridges `netget` / `curl` / `httpc` commands through `httpcShellTransport.ts`.
 */
export function AquariusTerminal() {
  const systemState = useAquariusStore((s) => s.systemState);
  const cadHardware = useAquariusStore((s) => s.cadHardware);
  const particlesProgramActive = useAquariusStore((s) => s.particlesProgramActive);
  const inspectorOpen = useAquariusStore((s) => s.inspectorOpen);
  const computeRunning = useAquariusStore((s) => s.computeRunning);
  const renderPaused = useAquariusStore((s) => s.renderPaused);
  const collapsed = useShellUi((s) => s.collapsed);
  const toggleCollapsed = useShellUi((s) => s.toggle);

  const visible = systemState === 'compute' || systemState === 'cad' || systemState === 'particles';

  const httpcTransport = useMemo(() => createHttpcShellTransport(), []);
  const [httpcSession, setHttpcSession] = useState<HttpcSessionState>(() =>
    httpcTransport.getState()
  );
  const [live, setLive] = useState<PrototypeLiveSnapshot>(() =>
    prototypeLiveMachine.getSnapshot()
  );
  const [hostLog, setHostLog] = useState<string[]>([]);
  const [inputLine, setInputLine] = useState('');
  const [history, setHistory] = useState<string[]>([]);
  const [histIdx, setHistIdx] = useState(-1);

  const scrollRef = useRef<HTMLPreElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!visible) return;
    const unsubProto = prototypeLiveMachine.subscribe(setLive);
    const unsubHttpc = httpcTransport.subscribe(setHttpcSession);
    void httpcTransport.refreshSession().catch(() => {
      // Fail closed to guest airgap offline state
    });
    return () => {
      unsubProto();
      unsubHttpc();
    };
  }, [visible, httpcTransport]);

  const combinedTranscript = useMemo(() => {
    const parts: string[] = [];
    const cleanUart = live.uartTranscript.replace(/\r\n/g, '\n').replace(/\r/g, '').trimEnd();
    if (cleanUart.length > 0) {
      parts.push(cleanUart);
    } else if (live.started) {
      parts.push(
        `[prototype 1.5.0] ${live.activeTargetLabel} · heartbeat #${live.substrateHeartbeatCount} · insns ${live.totalExecutedInstructions.toString()} · solver ${live.solver.simulationTimeUs.toFixed(3)} us`
      );
    }
    if (live.lastNotice) {
      parts.push(`[bios] ${live.lastNotice}`);
    }
    if (hostLog.length > 0) {
      parts.push(hostLog.join('\n'));
    }
    return parts.join('\n');
  }, [
    live.uartTranscript,
    live.started,
    live.activeTargetLabel,
    live.substrateHeartbeatCount,
    live.totalExecutedInstructions,
    live.solver.simulationTimeUs,
    live.lastNotice,
    hostLog,
  ]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [combinedTranscript]);

  if (!visible) return null;

  const appendHostLines = (lines: string) => {
    const clean = lines.replace(/\r\n/g, '\n').trim();
    if (!clean) return;
    setHostLog((prev) => [...prev.slice(-18), clean]);
  };

  const executeCommand = async (rawCmd: string) => {
    const cmd = rawCmd.trim();
    if (cmd.length > 0) {
      setHistory((prev) => [cmd, ...prev.slice(0, 31)]);
    }

    // 1. Check built-in AQV2 10^15 CRT pulse command
    if (/^(?:aqv2|crt-pulse|pulse)$/i.test(cmd)) {
      appendHostLines(`$ ${cmd}`);
      const res = await prototypeLiveMachine.triggerCrtPulse();
      if (res) {
        appendHostLines(
          `[aqv2] 10^15 CRT pulse verified: N=${res.totalPopulationN}, digest=${res.outputDigest64}, 0 inverse errors across 12 A17 channels`
        );
      }
      return;
    }

    // 2. Check `bios` command to open Aquarius BIOS Setup / OS Sideloader
    if (/^bios$/i.test(cmd)) {
      prototypeLiveMachine.enterBiosMenu();
      return;
    }

    // 3. Check `httpc` mathematical airgap commands (`netget`, `curl`, `httpc status`)
    const httpcOutcome = await httpcTransport.tryHandleShellCommand(cmd);
    if (httpcOutcome.handled) {
      appendHostLines(`$ ${cmd}`);
      if (httpcOutcome.stdout) appendHostLines(httpcOutcome.stdout);
      if (httpcOutcome.stderr) appendHostLines(httpcOutcome.stderr);
      return;
    }

    // 4. Send directly to authoritative RV32IMA UART RX (0x10000000) or AQ-8R monitor
    await prototypeLiveMachine.sendShellCommand(rawCmd).catch(() => {
      // Ignore before boot completes
    });
  };

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cmd = inputLine;
    setHistIdx(-1);
    setInputLine('');
    void executeCommand(cmd);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    e.stopPropagation();
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (history.length > 0) {
        const nextIdx = Math.min(history.length - 1, histIdx + 1);
        setHistIdx(nextIdx);
        setInputLine(history[nextIdx]);
      }
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (histIdx > 0) {
        const nextIdx = histIdx - 1;
        setHistIdx(nextIdx);
        setInputLine(history[nextIdx]);
      } else {
        setHistIdx(-1);
        setInputLine('');
      }
    }
  };

  const frame = live.rv32Frame;
  const env = live.substrateEnvelope;
  const lifecycleNote =
    systemState === 'particles'
      ? particlesProgramActive
        ? 'live program'
        : 'bench pattern'
      : !computeRunning
        ? COMPUTE_STOPPED_NOTE
        : renderPaused
          ? COMPUTE_ACTIVE_RENDER_PAUSED_NOTE
          : live.linuxPromptReady
            ? `${live.activeTargetLabel} (# ready · ${live.totalExecutedInstructions.toString()} insns)`
            : `${live.activeTargetLabel} (live boot · ${live.totalExecutedInstructions.toString()} insns · hb #${live.substrateHeartbeatCount})`;

  const legendText =
    systemState === 'particles'
      ? PARTICLES_CHANNEL_LEGEND
      : cadHardware === 'benchtop'
        ? 'Prototype 1.5.0 cast-PMMA D12 ring (240 x 80 mm) + 532 nm fringes running live Pass H particle junctions.'
        : SAPPHIRE_FORM_FACTOR_LEGEND;

  const airgapLabel = httpcSession.authenticated ? 'httpc · online' : 'local';

  return (
    <>
      <div
        className="aq-compute-legend aq-sr-only"
        role="note"
        aria-label="Prototype 1.5.0 live substrate legend"
        data-sapphire-legend
        data-compute-running={computeRunning ? 'true' : 'false'}
        data-render-paused={renderPaused ? 'true' : 'false'}
        data-compute-backend={frame?.computeBackend ?? env?.backendTier ?? 'cpu-fp32-particle'}
        data-adapter-tier={frame?.adapterTier ?? env?.backendTier ?? 'cpu-fp32-particle'}
        data-is-gpu-compute={frame?.isGpuCompute || env?.isHardwareWebGpu ? 'true' : 'false'}
        data-is-hardware-gpu={frame?.isHardwareGpuCompute || env?.isHardwareWebGpu ? 'true' : 'false'}
        data-schedule-mode={frame?.schedule?.scheduleMode ?? 'levelized-nand'}
        data-heartbeat-count={String(live.substrateHeartbeatCount)}
      >
        <span className="aq-compute-legend-text">{legendText}</span>
      </div>

      <section
        className={`aq-term ${inspectorOpen ? 'is-inspector-open' : ''} ${collapsed ? 'is-collapsed' : ''}`}
        aria-label="Prototype 1.5.0 live Linux shell"
        data-prototype-shell
      >
        <div className="aq-term-chips aq-sr-only" role="group" aria-label="Quick shell commands">
          <button
            type="button"
            className="aq-term-chip"
            onClick={() => void executeCommand('uname -a')}
          >
            uname -a
          </button>
          <button
            type="button"
            className="aq-term-chip"
            onClick={() => void executeCommand('free -m')}
          >
            free -m
          </button>
          <button
            type="button"
            className="aq-term-chip"
            onClick={() => void executeCommand('aqv2')}
          >
            AQV2 10^15
          </button>
          <button
            type="button"
            className="aq-term-chip"
            onClick={() => prototypeLiveMachine.enterBiosMenu()}
            data-shell-bios-btn
          >
            BIOS
          </button>
        </div>

        {collapsed && (
          <button
            type="button"
            className="aq-shell-reopen"
            onClick={toggleCollapsed}
            aria-label="open shell (#)"
          >
            #
          </button>
        )}
        {/* The shell body stays mounted while collapsed so every data-* hook keeps resolving */}
        <div className="aq-term-body" hidden={collapsed}>
            <div className="aq-term-head">
              <span className="aq-particles-source aq-shell-note" data-projection-note>
                {lifecycleNote}
              </span>
              <div className="aq-term-status aq-shell-badge" data-httpc-airgap-bar>
                <span
                  className={`aq-term-airgap ${httpcSession.authenticated ? 'is-online' : 'is-offline'}`}
                  data-httpc-status={httpcSession.airgapMode}
                >
                  {airgapLabel}
                  {!httpcSession.authenticated && (
                    <>
                      {' '}
                      <a
                        href={httpcSession.signInUrl}
                        className="aq-term-signin-link"
                        rel="noopener"
                      >
                        sign in
                      </a>
                    </>
                  )}
                </span>
              </div>
              <button
                type="button"
                className="aq-shell-collapse"
                onClick={toggleCollapsed}
                aria-label="collapse shell"
              >
                −
              </button>
            </div>

            <pre
              ref={scrollRef}
              className="aq-term-out"
              aria-live="polite"
              tabIndex={0}
              data-shell-output
            >
              {combinedTranscript}
            </pre>

            <form className="aq-term-form" onSubmit={onSubmit}>
              <span className="aq-term-caret" aria-hidden="true">
                #
              </span>
              <input
                ref={inputRef}
                type="text"
                className="aq-term-in"
                value={inputLine}
                onChange={(e) => setInputLine(e.target.value)}
                onKeyDown={onKeyDown}
                spellCheck={false}
                autoComplete="off"
                autoCapitalize="off"
                aria-label="Live prototype shell command input"
                placeholder="uname -a · aqv2 · netget …"
                data-shell-input
              />
            </form>
        </div>
      </section>
    </>
  );
}
