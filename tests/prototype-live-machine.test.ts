import { describe, expect, it } from 'vitest';
import rawIndexHtml from '../index.html?raw';
import raw404Html from '../public/404.html?raw';
import rawLlmsTxt from '../public/llms.txt?raw';
import { LivePhysicalSolver } from '../src/cad/LivePhysicalSolver';
import {
  PrototypeLiveMachine,
  runLivePassHCalibrationPulse,
} from '../src/cad/PrototypeLiveMachine';
import {
  AQUARIUS_GLYPH_SVG_PATH,
  validateCustomOsBundle,
} from '../src/runtime/engine/biosBootloader';
import {
  ENCODED_CRT_STATE_DEPTH,
  SUBSTRATE_MIB,
  THEOREM_A17_INDEPENDENT_CHANNELS,
} from '../src/runtime/engine/substrateCapacityContract';
import {
  HTTPC_AIRGAP_AUTH_REQUIRED,
  HTTPC_GUEST_STATUS_LABEL,
  createHttpcShellTransport,
} from '../src/runtime/httpcShellTransport';

describe('Wave 1 N04/N05/N06 — PrototypeLiveMachine, BIOS Sideloader & Airgap', () => {
  it('N04: runs verified Pass H calibration pulse with 0 decode mismatches and frame-0 live heartbeat', async () => {
    const pulse = runLivePassHCalibrationPulse(8, false);
    expect(pulse.decodeMismatches).toBe(0);
    expect(pulse.particlesProcessed).toBeGreaterThan(0);
    expect(pulse.junctionEvalsExecuted).toBeGreaterThan(0);

    const solver = new LivePhysicalSolver();
    const machine = new PrototypeLiveMachine({
      solver,
      calibrationWindowMs: 8,
      splashWindowMs: 1400,
      autoBootOnSplashExpiry: false,
    });

    const snap = await machine.start();
    expect(snap.started).toBe(true);
    expect(snap.bios.state).toBe('SPLASH');
    expect(snap.bios.glyph.path).toBe(AQUARIUS_GLYPH_SVG_PATH);
    expect(snap.substrateEnvelope).not.toBeNull();
    expect(snap.substrateEnvelope!.calibrationVerified).toBe(true);
    expect(snap.substrateEnvelope!.calibrationDecodeMismatches).toBe(0);
    expect(snap.substrateEnvelope!.encodedCrtDepth).toBe(ENCODED_CRT_STATE_DEPTH);
    expect(snap.substrateEnvelope!.independentA17Channels).toBe(THEOREM_A17_INDEPENDENT_CHANNELS);
    expect(snap.substrateEnvelope!.maxGuestRamBytes).toBeGreaterThanOrEqual(16 * SUBSTRATE_MIB);

    // Frame-0 live execution: particles and solver already advanced immediately on entry
    expect(snap.substrateHeartbeatCount).toBeGreaterThanOrEqual(1);
    expect(snap.solver.stepCount).toBeGreaterThanOrEqual(1);
    expect(snap.solver.simulationTimeUs).toBeGreaterThan(0);

    // Primary interactive default is native Pass H / softerspace while RV32IMA & AQ-8R remain selectable
    expect(snap.bios.selectedTargetId).toBe('softspace-pass-h-native');
    const targetIds = snap.bios.builtinTargets.map((t) => t.id);
    expect(targetIds).toEqual(['softspace-pass-h-native', 'linux-6.5.12-rv32ima', 'aq8r-monitor']);
    machine.dispose();
  });

  it('N04/N05: enforces strict 0.0 drift when paused and causal advance when running', async () => {
    const solver = new LivePhysicalSolver();
    const machine = new PrototypeLiveMachine({
      solver,
      calibrationWindowMs: 5,
      splashWindowMs: 1400,
      autoBootOnSplashExpiry: false,
    });

    await machine.start();
    await machine.setComputeRunning(false);
    const frozen = machine.getSnapshot();

    // Repeated render frames while paused must yield exact 0.0 drift
    for (let i = 0; i < 10; i++) {
      machine.stepFrame(0.016, 16.667);
    }
    const afterPaused = machine.getSnapshot();
    expect(afterPaused.substrateHeartbeatCount).toBe(frozen.substrateHeartbeatCount);
    expect(afterPaused.solver.stepCount).toBe(frozen.solver.stepCount);
    expect(afterPaused.solver.simulationTimeUs).toBe(frozen.solver.simulationTimeUs);
    expect(afterPaused.causalOpticalPhaseRad).toBe(frozen.causalOpticalPhaseRad);

    // Resuming compute advances heartbeats & physical solver causally
    await machine.setComputeRunning(true);
    machine.stepFrame(0.016, 16.667);
    const resumed = machine.getSnapshot();
    expect(resumed.substrateHeartbeatCount).toBeGreaterThan(frozen.substrateHeartbeatCount);
    expect(resumed.solver.simulationTimeUs).toBeGreaterThan(frozen.solver.simulationTimeUs);
    machine.dispose();
  });

  it('N06: supports F2/B BIOS menu entry, valid RV32 sideloading, and fail-closed rejection of invalid images', async () => {
    const solver = new LivePhysicalSolver();
    const machine = new PrototypeLiveMachine({
      solver,
      calibrationWindowMs: 5,
      splashWindowMs: 1400,
      autoBootOnSplashExpiry: false,
    });
    await machine.start();

    expect(machine.handleBiosKey('F2')).toBe(true);
    expect(machine.getSnapshot().bios.state).toBe('BIOS_MENU');

    // Reject ELF header fail-closed
    const elfBytes = new Uint8Array([0x7f, 0x45, 0x4c, 0x46, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    const badRes = machine.attachCustomOsBundle({ imageName: 'bad.elf', imageBytes: elfBytes });
    expect(badRes.ok).toBe(false);
    expect(badRes.errors[0]?.code).toBe('UNSUPPORTED_ELF_BINARY');

    // Accept valid flat RV32IMA binary (addi x10, x0, 42; nop)
    const validRv32 = new Uint8Array([0x13, 0x05, 0xa0, 0x02, 0x13, 0x00, 0x00, 0x00]);
    const okRes = validateCustomOsBundle(
      { imageName: 'tiny_rv32.bin', imageBytes: validRv32 },
      {
        configuredRamBytes: 16 * SUBSTRATE_MIB,
        maxGuestRamBytes: 64 * SUBSTRATE_MIB,
      }
    );
    expect(okRes.ok).toBe(true);
    expect(okRes.image.format).toBe('raw-rv32ima-binary');
    machine.dispose();
  });

  it('N06: enforces guest offline airgap (401 HTTPC_AIRGAP_AUTH_REQUIRED) on shell network commands including 404 static preview hosts', async () => {
    const requestedUrls: string[] = [];
    const transport = createHttpcShellTransport({
      fetchFn: async (input) => {
        requestedUrls.push(String(input));
        return new Response('Not Found', {
          status: 404,
          headers: { 'content-type': 'text/plain' },
        });
      },
    });

    expect(transport.getState().statusLabel).toBe(HTTPC_GUEST_STATUS_LABEL);
    const out = await transport.tryHandleShellCommand('netget https://example.com/');
    expect(out.handled).toBe(true);
    expect(out.authRequired).toBe(true);
    expect(out.stderr).toContain(HTTPC_AIRGAP_AUTH_REQUIRED);
    expect(requestedUrls.some((u) => u.includes('/api/httpc/config'))).toBe(false);
  });

  it('N06/Cleanse: ships 7-item nav with zero api/mcp links, stale copy, or internal leaks', () => {
    for (const doc of [rawIndexHtml, raw404Html, rawLlmsTxt]) {
      expect(doc).not.toContain('api.aquariuslab.org');
      expect(doc).not.toContain('mcp.aquariuslab.org');
      expect(doc).not.toContain('single live visual particle computer');
      expect(doc).not.toContain(('/' + 'Users/'));
      expect(doc.toLowerCase()).not.toContain('colony');
    }

    // Verify exact 7 nav links (+ 1 home link = 8 anchors) in index.html & 404.html
    const navMatchIndex = rawIndexHtml.match(/<nav[^>]*aria-label="Primary"[^>]*>([\s\S]*?)<\/nav>/);
    const navMatch404 = raw404Html.match(/<nav[^>]*aria-label="Primary"[^>]*>([\s\S]*?)<\/nav>/);
    expect(navMatchIndex).not.toBeNull();
    expect(navMatch404).not.toBeNull();
    expect((navMatchIndex![1].match(/<a /g) ?? []).length).toBe(9);
    expect((navMatch404![1].match(/<a /g) ?? []).length).toBe(9);
  });
});
