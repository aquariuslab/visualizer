import { describe, expect, it, beforeEach } from 'vitest';
import {
  AQ8R_CHANNEL_BYTE_COUNT,
  AQ8R_RAM_BYTE_COUNT,
  AQ8R_REG_BYTE_COUNT,
  CHANNEL_RADIX_K,
  CHANNEL_RADIX_M,
  CHANNEL_SLOT_OFFSET,
  SHELL_COLOR_BANDS,
  advanceChannelParticleF32,
  auditChannelMarginsF32,
  buildBenchPatternBytes,
  channelSymbolsToRgb,
  decodeChannelFromPositionF32,
  decodeChannelsToByte,
  encodeByteToChannels,
  getChannelTableBundle,
  packAq8rStateBytes,
  writeChannelParticleF32,
} from '../src/math/particleChannels';
import { ChannelParticlesSystem, TIER_PARTICLES_PER_BYTE } from '../src/scene/ChannelParticles';
import { createSectionUniforms } from '../src/scene/Materials';
import { assembleAq8r } from '../src/computer/assembler';
import { MONITOR_ROM_WORDS } from '../src/computer/monitorRom';
import { AQ8R_NETLIST, Aq8rJunctionMachine, EXT } from '../src/computer/netlist';
import { PARTICLES_CHANNEL_LEGEND } from '../src/ui/AquariusTerminal';
import { useAquariusStore } from '../src/state/store';
import channelParticlesSrc from '../src/scene/ChannelParticles.ts?raw';
import aquariusTerminalSrc from '../src/ui/AquariusTerminal.tsx?raw';

function rgbToHueDeg(r: number, g: number, b: number): number {
  const maxC = Math.max(r, g, b);
  const minC = Math.min(r, g, b);
  const d = maxC - minC;
  if (d < 1e-9) return 0;
  let h = 0;
  if (maxC === r) h = ((g - b) / d) % 6;
  else if (maxC === g) h = (b - r) / d + 2;
  else h = (r - g) / d + 4;
  return ((h * 60) % 360 + 360) % 360;
}

describe('Job 74 — Particles view multi-channel frequency encoding, decode, colour & parity', () => {
  beforeEach(() => {
    useAquariusStore.setState({
      systemState: 'vessel',
      view: 'pole',
      particlesProgramActive: false,
    });
  });

  it('bijects every byte b in 0..255 to b = k + 12m + 144s with k, m in Z/12 and s in {0, 1}', () => {
    const seen = new Set<string>();
    for (let b = 0; b < 256; b++) {
      const { k, m, s } = encodeByteToChannels(b);
      expect(k).toBeGreaterThanOrEqual(0);
      expect(k).toBeLessThan(CHANNEL_RADIX_K);
      expect(m).toBeGreaterThanOrEqual(0);
      expect(m).toBeLessThan(CHANNEL_RADIX_M);
      expect(s === 0 || s === 1).toBe(true);
      expect(decodeChannelsToByte(k, m, s)).toBe(b);
      seen.add(`${k}:${m}:${s}`);
    }
    expect(seen.size).toBe(256);
    expect(AQ8R_RAM_BYTE_COUNT).toBe(240);
    expect(AQ8R_REG_BYTE_COUNT).toBe(7);
    expect(AQ8R_CHANNEL_BYTE_COUNT).toBe(247);
  });

  it('maps decoded (k, m, s) to exact hue 360*k/12, monotonic brightness in m/12, and disjoint shell bands', () => {
    const uniqueColors = new Set<string>();
    for (let s = 0; s <= 1; s++) {
      for (let k = 0; k < 12; k++) {
        let prevMax = -1;
        for (let m = 0; m < 12; m++) {
          const b = decodeChannelsToByte(k, m, s);
          if (b > 255) continue;
          const [r, g, bl] = channelSymbolsToRgb(k, m, s);
          const expectedHue = (360 * k) / 12;
          const measuredHue = rgbToHueDeg(r, g, bl);
          const hueDiff = Math.min(
            Math.abs(measuredHue - expectedHue),
            360 - Math.abs(measuredHue - expectedHue)
          );
          expect(hueDiff).toBeLessThan(1e-6);

          const maxC = Math.max(r, g, bl);
          const minC = Math.min(r, g, bl);
          const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
          expect(sat).toBeCloseTo(SHELL_COLOR_BANDS[s][0], 6);
          expect(maxC).toBeGreaterThan(prevMax);
          prevMax = maxC;

          uniqueColors.add(`${r.toFixed(6)},${g.toFixed(6)},${bl.toFixed(6)}`);
        }
      }
    }
    expect(uniqueColors.size).toBe(256);
  });

  it('round-trips every particle from 3D world position with 0 mismatches and channels-bench margins', () => {
    const tables = getChannelTableBundle();
    const bench = buildBenchPatternBytes();
    const perByte = 12;
    const N = AQ8R_CHANNEL_BYTE_COUNT * perByte;
    const expectedPerParticle = new Uint8Array(N);
    const positions = new Float32Array(N * 4);

    for (const tSec of [0.0, 2.75, 17.5, 29.9]) {
      let mismatches = 0;
      for (let idx = 0; idx < N; idx++) {
        const slot = Math.floor(idx / perByte);
        const b = bench[slot];
        expectedPerParticle[idx] = b;
        const ph = writeChannelParticleF32(idx, b);
        const [xw, yw, zw] = advanceChannelParticleF32(tables, idx, ph.psi0, ph.lam0, ph.shell, tSec);
        positions[idx * 4 + 0] = xw;
        positions[idx * 4 + 1] = yw;
        positions[idx * 4 + 2] = zw;
        positions[idx * 4 + 3] = idx % 12;

        const dec = decodeChannelFromPositionF32(tables, idx, xw, yw, zw, tSec);
        if (dec.byte !== b) mismatches++;
      }
      expect(mismatches).toBe(0);

      const margins = auditChannelMarginsF32(tables, positions, expectedPerParticle, tSec);
      expect(margins.passed).toBe(true);
      expect(margins.psiMarginRatio).toBeGreaterThan(20000);
      expect(margins.lamMarginRatio).toBeGreaterThan(50000);
      expect(margins.shellMarginRatio).toBeGreaterThan(10000);
      expect(margins.dist3dMarginRatio).toBeGreaterThan(2000);
    }
  });

  it('allocates scaled particle groups per tier and verifies live AQ-8R RAM + registers at 0 mismatches on WebGL2 fallback', async () => {
    const section = createSectionUniforms();
    const sysLow = new ChannelParticlesSystem(null, 'low', section);
    const sysMed = new ChannelParticlesSystem(null, 'medium', section);
    const sysHigh = new ChannelParticlesSystem(null, 'high', section);

    try {
      expect(sysLow.byteSlots).toBe(247);
      expect(sysLow.totalParticles).toBe(247 * TIER_PARTICLES_PER_BYTE.low);
      expect(sysMed.totalParticles).toBe(247 * TIER_PARTICLES_PER_BYTE.medium);
      expect(sysHigh.totalParticles).toBe(247 * TIER_PARTICLES_PER_BYTE.high);
      expect(sysLow.totalParticles).toBeLessThan(sysMed.totalParticles);
      expect(sysMed.totalParticles).toBeLessThan(sysHigh.totalParticles);

      // 1. Bench pattern audit -> 0 mismatches
      const benchAudit = await sysLow.runFullParityAudit(buildBenchPatternBytes(), 17.5, 'bench');
      expect(benchAudit.passed).toBe(true);
      expect(benchAudit.totalMismatches).toBe(0);
      expect(benchAudit.colorMismatches).toBe(0);

      // 2. Live AQ-8R program execution (boot, poke 0x10 42, peek 0x10, fib 10, run OK)
      const machine = new Aq8rJunctionMachine(MONITOR_ROM_WORDS, AQ8R_NETLIST);
      let transcript = '';
      machine.bus.onTxByte = (b) => {
        transcript += String.fromCharCode(b);
      };
      const feed = (s: string) => {
        for (let i = 0; i < s.length; i++) machine.bus.rxQueue.push(s.charCodeAt(i) & 0xff);
      };

      const asmUser = assembleAq8r(
        "ldi r0, 'O'\nst r0, [0xF0]\nldi r0, 'K'\nst r0, [0xF0]\nldi r0, 10\nst r0, [0xF0]\nret",
        0x800
      );
      const hexLine = Array.from(asmUser.words, (w) =>
        w.toString(16).toUpperCase().padStart(4, '0')
      ).join(' ');

      const deltas = new Float32Array(12 * 4);
      const stepAndCheck = async (cycles: number, tSec: number) => {
        for (let i = 0; i < cycles; i++) machine.stepCycle();
        const snap = machine.snapshot();
        const nCpu = AQ8R_NETLIST.junctionCount;
        const bits = new Uint8Array(nCpu);
        const pressures = new Float32Array(nCpu);
        for (let i = 0; i < nCpu; i++) {
          bits[i] = machine.signals[EXT.COUNT + i];
          pressures[i] = machine.pressures[EXT.COUNT + i];
        }
        sysLow.update({
          timeSec: tSec,
          cameraLocalPos: [25.8, 0.5, -0.2],
          vesselDeltas: deltas,
          explode: 0,
          source: 'program',
          gpuKernel: null,
          telemetry: {
            regs: snap.regs,
            pc: snap.pc,
            z: snap.z,
            c: snap.c,
            halt: snap.halt,
            cycles: snap.cycles,
            junctionCount: nCpu,
            romFetchAddr: machine.romU11.lastFetchAddr,
            fetchedWord: machine.lastFetchedWord,
            ramAccessAddr: machine.ramJunctions.lastAccessAddr,
            ramWasWrite: machine.ramJunctions.lastWasWrite,
            bits,
            pressures,
            ramBytes: snap.ram,
            version: snap.cycles,
          },
        });

        const live = sysLow.getLiveParity();
        expect(live.passed).toBe(true);
        expect(live.totalMismatches).toBe(0);
        expect(live.checkedParticles).toBe(sysLow.totalParticles);

        // Second frame with same machine state must do 0 phase writes (writes ONLY when machine writes!)
        sysLow.update({
          timeSec: tSec + 0.016,
          cameraLocalPos: [25.8, 0.5, -0.2],
          vesselDeltas: deltas,
          explode: 0,
          source: 'program',
          gpuKernel: null,
          telemetry: {
            regs: snap.regs,
            pc: snap.pc,
            z: snap.z,
            c: snap.c,
            halt: snap.halt,
            cycles: snap.cycles,
            junctionCount: nCpu,
            romFetchAddr: machine.romU11.lastFetchAddr,
            fetchedWord: machine.lastFetchedWord,
            ramAccessAddr: machine.ramJunctions.lastAccessAddr,
            ramWasWrite: machine.ramJunctions.lastWasWrite,
            bits,
            pressures,
            ramBytes: snap.ram,
            version: snap.cycles,
          },
        });
        expect(sysLow.getLiveParity().writesThisFrame).toBe(0);
        expect(sysLow.getLiveParity().totalMismatches).toBe(0);

        const stateBytes = packAq8rStateBytes(
          snap.ram,
          snap.regs,
          snap.pc,
          snap.z,
          snap.c,
          snap.halt
        );
        const audit = await sysLow.runFullParityAudit(stateBytes, tSec, 'program');
        expect(audit.passed).toBe(true);
        expect(audit.totalMismatches).toBe(0);
        expect(audit.ramMismatches).toBe(0);
        expect(audit.regMismatches).toBe(0);
        expect(audit.colorMismatches).toBe(0);
        return { snap, stateBytes };
      };

      await stepAndCheck(600, 1.0);
      feed('poke 0x10 42\n');
      const afterPoke = await stepAndCheck(1800, 4.5);
      expect(afterPoke.stateBytes[0x10]).toBe(42);

      feed('peek 0x10\n');
      await stepAndCheck(1800, 8.2);
      expect(transcript).toContain('0x2A (42)');

      feed('fib 10\n');
      await stepAndCheck(900, 12.1);
      const afterFib = await stepAndCheck(2300, 17.5);
      expect(transcript).toContain('0 1 1 2 3 5 8 13 21 34');
      expect(afterFib.stateBytes[CHANNEL_SLOT_OFFSET.PC_LO]).toBe(afterFib.snap.pc & 0xff);
      expect(afterFib.stateBytes[CHANNEL_SLOT_OFFSET.PC_HI]).toBe((afterFib.snap.pc >> 8) & 0x0f);

      feed(`run ${hexLine}\n`);
      await stepAndCheck(3000, 23.4);
      expect(transcript).toContain('OK');
    } finally {
      sysLow.dispose();
      sysMed.dispose();
      sysHigh.dispose();
    }
  });

  it('enforces decoded-only colour isolation, scribed frequency-channel legend, bench label, and Particles store navigation', () => {
    // Pass 3 (decodeAndColor) must NEVER bind phaseStateBuf
    const decodeFnSection = channelParticlesSrc.slice(
      channelParticlesSrc.indexOf('fn decodeAndColor'),
      channelParticlesSrc.indexOf('function buildParticleQuadGeometry')
    );
    expect(decodeFnSection).toContain('symbols_to_rgb(k_rec, m_rec, s_rec)');
    expect(decodeFnSection).not.toContain('phaseState');
    expect(decodeFnSection).not.toContain('psi0');
    expect(decodeFnSection).not.toContain('lam0');

    // Scribed one-line legend with exact channel terms
    expect(PARTICLES_CHANNEL_LEGEND).toContain('each byte b = k + 12m + 144s');
    expect(PARTICLES_CHANNEL_LEGEND).toContain('hue = meridional symbol k');
    expect(PARTICLES_CHANNEL_LEGEND).toContain('brightness = swirl symbol m');
    expect(PARTICLES_CHANNEL_LEGEND).toContain('band = shell s');
    expect(PARTICLES_CHANNEL_LEGEND.split('\n')).toHaveLength(1);
    expect(aquariusTerminalSrc).toContain('bench pattern');

    // Store navigation keeps Particles view active across camera angle switches
    useAquariusStore.getState().setSystemState('particles');
    expect(useAquariusStore.getState().systemState).toBe('particles');
    expect(useAquariusStore.getState().particlesProgramActive).toBe(false);

    useAquariusStore.getState().setView('ring');
    expect(useAquariusStore.getState().systemState).toBe('particles');
    expect(useAquariusStore.getState().view).toBe('ring');

    useAquariusStore.getState().setParticlesProgramActive(true);
    expect(useAquariusStore.getState().particlesProgramActive).toBe(true);
  });
});
