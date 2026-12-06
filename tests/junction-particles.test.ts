import { describe, expect, it } from 'vitest';
import {
  DELTA_P,
  THETA_NAND_OPTIMAL,
  THETA_NOR_OPTIMAL,
  junctionPressureA10,
  junctionReadoutA10,
} from '../src/math/junction';
import {
  countActiveJunctionParticles,
  evalJunctionParticleFlow,
  evalJunctionParticleKinematics,
  junctionSlotRank,
} from '../src/math/junctionParticles';
import {
  JUNCTION_TRIT_NAMES,
  JUNCTION_TRIT_PALETTE,
  carryTritFromPressure,
  mapJunctionStateToColorIndex,
  resolveJunctionColor,
} from '../src/math/junctionColor';
import { assembleAq8r } from '../src/computer/assembler';
import { MONITOR_ROM_WORDS } from '../src/computer/monitorRom';
import { AQ8R_NETLIST, Aq8rJunctionMachine, EXT } from '../src/computer/netlist';
import { Aq8rMachine3D } from '../src/scene/Aq8rMachine3D';
import { COMPUTE_PARTICLE_LEGEND } from '../src/ui/AquariusTerminal';
import aquariusSceneSrc from '../src/scene/AquariusScene.tsx?raw';
import aq8rMachineSrc from '../src/scene/Aq8rMachine3D.ts?raw';

describe('Job 37 — A10 junction-driven particle computer exactness', () => {
  it('maps exact Theorem A10 pressure P_j = (a + b)/3 ΔP to speed, direction, and density', () => {
    // (0, 0) -> P_j = 0, NAND y = 1
    const p0 = junctionPressureA10(0, 0, DELTA_P);
    const y0 = junctionReadoutA10(0, 0, THETA_NAND_OPTIMAL, DELTA_P);
    const f0 = evalJunctionParticleFlow(p0, y0);
    expect(p0).toBeCloseTo(0, 12);
    expect(f0.outBit).toBe(1);
    expect(f0.direction).toBe(1);
    expect(f0.speed).toBeCloseTo(0.45, 10);
    expect(f0.density).toBeCloseTo(0.35, 10);

    // (0, 1) -> P_j = 1/3, NAND y = 1
    const p1 = junctionPressureA10(0, 1, DELTA_P);
    const y1 = junctionReadoutA10(0, 1, THETA_NAND_OPTIMAL, DELTA_P);
    const f1 = evalJunctionParticleFlow(p1, y1);
    expect(p1).toBeCloseTo(1 / 3, 12);
    expect(f1.outBit).toBe(1);
    expect(f1.direction).toBe(1);
    expect(f1.speed).toBeCloseTo(1.25, 10);
    expect(f1.density).toBeCloseTo(0.675, 10);

    // (1, 1) -> P_j = 2/3, NAND y = 0
    const p2 = junctionPressureA10(1, 1, DELTA_P);
    const y2 = junctionReadoutA10(1, 1, THETA_NAND_OPTIMAL, DELTA_P);
    const f2 = evalJunctionParticleFlow(p2, y2);
    expect(p2).toBeCloseTo(2 / 3, 12);
    expect(f2.outBit).toBe(0);
    expect(f2.direction).toBe(-1);
    expect(f2.speed).toBeCloseTo(2.05, 10);
    expect(f2.density).toBeCloseTo(1.0, 10);

    // NOR-programmed ROM leaf: inputs (0, 1) -> P_j = 1/3, theta = 1/6 -> y = 0 (falling)
    const yNor = junctionReadoutA10(0, 1, THETA_NOR_OPTIMAL, DELTA_P);
    const fNor = evalJunctionParticleFlow(p1, yNor);
    expect(fNor.outBit).toBe(0);
    expect(fNor.direction).toBe(-1);
    expect(fNor.speed).toBeCloseTo(1.25, 10);
    expect(fNor.density).toBeCloseTo(0.675, 10);

    // Strictly monotonic active particle counts across the 3 pressure plateaus (K = 20 hero slots)
    const c0 = countActiveJunctionParticles(p0, 20);
    const c1 = countActiveJunctionParticles(p1, 20);
    const c2 = countActiveJunctionParticles(p2, 20);
    expect(c0).toBe(7);  // 35% of 20 -> slots 0..6 (rank <= 0.35)
    expect(c1).toBe(14); // 67.5% of 20 -> slots 0..13 (rank = 13.5/20 = 0.675)
    expect(c2).toBe(20); // 100% of 20 -> slots 0..19
    expect(c0).toBeLessThan(c1);
    expect(c1).toBeLessThan(c2);

    // Velocity-aligned kinematics reverse axial & azimuthal sign between y=1 and y=0
    const kRise = evalJunctionParticleKinematics(p1, 1, 0.4, 0.5, 0.0, 0.5, 1.25);
    const kFall = evalJunctionParticleKinematics(p2, 0, 0.4, 0.5, 0.0, 0.5, 1.25);
    expect(kRise.velocity[1]).toBeGreaterThan(0);
    expect(kFall.velocity[1]).toBeLessThan(0);
    expect(Math.hypot(...kFall.velocity)).toBeGreaterThan(Math.hypot(...kRise.velocity));
    expect(junctionSlotRank(0, 20)).toBeCloseTo(0.025, 10);
  });

  it('matches rendered junction-particle state to live AQ-8R kernel state at sampled cycles of fib 10, peek, and run', () => {
    const machine = new Aq8rJunctionMachine(MONITOR_ROM_WORDS, AQ8R_NETLIST);
    let transcript = '';
    machine.bus.onTxByte = (b) => {
      transcript += String.fromCharCode(b);
    };

    // WebGL2 DataTexture path exercises exact CPU->render junction upload without requiring WebGPU device
    const machine3d = new Aq8rMachine3D(null, 'medium');
    expect(machine3d.totalJunctions).toBe(4679);
    expect(machine3d.totalParticles).toBeGreaterThan(10000);
    expect(machine3d.heroShellCount).toBe(111);

    const asmUser = assembleAq8r(
      "ldi r0, 'O'\nst r0, [0xF0]\nldi r0, 'K'\nst r0, [0xF0]\nldi r0, 10\nst r0, [0xF0]\nret",
      0x800
    );
    const hexLine = Array.from(asmUser.words, (w) =>
      w.toString(16).toUpperCase().padStart(4, '0')
    ).join(' ');

    const checkSampledCycle = (version: number) => {
      const snap = machine.snapshot();
      const nCpu = AQ8R_NETLIST.junctionCount;
      const bits = new Uint8Array(nCpu);
      const pressures = new Float32Array(nCpu);
      for (let i = 0; i < nCpu; i++) {
        bits[i] = machine.signals[EXT.COUNT + i];
        pressures[i] = machine.pressures[EXT.COUNT + i];
      }
      machine3d.update(1.0, 0.0, version * 0.1, {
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
        version,
      });

      // Read back the exact DataTexture backing buffer rendered by Aq8rMachine3D
      const texData = (machine3d as unknown as { stateData: Float32Array }).stateData;
      expect(texData).toBeTruthy();

      // 1. Every single one of the 2,391 CPU junctions equals kernel (y, P_j) and drives exact A10 flow & trit colour index
      let colorMismatches = 0;
      for (let j = 0; j < nCpu; j++) {
        const rBit = texData[j * 4 + 0];
        const rPj = texData[j * 4 + 1];
        expect(rBit).toBe(bits[j]);
        expect(rPj).toBeCloseTo(pressures[j], 6);
        const rFlow = evalJunctionParticleFlow(rPj, rBit);
        const kFlow = evalJunctionParticleFlow(pressures[j], bits[j]);
        expect(rFlow.speed).toBeCloseTo(kFlow.speed, 6);
        expect(rFlow.direction).toBe(kFlow.direction);
        expect(rFlow.density).toBeCloseTo(kFlow.density, 6);
        const expectedTrit = carryTritFromPressure(pressures[j]);
        if (rFlow.colorIndex !== expectedTrit) colorMismatches++;
      }

      // 2. All 16 ROM root output junctions equal fetchedWord bits & exact A10 pressure + trit colour index
      const romOutStart = nCpu + 16 * 22;
      for (let bit = 0; bit < 16; bit++) {
        const expectedBit = (machine.lastFetchedWord >> bit) & 1;
        const expectedPj = expectedBit ? 1 / 3 : 2 / 3;
        const idx = romOutStart + bit;
        const rPj = texData[idx * 4 + 1];
        expect(texData[idx * 4 + 0]).toBe(expectedBit);
        expect(rPj).toBeCloseTo(expectedPj, 6);
        if (mapJunctionStateToColorIndex({ pressureNorm: rPj }) !== carryTritFromPressure(expectedPj)) {
          colorMismatches++;
        }
      }

      // 3. All 1,920 RAM bit latches equal snap.ram bits & exact A10 hold pressure (1/3 or 2/3) + trit colour index
      const ramStart = romOutStart + 16;
      for (let addr = 0; addr < 240; addr++) {
        const byteVal = snap.ram[addr];
        for (let b = 0; b < 8; b++) {
          const expectedBit = (byteVal >> b) & 1;
          const expectedPj = expectedBit ? 1 / 3 : 2 / 3;
          const idx = ramStart + addr * 8 + b;
          const rPj = texData[idx * 4 + 1];
          expect(texData[idx * 4 + 0]).toBe(expectedBit);
          expect(rPj).toBeCloseTo(expectedPj, 6);
          if (mapJunctionStateToColorIndex({ pressureNorm: rPj }) !== carryTritFromPressure(expectedPj)) {
            colorMismatches++;
          }
        }
      }

      // 4. All 352 ROM tree junctions also match carry trit colour index with 0 mismatches
      for (let i = nCpu; i < romOutStart; i++) {
        const rPj = texData[i * 4 + 1];
        if (mapJunctionStateToColorIndex({ pressureNorm: rPj }) !== carryTritFromPressure(rPj)) {
          colorMismatches++;
        }
      }
      expect(colorMismatches).toBe(0);
    };

    const feed = (s: string) => {
      for (let i = 0; i < s.length; i++) machine.bus.rxQueue.push(s.charCodeAt(i) & 0xff);
    };

    let ver = 1;
    // Boot
    for (let i = 0; i < 600; i++) machine.stepCycle();
    checkSampledCycle(ver++);

    // poke 0x10 42 & peek 0x10
    feed('poke 0x10 42\n');
    for (let i = 0; i < 1800; i++) machine.stepCycle();
    checkSampledCycle(ver++);

    feed('peek 0x10\n');
    for (let i = 0; i < 1800; i++) machine.stepCycle();
    checkSampledCycle(ver++);
    expect(transcript).toContain('0x2A (42)');

    // fib 10 sampled mid-computation and at completion
    feed('fib 10\n');
    for (let i = 0; i < 900; i++) machine.stepCycle();
    checkSampledCycle(ver++);
    for (let i = 0; i < 2300; i++) machine.stepCycle();
    checkSampledCycle(ver++);
    expect(transcript).toContain('0 1 1 2 3 5 8 13 21 34');

    // run user program
    feed(`run ${hexLine}\n`);
    for (let i = 0; i < 3000; i++) machine.stepCycle();
    checkSampledCycle(ver++);
    expect(transcript).toContain('OK');

    machine3d.dispose();
  });

  it('maps Theorem A10(a) carry trit t = a + b in {0,1,2} to kill/propagate/generate palette index through a single hook', () => {
    const cases: Array<{ a: 0 | 1; b: 0 | 1; trit: 0 | 1 | 2; name: 'kill' | 'propagate' | 'generate' }> = [
      { a: 0, b: 0, trit: 0, name: 'kill' },
      { a: 0, b: 1, trit: 1, name: 'propagate' },
      { a: 1, b: 0, trit: 1, name: 'propagate' },
      { a: 1, b: 1, trit: 2, name: 'generate' },
    ];
    for (const c of cases) {
      const pj = junctionPressureA10(c.a, c.b, DELTA_P);
      expect(carryTritFromPressure(pj)).toBe(c.trit);
      const res = resolveJunctionColor({ pressureNorm: pj });
      expect(res.colorIndex).toBe(c.trit);
      expect(res.tritName).toBe(c.name);
      expect(JUNCTION_TRIT_NAMES[res.colorIndex]).toBe(c.name);
      expect(res.rgb).toEqual(JUNCTION_TRIT_PALETTE[c.trit]);
    }
    // Custom hook plug-in seam works without changing palette resolution
    const inverted = resolveJunctionColor({ pressureNorm: 0 }, () => 2);
    expect(inverted.colorIndex).toBe(2);
    expect(inverted.rgb).toEqual(JUNCTION_TRIT_PALETTE[2]);
  });

  it('isolates A1-A5 vessel flow particles from Compute view and uses zero-copy GPU ioAttr + scribed trit legend', () => {
    // Vessel/Field/Ring flow particles stay isolated when Compute is active
    expect(aquariusSceneSrc).toContain("const inCompute = st.systemState === 'compute'");
    expect(aquariusSceneSrc).toContain('ringWorldGroupRef.current.visible = !inCompute');
    // Aq8rMachine3D reads live GPU stateAttr and same-cycle ioAttr directly on WebGPU
    expect(aq8rMachineSrc).toContain('storage(gpuKernel.stateAttr');
    expect(aq8rMachineSrc).toContain('storage(gpuKernel.ioAttr');
    // Parity kernel covers all rendered junctions + colour index parity
    expect(aq8rMachineSrc).toContain('this.parityDescriptors = jDescriptors;');
    expect(aq8rMachineSrc).toContain('colorMismatches');
    // Scribed one-line legend uses Fable's words kill, propagate, generate with no hardware comparison
    expect(COMPUTE_PARTICLE_LEGEND).toContain('(a + b)/3');
    expect(COMPUTE_PARTICLE_LEGEND).toContain('speed');
    expect(COMPUTE_PARTICLE_LEGEND).toContain('direction');
    expect(COMPUTE_PARTICLE_LEGEND).toContain('density');
    expect(COMPUTE_PARTICLE_LEGEND).toContain('kill');
    expect(COMPUTE_PARTICLE_LEGEND).toContain('propagate');
    expect(COMPUTE_PARTICLE_LEGEND).toContain('generate');
    expect(COMPUTE_PARTICLE_LEGEND.split('\n')).toHaveLength(1);
  });
});
