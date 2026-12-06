import { assembleAq8r } from './assembler';
import type { Aq8rGpuKernel } from './aq8rGpuKernel';
import { AQ8R_NETLIST } from './netlist';

export interface Aq8rTelemetry {
  regs: [number, number, number, number];
  pc: number;
  z: number;
  c: number;
  halt: number;
  cycles: number;
  junctionCount: number;
  romFetchAddr: number;
  fetchedWord: number;
  ramAccessAddr: number;
  ramWasWrite: boolean;
  bits: Uint8Array;
  pressures: Float32Array;
  ramBytes: Uint8Array;
  version: number;
}

type OutputListener = (text: string, clear?: boolean) => void;

class Aq8rWorkerBridge {
  private worker: Worker | null = null;
  private gpuKernel: Aq8rGpuKernel | null = null;
  private preferGpuKernel = false;
  private pendingCommands: string[] = [];
  private burstUntilMs = 0;
  private transcript = '';
  private listeners = new Set<OutputListener>();
  private telemetry: Aq8rTelemetry = {
    regs: [0, 0, 0, 0],
    pc: 0,
    z: 0,
    c: 0,
    halt: 0,
    cycles: 0,
    junctionCount: AQ8R_NETLIST.junctionCount,
    romFetchAddr: 0,
    fetchedWord: 0,
    ramAccessAddr: 0,
    ramWasWrite: false,
    bits: new Uint8Array(AQ8R_NETLIST.junctionCount),
    pressures: new Float32Array(AQ8R_NETLIST.junctionCount),
    ramBytes: new Uint8Array(240),
    version: 0,
  };

  /** Inform the bridge whether the renderer is WebGPU so lazy-booted commands wait for attachGpuKernel. */
  setPreferGpuKernel(prefer: boolean): void {
    this.preferGpuKernel = prefer;
    if (!prefer && !this.gpuKernel && this.pendingCommands.length > 0) {
      const queued = this.pendingCommands.splice(0);
      for (const cmd of queued) {
        this.submitCommandLine(cmd);
      }
    }
  }

  /** Attach the live 180,737-junction WebGPU compute kernel so terminal I/O drives the GPU directly! */
  attachGpuKernel(kernel: Aq8rGpuKernel | null): void {
    if (this.gpuKernel === kernel) return;
    if (this.gpuKernel) {
      this.gpuKernel.setTxListener(undefined);
    }
    this.gpuKernel = kernel;
    if (kernel) {
      // Terminate CPU worker if it had been started earlier — GPU kernel is now the live computer!
      if (this.worker) {
        this.worker.terminate();
        this.worker = null;
      }
      this.transcript = '';
      this.listeners.forEach((cb) => cb('', true));
      kernel.setTxListener((chunk) => this.appendText(chunk));
      kernel.reset();
      this.triggerBurst(1800);
      if (this.pendingCommands.length > 0) {
        const queued = this.pendingCommands.splice(0);
        for (const cmd of queued) {
          this.submitCommandLine(cmd);
        }
      }
    }
  }

  hasGpuKernel(): boolean {
    return this.gpuKernel !== null;
  }

  /** Pause or resume the fallback CPU worker (used when tab hides or watchdog pauses). */
  setPaused(paused: boolean): void {
    this.worker?.postMessage({ type: 'setRunning', running: !paused });
  }

  /** Stop and terminate the fallback CPU worker completely when Compute/Particles closes. */
  stopWorker(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.pendingCommands = [];
    this.burstUntilMs = 0;
  }

  triggerBurst(durationMs = 1800): void {
    const target = performance.now() + durationMs;
    if (target > this.burstUntilMs) this.burstUntilMs = target;
  }

  clearBurst(): void {
    this.burstUntilMs = 0;
  }

  isBurstActive(): boolean {
    return performance.now() < this.burstUntilMs;
  }

  ensureStarted(): void {
    // When WebGPU compute kernel is active, NEVER run the CPU worker for live execution!
    if (this.gpuKernel) return;
    if (this.worker || typeof Worker === 'undefined') return;
    const w = new Worker(new URL('./aq8r.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (ev: MessageEvent) => {
      const msg = ev.data;
      if (msg.type === 'clear') {
        this.transcript = '';
        this.listeners.forEach((cb) => cb('', true));
      } else if (msg.type === 'tx') {
        this.appendText(msg.text as string);
      } else if (msg.type === 'telemetry') {
        this.telemetry = {
          regs: msg.regs,
          pc: msg.pc,
          z: msg.z,
          c: msg.c,
          halt: msg.halt,
          cycles: msg.cycles,
          junctionCount: msg.junctionCount,
          romFetchAddr: msg.romFetchAddr ?? 0,
          fetchedWord: msg.fetchedWord ?? 0,
          ramAccessAddr: msg.ramAccessAddr ?? 0,
          ramWasWrite: Boolean(msg.ramWasWrite),
          bits: msg.bits,
          pressures: msg.pressures,
          ramBytes: msg.ramBytes ?? this.telemetry.ramBytes,
          version: this.telemetry.version + 1,
        };
      }
    };
    this.worker = w;
  }

  private appendText(chunk: string): void {
    let out = this.transcript;
    for (let i = 0; i < chunk.length; i++) {
      const ch = chunk[i];
      if (ch === '\b') {
        if (out.length > 0 && out[out.length - 1] !== '\n') {
          out = out.slice(0, -1);
        }
      } else {
        out += ch;
      }
    }
    if (out.length > 8000) {
      out = out.slice(-6000);
    }
    this.transcript = out;
    this.listeners.forEach((cb) => cb(this.transcript, false));
  }

  getTranscript(): string {
    return this.transcript;
  }

  getTelemetry(): Aq8rTelemetry {
    if (this.gpuKernel) {
      const g = this.gpuKernel.getTelemetry();
      this.telemetry.regs = g.regs;
      this.telemetry.pc = g.pc;
      this.telemetry.z = g.z;
      this.telemetry.c = g.c;
      this.telemetry.halt = g.halt;
      this.telemetry.cycles = g.cycles;
      this.telemetry.junctionCount = this.gpuKernel.net?.totalJunctions ?? this.telemetry.junctionCount;
      this.telemetry.romFetchAddr = g.romFetchAddr;
      this.telemetry.fetchedWord = g.fetchedWord;
      this.telemetry.ramAccessAddr = g.ramAccessAddr;
      this.telemetry.ramWasWrite = g.ramWasWrite;
      this.telemetry.ramBytes = g.ramBytes;
      this.telemetry.version = g.cycles;
    }
    return this.telemetry;
  }

  subscribe(cb: OutputListener): () => void {
    // Do NOT eagerly spawn the CPU Web Worker here: when WebGPU is active, AquariusScene
    // attaches Aq8rGpuKernel; ComputeState calls ensureStarted() only for the WebGL2 fallback.
    this.listeners.add(cb);
    cb(this.transcript, false);
    return () => {
      this.listeners.delete(cb);
    };
  }

  sendRawKeys(text: string): void {
    if (this.gpuKernel) {
      this.triggerBurst(1800);
      this.gpuKernel.enqueueRxText(text);
      return;
    }
    this.triggerBurst(1800);
    this.ensureStarted();
    this.setPaused(false);
    this.worker?.postMessage({ type: 'rx', text });
  }

  /**
   * Submit a full command line cleanly:
   * - Assembles `run <asm>`, `asm <asm>`, or direct AQ-8R assembly lines into `run <hex>\n`
   *   and feeds the resulting ASCII bytes straight into `TERM_IN` (0xF1) on either the
   *   180,737-junction WebGPU kernel or the WebGL2 CPU worker!
   */
  submitCommandLine(line: string): void {
    const trimmed = line.trim();
    const runMatch = /^(?:run|asm)\s+(.+)$/i.exec(trimmed);
    const directAsm = !runMatch && looksLikeDirectAssembly(trimmed);
    const asmArg = runMatch ? runMatch[1].trim() : directAsm ? trimmed : null;
    const isPureHex = asmArg !== null && /^[0-9a-fA-F]{4}(\s+[0-9a-fA-F]{4})*$/.test(asmArg);

    if (this.gpuKernel) {
      this.triggerBurst(6000);
      if (asmArg !== null && !isPureHex) {
        try {
          const src = asmArg.replace(/;\s*/g, '\n');
          const asm = assembleAq8r(src, 0x800);
          const words = Array.from(asm.words);
          if (words.length === 0 || words[words.length - 1] !== 0xf000) {
            words.push(0xf000); // append RET
          }
          const hex = words.map((w) => w.toString(16).toUpperCase().padStart(4, '0')).join(' ');
          this.gpuKernel.enqueueRxText(`run ${hex}\n`);
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          this.appendText(`asm: ${msg}\n> `);
        }
        return;
      }
      this.gpuKernel.enqueueRxText(`${line}\n`);
      return;
    }

    if (!this.gpuKernel && this.preferGpuKernel) {
      this.triggerBurst(6000);
      this.pendingCommands.push(line);
      return;
    }

    this.triggerBurst(6000);
    this.ensureStarted();
    this.setPaused(false);
    if (asmArg !== null && !isPureHex) {
      this.worker?.postMessage({ type: 'runAsm', source: asmArg });
      return;
    }
    this.worker?.postMessage({ type: 'rx', text: `${line}\n` });
  }

  reset(): void {
    if (this.gpuKernel) {
      this.transcript = '';
      this.listeners.forEach((cb) => cb('', true));
      this.gpuKernel.reset();
      this.triggerBurst(1800);
      return;
    }
    this.triggerBurst(1800);
    this.ensureStarted();
    this.setPaused(false);
    this.worker?.postMessage({ type: 'reset' });
  }
}

function looksLikeDirectAssembly(text: string): boolean {
  if (!text) return false;
  return /^(LDI|ADD|SUB|AND|XOR|OR|ADDI|CMPI|LD|ST|LDR|STR|JMP|JAL|BEQ|BNE|BCS|BCC|RET|MOV|SHR|SHL|CMP|LDROM|HALT|NOP)\b/i.test(
    text
  );
}

export const aq8rBridge = new Aq8rWorkerBridge();
