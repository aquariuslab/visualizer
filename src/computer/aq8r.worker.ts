/// <reference lib="webworker" />
import { assembleAq8r } from './assembler';
import { USER_CODE_BASE } from './isa';
import { MONITOR_ROM_WORDS } from './monitorRom';
import { AQ8R_NETLIST, Aq8rJunctionMachine, EXT } from './netlist';

/**
 * Dedicated Web Worker simulating the ~1,900-junction Aquarius AQ-8R Fluidic Computer
 * strictly via Theorem A10 NAND junctions (`P_j = (a+b)/3`, `y = [P_j < 0.5]`) and
 * 2-junction cross-coupled NAND SR latches, fast enough to type into interactively!
 */

const machine = new Aq8rJunctionMachine(MONITOR_ROM_WORDS, AQ8R_NETLIST);
let pendingTx = '';
let running = true;
let dirtyTelemetry = true;

machine.bus.onTxByte = (byte: number) => {
  pendingTx += String.fromCharCode(byte);
};

function flushTx(): void {
  if (pendingTx.length > 0) {
    self.postMessage({ type: 'tx', text: pendingTx });
    pendingTx = '';
  }
}

function sendTelemetry(): void {
  const n = AQ8R_NETLIST.junctionCount;
  const bits = new Uint8Array(n);
  const pressures = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    bits[i] = machine.signals[EXT.COUNT + i];
    pressures[i] = machine.pressures[EXT.COUNT + i];
  }
  const snap = machine.snapshot();
  const ramCopy = new Uint8Array(snap.ram);
  self.postMessage(
    {
      type: 'telemetry',
      regs: snap.regs,
      pc: snap.pc,
      z: snap.z,
      c: snap.c,
      halt: snap.halt,
      cycles: snap.cycles,
      junctionCount: n,
      romFetchAddr: machine.romU11.lastFetchAddr,
      fetchedWord: machine.lastFetchedWord,
      ramAccessAddr: machine.ramJunctions.lastAccessAddr,
      ramWasWrite: machine.ramJunctions.lastWasWrite,
      bits,
      pressures,
      ramBytes: ramCopy,
    },
    [bits.buffer, pressures.buffer, ramCopy.buffer]
  );
  dirtyTelemetry = false;
}

// Boot the monitor shell immediately so `aquarius aq-8r\n> ` appears on first frame
for (let i = 0; i < 600; i++) {
  machine.stepCycle();
}
flushTx();
sendTelemetry();

// Run up to 900 full junction-level clock cycles per 16 ms tick (~56 kHz live fluidic clock!)
let tickCounter = 0;
setInterval(() => {
  if (!running) return;
  // When keyboard input is waiting or monitor is actively printing, run full burst;
  // when waiting in rl_wait with empty RX queue, step gently so the 3D fabric still breathes lightly.
  const active = machine.bus.rxQueue.length > 0 || pendingTx.length > 0;
  const burst = active ? 1200 : 120;
  for (let i = 0; i < burst; i++) {
    machine.stepCycle();
    if (machine.signals[AQ8R_NETLIST.flagHalt]) break;
  }
  flushTx();
  dirtyTelemetry = true;
  tickCounter++;
  if (dirtyTelemetry && (active || tickCounter % 2 === 0)) {
    sendTelemetry();
  }
}, 16);

self.onmessage = (ev: MessageEvent) => {
  const msg = ev.data as
    | { type: 'rx'; text: string }
    | { type: 'runAsm'; source: string }
    | { type: 'reset' }
    | { type: 'setRunning'; running: boolean };

  if (msg.type === 'rx') {
    for (let i = 0; i < msg.text.length; i++) {
      machine.bus.rxQueue.push(msg.text.charCodeAt(i) & 0xff);
    }
    // Immediate burst for zero-latency keystroke echo
    for (let i = 0; i < 1600; i++) {
      machine.stepCycle();
      if (machine.bus.rxQueue.length === 0 && i > 400) break;
    }
    flushTx();
    sendTelemetry();
  } else if (msg.type === 'runAsm') {
    try {
      const normalized = msg.source
        .split(';')
        .map((s) => s.trim())
        .filter((s) => s.length > 0)
        .join('\n');
      const { words } = assembleAq8r(normalized, USER_CODE_BASE);
      const hex = Array.from(words)
        .map((w) => w.toString(16).toUpperCase().padStart(4, '0'))
        .join(' ');
      const cmd = `run ${hex}\n`;
      for (let i = 0; i < cmd.length; i++) {
        machine.bus.rxQueue.push(cmd.charCodeAt(i) & 0xff);
      }
      for (let i = 0; i < 6000; i++) {
        machine.stepCycle();
        if (machine.bus.rxQueue.length === 0 && i > 1200) break;
      }
      flushTx();
      sendTelemetry();
    } catch (err) {
      self.postMessage({
        type: 'tx',
        text: `\nasm err: ${err instanceof Error ? err.message : String(err)}\n> `,
      });
    }
  } else if (msg.type === 'reset') {
    machine.reset();
    for (let i = 0; i < 600; i++) {
      machine.stepCycle();
    }
    self.postMessage({ type: 'clear' });
    flushTx();
    sendTelemetry();
  } else if (msg.type === 'setRunning') {
    running = msg.running;
  }
};
