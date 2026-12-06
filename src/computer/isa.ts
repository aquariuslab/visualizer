/**
 * AQ-8R — Compact 8-bit Data / 16-bit Instruction RISC ISA for the Aquarius Fluidic Computer.
 *
 * Instruction Word (16 bits):
 *   [15:12] op   (4 bits: 0x0 .. 0xF)
 *   [11:10] rd   (2 bits: R0..R3, or branch cond high bits)
 *   [ 9: 8] rs   (2 bits: R0..R3, or branch cond low bits)
 *   [ 7: 0] imm8 (8 bits: immediate / direct addr / signed branch offset / misc sub-op)
 *   (For JMP 0xC and JAL 0xD, [11:0] is a 12-bit absolute instruction address 0x000..0xFFF.)
 *
 * Address Spaces:
 *   - Instruction space (12-bit PC, 4096 x 16-bit words):
 *       0x000 .. 0x7FF : ROM (Monitor shell + embedded strings)
 *       0x800 .. 0x8FF : Programmable User Code RAM (256 x 16-bit words, written via MMIO 0xF3..0xF5)
 *   - Data space (8-bit address, 256 bytes):
 *       0x00 .. 0xEF   : 240-byte General RAM
 *       0xF0           : TERM_OUT  (write ASCII byte to browser terminal)
 *       0xF1           : TERM_IN   (read pops next ASCII byte from keyboard FIFO, 0 if empty)
 *       0xF2           : TERM_STAT (read bit 0 = RX_READY, bit 1 = TX_READY=1)
 *       0xF3           : PROG_ADDR (write sets user code RAM write index 0..255)
 *       0xF4           : PROG_HI   (write latches high byte of 16-bit user instruction)
 *       0xF5           : PROG_LO   (write commits (PROG_HI<<8)|val to PROG_RAM[PROG_ADDR++])
 */

export const OP = {
  LDI: 0x0,
  ADD: 0x1,
  SUB: 0x2,
  AND: 0x3,
  XOR: 0x4,
  OR: 0x5,
  ADDI: 0x6,
  CMPI: 0x7,
  LD: 0x8,
  ST: 0x9,
  LDR: 0xa,
  STR: 0xb,
  JMP: 0xc,
  JAL: 0xd,
  BR: 0xe,
  MISC: 0xf,
} as const;

export const BR_COND = {
  BEQ: 0, // Z == 1
  BNE: 1, // Z == 0
  BCS: 2, // C == 1 (>= unsigned)
  BCC: 3, // C == 0 (< unsigned)
} as const;

export const MISC_SUB = {
  RET: 0,
  MOV: 1,
  SHR: 2,
  SHL: 3,
  CMP: 4,
  HALT: 5,
  LDROM: 6,
} as const;

export const MMIO = {
  TERM_OUT: 0xf0,
  TERM_IN: 0xf1,
  TERM_STAT: 0xf2,
  PROG_ADDR: 0xf3,
  PROG_HI: 0xf4,
  PROG_LO: 0xf5,
} as const;

export const USER_CODE_BASE = 0x800;
export const USER_CODE_WORDS = 256;
export const ROM_WORDS = 2048;
export const RAM_BYTES = 240;

export function encodeR(op: number, rd: number, rs: number, imm8 = 0): number {
  return ((op & 0xf) << 12) | ((rd & 0x3) << 10) | ((rs & 0x3) << 8) | (imm8 & 0xff);
}

export function encodeJ(op: number, addr12: number): number {
  return ((op & 0xf) << 12) | (addr12 & 0xfff);
}

export function encodeBr(cond: number, rel8: number): number {
  return ((OP.BR & 0xf) << 12) | ((cond & 0xf) << 8) | (rel8 & 0xff);
}

export function encodeMisc(sub: number, rd = 0, rs = 0): number {
  return ((OP.MISC & 0xf) << 12) | ((rd & 0x3) << 10) | ((rs & 0x3) << 8) | (sub & 0xf);
}

export interface Aq8rSnapshot {
  regs: [number, number, number, number];
  pc: number;
  stack: [number, number, number, number];
  z: number;
  c: number;
  halt: number;
  ram: Uint8Array;
  cycles: number;
}

export interface Aq8rIoBus {
  rom: Uint16Array;      // 2048 words (0x000..0x7FF)
  progRam: Uint16Array;  //  256 words (0x800..0x8FF)
  ram: Uint8Array;       //  240 bytes (0x00..0xEF)
  rxQueue: number[];
  txBuffer: number[];
  progAddr: number;
  progHi: number;
  onTxByte?: (byte: number) => void;
}

export function createIoBus(romWords?: Uint16Array): Aq8rIoBus {
  const rom = new Uint16Array(ROM_WORDS);
  if (romWords) {
    rom.set(romWords.subarray(0, Math.min(romWords.length, ROM_WORDS)));
  }
  return {
    rom,
    progRam: new Uint16Array(USER_CODE_WORDS),
    ram: new Uint8Array(RAM_BYTES),
    rxQueue: [],
    txBuffer: [],
    progAddr: 0,
    progHi: 0,
  };
}

export function fetchInstruction(bus: Aq8rIoBus, pc: number): number {
  const a = pc & 0xfff;
  if (a < ROM_WORDS) return bus.rom[a];
  if (a >= USER_CODE_BASE && a < USER_CODE_BASE + USER_CODE_WORDS) {
    return bus.progRam[a - USER_CODE_BASE];
  }
  return encodeMisc(MISC_SUB.HALT);
}

export function readDataByte(bus: Aq8rIoBus, addr: number, popRx = true): number {
  const a = addr & 0xff;
  if (a < RAM_BYTES) return bus.ram[a];
  if (a === MMIO.TERM_IN) {
    if (bus.rxQueue.length === 0) return 0;
    return popRx ? (bus.rxQueue.shift()! & 0xff) : (bus.rxQueue[0] & 0xff);
  }
  if (a === MMIO.TERM_STAT) {
    return (bus.rxQueue.length > 0 ? 1 : 0) | 2;
  }
  return 0;
}

export function writeDataByte(bus: Aq8rIoBus, addr: number, val: number): void {
  const a = addr & 0xff;
  const v = val & 0xff;
  if (a < RAM_BYTES) {
    bus.ram[a] = v;
    return;
  }
  if (a === MMIO.TERM_OUT) {
    bus.txBuffer.push(v);
    bus.onTxByte?.(v);
  } else if (a === MMIO.PROG_ADDR) {
    bus.progAddr = v;
  } else if (a === MMIO.PROG_HI) {
    bus.progHi = v;
  } else if (a === MMIO.PROG_LO) {
    const word = ((bus.progHi & 0xff) << 8) | v;
    bus.progRam[bus.progAddr & 0xff] = word;
    bus.progAddr = (bus.progAddr + 1) & 0xff;
  }
}

/**
 * Independent Behavioral Instruction-Level Reference Simulator for AQ-8R.
 * Used as the ground-truth oracle in differential fuzz tests against the
 * 100% Aquarius Theorem A10 NAND junction-level CPU netlist!
 */
export class Aq8rRefMachine {
  readonly bus: Aq8rIoBus;
  regs: [number, number, number, number] = [0, 0, 0, 0];
  pc = 0;
  stack: [number, number, number, number] = [0, 0, 0, 0];
  z = 0;
  c = 0;
  halt = 0;
  cycles = 0;

  constructor(romWords?: Uint16Array) {
    this.bus = createIoBus(romWords);
  }

  reset(): void {
    this.regs = [0, 0, 0, 0];
    this.pc = 0;
    this.stack = [0, 0, 0, 0];
    this.z = 0;
    this.c = 0;
    this.halt = 0;
    this.cycles = 0;
    this.bus.ram.fill(0);
    this.bus.rxQueue.length = 0;
    this.bus.txBuffer.length = 0;
    this.bus.progAddr = 0;
    this.bus.progHi = 0;
  }

  step(): void {
    if (this.halt) return;

    const instr = fetchInstruction(this.bus, this.pc);
    const op = (instr >> 12) & 0xf;
    const rd = (instr >> 10) & 0x3;
    const rs = (instr >> 8) & 0x3;
    const imm8 = instr & 0xff;
    const addr12 = instr & 0xfff;
    const brCond = (instr >> 8) & 0xf;
    const miscSub = instr & 0xf;

    const pcPlus1 = (this.pc + 1) & 0xfff;
    let nextPc = pcPlus1;

    const a = this.regs[rd];
    const b = this.regs[rs];

    switch (op) {
      case OP.LDI: {
        this.regs[rd] = imm8;
        this.z = imm8 === 0 ? 1 : 0;
        break;
      }
      case OP.ADD: {
        const s = a + b;
        this.regs[rd] = s & 0xff;
        this.c = s > 0xff ? 1 : 0;
        this.z = (s & 0xff) === 0 ? 1 : 0;
        break;
      }
      case OP.SUB: {
        const s = a + ((~b) & 0xff) + 1;
        this.regs[rd] = s & 0xff;
        this.c = s > 0xff ? 1 : 0;
        this.z = (s & 0xff) === 0 ? 1 : 0;
        break;
      }
      case OP.AND: {
        const v = a & b;
        this.regs[rd] = v;
        this.z = v === 0 ? 1 : 0;
        break;
      }
      case OP.XOR: {
        const v = a ^ b;
        this.regs[rd] = v;
        this.z = v === 0 ? 1 : 0;
        break;
      }
      case OP.OR: {
        const v = a | b;
        this.regs[rd] = v;
        this.z = v === 0 ? 1 : 0;
        break;
      }
      case OP.ADDI: {
        const s = a + imm8;
        this.regs[rd] = s & 0xff;
        this.c = s > 0xff ? 1 : 0;
        this.z = (s & 0xff) === 0 ? 1 : 0;
        break;
      }
      case OP.CMPI: {
        const s = a + ((~imm8) & 0xff) + 1;
        this.c = s > 0xff ? 1 : 0;
        this.z = (s & 0xff) === 0 ? 1 : 0;
        break;
      }
      case OP.LD: {
        const v = readDataByte(this.bus, imm8, true);
        this.regs[rd] = v;
        this.z = v === 0 ? 1 : 0;
        break;
      }
      case OP.ST: {
        writeDataByte(this.bus, imm8, a);
        break;
      }
      case OP.LDR: {
        const v = readDataByte(this.bus, b, true);
        this.regs[rd] = v;
        this.z = v === 0 ? 1 : 0;
        break;
      }
      case OP.STR: {
        writeDataByte(this.bus, b, a);
        break;
      }
      case OP.JMP: {
        nextPc = addr12;
        break;
      }
      case OP.JAL: {
        this.stack = [pcPlus1, this.stack[0], this.stack[1], this.stack[2]];
        nextPc = addr12;
        break;
      }
      case OP.BR: {
        const taken =
          (brCond === BR_COND.BEQ && this.z === 1) ||
          (brCond === BR_COND.BNE && this.z === 0) ||
          (brCond === BR_COND.BCS && this.c === 1) ||
          (brCond === BR_COND.BCC && this.c === 0);
        if (taken) {
          const signedRel = imm8 >= 128 ? imm8 - 256 : imm8;
          nextPc = (pcPlus1 + signedRel) & 0xfff;
        }
        break;
      }
      case OP.MISC: {
        switch (miscSub) {
          case MISC_SUB.RET: {
            nextPc = this.stack[0];
            this.stack = [this.stack[1], this.stack[2], this.stack[3], 0];
            break;
          }
          case MISC_SUB.MOV: {
            this.regs[rd] = b;
            this.z = b === 0 ? 1 : 0;
            break;
          }
          case MISC_SUB.SHR: {
            this.c = a & 1;
            const v = (a >> 1) & 0x7f;
            this.regs[rd] = v;
            this.z = v === 0 ? 1 : 0;
            break;
          }
          case MISC_SUB.SHL: {
            this.c = (a >> 7) & 1;
            const v = (a << 1) & 0xff;
            this.regs[rd] = v;
            this.z = v === 0 ? 1 : 0;
            break;
          }
          case MISC_SUB.CMP: {
            const s = a + ((~b) & 0xff) + 1;
            this.c = s > 0xff ? 1 : 0;
            this.z = (s & 0xff) === 0 ? 1 : 0;
            break;
          }
          case MISC_SUB.HALT: {
            this.halt = 1;
            nextPc = this.pc;
            break;
          }
          case MISC_SUB.LDROM: {
            const romAddr = ((this.regs[2] & 0x0f) << 8) | this.regs[3];
            const v = fetchInstruction(this.bus, romAddr) & 0xff;
            this.regs[rd] = v;
            this.z = v === 0 ? 1 : 0;
            break;
          }
        }
        break;
      }
    }

    this.pc = nextPc;
    this.cycles++;
  }

  snapshot(): Aq8rSnapshot {
    return {
      regs: [...this.regs] as [number, number, number, number],
      pc: this.pc,
      stack: [...this.stack] as [number, number, number, number],
      z: this.z,
      c: this.c,
      halt: this.halt,
      ram: new Uint8Array(this.bus.ram),
      cycles: this.cycles,
    };
  }
}
