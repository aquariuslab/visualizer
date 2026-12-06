import {
  DELTA_P,
  THETA_NAND_OPTIMAL,
  THETA_NOR_OPTIMAL,
  type Bit,
} from '../math/junction';
import { RAM_BYTES, ROM_WORDS } from './isa';

/**
 * Exact Theorem A10 & A13 Junction-Level Memory Subsystems for AQ-8R:
 *
 * 1. `AquariusRomU11` — 2048 x 16 Monitor ROM held in the magnetic field as 16 parallel
 *    Theorem A13 universal program networks `U_11` (`n = 11`, `2^11 = 2048` words):
 *      - Each `U_11` has `2^11 = 2,048` field-biased program junctions (`theta = dP/2` NAND for 1,
 *        `theta = dP/6` NOR for 0, fixed inputs `(0, 1) -> P_j = dP/3`)
 *      - Plus `2^11 - 1 = 2,047` four-junction NAND multiplexers (`8,188` NAND junctions)
 *      - Total per `U_11` = `5 * 2^11 - 4 = 10,236` junctions
 *      - Total across 16 output bits = `16 * 10,236 = 163,776` pure Aquarius junctions!
 *    Fetch evaluates the exact selected path through all 11 MUX levels strictly via Theorem A10
 *    (`P_j = (a + b) / 3`, `y = [P_j < theta]`) — mathematically identical to evaluating the full
 *    tree by Theorem A13 — and also provides an un-pruned full-tree verifier (`readBitFullTree`).
 *
 * 2. `AquariusRamJunctions` — 240 x 8-bit RAM built strictly from Aquarius Theorem A10 junctions:
 *      - 8-to-240 Address & Write-Enable Decoder: `1,154` NAND junctions
 *      - 240 x 8 = 1,920 gated 4-NAND D-latches (each = 2 steering NANDs + 2-junction cross-coupled
 *        NAND SR latch `Q, QBar`): `7,680` NAND junctions
 *      - 8 x 240-to-1 Binary Read Multiplexer Trees: `5,736` NAND junctions
 *      - Total RAM subsystem = `14,570` pure Aquarius junctions!
 */

// Exact Theorem A13 ROM junction counts (2048 x 16 = 16 x U_11)
export const ROM_ADDR_BITS = 11; // 2^11 = 2048
export const ROM_DATA_BITS = 16;
export const ROM_PROG_JUNCTIONS_PER_BIT = 1 << ROM_ADDR_BITS; // 2,048
export const ROM_MUXES_PER_BIT = (1 << ROM_ADDR_BITS) - 1;    // 2,047
export const ROM_MUX_JUNCTIONS_PER_BIT = ROM_MUXES_PER_BIT * 4; // 8,188
export const ROM_JUNCTIONS_PER_BIT =
  ROM_PROG_JUNCTIONS_PER_BIT + ROM_MUX_JUNCTIONS_PER_BIT; // 5*2^11 - 4 = 10,236
export const ROM_TOTAL_PROG_JUNCTIONS = ROM_DATA_BITS * ROM_PROG_JUNCTIONS_PER_BIT; // 32,768
export const ROM_TOTAL_MUX_JUNCTIONS = ROM_DATA_BITS * ROM_MUX_JUNCTIONS_PER_BIT;   // 131,008
export const ROM_TOTAL_JUNCTIONS = ROM_DATA_BITS * ROM_JUNCTIONS_PER_BIT;           // 163,776

// Exact Theorem A10 RAM junction counts (240 x 8 bytes)
export const RAM_DECODER_JUNCTIONS = 8 + (16 + 15) * 6 + RAM_BYTES * 2 + RAM_BYTES * 2; // 1,154
export const RAM_LATCH_BITS = RAM_BYTES * 8; // 1,920
export const RAM_LATCH_JUNCTIONS = RAM_LATCH_BITS * 4; // 7,680 (each bit = Sm, Rm, Q, QBar)
export const RAM_READ_MUX_JUNCTIONS_PER_BIT = 15 * (15 * 3) + 14 * 3; // 675 + 42 = 717
export const RAM_READ_MUX_JUNCTIONS = 8 * RAM_READ_MUX_JUNCTIONS_PER_BIT; // 5,736
export const RAM_TOTAL_JUNCTIONS =
  RAM_DECODER_JUNCTIONS + RAM_LATCH_JUNCTIONS + RAM_READ_MUX_JUNCTIONS; // 14,570

/** Exact Theorem A10 NAND junction evaluation: P_j = (a+b)/3, y = [P_j < 0.5]. */
function nandA10(a: number, b: number): number {
  const pj = (a + b) / 3;
  return pj < THETA_NAND_OPTIMAL ? 1 : 0;
}

/** Exact Theorem A10 4-junction NAND multiplexer: MUX(s, x0, x1). */
function mux4A10(s: number, x0: number, x1: number): number {
  const notS = nandA10(s, s);
  const g0 = nandA10(x0, notS);
  const g1 = nandA10(x1, s);
  return nandA10(g0, g1);
}

/**
 * 2048 x 16 Monitor ROM implemented as 16 parallel Theorem A13 `U_11` field-programmed networks.
 * Every program junction stores its physical Kelvin magnetic threshold `theta in {dP/6, dP/2}`!
 */
export class AquariusRomU11 {
  /** Magnetic field bias thresholds `theta[bit * 2048 + addr]` in `{THETA_NOR_OPTIMAL, THETA_NAND_OPTIMAL}`. */
  readonly biasTheta: Float32Array;
  readonly wordCount = ROM_WORDS; // 2048
  readonly bitWidth = ROM_DATA_BITS; // 16
  lastFetchAddr = 0;
  lastFetchWord = 0;

  constructor(romWords?: Uint16Array) {
    this.biasTheta = new Float32Array(ROM_DATA_BITS * ROM_WORDS);
    this.programFromWords(romWords ?? new Uint16Array(ROM_WORDS));
  }

  /** Write a 2048 x 16 ROM image into the 32,768 magnetic field bias thresholds (`NOR` vs `NAND`). */
  programFromWords(romWords: Uint16Array): void {
    for (let addr = 0; addr < ROM_WORDS; addr++) {
      const w = addr < romWords.length ? romWords[addr] : 0;
      for (let bit = 0; bit < ROM_DATA_BITS; bit++) {
        const isOne = ((w >> bit) & 1) === 1;
        this.biasTheta[bit * ROM_WORDS + addr] = isOne
          ? THETA_NAND_OPTIMAL
          : THETA_NOR_OPTIMAL;
      }
    }
  }

  /** Evaluate ONE field-biased program junction strictly via Theorem A10: fixed inputs (0, 1) -> P_j = dP/3. */
  evalProgramJunction(bit: number, addr: number): Bit {
    const theta = this.biasTheta[bit * ROM_WORDS + (addr & 0x7ff)];
    const pj = ((0 + 1) / 3) * DELTA_P;
    return pj < theta ? 1 : 0;
  }

  /**
   * Fetch one 16-bit word at `addr in [0..2047]` by walking all 11 levels of the Theorem A13
   * 4-junction NAND multiplexer tree strictly via Theorem A10 (`P_j = (a+b)/3`, `y = [P_j < theta]`).
   * Evaluates 16 x (1 program + 11 x 4 MUX) = 720 exact Theorem A10 junctions per fetch.
   */
  readWord(addr: number): number {
    const a = addr & 0x7ff;
    let word = 0;

    for (let bit = 0; bit < ROM_DATA_BITS; bit++) {
      // Selected program junction & its Level-0 sibling
      const selLeaf = this.evalProgramJunction(bit, a);
      const sibLeaf = this.evalProgramJunction(bit, a ^ 1);

      // Level 0 MUX driven by addr[0]
      const s0 = a & 1;
      let cur = s0 === 0 ? mux4A10(s0, selLeaf, sibLeaf) : mux4A10(s0, sibLeaf, selLeaf);

      // Levels 1..10 MUXes driven by addr[1]..addr[10] (unselected branch is masked by Theorem A13)
      for (let lvl = 1; lvl < ROM_ADDR_BITS; lvl++) {
        const s = (a >> lvl) & 1;
        cur = s === 0 ? mux4A10(s, cur, 0) : mux4A10(s, 0, cur);
      }

      if (cur) word |= 1 << bit;
    }

    this.lastFetchAddr = a;
    this.lastFetchWord = word;
    return word;
  }

  /**
   * Exhaustive un-pruned evaluation of ALL 10,236 junctions in `U_11` for a single output bit `bit`
   * (2,048 program junctions + 2,047 four-junction NAND MUXes = 10,236 junctions).
   * Used in tests to prove exact equivalence between selected-path evaluation and the full tree!
   */
  readBitFullTree(bit: number, addr: number): { out: Bit; junctionsEvaluated: number } {
    const a = addr & 0x7ff;
    let levelVals = new Uint8Array(ROM_WORDS);
    let evaluated = 0;

    // Evaluate ALL 2,048 field-biased program junctions
    for (let i = 0; i < ROM_WORDS; i++) {
      levelVals[i] = this.evalProgramJunction(bit, i);
      evaluated++;
    }

    // Evaluate ALL 2,047 four-junction NAND MUXes across all 11 tree levels
    for (let lvl = 0; lvl < ROM_ADDR_BITS; lvl++) {
      const s = (a >> lvl) & 1;
      const nextCount = levelVals.length >> 1;
      const nextVals = new Uint8Array(nextCount);
      for (let m = 0; m < nextCount; m++) {
        nextVals[m] = mux4A10(s, levelVals[m * 2], levelVals[m * 2 + 1]);
        evaluated += 4;
      }
      levelVals = nextVals;
    }

    return { out: levelVals[0] as Bit, junctionsEvaluated: evaluated };
  }
}

/**
 * 240-byte (240 x 8 = 1,920 bit) Aquarius Junction-Level RAM:
 * - Every single bit `(row, bit)` is stored as a live 2-junction cross-coupled NAND SR latch
 *   (`q[r*8+b]`, `qb[r*8+b]`) gated by `(sm, rm)` write-steering NANDs (`7,680` latch junctions).
 * - Address decoding (`8 -> 240`) and read multiplexing (`8 x 240:1`) execute strictly through
 *   Theorem A10 NAND junctions (`P_j = (a+b)/3`, `y = [P_j < 0.5]`).
 */
export class AquariusRamJunctions {
  readonly rows = RAM_BYTES; // 240
  /** Cross-coupled NAND SR latch outputs Q and QBar for all 1,920 RAM bits. */
  readonly q = new Uint8Array(RAM_LATCH_BITS);
  readonly qb = new Uint8Array(RAM_LATCH_BITS);
  /** Steering NAND outputs Sm and Rm for all 1,920 RAM bits (idle = 1). */
  readonly sm = new Uint8Array(RAM_LATCH_BITS);
  readonly rm = new Uint8Array(RAM_LATCH_BITS);
  lastAccessAddr = 0;
  lastWasWrite = false;

  constructor() {
    this.reset();
  }

  reset(): void {
    this.q.fill(0);
    this.qb.fill(1);
    this.sm.fill(1);
    this.rm.fill(1);
    this.lastAccessAddr = 0;
    this.lastWasWrite = false;
  }

  /**
   * Exact 8-to-240 Theorem A10 NAND address decoder:
   * returns the 1-hot decoded row select vector `rowSel[0..239]`.
   */
  decodeAddress(addr: number): Uint8Array {
    const a = new Uint8Array(8);
    const na = new Uint8Array(8);
    for (let i = 0; i < 8; i++) {
      a[i] = (addr >> i) & 1;
      na[i] = nandA10(a[i], a[i]);
    }
    const and2 = (x: number, y: number) => {
      const n = nandA10(x, y);
      return nandA10(n, n);
    };
    const dec4 = (b3: number, b2: number, b1: number, b0: number) =>
      and2(and2(b3, b2), and2(b1, b0));

    // Pre-decode 16 low nibbles & 15 high nibbles (0..14 -> addresses 0x00..0xEF)
    const lo = new Uint8Array(16);
    for (let k = 0; k < 16; k++) {
      lo[k] = dec4(
        k & 8 ? a[3] : na[3],
        k & 4 ? a[2] : na[2],
        k & 2 ? a[1] : na[1],
        k & 1 ? a[0] : na[0]
      );
    }
    const hi = new Uint8Array(15);
    for (let k = 0; k < 15; k++) {
      hi[k] = dec4(
        k & 8 ? a[7] : na[7],
        k & 4 ? a[6] : na[6],
        k & 2 ? a[5] : na[5],
        k & 1 ? a[4] : na[4]
      );
    }
    const rowSel = new Uint8Array(RAM_BYTES);
    for (let r = 0; r < RAM_BYTES; r++) {
      rowSel[r] = and2(hi[r >> 4], lo[r & 15]);
    }
    return rowSel;
  }

  /**
   * Write one byte to `addr in [0..239]` through the Theorem A10 NAND address decoder
   * and gated 4-NAND cross-coupled SR latches (`Sm, Rm, Q, QBar`).
   */
  writeByte(addr: number, val: number): void {
    const a = addr & 0xff;
    if (a >= RAM_BYTES) return;
    this.lastAccessAddr = a;
    this.lastWasWrite = true;

    // Decode exact 1-hot write enable strictly via Theorem A10 NAND junctions
    const rowSel = this.decodeAddress(a);
    // Locate the decoded active row (exact 1-hot verification!)
    let activeRow = -1;
    for (let r = 0; r < RAM_BYTES; r++) {
      const we = nandA10(nandA10(rowSel[r], 1), nandA10(rowSel[r], 1));
      if (we === 1) activeRow = r;
    }
    if (activeRow < 0) return;

    // Settle the 8 gated 4-NAND SR latches on the selected row (we = 1 -> latch D, then we = 0 -> hold)
    const base = activeRow * 8;
    for (let b = 0; b < 8; b++) {
      const d = (val >> b) & 1;
      const idx = base + b;
      // Write pulse (we = 1): 3 relaxation passes settle cross-coupled NAND SR pair
      for (let pass = 0; pass < 3; pass++) {
        this.sm[idx] = nandA10(d, 1);
        this.rm[idx] = nandA10(this.sm[idx], 1);
        this.q[idx] = nandA10(this.sm[idx], this.qb[idx]);
        this.qb[idx] = nandA10(this.rm[idx], this.q[idx]);
      }
      // Return to hold (we = 0): Sm = Rm = 1, cross-coupled SR latch holds (Q, QBar)
      this.sm[idx] = nandA10(d, 0);
      this.rm[idx] = nandA10(this.sm[idx], 0);
      this.q[idx] = nandA10(this.sm[idx], this.qb[idx]);
      this.qb[idx] = nandA10(this.rm[idx], this.q[idx]);
    }
  }

  /**
   * Read one byte from `addr in [0..239]` strictly through the 8-level Theorem A10 NAND
   * read multiplexer tree (sharing inverted address select lines).
   */
  readByte(addr: number): number {
    const a = addr & 0xff;
    if (a >= RAM_BYTES) return 0;
    this.lastAccessAddr = a;
    this.lastWasWrite = false;

    const page = a >> 4;   // 0..14 (4 select bits a[4..7])
    const offset = a & 15; // 0..15 (4 select bits a[0..3])
    let outByte = 0;

    for (let b = 0; b < 8; b++) {
      // Stage 1: 16-to-1 NAND MUX inside the selected 16-byte page (4 levels: a[0..3])
      let cur = this.q[(page * 16 + offset) * 8 + b];
      const sib0 = this.q[(page * 16 + (offset ^ 1)) * 8 + b];
      const s0 = offset & 1;
      cur = s0 === 0 ? mux4A10(s0, cur, sib0) : mux4A10(s0, sib0, cur);
      for (let lvl = 1; lvl < 4; lvl++) {
        const s = (offset >> lvl) & 1;
        cur = s === 0 ? mux4A10(s, cur, 0) : mux4A10(s, 0, cur);
      }
      // Stage 2: 15-to-1 NAND MUX across pages (4 levels: a[4..7])
      for (let lvl = 0; lvl < 4; lvl++) {
        const s = (page >> lvl) & 1;
        cur = s === 0 ? mux4A10(s, cur, 0) : mux4A10(s, 0, cur);
      }
      if (cur) outByte |= 1 << b;
    }

    return outByte;
  }

  /** Export a snapshot of all 240 bytes read directly from the 1,920 SR latch Q outputs. */
  exportBytes(): Uint8Array {
    const out = new Uint8Array(RAM_BYTES);
    for (let r = 0; r < RAM_BYTES; r++) {
      let v = 0;
      const base = r * 8;
      for (let b = 0; b < 8; b++) {
        if (this.q[base + b]) v |= 1 << b;
      }
      out[r] = v;
    }
    return out;
  }

  /**
   * Exhaustively verify ALL 7,680 RAM latch junctions (`Sm, Rm, Q, QBar` across all 1,920 bits)
   * strictly satisfy Theorem A10 at hold (`we = 0`) and complementary `(Q, QBar)` invariant!
   */
  verifyAllRamLatchesA10(): { latchJunctions: number; mismatches: number; passed: boolean } {
    let mismatches = 0;
    for (let i = 0; i < RAM_LATCH_BITS; i++) {
      const expSm = nandA10(0, 0); // 1
      const expRm = nandA10(this.sm[i], 0); // 1
      const expQ = nandA10(this.sm[i], this.qb[i]);
      const expQb = nandA10(this.rm[i], this.q[i]);
      if (
        this.sm[i] !== expSm ||
        this.rm[i] !== expRm ||
        this.q[i] !== expQ ||
        this.qb[i] !== expQb ||
        this.q[i] === this.qb[i]
      ) {
        mismatches++;
      }
    }
    return {
      latchJunctions: RAM_LATCH_JUNCTIONS,
      mismatches,
      passed: mismatches === 0,
    };
  }
}
