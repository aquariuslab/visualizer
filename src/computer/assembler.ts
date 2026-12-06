import {
  BR_COND,
  MISC_SUB,
  OP,
  encodeBr,
  encodeJ,
  encodeMisc,
  encodeR,
} from './isa';

export interface AssembleResult {
  words: Uint16Array;
  origin: number;
  labels: Record<string, number>;
}

function parseReg(tok: string, lineNo: number): number {
  const m = /^r([0-3])$/i.exec(tok.trim());
  if (!m) throw new Error(`Line ${lineNo}: expected register R0..R3, got "${tok}"`);
  return Number(m[1]);
}

function parseNumberOrLabel(
  tok: string,
  labels: Record<string, number>,
  lineNo: number,
  allowUndefined = false
): number {
  const t = tok.trim();
  if (/^'.'$/.test(t)) return t.charCodeAt(1);
  if (/^'\\n'$/.test(t)) return 10;
  if (/^'\\r'$/.test(t)) return 13;
  if (/^'\\0'$/.test(t)) return 0;
  if (/^0x[0-9a-f]+$/i.test(t)) return parseInt(t.slice(2), 16);
  if (/^-?[0-9]+$/.test(t)) return parseInt(t, 10);
  if (t in labels) return labels[t];
  if (allowUndefined) return 0;
  throw new Error(`Line ${lineNo}: unknown symbol or number "${t}"`);
}

function stripBracket(tok: string, lineNo: number): string {
  const t = tok.trim();
  if (!t.startsWith('[') || !t.endsWith(']')) {
    throw new Error(`Line ${lineNo}: expected bracketed address [..], got "${t}"`);
  }
  return t.slice(1, -1).trim();
}

function splitOperands(rest: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuote = false;
  let qChar = '';
  for (let i = 0; i < rest.length; i++) {
    const ch = rest[i];
    if (inQuote) {
      cur += ch;
      if (ch === '\\' && i + 1 < rest.length) {
        cur += rest[++i];
      } else if (ch === qChar) {
        inQuote = false;
      }
    } else if (ch === '"' || ch === "'") {
      inQuote = true;
      qChar = ch;
      cur += ch;
    } else if (ch === ',') {
      if (cur.trim().length > 0) out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (cur.trim().length > 0) out.push(cur.trim());
  return out;
}

function stripComment(line: string): string {
  let inQuote = false;
  let qChar = '';
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuote) {
      if (ch === '\\') i++;
      else if (ch === qChar) inQuote = false;
    } else if (ch === '"' || ch === "'") {
      inQuote = true;
      qChar = ch;
    } else if (ch === ';') {
      return line.slice(0, i);
    }
  }
  return line;
}

function parseAsciiString(raw: string, lineNo: number): number[] {
  const t = raw.trim();
  if (!t.startsWith('"') || !t.endsWith('"')) {
    throw new Error(`Line ${lineNo}: expected quoted string, got "${t}"`);
  }
  const bytes: number[] = [];
  for (let i = 1; i < t.length - 1; i++) {
    if (t[i] === '\\' && i + 1 < t.length - 1) {
      const nxt = t[++i];
      if (nxt === 'n') bytes.push(10);
      else if (nxt === 'r') bytes.push(13);
      else if (nxt === 't') bytes.push(9);
      else if (nxt === '0') bytes.push(0);
      else bytes.push(nxt.charCodeAt(0));
    } else {
      bytes.push(t.charCodeAt(i) & 0xff);
    }
  }
  return bytes;
}

interface ParsedStmt {
  lineNo: number;
  op: string;
  args: string[];
  pc: number;
}

/**
 * Two-pass assembler for AQ-8R (`assembleAq8r`).
 * Supports labels, `.org`, `.dw`, `.db`, `.ascii`, `.asciz`, `;` comments,
 * hex (`0x..`), decimal, char literals (`'A'`), and all 16 AQ-8R opcodes.
 */
export function assembleAq8r(source: string, defaultOrigin = 0): AssembleResult {
  const rawLines = source.split(/\r?\n/);
  const labels: Record<string, number> = {};
  const stmts: ParsedStmt[] = [];

  // Pass 1: collect labels & compute PC of every instruction/data item
  let pc = defaultOrigin;
  let minPc = defaultOrigin;
  let maxPc = defaultOrigin;

  for (let li = 0; li < rawLines.length; li++) {
    const lineNo = li + 1;
    let text = stripComment(rawLines[li]).trim();
    if (!text) continue;

    // Support multiple labels or label + instruction on same line
    while (true) {
      const m = /^([A-Za-z_][A-Za-z0-9_]*)\s*:(.*)$/.exec(text);
      if (!m) break;
      labels[m[1]] = pc;
      text = m[2].trim();
    }
    if (!text) continue;

    const sp = /^(\.?[A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$/.exec(text);
    if (!sp) throw new Error(`Line ${lineNo}: cannot parse "${text}"`);
    const op = sp[1].toUpperCase();
    const rest = (sp[2] ?? '').trim();

    if (op === '.ORG') {
      pc = parseNumberOrLabel(rest, labels, lineNo, false);
      continue;
    }

    const args = rest ? splitOperands(rest) : [];
    stmts.push({ lineNo, op, args, pc });

    let size = 1;
    if (op === '.DW' || op === '.DB') {
      size = args.length;
    } else if (op === '.ASCII') {
      size = parseAsciiString(rest, lineNo).length;
    } else if (op === '.ASCIZ') {
      size = parseAsciiString(rest, lineNo).length + 1;
    }
    if (pc < minPc) minPc = pc;
    pc += size;
    if (pc > maxPc) maxPc = pc;
  }

  // Pass 2: emit exact 16-bit machine words
  const len = Math.max(0, maxPc - defaultOrigin);
  const words = new Uint16Array(len);

  for (const st of stmts) {
    const { lineNo, op, args, pc: curPc } = st;
    const outIdx = curPc - defaultOrigin;
    if (outIdx < 0) throw new Error(`Line ${lineNo}: address below origin ${defaultOrigin}`);

    const emit = (w: number, off = 0) => {
      words[outIdx + off] = w & 0xffff;
    };

    switch (op) {
      case '.DW':
      case '.DB': {
        for (let i = 0; i < args.length; i++) {
          emit(parseNumberOrLabel(args[i], labels, lineNo), i);
        }
        break;
      }
      case '.ASCII':
      case '.ASCIZ': {
        const bytes = parseAsciiString(args.join(', '), lineNo);
        for (let i = 0; i < bytes.length; i++) emit(bytes[i], i);
        if (op === '.ASCIZ') emit(0, bytes.length);
        break;
      }
      case 'LDI':
        emit(encodeR(OP.LDI, parseReg(args[0], lineNo), 0, parseNumberOrLabel(args[1], labels, lineNo)));
        break;
      case 'ADD':
        emit(encodeR(OP.ADD, parseReg(args[0], lineNo), parseReg(args[1], lineNo)));
        break;
      case 'SUB':
        emit(encodeR(OP.SUB, parseReg(args[0], lineNo), parseReg(args[1], lineNo)));
        break;
      case 'AND':
        emit(encodeR(OP.AND, parseReg(args[0], lineNo), parseReg(args[1], lineNo)));
        break;
      case 'XOR':
        emit(encodeR(OP.XOR, parseReg(args[0], lineNo), parseReg(args[1], lineNo)));
        break;
      case 'OR':
        emit(encodeR(OP.OR, parseReg(args[0], lineNo), parseReg(args[1], lineNo)));
        break;
      case 'ADDI':
        emit(encodeR(OP.ADDI, parseReg(args[0], lineNo), 0, parseNumberOrLabel(args[1], labels, lineNo)));
        break;
      case 'CMPI':
        emit(encodeR(OP.CMPI, parseReg(args[0], lineNo), 0, parseNumberOrLabel(args[1], labels, lineNo)));
        break;
      case 'LD': {
        const rd = parseReg(args[0], lineNo);
        const inner = stripBracket(args[1], lineNo);
        if (/^r[0-3]$/i.test(inner)) {
          emit(encodeR(OP.LDR, rd, parseReg(inner, lineNo)));
        } else {
          emit(encodeR(OP.LD, rd, 0, parseNumberOrLabel(inner, labels, lineNo)));
        }
        break;
      }
      case 'ST': {
        const rd = parseReg(args[0], lineNo);
        const inner = stripBracket(args[1], lineNo);
        if (/^r[0-3]$/i.test(inner)) {
          emit(encodeR(OP.STR, rd, parseReg(inner, lineNo)));
        } else {
          emit(encodeR(OP.ST, rd, 0, parseNumberOrLabel(inner, labels, lineNo)));
        }
        break;
      }
      case 'LDR':
        emit(encodeR(OP.LDR, parseReg(args[0], lineNo), parseReg(stripBracket(args[1], lineNo), lineNo)));
        break;
      case 'STR':
        emit(encodeR(OP.STR, parseReg(args[0], lineNo), parseReg(stripBracket(args[1], lineNo), lineNo)));
        break;
      case 'JMP':
        emit(encodeJ(OP.JMP, parseNumberOrLabel(args[0], labels, lineNo)));
        break;
      case 'JAL':
      case 'CALL':
        emit(encodeJ(OP.JAL, parseNumberOrLabel(args[0], labels, lineNo)));
        break;
      case 'BEQ':
      case 'BZ':
      case 'BNE':
      case 'BNZ':
      case 'BCS':
      case 'BGE':
      case 'BCC':
      case 'BLT': {
        const target = parseNumberOrLabel(args[0], labels, lineNo);
        const rel = target - (curPc + 1);
        if (rel < -128 || rel > 127) {
          throw new Error(`Line ${lineNo}: branch target "${args[0]}" out of range (rel=${rel})`);
        }
        const cond =
          op === 'BEQ' || op === 'BZ'
            ? BR_COND.BEQ
            : op === 'BNE' || op === 'BNZ'
              ? BR_COND.BNE
              : op === 'BCS' || op === 'BGE'
                ? BR_COND.BCS
                : BR_COND.BCC;
        emit(encodeBr(cond, rel));
        break;
      }
      case 'RET':
        emit(encodeMisc(MISC_SUB.RET));
        break;
      case 'MOV':
        emit(encodeMisc(MISC_SUB.MOV, parseReg(args[0], lineNo), parseReg(args[1], lineNo)));
        break;
      case 'SHR':
        emit(encodeMisc(MISC_SUB.SHR, parseReg(args[0], lineNo)));
        break;
      case 'SHL':
        emit(encodeMisc(MISC_SUB.SHL, parseReg(args[0], lineNo)));
        break;
      case 'CMP':
        emit(encodeMisc(MISC_SUB.CMP, parseReg(args[0], lineNo), parseReg(args[1], lineNo)));
        break;
      case 'HALT':
        emit(encodeMisc(MISC_SUB.HALT));
        break;
      case 'LDROM':
        emit(encodeMisc(MISC_SUB.LDROM, parseReg(args[0], lineNo)));
        break;
      case 'NOP':
        emit(encodeMisc(MISC_SUB.MOV, 0, 0));
        break;
      default:
        throw new Error(`Line ${lineNo}: unknown opcode "${op}"`);
    }
  }

  return { words, origin: defaultOrigin, labels };
}

/** Disassemble one 16-bit AQ-8R word into human-readable assembly. */
export function disassembleAq8r(word: number): string {
  const op = (word >> 12) & 0xf;
  const rd = (word >> 10) & 0x3;
  const rs = (word >> 8) & 0x3;
  const imm8 = word & 0xff;
  const addr12 = word & 0xfff;
  const hex2 = (n: number) => `0x${n.toString(16).toUpperCase().padStart(2, '0')}`;
  const hex3 = (n: number) => `0x${n.toString(16).toUpperCase().padStart(3, '0')}`;

  switch (op) {
    case OP.LDI: return `LDI R${rd}, ${hex2(imm8)}`;
    case OP.ADD: return `ADD R${rd}, R${rs}`;
    case OP.SUB: return `SUB R${rd}, R${rs}`;
    case OP.AND: return `AND R${rd}, R${rs}`;
    case OP.XOR: return `XOR R${rd}, R${rs}`;
    case OP.OR: return `OR R${rd}, R${rs}`;
    case OP.ADDI: return `ADDI R${rd}, ${hex2(imm8)}`;
    case OP.CMPI: return `CMPI R${rd}, ${hex2(imm8)}`;
    case OP.LD: return `LD R${rd}, [${hex2(imm8)}]`;
    case OP.ST: return `ST R${rd}, [${hex2(imm8)}]`;
    case OP.LDR: return `LDR R${rd}, [R${rs}]`;
    case OP.STR: return `STR R${rd}, [R${rs}]`;
    case OP.JMP: return `JMP ${hex3(addr12)}`;
    case OP.JAL: return `JAL ${hex3(addr12)}`;
    case OP.BR: {
      const cond = (word >> 8) & 0xf;
      const rel = imm8 >= 128 ? imm8 - 256 : imm8;
      const mn = cond === 0 ? 'BEQ' : cond === 1 ? 'BNE' : cond === 2 ? 'BCS' : 'BCC';
      return `${mn} ${rel >= 0 ? '+' : ''}${rel}`;
    }
    case OP.MISC: {
      const sub = word & 0xf;
      if (sub === MISC_SUB.RET) return 'RET';
      if (sub === MISC_SUB.MOV) return `MOV R${rd}, R${rs}`;
      if (sub === MISC_SUB.SHR) return `SHR R${rd}`;
      if (sub === MISC_SUB.SHL) return `SHL R${rd}`;
      if (sub === MISC_SUB.CMP) return `CMP R${rd}, R${rs}`;
      if (sub === MISC_SUB.HALT) return 'HALT';
      if (sub === MISC_SUB.LDROM) return `LDROM R${rd}`;
      return `.DW 0x${word.toString(16).padStart(4, '0')}`;
    }
    default:
      return `.DW 0x${word.toString(16).padStart(4, '0')}`;
  }
}
