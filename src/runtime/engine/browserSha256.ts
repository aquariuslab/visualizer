/**
 * Pure browser/Worker/Node synchronous SHA-256 + canonical RV32IMA state hash.
 * Zero `node:crypto` or `Buffer` dependencies; byte-identical to
 * `computeCanonicalStateSha256()` in staged `runtime/src/reference.ts` and `boot_linux.c`.
 */

const K256 = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export class IncrementalSha256 {
  private h0 = 0x6a09e667;
  private h1 = 0xbb67ae85;
  private h2 = 0x3c6ef372;
  private h3 = 0xa54ff53a;
  private h4 = 0x510e527f;
  private h5 = 0x9b05688c;
  private h6 = 0x1f83d9ab;
  private h7 = 0x5be0cd19;

  private readonly block = new Uint8Array(64);
  private readonly w = new Uint32Array(64);
  private blockLen = 0;
  private totalBytes = 0;

  update(data: Uint8Array): this {
    let off = 0;
    const len = data.byteLength;
    this.totalBytes += len;

    if (this.blockLen > 0) {
      const need = 64 - this.blockLen;
      if (len < need) {
        this.block.set(data, this.blockLen);
        this.blockLen += len;
        return this;
      }
      this.block.set(data.subarray(0, need), this.blockLen);
      this.compress(this.block, 0);
      this.blockLen = 0;
      off = need;
    }

    while (off + 64 <= len) {
      this.compress(data, off);
      off += 64;
    }

    if (off < len) {
      this.block.set(data.subarray(off), 0);
      this.blockLen = len - off;
    }
    return this;
  }

  private compress(buf: Uint8Array, off: number): void {
    const w = this.w;
    for (let i = 0; i < 16; i++) {
      const j = off + (i << 2);
      w[i] = ((buf[j] << 24) | (buf[j + 1] << 16) | (buf[j + 2] << 8) | buf[j + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const w15 = w[i - 15];
      const w2 = w[i - 2];
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = this.h0;
    let b = this.h1;
    let c = this.h2;
    let d = this.h3;
    let e = this.h4;
    let f = this.h5;
    let g = this.h6;
    let h = this.h7;

    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + K256[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    this.h0 = (this.h0 + a) >>> 0;
    this.h1 = (this.h1 + b) >>> 0;
    this.h2 = (this.h2 + c) >>> 0;
    this.h3 = (this.h3 + d) >>> 0;
    this.h4 = (this.h4 + e) >>> 0;
    this.h5 = (this.h5 + f) >>> 0;
    this.h6 = (this.h6 + g) >>> 0;
    this.h7 = (this.h7 + h) >>> 0;
  }

  digestHex(): string {
    const bitLenHi = Math.floor((this.totalBytes * 8) / 0x100000000) >>> 0;
    const bitLenLo = (this.totalBytes * 8) >>> 0;

    this.block[this.blockLen++] = 0x80;
    if (this.blockLen > 56) {
      this.block.fill(0, this.blockLen, 64);
      this.compress(this.block, 0);
      this.blockLen = 0;
    }
    this.block.fill(0, this.blockLen, 56);
    const dv = new DataView(this.block.buffer, this.block.byteOffset, 64);
    dv.setUint32(56, bitLenHi, false);
    dv.setUint32(60, bitLenLo, false);
    this.compress(this.block, 0);

    const out = [this.h0, this.h1, this.h2, this.h3, this.h4, this.h5, this.h6, this.h7];
    return out.map((v) => v.toString(16).padStart(8, '0')).join('');
  }
}

export function sha256HexBytes(data: Uint8Array): string {
  return new IncrementalSha256().update(data).digestHex();
}

export interface Rv32ArchHashInput {
  x: Uint32Array;
  pc: number;
  priv: number;
  wfi: number;
  mstatus: number;
  mie: number;
  mtvec: number;
  mscratch: number;
  mepc: number;
  mcause: number;
  mtval: number;
  mtime: bigint;
  mtimecmp: bigint;
}

/**
 * Canonical SHA-256 hash of full architectural state + dense RAM words,
 * byte-identical to `computeCanonicalStateSha256` in `runtime/src/reference.ts`
 * and `compute_state_sha256` in `boot_linux.c`.
 */
export function computeBrowserCanonicalStateSha256(
  st: Rv32ArchHashInput,
  ramWords: Uint32Array
): string {
  const hdr = new ArrayBuffer(178);
  const view = new DataView(hdr);
  let off = 0;
  for (let r = 0; r < 32; r++) {
    view.setUint32(off, st.x[r] >>> 0, true);
    off += 4;
  }
  view.setUint32(off, st.pc >>> 0, true); off += 4;
  view.setUint8(off, st.priv & 0xff); off += 1;
  view.setUint8(off, st.wfi & 0xff); off += 1;
  view.setUint32(off, st.mstatus >>> 0, true); off += 4;
  view.setUint32(off, st.mie >>> 0, true); off += 4;
  view.setUint32(off, st.mtvec >>> 0, true); off += 4;
  view.setUint32(off, st.mscratch >>> 0, true); off += 4;
  view.setUint32(off, st.mepc >>> 0, true); off += 4;
  view.setUint32(off, st.mcause >>> 0, true); off += 4;
  view.setUint32(off, st.mtval >>> 0, true); off += 4;
  view.setBigUint64(off, st.mtime, true); off += 8;
  view.setBigUint64(off, st.mtimecmp, true); off += 8;

  const h = new IncrementalSha256();
  h.update(new Uint8Array(hdr));
  h.update(new Uint8Array(ramWords.buffer, ramWords.byteOffset, ramWords.byteLength));
  return h.digestHex();
}
