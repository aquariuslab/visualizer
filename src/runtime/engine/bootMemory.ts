/**
 * Configure the existing Aquarius RV32 Linux FDT memory range at cold boot.
 * No new memory is created here: the caller supplies the actual engine allocation.
 * Preserve the original 16 MiB fixture bytes and reserve the final 8 KiB for
 * the FDT and boot metadata. Non-Aquarius device trees are caller-owned.
 */
const FDT_MAGIC = 0xd00dfeed;
export const AQUARIUS_RAM_BASE = 0x80000000;
export const AQUARIUS_BOOT_RESERVE_BYTES = 8192;
export const AQUARIUS_MIN_RAM_BYTES = 16 * 1024 * 1024;
export const AQUARIUS_MAX_RV32_RAM_BYTES = 2 * 1024 * 1024 * 1024;

export function configureAquariusBootDtb(
  dtb: Uint8Array,
  allocatedRamBytes: number,
  maxRamBytes: number = AQUARIUS_MAX_RV32_RAM_BYTES
): Uint8Array {
  const out = new Uint8Array(dtb);
  if (out.byteLength < 40) return out;
  const view = new DataView(out.buffer);
  if (view.getUint32(0) !== FDT_MAGIC) return out;
  const total = view.getUint32(4);
  const struct = view.getUint32(8), strings = view.getUint32(12);
  const stringsSize = view.getUint32(32), structSize = view.getUint32(36);
  if (total > out.length || total < 40 || struct < 40 || strings < 40 ||
      struct + structSize > total || strings + stringsSize > total)
    throw new Error("Invalid FDT block bounds");
  const end = struct + structSize, stringsEnd = strings + stringsSize;
  function cstr(off: number, limit: number): { text: string; next: number } {
    if (off >= limit) throw new Error("Invalid FDT string offset");
    let stop = off;
    while (stop < limit && out[stop] !== 0) stop++;
    if (stop >= limit) throw new Error("Unterminated FDT string");
    let text = "";
    for (let i=off; i<stop; i++) text += String.fromCharCode(out[i]);
    return { text, next: stop + 1 };
  }
  const path: string[] = [];
  let pos = struct, reg = -1, regLength = 0, compatible = false, ac = 0, sc = 0, ended = false;
  while (pos + 4 <= end) {
    const token = view.getUint32(pos); pos += 4;
    if (token === 1) {
      const name = cstr(pos, end); pos = (name.next + 3) & ~3;
      path.push(name.text);
    } else if (token === 2) {
      if (!path.length) throw new Error("Unbalanced FDT node");
      path.pop();
    } else if (token === 3) {
      if (pos + 8 > end || !path.length) throw new Error("Invalid FDT property");
      const len = view.getUint32(pos), nameOff = view.getUint32(pos+4); pos += 8;
      if (pos + len > end || nameOff >= stringsSize) throw new Error("Invalid FDT property bounds");
      const name = cstr(strings + nameOff, stringsEnd).text;
      if (path.length === 1) {
        if (name === "compatible") {
          let q = pos;
          while (q < pos + len) {
            const val = cstr(q, pos + len);
            if (val.text === "riscv-minimal-nommu") compatible = true;
            q = val.next;
          }
        }
        if (name === "#address-cells" && len === 4) ac = view.getUint32(pos);
        if (name === "#size-cells" && len === 4) sc = view.getUint32(pos);
      } else if (path.length === 2 && path[1] === "memory@80000000" && name === "reg") {
        if (reg !== -1) throw new Error("Duplicate Aquarius memory reg");
        reg = pos; regLength = len;
      }
      pos = (pos + len + 3) & ~3;
    } else if (token === 4) {
      continue;
    } else if (token === 9) {
      ended = true; break;
    } else throw new Error("Unknown FDT token " + token);
  }
  if (!ended || path.length) throw new Error("Incomplete FDT structure");
  if (!compatible) return out;
  if (reg < 0 || regLength !== 16 || ac !== 2 || sc !== 2 ||
      view.getUint32(reg) !== 0 || view.getUint32(reg+4) !== AQUARIUS_RAM_BASE ||
      view.getUint32(reg+8) !== 0)
    throw new Error("Unsupported Aquarius boot memory layout");
  const ceiling = Math.min(AQUARIUS_MAX_RV32_RAM_BYTES, maxRamBytes);
  if (!Number.isSafeInteger(allocatedRamBytes) || allocatedRamBytes < AQUARIUS_MIN_RAM_BYTES ||
      allocatedRamBytes > ceiling || allocatedRamBytes % 4096 !== 0)
    throw new RangeError(`Aquarius boot requires a valid allocated 16 MiB–${Math.round(ceiling / (1024 * 1024))} MiB RV32 RAM range`);
  if (out.length + 256 > AQUARIUS_BOOT_RESERVE_BYTES)
    throw new Error("FDT exceeds Aquarius boot reserve");
  view.setUint32(reg + 12, (allocatedRamBytes - AQUARIUS_BOOT_RESERVE_BYTES) >>> 0);
  return out;
}
