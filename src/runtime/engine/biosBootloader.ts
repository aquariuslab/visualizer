/**
 * Aquarius Substrate-First Contract — Aquarius BIOS Bootloader State Machine & OS Sideloader
 * (`runtime/src/biosBootloader.ts`)
 *
 * Pure, deterministic, zero-Node-dependency BIOS contract shared across:
 *   - `aquarius-engine/runtime/src/contract.ts`
 *   - `computer.aquariuslab.org` (headless substrate-first particle computer)
 *   - `visualizer.aquariuslab.org` (complete Prototype 1.5.0 live simulation + BIOS overlay)
 *
 * State Machine:
 *   `SPLASH -> BIOS_MENU -> LOAD_IMAGE -> BOOT_ON_PARTICLES -> RUNNING`
 *   (with instant skip `SPLASH -> LOAD_IMAGE` on `Enter` or 1.4 s timer expiry,
 *    and fail-closed recovery `LOAD_IMAGE -> BIOS_MENU` on invalid sideload images).
 *
 * Capabilities:
 *   1. Canonical Aquarius dual-wave glyph (`M2.5 13.5 6.8 8.5...`) BIOS splash screen
 *      with a 1,400 ms interactive window (`Press F2 / B for BIOS`, `Enter` to skip).
 *   2. Built-in boot targets:
 *        - `softspace-pass-h-native`: Native Pass H / softerspace Cavity (IETF draft-lmtlssss-softspace-01)
 *        - `linux-6.5.12-rv32ima`: Linux 6.5.12 RV32IMA on Particle Junctions
 *        - `aq8r-monitor`: AQ-8R 180,737-Junction Monitor
 *   3. Custom OS Sideloading:
 *        - RV32IMA flat binary (`.bin`) or Linux RISC-V `Image`
 *        - Optional custom Flattened Device Tree (`.dtb`)
 *        - Optional `initrd` ramdisk image
 *        - Configurable initial particle-backed RAM (`16 MiB` up to probed `maxGuestRamBytes`)
 *        - Strict magic, header, FDT structure, and size-bound validation BEFORE loading
 *          into GPU-private particle buffers.
 */

import {
  AQ8R_MONITOR_LOGICAL_JUNCTIONS,
  PASS_H_PAGE_COORD_BYTES,
  PASS_H_PAGE_TOTAL_BYTES,
  PASS_H_PARTICLES_PER_4K_PAGE,
  RV32_CORE_ALLOCATED_PARTICLES,
  RV32_CORE_LOGICAL_JUNCTIONS,
  SUBSTRATE_BOOT_RESERVE_BYTES,
  SUBSTRATE_MAX_RV32_RAM_BYTES,
  SUBSTRATE_MIB,
  SUBSTRATE_MIN_LINUX_RAM_BYTES,
  SUBSTRATE_PAGE_BYTES,
  computeTheoremA13RamJunctions,
  type SubstrateCapacityEnvelope,
} from "./substrateCapacityContract.ts";

export const AQUARIUS_BIOS_SCHEMA = "aquarius.bios-bootloader.v1" as const;

/** Canonical Aquarius dual-wave SVG glyph matching `aquariuslab-shared/site.json`. */
export const AQUARIUS_GLYPH_VIEWBOX = "0 0 32 32" as const;
export const AQUARIUS_GLYPH_PATH_TOP =
  "M2.5 13.5 6.8 8.5l4.3 5 4.3-5 4.3 5 4.3-5 4.3 5" as const;
export const AQUARIUS_GLYPH_PATH_BOTTOM =
  "M2.5 23.5 6.8 18.5l4.3 5 4.3-5 4.3 5 4.3-5 4.3 5" as const;
export const AQUARIUS_GLYPH_SVG_PATH =
  "M2.5 13.5 6.8 8.5l4.3 5 4.3-5 4.3 5 4.3-5 4.3 5M2.5 23.5 6.8 18.5l4.3 5 4.3-5 4.3 5 4.3-5 4.3 5" as const;
export const AQUARIUS_GLYPH_UNICODE = "♒︎" as const;
export const AQUARIUS_GLYPH_STROKE_WIDTH = 2.6 as const;

/** Default interactive BIOS splash window (1.4 s). */
export const AQUARIUS_BIOS_SPLASH_WINDOW_MS = 1400 as const;

export const AQUARIUS_BIOS_HOTKEYS = Object.freeze({
  enterBios: Object.freeze(["F2", "b", "B"] as const),
  instantBoot: Object.freeze(["Enter"] as const),
});

export interface AquariusGlyphSpec {
  readonly viewBox: typeof AQUARIUS_GLYPH_VIEWBOX;
  readonly path: typeof AQUARIUS_GLYPH_SVG_PATH;
  readonly pathTop: typeof AQUARIUS_GLYPH_PATH_TOP;
  readonly pathBottom: typeof AQUARIUS_GLYPH_PATH_BOTTOM;
  readonly strokeWidth: typeof AQUARIUS_GLYPH_STROKE_WIDTH;
  readonly unicode: typeof AQUARIUS_GLYPH_UNICODE;
}

export const AQUARIUS_BIOS_GLYPH_SPEC: AquariusGlyphSpec = Object.freeze({
  viewBox: AQUARIUS_GLYPH_VIEWBOX,
  path: AQUARIUS_GLYPH_SVG_PATH,
  pathTop: AQUARIUS_GLYPH_PATH_TOP,
  pathBottom: AQUARIUS_GLYPH_PATH_BOTTOM,
  strokeWidth: AQUARIUS_GLYPH_STROKE_WIDTH,
  unicode: AQUARIUS_GLYPH_UNICODE,
});

/** Exact Aquarius BIOS state machine phases. */
export type BiosState =
  | "SPLASH"
  | "BIOS_MENU"
  | "LOAD_IMAGE"
  | "BOOT_ON_PARTICLES"
  | "RUNNING";

export type BuiltinBiosTargetId =
  | "softspace-pass-h-native"
  | "linux-6.5.12-rv32ima"
  | "aq8r-monitor";

export type BiosBootTargetId = BuiltinBiosTargetId | "custom-sideload";

export interface BiosBootTargetSpec {
  readonly id: BiosBootTargetId;
  readonly label: string;
  readonly shortLabel: string;
  readonly description: string;
  readonly isa: "pass-h-native" | "rv32ima" | "aq8r";
  readonly builtin: boolean;
  readonly defaultRamBytes: number;
  readonly minRamBytes: number;
  readonly defaultImagePath: string | null;
  readonly defaultDtbPath: string | null;
  readonly supportsCustomDtb: boolean;
  readonly supportsInitrd: boolean;
  readonly coreLogicalJunctions: number;
}

export const BUILTIN_BIOS_TARGETS: readonly BiosBootTargetSpec[] = Object.freeze([
  Object.freeze({
    id: "softspace-pass-h-native" as const,
    label: "Native Pass H / softerspace Cavity (draft-lmtlssss-softspace-01)",
    shortLabel: "Pass H / softerspace",
    description:
      "Primary native Pass H / softerspace 12-vessel particle circulation and Theorem A17/A18(c) quotient spine.",
    isa: "pass-h-native" as const,
    builtin: true,
    defaultRamBytes: SUBSTRATE_MIN_LINUX_RAM_BYTES,
    minRamBytes: 65_536,
    defaultImagePath: null,
    defaultDtbPath: null,
    supportsCustomDtb: false,
    supportsInitrd: false,
    coreLogicalJunctions: 0,
  }),
  Object.freeze({
    id: "linux-6.5.12-rv32ima" as const,
    label: "Linux 6.5.12 RV32IMA on Particle Junctions",
    shortLabel: "Linux 6.5.12 RV32IMA",
    description:
      "Cold-boot Linux 6.5.12 RV32IMA kernel directly on Pass H GPU-private particle junctions.",
    isa: "rv32ima" as const,
    builtin: true,
    defaultRamBytes: SUBSTRATE_MIN_LINUX_RAM_BYTES,
    minRamBytes: SUBSTRATE_MIN_LINUX_RAM_BYTES,
    defaultImagePath: "/runtime/fixtures/boot/Image",
    defaultDtbPath: "/runtime/fixtures/boot/aquarius_16mb.dtb",
    supportsCustomDtb: true,
    supportsInitrd: true,
    coreLogicalJunctions: RV32_CORE_LOGICAL_JUNCTIONS,
  }),
  Object.freeze({
    id: "aq8r-monitor" as const,
    label: "AQ-8R 180,737-Junction Monitor",
    shortLabel: "AQ-8R Monitor",
    description:
      "Native 180,737-junction Theorem A10/A13 AQ-8R virtual computer monitor.",
    isa: "aq8r" as const,
    builtin: true,
    defaultRamBytes: SUBSTRATE_MIN_LINUX_RAM_BYTES,
    minRamBytes: 65_536,
    defaultImagePath: null,
    defaultDtbPath: null,
    supportsCustomDtb: false,
    supportsInitrd: false,
    coreLogicalJunctions: AQ8R_MONITOR_LOGICAL_JUNCTIONS,
  }),
]);

export const CUSTOM_SIDELOAD_TARGET_SPEC: BiosBootTargetSpec = Object.freeze({
  id: "custom-sideload",
  label: "Custom OS Image (RV32IMA / Linux Sideload)",
  shortLabel: "Custom OS Sideload",
  description:
    "User-supplied RV32IMA flat binary or Linux Image + optional .dtb & initrd loaded directly into GPU-private particle buffers.",
  isa: "rv32ima",
  builtin: false,
  defaultRamBytes: SUBSTRATE_MIN_LINUX_RAM_BYTES,
  minRamBytes: SUBSTRATE_MIN_LINUX_RAM_BYTES,
  defaultImagePath: null,
  defaultDtbPath: "/runtime/fixtures/boot/aquarius_16mb.dtb",
  supportsCustomDtb: true,
  supportsInitrd: true,
  coreLogicalJunctions: RV32_CORE_LOGICAL_JUNCTIONS,
});

export type SideloadImageFormat =
  | "linux-riscv-image"
  | "raw-rv32ima-binary"
  | "unknown";

export type SideloadInitrdFormat =
  | "cpio-newc"
  | "gzip"
  | "zstd"
  | "lz4"
  | "xz"
  | "raw-ramdisk";

export type BiosValidationErrorCode =
  | "EMPTY_IMAGE"
  | "IMAGE_TOO_SMALL"
  | "IMAGE_UNALIGNED"
  | "IMAGE_TOO_LARGE"
  | "ALL_ZERO_IMAGE"
  | "UNPROGRAMMED_IMAGE"
  | "UNSUPPORTED_ELF_BINARY"
  | "UNSUPPORTED_BINARY_FORMAT"
  | "INVALID_LINUX_IMAGE_HEADER"
  | "INVALID_DTB_MAGIC"
  | "INVALID_DTB_BOUNDS"
  | "INVALID_DTB_STRUCTURE"
  | "DTB_EXCEEDS_BOOT_RESERVE"
  | "EMPTY_INITRD"
  | "INITRD_TOO_LARGE"
  | "RAM_OUT_OF_RANGE"
  | "RAM_NOT_PAGE_ALIGNED"
  | "BUNDLE_EXCEEDS_CONFIGURED_RAM"
  | "MISSING_CUSTOM_IMAGE"
  | "INVALID_STATE_TRANSITION";

export interface BiosValidationIssue {
  readonly code: BiosValidationErrorCode;
  readonly field: "image" | "dtb" | "initrd" | "ram" | "bundle" | "state";
  readonly message: string;
}

export interface SideloadImageValidationResult {
  readonly ok: boolean;
  readonly format: SideloadImageFormat;
  readonly byteLength: number;
  readonly linuxHeader?: {
    readonly magic: "RISCV" | "RSC05" | "RISCV+RSC05";
    readonly textOffset: bigint;
    readonly imageSize: bigint;
  };
  readonly warnings: readonly string[];
  readonly errors: readonly BiosValidationIssue[];
}

export interface FdtDtbValidationResult {
  readonly ok: boolean;
  readonly byteLength: number;
  readonly totalSize: number;
  readonly isAquariusCompatible: boolean;
  readonly hasMemory80000000Node: boolean;
  readonly errors: readonly BiosValidationIssue[];
}

export interface InitrdValidationResult {
  readonly ok: boolean;
  readonly format: SideloadInitrdFormat | null;
  readonly byteLength: number;
  readonly errors: readonly BiosValidationIssue[];
}

export interface CustomOsBundleInput {
  readonly imageName: string;
  readonly imageBytes: Uint8Array;
  readonly dtbName?: string | null;
  readonly dtbBytes?: Uint8Array | null;
  readonly initrdName?: string | null;
  readonly initrdBytes?: Uint8Array | null;
}

export interface CustomOsBundleValidationResult {
  readonly ok: boolean;
  readonly image: SideloadImageValidationResult;
  readonly dtb: FdtDtbValidationResult | null;
  readonly initrd: InitrdValidationResult | null;
  readonly ramValid: boolean;
  readonly totalPayloadBytes: number;
  readonly configuredRamBytes: number;
  readonly maxGuestRamBytes: number;
  readonly errors: readonly BiosValidationIssue[];
  readonly warnings: readonly string[];
}

export interface BiosRamFootprintEstimate {
  readonly guestRamBytes: number;
  readonly guestRamPages: number;
  readonly requiredRamParticles: number;
  readonly totalEngineParticles: number;
  readonly gpuCoordBytes: number;
  readonly gpuTotalBackingBytes: number;
  readonly logicalA13RamJunctions: bigint;
}

export interface BiosBootPlan {
  readonly schema: typeof AQUARIUS_BIOS_SCHEMA;
  readonly target: BiosBootTargetSpec;
  readonly configuredRamBytes: number;
  readonly maxGuestRamBytes: number;
  readonly ramFootprint: BiosRamFootprintEstimate;
  readonly customBundle: CustomOsBundleInput | null;
  readonly validation: CustomOsBundleValidationResult | null;
  readonly loadAddressPhys: number;
  readonly dtbReserveBytes: number;
  readonly initrdLoadAddressPhys: number | null;
}

export interface BiosSnapshot {
  readonly schema: typeof AQUARIUS_BIOS_SCHEMA;
  readonly state: BiosState;
  readonly splashWindowMs: number;
  readonly splashElapsedMs: number;
  readonly splashRemainingMs: number;
  readonly splashProgress01: number;
  readonly glyph: AquariusGlyphSpec;
  readonly promptHint: string;
  readonly selectedTargetId: BiosBootTargetId;
  readonly selectedTarget: BiosBootTargetSpec;
  readonly builtinTargets: readonly BiosBootTargetSpec[];
  readonly configuredRamBytes: number;
  readonly minRamBytes: number;
  readonly maxGuestRamBytes: number;
  readonly ramOptionsBytes: readonly number[];
  readonly ramFootprint: BiosRamFootprintEstimate;
  readonly customBundle: CustomOsBundleInput | null;
  readonly customValidation: CustomOsBundleValidationResult | null;
  readonly activeBootPlan: BiosBootPlan | null;
  readonly lastError: BiosValidationIssue | null;
  readonly bootLog: readonly string[];
  readonly substrateSummary: {
    readonly backendTier: SubstrateCapacityEnvelope["backendTier"];
    readonly isHardwareWebGpu: boolean;
    readonly deviceName: string;
    readonly E_max: number;
    readonly N_max: number;
    readonly maxGuestRamBytes: number;
    readonly measuredJePerSec: number;
    readonly derivedFlopsCeiling: number;
    readonly encodedCrtDepth: bigint;
  } | null;
}

export interface BiosBootloaderOptions {
  readonly splashWindowMs?: number;
  readonly defaultTargetId?: BuiltinBiosTargetId;
  readonly maxGuestRamBytes?: number;
  readonly initialRamBytes?: number;
  readonly substrateEnvelope?: SubstrateCapacityEnvelope | null;
}

export type BiosStateListener = (snapshot: BiosSnapshot) => void;

const FDT_MAGIC = 0xd00dfeed;
const RV32_RAM_BASE_PHYS = 0x80000000;
const LINUX_RISCV_MAGIC2_LE = 0x05435352; // "RSC\x05"

const STANDARD_RAM_PRESETS_MIB = [16, 32, 64, 128, 256, 512, 1024, 2048] as const;

function readUint64LeBigInt(view: DataView, byteOffset: number): bigint {
  const lo = BigInt(view.getUint32(byteOffset, true));
  const hi = BigInt(view.getUint32(byteOffset + 4, true));
  return lo | (hi << 32n);
}

function hasAsciiAt(bytes: Uint8Array, offset: number, ascii: string): boolean {
  if (offset < 0 || offset + ascii.length > bytes.byteLength) return false;
  for (let i = 0; i < ascii.length; i++) {
    if (bytes[offset + i] !== ascii.charCodeAt(i)) return false;
  }
  return true;
}

function isAllByte(bytes: Uint8Array, value: number): boolean {
  const sampleLimit = Math.min(bytes.byteLength, 65536);
  for (let i = 0; i < sampleLimit; i++) {
    if (bytes[i] !== value) return false;
  }
  if (bytes.byteLength <= sampleLimit) return true;
  // Also check tail if large buffer had zero/0xff prefix
  for (let i = sampleLimit; i < bytes.byteLength; i++) {
    if (bytes[i] !== value) return false;
  }
  return true;
}

/**
 * Estimates Pass H 56-bit / 7-byte full-state particle & GPU storage footprint for a chosen RAM size.
 */
export function estimateBiosRamParticleFootprint(guestRamBytes: number): BiosRamFootprintEstimate {
  const safeBytes = Math.max(0, Math.floor(guestRamBytes));
  const guestRamPages = Math.ceil(safeBytes / SUBSTRATE_PAGE_BYTES);
  const requiredRamParticles = guestRamPages * PASS_H_PARTICLES_PER_4K_PAGE;
  return {
    guestRamBytes: safeBytes,
    guestRamPages,
    requiredRamParticles,
    totalEngineParticles: RV32_CORE_ALLOCATED_PARTICLES + requiredRamParticles,
    gpuCoordBytes: guestRamPages * PASS_H_PAGE_COORD_BYTES,
    gpuTotalBackingBytes: guestRamPages * PASS_H_PAGE_TOTAL_BYTES,
    logicalA13RamJunctions: computeTheoremA13RamJunctions(safeBytes),
  };
}

/**
 * Computes selectable particle-backed RAM sizes from `16 MiB` up to probed `maxGuestRamBytes`.
 */
export function computeBiosRamOptions(
  maxGuestRamBytes: number,
  minRamBytes: number = SUBSTRATE_MIN_LINUX_RAM_BYTES
): readonly number[] {
  const cap = Math.min(
    SUBSTRATE_MAX_RV32_RAM_BYTES,
    Math.floor(Math.max(0, maxGuestRamBytes) / SUBSTRATE_PAGE_BYTES) * SUBSTRATE_PAGE_BYTES
  );
  if (cap < minRamBytes) {
    return cap > 0 ? [cap] : [];
  }
  const out: number[] = [];
  for (const mib of STANDARD_RAM_PRESETS_MIB) {
    const bytes = mib * SUBSTRATE_MIB;
    if (bytes >= minRamBytes && bytes <= cap) {
      out.push(bytes);
    }
  }
  if (out.length === 0 || out[out.length - 1] !== cap) {
    // Include exact probed ceiling if non-power-of-two (aligned to MiB if >= 1 MiB)
    const capMibAligned = Math.floor(cap / SUBSTRATE_MIB) * SUBSTRATE_MIB;
    if (capMibAligned >= minRamBytes && !out.includes(capMibAligned)) {
      out.push(capMibAligned);
    }
  }
  return out;
}

/**
 * Validates requested particle-backed RAM size against `[minRamBytes, maxGuestRamBytes]`.
 */
export function validateBiosRamSelection(
  configuredRamBytes: number,
  maxGuestRamBytes: number,
  minRamBytes: number = SUBSTRATE_MIN_LINUX_RAM_BYTES
): readonly BiosValidationIssue[] {
  const errors: BiosValidationIssue[] = [];
  const hardCeiling = Math.min(SUBSTRATE_MAX_RV32_RAM_BYTES, Math.max(0, maxGuestRamBytes));
  if (!Number.isSafeInteger(configuredRamBytes) || configuredRamBytes < minRamBytes || configuredRamBytes > hardCeiling) {
    errors.push({
      code: "RAM_OUT_OF_RANGE",
      field: "ram",
      message: `Particle-backed RAM (${Math.round(configuredRamBytes / SUBSTRATE_MIB)} MiB) must be within ${Math.round(minRamBytes / SUBSTRATE_MIB)} MiB – ${Math.round(hardCeiling / SUBSTRATE_MIB)} MiB.`,
    });
  } else if (configuredRamBytes % SUBSTRATE_PAGE_BYTES !== 0) {
    errors.push({
      code: "RAM_NOT_PAGE_ALIGNED",
      field: "ram",
      message: `Particle-backed RAM (${configuredRamBytes} B) must be a multiple of 4,096 B.`,
    });
  }
  return errors;
}

/**
 * Validates a user-supplied RV32IMA flat binary or Linux RISC-V `Image` before loading into
 * GPU-private particle buffers.
 */
export function validateSideloadImage(
  bytes: Uint8Array,
  opts: { maxImageBytes?: number } = {}
): SideloadImageValidationResult {
  const errors: BiosValidationIssue[] = [];
  const warnings: string[] = [];
  const len = bytes.byteLength;
  const maxImageBytes = opts.maxImageBytes ?? SUBSTRATE_MAX_RV32_RAM_BYTES - SUBSTRATE_BOOT_RESERVE_BYTES;

  if (len === 0) {
    errors.push({
      code: "EMPTY_IMAGE",
      field: "image",
      message: "Kernel image file is empty (0 bytes).",
    });
    return { ok: false, format: "unknown", byteLength: 0, warnings, errors };
  }

  if (len < 4) {
    errors.push({
      code: "IMAGE_TOO_SMALL",
      field: "image",
      message: `Kernel image is only ${len} byte(s); RV32IMA requires at least one 4-byte instruction.`,
    });
    return { ok: false, format: "unknown", byteLength: len, warnings, errors };
  }

  if (len > maxImageBytes) {
    errors.push({
      code: "IMAGE_TOO_LARGE",
      field: "image",
      message: `Kernel image (${len.toLocaleString("en-US")} B) exceeds available guest particle RAM (${maxImageBytes.toLocaleString("en-US")} B).`,
    });
    return { ok: false, format: "unknown", byteLength: len, warnings, errors };
  }

  // Reject ELF executables with clear RV32 diagnostic
  if (len >= 4 && bytes[0] === 0x7f && bytes[1] === 0x45 && bytes[2] === 0x4c && bytes[3] === 0x46) {
    const elfClass = len > 4 ? bytes[4] : 0;
    const eMachine = len >= 20 ? bytes[18] | (bytes[19] << 8) : 0;
    const isRv32Elf = elfClass === 1 && eMachine === 243;
    errors.push({
      code: "UNSUPPORTED_ELF_BINARY",
      field: "image",
      message: isRv32Elf
        ? "RV32 ELF executable detected; convert to a flat binary (`riscv32-unknown-elf-objcopy -O binary`) or supply a Linux RISC-V `Image`."
        : `Unsupported ELF binary (class=${elfClass === 2 ? "64-bit" : elfClass}, machine=${eMachine}); Aquarius BIOS boots flat RV32IMA binaries or Linux RV32 Image files.`,
    });
    return { ok: false, format: "unknown", byteLength: len, warnings, errors };
  }

  // Reject obvious non-RV32 container formats (PE/MZ, Mach-O, WASM, ZIP, HTML/text)
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const word0Be = view.getUint32(0, false);
  const word0Le = view.getUint32(0, true);
  if (
    (bytes[0] === 0x4d && bytes[1] === 0x5a) || // PE/MZ
    word0Be === 0xfeedface ||
    word0Be === 0xfeedfacf ||
    word0Be === 0xcefaedfe ||
    word0Be === 0xcffaedfe ||
    word0Be === 0xcafebabe || // Mach-O / Java class
    word0Be === 0x0061736d || // WASM \0asm
    (bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 0x03 && bytes[3] === 0x04) || // ZIP
    hasAsciiAt(bytes, 0, "<!DOCTYPE") ||
    hasAsciiAt(bytes, 0, "<!doctype") ||
    hasAsciiAt(bytes, 0, "<html")
  ) {
    errors.push({
      code: "UNSUPPORTED_BINARY_FORMAT",
      field: "image",
      message:
        "File header matches a non-RISC-V executable or container (PE/Mach-O/WASM/ZIP/HTML). Supply a Linux RV32 `Image` or raw RV32IMA `.bin`.",
    });
    return { ok: false, format: "unknown", byteLength: len, warnings, errors };
  }

  if (isAllByte(bytes, 0x00)) {
    errors.push({
      code: "ALL_ZERO_IMAGE",
      field: "image",
      message: "Kernel image contains only zero bytes (no executable instructions).",
    });
    return { ok: false, format: "unknown", byteLength: len, warnings, errors };
  }

  if (isAllByte(bytes, 0xff) || word0Le === 0xffffffff) {
    errors.push({
      code: "UNPROGRAMMED_IMAGE",
      field: "image",
      message: "Kernel entry word is 0xffffffff (invalid/unprogrammed RISC-V instruction).",
    });
    return { ok: false, format: "unknown", byteLength: len, warnings, errors };
  }

  // Check for standard Linux RISC-V Image header (magic "RISCV\0\0\0" at 0x30 and/or "RSC\x05" at 0x38)
  if (len >= 64) {
    const hasMagic1 =
      hasAsciiAt(bytes, 0x30, "RISCV") &&
      bytes[0x35] === 0 &&
      bytes[0x36] === 0 &&
      bytes[0x37] === 0;
    const hasMagic2 = view.getUint32(0x38, true) === LINUX_RISCV_MAGIC2_LE;
    if (hasMagic1 || hasMagic2) {
      const textOffset = readUint64LeBigInt(view, 0x08);
      const imageSize = readUint64LeBigInt(view, 0x10);
      if (imageSize > BigInt(maxImageBytes)) {
        errors.push({
          code: "INVALID_LINUX_IMAGE_HEADER",
          field: "image",
          message: `Linux RISC-V Image header declares image_size=${imageSize.toString()} B, exceeding available guest RAM (${maxImageBytes} B).`,
        });
        return { ok: false, format: "linux-riscv-image", byteLength: len, warnings, errors };
      }
      if (textOffset > BigInt(maxImageBytes)) {
        errors.push({
          code: "INVALID_LINUX_IMAGE_HEADER",
          field: "image",
          message: `Linux RISC-V Image header declares text_offset=${textOffset.toString()} B, exceeding available guest RAM (${maxImageBytes} B).`,
        });
        return { ok: false, format: "linux-riscv-image", byteLength: len, warnings, errors };
      }
      const magicLabel =
        hasMagic1 && hasMagic2 ? "RISCV+RSC05" : hasMagic1 ? "RISCV" : "RSC05";
      return {
        ok: true,
        format: "linux-riscv-image",
        byteLength: len,
        linuxHeader: {
          magic: magicLabel,
          textOffset,
          imageSize,
        },
        warnings,
        errors,
      };
    }
  }

  // Raw flat RV32IMA binary
  if (len % 4 !== 0) {
    warnings.push(
      `Raw RV32IMA binary length (${len} B) is not 4-byte aligned; tail bytes will be zero-padded in particle RAM.`
    );
  }
  const low2 = word0Le & 0x3;
  if (low2 !== 0x3) {
    warnings.push(
      `Entry word 0x${word0Le.toString(16).padStart(8, "0")} does not have standard 32-bit RV32IMA opcode bits [1:0]=11 (compressed RVC is not enabled in RV32IMA).`
    );
  }

  return {
    ok: true,
    format: "raw-rv32ima-binary",
    byteLength: len,
    warnings,
    errors,
  };
}

/**
 * Validates an optional Flattened Device Tree (`.dtb`) binary matching `bootMemory.ts`
 * FDT header & token structure checks.
 */
export function validateFdtDtb(bytes: Uint8Array): FdtDtbValidationResult {
  const errors: BiosValidationIssue[] = [];
  const len = bytes.byteLength;
  if (len < 40) {
    errors.push({
      code: "INVALID_DTB_BOUNDS",
      field: "dtb",
      message: `DTB is only ${len} bytes (minimum FDT header is 40 bytes).`,
    });
    return {
      ok: false,
      byteLength: len,
      totalSize: 0,
      isAquariusCompatible: false,
      hasMemory80000000Node: false,
      errors,
    };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, false);
  if (magic !== FDT_MAGIC) {
    errors.push({
      code: "INVALID_DTB_MAGIC",
      field: "dtb",
      message: `Invalid DTB magic 0x${magic.toString(16).padStart(8, "0")} (expected 0xd00dfeed).`,
    });
    return {
      ok: false,
      byteLength: len,
      totalSize: 0,
      isAquariusCompatible: false,
      hasMemory80000000Node: false,
      errors,
    };
  }

  const total = view.getUint32(4, false);
  const structOff = view.getUint32(8, false);
  const stringsOff = view.getUint32(12, false);
  const stringsSize = view.getUint32(32, false);
  const structSize = view.getUint32(36, false);

  if (
    total > len ||
    total < 40 ||
    structOff < 40 ||
    stringsOff < 40 ||
    structOff + structSize > total ||
    stringsOff + stringsSize > total
  ) {
    errors.push({
      code: "INVALID_DTB_BOUNDS",
      field: "dtb",
      message: `DTB section offsets/sizes exceed declared totalsize (${total} B).`,
    });
    return {
      ok: false,
      byteLength: len,
      totalSize: total,
      isAquariusCompatible: false,
      hasMemory80000000Node: false,
      errors,
    };
  }

  if (len + 256 > SUBSTRATE_BOOT_RESERVE_BYTES) {
    errors.push({
      code: "DTB_EXCEEDS_BOOT_RESERVE",
      field: "dtb",
      message: `DTB (${len} B) exceeds Aquarius ${SUBSTRATE_BOOT_RESERVE_BYTES} B boot reserve (max ${SUBSTRATE_BOOT_RESERVE_BYTES - 256} B).`,
    });
    return {
      ok: false,
      byteLength: len,
      totalSize: total,
      isAquariusCompatible: false,
      hasMemory80000000Node: false,
      errors,
    };
  }

  const structEnd = structOff + structSize;
  const stringsEnd = stringsOff + stringsSize;
  const readCstr = (off: number, limit: number): { text: string; next: number } | null => {
    if (off >= limit) return null;
    let stop = off;
    while (stop < limit && bytes[stop] !== 0) stop++;
    if (stop >= limit) return null;
    let text = "";
    for (let i = off; i < stop; i++) text += String.fromCharCode(bytes[i]);
    return { text, next: stop + 1 };
  };

  const path: string[] = [];
  let pos = structOff;
  let ended = false;
  let isAquariusCompatible = false;
  let hasMemory80000000Node = false;

  while (pos + 4 <= structEnd) {
    const token = view.getUint32(pos, false);
    pos += 4;
    if (token === 1) {
      const name = readCstr(pos, structEnd);
      if (!name) {
        errors.push({
          code: "INVALID_DTB_STRUCTURE",
          field: "dtb",
          message: "Unterminated FDT node name in DTB structure block.",
        });
        break;
      }
      pos = (name.next + 3) & ~3;
      path.push(name.text);
      if (path.length === 2 && path[1] === "memory@80000000") {
        hasMemory80000000Node = true;
      }
    } else if (token === 2) {
      if (path.length === 0) {
        errors.push({
          code: "INVALID_DTB_STRUCTURE",
          field: "dtb",
          message: "Unbalanced FDT_END_NODE token in DTB.",
        });
        break;
      }
      path.pop();
    } else if (token === 3) {
      if (pos + 8 > structEnd || path.length === 0) {
        errors.push({
          code: "INVALID_DTB_STRUCTURE",
          field: "dtb",
          message: "Truncated FDT_PROP header in DTB.",
        });
        break;
      }
      const propLen = view.getUint32(pos, false);
      const nameOff = view.getUint32(pos + 4, false);
      pos += 8;
      if (pos + propLen > structEnd || nameOff >= stringsSize) {
        errors.push({
          code: "INVALID_DTB_STRUCTURE",
          field: "dtb",
          message: "FDT_PROP payload or name offset out of bounds.",
        });
        break;
      }
      const propName = readCstr(stringsOff + nameOff, stringsEnd);
      if (!propName) {
        errors.push({
          code: "INVALID_DTB_STRUCTURE",
          field: "dtb",
          message: "Unterminated FDT property name in strings block.",
        });
        break;
      }
      if (path.length === 1 && propName.text === "compatible") {
        let q = pos;
        while (q < pos + propLen) {
          const val = readCstr(q, pos + propLen);
          if (!val) break;
          if (val.text === "riscv-minimal-nommu") isAquariusCompatible = true;
          q = val.next;
        }
      }
      pos = (pos + propLen + 3) & ~3;
    } else if (token === 4) {
      continue;
    } else if (token === 9) {
      ended = true;
      break;
    } else {
      errors.push({
        code: "INVALID_DTB_STRUCTURE",
        field: "dtb",
        message: `Unknown FDT structure token 0x${token.toString(16)}.`,
      });
      break;
    }
  }

  if (errors.length === 0 && (!ended || path.length !== 0)) {
    errors.push({
      code: "INVALID_DTB_STRUCTURE",
      field: "dtb",
      message: "Incomplete FDT structure block (missing FDT_END or unclosed node).",
    });
  }

  return {
    ok: errors.length === 0,
    byteLength: len,
    totalSize: total,
    isAquariusCompatible,
    hasMemory80000000Node,
    errors,
  };
}

/**
 * Validates an optional `initrd` ramdisk image before loading into GPU-private particle buffers.
 */
export function validateInitrd(
  bytes: Uint8Array,
  maxInitrdBytes: number = SUBSTRATE_MAX_RV32_RAM_BYTES - SUBSTRATE_BOOT_RESERVE_BYTES
): InitrdValidationResult {
  const errors: BiosValidationIssue[] = [];
  const len = bytes.byteLength;
  if (len === 0) {
    errors.push({
      code: "EMPTY_INITRD",
      field: "initrd",
      message: "Initrd image is empty (0 bytes).",
    });
    return { ok: false, format: null, byteLength: 0, errors };
  }
  if (len > maxInitrdBytes) {
    errors.push({
      code: "INITRD_TOO_LARGE",
      field: "initrd",
      message: `Initrd (${len.toLocaleString("en-US")} B) exceeds available guest RAM (${maxInitrdBytes.toLocaleString("en-US")} B).`,
    });
    return { ok: false, format: null, byteLength: len, errors };
  }

  let format: SideloadInitrdFormat = "raw-ramdisk";
  if (hasAsciiAt(bytes, 0, "070701") || hasAsciiAt(bytes, 0, "070702")) {
    format = "cpio-newc";
  } else if (len >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    format = "gzip";
  } else if (
    len >= 4 &&
    bytes[0] === 0x28 &&
    bytes[1] === 0xb5 &&
    bytes[2] === 0x2f &&
    bytes[3] === 0xfd
  ) {
    format = "zstd";
  } else if (
    len >= 4 &&
    bytes[0] === 0x04 &&
    bytes[1] === 0x22 &&
    bytes[2] === 0x4d &&
    bytes[3] === 0x18
  ) {
    format = "lz4";
  } else if (
    len >= 6 &&
    bytes[0] === 0xfd &&
    bytes[1] === 0x37 &&
    bytes[2] === 0x7a &&
    bytes[3] === 0x58 &&
    bytes[4] === 0x5a &&
    bytes[5] === 0x00
  ) {
    format = "xz";
  }

  return { ok: true, format, byteLength: len, errors };
}

/**
 * Validates a complete custom OS sideload bundle (image + optional DTB + optional initrd + RAM bounds).
 */
export function validateCustomOsBundle(
  bundle: CustomOsBundleInput,
  opts: {
    configuredRamBytes: number;
    maxGuestRamBytes: number;
    minRamBytes?: number;
  }
): CustomOsBundleValidationResult {
  const minRam = opts.minRamBytes ?? SUBSTRATE_MIN_LINUX_RAM_BYTES;
  const ramErrors = validateBiosRamSelection(
    opts.configuredRamBytes,
    opts.maxGuestRamBytes,
    minRam
  );
  const ramValid = ramErrors.length === 0;
  const usableRam = Math.max(0, opts.configuredRamBytes - SUBSTRATE_BOOT_RESERVE_BYTES);

  const image = validateSideloadImage(bundle.imageBytes, { maxImageBytes: usableRam });
  const dtb = bundle.dtbBytes ? validateFdtDtb(bundle.dtbBytes) : null;
  const initrd = bundle.initrdBytes ? validateInitrd(bundle.initrdBytes, usableRam) : null;

  const errors: BiosValidationIssue[] = [
    ...ramErrors,
    ...image.errors,
    ...(dtb ? dtb.errors : []),
    ...(initrd ? initrd.errors : []),
  ];
  const warnings: string[] = [...image.warnings];

  const totalPayloadBytes =
    bundle.imageBytes.byteLength +
    SUBSTRATE_BOOT_RESERVE_BYTES +
    (bundle.initrdBytes ? bundle.initrdBytes.byteLength : 0);

  if (ramValid && totalPayloadBytes > opts.configuredRamBytes) {
    errors.push({
      code: "BUNDLE_EXCEEDS_CONFIGURED_RAM",
      field: "bundle",
      message: `Combined kernel + boot reserve + initrd (${totalPayloadBytes.toLocaleString("en-US")} B) exceeds configured particle-backed RAM (${opts.configuredRamBytes.toLocaleString("en-US")} B).`,
    });
  }

  return {
    ok: errors.length === 0,
    image,
    dtb,
    initrd,
    ramValid,
    totalPayloadBytes,
    configuredRamBytes: opts.configuredRamBytes,
    maxGuestRamBytes: opts.maxGuestRamBytes,
    errors,
    warnings,
  };
}

/**
 * Resolves a target descriptor by ID.
 */
export function getBiosTargetSpec(targetId: BiosBootTargetId): BiosBootTargetSpec {
  if (targetId === "custom-sideload") return CUSTOM_SIDELOAD_TARGET_SPEC;
  const found = BUILTIN_BIOS_TARGETS.find((t) => t.id === targetId);
  return found ?? BUILTIN_BIOS_TARGETS[0];
}

/**
 * Deterministic Aquarius BIOS state machine controller.
 * Framework-agnostic: drives both `computer.aquariuslab.org` and `visualizer.aquariuslab.org`.
 */
export class AquariusBiosBootloader {
  private state: BiosState = "SPLASH";
  private readonly splashWindowMs: number;
  private splashElapsedMs = 0;
  private selectedTargetId: BiosBootTargetId;
  private configuredRamBytes: number;
  private maxGuestRamBytes: number;
  private substrateEnvelope: SubstrateCapacityEnvelope | null;
  private customBundle: CustomOsBundleInput | null = null;
  private customValidation: CustomOsBundleValidationResult | null = null;
  private activeBootPlan: BiosBootPlan | null = null;
  private lastError: BiosValidationIssue | null = null;
  private readonly bootLog: string[] = [];
  private readonly listeners = new Set<BiosStateListener>();

  constructor(opts: BiosBootloaderOptions = {}) {
    this.splashWindowMs = Math.max(0, Math.floor(opts.splashWindowMs ?? AQUARIUS_BIOS_SPLASH_WINDOW_MS));
    this.selectedTargetId = opts.defaultTargetId ?? "softspace-pass-h-native";
    this.substrateEnvelope = opts.substrateEnvelope ?? null;
    const probedMax =
      opts.maxGuestRamBytes ??
      opts.substrateEnvelope?.maxGuestRamBytes ??
      SUBSTRATE_MIN_LINUX_RAM_BYTES;
    this.maxGuestRamBytes = Math.min(
      SUBSTRATE_MAX_RV32_RAM_BYTES,
      Math.max(SUBSTRATE_MIN_LINUX_RAM_BYTES, Math.floor(probedMax / SUBSTRATE_PAGE_BYTES) * SUBSTRATE_PAGE_BYTES)
    );
    const desiredInitial = opts.initialRamBytes ?? SUBSTRATE_MIN_LINUX_RAM_BYTES;
    this.configuredRamBytes = Math.min(
      this.maxGuestRamBytes,
      Math.max(SUBSTRATE_MIN_LINUX_RAM_BYTES, Math.floor(desiredInitial / SUBSTRATE_PAGE_BYTES) * SUBSTRATE_PAGE_BYTES)
    );
    this.appendLog(
      `Aquarius BIOS v1.0 initialized — splash window ${this.splashWindowMs} ms (F2/B: BIOS Setup, Enter: instant boot)`
    );
  }

  subscribe(listener: BiosStateListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    const snap = this.getSnapshot();
    for (const listener of this.listeners) {
      listener(snap);
    }
  }

  private appendLog(line: string): void {
    this.bootLog.push(line);
    if (this.bootLog.length > 64) {
      this.bootLog.shift();
    }
  }

  /** Updates probed Layer-0 substrate capacity envelope and clamps RAM bounds cleanly. */
  setSubstrateEnvelope(envelope: SubstrateCapacityEnvelope): BiosSnapshot {
    this.substrateEnvelope = envelope;
    if (envelope.maxGuestRamBytes > 0) {
      this.maxGuestRamBytes = Math.min(
        SUBSTRATE_MAX_RV32_RAM_BYTES,
        Math.floor(envelope.maxGuestRamBytes / SUBSTRATE_PAGE_BYTES) * SUBSTRATE_PAGE_BYTES
      );
      if (this.configuredRamBytes > this.maxGuestRamBytes) {
        this.configuredRamBytes = this.maxGuestRamBytes;
      }
    }
    if (this.customBundle) {
      this.customValidation = validateCustomOsBundle(this.customBundle, {
        configuredRamBytes: this.configuredRamBytes,
        maxGuestRamBytes: this.maxGuestRamBytes,
      });
    }
    this.appendLog(
      `Layer-0 substrate probed: ${envelope.deviceName} · E_max=${envelope.E_max} · R_max=${Math.round(envelope.maxGuestRamBytes / SUBSTRATE_MIB)} MiB · CRT=10^15`
    );
    this.emit();
    return this.getSnapshot();
  }

  /** Advances the 1.4 s BIOS splash countdown deterministically. Auto-transitions to `LOAD_IMAGE` at expiry. */
  advanceSplash(deltaMs: number): BiosSnapshot {
    if (this.state !== "SPLASH") return this.getSnapshot();
    const dt = Number.isFinite(deltaMs) ? Math.max(0, deltaMs) : 0;
    this.splashElapsedMs = Math.min(this.splashWindowMs, this.splashElapsedMs + dt);
    if (this.splashElapsedMs >= this.splashWindowMs) {
      return this.beginLoad();
    }
    this.emit();
    return this.getSnapshot();
  }

  /** Handles keyboard input during BIOS splash (`F2`/`b`/`B` enters `BIOS_MENU`, `Enter` skips splash). */
  handleKey(key: string): boolean {
    if (this.state === "SPLASH") {
      if (key === "F2" || key === "b" || key === "B") {
        this.enterBiosMenu();
        return true;
      }
      if (key === "Enter") {
        this.skipSplashAndBoot();
        return true;
      }
    }
    return false;
  }

  /** Transitions `SPLASH` (or `RUNNING`) -> `BIOS_MENU`. */
  enterBiosMenu(): BiosSnapshot {
    if (this.state !== "SPLASH" && this.state !== "RUNNING" && this.state !== "BIOS_MENU") {
      this.lastError = {
        code: "INVALID_STATE_TRANSITION",
        field: "state",
        message: `Cannot enter BIOS_MENU from state ${this.state}.`,
      };
      this.emit();
      return this.getSnapshot();
    }
    this.state = "BIOS_MENU";
    this.lastError = null;
    this.appendLog("Entered Aquarius BIOS Setup · Boot Target & OS Sideloading");
    this.emit();
    return this.getSnapshot();
  }

  /** Instant skip from `SPLASH` -> `LOAD_IMAGE`. */
  skipSplashAndBoot(): BiosSnapshot {
    if (this.state !== "SPLASH") return this.getSnapshot();
    this.splashElapsedMs = this.splashWindowMs;
    this.appendLog("Splash skipped via Enter — proceeding to image load.");
    return this.beginLoad();
  }

  /** Selects a built-in target or custom sideload target. */
  selectTarget(targetId: BiosBootTargetId): BiosSnapshot {
    this.selectedTargetId = targetId;
    this.lastError = null;
    const spec = getBiosTargetSpec(targetId);
    this.appendLog(`Selected boot target: ${spec.label}`);
    this.emit();
    return this.getSnapshot();
  }

  /** Configures initial particle-backed RAM size (`16 MiB` up to `maxGuestRamBytes`). */
  setConfiguredRamBytes(ramBytes: number): BiosSnapshot {
    const target = getBiosTargetSpec(this.selectedTargetId);
    const issues = validateBiosRamSelection(ramBytes, this.maxGuestRamBytes, target.minRamBytes);
    if (issues.length > 0) {
      this.lastError = issues[0];
      this.emit();
      return this.getSnapshot();
    }
    this.configuredRamBytes = ramBytes;
    this.lastError = null;
    if (this.customBundle) {
      this.customValidation = validateCustomOsBundle(this.customBundle, {
        configuredRamBytes: this.configuredRamBytes,
        maxGuestRamBytes: this.maxGuestRamBytes,
      });
    }
    this.appendLog(
      `Configured initial particle-backed RAM: ${Math.round(ramBytes / SUBSTRATE_MIB)} MiB`
    );
    this.emit();
    return this.getSnapshot();
  }

  /** Attaches and validates a user-supplied RV32IMA / Linux OS image + optional `.dtb` + optional `initrd`. */
  attachCustomOsBundle(bundle: CustomOsBundleInput): CustomOsBundleValidationResult {
    this.customBundle = bundle;
    const validation = validateCustomOsBundle(bundle, {
      configuredRamBytes: this.configuredRamBytes,
      maxGuestRamBytes: this.maxGuestRamBytes,
    });
    this.customValidation = validation;
    if (validation.ok) {
      this.selectedTargetId = "custom-sideload";
      this.lastError = null;
      this.appendLog(
        `Validated custom OS sideload: ${bundle.imageName} (${validation.image.format}, ${bundle.imageBytes.byteLength.toLocaleString("en-US")} B)`
      );
    } else {
      this.lastError = validation.errors[0] ?? null;
      this.appendLog(
        `Custom OS sideload rejected: ${this.lastError?.message ?? "validation failed"}`
      );
    }
    this.emit();
    return validation;
  }

  /** Clears any attached custom OS bundle and reverts target to built-in Linux 6.5.12. */
  clearCustomOsBundle(): BiosSnapshot {
    this.customBundle = null;
    this.customValidation = null;
    if (this.selectedTargetId === "custom-sideload") {
      this.selectedTargetId = "softspace-pass-h-native";
    }
    this.lastError = null;
    this.emit();
    return this.getSnapshot();
  }

  /**
   * Transitions `SPLASH` or `BIOS_MENU` -> `LOAD_IMAGE` after validating target, RAM bounds,
   * and (if custom sideload) the custom OS bundle. Fails closed into `BIOS_MENU` on invalid input.
   */
  beginLoad(): BiosSnapshot {
    if (this.state !== "SPLASH" && this.state !== "BIOS_MENU") {
      this.lastError = {
        code: "INVALID_STATE_TRANSITION",
        field: "state",
        message: `Cannot transition to LOAD_IMAGE from state ${this.state}.`,
      };
      this.emit();
      return this.getSnapshot();
    }

    const target = getBiosTargetSpec(this.selectedTargetId);
    const ramIssues = validateBiosRamSelection(
      this.configuredRamBytes,
      this.maxGuestRamBytes,
      target.minRamBytes
    );
    if (ramIssues.length > 0) {
      this.state = "BIOS_MENU";
      this.lastError = ramIssues[0];
      this.emit();
      return this.getSnapshot();
    }

    if (this.selectedTargetId === "custom-sideload") {
      if (!this.customBundle) {
        this.state = "BIOS_MENU";
        this.lastError = {
          code: "MISSING_CUSTOM_IMAGE",
          field: "image",
          message: "Select an RV32IMA binary or Linux Image file before booting Custom OS Sideload.",
        };
        this.emit();
        return this.getSnapshot();
      }
      const recheck = validateCustomOsBundle(this.customBundle, {
        configuredRamBytes: this.configuredRamBytes,
        maxGuestRamBytes: this.maxGuestRamBytes,
      });
      this.customValidation = recheck;
      if (!recheck.ok) {
        this.state = "BIOS_MENU";
        this.lastError = recheck.errors[0];
        this.emit();
        return this.getSnapshot();
      }
    }

    const initrdBytes = this.customBundle?.initrdBytes;
    const initrdLoadAddressPhys =
      this.selectedTargetId === "custom-sideload" && initrdBytes
        ? RV32_RAM_BASE_PHYS +
          Math.floor(
            (this.configuredRamBytes - SUBSTRATE_BOOT_RESERVE_BYTES - initrdBytes.byteLength) /
              SUBSTRATE_PAGE_BYTES
          ) *
            SUBSTRATE_PAGE_BYTES
        : null;

    this.activeBootPlan = {
      schema: AQUARIUS_BIOS_SCHEMA,
      target,
      configuredRamBytes: this.configuredRamBytes,
      maxGuestRamBytes: this.maxGuestRamBytes,
      ramFootprint: estimateBiosRamParticleFootprint(this.configuredRamBytes),
      customBundle: this.selectedTargetId === "custom-sideload" ? this.customBundle : null,
      validation: this.selectedTargetId === "custom-sideload" ? this.customValidation : null,
      loadAddressPhys: RV32_RAM_BASE_PHYS,
      dtbReserveBytes: SUBSTRATE_BOOT_RESERVE_BYTES,
      initrdLoadAddressPhys,
    };

    this.state = "LOAD_IMAGE";
    this.lastError = null;
    this.appendLog(
      `Loading ${target.shortLabel} into ${Math.round(this.configuredRamBytes / SUBSTRATE_MIB)} MiB GPU-private particle pool...`
    );
    this.emit();
    return this.getSnapshot();
  }

  /** Transitions `LOAD_IMAGE` -> `BOOT_ON_PARTICLES` once image & patched DTB are loaded into particle buffers. */
  markBootingOnParticles(detail?: string): BiosSnapshot {
    if (this.state !== "LOAD_IMAGE") {
      this.lastError = {
        code: "INVALID_STATE_TRANSITION",
        field: "state",
        message: `Cannot transition to BOOT_ON_PARTICLES from state ${this.state}.`,
      };
      this.emit();
      return this.getSnapshot();
    }
    this.state = "BOOT_ON_PARTICLES";
    this.lastError = null;
    this.appendLog(
      detail ?? `Cold reset complete — booting ${getBiosTargetSpec(this.selectedTargetId).shortLabel} on Pass H particle junctions.`
    );
    this.emit();
    return this.getSnapshot();
  }

  /** Transitions `BOOT_ON_PARTICLES` -> `RUNNING` when OS reaches live execution / interactive prompt. */
  markRunning(detail?: string): BiosSnapshot {
    if (this.state !== "BOOT_ON_PARTICLES") {
      this.lastError = {
        code: "INVALID_STATE_TRANSITION",
        field: "state",
        message: `Cannot transition to RUNNING from state ${this.state}.`,
      };
      this.emit();
      return this.getSnapshot();
    }
    this.state = "RUNNING";
    this.lastError = null;
    this.appendLog(
      detail ?? `${getBiosTargetSpec(this.selectedTargetId).shortLabel} running live on GPU particle substrate.`
    );
    this.emit();
    return this.getSnapshot();
  }

  /** Fail-closed recovery from `LOAD_IMAGE` or `BOOT_ON_PARTICLES` back to `BIOS_MENU` with error details. */
  failLoad(message: string, code: BiosValidationErrorCode = "INVALID_STATE_TRANSITION"): BiosSnapshot {
    this.state = "BIOS_MENU";
    this.lastError = { code, field: "bundle", message };
    this.appendLog(`Boot halted (${code}): ${message}`);
    this.emit();
    return this.getSnapshot();
  }

  /** Cold reboots back into `SPLASH` (or directly into `BIOS_MENU` when `openMenu = true`). */
  reboot(openMenu = false): BiosSnapshot {
    this.splashElapsedMs = 0;
    this.activeBootPlan = null;
    this.lastError = null;
    this.state = openMenu ? "BIOS_MENU" : "SPLASH";
    this.appendLog(openMenu ? "Rebooted into Aquarius BIOS Setup." : "Cold reboot to Aquarius BIOS splash.");
    this.emit();
    return this.getSnapshot();
  }

  /** Read-only immutable snapshot for UI rendering and telemetry. */
  getSnapshot(): BiosSnapshot {
    const selectedTarget = getBiosTargetSpec(this.selectedTargetId);
    const splashRemainingMs = Math.max(0, this.splashWindowMs - this.splashElapsedMs);
    const splashProgress01 =
      this.splashWindowMs > 0
        ? Math.min(1, Math.max(0, this.splashElapsedMs / this.splashWindowMs))
        : 1;
    const ramOptionsBytes = computeBiosRamOptions(
      this.maxGuestRamBytes,
      selectedTarget.minRamBytes
    );
    return {
      schema: AQUARIUS_BIOS_SCHEMA,
      state: this.state,
      splashWindowMs: this.splashWindowMs,
      splashElapsedMs: this.splashElapsedMs,
      splashRemainingMs,
      splashProgress01,
      glyph: AQUARIUS_BIOS_GLYPH_SPEC,
      promptHint: "Press F2 / B for BIOS · Enter to boot now",
      selectedTargetId: this.selectedTargetId,
      selectedTarget,
      builtinTargets: BUILTIN_BIOS_TARGETS,
      configuredRamBytes: this.configuredRamBytes,
      minRamBytes: selectedTarget.minRamBytes,
      maxGuestRamBytes: this.maxGuestRamBytes,
      ramOptionsBytes,
      ramFootprint: estimateBiosRamParticleFootprint(this.configuredRamBytes),
      customBundle: this.customBundle,
      customValidation: this.customValidation,
      activeBootPlan: this.activeBootPlan,
      lastError: this.lastError,
      bootLog: [...this.bootLog],
      substrateSummary: this.substrateEnvelope
        ? {
            backendTier: this.substrateEnvelope.backendTier,
            isHardwareWebGpu: this.substrateEnvelope.isHardwareWebGpu,
            deviceName: this.substrateEnvelope.deviceName,
            E_max: this.substrateEnvelope.E_max,
            N_max: this.substrateEnvelope.N_max,
            maxGuestRamBytes: this.substrateEnvelope.maxGuestRamBytes,
            measuredJePerSec: this.substrateEnvelope.measuredJePerSec,
            derivedFlopsCeiling: this.substrateEnvelope.derivedFlopsCeiling,
            encodedCrtDepth: this.substrateEnvelope.encodedCrtDepth,
          }
        : null,
    };
  }
}
