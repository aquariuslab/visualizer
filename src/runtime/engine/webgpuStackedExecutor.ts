/**
 * Aquarius Wave 022 — Resident WebGPU Composed-Capacity Executor (ABI v2)
 * (`stacked-capacity-021/src/webgpuStackedExecutor.ts`)
 *
 * Zero Node-only imports (runs identically in browser WebGPU 1.0 and Node tests).
 *
 * Exact ABI v2 parity with supervisor-verified Apple M1 Metal (`STACKED-METAL-V2-022.json`):
 *   - 144-byte `StackedDescUniform` (exact shared offsets via `encodeStackedRuntimeDescU32`)
 *   - 32-byte/element `user_payload` (N prefix + 7N state words, 12 independent phase channels)
 *   - 20-byte/element `StackedElementOutput` (full 20/18/20+4 + 12 A17 phase bits)
 *   - Default highline `"fused-common-spine"` (`stacked_aquarius_fused_highline_main`, 1 compute pass,
 *     geometry materialized & verified ONLY when `retainGeometry: true`), plus
 *     `"literal-reversible-network"` (`stacked_stage1_fib200_lut3_main` -> `stacked_stage234_aquarius_main`
 *     chained in ONE `queue.submit()`)
 *   - WebGPU 1.0 `layout: "auto"` compliant bind groups matching exact static bindings per entry point
 *   - Independent full-state + 12-channel A17 phase oracle on readback
 *   - Honest `guestExecutionSource: "host-encoded-descriptor"` (never pretends host params executed RV32 guest on GPU)
 *   - Explicit fail-closed `confirmGpuCoordinated: true` guard
 */

import {
  auditStackedCompositionEligibility,
  modInvPow2_20,
} from "./commutationRegistry.ts";
import {
  STACKED_ABI_VERSION,
  STACKED_CAPACITY_ABI_SCHEMA,
  STACKED_DESC_BYTES,
  STACKED_INPUT_BYTES_PER_ELEMENT,
  STACKED_INPUT_WORDS_PER_ELEMENT,
  STACKED_MASK_20,
  STACKED_OUTPUT_BYTES_PER_ELEMENT,
  STACKED_OUTPUT_WORDS_PER_ELEMENT,
  STACKED_PHASE_CHANNELS,
  STACKED_SWIRL_PHYS_STRIDE,
  buildStackedFullPayload,
  computeStackedOutputDigest64,
  encodeStackedRuntimeDescU32,
  normalizeCrtStepsBigInt,
  verifyStackedOutputsAgainstIndependentOracle,
  type ResidentStackedCapacityConfig,
  type ResidentStackedCapacityResult,
  type StackedChargedTimingsMs,
  type StackedExecutionMode,
  type StackedNativeCounterpartMetrics,
} from "./stackedCapacityAbi.ts";
import {
  planMidpointToPlateau,
  type DeviceGpuMemoryEnvelope,
} from "./stackedMidpointPlanner.ts";

export interface StackedWgBuffer {
  readonly size: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface StackedWgComputePassEncoder {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface StackedWgCommandEncoder {
  beginComputePass(): StackedWgComputePassEncoder;
  copyBufferToBuffer(
    source: StackedWgBuffer,
    sourceOffset: number,
    destination: StackedWgBuffer,
    destinationOffset: number,
    size: number
  ): void;
  finish(): unknown;
}

export interface StackedWgDevice {
  readonly limits?: {
    readonly maxBufferSize?: number;
    readonly maxStorageBufferBindingSize?: number;
    readonly maxStorageBuffersPerShaderStage?: number;
  };
  createShaderModule(desc: { code: string; label?: string }): unknown;
  createComputePipeline(desc: {
    layout: "auto" | unknown;
    compute: { module: unknown; entryPoint: string };
    label?: string;
  }): { getBindGroupLayout(index: number): unknown };
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: StackedWgBuffer } }>;
    label?: string;
  }): unknown;
  createBuffer(desc: { size: number; usage: number; label?: string }): StackedWgBuffer;
  createCommandEncoder(desc?: { label?: string }): StackedWgCommandEncoder;
  readonly queue: {
    writeBuffer(buffer: StackedWgBuffer, offset: number, data: ArrayBufferView): void;
    submit(commandBuffers: unknown[]): void;
    onSubmittedWorkDone(): Promise<void>;
  };
}

export const WG_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

export const WG_MAP_READ = 0x0001;

function round3(n: number): number {
  return Number(n.toFixed(3));
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/**
 * Exact 144-byte WGSL `StackedDescUniform` serializer — delegates directly to
 * `encodeStackedRuntimeDescU32` so C++, Metal, CUDA, WGSL, and TypeScript share
 * ONE single byte-for-byte descriptor layout with zero offset drift.
 */
export function encodeWgslStackedDescUniformU32(
  cfg: ResidentStackedCapacityConfig,
  rv32Sentinel = 0x51a7f00d
): Uint32Array {
  return encodeStackedRuntimeDescU32(cfg, modInvPow2_20, rv32Sentinel);
}

/** Build packed `[24 x vring f32-bits, N x pb_u]` storage buffer matching WGSL binding 3. */
export function buildPbAndVesselBufferU32(nElements: number): Uint32Array {
  const buf = new ArrayBuffer((24 + nElements) * 4);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  for (let v = 0; v < 12; v++) {
    const ang = (v * 2 * Math.PI) / 12;
    f32[v * 2] = 8.4 * Math.cos(ang);
    f32[v * 2 + 1] = 8.4 * Math.sin(ang);
  }
  for (let i = 0; i < nElements; i++) {
    u32[24 + i] = (Math.imul(i, 2654435761) + 28633115) >>> 0;
  }
  return u32;
}

export interface WebGpuStackedExecutorOptions {
  readonly device: StackedWgDevice;
  readonly deviceName: string;
  readonly wgslSource: string;
  readonly totalWorkingSetBytes?: number;
  readonly validatedAnchorPlateauElements?: number | null;
}

export class WebGpuStackedCapacityExecutor {
  private readonly device: StackedWgDevice;
  private readonly deviceName: string;
  private readonly wgslSource: string;
  private readonly env: DeviceGpuMemoryEnvelope;

  private compileMs = 0;
  private compiled = false;
  private psoFusedHighline: { getBindGroupLayout(i: number): unknown } | null = null;
  private psoStage1: { getBindGroupLayout(i: number): unknown } | null = null;
  private psoStage234: { getBindGroupLayout(i: number): unknown } | null = null;
  private psoNativeAlg: { getBindGroupLayout(i: number): unknown } | null = null;
  private psoNativeBs: { getBindGroupLayout(i: number): unknown } | null = null;

  constructor(opts: WebGpuStackedExecutorOptions) {
    this.device = opts.device;
    this.deviceName = opts.deviceName;
    this.wgslSource = opts.wgslSource;
    const maxBuf = opts.device.limits?.maxBufferSize ?? 268_435_456;
    const maxBind = opts.device.limits?.maxStorageBufferBindingSize ?? 134_217_728;
    this.env = {
      deviceName: opts.deviceName,
      backend: "webgpu",
      maxSingleBufferBytes: maxBuf,
      maxStorageBindingBytes: maxBind,
      totalWorkingSetBytes: opts.totalWorkingSetBytes ?? Math.max(maxBuf * 2, 1_073_741_824),
      validatedAnchorPlateauElements: opts.validatedAnchorPlateauElements ?? null,
    };
  }

  planMidpoint(
    cfg: Pick<
      ResidentStackedCapacityConfig,
      "retainGeometry" | "materializeSwirl1M" | "runNativeCounterparts" | "executionMode"
    >
  ) {
    return planMidpointToPlateau(this.env, {
      retainGeometry: Boolean(cfg.retainGeometry),
      materializeSwirl1M: Boolean(cfg.materializeSwirl1M),
      includeNativeCounterparts: cfg.runNativeCounterparts !== false,
      literalMode: cfg.executionMode === "literal-reversible-network",
    });
  }

  private ensureCompiled(): void {
    if (this.compiled) return;
    const t0 = performance.now();
    const mod = this.device.createShaderModule({
      code: this.wgslSource,
      label: "aquarius-stacked-capacity-022-wgsl-v2",
    });
    this.psoFusedHighline = this.device.createComputePipeline({
      layout: "auto",
      compute: { module: mod, entryPoint: "stacked_aquarius_fused_highline_main" },
      label: "stacked_aquarius_fused_highline",
    });
    this.psoStage1 = this.device.createComputePipeline({
      layout: "auto",
      compute: { module: mod, entryPoint: "stacked_stage1_fib200_lut3_main" },
      label: "stacked_stage1_fib200_lut3",
    });
    this.psoStage234 = this.device.createComputePipeline({
      layout: "auto",
      compute: { module: mod, entryPoint: "stacked_stage234_aquarius_main" },
      label: "stacked_stage234_aquarius",
    });
    this.psoNativeAlg = this.device.createComputePipeline({
      layout: "auto",
      compute: { module: mod, entryPoint: "stacked_native_algebraic_main" },
      label: "stacked_native_algebraic",
    });
    this.psoNativeBs = this.device.createComputePipeline({
      layout: "auto",
      compute: { module: mod, entryPoint: "stacked_native_bitsliced_main" },
      label: "stacked_native_bitsliced",
    });
    this.compileMs = performance.now() - t0;
    this.compiled = true;
  }

  private async readBufferU32(src: StackedWgBuffer, byteLength: number): Promise<Uint32Array> {
    const stage = this.device.createBuffer({
      size: byteLength,
      usage: WG_USAGE.COPY_DST | WG_USAGE.MAP_READ,
      label: "stacked_readback_stage",
    });
    try {
      const enc = this.device.createCommandEncoder({ label: "stacked_readback_copy" });
      enc.copyBufferToBuffer(src, 0, stage, 0, byteLength);
      this.device.queue.submit([enc.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      await stage.mapAsync(WG_MAP_READ, 0, byteLength);
      const copy = new Uint32Array(stage.getMappedRange(0, byteLength).slice(0));
      stage.unmap();
      return copy;
    } finally {
      stage.destroy();
    }
  }

  async execute(cfg: ResidentStackedCapacityConfig): Promise<ResidentStackedCapacityResult> {
    if (!cfg.confirmGpuCoordinated) {
      throw new Error(
        "Refusing uncoordinated WebGPU stacked-capacity dispatch: set residentGpuConfig.confirmGpuCoordinated=true after supervisor coordinates GPU availability."
      );
    }

    // Validate 64-bit crtSteps fail-closed (no >>> 0 truncation!)
    const crtStepsBig = normalizeCrtStepsBigInt(cfg.crtSteps);
    const audit = auditStackedCompositionEligibility(
      {
        oddStride: cfg.oddStride,
        crtModuli: cfg.crtModuli,
        fibTicks: cfg.fibTicks,
        nElements: cfg.nElements,
      },
      Boolean(cfg.useVessel)
    );
    if (!audit.eligible) {
      throw new Error(audit.reason ?? "Ineligible stacked composition configuration");
    }

    const N = cfg.nElements;
    const expectedPayloadWords = N * STACKED_INPUT_WORDS_PER_ELEMENT;
    if (cfg.payloadWords && cfg.payloadWords.length !== expectedPayloadWords) {
      throw new Error(
        `ABI v2 payloadWords length mismatch: expected ${expectedPayloadWords} u32 words (32 B/element), got ${cfg.payloadWords.length}`
      );
    }

    const executionMode: StackedExecutionMode = cfg.executionMode ?? "fused-common-spine";
    const isLiteral = executionMode === "literal-reversible-network";

    this.ensureCompiled();
    const W = N >>> 5;
    const isProductionSingle = Boolean(cfg.productionSinglePass) || cfg.warmIters === 0;
    const warmIters = isProductionSingle ? 0 : Math.max(1, cfg.warmIters ?? 3);
    const retainGeom = Boolean(cfg.retainGeometry);
    const matSwirl = Boolean(cfg.materializeSwirl1M) && isLiteral;
    const runNative = isProductionSingle ? Boolean(cfg.runNativeCounterparts) : cfg.runNativeCounterparts !== false;
    const midpointPlan = this.planMidpoint(cfg);

    const tAlloc0 = performance.now();
    const descBytes = STACKED_DESC_BYTES;
    const payloadBytes = N * STACKED_INPUT_BYTES_PER_ELEMENT;
    const fibBytes = isLiteral ? N * 4 : 4;
    const pbVringBytes = (24 + N) * 4;
    const m1Bytes = matSwirl ? (1 << 20) * 4 : 4;
    const coordsBytes = retainGeom ? N * 6 * 4 : 24;
    const outBytes = N * STACKED_OUTPUT_BYTES_PER_ELEMENT;
    const auditBytes = 32;

    const bufDesc = this.device.createBuffer({
      size: descBytes,
      usage: WG_USAGE.UNIFORM | WG_USAGE.COPY_DST,
      label: "stacked_desc_v2_144b",
    });
    const bufPayload = this.device.createBuffer({
      size: payloadBytes,
      usage: WG_USAGE.STORAGE | WG_USAGE.COPY_DST,
      label: "stacked_payload_v2_32b",
    });
    const bufFib = this.device.createBuffer({
      size: fibBytes,
      usage: WG_USAGE.STORAGE | WG_USAGE.COPY_SRC,
      label: "stacked_fib_ab",
    });
    const bufPbVring = this.device.createBuffer({
      size: pbVringBytes,
      usage: WG_USAGE.STORAGE | WG_USAGE.COPY_DST,
      label: "stacked_pb_vring",
    });
    const bufM1 = this.device.createBuffer({
      size: m1Bytes,
      usage: WG_USAGE.STORAGE | WG_USAGE.COPY_DST,
      label: "stacked_m1_table",
    });
    const bufCoords = this.device.createBuffer({
      size: coordsBytes,
      usage: WG_USAGE.STORAGE | WG_USAGE.COPY_SRC,
      label: "stacked_coords_obs6",
    });
    const bufOutAq = this.device.createBuffer({
      size: outBytes,
      usage: WG_USAGE.STORAGE | WG_USAGE.COPY_SRC,
      label: "stacked_out_aquarius_20b",
    });
    const bufAudit = this.device.createBuffer({
      size: auditBytes,
      usage: WG_USAGE.STORAGE | WG_USAGE.COPY_DST | WG_USAGE.COPY_SRC,
      label: "stacked_audit",
    });

    const bufOutNatAlg = runNative
      ? this.device.createBuffer({
          size: outBytes,
          usage: WG_USAGE.STORAGE | WG_USAGE.COPY_SRC,
          label: "stacked_out_native_alg_20b",
        })
      : null;
    const bufOutNatBs = runNative
      ? this.device.createBuffer({
          size: outBytes,
          usage: WG_USAGE.STORAGE | WG_USAGE.COPY_SRC,
          label: "stacked_out_native_bs_20b",
        })
      : null;
    const allocMs = performance.now() - tAlloc0;

    try {
      const tH2d0 = performance.now();
      const descU32 = encodeWgslStackedDescUniformU32(cfg);
      const payloadU32 =
        cfg.payloadWords ??
        buildStackedFullPayload(N, cfg.payloadSeed, cfg.crtModuli, Boolean(cfg.useVessel));
      const pbVringU32 = buildPbAndVesselBufferU32(N);
      const zeroAudit = new Uint32Array(8);

      this.device.queue.writeBuffer(bufDesc, 0, descU32);
      this.device.queue.writeBuffer(bufPayload, 0, payloadU32);
      this.device.queue.writeBuffer(bufPbVring, 0, pbVringU32);
      this.device.queue.writeBuffer(bufAudit, 0, zeroAudit);
      if (matSwirl) {
        const m1Table = new Uint32Array(1 << 20);
        for (let q = 0; q < 1 << 20; q++) {
          m1Table[q] = (q + STACKED_SWIRL_PHYS_STRIDE) & STACKED_MASK_20;
        }
        this.device.queue.writeBuffer(bufM1, 0, m1Table);
      } else {
        this.device.queue.writeBuffer(bufM1, 0, new Uint32Array([0]));
      }
      const h2dMs = performance.now() - tH2d0;

      // Exact WebGPU 1.0 `layout: "auto"` compliant bind groups matching static entry-point bindings!
      const bgFused = this.device.createBindGroup({
        layout: this.psoFusedHighline!.getBindGroupLayout(0),
        label: "bg_fused_highline",
        entries: [
          { binding: 0, resource: { buffer: bufDesc } },
          { binding: 1, resource: { buffer: bufPayload } },
          { binding: 3, resource: { buffer: bufPbVring } },
          { binding: 5, resource: { buffer: bufCoords } },
          { binding: 6, resource: { buffer: bufOutAq } },
          { binding: 7, resource: { buffer: bufAudit } },
        ],
      });
      const bgSt1 = isLiteral
        ? this.device.createBindGroup({
            layout: this.psoStage1!.getBindGroupLayout(0),
            label: "bg_stage1",
            entries: [
              { binding: 0, resource: { buffer: bufDesc } },
              { binding: 1, resource: { buffer: bufPayload } },
              { binding: 2, resource: { buffer: bufFib } },
            ],
          })
        : null;
      const bgSt234 = isLiteral
        ? this.device.createBindGroup({
            layout: this.psoStage234!.getBindGroupLayout(0),
            label: "bg_stage234",
            entries: [
              { binding: 0, resource: { buffer: bufDesc } },
              { binding: 1, resource: { buffer: bufPayload } },
              { binding: 2, resource: { buffer: bufFib } },
              { binding: 3, resource: { buffer: bufPbVring } },
              { binding: 4, resource: { buffer: bufM1 } },
              { binding: 5, resource: { buffer: bufCoords } },
              { binding: 6, resource: { buffer: bufOutAq } },
              { binding: 7, resource: { buffer: bufAudit } },
            ],
          })
        : null;

      const wgW = Math.ceil(W / 256);
      const wgN = Math.ceil(N / 256);

      const dispatchAquariusOnce = async (): Promise<number> => {
        this.device.queue.writeBuffer(bufAudit, 0, zeroAudit);
        const t0 = performance.now();
        const enc = this.device.createCommandEncoder({ label: "aquarius_stacked_resident_cmd" });
        if (isLiteral) {
          const p1 = enc.beginComputePass();
          p1.setPipeline(this.psoStage1!);
          p1.setBindGroup(0, bgSt1!);
          p1.dispatchWorkgroups(wgW, 1, 1);
          p1.end();

          const p2 = enc.beginComputePass();
          p2.setPipeline(this.psoStage234!);
          p2.setBindGroup(0, bgSt234!);
          p2.dispatchWorkgroups(wgN, 1, 1);
          p2.end();
        } else {
          const pf = enc.beginComputePass();
          pf.setPipeline(this.psoFusedHighline!);
          pf.setBindGroup(0, bgFused);
          pf.dispatchWorkgroups(wgN, 1, 1);
          pf.end();
        }
        this.device.queue.submit([enc.finish()]);
        await this.device.queue.onSubmittedWorkDone();
        return performance.now() - t0;
      };

      const aqColdMs = await dispatchAquariusOnce();
      const aqWarmSamples: number[] = [];
      for (let it = 0; it < warmIters; it++) {
        aqWarmSamples.push(await dispatchAquariusOnce());
      }
      const aqWarmMean =
        aqWarmSamples.length > 0
          ? aqWarmSamples.reduce((a, b) => a + b, 0) / aqWarmSamples.length
          : aqColdMs;
      const aqWarmMed = aqWarmSamples.length > 0 ? median(aqWarmSamples) : aqColdMs;

      const tD2h0 = performance.now();
      const aqOutU32 = await this.readBufferU32(bufOutAq, outBytes);
      const auditU32 = await this.readBufferU32(bufAudit, auditBytes);
      const aqD2hMs = performance.now() - tD2h0;

      const tVer0 = performance.now();
      const aqDigest = computeStackedOutputDigest64(aqOutU32, N);
      const oracleCheck = verifyStackedOutputsAgainstIndependentOracle(cfg, payloadU32, aqOutU32);
      const aqVerifyMs = performance.now() - tVer0;

      const aquariusResidentBytes =
        descBytes +
        payloadBytes +
        fibBytes +
        pbVringBytes +
        m1Bytes +
        coordsBytes +
        outBytes +
        auditBytes;

      const aqTimings: StackedChargedTimingsMs = {
        shaderCompileMs: round3(this.compileMs),
        bufferAllocMs: round3(allocMs),
        hostToDeviceMs: round3(h2dMs),
        coldGpuDispatchMs: round3(aqColdMs),
        warmGpuMeanMs: round3(aqWarmMean),
        warmGpuMedianMs: round3(aqWarmMed),
        deviceToHostMs: round3(aqD2hMs),
        verifyMs: round3(aqVerifyMs),
        coldTotalChargedMs: round3(
          this.compileMs + allocMs + h2dMs + aqColdMs + aqD2hMs + aqVerifyMs
        ),
      };

      const runNativeBaseline = async (
        impl: StackedNativeCounterpartMetrics["implementation"],
        pso: { getBindGroupLayout(i: number): unknown },
        outBuf: StackedWgBuffer,
        workgroups: number
      ): Promise<StackedNativeCounterpartMetrics> => {
        const bg = this.device.createBindGroup({
          layout: pso.getBindGroupLayout(0),
          label: `bg_${impl}`,
          entries: [
            { binding: 0, resource: { buffer: bufDesc } },
            { binding: 1, resource: { buffer: bufPayload } },
            { binding: 6, resource: { buffer: outBuf } },
            { binding: 7, resource: { buffer: bufAudit } },
          ],
        });
        const dispatchOnce = async (): Promise<number> => {
          const t0 = performance.now();
          const enc = this.device.createCommandEncoder({ label: `cmd_${impl}` });
          const pass = enc.beginComputePass();
          pass.setPipeline(pso);
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(workgroups, 1, 1);
          pass.end();
          this.device.queue.submit([enc.finish()]);
          await this.device.queue.onSubmittedWorkDone();
          return performance.now() - t0;
        };
        const coldMs = await dispatchOnce();
        const warm: number[] = [];
        for (let it = 0; it < warmIters; it++) warm.push(await dispatchOnce());
        const warmMean = warm.reduce((a, b) => a + b, 0) / warm.length;
        const warmMed = median(warm);
        const td0 = performance.now();
        const natOut = await this.readBufferU32(outBuf, outBytes);
        const d2hMs = performance.now() - td0;
        const tv0 = performance.now();
        let mismatches = 0;
        const totalOutWords = N * STACKED_OUTPUT_WORDS_PER_ELEMENT;
        for (let i = 0; i < totalOutWords; i++) {
          if (natOut[i] !== aqOutU32[i]) {
            mismatches++;
          }
        }
        const digest = computeStackedOutputDigest64(natOut, N);
        const verMs = performance.now() - tv0;
        const coldTotal = this.compileMs + allocMs + h2dMs + coldMs + d2hMs + verMs;
        const natResident = descBytes + payloadBytes + outBytes + auditBytes;
        return {
          implementation: impl,
          exactOutputContractMatched: mismatches === 0 && digest === aqDigest,
          mismatchesVsAquarius: mismatches,
          outputDigest64: digest,
          timings: {
            shaderCompileMs: round3(this.compileMs),
            bufferAllocMs: round3(allocMs),
            hostToDeviceMs: round3(h2dMs),
            coldGpuDispatchMs: round3(coldMs),
            warmGpuMeanMs: round3(warmMean),
            warmGpuMedianMs: round3(warmMed),
            deviceToHostMs: round3(d2hMs),
            verifyMs: round3(verMs),
            coldTotalChargedMs: round3(coldTotal),
          },
          residentGpuBytes: natResident,
          bytesPerElement: Number((natResident / N).toFixed(2)),
          warmWallRatioVsAquarius: aqWarmMed > 0 ? round3(warmMed / aqWarmMed) : null,
          coldWallRatioVsAquarius:
            aqTimings.coldTotalChargedMs > 0
              ? round3(coldTotal / aqTimings.coldTotalChargedMs)
              : null,
        };
      };

      const nativeAlgebraic =
        runNative && bufOutNatAlg
          ? await runNativeBaseline(
              "native-gpu-algebraic-fib-mat2-mod256",
              this.psoNativeAlg!,
              bufOutNatAlg,
              wgN
            )
          : null;
      const nativeBitsliced =
        runNative && bufOutNatBs
          ? await runNativeBaseline(
              "native-gpu-bitsliced-ripple-adder",
              this.psoNativeBs!,
              bufOutNatBs,
              wgW
            )
          : null;

      const discErr = auditU32[0] >>> 0;
      const m1Err = auditU32[1] >>> 0;
      const crtErr = auditU32[2] >>> 0;
      const benErr = auditU32[3] >>> 0;
      const a10Err = auditU32[4] >>> 0;

      const allPassed =
        oracleCheck.errors === 0 &&
        discErr === 0 &&
        m1Err === 0 &&
        crtErr === 0 &&
        benErr === 0 &&
        a10Err === 0 &&
        (!nativeAlgebraic || nativeAlgebraic.exactOutputContractMatched) &&
        (!nativeBitsliced || nativeBitsliced.exactOutputContractMatched);

      return {
        schema: STACKED_CAPACITY_ABI_SCHEMA,
        abiVersion: STACKED_ABI_VERSION,
        descriptorBytes: STACKED_DESC_BYTES,
        inputBytesPerElement: STACKED_INPUT_BYTES_PER_ELEMENT,
        outputBytesPerElement: STACKED_OUTPUT_BYTES_PER_ELEMENT,
        independentPhaseChannels: STACKED_PHASE_CHANNELS,
        executionMode,
        guestExecutionSource: "host-encoded-descriptor",
        backend: "webgpu-resident-gpu",
        deviceName: this.deviceName,
        gpuExecuted: true,
        allPassed,
        unrelatedRatiosMultiplied: false,
        researchTargetNote:
          "10^14 remains a research target, not a measured hardware speedup ratio",
        energyJoules: null,
        eligibility: audit,
        appliedCommutationFamilies: audit.appliedEligibleFamilies,
        nElements: N,
        oddStride: cfg.oddStride,
        fibTicks: cfg.fibTicks,
        crtModuli: cfg.crtModuli,
        crtSteps: crtStepsBig.toString(),
        retainGeometry: retainGeom,
        materializeSwirl1M: matSwirl,
        useVessel: Boolean(cfg.useVessel),
        singleCommandSubmissionZeroHostRoundtrips: true,
        rv32Stage0: {
          executedOnDevice: false,
          guestExecutionSource: "host-encoded-descriptor",
          paramWords: 0,
          instructions: 0,
          cycles: 0,
          x10Stride: null,
          x11SentinelHex: null,
          uartOutput: "",
          sysconHex: null,
          upperRamGrowth16To32MiBOk: null,
        },
        aquariusTimings: aqTimings,
        aquariusResidentGpuBytes: aquariusResidentBytes,
        aquariusBytesPerElement: Number((aquariusResidentBytes / N).toFixed(2)),
        parity: {
          outputDigest64: aqDigest,
          independentFullStateErrors: oracleCheck.errors,
          discRoundtripErrors: discErr,
          m1InverseErrors: m1Err,
          crtInverseErrors: crtErr,
          bennettUncomputeErrors: benErr,
          a10AuditErrors: a10Err,
          discardedBits: 0,
          retainedAncillaBits: 0,
        },
        nativeAlgebraic,
        nativeBitsliced,
        midpointPlan,
        outputWords: aqOutU32,
        separateStructuralAndDepthCounts: {
          discStateAlphabetBitsPerParticle: audit.discStateAlphabetBitsPerParticle,
          independentPhaseChannels: STACKED_PHASE_CHANNELS,
          m1LogicalTransitionsPerSweep: cfg.oddStride,
          crtComposedSteps: crtStepsBig.toString(),
          fib200Lut3OpsPerWordTick: 16,
          fib200RawNandsPerTick: 464,
          rv32BarriersPerCycleContracted: 33,
          rv32BarriersPerCycleRaw: 503,
          logicalDepthIsNotHardwareSpeedup: true,
        },
      };
    } finally {
      bufDesc.destroy();
      bufPayload.destroy();
      bufFib.destroy();
      bufPbVring.destroy();
      bufM1.destroy();
      bufCoords.destroy();
      bufOutAq.destroy();
      bufAudit.destroy();
      bufOutNatAlg?.destroy();
      bufOutNatBs?.destroy();
    }
  }
}
