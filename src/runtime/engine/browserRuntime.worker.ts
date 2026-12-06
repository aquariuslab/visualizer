/**
 * Dedicated Browser Web Worker host for `browserRuntimeAdapter.ts` (`aquarius.runtime.v1`).
 *
 * Wave 007 WebGPU Async Lifecycle Upgrade:
 *   - Awaits all async WebGPU GPU-private driver methods (`allocate`, `loadKernel`, `resetCold`,
 *     `advance`, `readUart`, `writeUart`, `readMemory`, `writeMemory`, `growMemory`, `snapshot`,
 *     `computeStateSha256`, `exportAuthoritativeCoreParticles`, `submit`, `dispose`).
 *   - Keeps the worker message queue responsive during chunked async GPU advances so `cancel`
 *     cancels in-flight GPU batches immediately.
 *   - Manages multiple independent RV32 engine instances (`engineId`, default `'primary'`) for
 *     elastic multi-engine workloads alongside single-machine cold boot & R08 core particle export.
 */

import {
  browserRuntime,
  createFetchAssetLoader,
  loadRuntimeFixturesViaLoader,
  type BrowserAquariusEngineInstance,
  type PreloadedRuntimeAssets,
  type RuntimeBudget,
  type RuntimeWorkloadRequest,
} from './browserRuntimeAdapter.ts';

export type WorkerCommand =
  | {
      id: number;
      type: 'bootCold';
      engineId?: string;
      baseUrl?: string;
      backend?: 'auto' | 'webgpu' | 'cpu-particle' | 'cpu-reference';
      allowSoftwareWebGpu?: boolean;
      allowFallback?: boolean;
      codecFamily?: 'pass_h' | 'pass_d';
      scheduleMode?: 'auto' | 'a0-lut5' | 'a0-lut3' | 'levelized-nand';
      webgpuWorkgroupSize?: 32 | 64 | 128 | 256;
      guestRamBytes?: number;
      maxGuestRamBytes?: number;
      erasureMode?: 'discard-labeled' | 'reversible-log';
      warmupInstructions?: number;
      webgpuPoolPages?: number;
      operatingPoint?: 'midpoint-elastic' | 'lowline';
      progressivePrewarm?: boolean;
      preloadedAssets?: PreloadedRuntimeAssets;
    }
  | { id: number; type: 'advance'; engineId?: string; budget: RuntimeBudget; includeStateSha256?: boolean }
  | { id: number; type: 'submit'; engineId?: string; workload: RuntimeWorkloadRequest }
  | { id: number; type: 'setOperatingPoint'; engineId?: string; operatingPoint: 'midpoint-elastic' | 'lowline' }
  | { id: number; type: 'setThermalState'; engineId?: string; thermalState: 'nominal' | 'fair' | 'serious' | 'critical' }
  | { id: number; type: 'writeUart'; engineId?: string; text: string }
  | { id: number; type: 'readUart'; engineId?: string }
  | { id: number; type: 'readMemory'; engineId?: string; physAddr: number; length: number }
  | { id: number; type: 'writeMemory'; engineId?: string; physAddr: number; data: Uint8Array }
  | { id: number; type: 'growMemory'; engineId?: string; newGuestBytes: number }
  | { id: number; type: 'cancel'; engineId?: string }
  | { id: number; type: 'observe'; engineId?: string; includeStateSha256?: boolean }
  | { id: number; type: 'computeStateSha256'; engineId?: string }
  | { id: number; type: 'exportCoreParticles'; engineId?: string }
  | { id: number; type: 'listEngines' }
  | { id: number; type: 'dispose'; engineId?: string };

let cachedAssets: PreloadedRuntimeAssets | null = null;
const engines = new Map<string, BrowserAquariusEngineInstance>();

function resolveEngineId(msg: { engineId?: string }): string {
  return msg.engineId ?? 'primary';
}

function requireEngine(engineId: string): BrowserAquariusEngineInstance {
  const inst = engines.get(engineId);
  if (!inst) {
    throw new Error(`Runtime engine '${engineId}' is not booted`);
  }
  return inst;
}

async function serializeObservation(
  inst: BrowserAquariusEngineInstance,
  opts?: { includeStateSha256?: boolean }
) {
  const includeSha = opts?.includeStateSha256 !== false;
  const stateSha256 = includeSha
    ? await inst.computeStateSha256()
    : (inst.getStateSha256Status?.().sha256 ?? null);
  const obs = inst.observe();
  const snap = await inst.snapshot();
  const shaStatus = obs.stateSha256Status ?? inst.getStateSha256Status?.();
  return {
    ...obs,
    counts: {
      ...obs.counts,
      ramLogicalJunctions: obs.counts.ramLogicalJunctions.toString(),
      totalLogicalJunctions: obs.counts.totalLogicalJunctions.toString(),
      instructions: obs.counts.instructions.toString(),
      cycles: obs.counts.cycles.toString(),
      coreStructuralEvals: obs.counts.coreStructuralEvals.toString(),
      coreRelaxEvals: obs.counts.coreRelaxEvals.toString(),
      ramJunctionEvals: obs.counts.ramJunctionEvals.toString(),
      particleEncodeOps: obs.counts.particleEncodeOps.toString(),
      particleDecodeOps: obs.counts.particleDecodeOps.toString(),
      particleRoundtripOps: obs.counts.particleRoundtripOps.toString(),
      totalParticleOps: obs.counts.totalParticleOps.toString(),
      coreDiscardedBits: obs.counts.coreDiscardedBits.toString(),
    },
    memory: {
      ...obs.memory,
      logicalRamJunctions: obs.memory.logicalRamJunctions.toString(),
      evalsPerWordRead: obs.memory.evalsPerWordRead.toString(),
      retainedAncillaBits: obs.memory.retainedAncillaBits.toString(),
      discardedBits: obs.memory.discardedBits.toString(),
    },
    stateSha256Status: shaStatus
      ? {
          sha256: shaStatus.sha256,
          isFresh: shaStatus.isFresh,
          computedAtInstructions:
            shaStatus.computedAtInstructions !== null
              ? shaStatus.computedAtInstructions.toString()
              : null,
          currentInstructions: shaStatus.currentInstructions.toString(),
          mutationEpoch: shaStatus.mutationEpoch,
          computedAtEpoch: shaStatus.computedAtEpoch,
        }
      : undefined,
    pc: snap.pc >>> 0,
    x10: snap.x[10] >>> 0,
    stateSha256,
  };
}

export async function handleWorkerCommand(msg: WorkerCommand): Promise<Record<string, unknown>> {
  switch (msg.type) {
    case 'bootCold': {
      const engineId = resolveEngineId(msg);
      if (msg.preloadedAssets) {
        cachedAssets = msg.preloadedAssets;
      } else if (!cachedAssets) {
        const loader = createFetchAssetLoader(msg.baseUrl ?? '/runtime/fixtures');
        cachedAssets = await loadRuntimeFixturesViaLoader(loader, {
          verifyIrHashes: true,
          includeBootAssets: true,
        });
      }
      const existing = engines.get(engineId);
      if (existing) {
        await existing.dispose();
        engines.delete(engineId);
      }

      const targetRam = msg.guestRamBytes ?? 16 * 1024 * 1024;
      const inst = await browserRuntime.create(
        {
          backend: msg.backend ?? 'auto',
          allowSoftwareWebGpu: msg.allowSoftwareWebGpu,
          codecFamily: msg.codecFamily ?? 'pass_h',
          scheduleMode: msg.scheduleMode ?? 'auto',
          webgpuWorkgroupSize: msg.webgpuWorkgroupSize,
          mode: 'coordinate',
          preloadedAssets: cachedAssets,
          webgpuPoolPages: msg.webgpuPoolPages,
        },
        {
          defaultGuestRamBytes: targetRam,
          maxGuestRamBytes: msg.maxGuestRamBytes ?? 1024 * 1024 * 1024,
          erasureMode: msg.erasureMode ?? 'discard-labeled',
          allowFallback: msg.allowFallback ?? true,
          allowLabeledRestore: false,
          operatingPoint: msg.operatingPoint ?? 'midpoint-elastic',
          progressivePrewarm: msg.progressivePrewarm ?? true,
        }
      );
      engines.set(engineId, inst);

      await inst.allocate({ isa: 'rv32ima', independentEngines: 1 }, targetRam);
      if (cachedAssets.bootImage && cachedAssets.bootDtb) {
        await inst.loadKernel(cachedAssets.bootImage, cachedAssets.bootDtb, cachedAssets.fetchMs);
      }
      await inst.resetCold();
      if (msg.warmupInstructions && msg.warmupInstructions > 0) {
        await inst.advance({ maxInstructions: msg.warmupInstructions });
      }
      return { ok: true, engineId, observation: await serializeObservation(inst) };
    }

    case 'advance': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      const res = await inst.advance(msg.budget);
      return {
        ok: true,
        engineId,
        result: {
          ...res,
          uartText: res.uartTxBytes.length > 0 ? new TextDecoder().decode(res.uartTxBytes) : '',
        },
        observation: await serializeObservation(inst, {
          includeStateSha256: msg.includeStateSha256,
        }),
      };
    }

    case 'submit': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      const result = await inst.submit(msg.workload);
      return {
        ok: true,
        engineId,
        result,
        observation: await serializeObservation(inst),
      };
    }

    case 'setOperatingPoint': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      const telemetry = await inst.setOperatingPoint?.(msg.operatingPoint);
      return {
        ok: true,
        engineId,
        capacityTelemetry: telemetry ?? inst.getCapacityTelemetry?.() ?? null,
        observation: await serializeObservation(inst, { includeStateSha256: false }),
      };
    }

    case 'setThermalState': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      const telemetry = await inst.setThermalState?.(msg.thermalState);
      return {
        ok: true,
        engineId,
        capacityTelemetry: telemetry ?? inst.getCapacityTelemetry?.() ?? null,
        observation: await serializeObservation(inst, { includeStateSha256: false }),
      };
    }

    case 'writeUart': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      await inst.writeUart(msg.text);
      return { ok: true, engineId };
    }

    case 'readUart': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      const bytes = await inst.readUart();
      return {
        ok: true,
        engineId,
        text: bytes.length > 0 ? new TextDecoder().decode(bytes) : '',
      };
    }

    case 'readMemory': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      return {
        ok: true,
        engineId,
        data: await inst.readMemory(msg.physAddr, msg.length),
      };
    }

    case 'writeMemory': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      await inst.writeMemory(msg.physAddr, msg.data);
      return { ok: true, engineId };
    }

    case 'growMemory': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      const res = await inst.growMemory(msg.newGuestBytes);
      return {
        ok: true,
        engineId,
        result: res,
        observation: await serializeObservation(inst),
      };
    }

    case 'cancel': {
      if (msg.engineId) {
        engines.get(msg.engineId)?.cancel();
      } else {
        for (const inst of engines.values()) inst.cancel();
      }
      return { ok: true };
    }

    case 'observe': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      return {
        ok: true,
        engineId,
        observation: await serializeObservation(inst, {
          includeStateSha256: msg.includeStateSha256,
        }),
      };
    }

    case 'computeStateSha256': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      const stateSha256 = await inst.computeStateSha256();
      const shaStatus = inst.getStateSha256Status?.();
      return {
        ok: true,
        engineId,
        stateSha256,
        stateSha256Status: shaStatus
          ? {
              sha256: shaStatus.sha256,
              isFresh: shaStatus.isFresh,
              computedAtInstructions:
                shaStatus.computedAtInstructions !== null
                  ? shaStatus.computedAtInstructions.toString()
                  : null,
              currentInstructions: shaStatus.currentInstructions.toString(),
              mutationEpoch: shaStatus.mutationEpoch,
              computedAtEpoch: shaStatus.computedAtEpoch,
            }
          : undefined,
      };
    }

    case 'exportCoreParticles': {
      const engineId = resolveEngineId(msg);
      const inst = requireEngine(engineId);
      const exp = await inst.exportAuthoritativeCoreParticles();
      return {
        ok: true,
        engineId,
        export: {
          codecFamily: exp.codecFamily,
          actualMode: exp.actualMode,
          computeBackend: exp.computeBackend,
          isGpuCompute: exp.isGpuCompute,
          floatsPerWord: exp.floatsPerWord,
          wordCount: exp.wordCount,
          coreWords32: exp.coreWords32,
          coreCoords: exp.coreCoords,
          coreWordSteps: exp.coreWordSteps,
          instructions: exp.instructions.toString(),
          cycles: exp.cycles.toString(),
          pc: exp.pc,
          x10: exp.x10,
          stateMutationSeq: exp.stateMutationSeq,
        },
      };
    }

    case 'listEngines': {
      const list = Array.from(engines.entries()).map(([engineId, inst]) => {
        const obs = inst.observe();
        return {
          engineId,
          backend: obs.backend,
          isGpuCompute: obs.isGpuCompute,
          bufferOwnership: obs.bufferOwnership,
          guestRamBytes: obs.memory.requestedGuestBytes,
          instructions: obs.counts.instructions.toString(),
        };
      });
      return { ok: true, engines: list };
    }

    case 'dispose': {
      if (msg.engineId) {
        const inst = engines.get(msg.engineId);
        if (inst) {
          await inst.dispose();
          engines.delete(msg.engineId);
        }
      } else {
        for (const inst of engines.values()) {
          await inst.dispose();
        }
        engines.clear();
      }
      return { ok: true };
    }
  }
}

// Attach standard Web Worker listener when running inside a DedicatedWorkerGlobalScope
const workerScope =
  typeof self !== 'undefined'
    ? (self as unknown as {
        onmessage?: ((ev: MessageEvent<WorkerCommand>) => void) | null;
        postMessage?: (msg: unknown) => void;
      })
    : null;

if (workerScope && typeof workerScope.postMessage === 'function' && typeof window === 'undefined') {
  workerScope.onmessage = (ev: MessageEvent<WorkerCommand>) => {
    const cmd = ev.data;
    // Handle cancel synchronously without waiting for an in-flight async GPU command
    if (cmd.type === 'cancel') {
      if (cmd.engineId) {
        engines.get(cmd.engineId)?.cancel();
      } else {
        for (const inst of engines.values()) inst.cancel();
      }
      workerScope.postMessage!({ id: cmd.id, ok: true });
      return;
    }
    void handleWorkerCommand(cmd).then(
      (reply) => {
        workerScope.postMessage!({ id: cmd.id, ...reply });
      },
      (err) => {
        workerScope.postMessage!({
          id: cmd.id,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    );
  };
}
