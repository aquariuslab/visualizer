export type CadGateView = 'overview' | 'G1' | 'G2' | 'G3' | 'G4';

export type CadHardwareKind = 'benchtop' | 'sapphire';

export type SapphireStageKind = 'stage1' | 'stage2';

export type CadLayerIndex = -4 | -3 | -2 | -1 | 0 | 1 | 2 | 3;

export type CadMaterialPreset =
  | 'pmma'
  | 'stainless'
  | 'anodized'
  | 'copper'
  | 'brass'
  | 'viton'
  | 'ferrite'
  | 'sapphire'
  | 'quartz'
  | 'rubber'
  | 'fluidActive'
  | 'fluidNull'
  | 'coreFilament'
  | 'channelWave';

export interface CadPartNode {
  id: string;
  /** Internal engineering name only — never rendered as visible UI slop labels. */
  internalName: string;
  parentId: string | null;
  /** 8-layer mechanical explode tier (-4 baseplate .. 0 fluid core .. +3 M4 bolts & encoder). */
  layer: CadLayerIndex;
  explodeAxis: [number, number, number];
  explodeDistance: number;
  materialPreset: CadMaterialPreset;
  gates?: CadGateView[];
}

export interface BenchLedgerRow {
  gateId: string;
  testName: string;
  physicalMetric: string;
  targetThreshold: number;
  measuredValue: number;
  nullControlValue: number;
  deltaActiveVsNull: number;
  status: string;
  digestRef: string;
  notes: string;
}

export interface BenchLedgerSnapshot {
  gates: BenchLedgerRow[];
  bom: BenchLedgerRow[];
  pendingCount: number;
  passedCount: number;
  failedCount: number;
}

export interface CadAssemblyData {
  root: import('three').Group;
  parts: Map<string, { node: CadPartNode; object: import('three').Object3D; basePos: import('three').Vector3 }>;
  /** Per-frame update hook for live cavity flow, A9 channel travelling wave, guide axes, and gate highlights. */
  updateGateVisuals?: (
    gate: CadGateView,
    timeSec: number,
    ledger: BenchLedgerSnapshot,
    cameraPos: import('three').Vector3,
    explodeAmount?: number
  ) => void;
  dispose: () => void;
}
