import * as THREE from 'three';
import { PostProcessing, WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  clamp,
  dot,
  float,
  floor,
  fract,
  length,
  max,
  min,
  pass,
  renderOutput,
  screenSize,
  screenUV,
  sin,
  smoothstep,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { TIER_CONFIGS, type QualityTier } from '../state/store';

export interface CadPostFXController {
  postProcessing: PostProcessing | null;
  /** Grain phase comes from executed state only, so a paused machine renders identical frames. */
  setGrainPhase(phase: number): void;
  render(): void;
  dispose(): void;
}

/** #040608 obsidian void in display space. */
const VOID_RGB: [number, number, number] = [4 / 255, 6 / 255, 8 / 255];

/**
 * Chiaroscuro CAD stage post pipeline:
 * scene-linear HDR -> selective optical bloom (luminance > 0.85) -> AgX filmic tone mapping ->
 * edge vignette + executed-state film grain -> lift black onto the #040608 void.
 */
export function createCadPostFX(
  renderer: WebGPURenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
  tier: QualityTier
): CadPostFXController {
  const cfg = TIER_CONFIGS[tier];
  const uGrainPhase = uniform(0.0);

  if (!cfg.bloom && !cfg.grainVignette) {
    return {
      postProcessing: null,
      setGrainPhase: () => {},
      render: () => renderer.render(scene, camera),
      dispose: () => {},
    };
  }

  const postProcessing = new PostProcessing(renderer);
  postProcessing.outputColorTransform = false;

  const scenePass = pass(scene, camera);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const raw: any = scenePass.getTextureNode('output');
  // NaN-safe HDR clamp so additive overlaps never blow out the bloom chain
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const hdr: any = vec4(min(max(raw.rgb, vec3(0.0)), vec3(8.0)), float(1.0));

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let composited: any = hdr;
  if (cfg.bloom) {
    const glow = bloom(hdr, tier === 'high' ? 0.46 : 0.36, 0.24, 0.85);
    composited = hdr.add(glow);
  }

  const graded = renderOutput(composited, THREE.AgXToneMapping, THREE.SRGBColorSpace);

  postProcessing.outputNode = Fn(() => {
    const uv = screenUV;
    const aspect = screenSize.x.div(screenSize.y);
    const centred = uv.sub(0.5).mul(vec2(aspect, 1.0));
    const d = length(centred).div(length(vec2(aspect, 1.0).mul(0.5)));
    const vig = float(1.0).sub(smoothstep(0.38, 0.98, d).mul(cfg.grainVignette ? 0.26 : 0.0));

    const px = floor(uv.mul(screenSize)).add(vec2(uGrainPhase.mul(17.31), uGrainPhase.mul(31.73)));
    const hash = fract(sin(dot(px, vec2(12.9898, 78.233))).mul(43758.5453));
    // Multiplicative grain (k4 review): +/-0.55% around the signal, so pure black stays exactly on the void
    const grain = hash.sub(0.5).mul(cfg.grainVignette ? 0.011 : 0.0);

    const rgb = graded.rgb.mul(vig).mul(float(1.0).add(grain));
    const voidC = vec3(VOID_RGB[0], VOID_RGB[1], VOID_RGB[2]);
    const lifted = voidC.add(vec3(1.0).sub(voidC).mul(rgb));
    return vec4(clamp(lifted, vec3(0.0), vec3(1.0)), float(1.0));
  })();

  return {
    postProcessing,
    setGrainPhase: (phase: number) => {
      uGrainPhase.value = phase % 4096;
    },
    render: () => postProcessing.render(),
    dispose: () => postProcessing.dispose(),
  };
}
