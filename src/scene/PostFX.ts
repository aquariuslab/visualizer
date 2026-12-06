import * as THREE from 'three';
import { PostProcessing, UniformNode, WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  clamp,
  dot,
  float,
  fract,
  length,
  max,
  min,
  mix,
  pass,
  renderOutput,
  screenUV,
  sin,
  smoothstep,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { dof } from 'three/addons/tsl/display/DepthOfFieldNode.js';
import { TIER_CONFIGS, type QualityTier } from '../state/store';

export interface PostFXController {
  postProcessing: PostProcessing | null;
  uTime: UniformNode<'float', number>;
  uFocusDistance: UniformNode<'float', number>;
  uBokehScale: UniformNode<'float', number>;
  render: () => void;
  dispose: () => void;
}

/**
 * Tiered Three.js r187 WebGPU/WebGL2 TSL PostProcessing pipeline:
 * - High: gentle DOF + selective nearly-neutral bloom (preserves white-gold core, cobalt strands & silver twins) + fine film grain + subtle vignette.
 * - Medium: selective lightweight bloom + fine film grain + subtle vignette.
 * - Low: direct renderer output.
 */
export function createPostFX(
  renderer: WebGPURenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
  tier: QualityTier
): PostFXController {
  const cfg = TIER_CONFIGS[tier];
  const uTime = uniform(0.0);
  const uFocusDistance = uniform(10.6);
  const uBokehScale = uniform(0.18);

  if (!cfg.bloom && !cfg.grainVignette && !cfg.dof) {
    return {
      postProcessing: null,
      uTime,
      uFocusDistance,
      uBokehScale,
      render: () => renderer.render(scene, camera),
      dispose: () => {},
    };
  }

  const postProcessing = new PostProcessing(renderer);
  const scenePass = pass(scene, camera);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const rawColor: any = scenePass.getTextureNode('output');

  // Clamp HDR range safely so additive overlaps can never produce NaN/Inf bloom blowouts
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let colorNode: any = min(max(rawColor, vec4(0.0, 0.0, 0.0, 0.0)), vec4(6.0, 6.0, 6.0, 1.0));

  if (cfg.dof) {
    const viewZ = scenePass.getViewZNode();
    colorNode = dof(colorNode, viewZ, uFocusDistance, float(0.0095), uBokehScale);
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let composited: any = colorNode;
  if (cfg.bloom) {
    // Crisp, selective UE5-grade optical bloom: tight halo around incandescent white-gold core rings
    // and curved glass softbox catchlights while preserving pure #000000 obsidian and deep cobalt saturation.
    const bloomPass = bloom(colorNode, tier === 'high' ? 0.14 : 0.095, 0.18, 0.92);
    const gradedBloom = vec4(
      bloomPass.r,
      bloomPass.g.mul(0.92),
      bloomPass.b.mul(0.84),
      bloomPass.a
    );
    composited = colorNode.add(gradedBloom);
  }

  const graded = renderOutput(composited);

  if (cfg.grainVignette) {
    const finalNode = Fn(() => {
      const base = graded;
      const uv = screenUV;
      const dist = length(uv.sub(vec2(0.5, 0.5)));
      const vig = float(1.0).sub(smoothstep(float(0.42), float(0.94), dist).mul(0.20));

      const seed = dot(
        uv.mul(vec2(1298.98, 782.23)).add(fract(uTime.mul(17.3)).mul(47.1)),
        vec2(12.9898, 78.233)
      );
      const grain = fract(sin(seed).mul(43758.5453)).sub(0.5).mul(0.011);

      const rgb = clamp(
        mix(base.rgb, base.rgb.mul(vig), float(1.0)).add(vec3(grain, grain, grain)),
        vec3(0.0),
        vec3(1.0)
      );
      return vec4(rgb, base.a);
    })();
    postProcessing.outputNode = finalNode;
  } else {
    postProcessing.outputNode = graded;
  }

  return {
    postProcessing,
    uTime,
    uFocusDistance,
    uBokehScale,
    render: () => postProcessing.render(),
    dispose: () => postProcessing.dispose(),
  };
}
