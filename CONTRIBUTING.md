# Contributing to `aquariuslab/visualizer`

Thank you for helping elevate [`visualizer.aquariuslab.org`](https://visualizer.aquariuslab.org).

## Design Direction

The live visualizer is actively being refined from its working prototype into an optical instrument with real craft:

- **Generous negative space and pure-black OLED discipline:** Avoid cluttered overlays, boxed dashboard grids, and excessive labels. Let the optical vessel and circulating particles dominate the viewport.
- **Edge-to-edge mobile layout:** Keep `viewport-fit=cover` intact so the scene bleeds cleanly behind mobile status and browser chrome with zero horizontal overflow.
- **Physical honesty:** Keep rendered phase, spectral palette, and telemetry coupled to the real math and particle kernels in `src/math/` and `src/cad/`, never decorative placeholder animations divorced from state.
- **Zero fluff:** Keep UI labels terse, technical, and grounded in measured quantities.

## Local Workflow

```sh
npm install
npm run dev      # live reload at localhost
npm test         # 93 Vitest unit & contract checks
npm run build    # TypeScript check + Vite production bundle
```

## Pull Request Checklist

1. Run `npm test` and `npm run build` locally with zero errors.
2. For visual or layout changes, include before/after screenshots (desktop `1440×900` and mobile `390×844`) in your PR description.
3. Keep PRs focused on a clear improvement (optics/materials, lighting/post-FX, UI restraint, mobile viewport, WebGPU/WebGL performance, or runtime fidelity).
