# aquarius♒︎lab visualizer

Open-source live 3D visualizer serving [`visualizer.aquariuslab.org`](https://visualizer.aquariuslab.org).

Anyone can run the exact site locally, inspect the 3D optical/CAD vessel scenes (`Prototype 1.5.0` monocrystalline sapphire and benchtop `240 × 80 mm` PMMA $D_{12}$ ring), run native `Pass H` / `softerspace` circulation (`draft-lmtlssss-softspace-02`, Submission `173840`, `Theorem A18(c)` quotient spine) as the primary interactive mode alongside selectable `Linux 6.5.12 RV32IMA` and `AQ-8R` targets, and open pull requests to elevate visual craft, shader optics, negative-space restraint, mobile layout, or runtime performance.

## Run Locally (Exact Live Site)

Node.js 20+ required:

```sh
git clone https://github.com/aquariuslab/visualizer && cd visualizer
npm install
npm run dev
```

Open the local Vite URL printed in your terminal. To run the full test suite and production build:

```sh
npm test
npm run build
```

To preview the production Cloudflare Workers static bundle locally:

```sh
npm run preview
```

## Repository Layout

- **`src/cad/`** — 3D vessel optics, materials, lighting stage, post-processing, and physical solver (`CadViewer.tsx`, `CadStage.tsx`, `CadMaterials.ts`, `CadPostFX.ts`, `SapphireShadowCore.ts`, `StandinChipset.ts`, `LivePhysicalSolver.ts`, `PrototypeLiveMachine.ts`, `SapphireRuntimeBridge.ts`, `physicsPalette.ts`)
- **`src/scene/`** — Live viewport and interactive camera/orbit controls (`LiveViewport.tsx`)
- **`src/ui/`** — Control bar, inspector, terminal drawer, BIOS overlay, and stylesheets (`ControlBar.tsx`, `Inspector.tsx`, `AquariusTerminal.tsx`, `BiosOverlay.tsx`, `styles.css`, `obsidian.css`, `shellUiStore.ts`)
- **`src/computer/`, `src/math/`, `src/runtime/`** — Quotient spine math, `Pass G` / `Pass H` vessel-local particle kernels, and runtime bridges
- **`public/runtime/fixtures/`** — Self-contained geometry tables, `A0` schedules, and boot fixtures served locally with zero external dependencies
- **`device/`** — Verified `D12` ring OpenSCAD geometry (`aquarius_d12_ring.scad`) and `A12` verification summary
- **`tests/`** — `16` Vitest suites (`93` tests) covering math parity, particle channels, CAD geometry, framing, and live machine contracts

## Contributing & Pull Requests

PRs improving visual quality, optical realism, shader performance, pure-black OLED negative space, edge-to-edge mobile responsiveness (`viewport-fit=cover`), accessibility, or runtime fidelity are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for local checks and PR guidelines. Every pull request runs `npm test` and `npm run build` automatically in GitHub Actions.

## Connected `aquarius` Stack

- **Paper `2.2.0` (`290` Lean `4.35.0` proofs across `22` modules, Theorems `A0–A26`, DOI `10.5281/zenodo.24958314`):** [`aquariuslab/aquarius`](https://github.com/aquariuslab/aquarius) · [`aquariuslab.org`](https://aquariuslab.org)
- **IETF `draft-lmtlssss-softspace-02` (`softspace` & `softerspace`, Submission `173840`):** [`datatracker.ietf.org/doc/html/draft-lmtlssss-softspace-02`](https://datatracker.ietf.org/doc/html/draft-lmtlssss-softspace-02)
- **Live Visualizer:** [`visualizer.aquariuslab.org`](https://visualizer.aquariuslab.org)
- **Headless Particle Computer:** [`computer.aquariuslab.org`](https://computer.aquariuslab.org)
- **AquariusMark Benchmarks:** [`bench.aquariuslab.org`](https://bench.aquariuslab.org)

## License

Source code (TypeScript, JavaScript, Python, shaders, CSS) is licensed under the **MIT License**; geometry, figures, and mathematical data are licensed under **CC BY 4.0**. See [`LICENSE`](LICENSE).
