# Repository Invariants (Read First)

- **Exact Live Site Parity:** `aquariuslab/visualizer` is the public source for `visualizer.aquariuslab.org`. Keep `npm install && npm run dev`, `npm test`, and `npm run build` working cleanly from a fresh checkout with zero local-machine paths or private dependencies.
- **Optical Restraint & Negative Space:** Maintain pure-black OLED negative space, `viewport-fit=cover` edge-to-edge mobile framing, and physically coupled particle/vessel rendering. Eliminate boxed dashboard clutter and redundant labels.
- **Clean Verification:** Pass `npm test`, `npm run build`, and `~/.local/bin/colony-invariant-gate` before pushing.
