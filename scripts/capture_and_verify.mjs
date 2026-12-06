#!/usr/bin/env node
/**
 * Automated verification, screenshot capture, FPS benchmark, and GPU readback audit
 * using Brave Browser (Chromium + Metal WebGPU + WebGL2 fallback).
 */
import { chromium } from 'playwright-core';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const BRAVE_PATH = '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser';
const BASE_URL = process.env.AQUARIUS_URL || 'http://127.0.0.1:4173';
const OUT_DIR = resolve('screenshots');
const MODE = process.argv.includes('--early') ? 'early' : 'full';

mkdirSync(OUT_DIR, { recursive: true });

async function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function launchBrowser(extraArgs = []) {
  return chromium.launch({
    executablePath: BRAVE_PATH,
    headless: true,
    args: [
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan,UseSkiaRenderer',
      '--use-gl=angle',
      '--use-angle=metal',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
      ...extraArgs,
    ],
  });
}

async function waitForScene(page, timeoutMs = 20000) {
  await page.waitForFunction(
    () => Boolean(window.__aquariusDebug && window.__aquariusDebug.isReady()),
    { timeout: timeoutMs }
  );
  await sleep(700);
}

async function measureFps(page, durationMs = 2200) {
  return page.evaluate(
    (dur) =>
      new Promise((resolvePromise) => {
        let frames = 0;
        const start = performance.now();
        function tick(now) {
          frames++;
          if (now - start >= dur) {
            const elapsed = (now - start) / 1000;
            resolvePromise({
              fps: Number((frames / elapsed).toFixed(1)),
              frames,
              elapsedSec: Number(elapsed.toFixed(2)),
            });
          } else {
            requestAnimationFrame(tick);
          }
        }
        requestAnimationFrame(tick);
      }),
    durationMs
  );
}

async function run() {
  const results = {
    mode: MODE,
    url: BASE_URL,
    timestamp: new Date().toISOString(),
    consoleErrors: [],
    pageErrors: [],
    firstPaint: null,
    gpuReadback: null,
    tiers: {},
    webgl2Fallback: null,
    screenshots: [],
  };

  const browser = await launchBrowser();

  try {
    // 1. Desktop WebGPU run (1440x900)
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error') results.consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => results.pageErrors.push(String(err)));

    const navStart = Date.now();
    await page.goto(`${BASE_URL}/?tier=high`, { waitUntil: 'domcontentloaded' });

    const fpMetrics = await page.evaluate(async () => {
      const poster = document.querySelector('#poster-shell img');
      if (poster && !poster.complete) {
        await new Promise((r) => {
          poster.onload = r;
          poster.onerror = r;
        });
      }
      const paints = performance.getEntriesByType('paint');
      const fp = paints.find((p) => p.name === 'first-paint')?.startTime ?? null;
      const fcp = paints.find((p) => p.name === 'first-contentful-paint')?.startTime ?? null;
      return {
        firstPaintMs: fp ? Math.round(fp) : null,
        fcpMs: fcp ? Math.round(fcp) : null,
        posterLoaded: Boolean(poster && poster.naturalWidth > 0),
      };
    });

    await waitForScene(page);
    const liveReadyMs = Date.now() - navStart;
    const backend = await page.evaluate(() => window.__aquariusDebug.getState().backend);
    results.firstPaint = { ...fpMetrics, liveReadyMs, backend };

    // Verify GPU compute readback (< 5e-6 float32)
    try {
      results.gpuReadback = await page.evaluate(async () => {
        if (!window.__aquariusDebug?.verifyGpuReadback) return null;
        return await window.__aquariusDebug.verifyGpuReadback();
      });
    } catch (e) {
      results.gpuReadback = { error: String(e) };
    }

    // Pause at canonical hero time t=17.5s for crisp view comparisons
    await page.evaluate(() => {
      window.__aquariusDebug.setState({ playing: false, timeSec: 17.5, explode: 0, sectionEnabled: false });
    });

    const desktopShots =
      MODE === 'early'
        ? [
            { name: 'desktop-equator', state: 'vessel', view: 'equator', explode: 0, section: false },
            { name: 'desktop-pole', state: 'vessel', view: 'pole', explode: 0, section: false },
            { name: 'desktop-oblique', state: 'vessel', view: 'oblique', explode: 0, section: false },
            { name: 'desktop-ring', state: 'ring', view: 'ring', explode: 0, section: false },
          ]
        : [
            { name: 'desktop-equator', state: 'vessel', view: 'equator', explode: 0, section: false },
            { name: 'desktop-pole', state: 'vessel', view: 'pole', explode: 0, section: false },
            { name: 'desktop-oblique', state: 'vessel', view: 'oblique', explode: 0, section: false },
            { name: 'desktop-field', state: 'field', view: 'oblique', explode: 0, section: false },
            { name: 'desktop-ring', state: 'ring', view: 'ring', explode: 0, section: false },
            { name: 'desktop-junction', state: 'junction', view: 'equator', explode: 0, section: false },
            { name: 'desktop-junction-nor', state: 'junction', view: 'equator', explode: 0.16, section: false },
            { name: 'desktop-program', state: 'program', view: 'equator', explode: 0, section: false },
            { name: 'desktop-compute-fib', state: 'compute', view: 'equator', explode: 0, section: false, computeSubMode: 'fib', fibSteps: 11 },
            { name: 'desktop-compute-u3', state: 'compute', view: 'equator', explode: 0, section: false, computeSubMode: 'u3' },
            { name: 'desktop-compute-terminal', state: 'compute', view: 'equator', explode: 0, section: false, computeSubMode: 'aq8r', runTerminalDemo: true },
            { name: 'desktop-compute-exploded', state: 'compute', view: 'equator', explode: 1, section: false, computeSubMode: 'aq8r' },
            { name: 'desktop-compute-closeup', state: 'compute', view: 'equator', explode: 0.35, section: false, computeSubMode: 'aq8r', cameraPose: [[-1.35, 1.35, 1.45], [-1.35, 0.35, -0.35]] },
            { name: 'desktop-exploded-vessel', state: 'vessel', view: 'oblique', explode: 1, section: false },
            { name: 'desktop-exploded-ring', state: 'ring', view: 'ring', explode: 1, section: false },
            { name: 'desktop-section', state: 'vessel', view: 'oblique', explode: 0, section: true },
          ];

    for (const s of desktopShots) {
      await page.evaluate(
        ({ state, view, explode, section, computeSubMode, fibSteps, cameraPose }) => {
          window.__aquariusDebug.snapState(state, { view, explode, sectionEnabled: section, timeSec: 17.5 });
          if (computeSubMode) {
            const cur = window.__aquariusDebug.getState();
            window.__aquariusDebug.setState({
              computeSubMode,
              computeStepToken: fibSteps ? cur.computeStepToken + fibSteps : cur.computeStepToken,
            });
          }
          if (cameraPose) {
            window.__aquariusDebug.snapCamera?.(cameraPose[0], cameraPose[1]);
          }
        },
        s
      );
      await sleep(750);
      if (s.runTerminalDemo) {
        results.aq8rEngine = await page.evaluate(() => window.__aquariusDebug.getAq8rEngineInfo?.() ?? null);
        await sleep(700);
        await page.evaluate(() => {
          window.__aquariusDebug.typeTerminal?.('echo aquarius');
        });
        await sleep(800);
        await page.evaluate(() => {
          window.__aquariusDebug.typeTerminal?.('23 + 89');
        });
        await sleep(900);
        await page.evaluate(() => {
          window.__aquariusDebug.typeTerminal?.('poke 0x10 42');
        });
        await sleep(900);
        await page.evaluate(() => {
          window.__aquariusDebug.typeTerminal?.('peek 0x10');
        });
        await sleep(900);
        await page.evaluate(() => {
          window.__aquariusDebug.typeTerminal?.('fib 10');
        });
        await sleep(1600);
        await page.evaluate(() => {
          window.__aquariusDebug.typeTerminal?.("run ldi r0, 'O'; st r0, [0xF0]; ldi r0, 'K'; st r0, [0xF0]; ldi r0, 10; st r0, [0xF0]");
        });
        await sleep(2200);
        results.terminalTranscript = await page.evaluate(() => window.__aquariusDebug.getTerminalText?.() ?? '');
      }
      // Wake UI briefly for equator shot only, hide for clean plate shots
      if (s.name === 'desktop-equator') {
        await page.mouse.move(720, 840);
        await sleep(150);
      }
      const file = resolve(OUT_DIR, `${s.name}.png`);
      await page.screenshot({ path: file });
      results.screenshots.push(`screenshots/${s.name}.png`);
    }

    if (MODE === 'full') {
      // Parametric Aquarius 240 x 36 mm physical device CAD: assembled, exploded, and gates G1..G4
      await page.evaluate(() => {
        window.__aquariusDebug.setState({ systemState: 'cad', mode: 'cad', cadGateView: 'overview', explode: 0, sectionEnabled: false });
      });
      await sleep(1100);
      await page.evaluate(() => {
        window.__aquariusDebug.snapCadGate?.('overview', 0);
      });
      await sleep(400);
      await page.screenshot({ path: resolve(OUT_DIR, 'desktop-cad.png') });
      results.screenshots.push('screenshots/desktop-cad.png');

      for (const cg of [
        { name: 'desktop-cad-exploded', gate: 'overview', explode: 1 },
        { name: 'desktop-cad-g1', gate: 'G1', explode: 0.28 },
        { name: 'desktop-cad-g2', gate: 'G2', explode: 0.35 },
        { name: 'desktop-cad-g3', gate: 'G3', explode: 0.45 },
        { name: 'desktop-cad-g4', gate: 'G4', explode: 0.15 },
      ]) {
        await page.evaluate(({ gate, explode }) => {
          window.__aquariusDebug.snapCadGate?.(gate, explode);
        }, cg);
        await sleep(550);
        await page.screenshot({ path: resolve(OUT_DIR, `${cg.name}.png`) });
        results.screenshots.push(`screenshots/${cg.name}.png`);
      }

      // Measure Desktop High FPS specifically in Compute -> AQ-8R with zero-copy 180,737-j GPU kernel live
      await page.evaluate(() => {
        window.__aquariusDebug.snapState('compute', { view: 'equator', explode: 0.65, sectionEnabled: false, timeSec: 17.5 });
        window.__aquariusDebug.setState({ computeSubMode: 'aq8r', playing: true });
      });
      await sleep(1600);
      results.tiers.compute_aq8r_desktop = await measureFps(page, 2200);

      // Benchmark Desktop 180,737-junction GPU kernel cycles/sec + particle parity audit + full 1,000-program Differential Gate!
      results.computeParticleParity = await page.evaluate(async () => {
        return await window.__aquariusDebug.verifyComputeParticleParity?.();
      });
      results.gpuKernelDesktopThroughput = await page.evaluate(async () => {
        return await window.__aquariusDebug.benchmarkGpuCycles?.(256);
      });
      results.gpuKernelDifferentialGate = await page.evaluate(async () => {
        return await window.__aquariusDebug.runGpuDifferentialGate?.(1000, 24);
      });
      // Release desktop page before opening additional tier/WebGL2/phone pages so Metal GPU isn't contested
      await page.close();

      // Return to aquarius for FPS benchmarks across tiers
      for (const tier of ['high', 'medium', 'low']) {
        const tp = await context.newPage();
        await tp.goto(`${BASE_URL}/?tier=${tier}`, { waitUntil: 'domcontentloaded' });
        await waitForScene(tp);
        await tp.evaluate(() => window.__aquariusDebug.setState({ playing: true }));
        await sleep(500);
        const m = await measureFps(tp, 2500);
        const st = await tp.evaluate(() => window.__aquariusDebug.getState());
        results.tiers[tier] = { ...m, backend: st.backend };
        await tp.close();
      }

      // Verify WebGL2 fallback explicitly
      const glPage = await context.newPage();
      const glErrors = [];
      glPage.on('console', (m) => {
        if (m.type() === 'error') glErrors.push(m.text());
      });
      await glPage.goto(`${BASE_URL}/?tier=medium&backend=webgl2`, { waitUntil: 'domcontentloaded' });
      await waitForScene(glPage);
      await glPage.evaluate(() => {
        window.__aquariusDebug.snapView('equator', { explode: 0, sectionEnabled: false, timeSec: 17.5 });
      });
      await sleep(500);
      const glFile = resolve(OUT_DIR, 'desktop-webgl2-fallback.png');
      await glPage.screenshot({ path: glFile });
      const glFps = await measureFps(glPage, 2000);
      const glSt = await glPage.evaluate(() => window.__aquariusDebug.getState());
      // Explicitly verify WebGL2 Compute -> AQ-8R runs cleanly on the CPU Web Worker!
      await glPage.evaluate(() => {
        window.__aquariusDebug.snapState('compute', { view: 'equator', explode: 0, sectionEnabled: false, timeSec: 17.5 });
        window.__aquariusDebug.setState({ computeSubMode: 'aq8r' });
      });
      await sleep(600);
      const glEngine = await glPage.evaluate(() => window.__aquariusDebug.getAq8rEngineInfo?.() ?? null);
      await glPage.evaluate(() => {
        window.__aquariusDebug.typeTerminal?.('fib 10');
      });
      await sleep(650);
      const glTranscript = await glPage.evaluate(() => window.__aquariusDebug.getTerminalText?.() ?? '');
      results.webgl2Fallback = {
        backend: glSt.backend,
        ...glFps,
        engineInfo: glEngine,
        aq8rWorkerPassed: glEngine?.mode === 'webgl2-worker' && glTranscript.includes('0 1 1 2 3 5 8 13 21 34'),
        errors: glErrors,
      };
      results.screenshots.push('screenshots/desktop-webgl2-fallback.png');
      await glPage.close();

      // 2. Phone viewport (390x844, DPR 2)
      const phoneCtx = await browser.newContext({
        viewport: { width: 390, height: 844 },
        deviceScaleFactor: 2,
        isMobile: true,
        hasTouch: true,
      });
      const phonePage = await phoneCtx.newPage();
      await phonePage.goto(`${BASE_URL}/?tier=medium`, { waitUntil: 'domcontentloaded' });
      await waitForScene(phonePage);
      const phoneFps = await measureFps(phonePage, 2200);
      results.tiers.phone_medium = phoneFps;

      for (const ps of [
        { name: 'phone-equator', state: 'vessel', view: 'equator', explode: 0 },
        { name: 'phone-pole', state: 'vessel', view: 'pole', explode: 0 },
        { name: 'phone-field', state: 'field', view: 'oblique', explode: 0 },
        { name: 'phone-ring', state: 'ring', view: 'ring', explode: 0 },
        { name: 'phone-junction', state: 'junction', view: 'equator', explode: 0 },
        { name: 'phone-program', state: 'program', view: 'equator', explode: 0 },
        { name: 'phone-compute-fib', state: 'compute', view: 'equator', explode: 0, computeSubMode: 'fib', fibSteps: 11 },
        { name: 'phone-compute-terminal', state: 'compute', view: 'equator', explode: 0, computeSubMode: 'aq8r', runTerminalDemo: true },
        { name: 'phone-exploded', state: 'vessel', view: 'oblique', explode: 1 },
      ]) {
        await phonePage.evaluate(
          ({ state, view, explode, computeSubMode, fibSteps }) => {
            window.__aquariusDebug.snapState(state, { view, explode, sectionEnabled: false, timeSec: 17.5 });
            if (computeSubMode) {
              const cur = window.__aquariusDebug.getState();
              window.__aquariusDebug.setState({
                computeSubMode,
                computeStepToken: fibSteps ? cur.computeStepToken + fibSteps : cur.computeStepToken,
              });
            }
          },
          ps
        );
        await sleep(700);
        if (ps.runTerminalDemo) {
          await sleep(800);
          await phonePage.evaluate(() => {
            window.__aquariusDebug.typeTerminal?.('fib 10');
          });
          await sleep(2200);
          results.tiers.compute_aq8r_phone = await measureFps(phonePage, 2000);
          results.phoneTerminalTranscript = await phonePage.evaluate(
            () => window.__aquariusDebug.getTerminalText?.() ?? ''
          );
        }
        const pf = resolve(OUT_DIR, `${ps.name}.png`);
        await phonePage.screenshot({ path: pf });
        results.screenshots.push(`screenshots/${ps.name}.png`);
        if (ps.runTerminalDemo) {
          results.gpuKernelPhoneThroughput = await phonePage.evaluate(async () => {
            return await window.__aquariusDebug.benchmarkGpuCycles?.(256);
          });
        }
      }
      await phoneCtx.close();
    }

    await context.close();
  } finally {
    await browser.close();
  }

  writeFileSync(resolve(OUT_DIR, 'metrics.json'), JSON.stringify(results, null, 2) + '\n');
  console.log(JSON.stringify(results, null, 2));
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
