/**
 * End-to-end headless WebGPU regression test verifying that ONE click on any bottom-bar
 * state button always switches state — during the opening Pole->Equator glide, mid-transition
 * glide, after 3.4s idle fade (including Safari unfocused-button behavior), and during >=5s
 * ambient idle breathing.
 */
import { spawn } from 'node:child_process';
import { chromium } from 'playwright-core';

const BRAVE = '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser';
const PORT = 4181;
const URL = `http://127.0.0.1:${PORT}/`;

function assert(cond, msg) {
  if (!cond) {
    throw new Error(`FIRST_CLICK_GATE_FAIL: ${msg}`);
  }
}

async function run() {
  const srv = spawn(
    './node_modules/.bin/vite',
    ['preview', '--host', '127.0.0.1', '--port', String(PORT), '--strictPort'],
    { stdio: 'ignore' }
  );
  await new Promise((r) => setTimeout(r, 1200));

  const browser = await chromium.launch({
    executablePath: BRAVE,
    headless: true,
    args: [
      '--enable-unsafe-webgpu',
      '--use-gl=angle',
      '--use-angle=metal',
      '--enable-features=Vulkan,WebGPU',
      '--ignore-gpu-blocklist',
    ],
  });

  try {
    const errors = [];
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    page.on('pageerror', (e) => errors.push(String(e)));
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text());
    });

    await page.goto(URL, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(
      () => Boolean(window.__aquariusDebug && window.__aquariusDebug.isReady()),
      { timeout: 20000 }
    );

    const fieldBox = await page.locator('button[aria-label="Field"]').boundingBox();
    const computeBox = await page.locator('button[aria-label="Compute"]').boundingBox();
    assert(fieldBox && computeBox, 'Missing Field or Compute buttons');

    // 1. One click on Field DURING the opening Pole->Equator glide
    await page.waitForFunction(
      () => window.__aquariusDebug.getState().introPhase === 'glide',
      { timeout: 5000 }
    );
    const introDuringGlide = await page.evaluate(() => ({
      intro: window.__aquariusDebug.getState().introPhase,
      barCls: document.querySelector('.aq-bar')?.className,
    }));
    assert(introDuringGlide.barCls?.includes('is-visible'), `Bar hid during opening glide: ${introDuringGlide.barCls}`);

    await page.mouse.click(fieldBox.x + fieldBox.width / 2, fieldBox.y + fieldBox.height / 2);
    await page.waitForTimeout(150);
    const afterGlideClick = await page.evaluate(() => ({
      state: window.__aquariusDebug.getState().systemState,
      intro: window.__aquariusDebug.getState().introPhase,
    }));
    assert(
      afterGlideClick.state === 'field' && afterGlideClick.intro === 'done',
      `Opening glide click failed: ${JSON.stringify(afterGlideClick)}`
    );

    // 2. One click on Compute MID-TRANSITION while Vessel->Field glide is still active (< 400ms)
    await page.mouse.click(computeBox.x + computeBox.width / 2, computeBox.y + computeBox.height / 2);
    await page.waitForTimeout(150);
    const afterMidGlideClick = await page.evaluate(() => window.__aquariusDebug.getState().systemState);
    assert(afterMidGlideClick === 'compute', `Mid-transition click failed: ${afterMidGlideClick}`);

    // 3. Switch back to Field, blur button (matching Safari where buttons are NOT focused on click),
    //    move off bar, wait 3.7s until bar goes .is-idle, then ONE click directly on Compute!
    await page.mouse.click(fieldBox.x + fieldBox.width / 2, fieldBox.y + fieldBox.height / 2);
    await page.waitForTimeout(120);
    await page.mouse.move(720, 450);
    await page.evaluate(() => {
      if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    });
    await page.waitForTimeout(3700);
    const idleBefore = await page.evaluate(() => ({
      state: window.__aquariusDebug.getState().systemState,
      barCls: document.querySelector('.aq-bar')?.className,
    }));
    assert(idleBefore.barCls?.includes('is-idle'), `Expected is-idle after 3.7s, got ${idleBefore.barCls}`);

    await page.mouse.click(computeBox.x + computeBox.width / 2, computeBox.y + computeBox.height / 2);
    await page.waitForTimeout(150);
    const idleAfter = await page.evaluate(() => ({
      state: window.__aquariusDebug.getState().systemState,
      barCls: document.querySelector('.aq-bar')?.className,
    }));
    assert(
      idleAfter.state === 'compute' && idleAfter.barCls?.includes('is-visible'),
      `First click from is-idle swallowed: ${JSON.stringify(idleAfter)}`
    );

    // 4. Wait >= 5.5s on Field (both idle bar AND ambient idle breathing active), then ONE click on Compute
    await page.mouse.click(fieldBox.x + fieldBox.width / 2, fieldBox.y + fieldBox.height / 2);
    await page.waitForTimeout(120);
    await page.mouse.move(720, 450);
    await page.evaluate(() => {
      if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    });
    await page.waitForTimeout(5500);
    await page.mouse.click(computeBox.x + computeBox.width / 2, computeBox.y + computeBox.height / 2);
    await page.waitForTimeout(150);
    const breathingAfter = await page.evaluate(() => window.__aquariusDebug.getState().systemState);
    assert(breathingAfter === 'compute', `First click during idle breathing swallowed: ${breathingAfter}`);

    assert(errors.length === 0, `Console/page errors: ${errors.join('; ')}`);

    console.log(
      JSON.stringify(
        {
          passed: true,
          cases: {
            openingGlideVesselToField: afterGlideClick,
            midTransitionFieldToCompute: afterMidGlideClick,
            idleBarFieldToCompute: idleAfter,
            idleBreathingFieldToCompute: breathingAfter,
          },
          errors,
        },
        null,
        2
      )
    );
  } finally {
    await browser.close();
    srv.kill('SIGKILL');
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
