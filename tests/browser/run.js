// Plays with the real page in Chrome.
//
//   npm run test:browser            (needs Google Chrome installed; an argument picks tests by name)
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';

const server = await createServer({ server: { port: 0 }, logLevel: 'error' });
await server.listen();
const home = server.resolvedUrls.local[0];
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=default'] });

async function open(viewport = { width: 1300, height: 800 }) {
  const page = await browser.newPage({ viewport });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(home);
  await page.waitForFunction(() => window.app?.world && document.getElementById('loading').classList.contains('done'), null, { timeout: 20000 });
  return { page, errors };
}
/** Where a toy is on the screen. */
const onScreen = (page, i) => page.evaluate((k) => {
  const { stage } = window.app;
  const p = stage.toys[k].getWorldPosition(stage.camera.position.clone()).project(stage.camera);
  const box = stage.canvas.getBoundingClientRect();
  return [box.left + ((p.x + 1) / 2) * box.width, box.top + ((1 - p.y) / 2) * box.height];
}, i);

const tests = {
  async 'puts toys away by itself'() {
    const { page, errors } = await open();
    await page.waitForFunction(() => window.app.score.box >= 2, null, { timeout: 40000 });
    assert.deepEqual(errors, []);
  },

  async 'takes a toy from the hand of the visitor'() {
    const { page, errors } = await open();
    // A free toy, not the one the arm is after, dragged with a real mouse and held still in the air.
    const toy = await page.evaluate(() => { const { world, foreman } = window.app; return world.toys.findIndex((_, i) => i !== foreman.target && !world.holds(i)); });
    const [x, y] = await onScreen(page, toy);
    await page.mouse.move(x, y);
    await page.mouse.down();
    const held = await page.evaluate(() => window.app.hand?.toy);
    assert.notEqual(held, undefined, 'the mouse got hold of a toy');
    await page.mouse.move(640, 500, { steps: 8 });
    await page.waitForFunction((i) => window.app.world.toy(i).pos[2] > 0.18, held, { timeout: 4000 });
    await page.waitForFunction(() => window.app.hand === null, null, { timeout: 25000 });
    await page.waitForFunction(() => window.app.score.hand >= 1, null, { timeout: 20000 });
    await page.mouse.up();
    assert.deepEqual(errors, []);
  },

  async 'the button hands over a toy too'() {
    const { page, errors } = await open();
    await page.getByRole('button', { name: 'Podaj zabawkę' }).click();
    assert.ok(await page.evaluate(() => window.app.hand?.offered));
    await page.waitForFunction(() => window.app.score.hand >= 1, null, { timeout: 35000 });
    assert.deepEqual(errors, []);
  },

  async 'every stage of learning can be watched'() {
    const { page, errors } = await open();
    const count = Number(await page.locator('#snapshot').getAttribute('max'));
    assert.ok(count >= 6);
    const texts = new Set();
    for (let i = 0; i <= count; i++) {
      await page.locator('#snapshot').fill(String(i));
      await page.waitForTimeout(250);
      texts.add(await page.locator('#age').textContent());
    }
    assert.equal(texts.size, count + 1);
    assert.deepEqual(errors, []);
  },

  async 'trouble buttons work and the world survives them'() {
    const { page, errors } = await open();
    await page.getByRole('button', { name: 'Śliskie zabawki' }).click();
    await page.getByRole('button', { name: 'Ciężkie zabawki' }).click();
    assert.equal(await page.getByRole('button', { name: 'Ciężkie zabawki' }).getAttribute('aria-pressed'), 'true');
    for (let i = 0; i < 6; i++) { await page.getByRole('button', { name: 'Szturchnij ramię' }).click(); await page.waitForTimeout(300); }
    await page.getByRole('button', { name: 'Wyrwij zabawkę' }).click();
    await page.getByRole('button', { name: 'Wysyp skrzynkę na stół' }).click();
    await page.waitForTimeout(800);
    assert.ok(await page.evaluate(() => window.app.world.healthy));
    assert.deepEqual(errors, []);
  },

  async 'fits a phone'() {
    const { page, errors } = await open({ width: 375, height: 740 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    const box = await page.locator('#view').boundingBox();
    assert.ok(box.width === 375 && box.height > 380, JSON.stringify(box));
    await page.getByRole('button', { name: 'Szturchnij ramię' }).scrollIntoViewIfNeeded();
    assert.ok(await page.getByRole('button', { name: 'Szturchnij ramię' }).isVisible());
    assert.deepEqual(errors, []);
  },
};

const only = process.argv[2] ?? '';
let failed = 0;
await Promise.all(Object.entries(tests).filter(([name]) => name.includes(only)).map(async ([name, run]) => {
  const start = Date.now();
  try { await run(); console.log(`ok      ${name} (${((Date.now() - start) / 1000).toFixed(1)} s)`); } catch (error) { failed++; console.log(`FAILED  ${name}\n${error.message}`); }
}));
await browser.close();
await server.close();
console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
