#!/usr/bin/env node
/* Headless Chrome capture helper for tools/web_smoke.py.
 *
 * Uses only Node built-ins and drives Chrome over the DevTools Protocol.
 *
 * Job file: { root: "...", pages: [{ id, html | url, viewport:[w,h],
 *            step_fraction, jitter, wait_ms?, max_height? }] }
 * Results: <root>/pages/<id>/capture/frame_NNN.png, truth_full.png,
 *          capture.json, or error.json when one page cannot be captured.
 */
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const CHROME_CANDIDATES = [
  process.env.CHROME,
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  '/usr/bin/google-chrome',
  '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
].filter(Boolean);

function findChrome() {
  for (const candidate of CHROME_CANDIDATES) {
    if (existsSync(candidate)) return candidate;
  }
  throw new Error('Chrome not found; set CHROME=/path/to/chrome');
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function waitForFile(path, timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try { return readFileSync(path, 'utf8'); } catch { await sleep(80); }
  }
  throw new Error(`timed out waiting for ${path}`);
}

function rpcClient(ws) {
  let next = 0;
  const pending = new Map();
  ws.onmessage = event => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const resolve = pending.get(message.id);
      pending.delete(message.id);
      resolve(message);
    }
  };
  return (method, params = {}, sessionId = undefined) => new Promise((resolve, reject) => {
    const id = ++next;
    pending.set(id, message => {
      if (message.error) reject(new Error(`${method}: ${message.error.message}`));
      else resolve(message.result || {});
    });
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    ws.send(JSON.stringify(payload));
  });
}

async function evaluate(send, sessionId, expression, awaitPromise = false) {
  const result = await send('Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise,
    userGesture: true,
  }, sessionId);
  if (result.exceptionDetails) {
    throw new Error(result.exceptionDetails.text || 'Runtime.evaluate failed');
  }
  return result.result ? result.result.value : undefined;
}

async function screenshotData(send, sessionId) {
  const result = await send(
    'Page.captureScreenshot',
    { format: 'png', fromSurface: true, captureBeyondViewport: false },
    sessionId,
  );
  return result.data;
}

async function screenshot(send, sessionId, path, clip = null) {
  const params = { format: 'png', fromSurface: true, captureBeyondViewport: !!clip };
  if (clip) params.clip = { x: 0, y: 0, width: clip.width, height: clip.height, scale: 1 };
  const result = await send('Page.captureScreenshot', params, sessionId);
  writeFileSync(path, Buffer.from(result.data, 'base64'));
}

async function navigateWithRetry(send, sessionId, url, attempts = 2) {
  let last = null;
  for (let attempt = 0; attempt < attempts; attempt++) {
    const result = await send('Page.navigate', { url }, sessionId);
    if (!result.errorText) return;
    last = result.errorText;
    await sleep(400 + attempt * 600);
  }
  throw new Error(`navigation failed for ${url}: ${last || 'unknown error'}`);
}

async function waitForReady(send, sessionId) {
  for (let i = 0; i < 80; i++) {
    const state = await evaluate(send, sessionId, 'document.readyState');
    if (state === 'complete') {
      await evaluate(send, sessionId, 'document.fonts ? document.fonts.ready.then(() => true) : true', true);
      await sleep(120);
      return;
    }
    await sleep(80);
  }
  throw new Error('page did not reach readyState=complete');
}

function makeScrolls(scrollHeight, vh, fraction, jitter, seed) {
  const max = Math.max(0, Math.round(scrollHeight - vh));
  if (max <= 0) return [0];
  const minStep = Math.max(48, Math.round(vh * 0.28));
  // Keep a usable amount of overlap on the final capture too. Fixed chrome can
  // shrink the content band below the viewport height, so cap the step at 48%
  // of the viewport; the last jump to the page bottom then stays at most that
  // size.
  const maxStep = Math.max(minStep, Math.round(vh * 0.48));
  const step = Math.max(minStep, Math.min(maxStep, Math.round(vh * fraction)));
  const ys = [0];
  while (max - ys[ys.length - 1] > maxStep) {
    let next = ys[ys.length - 1] + step;
    if (jitter > 0) {
      const pseudo = ((seed * 73 + ys.length * 151 + 19) % 101) / 100 - 0.5;
      next += Math.round(pseudo * 2 * jitter * vh);
    }
    next = Math.max(ys[ys.length - 1] + minStep, Math.min(max, next, ys[ys.length - 1] + maxStep));
    ys.push(next);
    if (ys.length >= 64) break;
  }
  if (max - ys[ys.length - 1] > maxStep) {
    throw new Error(`page needs more than 64 frames; raise the scroll step or page height limit`);
  }
  if (ys[ys.length - 1] !== max) {
    // Append the final position. Replacing the previous frame would leave a
    // large gap at the page bottom and lose the overlap there.
    ys.push(max);
  }
  return [...new Set(ys)].sort((a, b) => a - b);
}

async function warmup(send, sessionId, waitMs) {
  // Trigger lazy images and infinite-ish content before measuring, then return
  // to the top so the fixed-chrome probe sees the initial layout.
  let previous = -1;
  for (let pass = 0; pass < 16; pass++) {
    const height = await evaluate(
      send,
      sessionId,
      'Math.ceil((document.scrollingElement || document.documentElement).scrollHeight)',
    );
    if (height === previous) break;
    previous = height;
    await evaluate(send, sessionId, 'window.scrollTo(0, document.documentElement.scrollHeight); true');
    await evaluate(send, sessionId, 'new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))', true);
    await sleep(Math.min(500, Math.max(80, waitMs)));
  }
  await evaluate(send, sessionId, 'window.scrollTo(0, 0); true');
  await evaluate(send, sessionId, 'new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))', true);
  await sleep(Math.min(500, Math.max(100, waitMs)));
}

async function probeChrome(send, sessionId, generic) {
  const expression = generic
    ? `(() => {
        const vw = innerWidth, vh = innerHeight;
        const hidden = [];
        const rects = [];
        const seen = new Set();
        for (const el of document.body.querySelectorAll('*')) {
          let style;
          try { style = getComputedStyle(el); } catch { continue; }
          if (style.position !== 'fixed' && style.position !== 'sticky') continue;
          if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) continue;
          const r = el.getBoundingClientRect();
          if (r.width < 16 || r.height < 8) continue;
          if (hidden.some(parent => parent.contains(el))) continue;
          const edgeX = vw * 0.05;
          const edgeY = vh * 0.05;
          let kind = null;
          if (r.top <= edgeY && r.width >= vw * 0.4 && r.height <= vh * 0.5) kind = 'top';
          else if (r.bottom >= vh - edgeY && r.width >= vw * 0.4 && r.height <= vh * 0.5) kind = 'bottom';
          else if (r.left <= edgeX && r.height >= vh * 0.4 && r.width <= vw * 0.5) kind = 'left';
          else if (r.right >= vw - edgeX && r.height >= vh * 0.4 && r.width <= vw * 0.5) kind = 'right';
          if (!kind || seen.has(el)) continue;
          seen.add(el);
          hidden.push(el);
          rects.push({ kind, x: r.x, y: r.y, width: r.width, height: r.height });
        }
        window.__swChrome = hidden;
        return rects;
      })()`
    : `(() => {
        const hidden = [...document.querySelectorAll('[data-chrome]')];
        window.__swChrome = hidden;
        return hidden.map(el => {
          const r = el.getBoundingClientRect();
          return { kind: el.getAttribute('data-chrome'), x: r.x, y: r.y, width: r.width, height: r.height };
        });
      })()`;
  return evaluate(send, sessionId, expression);
}

async function main() {
  const args = process.argv.slice(2);
  const jobPath = args[0];
  if (!jobPath) throw new Error('usage: node tools/web_capture.mjs jobs.json');
  const job = JSON.parse(readFileSync(jobPath, 'utf8'));
  const root = resolve(job.root);
  const chrome = findChrome();
  const profile = mkdtempSync(join(tmpdir(), 'scrollweave-chrome-'));
  const child = spawn(chrome, [
    '--headless=new',
    '--disable-gpu',
    '--hide-scrollbars',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-networking',
    '--disable-component-update',
    '--disable-sync',
    '--disable-extensions',
    '--force-device-scale-factor=1',
    '--force-color-profile=srgb',
    '--disable-lcd-text',
    '--font-render-hinting=none',
    '--remote-debugging-port=0',
    `--user-data-dir=${profile}`,
    'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
  let stderr = '';
  child.stderr.on('data', chunk => { stderr = (stderr + chunk.toString()).slice(-4000); });
  try {
    const portText = await waitForFile(join(profile, 'DevToolsActivePort'));
    const port = portText.split(/\r?\n/)[0].trim();
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    const ws = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.onopen = resolve;
      ws.onerror = () => reject(new Error('DevTools WebSocket failed'));
    });
    const send = rpcClient(ws);
    const target = await send('Target.createTarget', { url: 'about:blank' });
    const attached = await send('Target.attachToTarget', { targetId: target.targetId, flatten: true });
    const sessionId = attached.sessionId;
    await send('Page.enable', {}, sessionId);
    await send('Runtime.enable', {}, sessionId);
    await send('Emulation.setEmulatedMedia', {
      features: [{ name: 'prefers-reduced-motion', value: 'reduce' }],
    }, sessionId);
    const total = job.pages.length;
    for (let i = 0; i < total; i++) {
      const page = job.pages[i];
      const [vw, vh] = page.viewport;
      const pageDir = join(root, 'pages', page.id);
      const captureDir = join(pageDir, 'capture');
      rmSync(captureDir, { recursive: true, force: true });
      mkdirSync(captureDir, { recursive: true });
      try {
      await send('Emulation.setDeviceMetricsOverride', {
        width: vw,
        height: vh,
        deviceScaleFactor: 1,
        mobile: false,
      }, sessionId);
      const generic = Boolean(page.url);
      const url = generic ? page.url : pathToFileURL(join(root, page.html)).href;
      await navigateWithRetry(send, sessionId, url);
      await waitForReady(send, sessionId);
      if (generic) {
        // Freeze CSS animations and transitions on pages with animated banners,
        // carousels or caret-like widgets. JavaScript timers can still update
        // content.
        await evaluate(send, sessionId, `(() => {
          const style = document.createElement('style');
          style.textContent = '*,*::before,*::after{animation:none!important;transition:none!important;scroll-behavior:auto!important}';
          (document.head || document.documentElement).appendChild(style);
          document.documentElement.style.scrollBehavior = 'auto';
          document.querySelectorAll('video,audio').forEach(el => { try { el.pause(); } catch {} });
          if (document.getAnimations) {
            document.getAnimations().forEach(animation => { try { animation.pause(); } catch {} });
          }
          return true;
        })()`);
        await sleep(Number(page.wait_ms) || 700);
        await warmup(send, sessionId, Number(page.wait_ms) || 700);
      } else {
        await evaluate(send, sessionId, 'window.scrollTo(0, 0); true');
        await sleep(80);
      }
      const rects = await probeChrome(send, sessionId, generic);
      const info = await evaluate(send, sessionId, `(() => {
        const scroll = document.scrollingElement || document.documentElement;
        return {
          innerWidth, innerHeight,
          scrollWidth: scroll.scrollWidth,
          scrollHeight: scroll.scrollHeight,
          title: document.title,
          rects: ${JSON.stringify(rects)},
        };
      })()`);
      const maxHeight = Math.max(1000, Number(page.max_height) || 30000);
      if (info.scrollHeight > maxHeight) {
        throw new Error(`page is too tall for the smoke capture: ${info.scrollHeight}px > ${maxHeight}px`);
      }
      let dynamic = false;
      if (generic) {
        const first = await screenshotData(send, sessionId);
        await sleep(250);
        const second = await screenshotData(send, sessionId);
        dynamic = first !== second;
      }
      const scrolls = makeScrolls(info.scrollHeight, vh, page.step_fraction, page.jitter, page.index + 1);
      const frames = [];
      for (let k = 0; k < scrolls.length; k++) {
        const y = scrolls[k];
        await evaluate(send, sessionId, `window.scrollTo(0, ${y}); true`);
        await evaluate(send, sessionId, 'new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))', true);
        await sleep(70);
        const actual = await evaluate(send, sessionId, 'Math.round(window.scrollY)');
        const framePath = join(captureDir, `frame_${String(k).padStart(3, '0')}.png`);
        await screenshot(send, sessionId, framePath);
        frames.push({ file: `capture/frame_${String(k).padStart(3, '0')}.png`, requested: y, actual });
      }
      // Ground truth: hide fixed chrome with visibility:hidden (layout stays the
      // same), then take one full-page capture. Viewport metrics and scale match
      // the frame captures, so the full-page image shares their document coordinates.
      await evaluate(send, sessionId, `(() => {
        (window.__swChrome || []).forEach(el => el.style.visibility = 'hidden');
        window.scrollTo(0, 0);
        return true;
      })()`);
      await evaluate(send, sessionId, 'new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))', true);
      await sleep(80);
      const fullHeight = Math.max(vh, Math.ceil(info.scrollHeight));
      await screenshot(send, sessionId, join(captureDir, 'truth_full.png'), { width: vw, height: fullHeight });
      await evaluate(send, sessionId, `(() => {
        (window.__swChrome || []).forEach(el => el.style.visibility = '');
        window.scrollTo(0, 0);
        return true;
      })()`);
      const capture = {
        id: page.id,
        url: generic ? page.url : undefined,
        title: info.title,
        viewport: [vw, vh],
        inner: [info.innerWidth, info.innerHeight],
        scroll_size: [info.scrollWidth, info.scrollHeight],
        rects: info.rects,
        scrolls,
        frames,
        dynamic,
        truth_height: fullHeight,
      };
      writeFileSync(join(captureDir, 'capture.json'), JSON.stringify(capture, null, 2));
      process.stderr.write(`[capture] ${i + 1}/${total} ${page.id} frames=${frames.length} h=${info.scrollHeight}\n`);
      } catch (error) {
        // Keep going after a failed page so one bad URL doesn't abort the crawl.
        writeFileSync(
          join(captureDir, 'error.json'),
          JSON.stringify({ error: String(error), stack: error.stack || null }, null, 2),
        );
        process.stderr.write(`[capture] ${i + 1}/${total} ${page.id} FAILED: ${error}\n`);
      }
    }
    ws.close();
  } finally {
    child.kill();
    await sleep(200);
    try { rmSync(profile, { recursive: true, force: true }); } catch { /* Windows may hold a file briefly. */ }
  }
}

main().catch(error => {
  process.stderr.write(`${error.stack || error.message}\n`);
  process.exit(1);
});
