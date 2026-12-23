import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdir, writeFile, access } from 'node:fs/promises';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import assert from 'node:assert/strict';

const candidates = process.argv[2] ? [process.argv[2]] : [
  'target/release/api-server.exe',
  'target/x86_64-pc-windows-gnullvm/release/api-server.exe'
];
let executable;
for (const candidate of candidates) {
  try { await access(resolve(candidate)); executable = resolve(candidate); break; } catch {}
}
assert(executable, 'Build api-server first or pass its executable path');
await new Promise((ok, fail) => {
  const probe = createServer();
  probe.once('error', fail);
  probe.listen(8080, '127.0.0.1', () => probe.close(ok));
});
const child = spawn(executable, [], { cwd: process.cwd(), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
let logs = '', exited = false;
child.stdout.on('data', b => { logs = (logs + b).slice(-12000); });
child.stderr.on('data', b => { logs = (logs + b).slice(-12000); });
child.on('exit', () => { exited = true; });
child.on('error', e => { logs += String(e); exited = true; });
let ws;
const base = 'http://127.0.0.1:8080';
async function request(path, body) {
  const r = await fetch(base + path, body === undefined ? {} : {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body)
  });
  assert(r.ok, `${path}: HTTP ${r.status} ${await (r.ok ? Promise.resolve('') : r.text())}`);
  return r.json();
}
try {
  let health;
  for (let i = 0; i < 180; i++) {
    if (exited) throw Error(`Server exited during startup\n${logs}`);
    try { health = await request('/api/health'); break; } catch { await delay(500); }
  }
  assert(health, `Server did not start\n${logs}`);
  const frames = [];
  ws = new WebSocket('ws://127.0.0.1:8080/ws/stream');
  ws.addEventListener('message', e => frames.push(JSON.parse(e.data)));
  async function waitFrame(predicate) {
    for (let i = 0; i < 120; i++) {
      const found = frames.find(predicate);
      if (found) return found;
      await delay(250);
    }
    throw Error('WebSocket frame timed out');
  }
  const first = await waitFrame(f => Number.isInteger(f.tick));
  await request('/api/control', { action: 'pause' });
  await request('/api/env', { wind_speed_kmh: 35, wind_dir_deg: 225, ambient_temp_c: 28, rel_humidity: 0.35 });
  const wind = await request('/api/env');
  assert.equal(wind.wind_speed_kmh, 35);
  assert.equal(wind.wind_dir_deg, 225);
  await request('/api/control', { action: 'step' });
  await waitFrame(f => f.tick > first.tick);
  const captures = [];
  for (const cutoff_step of [18, 30, 42, 54, 66]) {
    const result = await request('/api/blackout/dispatch', { scenario_id: 'BLIND01', cutoff_step });
    captures.push({ cutoff_step, tick: result.frame.tick, metrics: result.frame.metrics,
      agents: result.frame.agents.map(({ id, x, y, status, path }) => ({ id, x, y, status, path })) });
  }
  const before = captures[0];
  const after = captures.slice(1).find(c => JSON.stringify(c.agents.map(a => a.path)) !== JSON.stringify(before.agents.map(a => a.path)));
  assert(after, 'No route changed across the supplied BLIND01 checkpoints');
  await mkdir('assets/exports/blackout', { recursive: true });
  await writeFile('assets/exports/blackout/dispatch_comparison.json', JSON.stringify({
    scenario_id: 'BLIND01', method: 'Actual first dispatch tick after resetting to each checkpoint with identical starting units',
    before, after, changed_units: before.agents.filter((a, i) => JSON.stringify(a.path) !== JSON.stringify(after.agents[i].path)).map(a => a.id)
  }, null, 2) + '\n');
  const benchmarks = [];
  for (const scenario_id of ['BLIND01', 'BLIND02']) {
    frames.length = 0;
    const start = await request('/api/blackout/dispatch', { scenario_id, cutoff_step: 18 });
    const steps = [{ tick: start.frame.tick, metrics: start.frame.metrics }];
    for (let tick = 20; tick <= 24; tick++) {
      await request('/api/control', { action: 'step' });
      const frame = await waitFrame(f => f.tick === tick);
      steps.push({ tick, metrics: frame.metrics });
    }
    benchmarks.push({ scenario_id, cutoff_step: 18, steps });
  }
  await writeFile('assets/exports/blackout/head_attack_benchmark.json', JSON.stringify({
    method: 'Six ticks from the same sampled checkpoint state, with paired cell and rollout random draws',
    delta_sign: 'Head attack minus planner. Containment delta is null until both policies contain.',
    benchmarks
  }, null, 2) + '\n');
  console.log(JSON.stringify({ health: true, websocket: true, wind_shift_step: true, route_comparison: [before.cutoff_step, after.cutoff_step] }));
} finally {
  ws?.close();
  child.kill();
}
