// Silence Strudel's startup banners and capture runtime query/cyclist errors
const runtimeErrors = [];
const cleanLog = (args) => {
  // Strip Chrome DevTools %c style formatters that @strudel/core emits (e.g. "%c[cyclist] error: ...", "css...")
  if (typeof args[0] === 'string' && args[0].includes('%c')) {
    return args[0].replace(/%c/g, '').trim();
  }
  return args.map((a) => (a instanceof Error ? `${a.name}: ${a.message}` : String(a))).join(' ').trim();
};
const captureErr = (...args) => {
  const msg = cleanLog(args);
  // Ignore harmless non-browser environment warning during import
  if (msg.includes('cannot use window: not in browser')) return;
  if (msg) runtimeErrors.push(msg);
};
console.log = (...args) => {
  const msg = cleanLog(args);
  if (/\[(?:cyclist|query|eval|mini)\]\s*error|error:/i.test(msg)) {
    runtimeErrors.push(msg);
  }
};
console.warn = captureErr;
console.error = captureErr;

const core = await import('@strudel/core');
const mini = await import('@strudel/mini');
const tonal = await import('@strudel/tonal');
const { transpiler } = await import('@strudel/transpiler');

await core.evalScope(
  Promise.resolve(core),
  Promise.resolve(mini),
  Promise.resolve(tonal),
);

// Register REPL-level tempo & audio controls that live in @strudel/webaudio / @strudel/repl
const extraControls = [
  's', 'sound', 'bank', 'gain', 'velocity', 'pan', 'lpf', 'lpq', 'hpf', 'hpq', 'bpf',
  'room', 'size', 'roomsize', 'delay', 'delaytime', 'delayfeedback', 'orbit',
  'attack', 'decay', 'sustain', 'release', 'cutoff', 'resonance', 'vowel',
  'phaser', 'distort', 'crush', 'coarse', 'shape', 'clip', 'legato', 'vib', 'vibmod',
  'fm', 'fmh', 'fmenv', 'fmdecay', 'lpenv', 'lpd', 'lpa', 'lps', 'lpr', 'penv',
  'speed', 'begin', 'end', 'loop', 'cut', 'n', 'note', 'freq', 'midinote',
  'chorus', 'tremolo', 'duck', 'duckdepth', 'duckattack', 'postgain', 'dry',
  'detune', 'octave', 'transpose', 'voicing', 'voicings', 'dict', 'anchor', 'mode',
];
const existing = new Set(Object.keys(core.Pattern.prototype));
const missing = extraControls.filter((k) => !existing.has(k));
if (missing.length) {
  core.registerControl(missing);
}
globalThis.samples = () => Promise.resolve();
globalThis.setcps = (cps) => {
  if (typeof cps !== 'number' || !Number.isFinite(cps) || cps <= 0) {
    throw new TypeError(`setcps expects a positive number, got ${cps}`);
  }
  return core.pure(cps);
};
globalThis.setcpm = (cpm) => {
  if (typeof cpm !== 'number' || !Number.isFinite(cpm) || cpm <= 0) {
    throw new TypeError(`setcpm expects a positive number, got ${cpm}`);
  }
  return globalThis.setcps(cpm / 60);
};
globalThis.setCps = globalThis.setcps;
globalThis.setCpm = globalThis.setcpm;

let src = '';
process.stdin.setEncoding('utf8');
for await (const chunk of process.stdin) {
  src += chunk;
}

// Clear any import-time notices before evaluating candidate code
runtimeErrors.length = 0;

try {
  const { pattern } = await core.evaluate(src, transpiler);
  if (!pattern || typeof pattern.queryArc !== 'function') {
    process.stdout.write(JSON.stringify({
      ok: false,
      error: 'Strudel evaluation did not return a playable Pattern.',
      event_count: 0,
    }));
    process.exit(0);
  }
  const haps = pattern.queryArc(0, 16);
  const count = Array.isArray(haps) ? haps.length : 0;
  if (runtimeErrors.length > 0) {
    process.stdout.write(JSON.stringify({
      ok: false,
      error: `Strudel runtime error: ${runtimeErrors[0]}`,
      runtime_errors: runtimeErrors.slice(0, 5),
      event_count: count,
    }));
    process.exit(0);
  }
  if (count === 0) {
    process.stdout.write(JSON.stringify({
      ok: false,
      error: 'Strudel pattern compiled but produced 0 events across cycles 0..16.',
      event_count: 0,
    }));
    process.exit(0);
  }
  process.stdout.write(JSON.stringify({
    ok: true,
    error: '',
    event_count: count,
  }));
} catch (err) {
  process.stdout.write(JSON.stringify({
    ok: false,
    error: `${err?.name || 'Error'}: ${err?.message || String(err)}`,
    event_count: 0,
  }));
}
