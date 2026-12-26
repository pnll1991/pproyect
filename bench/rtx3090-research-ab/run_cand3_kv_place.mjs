// Candidato 3 — Protocolo PLACE: A/B KV INT4 vs KV INT8.
// Evalúa recuperación multi-clave al 10% / 50% / 90% de profundidad y posición variable de la pregunta
// (question_first vs question_last) en longitudes 32k, 64k y 110k tokens.
// Mide exactitud 3/3 claves, VRAM pico/estable (nvidia-smi), prefill/decode tok/s y latencia.
// Uso: node bench/rtx3090-research-ab/run_cand3_kv_place.mjs --gpu --out build/cand3.jsonl [--kv both|int8|int4] [--lengths 32768,65536,112640] [--positions question_first,question_last] [--production]
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { closeSync, openSync, readFileSync, statSync, writeSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { admission, decode, prompt, response, sha256, tokenize } from '../rtx3090/native.mjs'

const home = process.env.HOME
const models = home + '/bench-inkling/models'
const local = home + '/.local/share/pproyect-pi'
const assets = models + '/qwen4_iq_abliterated'
const defaultBinary = fileURLToPath(new URL('../../build/qwen4_fast_iq_bridge', import.meta.url))
const productionBinary = fileURLToPath(new URL('../../third_party/qwen4_fast/qwen4_fast_iq', import.meta.url))
const smi = '/usr/bin/nvidia-smi'

function monitorVram(pid) {
  let current = null, peak = null, samples = 0
  let allocated = null, processPeak = null, processSamples = 0
  const memory = spawn(smi, ['-i', '0', '--query-compute-apps=pid,used_gpu_memory',
    '--format=csv,noheader,nounits', '--loop-ms=300'], { stdio: ['ignore', 'pipe', 'inherit'] })
  createInterface({ input: memory.stdout }).on('line', line => {
    const [owner, mib] = line.split(',').map(Number)
    if (owner !== pid || !Number.isFinite(mib)) return
    allocated = mib
    processPeak = Math.max(processPeak ?? 0, mib)
    processSamples++
  })
  const watcher = spawn(smi, ['-i', '0', '--query-gpu=memory.used',
    '--format=csv,noheader,nounits', '--loop-ms=200'], { stdio: ['ignore', 'pipe', 'inherit'] })
  createInterface({ input: watcher.stdout }).on('line', line => {
    if (!/^\d+$/.test(line.trim())) return
    current = Number(line)
    peak = Math.max(peak ?? 0, current)
    samples++
  })
  function read() {
    const status = readFileSync('/proc/' + pid + '/status', 'utf8')
    const mem = Object.fromEntries([...status.matchAll(/^(VmRSS|VmHWM|VmSwap):\s+(\d+)/gm)]
      .map(([, k, v]) => [k + '_kib', +v]))
    return {
      vram_mib: current,
      vram_peak_mib: peak,
      vram_samples: samples,
      process_vram_mib: allocated,
      process_peak_mib: processPeak,
      process_samples: processSamples,
      ...mem
    }
  }
  return { read, close: () => { watcher.kill(); memory.kill() } }
}

async function openKvEngine({ kv, production = false, maxSeq = 122880 }) {
  assert(['int8', 'int4'].includes(kv), `Unsupported --kv mode: ${kv}`)
  const binary = production ? productionBinary : defaultBinary
  const trunk = models + '/qwen4-heretic-v3-gsq/qwen4_heretic_v3_gsq_iq3xxs.q4iq'
  const ple = assets + '/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf'
  const draft = assets + '/dflash2_q4.q4iq'
  const mask = local + '/qwen4_cjk_mask.bin'
  const sizes = [trunk, ple, draft, mask].map(p => statSync(p).size)
  assert.deepEqual(sizes, [15040642368, 11520258240, 421546496, 31040])
  const binary_sha256 = sha256(readFileSync(binary))
  const host = admission()
  const args = [
    '--model', trunk,
    '--ple-gguf', ple,
    '--ple-io', host.ple_io,
    '--dflash', draft,
    '--max-seq', String(maxSeq),
    '--kv', kv,
    '--stop-ids', '248044,248046',
    '--prefix-cache-min-tokens', '4096',
    '--mode', 'serve',
    '--ban-mask', mask
  ]
  const loadStart = performance.now()
  const p = spawn(binary, args, {
    stdio: ['pipe', 'pipe', 'inherit'],
    env: { PATH: '/usr/bin', HOME: home, LD_LIBRARY_PATH: '/opt/cuda/lib64' }
  })
  const closed = new Promise(resolve => p.once('close', resolve))
  let failure
  p.on('error', e => { failure = e })
  p.stdin.on('error', e => { failure = e })
  const lines = createInterface({ input: p.stdout })[Symbol.asyncIterator]()
  async function next() {
    const line = await lines.next()
    if (line.done) throw failure ?? Error('Engine exited, code ' + p.exitCode)
    return line.value
  }
  const telemetry = monitorVram(p.pid)
  async function close() {
    telemetry.close()
    p.stdin.end()
    const kill = setTimeout(() => p.kill('SIGKILL'), 5000)
    await closed
    clearTimeout(kill)
  }
  const timeout = () => setTimeout(() => p.kill('SIGKILL'), 300000)
  let id = 0
  async function run(ids, max, { bridge = false, reset = true } = {}) {
    assert(Number.isInteger(max) && max >= 1 && max <= 8192 && ids.length + max + 8 <= maxSeq)
    const req = ++id
    const options = production ? '-' : 'bridge=' + Number(bridge) + ';metrics=1;reset=' + Number(reset)
    const timer = timeout()
    const start = performance.now()
    try {
      p.stdin.write('SREQ ' + req + ' ' + max + ' ' + options + ' ' + ids.join(',') + '\n')
      const res = await response(next, req, ids.length, { bridge, reset, production }, start)
      const prefill_tps = res.prefill_ms > 0 ? (res.evaluated * 1000) / res.prefill_ms : null
      return { req, ...res, prefill_tps, ...telemetry.read() }
    } finally {
      clearTimeout(timer)
    }
  }
  const startupTimer = timeout()
  try {
    const startup = []
    for (;;) {
      const line = await next()
      if (line === 'READY') break
      startup.push(line)
    }
    return {
      meta: { ...host, kv, production, maxSeq, binary, binary_sha256, args, startup, load_ms: performance.now() - loadStart, loaded: telemetry.read() },
      run,
      close
    }
  } catch (e) {
    await close()
    throw e
  } finally {
    clearTimeout(startupTimer)
  }
}

// Build a deterministic PLACE multi-key haystack at target token length with 3 keys at 10%, 50%, 90% depth.
export function buildPlaceCase(targetTokens, position) {
  assert(['question_first', 'question_last'].includes(position))
  const tag = `${targetTokens}_${position === 'question_first' ? 'QF' : 'QL'}`
  const keys = {
    k10: `ALPHA-${targetTokens}-10-7391`,
    k50: `BETA-${targetTokens}-50-4826`,
    k90: `GAMMA-${targetTokens}-90-9153`
  }
  const question =
    'Extract the exact values of KEY_ALPHA, KEY_BETA, and KEY_GAMMA from the audit log. ' +
    'Output ONLY a single line in the exact format: KEY_ALPHA|KEY_BETA|KEY_GAMMA with no spaces, labels, or extra text.'

  const needle10 = `\n[AUDIT-KEY-10] KEY_ALPHA=${keys.k10}\n`
  const needle50 = `\n[AUDIT-KEY-50] KEY_BETA=${keys.k50}\n`
  const needle90 = `\n[AUDIT-KEY-90] KEY_GAMMA=${keys.k90}\n`

  const fillerLine = i =>
    `Log entry ${i}: routine checkpoint verified storage partition integrity and latency within nominal bounds.\n`
  const sampleChunk = Array.from({ length: 16 }, (_, i) => fillerLine(i)).join('')
  const tokensPerLine = tokenize(sampleChunk).length / 16

  // Estimate total filler lines needed, leaving headroom for needles + question + chat template (~128 tokens).
  const overheadTokens = tokenize(question + needle10 + needle50 + needle90).length + 128
  const fillerBudget = Math.max(100, targetTokens - overheadTokens)
  const totalLines = Math.max(20, Math.floor(fillerBudget / tokensPerLine))
  const i10 = Math.floor(totalLines * 0.10)
  const i50 = Math.floor(totalLines * 0.50)
  const i90 = Math.floor(totalLines * 0.90)

  const parts = []
  for (let i = 0; i < totalLines; i++) {
    if (i === i10) parts.push(needle10)
    if (i === i50) parts.push(needle50)
    if (i === i90) parts.push(needle90)
    parts.push(fillerLine(i))
  }
  const haystack = parts.join('')
  const content = position === 'question_first'
    ? `${question}\n\n--- BEGIN AUDIT LOG ---\n${haystack}--- END AUDIT LOG ---`
    : `--- BEGIN AUDIT LOG ---\n${haystack}--- END AUDIT LOG ---\n\n${question}`

  const messages = [{ role: 'user', content }]
  const ids = prompt(messages, [])
  const expected = `${keys.k10}|${keys.k50}|${keys.k90}`
  return { tag, targetTokens, position, keys, expected, ids, max: 64 }
}

export function evaluatePlace(text, keys, expected) {
  const clean = text.trim()
  const k10_ok = clean.includes(keys.k10)
  const k50_ok = clean.includes(keys.k50)
  const k90_ok = clean.includes(keys.k90)
  const keys_matched = Number(k10_ok) + Number(k50_ok) + Number(k90_ok)
  const exact_3of3 = keys_matched === 3
  const exact_format = clean === expected
  return { k10_ok, k50_ok, k90_ok, keys_matched, exact_3of3, exact_format }
}

async function main() {
  const { values: v } = parseArgs({
    options: {
      gpu: { type: 'boolean' },
      out: { type: 'string' },
      kv: { type: 'string', default: 'both' },
      lengths: { type: 'string', default: '32768,65536,112640' },
      positions: { type: 'string', default: 'question_first,question_last' },
      production: { type: 'boolean', default: false }
    }
  })
  assert(v.gpu && v.out?.endsWith('.jsonl'), 'Requires --gpu --out NEW.jsonl')
  assert(['both', 'int8', 'int4'].includes(v.kv), '--kv must be both|int8|int4')
  const kvModes = v.kv === 'both' ? ['int8', 'int4'] : [v.kv]
  const lengths = v.lengths.split(',').map(s => Number(s.trim())).filter(Number.isFinite)
  const positions = v.positions.split(',').map(s => s.trim()).filter(Boolean)
  assert(lengths.length > 0 && positions.length > 0)

  const fd = openSync(v.out, 'wx', 0o600)
  const started = performance.now()
  let rows = 0
  const emit = row => { writeSync(fd, JSON.stringify(row) + '\n'); rows++ }

  try {
    emit({
      type: 'meta',
      candidate: 'cand3_kv_place',
      timestamp: new Date().toISOString(),
      kv_modes: kvModes,
      lengths,
      positions,
      depths: [0.1, 0.5, 0.9],
      production: v.production
    })

    for (const kv of kvModes) {
      let engine
      try {
        engine = await openKvEngine({ kv, production: v.production })
        emit({ type: 'engine_loaded', kv, ...engine.meta })
        for (const targetTokens of lengths) {
          for (const position of positions) {
            const c = buildPlaceCase(targetTokens, position)
            const t0 = performance.now()
            const res = await engine.run(c.ids, c.max, { bridge: false, reset: true })
            const total_ms = performance.now() - t0
            const text = decode(res.ids).trim()
            const score = evaluatePlace(text, c.keys, c.expected)
            emit({
              type: 'cand3_place',
              kv,
              tag: c.tag,
              target_tokens: targetTokens,
              actual_tokens: c.ids.length,
              position,
              prompt_sha256: sha256(c.ids.join(',')),
              expected_sha256: sha256(c.expected),
              ...res,
              ...score,
              total_ms
            })
          }
        }
      } finally {
        if (engine) await engine.close()
      }
    }
    emit({ type: 'end', rows, elapsed_ms: performance.now() - started })
  } finally {
    closeSync(fd)
  }
}

if (import.meta.main) await main()
