// Native SREQ only. Importing this module reads Pi's tokenizer, never starts a model.
import assert from 'node:assert/strict'
import { spawn, spawnSync, execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync, statSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { createInterface } from 'node:readline'

export const sha256 = data => createHash('sha256').update(data).digest('hex')
const home = process.env.HOME
const models = home + '/bench-inkling/models'
const local = home + '/.local/share/pproyect-pi'
const assets = models + '/qwen4_iq_abliterated'
const tokenizer = assets + '/q4tok/tokenizer-compat/tokenizer.json'
// Pin the exact rendering + BPE code, excluding the launcher and service entirely.
// Abort on adapter drift before the import. No edits or temporary files in Pi.
const src = readFileSync(local + '/engine.mjs', 'utf8').split('export const modelIds=')[0]
const adapterHash = sha256(src)
assert.equal(adapterHash, 'bba80d53a3838a699c8ffa141f275e052c7d10cc4602c74847befa23609daf2b',
  'Changed Pi tokenizer/rendering. Review engine.mjs before updating this pin.')
const adapter = await import('data:text/javascript;base64,' +
  Buffer.from(src + '\nexport {prompt,tokenize,dec,rev}').toString('base64'))
export const { prompt, tokenize } = adapter
export function decode(ids) {
  // Pi leaves stop IDs unmapped. Retain all IDs, including EOS, in the JSONL.
  const text = ids.map(i => adapter.rev[i] || '').join('')
  return Buffer.from([...text].map(c => adapter.dec.get(c))).toString()
}

const defaultBinary = fileURLToPath(new URL('../../build/qwen4_fast_iq_bridge', import.meta.url))
const smi = '/usr/bin/nvidia-smi'
const cmd = (bin, args) => execFileSync(bin, args, { encoding: 'utf8', timeout: 5000 }).trim()
export function admission() {
  const free = cmd('/usr/bin/free', ['-h'])
  const ram_kib = Number(readFileSync('/proc/meminfo','utf8').match(/MemAvailable:\s+(\d+)/)[1])
  const active = spawnSync('/usr/bin/pgrep', ['-x','qwen4_fast.*|llama-server|maya-ik2|ollama|vllm|strata'])
  assert.equal(active.status, 1, 'Another engine is resident, or pgrep failed')
  const [gpu, driver, available, used] = cmd(smi, ['-i','0',
    '--query-gpu=name,driver_version,memory.free,memory.used', '--format=csv,noheader,nounits']).split(', ')
  const compute = cmd(smi, ['-i','0','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'])
  for (const row of compute.split('\n').filter(Boolean)) {
    const [pid, mib] = row.split(', ').map(Number)
    assert(Number.isSafeInteger(pid) && Number.isFinite(mib), 'Cannot verify CUDA admission')
    if (mib < 256) continue
    const comm = readFileSync('/proc/' + pid + '/comm', 'utf8').trim()
    assert(['t3code','chromium'].includes(comm), 'Another CUDA workload is active')
  }
  assert.match(gpu, /RTX 3090\b/)
  assert(ram_kib >= 6000000 && Number(available) >= 19000,
    'Pi requires 6000000 KiB available RAM and 19000 MiB free VRAM')
  return { gpu, driver, ram_kib, free, vram_free_mib: +available, vram_used_mib: +used,
    ple_io: ram_kib >= 14 * 1024 * 1024 ? 'uva' : 'mmap' }
}

function config(binary) {
  const trunk = models + '/qwen4-heretic-v3-gsq/qwen4_heretic_v3_gsq_iq3xxs.q4iq'
  const ple = assets + '/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf'
  const draft = assets + '/dflash2_q4.q4iq'
  const mask = local + '/qwen4_cjk_mask.bin'
  const sizes = [trunk, ple, draft, mask].map(path => statSync(path).size)
  assert.deepEqual(sizes, [15040642368, 11520258240, 421546496, 31040])
  assert(statSync(binary).size < 128 * 1024 * 1024, 'Unexpected engine binary size')
  const binary_sha256 = sha256(readFileSync(binary))
  const host = admission()
  const args = ['--model', trunk, '--ple-gguf', ple, '--ple-io', host.ple_io,
    '--dflash', draft, '--max-seq', '122880', '--kv', 'int8', '--stop-ids', '248044,248046',
    '--prefix-cache-min-tokens', '4096', '--mode', 'serve', '--ban-mask', mask]
  return { ...host, binary, binary_sha256, args, sizes, adapter_sha256: adapterHash,
    tokenizer_sha256: sha256(readFileSync(tokenizer)), node: process.version }
}

// Separate process allocation from GPU-wide usage, which includes the desktop.
function monitor(pid) {
  let current = null, peak = null, samples = 0
  let allocated = null, processPeak = null, processSamples = 0
  const memory = spawn(smi, ['-i','0','--query-compute-apps=pid,used_gpu_memory',
    '--format=csv,noheader,nounits','--loop-ms=300'], {stdio:['ignore','pipe','inherit']})
  createInterface({input: memory.stdout}).on('line', line => {
    const [owner,mib] = line.split(',').map(Number)
    if (owner !== pid || !Number.isFinite(mib)) return
    allocated = mib
    processPeak = Math.max(processPeak ?? 0,mib)
    processSamples++
  })
  const watcher = spawn(smi, ['-i','0','--query-gpu=memory.used',
    '--format=csv,noheader,nounits','--loop-ms=200'], {stdio:['ignore','pipe','inherit']})
  createInterface({input: watcher.stdout}).on('line', line => {
    if (!/^\d+$/.test(line.trim())) return
    current = Number(line)
    peak = Math.max(peak ?? 0, current)
    samples++
  })
  function read() {
    const status = readFileSync('/proc/' + pid + '/status', 'utf8')
    const mem = Object.fromEntries([...status.matchAll(/^(VmRSS|VmHWM|VmSwap):\s+(\d+)/gm)]
      .map(([,key,v]) => [key + '_kib', +v]))
    return { vram_mib: current, vram_peak_mib: peak, vram_samples: samples,
      process_vram_mib: allocated, process_peak_mib: processPeak, process_samples: processSamples, ...mem }
  }
  return { read, close: () => { watcher.kill(); memory.kill() } }
}

export async function response(next, id, input, {bridge, reset, production}, t0) {
  const ids = []
  let metrics, ttft_ms, chunks = 0
  for (;;) {
    const line = await next()
    const [tag,key,val,...fields] = line.split(' ')
    if (tag === 'ERR' || +key !== id) throw Error('SREQ protocol error ' + line)
    if (tag === 'PRG') continue
    if (tag === 'TOK') {
      ttft_ms ??= performance.now() - t0
      chunks++
      ids.push(...val.split(',').map(Number))
    } else if (tag === 'METRICS') {
      metrics = JSON.parse(line.slice(line.indexOf('{')))
    } else if (tag === 'END') {
      const engine_ms = performance.now() - t0
      assert(['stop','length'].includes(val) && ids.length > 0 && ids.every(Number.isSafeInteger))
      if (production) {
        assert(!metrics && !bridge)
        metrics = {bridge_enabled:false, cached:+fields[0], evaluated:+fields[1], prefill_ms:+fields[2], out:ids.length}
      }
      assert(metrics && metrics.bridge_enabled === bridge, 'Missing or incorrect METRICS')
      assert.equal(metrics.out, ids.length)
      assert.equal(metrics.cached + metrics.evaluated, input)
      assert.equal(metrics.cached, +fields[0])
      assert.equal(metrics.evaluated, +fields[1])
      if (reset) assert.equal(metrics.cached, 0, 'Unexpected warm prefix on reset')
      return { ...metrics, ids, finish: val, ttft_ms, engine_ms, chunks, decode_tps: +fields[3] }
    } else throw Error('Unexpected SREQ response ' + line)
  }
}

export async function openEngine(binary = defaultBinary, production = false) {
  if (production) binary = fileURLToPath(new URL('../../third_party/qwen4_fast/qwen4_fast_iq', import.meta.url))
  const meta = config(binary)
  meta.production = production
  const load = performance.now()
  const p = spawn(binary, meta.args, { stdio: ['pipe','pipe','inherit'],
    env:{PATH:'/usr/bin', HOME: home, LD_LIBRARY_PATH:'/opt/cuda/lib64'} })
  const closed = new Promise(resolve => p.once('close', resolve))
  let failure
  p.on('error', e => { failure = e })
  p.stdin.on('error', e => { failure = e })
  const lines = createInterface({input:p.stdout})[Symbol.asyncIterator]()
  async function next() {
    const line = await lines.next()
    if (line.done) throw failure ?? Error('Engine exited, code ' + p.exitCode)
    return line.value
  }
  const telemetry = monitor(p.pid)
  async function close() {
    telemetry.close()
    p.stdin.end()
    const kill = setTimeout(() => p.kill('SIGKILL'), 5000)
    await closed
    clearTimeout(kill)
  }
  const timeout = () => setTimeout(() => p.kill('SIGKILL'), 240000)
  let id = 0
  async function run(ids, max, {bridge = false, reset = false} = {}) {
    assert(Number.isInteger(max) && max >= 1 && max <= 8192 && ids.length + max + 8 <= 122880)
    const req = ++id
    const options = production ? '-' : 'bridge=' + Number(bridge) + ';metrics=1;reset=' + Number(reset)
    const timer = timeout()
    const start = performance.now()
    try {
      p.stdin.write('SREQ ' + req + ' ' + max + ' ' + options + ' ' + ids.join(',') + '\n')
      const result = await response(next, req, ids.length, {bridge,reset,production}, start)
      return { req, ...result, ...telemetry.read() }
    } finally { clearTimeout(timer) }
  }
  const startup = timeout()
  try {
    meta.startup = []
    for (;;) {
      const line = await next()
      if (line === 'READY') break
      meta.startup.push(line)
    }
    meta.load_ms = performance.now() - load
    meta.loaded = telemetry.read()
    return { meta, run, close }
  } catch (e) {
    await close()
    throw e
  } finally { clearTimeout(startup) }
}
