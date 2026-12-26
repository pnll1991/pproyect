// Inert unless --gpu is explicit. Run from the pproyect checkout.
// node bench/rtx3090/run.mjs --gpu --out build/test.jsonl --reps 1 --cases edit-ts,recall1
import assert from 'node:assert/strict'
import { openSync, closeSync, writeSync, readFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { createBenchmarkPolicy, recallTool } from '../../serve/pi_context/policy.mjs'
import { fixture, names, pair } from './cases.mjs'
import { decode, openEngine, prompt, sha256, tokenize } from './native.mjs'
import { parseRecall } from './parse-recall.mjs'
export {parseRecall}

const policy = { keepRecent:2, batchSize:5, minBytes:512 }
const modes = {
  base: {},
  transparent: {transparent:true},
  stable: {stable:true},
  bridge: {bridge:true},
  immediate: {truncate:true},
  batched: {truncate:true, stable:true},
  both: {transparent:true, stable:true},
  all: {transparent:true, stable:true, bridge:true}
}
const tools = [{type:'function', function:recallTool}]
const editLike = name => name.startsWith('edit-') || name === 'negative'
function defaults(name) {
  if (name.startsWith('probe')) return ['base']
  if (editLike(name)) return ['base','bridge','all']
  if (name === 'prefix') return Object.keys(modes)
  return ['base','transparent','stable','bridge','both','all']
}

function lcp(a,b) {
  let n = 0
  while (n < a.length && n < b.length && a[n] === b[n]) n++
  return n
}

// CPU transport to validate the workload and the complete recovery path.
// It never fabricates timing or GPU data. Its rows are always labelled dry.
function dryAnswer(item, name, finalTurn, pass, stats, p) {
  const ref = stats.refs.find(r => p.source(r)?.toolCallId === 'call-1')
  let text = item.expected
  if (pass === 1 && name.startsWith('recall') && finalTurn && ref)
    text = '<tool_call>\n<function=recall_result>\n<parameter=ref>\n' + ref + '\n</parameter>\n</function>\n</tool_call>'
  const ids = [...tokenize(text), 248046]
  assert(ids.length <= item.max)
  return {ids, out:ids.length, finish:'stop'}
}

export async function trajectory(engine, emit, name, mode, rep, references) {
  const {bridge = false, ...context} = modes[mode]
  const p = createBenchmarkPolicy({...policy, ...context}, 'rtx3090/' + name)
  const turns = fixture(name)
  const sessionTools = context.transparent && !editLike(name) && !name.startsWith('probe') ? tools : []
  let previous = [], first = []
  for (const [index, item] of turns.entries()) {
    let history = item.messages
    const last = index === turns.length - 1
    for (let pass = 1; pass <= 2; pass++) {
      const reset = index === 0 && pass === 1
      const t0 = performance.now()
      const {messages, stats} = p.project(history)
      const input = prompt(messages, sessionTools)
      const prepared = performance.now()
      const result = engine ? await engine.run(input, item.max, {bridge, reset}) :
        dryAnswer(item, name, last, pass, stats, p)
      const text = decode(result.ids).trim()
      const ref = parseRecall(text)
      const source = ref && p.source(ref)
      const restored = ref && p.recall(ref)
      const recall = restored !== undefined && pass === 1 && result.finish === 'stop'
      if (recall) {
        assert.equal(history[source.messageIndex].content, restored)
        history = history.concat(pair('recovery', recallTool.name, {ref}, restored))
      }
      const ok = recall ? null : result.finish === 'stop' && text === item.expected
      const elapsed = performance.now() - t0
      const prompt_sha256 = sha256(input.join(','))
      const key = [index,pass,prompt_sha256].join('/')
      const output = result.finish + '/' + result.ids.join(',')
      const reference = references.get(key)
      if (!reference) references.set(key,{mode,output})
      if (name.startsWith('probe') && index === 1) assert.equal(input.length, Number(name.slice(5)))
      if (name === 'prefix' || (name.startsWith('probe') && index !== 1)) assert(input.length >= 8192)
      const row = {
        type:engine ? 'sample' : 'dry', case:name, mode, rep, turn:index+1, pass, last, final:!recall,
        ok, recall, recall_source:source?.toolCallId ?? null,
        invalid_call:text.includes('<tool_call>') && !recall, reset,
        prompt_sha256, input:input.length, max:item.max, lcp:lcp(previous,input),
        lcp_first:lcp(first,input), expected_sha256:sha256(item.expected),
        omitted:stats.omitted, removed_bytes:stats.removedBytes, deferred:stats.deferred,
        flushed:stats.flushed, policy_reset:stats.reset, refs:stats.refs.length,
        parity_mode:reference?.mode ?? null, parity:reference ? reference.output === output : null,
        ...result
      }
      if (engine) Object.assign(row,{prepare_ms:prepared-t0, total_ms:elapsed,
        ttft_total_ms:prepared-t0+result.ttft_ms, total_tps:result.out*1000/elapsed})
      emit(row)
      if (reset) first = input
      previous = input
      if (!recall) break
    }
  }
}

function selection(value, valid) {
  if (!value) return
  const parsed = value.split(',')
  for (const s of parsed) assert(valid.includes(s), 'Unknown selection ' + s)
  assert.equal(parsed.length, new Set(parsed).size, 'Duplicate selection')
  return parsed
}

async function main() {
  const { values:v } = parseArgs({ options:{
    gpu:{type:'boolean'}, binary:{type:'string'}, out:{type:'string'}, reps:{type:'string'},
    cases:{type:'string'}, modes:{type:'string'}, 'pi-compare':{type:'boolean'}, production:{type:'boolean'}
  } })
  const reps = Number(v.reps ?? (v.gpu && !v.production ? 3 : 1))
  assert(Number.isSafeInteger(reps) && reps > 0)
  assert(!v.gpu || v.out, 'Use --out NEW.jsonl to keep GPU results')
  assert(!v['pi-compare'] || v.gpu, 'Pi comparison requires the native engine')
  assert(!v.production || (!v.binary && !v['pi-compare'] && !v.modes), 'Production supports base only')
  const choices = v.production ? ['edit-ts','edit-many','negative'] : names
  const cases = selection(v.cases, choices) ?? choices
  const selected = v.production ? ['base'] : selection(v.modes, Object.keys(modes))
  const schedule = Object.fromEntries(cases.map(name => [name, selected ?? defaults(name)]))
  const compare = v['pi-compare'] ? (await import('./pi-compare.mjs')).comparePi : null
  const fd = v.out ? openSync(v.out, 'wx', 0o600) : 1
  const started = performance.now()
  let rows = 0, engine
  function emit(row) {
    const serialized=JSON.stringify(row)
    writeSync(fd, (row.type==='meta'?serialized.replaceAll(process.env.HOME+'/', '~/'):serialized) + '\n')
    rows++
  }
  try {
    if (v.gpu) engine = await openEngine(v.binary, v.production)
    const sources = ['./native.mjs','./run.mjs','./cases.mjs','./parse-recall.mjs','../../serve/pi_context/policy.mjs']
    if (compare) sources.push('./pi-compare.mjs','../../serve/pi_context/test-sdk.mjs',
      '../../serve/pi_context/index.js','../../serve/pi_context/checkpoint.mjs')
    emit({ type:'meta', gpu:!!engine, timestamp:new Date().toISOString(), modes, policy, reps,
      schedule, pi_compare:!!compare, reasoning_effort:'off',
      hashes:Object.fromEntries(sources.map(file=>[file,sha256(readFileSync(new URL(file,import.meta.url)))])),
      ...engine?.meta })
    if (engine) {
      // Load verifier paths and long prefill outside the measured trajectories.
      const warmups = v.production ? [['edit-ts',false]] :
        [['edit-ts',false],['edit-ts',true],['probe4095',false]]
      for (const [name,bridge] of warmups) {
        const item = fixture(name)[0]
        const input = prompt(item.messages,[])
        emit({type:'warmup', case:name, input:input.length,
          ...await engine.run(input,item.max,{bridge,reset:true})})
      }
    }
    for (let rep=1; rep<=reps; rep++) {
      for (const [name,list] of Object.entries(schedule)) {
        const refs = new Map()
        // Counterbalance adjacent repetitions without moving individual turns.
        const order = rep % 2 === 1 ? list : [...list].reverse()
        for (const mode of order) {
          console.error('rep=%d/%d case=%s mode=%s',rep,reps,name,mode)
          await trajectory(engine,emit,name,mode,rep,refs)
        }
      }
    }
    if (compare) await compare(engine,emit,reps)
    emit({type:'end', rows, elapsed_ms:performance.now()-started})
  } finally {
    if (engine) await engine.close()
    if (v.out) closeSync(fd)
  }
}
if (import.meta.main) await main()
