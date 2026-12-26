// Single, isolated 2x2 on the last canonical mixed request. No tool is executed.
// node bench/rtx3090/followup.mjs --gpu --out build/new-followup.jsonl
import assert from 'node:assert/strict'
import { closeSync, openSync, readFileSync, writeSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { createBenchmarkPolicy, recallTool } from '../../serve/pi_context/policy.mjs'
import { fixture } from './cases.mjs'
import { decode, openEngine, prompt, sha256 } from './native.mjs'
import { parseRecall } from './parse-recall.mjs'

const seed = 'rtx3090/mixed'
const schema = [{type:'function',function:recallTool}]
const retry = {role:'system',content:'Your previous tool call was invalid or incomplete. Either emit one complete, valid tool call matching the declared schema, or answer directly in plain text.'}

// Pin the pure response parser only. Excludes the key loader, model and HTTP
// service. The retry is gated by the adapter itself, including malformed XML.
const source = readFileSync(process.env.HOME+'/.local/share/pproyect-pi/server.mjs','utf8')
const fragment = source.slice(source.indexOf('const EMPTY_TOOL_FALLBACK'),source.indexOf('function normEffort('))
const parserHash = sha256(fragment)
assert.equal(parserHash,'cfb1ff11e25d6789b9b21223f12be1aca763c7899b117eb5f71ca30b9b090a18')
assert(source.includes("const retryMessages=[...q.messages,{role:'system',content:'"+retry.content+"'}]"))
const {toolOutput} = await import('data:text/javascript;base64,'+
  Buffer.from("import {randomUUID} from 'node:crypto'\n"+fragment).toString('base64'))

function classify(result, tools, refs, expected) {
  const text = decode(result.ids).trim()
  const parsed = tools.length ? toolOutput(text,tools,result.finish) : {content:text}
  const attempted = /<tool_call>|<function=|<parameter=/.test(text)
  const recoverable = tools.length > 0 && refs.includes(parseRecall(text)) && result.finish === 'stop'
  const ok = result.finish === 'stop' && text === expected
  const adapter_ok = !parsed.tool_calls && result.finish === 'stop' && parsed.content?.trim() === expected
  const classification = ok ? 'exact' :
    attempted && /\bread_report\b/.test(text) ? 'read_report' :
    recoverable ? 'valid_recall' : attempted ? 'other_invalid_call' :
    result.finish === 'length' ? 'truncated' : text.length ? 'other_text' : 'empty'
  return {ok,adapter_ok,classification,invalid_call:attempted && !recoverable,
    adapter_retry:parsed._retry === true}
}

const cells = [
  ['base',false,false], ['full_schema',false,true],
  ['omitted_no_schema',true,false], ['transparent',true,true]
]

export async function block(engine, emit, transfer = false) {
  const mixed = fixture('mixed').at(-1)
  const item = transfer ? fixture('edit-rs')[0] : mixed
  const history = transfer ? mixed.messages.slice(0,-1).concat(item.messages) : mixed.messages
  for (const [mode,transparent,withSchema] of cells) {
    const tools = withSchema ? schema : []
    const p = createBenchmarkPolicy({transparent,keepRecent:2,batchSize:5,minBytes:512},seed)
    let messages, stats, elapsed = 0
    for (let pass=1; pass<=2; pass++) {
      const reset = pass === 1
      const start = performance.now()
      if (reset) ({messages,stats} = p.project(history))
      // Exactly the projected request, plus one instruction. The failed reply
      // is not appended, and the second request keeps the warm prefix.
      const ids = prompt(reset ? messages : messages.concat(retry),tools)
      const prepare_ms = performance.now()-start
      const result = await engine.run(ids,item.max,{bridge:false,reset})
      const verdict = classify(result,tools,stats.refs,item.expected)
      const repeat = reset && withSchema && verdict.adapter_retry
      const total_ms = performance.now()-start
      elapsed += total_ms
      emit({type:'followup',case:transfer ? 'mixed-rs' : 'mixed',mode,rep:1,pass,reset,
        schema:withSchema,transparent,omitted:stats.omitted,removed_bytes:stats.removedBytes,
        input:ids.length,max:item.max,prompt_sha256:sha256(ids.join(',')),expected_sha256:sha256(item.expected),
        ...result,...verdict,retry:!reset,final:!repeat,prepare_ms,total_ms,trajectory_ms:elapsed,
        ttft_total_ms:prepare_ms+result.ttft_ms,total_tps:result.out*1000/total_ms})
      if (!repeat) break
    }
  }
}

async function main() {
  const {values:v} = parseArgs({options:{gpu:{type:'boolean'},out:{type:'string'}}})
  assert(v.gpu && v.out?.endsWith('.jsonl'),'Requires --gpu --out NEW.jsonl')
  const fd = openSync(v.out,'wx',0o600)
  const started = performance.now()
  let engine, rows = 0
  function emit(row) {
    writeSync(fd,JSON.stringify(row)+'\n')
    rows++
  }
  try {
    engine = await openEngine()
    const {gpu,driver,ple_io,binary_sha256,adapter_sha256,tokenizer_sha256,load_ms} = engine.meta
    const files = ['./followup.mjs','./cases.mjs','./native.mjs','./parse-recall.mjs','../../serve/pi_context/policy.mjs']
    emit({type:'meta',timestamp:new Date().toISOString(),seed,gpu,driver,ple_io,binary_sha256,
      adapter_sha256,tokenizer_sha256,parser_sha256:parserHash,retry_sha256:sha256(retry.content),
      hashes:Object.fromEntries(files.map(f=>[f,sha256(readFileSync(new URL(f,import.meta.url)))])),
      load_ms,reps:1,bridge:false,reasoning_effort:'off'})
    const warmup = fixture('edit-ts')[0]
    const input = prompt(warmup.messages,[])
    emit({type:'warmup',input:input.length,...await engine.run(input,warmup.max,{bridge:false,reset:true})})
    const before = performance.now()
    await block(engine,emit)
    const block_ms = performance.now()-before
    // Start a complete transfer block only if the first four cells plus 25%
    // and a shutdown margin fit the two-minute target. No partial matrix.
    const transfer = performance.now()-started + 1.25*block_ms < 114000
    if (transfer) await block(engine,emit,true)
    emit({type:'end',rows,block_ms,transfer,elapsed_ms:performance.now()-started})
  } finally {
    if (engine) await engine.close()
    closeSync(fd)
  }
}
if (import.meta.main) await main()
