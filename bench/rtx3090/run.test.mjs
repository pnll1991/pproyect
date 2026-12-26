// CPU only. Uses the pinned Pi adapter and synthetic data. No GPU admission.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { decode, prompt, response, tokenize } from './native.mjs'
import { parseRecall, trajectory } from './run.mjs'
import { fixture } from './cases.mjs'

async function dry(name, mode, refs = new Map()) {
  const rows = []
  await trajectory(null, row => rows.push(row), name, mode, 1, refs)
  assert(rows.every(r => r.type === 'dry' && r.total_ms == null && r.ok !== false))
  assert.deepEqual(rows.filter(r => r.reset).map(r => r.turn), [1])
  return rows
}

test('pinned Pi prompt, tool specials, UTF-8 and EOS handling', () => {
  const ids = prompt([{role:'user', content:'ñandú'}],[])
  assert.deepEqual(ids, [248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,
    248045,846,198,5476,429,6445,248046,198,248045,74455,198,248068,248069])
  const text = 'Δ <tool_call>test</tool_call> 🧪'
  assert.equal(decode([...tokenize(text),248046]), text)
})

test('SREQ tracks EOS, timing, prompt accounting and IDs in both binaries', async () => {
  const metrics = JSON.stringify({bridge_enabled:true,cached:2048,evaluated:17,out:3})
  const parse = (lines, opts) => response(async () => lines.shift(), 7, 2065, opts, performance.now())
  const lines = ['PRG 7 2065 2065','TOK 7 11','TOK 7 13,248046','METRICS 7 ' + metrics,
    'END 7 stop 2048 17 1.7 2.1 1.3']
  const result = await parse([...lines],{bridge:true})
  assert.deepEqual(result.ids,[11,13,248046])
  assert.equal(result.chunks,2)
  assert.equal(result.decode_tps,2.1)
  assert(result.engine_ms >= result.ttft_ms)
  const prod = await parse(['TOK 7 248046','END 7 stop 0 2065 170 0.0 1.0'],{production:true,bridge:false,reset:true})
  assert.equal(prod.prefill_ms,170)
  await assert.rejects(parse([...lines],{bridge:true, reset:true}),/Unexpected warm prefix/)
  await assert.rejects(parse([...lines],{bridge:false}),/METRICS/)
  await assert.rejects(parse(['TOK 6 11'],{}),/protocol/)
  await assert.rejects(parse(['ERR 7 invalid_options'],{}),/protocol/)
})

test('literal edits change exactly the designated declarations', async () => {
  for (const name of ['edit-ts','edit-rs','edit-many']) {
    const [{messages,expected,max}] = fixture(name)
    const before = messages[0].content.split('\n\n')[1]
    assert.equal(expected.replace(/^(?:pub|export) /gm,''),before)
    assert.equal(expected.match(/^(?:pub|export) /gm).length, name === 'edit-many' ? 6 : 1)
    assert(tokenize(expected).length < max)
    const refs = new Map()
    await dry(name,'base',refs)
    assert((await dry(name,'bridge',refs)).every(r => r.parity))
  }
})

test('zero, one and three omissions with a single in-session readback',async () => {
  for (const n of [1,3]) {
    const rows = await dry('recall' + n,'transparent')
    assert.deepEqual(rows.filter(r => r.pass === 1).map(r => r.refs),n === 1 ? [1] : [1,2,3])
    assert.equal(rows.at(-2).recall_source,'call-1')
    assert.equal(rows.at(-1).pass,2)
    assert(rows.at(-1).input > rows.at(-2).input)
    assert.equal(rows.at(-1).ok,true)
  }
  assert((await dry('absent','all')).every(r => !r.recall))
  assert((await dry('recall3','base')).every(r => !r.refs && !r.omitted))
  const ref = '<tool_call>{"name":"recall_result","arguments":{"ref":"tc_a4"}}</tool_call>'
  assert.equal(parseRecall(ref),'tc_a4')
  assert.equal(parseRecall(ref + ref),undefined)
  assert.equal(parseRecall(ref.replace('recall_result','other')),undefined)
})

test('immediate vs batched has the same endpoints, stable alone preserves the request',async () => {
  const now = await dry('prefix','immediate')
  const grouped = await dry('prefix','batched')
  assert.deepEqual(grouped.filter(r => r.flushed).map(r => [r.turn,r.flushed]),[[6,5],[11,5]])
  for (const i of [0,5,10]) assert.equal(now[i].prompt_sha256,grouped[i].prompt_sha256)
  assert(grouped.every(r => r.input >= 8192))
  assert(grouped.some((r,i) => r.lcp > now[i].lcp + 2048))
  const refs = new Map()
  await dry('prefix','base',refs)
  const stable = await dry('prefix','stable',refs)
  assert(stable.every(r => r.parity && !r.omitted && !r.deferred))
})

test('ABA probes straddle the native shield threshold exactly',async () => {
  for (const n of [4095,4096,4097]) {
    const [a,b,c] = await dry('probe' + n,'base')
    assert.equal(b.input,n)
    assert.equal(c.lcp_first,a.input)
    assert(c.lcp < 4096)
    assert.equal(c.prompt_sha256,a.prompt_sha256)
  }
})
