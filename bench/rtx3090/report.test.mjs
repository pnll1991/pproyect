import { test } from 'node:test'
import assert from 'node:assert/strict'
import { report } from './report.mjs'

const sample = (opts={}) => ({
  type:'sample', case:'recall1', mode:'base', rep:1, turn:1, pass:1, last:true, final:true,
  ok:true, recall:false, reset:true, prompt_sha256:'a', max:16, input:100, cached:0,
  evaluated:100, lcp:0, ids:[21,22,248046], out:3, finish:'stop',
  total_ms:10, engine_ms:8, prepare_ms:1, prefill_ms:4, decode_ms:2,
  ttft_ms:5, ttft_total_ms:6, verify_tokens:8, omitted:0, refs:0, removed_bytes:0,
  deferred:0, flushed:0, vram_mib:800, vram_peak_mib:850,
  ...opts
})

test('recovery wall, overhead, answer time and token accounting precede the median',() => {
  const lines = [
    {type:'meta',reps:3}, sample({type:'warmup'}), sample({type:'dry'}), sample({type:'pi'}),
    sample({final:false,ok:null,recall:true,omitted:1,refs:1,removed_bytes:92}),
    sample({pass:2,reset:false,prompt_sha256:'b',input:200,lcp:100,cached:80,evaluated:120,
      omitted:1,refs:1,removed_bytes:92,total_ms:30,engine_ms:27,vram_mib:920,vram_peak_mib:940}),
    sample({rep:2,total_ms:14}), sample({rep:3,total_ms:11,ok:false}), {type:'end'}
  ]
  const r = report(lines)
  const s = r.cases.recall1.base, a = s.reps[0]
  assert.equal(r.meta.samples,4)
  assert.equal(r.meta.vram_peak_mib,940)
  assert.equal(s.median.total_ms,14)
  assert.equal(s.turns,3)
  assert.equal(s.turns_ok,2)
  assert.equal(s.task_ok,2)
  assert.equal(a.total_ms,40)
  assert.equal(a.overhead_ms,5)
  assert.equal(a.answer_ttft_ms,16)
  assert.equal(a.ttft_ms,10)
  assert.equal(a.turn_wall_p95_ms,40)
  assert.equal(a.verify_tokens,16)
  assert.equal(a.prefill_ms,8)
  assert.equal(a.lcp_fraction,100/300)
  assert.equal(a.cache_fraction,80/300)
  assert.equal(a.evaluated_fraction,220/300)
  assert.equal(a.total_tps,150)
  assert.equal(a.final_tps,75)
  assert.equal(a.decode_tps,1000)
  assert.equal(a.omitted,2)
  assert.equal(a.peak_omitted,1)
  assert.equal(a.recalls,1)
  assert.equal(a.recall_followup_ms,30)
  assert.equal(a.vram_mib,920)
})

test('parity checks IDs, EOS reason and every prior prompt, ignoring row order across modes',() => {
  const seq = mode => [sample({mode,last:false}),sample({mode,turn:2,reset:false,prompt_sha256:'b'})]
  const bridge = seq('bridge'), all = seq('all')
  bridge[0].ids[1] = 33
  bridge[1].finish = 'length'
  all[0].prompt_sha256 = 'changed'
  const p = report([...bridge,...all,...seq('base'),...seq('both')]).parity.recall1
  assert.equal(p.base_bridge.exact,false)
  assert.equal(p.base_bridge.same_ids,1)
  assert.equal(p.base_bridge.same_finish,1)
  assert.equal(p.base_bridge.equal,0)
  assert.equal(p.base_bridge.differences[0].first_id_difference,1)
  assert.equal(p.both_all.unmatched,2)
  assert.equal(p.both_all.compared,0)
  assert.equal(p.both_all.exact,false)
})

test('one production reference can cover multiple matched repetitions without invented counters',() => {
  const ref = sample({verify_tokens:undefined,decode_ms:undefined,decode_tps:340})
  const rows = [sample(),sample({rep:2}),sample({mode:'bridge'}),sample({mode:'bridge',rep:2})]
  const r = report(rows,[{type:'meta',production:true},ref])
  assert.equal(r.parity.recall1.production_base.equal,2)
  assert.equal(r.parity.recall1.production_bridge.exact,true)
  assert.equal(r.cases.recall1.production.median.verify_tokens,null)
  assert.equal(r.cases.recall1.production.median.decode_tps,340)
  assert.equal(r.cases.recall1.production.median.bridge_hit_rate,null)
  assert.equal(r.parity.recall1.base_bridge.exact,true)
})

test('shield reuse can exceed previous-prompt LCP, and counters use totals',() => {
  const s = opts => sample({case:'probe4095',mode:'bridge',input:10000,evaluated:10000,
    bridge_attempts:4,bridge_hits:2,bridge_useful:1,bridge_rejected:1,bridge_partial:1, ...opts})
  const rows = [
    s({last:false}),
    s({last:false,reset:false,turn:2,shielded:true,saved_shield_toks:4100,input:4095,evaluated:4095,
      lcp:2,prompt_sha256:'other',bridge_attempts:8,bridge_hits:4,flushed:5}),
    s({turn:3,reset:false,cached:8192,evaluated:1808,lcp:2,lcp_first:10000})
  ]
  const r = report(rows)
  const q = r.probes.probe4095.bridge[0], m = r.cases.probe4095.bridge.median
  assert.equal(q.same_prompt,true)
  assert.equal(q.b.shielded,true)
  assert.equal(q.reused_fraction,8192/10000)
  assert.equal(q.a2.lcp_first,10000)
  assert.equal(m.cached_minus_lcp,8188)
  assert.equal(m.bridge_hit_rate,.5)
  assert.equal(m.bridge_useful_rate,3/8)
  assert.equal(m.bridge_rejected,3)
  assert.equal(m.flush_events,1)
  assert.equal(m.flushed,5)
})

test('incomplete trajectories are explicit, corrupt or duplicated requests fail',() => {
  const r = report([sample({last:false})])
  assert.equal(r.meta.closed,false)
  assert.equal(r.meta.incomplete.length,1)
  assert.equal(Object.keys(r.cases).length,0)
  assert.throws(() => report([sample({out:4})]),/token count/)
  assert.throws(() => report([sample({evaluated:2})]),/prompt accounting/)
  assert.throws(() => report([sample(),sample()]),/Duplicate/)
})
test('Pi verification charges summary, recovery and final answer once per branch',()=>{
  const part=(pass,phase,extra={})=>sample({type:'pi',case:'compact3',mode:'tc',pass,phase,final:false,...extra})
  const r=report([part(1,'query'),part(2,'query',{final:true,trajectory_ms:91,
    ok:true,decision_ok:true,correct_source:true,intact:3,refs:3,literal:true})])
  const group=r.pi.compact3.tc
  assert.equal(group.ok,1)
  assert.equal(group.intact,3)
  assert.equal(group.median.calls,2)
  assert.equal(group.median.trajectory_ms,91)
  const failed=report([part(1,'summarize'),part(2,'incomplete',{final:true,ok:false,trajectory_ms:90})])
  assert.equal(failed.pi.compact3.tc.summary_failed,1)
  assert.equal(failed.pi.compact3.tc.median.calls,1)
})
