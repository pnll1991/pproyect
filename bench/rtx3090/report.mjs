// node bench/rtx3090/report.mjs results.jsonl [production.jsonl]
// Offline. Each sample is one SREQ. Never pool per-request rates across cases.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { isDeepStrictEqual } from 'node:util'

const totals = [
  'input','lcp','cached','evaluated','out','verify_tokens',
  'prepare_ms','ttft_ms','ttft_total_ms','prefill_ms','decode_ms','engine_ms','total_ms',
  'dflash_rounds','dflash_proposed','dflash_accepted',
  'lookup_rounds','lookup_proposed','lookup_accepted',
  'bridge_attempts','bridge_hits','bridge_useful','bridge_rejected','bridge_partial',
  'bridge_proposed','bridge_accepted','bridge_beyond_dflash',
  'omitted','removed_bytes','refs','deferred','flushed'
]

const sum = (a, key) => a.every(r => Number.isFinite(r[key])) ?
  a.reduce((s,r) => s + r[key], 0) : null
const peak = (a, key) => {
  const nums = a.map(r => r[key]).filter(Number.isFinite)
  return nums.length ? Math.max(...nums) : null
}
const ratio = (a,b,scale=1) => Number.isFinite(a) && b > 0 ? scale*a/b : null
function quantile(values,p) {
  if (!values.length || !values.every(Number.isFinite)) return null
  const sorted = values.toSorted((a,b) => a-b)
  const pos = p*(sorted.length-1), i = Math.floor(pos)
  return sorted[i] + (pos-i)*(sorted[Math.ceil(pos)]-sorted[i])
}

function aggregate(rows) {
  const s = Object.fromEntries(totals.map(k => [k,sum(rows,k)]))
  const answers = rows.filter(r => r.final)
  const ttft = [], wall = []
  let spent = 0
  for (const r of rows) {
    // A recovery request is not an answer. Charge its full duration before
    // the next request's first answer token, and both requests to turn wall.
    if (r.final) {
      ttft.push(spent + r.ttft_total_ms)
      wall.push(spent + r.total_ms)
      spent = 0
    } else spent += r.total_ms
  }
  const turns_ok = answers.filter(r => r.ok).length
  const final_out = sum(answers, 'out')
  return {
    ...s, calls:rows.length, turns:answers.length, turns_ok,
    turn_accuracy:ratio(turns_ok,answers.length), task_ok: Number(turns_ok === answers.length),
    last_ok:Number(answers.at(-1).ok), final_out,
    lcp_fraction:ratio(s.lcp,s.input), cache_fraction:ratio(s.cached,s.input),
    evaluated_fraction:ratio(s.evaluated,s.input),
    // lcp is against the previous request. A shielded A-B-A can restore A
    // even when the common prefix with B is short. Report the signed gap.
    cached_minus_lcp:s.cached - s.lcp,
    verify_per_out:ratio(s.verify_tokens,s.out),
    total_tps:ratio(s.out,s.total_ms,1000), final_tps:ratio(final_out,s.total_ms,1000),
    prefill_tps:ratio(s.evaluated,s.prefill_ms,1000),
    decode_tps:s.decode_ms === null && rows.length === 1 ? rows[0].decode_tps :
      ratio(s.out-rows.length,s.decode_ms,1000),
    overhead_ms:s.total_ms-s.engine_ms,
    answer_ttft_ms:ttft.reduce((a,b)=>a+b,0),
    turn_ttft_p50_ms:quantile(ttft,.5), turn_ttft_p95_ms:quantile(ttft,.95),
    turn_wall_p50_ms:quantile(wall,.5), turn_wall_p95_ms:quantile(wall,.95),
    bridge_hit_rate:ratio(s.bridge_hits,s.bridge_attempts),
    bridge_useful_rate:ratio(s.bridge_useful,s.bridge_hits),
    bridge_acceptance:ratio(s.bridge_accepted,s.bridge_proposed),
    lookup_acceptance:ratio(s.lookup_accepted,s.lookup_proposed),
    dflash_acceptance:ratio(s.dflash_accepted,s.dflash_proposed),
    // Omission counts above are per projection and can repeat across passes.
    peak_omitted:peak(rows,'omitted'), peak_deferred:peak(rows,'deferred'),
    last_omitted:rows.at(-1).omitted, last_removed_bytes:rows.at(-1).removed_bytes,
    flush_events:rows.filter(r => r.flushed > 0).length,
    recalls:rows.filter(r => r.recall).length, invalid_calls:rows.filter(r => r.invalid_call).length,
    recall_call_ms:sum(rows.filter(r => r.recall),'total_ms'),
    recall_followup_ms:sum(rows.filter(r => r.pass > 1),'total_ms'),
    length_ends:rows.filter(r => r.finish === 'length').length,
    // Peak for this group uses the latest GPU-wide sample at each request end.
    // vram_peak_mib is cumulative for the entire process and belongs in meta.
    vram_mib:peak(rows,'vram_mib'), process_vram_mib:peak(rows,'process_vram_mib'),
    rss_kib:peak(rows,'VmRSS_kib'), swap_kib:peak(rows,'VmSwap_kib')
  }
}

function summary(byRep) {
  const reps = Object.entries(byRep).map(([rep,rows]) => ({rep:Number(rep),...aggregate(rows)}))
  const fields = Object.keys(reps[0]).filter(k => k !== 'rep')
  const median = Object.fromEntries(fields.map(k => [k,quantile(reps.map(r => r[k]),.5)]))
  return { reps, median, turns:sum(reps,'turns'), turns_ok:sum(reps,'turns_ok'),
    task_count:reps.length, task_ok:sum(reps,'task_ok'), last_ok:sum(reps,'last_ok') }
}

// Compare the same turn and pass only if *all* prompts up through that point
// match. Once the path differs, later cache state is no longer controlled.
function compare(left, right, production = false) {
  const refs = Object.keys(left)
  const reuse = production && refs.length === 1
  const stat = { compared:0, same_ids:0, same_finish:0, equal:0, unmatched:0, differences:[] }
  const reps = reuse ? Object.keys(right) : new Set([...refs,...Object.keys(right)])
  for (const rep of reps) {
    const ref = reuse ? refs[0] : rep
    const a = left[ref] ?? [], b = right[rep] ?? []
    const size = Math.max(a.length,b.length)
    for (let i=0; i<size; i++) {
      const x = a[i], y = b[i]
      const where = {rep:+rep,reference_rep:+ref,turn:(x ?? y).turn,pass:(x ?? y).pass}
      if (!x || !y || ['turn','pass','prompt_sha256','max','reset'].some(k => x[k] !== y[k])) {
        stat.unmatched += size-i
        stat.differences.push({...where,reason:x && y ? 'trajectory' : 'missing', skipped:size-i})
        break
      }
      stat.compared++
      const ids = isDeepStrictEqual(x.ids,y.ids)
      const finish = x.finish === y.finish
      stat.same_ids += Number(ids)
      stat.same_finish += Number(finish)
      stat.equal += Number(ids && finish)
      if (!ids || !finish) {
        let first = 0
        while (first < x.ids.length && x.ids[first] === y.ids[first]) first++
        stat.differences.push({...where,reason:'output',first_id_difference:ids ? null : first,
          reference_finish:x.finish,finish:y.finish})
      }
    }
  }
  stat.mismatch = stat.compared - stat.equal
  stat.exact = stat.compared > 0 && !stat.unmatched && !stat.mismatch
  return stat
}

function probeRows(byRep) {
  const fields = ['input','cached','evaluated','lcp','lcp_first','shielded','saved_shield_toks',
    'ttft_ms','prefill_ms','total_ms','ok']
  const snapshot = row => Object.fromEntries(fields.map(k => [k,row[k] ?? null]))
  return Object.entries(byRep).map(([rep,[a,b,a2]]) => ({
    rep:+rep, a:snapshot(a), b:snapshot(b), a2:snapshot(a2),
    same_prompt:a.prompt_sha256 === a2.prompt_sha256,
    same_ids:isDeepStrictEqual(a.ids,a2.ids), same_finish:a.finish === a2.finish,
    reused_fraction:ratio(a2.cached,a2.input)
  }))
}

function dataset(lines, control=false) {
  const samples = lines.filter(r => r.type === 'sample')
  const info = lines.find(r => r.type === 'meta') ?? {}
  if (control && info.production === false) throw Error('Expected a production control file')
  const {timestamp,gpu,driver,production,ple_io,binary_sha256,adapter_sha256,tokenizer_sha256,reps} = info
  const meta = { timestamp,gpu,driver,production,ple_io,binary_sha256,adapter_sha256,tokenizer_sha256,reps,
    closed:lines.at(-1)?.type === 'end', samples:samples.length,
    vram_peak_mib:peak(lines,'vram_peak_mib'), process_peak_mib:peak(lines,'process_peak_mib'), incomplete:[] }
  const groups = new Map()
  for (const r of samples) {
    assert.equal(r.cached+r.evaluated,r.input,'Invalid prompt accounting')
    assert.equal(r.ids.length,r.out,'Invalid token count')
    assert(r.prompt_sha256 && ['length','stop'].includes(r.finish),'Invalid sample')
    if (control) assert.equal(r.mode,'base','Unexpected mode in production control')
    const key = JSON.stringify([r.case,r.mode,r.rep])
    if (!groups.has(key)) groups.set(key,[])
    groups.get(key).push(r)
  }
  const cases = Object.create(null)
  for (const rows of groups.values()) {
    const {case:name,mode,rep} = rows[0]
    let turn = 1, pass = 1
    for (const r of rows) {
      assert(r.turn === turn && r.pass === pass,'Duplicate or missing request in ' + name)
      assert(r.final ? typeof r.ok === 'boolean' : r.recall,'Missing final status')
      if (r.final) { turn++; pass=1 }
      else pass++
    }
    if (!rows.at(-1).last || !rows.at(-1).final) {
      meta.incomplete.push({case:name,mode,rep})
      continue
    }
    const bucket = cases[name] ??= Object.create(null)
    const series = bucket[mode] ??= Object.create(null)
    series[rep] = rows
  }
  return {meta,cases}
}

function piReport(results, meta) {
  const output = Object.create(null)
  const samples = results.filter(r=>r.type==='pi')
  for (const rows of Map.groupBy(samples,r=>JSON.stringify([r.case,r.mode,r.rep])).values()) {
    const {case:name,mode,rep}=rows[0]
    const last=rows.at(-1)
    if (!last.final) {
      meta.incomplete.push({case:name,mode,rep})
      continue
    }
    const measured=rows.filter(r=>r.phase!=='incomplete')
    assert(rows.filter(r=>r.final).length===1 && measured.length && measured.every((r,i)=>
      r.ids.length===r.out && r.input===r.evaluated+r.cached && r.pass===i+1),'Invalid Pi trajectory')
    const series=output[name] ??= Object.create(null)
    const group=series[mode] ??= {reps:[],median:{},ok:0,literal:0,decision_ok:0,recall_ok:0,
      refs:0,intact:0,summary_failed:0}
    for (const key of ['ok','literal','decision_ok']) group[key]+=Number(!!last[key])
    group.recall_ok+=Number(!!last.correct_source)
    group.refs+=last.refs??0
    group.intact+=last.intact??0
    group.summary_failed+=Number(last.phase==='incomplete')
    const totals=['input','evaluated','cached','out','prefill_ms','decode_ms','verify_tokens']
    const data=Object.fromEntries(totals.map(k=>[k,sum(measured,k)]))
    group.reps.push({rep,...data,calls:measured.length,
      summary_calls:measured.filter(r=>r.phase==='summarize').length,
      summary_tokens:sum(measured.filter(r=>r.phase==='summarize'),'out'),
      checkpoint_ms:last.checkpoint_ms??null,trajectory_ms:last.trajectory_ms,
      decode_tps:ratio(data.out-measured.length,data.decode_ms,1000),
      query_ttft_ms:last.ttft_ms??null, process_vram_mib:peak(measured,'process_vram_mib')})
  }
  for (const series of Object.values(output)) for (const g of Object.values(series)) {
    for (const k of Object.keys(g.reps[0])) if (k!=='rep') g.median[k]=quantile(g.reps.map(r=>r[k]),.5)
  }
  return output
}

export function report(results, control) {
  const run = dataset(results)
  const prod = control ? dataset(control,true) : null
  const cases = Object.create(null), parity = Object.create(null), probes = Object.create(null)
  for (const [name,modes] of Object.entries(run.cases)) {
    const production = prod?.cases[name]?.base
    if (production) modes.production = production
    cases[name] = Object.fromEntries(Object.entries(modes).map(([k,series]) => [k,summary(series)]))
    const pairs = [['base','bridge'],['both','all'],['production','base'],['production','bridge']]
    const matched = pairs.filter(([a,b]) => modes[a] && modes[b])
    if (matched.length) parity[name] = Object.fromEntries(matched.map(([a,b]) =>
      [a+'_'+b,compare(modes[a],modes[b],a === 'production')]))
    if (/^probe409[567]$/.test(name)) {
      probes[name] = Object.fromEntries(Object.entries(modes).map(([k,series]) => [k,probeRows(series)]))
    }
  }
  return {meta:run.meta,control:prod?.meta,cases,parity,probes,pi:piReport(results,run.meta)}
}

const read = path => readFileSync(path,'utf8').split(/\r?\n/).filter(s => s.trim()).map(s => JSON.parse(s))
if (import.meta.main) {
  const args = process.argv.slice(2)
  assert(args.length === 1 || args.length === 2,'node report.mjs results.jsonl [production.jsonl]')
  console.log(JSON.stringify(report(...args.map(read)),null,2))
}
