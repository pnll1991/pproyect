import { test } from 'node:test'
import assert from 'node:assert/strict'
import { comparePi } from './pi-compare.mjs'
import { tokenize, decode } from './native.mjs'
import { isolatedSources } from '../../serve/pi-isolated.mjs'

test('isolated Pi forwards the flag only inside its private adapter',()=>{
  for (const on of [true,false]) {
    const {server,engine}=isolatedSources(on)
    assert(!server.includes('listen(18041'))
    assert(engine.includes("PPROYECT_DRAFT_BRIDGE:'"+Number(on)+"'"))
    assert(engine.includes('metrics=1'))
  }
})
test('native summary transport and literal branch use the installed Pi SDK, not a mock checkpoint',async()=>{
  const rows=[]
  await comparePi({run:async(input,max)=>{
    const contents=decode(input)
    const ref=contents.match(/ref="(tc_[a-f0-9]+)"/)?.[1]
    const value=max===8192 ? 'Synthetic summary, result unavailable.' :
      ref && !contents.includes('RECEIPT=W37061') ?
      '<tool_call><function=recall_result><parameter=ref>'+ref+'</parameter></function></tool_call>' :
      contents.includes('RECEIPT=W37061') ? 'LARCH/VIOLET/W37061' : 'MISSING'
    const ids=tokenize(value)
    return {ids,finish:'stop',out:ids.length}
  }},r=>rows.push(r),1,{dry:true})
  assert(rows.every(r=>r.type==='pi-dry'))
  assert.equal(rows.filter(r=>r.phase==='summarize').length,4)
  assert.equal(rows.filter(r=>r.final).length,6)
  for(const row of rows.filter(r=>r.final)) {
    assert.equal(row.ok,row.mode!=='pi-summary')
    assert.equal(row.literal,row.mode!=='pi-summary')
    if (row.mode==='tc') {
      assert.equal(row.intact,row.cycles)
      assert(row.correct_source)
    }
  }
})
