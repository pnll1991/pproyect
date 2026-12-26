import {test} from 'node:test'
import assert from 'node:assert/strict'
import {waitForSlot,verifyOutput} from './queue.mjs'

function guard(sequence,limit=30000) {
  const checks=[]
  let clock=0
  const signal=new AbortController().signal
  const waiting=waitForSlot(limit,()=>{
    const item=sequence.shift()
    if(!item) throw Error('Occupied')
    return {ram_kib:item}
  },check=>checks.push(check),signal,()=>clock,async ms=>{clock+=ms})
  return {checks,waiting}
}

test('admission needs three consecutive checks after compute and RAM contention',async()=>{
  const ok=9_000_000
  const {waiting,checks}=guard([ok,ok,0,ok,6_100_000,ok,ok,ok])
  const {remaining}=await waiting
  assert.deepEqual(checks.map(c=>c.streak),[1,2,0,1,0,1,2,3])
  assert.equal(remaining,9000)
  await assert.rejects(guard([],1000).waiting,/exhausted/)
})
test('incomplete provider and native evidence cannot advance the queue',()=>{
  const head={type:'meta',gpu:true,production:false,reps:3,pi_compare:true}
  const samples=[head,{type:'sample'},{type:'pi'}]
  const encode=rows=>rows.map(r=>JSON.stringify(r)).join('\n')
  assert.throws(()=>verifyOutput('native',encode(samples)))
  verifyOutput('native',encode(samples.concat({type:'end',rows:3})))
  const smoke=JSON.stringify({results:[1,2,3],metrics:Array(3).fill({bridge_enabled:true})})
  assert.throws(()=>verifyOutput('pi-base',smoke))
  verifyOutput('pi-all',smoke)
})
