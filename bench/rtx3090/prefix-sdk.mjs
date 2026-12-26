// Actual Pi extension and installed tokenizer. No GPU, generator or simulated
// timing. Prefix lengths are potential reuse, never counted as KV hits.
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { openSyntheticPi } from '../../serve/pi_context/test-sdk.mjs'
import { recallTool } from '../../serve/pi_context/policy.mjs'
import { fixture } from './cases.mjs'
import { convert } from './pi-compare.mjs'
import { prompt, sha256 } from './native.mjs'

function toPi(m,i) {
  const text={type:'text',text:m.content}
  if (m.role==='tool') return {role:'toolResult',toolName:'read_report',toolCallId:m.tool_call_id,
    content:[text],timestamp:i,isError:false}
  if (m.role==='assistant') return {role:m.role,timestamp:i,stopReason:m.tool_calls?'toolUse':'stop',
    content:m.tool_calls?.map(c=>({id:c.id,type:'toolCall',name:c.function.name,
      arguments:JSON.parse(c.function.arguments)})) ?? [text]}
  return {...m,timestamp:i}
}
const dir=mkdtempSync(join(tmpdir(),'pi-prefix-'))
process.env={HOME:dir,PI_CODING_AGENT_DIR:join(dir,'profile'),PI_OFFLINE:'1',PATH:dirname(process.execPath)}
globalThis.fetch=()=>{throw Error('Unexpected network request')}
try {
  const base=[]
  for (const mode of ['base','stable','transparent','both']) {
    const transparent=['transparent','both'].includes(mode)
    const stable=['stable','both'].includes(mode)
    const tools=transparent ? [{type:'function',function:recallTool}] : []
    const pi=await openSyntheticPi({transparent,stable})
    try {
      let prior=[]
      for (const [index,{messages}] of fixture('prefix').entries()) {
        const projected=await pi.project(messages.map(toPi))
        const input=prompt(convert(projected),tools)
        let lcp=0
        while(lcp<prior.length && input[lcp]===prior[lcp]) ++lcp
        const digest=sha256(input.join(','))
        if(mode==='base') base.push(digest)
        if(mode==='stable') assert.equal(digest,base[index])
        let recovered=0
        for (const [i,result] of projected.entries()) {
          if(result.role!=='toolResult') continue
          const ref=result.content[0].text.match(/ref="(tc_[a-f0-9]+)"/)?.[1]
          if(!ref) continue
          const found=await pi.recall(ref)
          assert.equal(found.text,messages[i].content)
          assert.equal(found.source.toolCallId,messages[i].tool_call_id)
          recovered++
        }
        const expected=transparent ? (stable?Math.floor(index/5)*5:index) : 0
        assert.equal(recovered,expected)
        console.log(JSON.stringify({type:'prefix-sdk',pi:pi.version,mode,turn:index+1,
          input:input.length,lcp,nonshared:input.length-lcp,recovered,sha256:digest}))
        prior=input
      }
    } finally { await pi.close() }
  }
} finally { rmSync(dir,{recursive:true,force:true}) }
