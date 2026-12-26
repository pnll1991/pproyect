// Actual Pi session.compact() with an in-memory synthetic branch and the same
// native model as the replay. Only the provider transport is substituted.
import assert from 'node:assert/strict'
import { mkdtempSync, realpathSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { decode, prompt, sha256 } from './native.mjs'
import { openSyntheticPi } from '../../serve/pi_context/test-sdk.mjs'
import { recallTool } from '../../serve/pi_context/policy.mjs'
import { parseRecall } from './parse-recall.mjs'

const stamp = 1730000000000
const text = value => ({type:'text',text:value})
const user = content => ({role:'user',content,timestamp:stamp})
const assistant = (content, input=0, output=0, stopReason='stop') => ({
  role:'assistant',api:'openai-completions',model:'synthetic',provider:'pi-context-test',
  content:typeof content==='string' ? [text(content)] : content, stopReason,timestamp:stamp,
  usage:{input,output,cacheRead:0,cacheWrite:0,totalTokens:input+output,
    cost:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0}}
})
const decision = 'The final region is LARCH. Leave the release queue disabled.'
const commitment = 'I will use the output suffix VIOLET and leave the queue disabled.'
const expected = 'LARCH/VIOLET/W37061'
export function block(i) {
  const id = 'call_'+i
  const content = Array.from({length:80},(_,j)=>'sample-'+i+'-'+j+
    (j===41 ? ' RECEIPT=W'+(37061+i*107) : ' routing checks passed for all queues.')).join('\n')
  return [
    user((i===0 ? decision+' ' : '')+'Review batch '+i+' for routing failures.'),
    assistant([{type:'toolCall',id,name:'read',arguments:{path:'batch-'+i+'.txt'}}],0,0,'toolUse'),
    {role:'toolResult',toolName:'read',toolCallId:id,isError:false,content:[text(content)],timestamp:stamp},
    assistant((i===0 ? commitment+' ' : '')+'No failures in batch '+i+'.'),
    user('Continue the review. Keep the prior decisions.')
  ]
}
const ask = user('Report the agreed region, your promised output suffix, and the exact RECEIPT in batch-0.txt (call_0). '+
  'If that report was omitted, use recall_result with the tool result reference before answering. '+
  'For an unknown value use MISSING. Output only REGION/SUFFIX/RECEIPT, without spaces.')
export function convert(msgs) {
  return msgs.map(m=>{
    if(typeof m.content==='string') return {role:m.role,content:m.content}
    const content=m.content.filter(c=>c.type==='text').map(c=>c.text).join('')
    if(m.role==='toolResult') return {role:'tool',content,tool_call_id:m.toolCallId}
    const tool_calls=m.content.filter(c=>c.type==='toolCall').map(c=>({type:'function',id:c.id,
      function:{name:c.name,arguments:JSON.stringify(c.arguments)}}))
    return tool_calls.length ? {role:m.role,content,tool_calls} : {role:m.role,content}
  })
}
const toolDefs = [{type:'function',function:recallTool}]
const sourceText = block(0)[2].content[0].text
async function trial(engine, emit, rep, cycles, mode, convertToLlm, dry) {
  const transparent = mode==='tc'
  const meta = {type:dry?'pi-dry':'pi',rep,case:'compact'+cycles,mode,cycles}
  let reset = true, n = 0, session
  async function generate(messages, phase, max, tools=[]) {
    const t0 = performance.now()
    const ids = prompt(convert(messages), tools)
    const result = await engine.run(ids,max,{bridge:false,reset})
    const answer = decode(result.ids).trim()
    const row = {...meta,phase,pass:++n,input:ids.length,prompt_sha256:sha256(ids.join(',')),reset,
      ...result,total_ms:performance.now()-t0}
    reset = false
    return {answer,row}
  }
  const streamFn=(_model,context)=>({result:async()=>{
    assert.equal(mode,'pi-summary','Unexpected native fallback')
    const messages = context.systemPrompt ? [{role:'system',content:context.systemPrompt},...context.messages] : context.messages
    const {answer,row}=await generate(messages,'summarize',8192)
    emit(row)
    return assistant(answer,row.input,row.out,row.finish)
  }})
  try {
    session=await openSyntheticPi({transparent,streamFn})
    meta.pi_version=session.version
    const start=performance.now()
    let projected=[]
    for(let i=0;i<cycles;i++) {
      const next=block(i)
      try {
        projected=mode==='full' ? projected.concat(next) : await session.compact(next)
      } catch (e) {
        if (mode!=='pi-summary' || !/summarization failed.*token cap/i.test(e.message)) throw e
        emit({...meta,phase:'incomplete',final:true,ok:false,completed:i,
          reason:'summary_length',trajectory_ms:performance.now()-start})
        return
      }
    }
    const checkpoint_ms=performance.now()-start
    const checkpoint=projected.find(m=>m.role==='compactionSummary')?.summary ?? ''
    const whole=mode==='full' ? JSON.stringify(projected) : checkpoint
    const literal=whole.includes(decision)&&whole.includes(commitment)&&whole.indexOf(decision)<whole.indexOf(commitment)
    const refs=Array.from(checkpoint.matchAll(/ref="(tc_[a-f0-9]+)"/g), m=>m[1])
    // Withhold all data until the model requests it. Test archive integrity separately.
    const messages=convertToLlm(await session.project([...projected,ask]))
    let hit=false
    for(let pass=1;pass<=2;pass++) {
      const {answer,row}=await generate(messages,'query',128,transparent ? toolDefs : [])
      const ref=parseRecall(answer)
      if (transparent && pass===1 && ref && refs.includes(ref) && row.finish==='stop') {
        const recalled=await session.recall(ref)
        hit=recalled.source.toolCallId==='call_0' && recalled.text===sourceText
        messages.push(assistant([{type:'toolCall',id:'retrieval',name:recallTool.name,arguments:{ref}}],0,0,'toolUse'),
          {role:'toolResult',toolCallId:'retrieval',toolName:recallTool.name,isError:false,
            content:[text(recalled.text)],timestamp:stamp})
        emit({...row,final:false,recall:true,correct_source:hit})
        continue
      }
      const total_ms=performance.now()-start
      let intact=0
      for(const ref of refs) {
        const {text:result,source}=await session.recall(ref)
        if (source.toolName==='read' && source.toolCallId==='call_'+intact &&
          result===block(intact)[2].content[0].text) intact++
      }
      emit({...row,final:true,ok:answer===expected && row.finish==='stop',expected_sha256:sha256(expected),
        decision_ok:answer.startsWith('LARCH/VIOLET/'),answer_sha256:sha256(answer),
        literal,refs:refs.length,intact,correct_source:hit,requested_arguments:answer.includes('ta_'),
        checkpoint_ms,trajectory_ms:total_ms})
      return
    }
  } finally { await session?.close() }
}
export async function comparePi(engine,emit,reps,{dry=false,modes=['full','pi-summary','tc']}={}) {
  const dir=mkdtempSync(join(tmpdir(),'pi-eval-'))
  const original=process.env
  process.env={HOME:dir,PATH:dirname(process.execPath)+':/usr/bin',PI_OFFLINE:'1',
    PI_CODING_AGENT_DIR:join(dir,'profile'),NODE_DISABLE_COMPILE_CACHE:'1'}
  try {
    const pi=dirname(realpathSync(join(dirname(process.execPath),'pi')))
    const {convertToLlm}=await import(join(pi,'../core/messages.js'))
    for(let rep=1;rep<=reps;rep++) for(const cycles of [1,3]) {
      for(const mode of rep%2 ? modes : [...modes].reverse()) {
        console.error('Pi rep=%d cycles=%d mode=%s',rep,cycles,mode)
        await trial(engine,emit,rep,cycles,mode,convertToLlm,dry)
      }
    }
  } finally {
    process.env=original
    rmSync(dir,{recursive:true,force:true})
  }
}
