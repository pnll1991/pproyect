// Real CLI -> OpenAI adapter -> SREQ in a memory-only Pi session.
import assert from 'node:assert/strict'
import { createInterface } from 'node:readline'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { fileURLToPath } from 'node:url'
import { writeFileSync, existsSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { fixture } from './cases.mjs'
import { sha256, admission } from './native.mjs'

const {values:v}=parseArgs({options:{gpu:{type:'boolean'},out:{type:'string'},base:{type:'boolean'}}})
assert(v.gpu && v.out && !existsSync(v.out), 'Requires --gpu --out NEW.json')
const flags = v.base ? [] : ['--transparent-compact','--stable-history','--draft-bridge']
const [edit] = fixture('edit-ts')
const prefix = fixture('prefix')[0].messages[0].content
const tasks = [
  ['region',prefix+'\nOutput only the final region.','OAK'],
  ['region-again','Repeat just the region, no punctuation.','OAK'],
  ['edit-ts',edit.messages[0].content,edit.expected]
]
const launcher = fileURLToPath(new URL('../../serve/pi-isolated.mjs',import.meta.url))
const {gpu,driver,vram_free_mib}=admission()
const cli=spawn(process.execPath,[launcher,'--rpc',...flags],{stdio:['pipe','pipe','pipe']})
const closed=once(cli,'close')
const timer=setTimeout(()=>cli.kill(),360000)
const send = command => cli.stdin.write(JSON.stringify(command)+'\n')
const metrics=[], results=[]
createInterface({input:cli.stderr}).on('line',line=>{
  if (line.startsWith('METRICS ')) metrics.push(JSON.parse(line.slice(line.indexOf('{'))))
  else if (line.startsWith('[SERVE]') || line.startsWith('[PREFIX]')) console.error(line)
})
const started=performance.now()
let start,first,answer,finish,retries
function next() {
  first=answer=finish=undefined
  retries=0
  start=performance.now()
  send({type:'prompt',message:tasks[results.length][1]})
}
let ready=false
try {
  send({type:'get_state'})
  for await (const line of createInterface({input:cli.stdout})) {
    const event=JSON.parse(line)
    if (event.type==='response') {
      assert(event.success,'Unsuccessful RPC command '+event.command)
      if (event.command==='get_state') {
        assert.equal(event.data.model.id,'qwen4-35b-a3b-local')
        assert.equal(event.data.model.provider,'pproyect')
        assert(!event.data.sessionFile && event.data.messageCount===0)
        ready=true
        next()
      }
    }
    if (event.type==='auto_retry_start') retries++
    if (event.assistantMessageEvent?.type==='text_delta') first??=performance.now()
    if (event.type==='message_end' && event.message.role==='assistant') {
      answer=event.message.content.filter(t=>t.type==='text').map(t=>t.text).join('').trim()
      finish=event.message.stopReason
    }
    if(event.type==='agent_settled') {
      assert(!event.aborted && typeof answer==='string')
      const [name,request,expected]=tasks[results.length]
      const data={name,finish,retries,ok:answer===expected && finish==='stop',input_sha256:sha256(request),
        expected_sha256:sha256(expected),output_sha256:sha256(answer),
        visible_ms:first==null?null:first-start,total_ms:performance.now()-start}
      results.push(data)
      console.error(name,finish,data.ok,Math.round(data.total_ms)+' ms')
      if (results.length===tasks.length) { cli.stdin.end(); break }
      next()
    }
  }
  const [code]=await closed
  assert(ready && code===0 && results.length===tasks.length,'Pi session incomplete')
  assert(metrics.length>=tasks.length && metrics.every(m=>m.bridge_enabled===!v.base))
  writeFileSync(v.out,JSON.stringify({gpu,driver,vram_free_mib,flags,results,metrics,
    wall_ms:performance.now()-started},null,2)+'\n',{flag:'wx',mode:0o600})
} finally {
  clearTimeout(timer)
  if (cli.exitCode===null) cli.kill()
  await closed
}
