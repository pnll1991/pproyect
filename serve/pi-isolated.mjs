// Run unmodified Pi and a private copy of its reviewed local adapter.
// One ephemeral loopback listener, no credentials or persistent state from the user.
import assert from 'node:assert/strict'
import { fork, spawn } from 'node:child_process'
import { once } from 'node:events'
import { createHash, randomBytes } from 'node:crypto'
import { mkdtempSync, readFileSync, writeFileSync, rmSync, realpathSync, symlinkSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { tmpdir } from 'node:os'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { createInterface } from 'node:readline'

const home = process.env.HOME
const extension = fileURLToPath(new URL('./pi_context/index.js', import.meta.url))
const binary = fileURLToPath(new URL('../build/qwen4_fast_iq_bridge', import.meta.url))
const model = 'qwen4-35b-a3b-local'
const hashes = {
  'engine.mjs':'846dd8c8e328ed86a3d888e817d78ca27c34c53af5fc47a96c8a1edf3e29a032',
  'server.mjs':'5c167f682a48323447ceb3d96bd4f16a1acbc98b890754c4dee9772fc8a45413'
}
function reviewed(file) {
  const code = readFileSync(join(home, '.local/share/pproyect-pi', file),'utf8')
  assert.equal(createHash('sha256').update(code).digest('hex'),hashes[file],
    'The installed Pi adapter changed. Review it before updating the local pin.')
  return code
}
function substitute(code, before, after) {
  assert.equal(code.split(before).length,2)
  return code.replace(before, () => after)
}

export function isolatedSources(bridge) {
  // Keep the renderer, tokenizer, tool parser, retries and two-pass logic.
  let engine = substitute(reviewed('engine.mjs'), "process.env.HOME+'/Projects/pproyect/third_party/qwen4_fast/qwen4_fast_iq'",
    "new URL('./qwen4_fast_iq',import.meta.url).pathname")
  engine = substitute(engine,"LD_LIBRARY_PATH:'/opt/cuda/lib64'",
    "LD_LIBRARY_PATH:'/opt/cuda/lib64',PPROYECT_DRAFT_BRIDGE:'" + Number(bridge) + "'")
  engine = substitute(engine,"+' - '+passIds", "+' metrics=1 '+passIds")
  engine = substitute(engine,"const [tag,key,val]=(await next()).split(' ')",
    "const line=await next();if(line.startsWith('METRICS '))console.error(line);const [tag,key,val]=line.split(' ')")
  engine += '\nexport {stop}\n'
  const server = "import {stop} from './engine.mjs'\n" +
    substitute(reviewed('server.mjs'),"server.listen(18041,'127.0.0.1')",`
      let closing=false
      async function shutdown(){
        if(closing) return
        closing=true
        server.close()
        server.closeAllConnections()
        await stop()
        process.exit(0)
      }
      process.once('disconnect',shutdown)
      process.on('SIGTERM',shutdown)
      process.on('SIGINT',shutdown)
      server.listen(0,'127.0.0.1',()=>process.send(server.address().port))
    `)
  return {engine,server}
}

async function main() {
  const {values:v} = parseArgs({options:{
    'transparent-compact':{type:'boolean'}, 'stable-history':{type:'boolean'},
    'draft-bridge':{type:'boolean'}, check:{type:'boolean'}, rpc:{type:'boolean'},
    prompt:{type:'string'}
  }})
  assert.equal(Number(!!v.check)+Number(!!v.rpc)+Number(!!v.prompt),1,
    'Use --check (no GPU), --rpc, or --prompt "..."')
  const flags = ['transparent-compact','stable-history'].filter(k=>v[k]).map(k=>'--'+k)
  const {engine,server} = isolatedSources(!!v['draft-bridge'])
  const cli = realpathSync(process.env.PI_BIN || join(dirname(process.execPath),'pi'))
  if (!v.check) {
    const {admission} = await import('../bench/rtx3090/native.mjs')
    admission()
  }
  const dir = mkdtempSync(join(tmpdir(),'pproyect-pi-'))
  const put = (name,data) => writeFileSync(join(dir,name),data,{mode:0o600,flag:'wx'})
  const key = randomBytes(32).toString('hex')
  const env = { PATH:dirname(process.execPath)+':/usr/bin', NODE_DISABLE_COMPILE_CACHE:'1', LC_ALL:'C.UTF-8' }
  let child, adapter, closed, stopped
  const stop = () => { child?.kill(); adapter?.kill() }
  process.on('SIGINT',stop)
  process.on('SIGTERM',stop)
  try {
    put('engine.mjs',engine)
    put('server.mjs',server)
    put('local.key',key)
    symlinkSync(realpathSync(binary),join(dir,'qwen4_fast_iq'))
    adapter = fork(join(dir,'server.mjs'),[],{
      cwd:dir,execArgv:[],env:{...env,HOME:home},stdio:['ignore','ignore','inherit','ipc']
    })
    stopped = once(adapter,'exit')
    const [port] = await Promise.race([once(adapter,'message',{signal:AbortSignal.timeout(15000)}),stopped.then(()=>[])])
    assert(Number.isInteger(port) && port > 0 && port < 65536,'Adapter did not start')
    const baseUrl='http://127.0.0.1:'+port+'/v1'
    const response=await fetch(baseUrl+'/models',{headers:{Authorization:'Bearer '+key},
      redirect:'error',signal:AbortSignal.timeout(5000)})
    assert(response.ok && (await response.json()).data.some(m=>m.id===model),'Local model unavailable')
    put('models.json',JSON.stringify({providers:{pproyect:{
      baseUrl,api:'openai-completions',apiKey:key,
      models:[{id:model,name:'Qwen4 local isolated',reasoning:false,input:['text'],
        contextWindow:122880,maxTokens:8192}]
    }}}))
    const args = [cli,'--offline','--no-session','--no-mcp','--no-extensions','--no-context-files',
      '--no-prompt-templates','--no-themes','--no-skills','--no-builtin-tools',
      '--provider','pproyect','--model',model,'--thinking','off','-e',extension,...flags,
      ...(v.prompt ? ['--print'] : ['--mode','rpc'])]
    child = spawn(process.execPath,args,{cwd:dir,env:{...env,HOME:dir,PI_CODING_AGENT_DIR:dir},
      stdio:v.rpc ? 'inherit' : ['pipe',v.check?'pipe':'inherit','inherit']})
    closed = once(child,'exit')
    if (v.prompt) child.stdin.end(v.prompt)
    if (v.check) {
      const lines = createInterface({input:child.stdout})[Symbol.asyncIterator]()
      child.stdin.write('{"type":"get_state"}\n')
      const timer = setTimeout(stop,15000)
      try {
        const state = JSON.parse((await lines.next()).value)
        assert(state.success && state.data.model.id === model && state.data.model.provider === 'pproyect')
        assert(!state.data.sessionFile && !state.data.messageCount)
        console.log(JSON.stringify({model,flags,bridge:!!v['draft-bridge'],gpu:false,catalog:true,ready:true}))
      } finally { clearTimeout(timer); child.stdin.end() }
    }
    const [code] = await closed
    assert.equal(code,0,'Pi exited abnormally')
  } finally {
    stop()
    await Promise.allSettled([closed,stopped])
    rmSync(dir,{recursive:true,force:true})
    process.off('SIGINT',stop)
    process.off('SIGTERM',stop)
  }
}
if (import.meta.main) await main()
