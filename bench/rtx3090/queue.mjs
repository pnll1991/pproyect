// Foreground, one-shot launcher. --help and imports never inspect the GPU.
import assert from 'node:assert/strict'
import { spawn, spawnSync } from 'node:child_process'
import { once } from 'node:events'
import { closeSync, mkdirSync, openSync, readFileSync, renameSync, writeFileSync, writeSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { parseArgs } from 'node:util'

const usage = `node bench/rtx3090/queue.mjs --wait-minutes N --dir NEW_DIRECTORY
One foreground run. N is the combined admission wait budget in whole minutes.
The parent directory must exist. Each child needs three successful checks over
six seconds, free VRAM >=19000 MiB and available RAM >=7048576 KiB.
Control, native (3 reps + Pi), Pi base, Pi all. Stop on the first process or
artifact failure. Stage limits are 10, 60, 10 and 10 minutes respectively.
Read status.json for the latest state and queue.jsonl for transitions.`

const stages = [
  ['control','run.mjs',['--production'],'control.jsonl',10],
  ['native','run.mjs',['--reps','3','--pi-compare'],'native.jsonl',60],
  ['pi-base','pi-e2e.mjs',['--base'],'pi-base.json',10],
  ['pi-all','pi-e2e.mjs',[],'pi-all.json',10]
]

export async function waitForSlot(budget, check, update, signal,
  now = () => performance.now(), pause = ms => sleep(ms,undefined,{signal})) {
  const deadline = now() + budget
  let streak = 0
  while (now() < deadline) {
    signal.throwIfAborted()
    let reason, host
    try {
      host = check()
      if (host.ram_kib < 6000000 + 1024*1024) reason = 'Insufficient RAM margin'
    } catch (e) {
      reason = e.message.split('\n')[0].slice(0,160) || 'Admission failed'
    }
    streak = reason ? 0 : streak + 1
    const remaining = Math.max(0,deadline-now())
    update({remaining,streak,reason})
    if (remaining && streak >= 3) return {remaining,host}
    await pause(Math.min(3000, remaining))
  }
  throw Error('Admission wait budget exhausted')
}

export function verifyOutput(name, text) {
  if (name === 'control' || name === 'native') {
    const rows = text.trimEnd().split('\n').map(line => JSON.parse(line))
    const head = rows[0], end = rows.at(-1)
    assert(head.type === 'meta' && head.gpu && head.production === (name === 'control'))
    assert(end.type === 'end' && end.rows === rows.length-1 && rows.some(r => r.type === 'sample'))
    if (name === 'native') assert(head.reps === 3 && head.pi_compare && rows.some(r => r.type === 'pi'))
  } else {
    const {results,metrics} = JSON.parse(text)
    assert(results.length === 3 && metrics.length >= results.length)
    assert(metrics.every(r => r.bridge_enabled === (name === 'pi-all')))
  }
}

function groupAlive(pid) {
  try { process.kill(-pid,0); return true }
  catch (e) { if (e.code === 'ESRCH') return false; throw e }
}

async function runStage([name,script,args,file,minutes],dir,signal,started) {
  signal.throwIfAborted()
  const output = join(dir,file)
  const log = openSync(join(dir,name+'.log'),'wx',0o600)
  let child
  try {
    // Separate process group for cancellation. Keep the parent attached and
    // wait for close plus any remaining descendants before the next stage.
    child = spawn(process.execPath,[join(import.meta.dirname,script),'--gpu',...args,'--out',output],
      {stdio:['ignore',log,log],detached:true})
  } finally { closeSync(log) }
  const closed = once(child,'close')
  let timedOut = false, hardStop
  function stop() {
    if (!child.pid || !groupAlive(child.pid)) return
    process.kill(-child.pid,'SIGTERM')
    hardStop ??= setTimeout(() => {
      if (groupAlive(child.pid)) process.kill(-child.pid,'SIGKILL')
    },5000)
  }
  const timer = setTimeout(() => { timedOut = true; stop() },minutes*60000)
  signal.addEventListener('abort', stop, {once:true})
  try {
    started({child_pid:child.pid,stage_limit_minutes:minutes})
    const [code,term] = await closed
    const deadline = performance.now()+12000
    while (groupAlive(child.pid)) {
      if (performance.now() > deadline) throw Error(name+' did not release its process group')
      await sleep(250)
    }
    signal.throwIfAborted()
    if (timedOut) throw Error(name+' exceeded its stage time limit')
    if (code !== 0) throw Error(name+' exited with '+(term ?? code))
    verifyOutput(name,readFileSync(output,'utf8'))
  } finally {
    clearTimeout(timer)
    clearTimeout(hardStop)
    signal.removeEventListener('abort',stop)
  }
}

async function main() {
  const {values:v} = parseArgs({options:{
    'wait-minutes':{type:'string'},dir:{type:'string'},help:{type:'boolean',short:'h'}
  }})
  if (v.help) return console.log(usage)
  const minutes = Number(v['wait-minutes'])
  assert(Number.isSafeInteger(minutes) && minutes > 0 && Number.isSafeInteger(minutes*60000) && v.dir,usage)
  const dir = resolve(v.dir)
  const stop = new AbortController()
  for (const sig of ['SIGINT','SIGTERM']) process.once(sig,() => stop.abort(Error(sig)))

  // The lock is associated with this open file description. No PID file,
  // stale lock or service changes. A second queue fails before creating output.
  const lock = openSync(import.meta.filename,'r')
  const result = spawnSync('/usr/bin/flock',['-n','3'],{stdio:['ignore','ignore','inherit',lock]})
  assert.equal(result.status,0,'Cannot acquire the single queue lock')
  mkdirSync(dir,{mode:0o700})
  const log = openSync(join(dir,'queue.jsonl'),'wx',0o600)
  const start = performance.now(), completed = []
  const started_at = new Date().toISOString()
  let remaining = minutes*60000, stage, previous
  function status(state,extra={}) {
    const entry = {state,stage,completed,started_at,at:new Date().toISOString(),pid:process.pid,
      elapsed_ms:Math.round(performance.now()-start),wait_remaining_ms:Math.round(remaining),...extra}
    const text = JSON.stringify(entry)+'\n'
    const tmp = join(dir,'status.tmp')
    writeFileSync(tmp,text,{flag:'wx',mode:0o600})
    renameSync(tmp,join(dir,'status.json'))
    const transition = [state,stage,extra.reason].join('/')
    if (transition !== previous) {
      writeSync(log,text)
      process.stderr.write(text)
      previous = transition
    }
  }
  try {
    status('starting')
    const {admission} = await import('./native.mjs')
    for (const job of stages) {
      stage = job[0]
      const {host} = await waitForSlot(remaining,admission,check => {
        remaining = check.remaining
        status('waiting',{streak:check.streak,reason:check.reason})
      },stop.signal)
      const before = performance.now()
      await runStage(job,dir,stop.signal,info => status('running',{...info,
        vram_free_mib:host.vram_free_mib,ram_kib:host.ram_kib,ple_io:host.ple_io}))
      completed.push(stage)
      status('finished',{stage_ms:Math.round(performance.now()-before)})
    }
    status('done')
  } catch (e) {
    status('failed',{reason:e.message.split('\n')[0].slice(0,240)})
    throw e
  } finally {
    closeSync(log)
    closeSync(lock)
  }
}

if (import.meta.main) await main()
