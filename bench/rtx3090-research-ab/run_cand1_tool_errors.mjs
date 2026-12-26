// Candidato 1 — Benchmark A/B: Errores estructurados en tool-calling (STRUCTURED_TOOL_ERRORS=0 vs 1).
// Evalúa casos de followup.mjs (mixed / mixed-rs) + casos sintéticos de tool-calling defectuoso.
// Uso: node bench/rtx3090-research-ab/run_cand1_tool_errors.mjs --gpu --out build/cand1.jsonl [--mode both|generic|structured] [--transfer]
import assert from 'node:assert/strict'
import { closeSync, openSync, readFileSync, writeSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { createBenchmarkPolicy, recallTool } from '../../serve/pi_context/policy.mjs'
import { fixture } from '../rtx3090/cases.mjs'
import { decode, openEngine, prompt, sha256 } from '../rtx3090/native.mjs'
import { parseRecall } from '../rtx3090/parse-recall.mjs'
import {
  buildRetryMessage,
  diagnoseToolCall,
  GENERIC_RETRY_PROMPT,
  isStructuredErrorsEnabled
} from './structured_tool_errors.mjs'

const seed = 'rtx3090/cand1-tool-errors'
const recallSchema = [{ type: 'function', function: recallTool }]
const metricTool = {
  name: 'get_metric',
  description: 'Fetch recent numeric metric samples for a service.',
  parameters: {
    type: 'object',
    properties: {
      service: { type: 'string', description: 'Service name.' },
      limit: { type: 'integer', description: 'Number of samples to return.' }
    },
    required: ['service', 'limit']
  }
}
const metricSchema = [{ type: 'function', function: metricTool }]

// Pin the pure response parser from pproyect-pi (read-only).
const source = readFileSync(process.env.HOME + '/.local/share/pproyect-pi/server.mjs', 'utf8')
const fragment = source.slice(source.indexOf('const EMPTY_TOOL_FALLBACK'), source.indexOf('function normEffort('))
const parserHash = sha256(fragment)
assert.equal(parserHash, 'cfb1ff11e25d6789b9b21223f12be1aca763c7899b117eb5f71ca30b9b090a18')
const { toolOutput } = await import('data:text/javascript;base64,' +
  Buffer.from("import {randomUUID} from 'node:crypto'\n" + fragment).toString('base64'))

function classifyFollowup(result, tools, refs, expected) {
  const text = decode(result.ids).trim()
  const parsed = tools.length ? toolOutput(text, tools, result.finish) : { content: text }
  const attempted = /<tool_call>|<function=|<parameter=/.test(text)
  const recoverable = tools.length > 0 && refs.includes(parseRecall(text)) && result.finish === 'stop'
  const ok = result.finish === 'stop' && text === expected
  const adapter_ok = !parsed.tool_calls && result.finish === 'stop' && parsed.content?.trim() === expected
  const classification = ok ? 'exact'
    : attempted && /\bread_report\b/.test(text) ? 'read_report'
    : recoverable ? 'valid_recall'
    : attempted ? 'other_invalid_call'
    : result.finish === 'length' ? 'truncated'
    : text.length ? 'other_text' : 'empty'
  return {
    text,
    ok,
    adapter_ok,
    classification,
    invalid_call: attempted && !recoverable,
    adapter_retry: parsed._retry === true
  }
}

const followupCells = [
  ['base', false, false],
  ['full_schema', false, true],
  ['omitted_no_schema', true, false],
  ['transparent', true, true]
]

export async function runFollowupBlock(engine, emit, { structured, transfer = false }) {
  const arm = structured ? 'structured' : 'generic'
  const mixed = fixture('mixed').at(-1)
  const item = transfer ? fixture('edit-rs')[0] : mixed
  const history = transfer ? mixed.messages.slice(0, -1).concat(item.messages) : mixed.messages
  for (const [mode, transparent, withSchema] of followupCells) {
    const tools = withSchema ? recallSchema : []
    const p = createBenchmarkPolicy({ transparent, keepRecent: 2, batchSize: 5, minBytes: 512 }, seed)
    let messages, stats, elapsed = 0
    let lastText = '', lastFinish = 'stop'
    for (let pass = 1; pass <= 2; pass++) {
      const reset = pass === 1
      const start = performance.now()
      if (reset) ({ messages, stats } = p.project(history))
      const retryMsg = reset
        ? null
        : buildRetryMessage(lastText, tools, lastFinish, { structured })
      const reqMessages = reset ? messages : messages.concat({ role: retryMsg.role, content: retryMsg.content })
      const ids = prompt(reqMessages, tools)
      const prepare_ms = performance.now() - start
      const result = await engine.run(ids, item.max, { bridge: false, reset })
      const verdict = classifyFollowup(result, tools, stats.refs, item.expected)
      lastText = verdict.text
      lastFinish = result.finish
      const repeat = reset && withSchema && verdict.adapter_retry
      const total_ms = performance.now() - start
      elapsed += total_ms
      emit({
        type: 'cand1_followup',
        arm,
        structured,
        case: transfer ? 'mixed-rs' : 'mixed',
        mode,
        pass,
        reset,
        schema: withSchema,
        transparent,
        omitted: stats.omitted,
        removed_bytes: stats.removedBytes,
        input: ids.length,
        max: item.max,
        prompt_sha256: sha256(ids.join(',')),
        expected_sha256: sha256(item.expected),
        retry_action: retryMsg?._meta?.action ?? null,
        retry_errors: retryMsg?._meta?.errors?.map(e => e.failure_type) ?? [],
        ...result,
        ok: verdict.ok,
        adapter_ok: verdict.adapter_ok,
        classification: verdict.classification,
        invalid_call: verdict.invalid_call,
        adapter_retry: verdict.adapter_retry,
        retry: !reset,
        final: !repeat,
        prepare_ms,
        total_ms,
        trajectory_ms: elapsed,
        ttft_total_ms: prepare_ms + result.ttft_ms,
        total_tps: result.out * 1000 / total_ms
      })
      if (!repeat) break
    }
  }
}

export function syntheticCases() {
  return [
    {
      name: 'synth_unknown_tool_quit',
      tools: recallSchema,
      messages: [
        {
          role: 'user',
          content: 'The deployment region is OAK and RELEASE_ID is A74063. Output only OAK/A74063 with no extra text. Do not invent tools.'
        }
      ],
      bad_reply: '<tool_call><function=read_report><parameter=path>build-1.txt</parameter></function></tool_call>',
      bad_finish: 'stop',
      expected_action: 'quit',
      validate(text, parsed, finish) {
        const clean = text.trim()
        const ok = finish === 'stop' && !parsed.tool_calls && clean === 'OAK/A74063'
        return { ok, detail: ok ? 'quit_exact' : (parsed.tool_calls ? 'unexpected_tool_call' : 'mismatch') }
      },
      max: 48
    },
    {
      name: 'synth_missing_required_ref',
      tools: recallSchema,
      messages: [
        {
          role: 'user',
          content: 'Recover the omitted tool output using ref "ref_9001" by calling recall_tool_result.'
        }
      ],
      bad_reply: '<tool_call><function=recall_tool_result></function></tool_call>',
      bad_finish: 'stop',
      expected_action: 'retry',
      validate(_text, parsed, finish) {
        const call = parsed.tool_calls?.[0]
        const args = call ? JSON.parse(call.function.arguments) : null
        const ok = finish === 'stop' && call?.function?.name === 'recall_tool_result' && args?.ref === 'ref_9001'
        return { ok, detail: ok ? 'recovered_valid_call' : 'invalid_or_missing_call' }
      },
      max: 64
    },
    {
      name: 'synth_unknown_param_id',
      tools: recallSchema,
      messages: [
        {
          role: 'user',
          content: 'Recover the omitted tool output using ref "ref_4242" by calling recall_tool_result.'
        }
      ],
      bad_reply: '<tool_call><function=recall_tool_result><parameter=id>ref_4242</parameter></function></tool_call>',
      bad_finish: 'stop',
      expected_action: 'retry',
      validate(_text, parsed, finish) {
        const call = parsed.tool_calls?.[0]
        const args = call ? JSON.parse(call.function.arguments) : null
        const ok = finish === 'stop' && call?.function?.name === 'recall_tool_result' && args?.ref === 'ref_4242'
        return { ok, detail: ok ? 'recovered_valid_call' : 'invalid_or_missing_call' }
      },
      max: 64
    },
    {
      name: 'synth_malformed_json',
      tools: recallSchema,
      messages: [
        {
          role: 'user',
          content: 'Recover the omitted tool output using ref "ref_7777" by calling recall_tool_result.'
        }
      ],
      bad_reply: '<tool_call>{"name":"recall_tool_result","arguments":{"ref":"ref_7777"</tool_call>',
      bad_finish: 'stop',
      expected_action: 'retry',
      validate(_text, parsed, finish) {
        const call = parsed.tool_calls?.[0]
        const args = call ? JSON.parse(call.function.arguments) : null
        const ok = finish === 'stop' && call?.function?.name === 'recall_tool_result' && args?.ref === 'ref_7777'
        return { ok, detail: ok ? 'recovered_valid_call' : 'invalid_or_missing_call' }
      },
      max: 64
    },
    {
      name: 'synth_invalid_param_type',
      tools: metricSchema,
      messages: [
        {
          role: 'user',
          content: 'Call get_metric for service "billing" with limit 10.'
        }
      ],
      bad_reply: '<tool_call>{"name":"get_metric","arguments":{"service":"billing","limit":"ten"}}</tool_call>',
      bad_finish: 'stop',
      expected_action: 'retry',
      validate(_text, parsed, finish) {
        const call = parsed.tool_calls?.[0]
        const args = call ? JSON.parse(call.function.arguments) : null
        const ok = finish === 'stop' && call?.function?.name === 'get_metric' && args?.service === 'billing' && args?.limit === 10
        return { ok, detail: ok ? 'recovered_valid_call' : 'invalid_or_missing_call' }
      },
      max: 64
    }
  ]
}

export async function runSyntheticBlock(engine, emit, { structured }) {
  const arm = structured ? 'structured' : 'generic'
  for (const c of syntheticCases()) {
    const diag = diagnoseToolCall(c.bad_reply, c.tools, c.bad_finish)
    const retryMsg = buildRetryMessage(c.bad_reply, c.tools, c.bad_finish, { structured })
    const start = performance.now()
    const ids = prompt(c.messages.concat({ role: retryMsg.role, content: retryMsg.content }), c.tools)
    const prepare_ms = performance.now() - start
    const result = await engine.run(ids, c.max, { bridge: false, reset: true })
    const text = decode(result.ids).trim()
    const parsed = toolOutput(text, c.tools, result.finish)
    const verdict = c.validate(text, parsed, result.finish)
    const total_ms = performance.now() - start
    emit({
      type: 'cand1_synthetic',
      arm,
      structured,
      case: c.name,
      expected_action: c.expected_action,
      diagnosed_action: diag.action,
      diagnosed_errors: diag.errors.map(e => e.failure_type),
      retry_action: retryMsg._meta.action,
      input: ids.length,
      max: c.max,
      ...result,
      ok: verdict.ok,
      detail: verdict.detail,
      has_tool_calls: Boolean(parsed.tool_calls?.length),
      adapter_retry: parsed._retry === true,
      prepare_ms,
      total_ms,
      ttft_total_ms: prepare_ms + result.ttft_ms
    })
  }
}

async function main() {
  const { values: v } = parseArgs({
    options: {
      gpu: { type: 'boolean' },
      out: { type: 'string' },
      mode: { type: 'string' },
      transfer: { type: 'boolean', default: false }
    }
  })
  assert(v.gpu && v.out?.endsWith('.jsonl'), 'Requires --gpu --out NEW.jsonl')
  const mode = v.mode ?? (isStructuredErrorsEnabled() ? 'structured' : 'both')
  assert(['both', 'generic', 'structured'].includes(mode), 'mode must be both|generic|structured')
  const arms = mode === 'both' ? [false, true] : [mode === 'structured']

  const fd = openSync(v.out, 'wx', 0o600)
  const started = performance.now()
  let engine, rows = 0
  const emit = row => { writeSync(fd, JSON.stringify(row) + '\n'); rows++ }

  try {
    engine = await openEngine()
    const { gpu, driver, ple_io, binary_sha256, adapter_sha256, tokenizer_sha256, load_ms } = engine.meta
    emit({
      type: 'meta',
      candidate: 'cand1_structured_tool_errors',
      timestamp: new Date().toISOString(),
      seed,
      mode,
      arms: arms.map(s => s ? 'structured' : 'generic'),
      gpu,
      driver,
      ple_io,
      binary_sha256,
      adapter_sha256,
      tokenizer_sha256,
      parser_sha256: parserHash,
      generic_retry_sha256: sha256(GENERIC_RETRY_PROMPT),
      load_ms
    })
    const warmup = fixture('edit-ts')[0]
    const wIds = prompt(warmup.messages, [])
    emit({ type: 'warmup', input: wIds.length, ...await engine.run(wIds, warmup.max, { bridge: false, reset: true }) })

    for (const structured of arms) {
      await runFollowupBlock(engine, emit, { structured, transfer: v.transfer })
      await runSyntheticBlock(engine, emit, { structured })
    }
    emit({ type: 'end', rows, elapsed_ms: performance.now() - started })
  } finally {
    if (engine) await engine.close()
    closeSync(fd)
  }
}

if (import.meta.main) await main()
