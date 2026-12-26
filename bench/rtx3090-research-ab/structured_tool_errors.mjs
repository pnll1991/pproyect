// Candidato 1: Errores estructurados en tool-calling (Retry, Repeat, Quit — arXiv:2612.08648v1).
// Reversible por flag de entorno STRUCTURED_TOOL_ERRORS=1 (apagado por defecto).
// No modifica pproyect-pi productivo; opera como módulo puro sobre texto y esquemas de tools.

export const GENERIC_RETRY_PROMPT =
  'Your previous tool call was invalid or incomplete. Either emit one complete, valid tool call matching the declared schema, or answer directly in plain text.'

export function isStructuredErrorsEnabled(env = process.env) {
  return env?.STRUCTURED_TOOL_ERRORS === '1'
}

const RAW_TOOL_XML_RE = /<\/?(?:tool_call|function(?:=[\w.-]+)?|parameter(?:=[\w.-]+)?)>/g

function checkParamType(value, schema) {
  const type = schema?.type
  if (!type) return true
  if (type === 'string') return typeof value === 'string'
  if (type === 'boolean') return typeof value === 'boolean'
  if (type === 'integer') return typeof value === 'number' && Number.isInteger(value)
  if (type === 'number') return typeof value === 'number' && Number.isFinite(value)
  if (type === 'null') return value === null
  if (type === 'array') return Array.isArray(value)
  if (type === 'object') return value !== null && typeof value === 'object' && !Array.isArray(value)
  return true
}

function parseXmlParam(rawVal, schema) {
  const type = schema?.type
  if (type === 'string') return { ok: true, value: rawVal }
  const raw = rawVal.trim()
  if (type === 'boolean') {
    if (/^true$/i.test(raw)) return { ok: true, value: true }
    if (/^false$/i.test(raw)) return { ok: true, value: false }
    return { ok: false, failure_type: 'invalid_param_type', detail: `Expected boolean, got ${JSON.stringify(raw)}` }
  }
  if (type === 'number' || type === 'integer') {
    const n = Number(raw)
    if (raw !== '' && Number.isFinite(n) && (type !== 'integer' || Number.isInteger(n))) {
      return { ok: true, value: n }
    }
    return { ok: false, failure_type: 'invalid_param_type', detail: `Expected ${type}, got ${JSON.stringify(raw)}` }
  }
  if (type === 'null') {
    if (/^null$/i.test(raw)) return { ok: true, value: null }
    return { ok: false, failure_type: 'invalid_param_type', detail: `Expected null, got ${JSON.stringify(raw)}` }
  }
  try {
    const parsed = JSON.parse(raw)
    if (!checkParamType(parsed, schema)) {
      return { ok: false, failure_type: 'invalid_param_type', detail: `Expected ${type}, got ${typeof parsed}` }
    }
    return { ok: true, value: parsed }
  } catch {
    if (!type) {
      if (/^true$/i.test(raw)) return { ok: true, value: true }
      if (/^false$/i.test(raw)) return { ok: true, value: false }
      if (/^null$/i.test(raw)) return { ok: true, value: null }
      return { ok: true, value: rawVal }
    }
    return { ok: false, failure_type: 'malformed_json', detail: `Parameter value is not valid JSON for type ${type}` }
  }
}

function compactSchema(spec) {
  if (!spec) return null
  return {
    name: spec.name,
    required: spec.parameters?.required ?? [],
    properties: spec.parameters?.properties ?? {}
  }
}

function availableToolsSummary(tools) {
  return (tools ?? []).map(t => ({
    name: t.function?.name,
    required: t.function?.parameters?.required ?? [],
    properties: Object.fromEntries(
      Object.entries(t.function?.parameters?.properties ?? {}).map(([k, v]) => [k, v?.type ?? 'any'])
    )
  }))
}

function validateJsonArgs(spec, rawArgs) {
  const errors = []
  if (!rawArgs || typeof rawArgs !== 'object' || Array.isArray(rawArgs)) {
    errors.push({
      failure_type: 'invalid_param_type',
      tool_name: spec.name,
      field: 'arguments',
      detail: 'arguments must be a JSON object',
      expected_schema: compactSchema(spec),
      recommended_action: 'retry'
    })
    return errors
  }
  const props = spec.parameters?.properties ?? {}
  for (const [k, v] of Object.entries(rawArgs)) {
    if (!Object.hasOwn(props, k)) {
      errors.push({
        failure_type: 'unknown_param',
        tool_name: spec.name,
        field: k,
        detail: `Parameter "${k}" is not declared in "${spec.name}"`,
        expected_schema: compactSchema(spec),
        recommended_action: 'retry'
      })
      continue
    }
    if (!checkParamType(v, props[k])) {
      errors.push({
        failure_type: 'invalid_param_type',
        tool_name: spec.name,
        field: k,
        detail: `Parameter "${k}" expected type "${props[k]?.type}", got "${typeof v}"`,
        expected_schema: compactSchema(spec),
        recommended_action: 'retry'
      })
    }
  }
  for (const req of spec.parameters?.required ?? []) {
    if (!Object.hasOwn(rawArgs, req)) {
      errors.push({
        failure_type: 'missing_required_param',
        tool_name: spec.name,
        field: req,
        detail: `Missing required parameter "${req}" for tool "${spec.name}"`,
        expected_schema: compactSchema(spec),
        recommended_action: 'retry'
      })
    }
  }
  return errors
}

export function diagnoseToolCall(text, tools = [], reason = 'stop') {
  const calls = []
  const errors = []
  const saved = []
  const stash = m => { const i = saved.push(m) - 1; return `\u0000CODE_${i}\u0000` }
  const restore = s => s.replace(/\u0000CODE_(\d+)\u0000/g, (_, i) => saved[Number(i)])

  let content = String(text ?? '')
  content = content.replace(/```[\s\S]*?```/g, stash)
  content = content.replace(/`[^`\n]+`/g, stash)

  // 1. XML tool calls: <tool_call><function=NAME>...</function></tool_call>
  content = content.replace(/<tool_call>\s*<function=([\w.-]+)>([\s\S]*?)<\/function>(?:\s*<\/tool_call>)?/g, (_, name, body) => {
    const spec = tools.find(t => t.function?.name === name)?.function
    if (!spec) {
      errors.push({
        failure_type: 'unknown_tool',
        tool_name: name,
        field: null,
        detail: `Tool "${name}" is not declared in the active tool schema`,
        expected_schema: { declared_tools: availableToolsSummary(tools) },
        recommended_action: 'quit'
      })
      return ''
    }
    const props = spec.parameters?.properties ?? {}
    const args = Object.create(null)
    const localErrors = []
    const rest = restore(body).replace(/<parameter=([\w.-]+)>\n?([\s\S]*?)\n?<\/parameter>/g, (_, k, v) => {
      if (Object.hasOwn(args, k)) {
        localErrors.push({
          failure_type: 'unknown_param',
          tool_name: name,
          field: k,
          detail: `Duplicate parameter "${k}" in tool "${name}"`,
          expected_schema: compactSchema(spec),
          recommended_action: 'retry'
        })
        return ''
      }
      if (!Object.hasOwn(props, k)) {
        localErrors.push({
          failure_type: 'unknown_param',
          tool_name: name,
          field: k,
          detail: `Parameter "${k}" is not declared in "${name}"`,
          expected_schema: compactSchema(spec),
          recommended_action: 'retry'
        })
        return ''
      }
      const parsed = parseXmlParam(v, props[k])
      if (!parsed.ok) {
        localErrors.push({
          failure_type: parsed.failure_type,
          tool_name: name,
          field: k,
          detail: parsed.detail,
          expected_schema: compactSchema(spec),
          recommended_action: 'retry'
        })
        return ''
      }
      args[k] = parsed.value
      return ''
    })
    for (const req of spec.parameters?.required ?? []) {
      if (!Object.hasOwn(args, req)) {
        localErrors.push({
          failure_type: 'missing_required_param',
          tool_name: name,
          field: req,
          detail: `Missing required parameter "${req}" for tool "${name}"`,
          expected_schema: compactSchema(spec),
          recommended_action: 'retry'
        })
      }
    }
    if (rest.trim()) {
      localErrors.push({
        failure_type: 'incomplete_call',
        tool_name: name,
        field: null,
        detail: `Unparsed trailing content inside <function=${name}> block`,
        expected_schema: compactSchema(spec),
        recommended_action: 'retry'
      })
    }
    if (localErrors.length) {
      errors.push(...localErrors)
      return ''
    }
    calls.push({ name, arguments: args })
    return ''
  })

  // 2. JSON tool calls: <tool_call>{...}</tool_call> or trailing <tool_call>{...}
  const handleJsonBlock = (_, raw) => {
    let parsed
    try {
      parsed = JSON.parse(restore(raw))
    } catch (e) {
      errors.push({
        failure_type: 'malformed_json',
        tool_name: null,
        field: null,
        detail: `Invalid JSON inside <tool_call>: ${e.message}`,
        expected_schema: { declared_tools: availableToolsSummary(tools) },
        recommended_action: 'retry'
      })
      return ''
    }
    const name = parsed?.name
    const spec = tools.find(t => t.function?.name === name)?.function
    if (!spec) {
      errors.push({
        failure_type: 'unknown_tool',
        tool_name: name ?? null,
        field: 'name',
        detail: `Tool "${name ?? ''}" is not declared in the active tool schema`,
        expected_schema: { declared_tools: availableToolsSummary(tools) },
        recommended_action: 'quit'
      })
      return ''
    }
    let rawArgs
    try {
      rawArgs = typeof parsed.arguments === 'string' ? JSON.parse(parsed.arguments) : (parsed.arguments ?? {})
    } catch (e) {
      errors.push({
        failure_type: 'malformed_json',
        tool_name: name,
        field: 'arguments',
        detail: `Invalid JSON string in "arguments": ${e.message}`,
        expected_schema: compactSchema(spec),
        recommended_action: 'retry'
      })
      return ''
    }
    const argErrors = validateJsonArgs(spec, rawArgs)
    if (argErrors.length) {
      errors.push(...argErrors)
      return ''
    }
    calls.push({ name, arguments: rawArgs })
    return ''
  }

  content = content.replace(/<tool_call>\s*(\{[\s\S]*?\})\s*<\/tool_call>/g, handleJsonBlock)
  content = content.replace(/<tool_call>\s*(\{[\s\S]*\})\s*$/, handleJsonBlock)

  // 3. Malformed / truncated <tool_call> blocks
  if (/<tool_call>/.test(content)) {
    const before = content
    const hasOpenJson = /<tool_call>\s*\{/.test(content)
    content = content.replace(/<tool_call>\s*(?:<(?:function|parameter)=|\{)[\s\S]*$/, '')
    content = content.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, '')
    if (content !== before) {
      errors.push({
        failure_type: hasOpenJson ? 'malformed_json' : 'malformed_xml',
        tool_name: null,
        field: null,
        detail: reason === 'length'
          ? 'Tool call was truncated before closing tag (finish_reason=length)'
          : 'Malformed or unclosed <tool_call> block',
        expected_schema: { declared_tools: availableToolsSummary(tools) },
        recommended_action: 'retry'
      })
    }
  }
  if (RAW_TOOL_XML_RE.test(content)) {
    content = content.replace(RAW_TOOL_XML_RE, '')
    errors.push({
      failure_type: 'malformed_xml',
      tool_name: null,
      field: null,
      detail: 'Stray tool XML tags outside a valid <tool_call> block',
      expected_schema: { declared_tools: availableToolsSummary(tools) },
      recommended_action: 'retry'
    })
  }

  const clean = restore(content).trim()
  const ok = calls.length > 0 && errors.length === 0
  const action = errors.some(e => e.recommended_action === 'quit') && !errors.some(e => e.recommended_action === 'retry')
    ? 'quit'
    : errors.length > 0 ? 'retry' : 'none'

  return { ok, tool_calls: calls, content: clean, errors, action }
}

export function buildRetryMessage(text, tools = [], reason = 'stop', { structured = isStructuredErrorsEnabled() } = {}) {
  if (!structured) {
    return {
      role: 'system',
      content: GENERIC_RETRY_PROMPT,
      _meta: { structured: false, action: 'generic', errors: [] }
    }
  }
  const diag = diagnoseToolCall(text, tools, reason)
  if (!diag.errors.length) {
    return {
      role: 'system',
      content: GENERIC_RETRY_PROMPT,
      _meta: { structured: true, action: 'generic_fallback', errors: [] }
    }
  }
  const primary = diag.errors[0]
  const payload = {
    tool_error: {
      failure_type: primary.failure_type,
      tool_name: primary.tool_name,
      field: primary.field,
      detail: primary.detail,
      all_errors: diag.errors.map(e => ({
        failure_type: e.failure_type,
        tool_name: e.tool_name,
        field: e.field,
        detail: e.detail
      })),
      expected_schema: primary.expected_schema,
      recommended_action: diag.action
    }
  }
  const directive = diag.action === 'quit'
    ? 'ACTION=quit: Do NOT call any undeclared tool. Answer directly in plain text with the requested output only.'
    : `ACTION=retry: Fix the exact error above (${primary.failure_type}${primary.field ? ` on field "${primary.field}"` : ''}) to match expected_schema and emit one complete, valid tool call, or answer directly in plain text if no tool is needed.`

  return {
    role: 'system',
    content: `${JSON.stringify(payload)}\n${directive}`,
    _meta: { structured: true, action: diag.action, errors: diag.errors }
  }
}
