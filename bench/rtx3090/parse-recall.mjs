import { recallTool } from '../../serve/pi_context/policy.mjs'

// Accept just one complete, schema-valid call. Never execute a model-supplied
// function or access files. The sole data source is this session.
export function parseRecall(text) {
  const xml = text.match(/^<tool_call>\s*<function=recall_result>\s*<parameter=ref>\s*(tc_[a-f0-9]+)\s*<\/parameter>\s*<\/function>\s*<\/tool_call>$/)
  if (xml) return xml[1]
  const json = text.match(/^<tool_call>\s*(\{[\s\S]+\})\s*<\/tool_call>$/)
  if (!json) return
  try {
    const c = JSON.parse(json[1])
    const args = typeof c.arguments === 'string' ? JSON.parse(c.arguments) : c.arguments
    if (c.name === recallTool.name && Object.keys(args).length === 1 &&
      typeof args.ref === 'string' && /^tc_[a-f0-9]+$/.test(args.ref)) return args.ref
  } catch { /* Score malformed calls as failures. */ }
}
