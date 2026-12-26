import { createContextPolicy, recallTool } from './policy.mjs';
import { createCheckpoints } from './checkpoint.mjs';

/** @param {import('@earendil-works/pi-coding-agent').ExtensionAPI} pi */
export default function contextExtension(pi) {
  pi.registerFlag('transparent-compact', {
    type: 'boolean', default: false,
    description: 'Preserve literal prose and recover omitted tool output in this session.',
  });
  pi.registerFlag('stable-history', {
    type: 'boolean', default: false,
    description: 'Batch known tool result omissions to preserve a reusable prefix.',
  });

  let policy;
  let sessionId;
  let transparent;
  let registered = false;
  const checkpoints = createCheckpoints();
  function clear() {
    policy?.reset();
    checkpoints.clear();
    policy = undefined;
    sessionId = undefined;
  }
  const current = ctx => policy && sessionId === ctx.sessionManager.getSessionId();
  const canRecall = () => pi.getActiveTools().includes(recallTool.name);

  pi.on('session_start', (_event, ctx) => {
    clear();
    transparent = pi.getFlag('transparent-compact') === true;
    const stable = pi.getFlag('stable-history') === true;
    if (!transparent && !stable) return;
    const exists = pi.getAllTools().some(tool => tool.name === recallTool.name);
    if (transparent && exists && !registered) {
      throw new Error('recall_result already registered. Context projection disabled.');
    }
    sessionId = ctx.sessionManager.getSessionId();
    policy = createContextPolicy({ transparent, stable });
    if (!transparent || exists) return;
    pi.registerTool({
      ...recallTool,
      label: 'Recall omitted result',
      async execute(_id, { ref }, signal, _update, toolContext) {
        signal?.throwIfAborted();
        if (transparent && current(toolContext) && canRecall()) {
          const saved = checkpoints.lookup(ref);
          const text = saved?.text ?? policy.recall(ref);
          if (typeof text === 'string') {
            const source = saved?.source ?? policy.source(ref);
            return { content: [{ type: 'text', text }], details: { ref, ...source } };
          }
        }
        throw new Error('Result unavailable in this session and branch.');
      },
    });
    registered = true;
  });

  // Pi 1.12 restores system/tool patches before this hook. Leave them in place.
  pi.on('context_with_system', ({ messages }, ctx) => {
    if (!current(ctx)) return;
    if (transparent && !canRecall()) {
      policy.reset();
      return;
    }
    return { messages: policy.project(messages).messages };
  });

  pi.on('session_before_compact', (event, ctx) => {
    if (!current(ctx)) return;
    if (event.reason === 'overflow') {
      policy.reset();
      return; // Keep Pi's overflow recovery available.
    }
    if (!transparent || event.signal.aborted) return;
    try {
      if (!canRecall() || event.customInstructions) throw new Error('Custom summary requested or recall disabled');
      return { compaction: checkpoints.prepare(event.preparation, ctx.model?.contextWindow) };
    } catch {
      checkpoints.discard();
      // Leave the branch untouched on manual failure. Never block automatic recovery.
      if (event.reason === 'manual') {
        ctx.ui.notify('Literal checkpoint unavailable. Check result size, content types, tool access and context budget.', 'warning');
        return { cancel: true };
      }
      ctx.ui.notify('Literal checkpoint unavailable at context limit. Using Pi compaction.', 'warning');
    }
  });
  pi.on('session_compact', ({ compactionEntry }) => {
    policy?.reset();
    checkpoints.commit(compactionEntry);
  });
  pi.on('session_compact_failed', () => checkpoints.discard());
  pi.on('session_tree', () => {
    policy?.reset();
    checkpoints.clear();
  });
  pi.on('message_end', ({ message }) => {
    if (message.role === 'assistant' && ['aborted', 'error'].includes(message.stopReason)) policy?.reset();
  });
  pi.on('model_select', () => policy?.reset());
  pi.on('session_shutdown', clear);
}
