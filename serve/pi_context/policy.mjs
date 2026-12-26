import { createHash, randomBytes } from 'node:crypto';

export const recallTool = {
  name: 'recall_result',
  description: 'Restore the exact text of an omitted tool result from this session. Use the ref shown in the omission marker.',
  parameters: {
    type: 'object',
    properties: { ref: { type: 'string' } },
    required: ['ref'],
    additionalProperties: false,
  },
};

const maxEntries = 128;
const maxArchiveBytes = 4 * 1024 * 1024;
const maxResultBytes = 48 * 1024;
export const limits = Object.freeze({ entries: maxEntries, archiveBytes: maxArchiveBytes, resultBytes: maxResultBytes });
const maxTrackedMessages = 4096;
const explicitMarker = '[Tool result truncated]';
export const reasoningMarker = '[Reasoning omitted. Not retrievable.]';
const bytes = Buffer.byteLength;
const digest = value => createHash('sha256').update(value).digest('hex');

function withText(message, text) {
  const content = typeof message.content === 'string' ? text : [{ type: 'text', text }];
  return { ...message, content };
}

function resultText(message) {
  if (message.isError || message.is_error || message.error || message.status === 'error') return;
  if (typeof message.content === 'string') return message.content;
  if (!Array.isArray(message.content) || message.content.length !== 1) return;
  const [block] = message.content;
  // Never alter images, signed text, or blocks with unknown metadata.
  if (block?.type === 'text' && typeof block.text === 'string' && Object.keys(block).length === 2) {
    return block.text;
  }
}

// Only touch complete, contiguous tool batches. Calls, IDs and message order never change.
function toolResults(messages) {
  const results = new Map();
  const groups = [];
  for (let i = 0; i < messages.length; i++) {
    const assistant = messages[i];
    if (assistant.role !== 'assistant') continue;
    const openAI = Array.isArray(assistant.tool_calls);
    const calls = openAI ? assistant.tool_calls : Array.isArray(assistant.content)
      ? assistant.content.filter(c => c?.type === 'toolCall') : [];
    if (!calls.length) continue;
    const pending = new Map(calls.map(c => [c?.id, openAI ? c?.function?.name : c?.name]));
    if (pending.size !== calls.length) continue;
    const group = [];
    let j = i + 1;
    while (j < messages.length && messages[j].role === (openAI ? 'tool' : 'toolResult')) {
      const message = messages[j];
      const id = openAI ? message.tool_call_id : message.toolCallId;
      const name = pending.get(id);
      const supplied = openAI ? message.name : message.toolName;
      if (!id || typeof id !== 'string' || id.length > 256 ||
          !name || typeof name !== 'string' || name.length > 256 ||
          (supplied !== undefined && supplied !== name)) break;
      pending.delete(id);
      const text = resultText(message);
      if (text && name !== recallTool.name && bytes(text) <= maxResultBytes) {
        group.push([j, { text, source: { toolName: name, toolCallId: id, messageIndex: j } }]);
      }
      j++;
    }
    if (pending.size || ['tool', 'toolResult'].includes(messages[j]?.role)) continue;
    for (const [index, result] of group) results.set(index, result);
    groups.push(group);
    i = j - 1;
  }
  return { results, groups };
}

export function privateBlock(block) {
  return ['thinking', 'redacted_thinking', 'reasoning'].includes(block?.type);
}

function maskReasoning(message) {
  if (message.role !== 'assistant' || !Array.isArray(message.content) ||
      !message.content.some(privateBlock)) return message;
  // Signed provider blocks have to travel unchanged. No reasoning goes into the archive.
  if (message.content.some(block => block?.thinkingSignature || block?.thoughtSignature || block?.redacted)) {
    return message;
  }
  return { ...message, content: message.content.map(block =>
    privateBlock(block) ? { type: 'text', text: reasoningMarker } : block) };
}

// Fingerprints of the previous agent request plus the bounded texts we can defer.
// Keep the last sent version as a sparse delta. Never retain an entire transcript.
function stabilize(previous, messages, results, proposed, batchSize, stats) {
  if (messages.length > maxTrackedMessages || messages.some(m => m.role === 'assistant' &&
      (m.reasoning_content != null || (Array.isArray(m.content) && m.content.some(privateBlock))))) {
    stats.reset = 'unsupported';
    return;
  }
  let held = 0;
  let requestedBytes = 0;
  const agent = messages.map((m, i) => {
    const serialized = JSON.stringify(m);
    requestedBytes += bytes(serialized);
    const item = { hash: digest(serialized) };
    const result = results.get(i);
    if (result) {
      item.meta = digest(JSON.stringify(withText(m, '')));
      item.marker = proposed.has(i) || result.text === explicitMarker;
      if (item.marker) {
        if (proposed.has(i)) item.original = digest(result.text);
      } else if ((held += bytes(result.text)) <= maxArchiveBytes) {
        item.text = result.text;
      }
    }
    return item;
  });
  const state = { agent, sent: new Map(), age: 0 };
  if (!previous) return state;
  if (agent.length < previous.agent.length) {
    stats.reset = 'rollback';
    return state;
  }

  const pending = new Map(previous.sent);
  for (let i = 0; i < previous.agent.length; i++) {
    const before = previous.agent[i];
    const now = agent[i];
    if (before.hash === now.hash && before.original === now.original) continue;
    // An external marker must match exactly. A generated one must mask the same original.
    if (!now.marker || !before.text || before.meta !== now.meta || i >= messages.length - 2 ||
        (now.original && before.text !== results.get(i).text) ||
        bytes(before.text) <= bytes(resultText(messages[i]))) {
      stats.reset = 'edit';
      return state;
    }
    pending.set(i, before.text);
  }
  if (agent.length === previous.agent.length && pending.size === previous.sent.size) {
    stats.reset = 'retry';
    return state;
  }
  if (!pending.size) return state;

  const age = previous.age + 1;
  let growth = 0;
  let deferredBytes = 0;
  for (const [i, text] of pending) {
    deferredBytes += bytes(text);
    growth += bytes(JSON.stringify(text)) - bytes(JSON.stringify(resultText(messages[i])));
  }
  if (deferredBytes > maxArchiveBytes) {
    stats.reset = 'limit';
    stats.flushed = pending.size;
    return state;
  }
  if (pending.size >= batchSize || age > batchSize || growth * 100 > requestedBytes * 15) {
    stats.flushed = pending.size;
    stats.reset = pending.size >= batchSize ? 'batch' : age > batchSize ? 'age' : 'growth';
    return state;
  }
  for (const [i, text] of pending) messages[i] = withText(messages[i], text);
  stats.deferred = pending.size;
  return { agent, sent: pending, age };
}

/** One instance per session. Provide the complete current branch on every call. */
export function createContextPolicy(options) {
  return makePolicy(options, () => randomBytes(16));
}

/** Synthetic replays only. Pi always uses random per-session references. */
export function createBenchmarkPolicy(options, seed) {
  if (typeof seed !== 'string' || !seed) throw new TypeError('Expected a synthetic case ID');
  let sequence = 0;
  return makePolicy(options, () => digest(JSON.stringify([seed, sequence++])));
}

function makePolicy({
  transparent = false, stable = false, truncate = false,
  keepRecent = 2, batchSize = 5, minBytes = 512,
} = {}, newSalt) {
  for (const flag of [transparent, stable, truncate]) {
    if (typeof flag !== 'boolean') throw new TypeError('Expected boolean context flags');
  }
  for (const [value, min] of [[keepRecent, 0], [batchSize, 1], [minBytes, 1]]) {
    if (!Number.isSafeInteger(value) || value < min) throw new RangeError('Invalid context limit');
  }
  let salt = newSalt();
  const archive = new Map();
  let previous;

  function reset() {
    archive.clear();
    previous = undefined;
    salt = newSalt();
  }

  function project(fullMessages, { retry = false, overflow = false } = {}) {
    const stats = { omitted: 0, removedBytes: 0, refs: [], deferred: 0, flushed: 0, reset: null };
    archive.clear();
    if (retry || overflow) {
      reset();
      stats.reset = overflow ? 'overflow' : 'retry';
      return { messages: fullMessages, stats };
    }
    if (!transparent && !stable && !truncate) return { messages: fullMessages, stats };

    const messages = transparent ? fullMessages.map(maskReasoning) : fullMessages.slice();
    const { results, groups } = toolResults(messages);
    const proposed = new Map();
    let used = 0;
    if (transparent || truncate) {
      for (const group of groups.slice(0, Math.max(0, groups.length - keepRecent))) {
        for (const [index, { text, source }] of group) {
          const size = bytes(text);
          if (size < minBytes || used + size > maxArchiveBytes || proposed.size >= maxEntries) continue;
          const ref = transparent ? 'tc_' + createHash('sha256').update(salt)
            .update(JSON.stringify(source)).update(text).digest('hex').slice(0, 20) : undefined;
          const marker = transparent
            ? `[Tool result omitted, ${size} bytes. Use recall_result with ref="${ref}" to recover exact text.]`
            : Array.from(text.slice(0, 160)).slice(0, 80).join('') + '… ' + explicitMarker;
          if (bytes(marker) >= size) continue;
          proposed.set(index, { ref, removed: size - bytes(marker) });
          messages[index] = withText(messages[index], marker);
          used += size;
        }
      }
    }
    if (stable) previous = stabilize(previous, messages, results, proposed, batchSize, stats);
    for (const [i, { ref, removed }] of proposed) {
      if (previous?.sent.has(i)) continue;
      stats.omitted++;
      stats.removedBytes += removed;
      if (ref) {
        archive.set(ref, results.get(i));
        stats.refs.push(ref);
      }
    }
    return { messages, stats };
  }

  return {
    project, reset,
    recall: ref => archive.get(ref)?.text,
    source: ref => archive.has(ref) ? { ...archive.get(ref).source } : undefined,
  };
}
