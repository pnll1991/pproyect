import test from 'node:test';
import assert from 'node:assert/strict';
import { createBenchmarkPolicy, createContextPolicy, limits } from './policy.mjs';

const marker = '[Tool result truncated]';
const pad = { role: 'system', content: 'S'.repeat(40000) };
const user = text => ({ role: 'user', content: text });
const output = 'á漢🧪\r\n'.repeat(64);
const pair = (id, content = output, name = 'read') => [
  { role: 'assistant', content: 'Decision ' + id, tool_calls: [
    { id, type: 'function', function: { name, arguments: JSON.stringify({ id }) } },
  ] },
  { role: 'tool', tool_call_id: id, content },
];
const history = n => [pad, user('Never overwrite.'), ...Array.from({ length: n }, (_, i) => pair('c' + i)).flat()];
const mark = (messages, index = 3, text = marker) =>
  messages.map((m, i) => i === index ? { ...m, content: text } : m);

test('default and stable without requested omissions preserve complete histories', () => {
  for (const p of [createContextPolicy(), createContextPolicy({ stable: true })]) {
    for (let i = 1; i < 10; i++) {
      const input = history(i);
      const { messages, stats } = p.project(input);
      assert.deepEqual(messages, input);
      assert.equal(stats.omitted + stats.deferred, 0);
    }
    assert.equal(p.recall('../../other'), undefined);
  }
  assert.throws(() => createContextPolicy({ transparent: 'false' }), TypeError);
  assert.throws(() => createContextPolicy({ batchSize: 0 }), RangeError);
});

test('exact retrieval after three projections, immutable input, isolated references and source', () => {
  const p = createContextPolicy({ transparent: true });
  const other = createContextPolicy({ transparent: true });
  let first;
  for (let n = 3; n <= 5; n++) {
    const input = history(n);
    const frozen = structuredClone(input);
    const { messages, stats } = p.project(input);
    first ??= stats.refs[0];
    assert.equal(stats.refs[0], first);
    assert.equal(stats.omitted, n - 2);
    assert.deepEqual(messages.slice(-4), input.slice(-4));
    assert.deepEqual(input, frozen);
    let removed = 0;
    messages.forEach((message, i) => {
      if (message.role !== 'tool') return assert.deepEqual(message, frozen[i]);
      removed += Buffer.byteLength(input[i].content) - Buffer.byteLength(message.content);
    });
    assert.equal(removed, stats.removedBytes);
    assert.equal(p.recall(first), output);
    assert.deepEqual(p.source(first), { toolName: 'read', toolCallId: 'c0', messageIndex: 3 });
    other.project(input);
    assert.equal(other.recall(first), undefined);
  }
  p.project(history(1));
  assert.equal(p.recall(first), undefined);
  p.project(history(3));
  p.reset();
  assert.equal(p.recall(first), undefined);
  const synthetic = () => createBenchmarkPolicy({ transparent: true }, 'trajectory').project(history(3));
  assert.deepEqual(synthetic(), synthetic());
});

test('unknown, unpaired, signed, image, error, oversize and retrieval tools stay intact', () => {
  const p = createContextPolicy({ transparent: true, keepRecent: 0 });
  const [a, result] = pair('ok');
  const [b, second] = pair('second');
  const both = { ...a, tool_calls: [...a.tool_calls, ...b.tool_calls] };
  const untouched = [
    [result], [both, result], [a, result, result], [a, second],
    [a, { ...result, isError: true }], [a, { ...result, name: 'other' }],
    [a, { ...result, content: [{ type: 'text', text: output, textSignature: 'signed' }] }],
    [a, { ...result, content: [{ type: 'image', data: output }] }],
    pair('long', 'x'.repeat(limits.resultBytes + 1)), pair('restore', output, 'recall_result'),
  ];
  for (const input of untouched) assert.deepEqual(p.project(input).messages, input);
  const parallel = p.project([both, second, result]);
  assert.equal(parallel.stats.omitted, 2);
  assert.deepEqual(parallel.messages.slice(1).map(m => m.tool_call_id), ['second', 'ok']);
});

test('per-session entry and byte limits leave excess results fully visible', () => {
  const p = createContextPolicy({ transparent: true, keepRecent: 0 });
  const capped = p.project(history(limits.entries + 1));
  assert.equal(capped.stats.omitted, limits.entries);
  assert.equal(capped.messages.at(-1).content, output);
  const big = 'z'.repeat(limits.resultBytes);
  const count = Math.floor(limits.archiveBytes / limits.resultBytes);
  const large = Array.from({ length: count + 1 }, (_, i) => pair('large' + i, big)).flat();
  const { messages, stats } = p.project(large);
  assert.equal(stats.omitted, count);
  assert.equal(messages.at(-1).content, big);
});

test('stabilizer holds changed results until the fifth eligible replacement', () => {
  for (const mode of [{ truncate: true }, { transparent: true }]) {
    const p = createContextPolicy({ ...mode, stable: true });
    let sent = p.project(history(2)).messages;
    for (let n = 3; n < 7; n++) {
      const { messages, stats } = p.project(history(n));
      assert.equal(stats.deferred, n - 2);
      assert.equal(stats.omitted, 0);
      assert.deepEqual(messages.slice(0, sent.length), sent);
      sent = messages;
    }
    const { messages, stats } = p.project(history(7));
    assert.equal(stats.reset, 'batch');
    assert.equal(stats.flushed, 5);
    assert.equal(stats.omitted, 5);
    if (mode.transparent) assert.equal(p.recall(stats.refs[0]), output);
    assert.deepEqual(messages.slice(-4), history(7).slice(-4));
  }
});

test('explicit old marker flushes after five deferred turns, or immediately above 1.15x', () => {
  const p = createContextPolicy({ stable: true });
  p.project(history(3));
  let input = mark(history(3));
  for (let n = 1; n <= 5; n++) {
    input = [...input, user(String(n))];
    const result = p.project(input);
    assert.equal(result.messages[3].content, output);
    assert.equal(result.stats.deferred, 1);
  }
  const flush = p.project([...input, user('6')]);
  assert.equal(flush.stats.reset, 'age');
  assert.equal(flush.messages[3].content, marker);
  const smaller = history(3).slice(1);
  p.reset();
  p.project(smaller);
  const forced = p.project(mark(smaller, 2));
  assert.equal(forced.stats.reset, 'growth');
  assert.equal(forced.messages[2].content, marker);
});

test('edits, rollbacks, retries, overflow, changed calls and recent markers pass through unchanged', () => {
  for (const [mutate, options, expected] of [
    [m => mark(m, 1, 'new user text'), {}, 'edit'],
    [m => mark(m, 5, '[unknown placeholder]'), {}, 'edit'],
    [m => mark(m, 7), {}, 'edit'],
    [m => m.map((x, i) => i === 2 ? pair('changed')[0] : x), {}, 'edit'],
    [m => m.slice(0, 4), {}, 'rollback'],
    [m => m, {}, 'retry'],
    [m => [...m, user('more')], { retry: true }, 'retry'],
    [m => [...m, user('more')], { overflow: true }, 'overflow'],
  ]) {
    const p = createContextPolicy({ stable: true });
    p.project(history(3));
    const masked = mark(history(3));
    assert.equal(p.project(masked).stats.deferred, 1);
    const input = mutate(masked);
    const { messages, stats } = p.project(input, options);
    assert.deepEqual(messages, input);
    assert.equal(stats.reset, expected);
  }
});
