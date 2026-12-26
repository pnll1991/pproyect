// Standalone smoke test. Isolate the real CLI and SDK from local config and sessions.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { openSyntheticPi } from './test-sdk.mjs';

const piCli = realpathSync(process.argv[2] ?? join(dirname(process.execPath), 'pi'));
const extension = fileURLToPath(new URL('./index.js', import.meta.url));
const cwd = mkdtempSync(join(tmpdir(), 'check-pi-'));
process.chdir(cwd);
for (const key of Object.keys(process.env)) delete process.env[key];
Object.assign(process.env, {
  HOME: cwd, PATH: dirname(process.execPath), PI_CODING_AGENT_DIR: join(cwd, 'agent'), PI_OFFLINE: '1',
});
globalThis.fetch = () => { throw new Error('No network in this check'); };

const user = content => ({ role: 'user', content, timestamp: 1 });
const text = value => ({ type: 'text', text: value });
const resultRefs = summary => [...summary.matchAll(/ref="(tc_[a-f0-9]+)"/g)].map(m => m[1]);
const output = i => ('fixture-' + i + ' á🧪\r\n').repeat(60);
function sample(i) {
  const id = 'call_' + i;
  return [
    user('Keep step ' + i + '.  Preserve  whitespace.'),
    { role: 'assistant', timestamp: 2, stopReason: 'toolUse', content: [
      text('I will keep step ' + i + '.'), { type: 'thinking', thinking: 'opaque synthetic placeholder' },
      { type: 'toolCall', id, name: 'read', arguments: { path: 'fixture-' + i } },
    ] },
    { role: 'toolResult', toolName: 'read', isError: i === 1, toolCallId: id,
      content: [text(output(i))], timestamp: 3 },
    user('Continue step ' + i + '.'),
  ];
}

function cliCheck() {
  const probe = join(cwd, 'probe.js');
  writeFileSync(probe, `export default function probe(pi) {
    pi.on('session_start', () => console.log(JSON.stringify({ active: pi.getActiveTools() })));
  }`);
  for (const flags of [[], ['--stable-history'], ['--transparent-compact'],
    ['--transparent-compact', '--stable-history']]) {
    const result = spawnSync(process.execPath, [
      piCli, '--offline', '--mode', 'rpc', '--no-session', '--no-extensions', '--no-builtin-tools',
      '--no-skills', '--no-prompt-templates', '--no-themes', '--no-context-files',
      '-e', extension, '-e', probe, ...flags,
    ], { cwd, timeout: 15000, encoding: 'utf8', input: '{"id":"check","type":"get_state"}\n' });
    assert.equal(result.status, 0, result.stderr);
    const rows = (result.stdout + result.stderr).split('\n')
      .filter(line => line.startsWith('{')).map(line => JSON.parse(line));
    assert.deepEqual(rows.find(row => row.active)?.active,
      flags.includes('--transparent-compact') ? ['recall_result'] : []);
    assert.equal(rows.find(row => row.id === 'check')?.data?.messageCount, 0);
  }
  console.log('CLI RPC: four flag combinations, isolated empty sessions OK');
}

async function sdkCheck() {
  const sdk = await openSyntheticPi({ piCli, transparent: true, stable: true });
  const { session, project, recall, compact } = sdk;
  try {
    const original = [
      { role: 'system', content: 'Preserve system state', timestamp: 0 },
      ...sample(0), ...sample(1), ...sample(2),
    ];
    const projected = await project(original);
    assert.deepEqual(projected[0], original[0]);
    assert.equal(projected[2].content[0].text, original[2].content[0].text);
    assert.match(projected[2].content[1].text, /Reasoning omitted/);
    assert.deepEqual(projected[7], original[7]);
    assert.deepEqual(projected[11], original[11]);
    const [liveRef] = resultRefs(projected[3].content[0].text);
    assert.equal((await recall(liveRef)).text, output(0));
    assert.equal(original[3].content[0].text, output(0));

    let checkpoint = '';
    let refs;
    for (let i = 0; i < 3; i++) {
      const messages = await compact(sample(i));
      const summary = messages.find(m => m.role === 'compactionSummary').summary;
      assert.ok(summary.startsWith(checkpoint));
      assert.ok(summary.includes(sample(i)[0].content));
      assert.ok(summary.includes(sample(i)[1].content[0].text));
      assert.ok(!summary.includes('opaque synthetic placeholder'));
      assert.ok(!summary.includes('fixture-'));
      assert.match(summary, /Reasoning omitted/);
      assert.deepEqual(messages.at(-1), sample(i).at(-1));
      refs = resultRefs(summary);
      assert.equal(refs.length, i + 1);
      const args = [...summary.matchAll(/ref="(ta_[a-f0-9]+)"/g)];
      for (let j = 0; j <= i; j++) {
        const { text: value, source } = await recall(refs[j]);
        assert.equal(value, output(j));
        assert.equal(source.round, j + 1);
        assert.equal(source.toolCallId, 'call_' + j);
        assert.equal(source.isError, j === 1);
        assert.equal((await recall(args[j][1])).text, JSON.stringify({ path: 'fixture-' + j }));
      }
      checkpoint = summary;
    }
    assert.equal(session.sessionManager.getSessionFile(), undefined);
    await assert.rejects(recall('../other'), /unavailable/);
    const bad = sample(3);
    bad[2].content = [text('X'.repeat(49 * 1024))];
    await assert.rejects(compact(bad), /cancelled/);
    assert.equal((await recall(refs[0])).text, output(0));
    assert.equal(session.sessionManager.getEntries().filter(e => e.type === 'compaction').length, 3);
    await session.extensionRunner.emit({ type: 'session_tree' });
    await assert.rejects(recall(refs[0]), /unavailable/);

    const old = resultRefs((await project(original))[3].content[0].text)[0];
    await session.extensionRunner.emit({ type: 'session_shutdown', reason: 'new' });
    session.sessionManager.newSession();
    await session.extensionRunner.emit({ type: 'session_start', reason: 'new' });
    await assert.rejects(recall(old), /unavailable/);
    const fresh = resultRefs((await project(original))[3].content[0].text)[0];
    assert.notEqual(fresh, old);
    assert.equal((await recall(fresh)).text, output(0));
    assert.deepEqual(session.getActiveToolNames(), ['recall_result']);
    session.setActiveToolsByName([]);
    assert.deepEqual(await project(original), original);
    console.log(`Pi ${sdk.version}: context hook, 3 compactions, exact recovery, failed checkpoint, branch and session reset OK`);
  } finally {
    await sdk.close();
  }
}

async function stableCheck() {
  const sdk = await openSyntheticPi({ piCli, stable: true });
  try {
    const full = [user('X'.repeat(40000)), ...sample(0), user('Keep the prefix')];
    full[2].content = full[2].content.filter(b => b.type !== 'thinking');
    assert.deepEqual(await sdk.project(full), full);
    const masked = structuredClone(full);
    masked[3].content = [text('[Tool result truncated]')];
    masked.push(user('One more turn'));
    assert.deepEqual(await sdk.project(masked), [...full, masked.at(-1)]);
    assert.deepEqual(await sdk.project(masked), masked); // replay
    assert.deepEqual(sdk.session.getActiveToolNames(), []);
    console.log('Stable-only Pi: explicit elision deferred, retry passed through OK');
  } finally {
    await sdk.close();
  }
}

async function nativeCheck() {
  let requests = 0;
  const sdk = await openSyntheticPi({ piCli, streamFn: (_model, context) => {
    requests++;
    assert.ok(JSON.stringify(context).includes('Native summary input'));
    return { result: async () => ({ role: 'assistant', content: [text('synthetic response')], stopReason: 'stop' }) };
  } });
  try {
    const messages = await sdk.compact([user('Native summary input'), user('Last turn')]);
    assert.equal(messages[0].summary, 'synthetic response');
    assert.equal(requests, 1);
    assert.deepEqual(sdk.session.getActiveToolNames(), []);
    console.log('Native Pi compaction with synthetic transport, defaults unchanged OK');
  } finally {
    await sdk.close();
  }
}

try {
  cliCheck();
  await sdkCheck();
  await stableCheck();
  await nativeCheck();
} finally {
  process.chdir(tmpdir());
  rmSync(cwd, { recursive: true, force: true });
}
