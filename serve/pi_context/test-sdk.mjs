// Synthetic sessions only. No account, configured model, filesystem history or provider.
import { mkdtempSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export async function openSyntheticPi({
  transparent = false, stable = false, streamFn, keepRecentTokens = 1,
  piCli = join(dirname(process.execPath), 'pi'),
} = {}) {
  const cliDir = dirname(realpathSync(piCli));
  const dist = basename(cliDir) === 'bundle' ? join(cliDir, '..') : cliDir;
  const pi = await import(join(dist, 'index.js'));
  const cwd = mkdtempSync(join(tmpdir(), 'pi-context-'));
  const agentDir = join(cwd, 'agent');
  let modelRuntime, session, closed = false;
  async function close() {
    if (closed) return;
    closed = true;
    try {
      await session?.extensionRunner.emit({ type: 'session_shutdown', reason: 'quit' });
      session?.dispose();
      await modelRuntime?.dispose();
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  }
  try {
    const settingsManager = pi.SettingsManager.inMemory({
      compaction: { enabled: true, keepRecentTokens, reserveTokens: 4096 },
      retry: { enabled: false },
    });
    const resourceLoader = new pi.DefaultResourceLoader({
      cwd, agentDir, settingsManager,
      additionalExtensionPaths: [fileURLToPath(new URL('./index.js', import.meta.url))],
      noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    });
    await resourceLoader.reload();
    const loaded = resourceLoader.getExtensions();
    if (loaded.errors.length || loaded.extensions.length !== 1) throw new Error('Cannot isolate Pi extension');
    loaded.runtime.flagValues.set('stable-history', stable);
    loaded.runtime.flagValues.set('transparent-compact', transparent);
    const sessionManager = pi.SessionManager.inMemory(cwd);
    modelRuntime = await pi.ModelRuntime.create({
      authPath: join(agentDir, 'auth.json'), modelsPath: null, modelsStorePath: join(agentDir, 'catalog'),
      allowModelNetwork: false, refreshOnCreate: false,
    });
    modelRuntime.getAuth = async () => undefined;
    const model = {
      id: 'synthetic', provider: 'pi-context-test', name: 'Synthetic', api: 'openai-completions',
      baseUrl: '', reasoning: false, input: ['text'], contextWindow: 122880, maxTokens: 8192,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    };
    ({ session } = await pi.createAgentSession({
      cwd, agentDir, settingsManager, sessionManager, modelRuntime, model, resourceLoader, noTools: 'builtin',
    }));
    session.agent.streamFunction = streamFn ?? (() => { throw new Error('No model in isolated Pi'); });
    const errors = [];
    await session.bindExtensions({ onError: e => errors.push(e.message) });
    const check = () => {
      if (closed) throw new Error('Synthetic Pi session closed');
      if (errors.length) throw new Error(errors.join('\n'));
      if (sessionManager.getSessionFile()) throw new Error('Expected a memory-only Pi session');
    };
    check();
    const project = async messages => {
      const result = await session.agent.transformContext(messages);
      check();
      return result;
    };
    return {
      version: pi.VERSION, session, project, close,
      async compact(newMessages) {
        for (const message of newMessages) sessionManager.appendMessage(message);
        await session.compact();
        check();
        return project(sessionManager.buildSessionProjection().messages);
      },
      async recall(ref) {
        const tool = session.agent.state.tools.find(t => t.name === 'recall_result');
        if (!tool) throw new Error('Recall is disabled');
        const result = await tool.execute('test', { ref });
        check();
        const { ref: _ref, ...source } = result.details;
        return { text: result.content[0].text, source };
      },
    };
  } catch (error) {
    await close();
    throw error;
  }
}
