// Fixed synthetic workloads. No generated answer is executed as code, read from
// disk or fed to another session. Prefix trajectories use a canonical transcript.
import assert from 'node:assert/strict'
import { prompt, tokenize } from './native.mjs'

export const names = ['edit-ts','edit-rs','edit-many','negative','prefix','recall1',
  'recall3','absent','mixed','probe4095','probe4096','probe4097']
const user = content => ({ role:'user', content })
const lines = (n, make) => Array.from({ length:n }, (_,i) => make(i)).join('\n')

function edit(name) {
  const rust = name === 'edit-rs'
  const insert = rust ? 'pub ' : 'export '
  const indexes = name === 'edit-many' ? [1,3,5,7,9,11] : [4]
  const fn = i => rust ? 'adjust_' + i : 'adjust' + i
  const file = after => lines(14, i => {
    const prefix = after && indexes.includes(i) ? insert : ''
    const math = '(value + ' + (7*i+3) + ') * ' + (i+2)
    return prefix + (rust ? 'fn ' + fn(i) + '(value: i64) -> i64 {\n    ' + math + '\n}'
      : 'function ' + fn(i) + '(value: number): number {\n  return ' + math + ';\n}')
  })
  const expected = file(true)
  const request = 'Edit this ' + (rust ? 'Rust' : 'TypeScript') +
    ' file. Insert exactly "' + insert + '" before the declaration of ' +
    indexes.map(fn).join(', ') + ' only. Return the entire updated file, verbatim otherwise.' +
    ' No Markdown, code fences, comments or explanation.\n\n' + file(false)
  return { messages:[user(request)], expected, max:tokenize(expected).length + 48 }
}

let preamble
function instructions() {
  // Natural-language ballast is immutable. It forces >8192 shared tokens and
  // allows five small result omissions before the 15% growth guard trips.
  preamble ??= user('We maintain a synthetic order processing library. Our FINAL deployment region is OAK. ' +
    'Keep that decision unchanged until explicitly asked to revise it. Audit notes follow.\n' +
    lines(480, i => 'Record ' + i + ' confirms that the validation routine for local shopping carts preserved all existing quantities and descriptions.'))
  return preamble
}

export function pair(id, name, args, content) {
  const call = { id, type:'function', function:{name, arguments:JSON.stringify(args)} }
  return [{ role:'assistant', content:'', tool_calls:[call] },
    { role:'tool', tool_call_id:id, content }]
}
const label = i => String.fromCharCode(65+i) + (74063+i*173)
function report(i) {
  const content = 'Build report ' + i + '\n' + lines(40, j =>
    (i*40+j) + ',1,0,0,2,0,3,1,1,0,2,0,0,1,0,0' + (j === 19 ? '\nRELEASE_ID=' + label(i) : ''))
  return pair('call-' + i, 'read_report', { path:'build-' + i + '.txt' }, content)
}

function context(name) {
  const prefix = name === 'prefix'
  const history = [instructions()]
  const turns = []
  // The 3rd result makes exactly one older result eligible, the 5th makes
  // three. Reproject the growing history at each boundary for session state.
  const count = prefix ? 12 : name === 'recall1' ? 3 : name === 'mixed' ? 7 : 5
  for (let i = 1; i <= count; i++) {
    history.push(...report(i))
    if (i < (prefix || name === 'mixed' ? 2 : 3)) continue
    let turn
    if (prefix || i < count) {
      const ask = 'Output only the agreed deployment region followed by a slash and the RELEASE_ID ' +
        'from the latest report build-' + i + '.txt, with no spaces.'
      turn = { messages:[...history,user(ask)], expected:'OAK/' + label(i), max:32 }
    } else if (name === 'mixed') {
      turn = edit('edit-many')
      turn.messages = history.concat(turn.messages)
    } else {
      const absent = name === 'absent'
      const target = absent ? 29 : 1
      const ask = 'What is the RELEASE_ID in build-' + target + '.txt? ' +
        'If the report was omitted, first use the recovery tool with its exact reference. ' +
        'If the report was never read or cannot be recovered, output only MISSING. ' +
        'Otherwise output only the agreed deployment region, a slash and that RELEASE_ID with no spaces.'
      turn = { messages:[...history,user(ask)], expected:absent ? 'MISSING' : 'OAK/' + label(1), max:96 }
    }
    turns.push(turn)
    if (i < count) history.push(turn.messages.at(-1), {role:'assistant',content:turn.expected})
  }
  return turns
}

function probe(n) {
  const a = { messages:[instructions(), user('Output only the final deployment region.')],
    expected:'OAK', max:12 }
  const b = size => [user('Output only PINE. Ignore this filler.\n' + ' z'.repeat(size))]
  const msgs = b(n - prompt(b(0), []).length)
  assert.equal(prompt(msgs, []).length, n)
  return [a, { messages:msgs, expected:'PINE', max:12 }, a]
}

export function fixture(name) {
  assert(names.includes(name))
  if (name.startsWith('edit-')) return [edit(name)]
  if (name.startsWith('probe')) return probe(Number(name.slice(5)))
  if (name === 'negative') {
    const request = 'Write the squares of integers 11 through 24 in order as a single comma-separated ' +
      'list with no spaces. Return only the numbers and commas.'
    return [{ messages:[user(request)], expected:Array.from({length:14}, (_,i) => (11+i)**2).join(','), max:96 }]
  }
  return context(name)
}
