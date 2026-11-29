import { describe, it, expect } from 'vitest'
import { AnthropicProvider, type AnthropicMessagesClient } from '../../src/providers/anthropic.js'
import { OpenAICompatibleProvider } from '../../src/providers/openai-compatible.js'
import type { ChunkEvent } from '../../src/provider.js'
import type { Message } from '../../src/messages.js'

const EPH = { type: 'ephemeral' }

async function collect<T>(it: AsyncIterable<T>): Promise<T[]> {
  const out: T[] = []
  for await (const x of it) out.push(x)
  return out
}

// A multi-round tool turn as the runtime sends it: history, current prompt, one
// tool round, and the send-time-only <turn-context> note appended last.
const turn: Message[] = [
  { role: 'user', text: 'earlier question' },
  { role: 'assistant', text: 'earlier answer', toolCalls: [], stopReason: 'end_turn', usage: { inputTokens: 1, outputTokens: 1 } },
  { role: 'user', text: 'list my tasks' },
  { role: 'assistant', toolCalls: [{ id: 'c1', name: 'list_tasks', input: {} }], stopReason: 'tool_use', usage: { inputTokens: 1, outputTokens: 1 } },
  { role: 'tool', toolCallId: 'c1', content: '[]' },
  { role: 'user', text: '<turn-context>\nCurrent time: now\n</turn-context>', volatile: true },
]

function sse(...frames: unknown[]): Response {
  const body = frames.map((f) => `data: ${JSON.stringify(f)}\n\n`).join('') + 'data: [DONE]\n\n'
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })
}

function captureFetch(final: unknown = { choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } }) {
  const calls: Array<{ headers: Record<string, string>; body: any }> = []
  const fetch = (async (_url: unknown, init: RequestInit) => {
    calls.push({ headers: init.headers as Record<string, string>, body: JSON.parse(String(init.body)) })
    return sse(final)
  }) as typeof globalThis.fetch
  return { fetch, calls }
}

describe('OpenAICompatibleProvider prompt caching', () => {
  it('marks system + last non-volatile message for anthropic/* models, not the volatile note', async () => {
    const { fetch, calls } = captureFetch()
    const p = new OpenAICompatibleProvider({ apiKey: 'k', fetch })
    await collect(p.stream(turn, [], { model: 'anthropic/claude-sonnet-4.5', systemPrompt: 'SYS' }))
    const msgs = calls[0]!.body.messages
    expect(msgs[0]).toEqual({ role: 'system', content: [{ type: 'text', text: 'SYS', cache_control: EPH }] })
    // tool result (last stable message) carries the breakpoint
    const tool = msgs.find((m: any) => m.role === 'tool')
    expect(tool.content).toEqual([{ type: 'text', text: '[]', cache_control: EPH }])
    // the volatile note is last and uncached
    expect(msgs[msgs.length - 1]).toEqual({ role: 'user', content: '<turn-context>\nCurrent time: now\n</turn-context>' })
    // exactly two breakpoints
    expect(JSON.stringify(msgs).match(/cache_control/g)).toHaveLength(2)
  })

  it('keeps the cached prefix byte-identical across rounds of one turn', async () => {
    const { fetch, calls } = captureFetch()
    const p = new OpenAICompatibleProvider({ apiKey: 'k', fetch })
    const cfg = { model: 'anthropic/claude-sonnet-4.5', systemPrompt: 'SYS' }
    await collect(p.stream(turn, [], cfg))
    const round2: Message[] = [
      ...turn.slice(0, 5),
      { role: 'assistant', toolCalls: [{ id: 'c2', name: 'list_tasks', input: {} }], stopReason: 'tool_use', usage: { inputTokens: 1, outputTokens: 1 } },
      { role: 'tool', toolCallId: 'c2', content: '[1]' },
      turn[5]!,
    ]
    await collect(p.stream(round2, [], cfg))
    const [a, b] = calls.map((c) => c.body.messages)
    // The previous round's breakpoint message is a one-block array in call 1 and a plain
    // string in call 2 (same text, so the same prompt tokens); everything before round 2's
    // new tool round must otherwise be identical.
    const norm = (ms: any[]) => ms.map((m) => (Array.isArray(m.content) && m.content.length === 1 && m.content[0].type === 'text' ? { ...m, content: m.content[0].text } : m))
    expect(norm(b).slice(0, a.length - 1)).toEqual(norm(a).slice(0, a.length - 1))
  })

  it('sends no cache_control for other models by default', async () => {
    const { fetch, calls } = captureFetch()
    const p = new OpenAICompatibleProvider({ apiKey: 'k', fetch })
    await collect(p.stream(turn, [], { model: 'z-ai/glm-5.2', systemPrompt: 'SYS' }))
    expect(JSON.stringify(calls[0]!.body)).not.toContain('cache_control')
    expect(calls[0]!.body.messages[0]).toEqual({ role: 'system', content: 'SYS' })
  })

  it('explicitBreakpoints overrides the model heuristic (boolean or function)', async () => {
    const on = captureFetch()
    await collect(new OpenAICompatibleProvider({ fetch: on.fetch, promptCache: { explicitBreakpoints: true } })
      .stream(turn, [], { model: 'z-ai/glm-5.2', systemPrompt: 'SYS' }))
    expect(JSON.stringify(on.calls[0]!.body)).toContain('cache_control')
    const off = captureFetch()
    await collect(new OpenAICompatibleProvider({ fetch: off.fetch, promptCache: { explicitBreakpoints: false } })
      .stream(turn, [], { model: 'anthropic/claude-sonnet-4.5', systemPrompt: 'SYS' }))
    expect(JSON.stringify(off.calls[0]!.body)).not.toContain('cache_control')
    const fn = captureFetch()
    await collect(new OpenAICompatibleProvider({ fetch: fn.fetch, promptCache: { explicitBreakpoints: (m) => m.startsWith('google/') } })
      .stream(turn, [], { model: 'google/gemini-3-pro', systemPrompt: 'SYS' }))
    expect(JSON.stringify(fn.calls[0]!.body)).toContain('cache_control')
  })

  it('puts the breakpoint on the last text part of a multimodal user turn, skips image-only', async () => {
    const { fetch, calls } = captureFetch()
    const p = new OpenAICompatibleProvider({ fetch, promptCache: { explicitBreakpoints: true } })
    await collect(p.stream([
      { role: 'user', text: 'see', content: [{ type: 'text', text: 'look' }, { type: 'image', source: { kind: 'url', url: 'https://x/y.png' } }] },
    ], [], { model: 'm' }))
    const parts = calls[0]!.body.messages[0].content
    expect(parts[0]).toEqual({ type: 'text', text: 'look', cache_control: EPH })
    expect(parts[1].cache_control).toBeUndefined()
  })

  it('never marks an empty message', async () => {
    const { fetch, calls } = captureFetch()
    const p = new OpenAICompatibleProvider({ fetch, promptCache: { explicitBreakpoints: true } })
    await collect(p.stream([{ role: 'user', text: '' }], [], { model: 'm' }))
    expect(JSON.stringify(calls[0]!.body)).not.toContain('cache_control')
  })

  it('sends x-session-id (truncated to 256) only when configured', async () => {
    const a = captureFetch()
    await collect(new OpenAICompatibleProvider({ fetch: a.fetch }).stream(turn, [], { model: 'm' }))
    expect(a.calls[0]!.headers['x-session-id']).toBeUndefined()
    expect(a.calls[0]!.body.session_id).toBeUndefined()
    const b = captureFetch()
    await collect(new OpenAICompatibleProvider({ fetch: b.fetch, promptCache: { sessionId: 's'.repeat(300) } }).stream(turn, [], { model: 'm' }))
    expect(b.calls[0]!.headers['x-session-id']).toHaveLength(256)
  })

  it('reports cached / written prompt tokens as subsets of inputTokens', async () => {
    const { fetch } = captureFetch({
      choices: [{ delta: {}, finish_reason: 'stop' }],
      usage: { prompt_tokens: 22694, completion_tokens: 12, prompt_tokens_details: { cached_tokens: 22154, cache_write_tokens: 514 } },
    })
    const events = await collect(new OpenAICompatibleProvider({ fetch }).stream(turn, [], { model: 'm' }))
    const end = events.find((e): e is Extract<ChunkEvent, { type: 'message_end' }> => e.type === 'message_end')!
    expect(end.message.usage).toEqual({ inputTokens: 22694, outputTokens: 12, cacheReadTokens: 22154, cacheCreationTokens: 514 })
  })

  it("reads DeepSeek's native prompt_cache_hit_tokens and omits fields when the upstream reports none", async () => {
    const ds = captureFetch({ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 100, completion_tokens: 1, prompt_cache_hit_tokens: 64 } })
    const e1 = await collect(new OpenAICompatibleProvider({ fetch: ds.fetch }).stream(turn, [], { model: 'm' }))
    expect((e1.at(-1) as any).message.usage).toEqual({ inputTokens: 100, outputTokens: 1, cacheReadTokens: 64 })
    const none = captureFetch()
    const e2 = await collect(new OpenAICompatibleProvider({ fetch: none.fetch }).stream(turn, [], { model: 'm' }))
    expect((e2.at(-1) as any).message.usage).toEqual({ inputTokens: 1, outputTokens: 1 })
  })
})

function captureAnthropic(usage?: Record<string, number>) {
  const calls: any[] = []
  const client = {
    messages: {
      async *stream(args: unknown) {
        calls.push(args)
        yield { type: 'message_start', message: { usage: { input_tokens: 3, output_tokens: 0, ...usage } } } as never
        yield { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 7 } } as never
        yield { type: 'message_stop' } as never
      },
    },
  } as unknown as AnthropicMessagesClient
  return { client, calls }
}

describe('AnthropicProvider prompt caching', () => {
  it('caches system (+ tools) and the last non-volatile message by default', async () => {
    const { client, calls } = captureAnthropic()
    await collect(new AnthropicProvider({ client }).stream(turn, [], { model: 'claude-sonnet-4-6', systemPrompt: 'SYS' }))
    const { system, messages } = calls[0]
    expect(system).toEqual([{ type: 'text', text: 'SYS', cache_control: EPH }])
    const toolMsg = messages.find((m: any) => Array.isArray(m.content) && m.content[0]?.type === 'tool_result')
    expect(toolMsg.content[0].cache_control).toEqual(EPH)
    expect(messages[messages.length - 1]).toEqual({ role: 'user', content: '<turn-context>\nCurrent time: now\n</turn-context>' })
    expect(JSON.stringify(messages).match(/cache_control/g)).toHaveLength(1)
  })

  it('promptCache:false sends the original plain shapes', async () => {
    const { client, calls } = captureAnthropic()
    await collect(new AnthropicProvider({ client, promptCache: false }).stream(turn, [], { model: 'claude-sonnet-4-6', systemPrompt: 'SYS' }))
    expect(calls[0].system).toBe('SYS')
    expect(JSON.stringify(calls[0].messages)).not.toContain('cache_control')
  })

  it('adds cache reads/writes back into inputTokens and reports them', async () => {
    const { client } = captureAnthropic({ input_tokens: 40, cache_read_input_tokens: 22000, cache_creation_input_tokens: 500 })
    const events = await collect(new AnthropicProvider({ client }).stream(turn, [], { model: 'claude-sonnet-4-6' }))
    const end = events.find((e): e is Extract<ChunkEvent, { type: 'message_end' }> => e.type === 'message_end')!
    expect(end.message.usage).toEqual({ inputTokens: 22540, outputTokens: 7, cacheReadTokens: 22000, cacheCreationTokens: 500 })
  })

  it('leaves usage unchanged when the API reports no cache fields', async () => {
    const { client } = captureAnthropic()
    const events = await collect(new AnthropicProvider({ client }).stream(turn, [], { model: 'claude-sonnet-4-6' }))
    expect((events.at(-1) as any).message.usage).toEqual({ inputTokens: 3, outputTokens: 7 })
  })
})
