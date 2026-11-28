import { afterEach, describe, expect, test } from "bun:test"
import { applyRerankOrder, clearRerankCacheForTests, rerankCandidates, type RerankOptions } from "../src/rerank.ts"
import type { RankedMemory } from "../src/core.ts"

// Deterministic fake of the v2 `ctx.generate.text` surface used by the
// reranker: one prompt in, one text out. No tools, no session, no history.
type Script = { answer: string; delayMs?: number } | { fail: Error }

function fakeGenerate(script: Script, captured: { prompts: string[] }) {
  return async ({ prompt }: { prompt: string }) => {
    captured.prompts.push(prompt)
    if ("fail" in script) throw script.fail
    if ("delayMs" in script && script.delayMs) await new Promise((r) => setTimeout(r, script.delayMs!))
    return { text: "answer" in script ? script.answer : "" }
  }
}

function cand(id: string, text: string, sensitivity?: "local-only"): RankedMemory {
  return {
    entry: {
      id,
      text,
      category: "other",
      scope: "global",
      weight: 1,
      created: 0,
      lastSeen: 0,
      source: "dreamed",
      tier: "archival",
      status: "ACTIVE",
      sensitivity: sensitivity ?? "normal",
    } as never,
    base: 2,
    keywordHits: 1,
    matches: [{ keyword: "x", kind: "exact", direct: true }],
    core: false,
    rank: 1,
    final: 5,
  }
}

const opts = (over: Partial<RerankOptions> = {}): RerankOptions => ({
  timeoutMs: 500,
  cacheMs: 60_000,
  ...over,
})

afterEach(() => clearRerankCacheForTests())

describe("reranker mechanism (fake generate.text)", () => {
  const candidates = [cand("a", "alpha fact"), cand("b", "beta fact"), cand("c", "gamma fact")]

  test("a valid order reorders candidates", async () => {
    const cap = { prompts: [] as string[] }
    const out = await rerankCandidates(fakeGenerate({ answer: '{"order":[2,0,1]}' }, cap), "s1", "query?", candidates, opts())
    expect(out.map((r) => r.entry.id)).toEqual(["c", "a", "b"])
  })

  test("explicit abstention returns EMPTY (nothing surfaces beyond the core slot)", async () => {
    const cap = { prompts: [] as string[] }
    const out = await rerankCandidates(fakeGenerate({ answer: '{"order":[]}' }, cap), "s1", "query?", candidates, opts())
    expect(out).toEqual([])
  })

  test("unparseable output falls back to the deterministic lexical order", async () => {
    const cap = { prompts: [] as string[] }
    const out = await rerankCandidates(fakeGenerate({ answer: "sorry, I cannot help with that" }, cap), "s1", "query?", candidates, opts())
    expect(out.map((r) => r.entry.id)).toEqual(["a", "b", "c"])
  })

  test("timeout falls back to the lexical order", async () => {
    const cap = { prompts: [] as string[] }
    const out = await rerankCandidates(
      fakeGenerate({ answer: '{"order":[1]}', delayMs: 400 }, cap),
      "s1",
      "query?",
      candidates,
      opts({ timeoutMs: 40 }),
    )
    expect(out.map((r) => r.entry.id)).toEqual(["a", "b", "c"])
  })

  test("generate errors fall back to the lexical order (never throw to the caller)", async () => {
    const cap = { prompts: [] as string[] }
    const out = await rerankCandidates(fakeGenerate({ fail: new Error("boom") }, cap), "s1", "query?", candidates, opts())
    expect(out.map((r) => r.entry.id)).toEqual(["a", "b", "c"])
  })

  test("the call is prompt-only: a single prompt carrying the question and candidates", async () => {
    const cap = { prompts: [] as string[] }
    await rerankCandidates(fakeGenerate({ answer: '{"order":[]}' }, cap), "s1", "why bun?", candidates, opts())
    expect(cap.prompts).toHaveLength(1)
    expect(cap.prompts[0]).toContain("why bun?")
    expect(cap.prompts[0]).toContain("alpha fact")
  })

  test("local-only candidates are filtered out of the prompt (defense in depth)", async () => {
    const cap = { prompts: [] as string[] }
    const mixed = [
      cand("pub1", "public fact one"),
      cand("sec", "the user's API token is abc123", "local-only"),
      cand("pub2", "public fact two"),
    ]
    await rerankCandidates(fakeGenerate({ answer: '{"order":[0]}' }, cap), "s1", "query?", mixed, opts())
    expect(cap.prompts[0]).toContain("public fact")
    expect(cap.prompts[0]).not.toContain("abc123")
    // the secret candidate never enters the ranking either
    const res = await rerankCandidates(fakeGenerate({ answer: '{"order":[]}' }, cap), "s2", "query?", mixed, opts({ cacheMs: 0 }))
    expect(res.map((r) => r.entry.id)).toEqual([])
  })

  test("results are cached per query within the cache window", async () => {
    let calls = 0
    const generate = async () => {
      calls += 1
      return { text: '{"order":[1,0]}' }
    }
    await rerankCandidates(generate, "s1", "same query", candidates, opts())
    const second = await rerankCandidates(generate, "s1", "same query", candidates, opts())
    expect(calls).toBe(1)
    expect(second.map((r) => r.entry.id)).toEqual(["b", "a", "c"])
  })
})

describe("applyRerankOrder", () => {
  test("unranked candidates keep base-score order after the ranked prefix", () => {
    const cands = [
      { entry: { id: "a" } } as never,
      { entry: { id: "b" } } as never,
      { entry: { id: "c" } } as never,
    ].map((x, i) => ({ ...(x as object), base: 10 - i })) as unknown as RankedMemory[]
    const out = applyRerankOrder(cands, ["c"])
    expect(out.map((r) => r.entry.id)).toEqual(["c", "a", "b"])
  })
})