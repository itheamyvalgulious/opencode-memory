// Optional semantic reranking stage (v1.5.1, migrated to v2 generate.text).
//
// v2 migration: replaces headless child sessions with ctx.generate.text(), a
// self-contained LLM call with zero tools and zero history. No child sessions
// means no orphan cleanup, no SESSION_TOOLS_DENY_ALL, and no session.delete.
// The rerank cache, timeout fallback, and sensitivity filtering are preserved.

import { norm, parseRerankAnswer, type RankedMemory } from "./core.js"

export const RERANK_TITLE = "memory-surfacing"

export type RerankOptions = {
  timeoutMs: number
  cacheMs: number
  log?: (
    level: "debug" | "info" | "warn" | "error",
    message: string,
    extra?: Record<string, unknown>,
  ) => void
}

type CacheEntry = { at: number; order: string[]; abstain?: boolean }
const rerankCache = new Map<string, CacheEntry>()

export function clearRerankCacheForTests() {
  rerankCache.clear()
}

export function applyRerankOrder(
  candidates: RankedMemory[],
  order: string[],
): RankedMemory[] {
  const pos = new Map(order.map((id, i) => [id, i]))
  return [...candidates].sort((a, b) => {
    const pa = pos.get(a.entry.id)
    const pb = pos.get(b.entry.id)
    if (pa === undefined && pb === undefined) return b.base - a.base
    if (pa === undefined) return 1
    if (pb === undefined) return -1
    return pa - pb
  })
}

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms))
}

// Returns the reranked candidates, [] on explicit ABSTENTION, or the input
// unchanged on invalid/timeout/error (deterministic lexical fallback).
// v2: uses generateText instead of child sessions + waitForReply.
export async function rerankCandidates(
  generateText: (input: {
    model?: { providerID: string; id: string }
    prompt: string
  }) => Promise<{ text: string }>,
  sessionID: string,
  query: string,
  candidates: RankedMemory[],
  opts: RerankOptions,
): Promise<RankedMemory[]> {
  if (candidates.length <= 1) return candidates
  const key = norm(query || " ")
  const cached = rerankCache.get(key)
  if (cached && Date.now() - cached.at < opts.cacheMs) {
    if (cached.abstain) return []
    return applyRerankOrder(candidates, cached.order)
  }

  // Defense in depth: never hand local-only facts to the model.
  const visible = candidates.filter(
    (c) => c.entry.sensitivity !== "local-only",
  )
  if (visible.length <= 1) return candidates

  try {
    const lines = visible.map((r, i) => `[${i}] ${r.entry.text}`).join("\n")
    const prompt = `You are a memory retrieval judge. Decide which candidate memories actually help answer the user's question, then rank ONLY those, most relevant first. Use semantics, not just keywords: paraphrase and synonyms count. A memory that merely shares a word or an adjacent topic but does NOT answer the question must be excluded.

REPLY WITH STRICT JSON ONLY, nothing else:
- {"order":[i,j,...]} with the indices of relevant candidates, best first (reorder ALL relevant ones)
- {"order":[]} if NO candidate actually answers the question

QUESTION: ${query || "(empty)"}

CANDIDATES:
${lines}`

    // v2: generate.text with race-based timeout
    const answer: string = await Promise.race([
      generateText({ prompt }).then((r) => r.text),
      sleep(opts.timeoutMs).then(() => ""),
    ])
    if (!answer) {
      opts.log?.("debug", "rerank timed out; lexical fallback", { sessionID })
      return candidates
    }
    const outcome = parseRerankAnswer(answer, visible.length)
    if (outcome.kind === "abstain") {
      rerankCache.set(key, { at: Date.now(), order: [], abstain: true })
      return []
    }
    if (outcome.kind === "invalid") {
      opts.log?.("debug", "rerank answer unparseable; lexical fallback", {
        sessionID,
      })
      return candidates
    }
    const ids = outcome.order.map((i) => visible[i].entry.id)
    rerankCache.set(key, { at: Date.now(), order: ids })
    const byId = new Map(candidates.map((c) => [c.entry.id, c]))
    const orderedVisible = ids.map((id) => byId.get(id)!).filter(Boolean)
    const rest = candidates.filter((c) => !ids.includes(c.entry.id))
    return [...orderedVisible, ...rest]
  } catch (err) {
    opts.log?.("debug", "rerank failed; lexical fallback", {
      sessionID,
      error: String(err),
    })
    return candidates
  }
}