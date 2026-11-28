// ---------------------------------------------------------------------------
// opencode long-term memory plugin (Dreaming-style) — OpenCode v2
//
// WRITE  — memory_* tools: the agent stores explicit facts at call time.
// DREAM  — when a session goes idle, ctx.generate.text() synthesises new
//          facts / updates the summary. No headless child sessions are needed:
//          generate.text is a self-contained LLM call with zero tools, zero
//          history, and no persistent session — naturally contained.
// SURFACE— a <memory> block (summary + top facts) is injected into every
//          prompt via the context hook.
//
// Scope & privacy policy lives in core.ts (projectVisible / readableEntries /
// consolidationEntries / readQuery): every tool and every prompt builder goes
// through it. Project-scoped entries never cross project directories; local-
// only entries never reach any model-visible path.
// ---------------------------------------------------------------------------

import type { Plugin as PluginNS } from "@opencode/plugin"
type Plugin = PluginNS.Plugin
type PluginContext = PluginNS.Context

import {
  addEntry,
  applyConsolidation,
  applyIrrelevantFeedback,
  applySurfaceFeedback,
  applyUsefulFeedback,
  consolidationEntries,
  coreSlot,
  DAY,
  extractJson,
  findSimilar,
  findWritableTarget,
  KEYWORD_BONUS,
  clearProjectEntries,
  passesRelevanceGate,
  prune,
  readQuery,
  readableEntries,
  retrieve,
  score,
  type Entry,
  type RankedMemory,
} from "./core.js"
import { CONFIG, CONSOLIDATION_TITLE, RERANK_TITLE } from "./config.js"
import { rerankCandidates } from "./rerank.js"
import { getState, getStore, saveState, withLock, writeStore } from "./store.js"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function now() {
  return Date.now()
}

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms))
}

type LogLevel = "debug" | "info" | "warn" | "error"

function log(
  level: LogLevel,
  message: string,
  extra?: Record<string, unknown>,
): void {
  if (level === "debug" && !CONFIG.debug) return
  const prefix = "[opencode-memory]"
  const extraStr = extra ? ` ${JSON.stringify(extra)}` : ""
  if (level === "error") {
    console.error(`${prefix} ${message}${extraStr}`)
  } else if (level === "warn") {
    console.warn(`${prefix} ${message}${extraStr}`)
  } else {
    console.log(`${prefix} ${message}${extraStr}`)
  }
}

// ---------------------------------------------------------------------------
// Consolidation (DREAM) — v2: uses ctx.generate.text instead of child sessions
// ---------------------------------------------------------------------------

/** Set of session IDs currently being consolidated (prevents re-entry). */
let consolidationIDs = new Set<string>()
let queue: string[] = []
let processing = false
const debounces = new Map<string, ReturnType<typeof setTimeout>>()
let ctxRef: PluginContext | undefined = undefined

function enqueue(sessionID: string) {
  if (queue.includes(sessionID)) return
  queue.push(sessionID)
  void pump()
}

// Second-pass semantic dedup via generate.text (v2: no child session)
async function dedupCheck(
  generateText: (input: {
    model?: { providerID: string; id: string }
    prompt: string
  }) => Promise<{ text: string }>,
  model: { providerID: string; id: string } | undefined,
  entries: Entry[],
  candidates: { text: string }[],
): Promise<Set<number>> {
  const skip = new Set<number>()
  if (candidates.length === 0 || entries.length === 0) return skip
  const entryLines = entries
    .map((e) => `${e.id} | ${e.source} | ${e.category} | ${e.text}`)
    .join("\n")
  const candidateLines = candidates.map((c, i) => `[${i}] ${c.text}`).join("\n")
  const prompt = `You are a deduplication checker for a memory store.

EXISTING MEMORY ENTRIES:
${entryLines}

CANDIDATE NEW FACTS:
${candidateLines}

For each candidate that is semantically equivalent to an existing entry (same meaning, ANY language, paraphrase — e.g. "the user likes green" == "L'utente preferisce il verde"), reply with that candidate's index in "duplicates". An entry with source=explicit always wins over a candidate. Candidates that describe something NEW are not duplicates.

REPLY WITH STRICT JSON ONLY:
{"duplicates":[0,2]}`
  try {
    const res = await generateText({
      model,
      prompt,
    })
    const answer = res.text
    if (!answer.trim()) return skip
    const parsed = extractJson(answer)
    const dups = Array.isArray(parsed?.duplicates) ? parsed.duplicates : []
    for (const d of dups) {
      const idx = Number(d)
      if (Number.isInteger(idx) && idx >= 0 && idx < candidates.length) skip.add(idx)
    }
    log("debug", "dedup check", { candidates: candidates.length, duplicates: skip.size })
  } catch (err) {
    log("debug", "dedup check failed", { error: String(err) })
  }
  return skip
}

async function pump() {
  if (processing) return
  processing = true
  try {
    while (queue.length) {
      const id = queue.shift()!
      try {
        await consolidate(id)
      } catch (err) {
        log("warn", "consolidation failed", { sessionID: id, error: String(err) })
      }
    }
  } finally {
    processing = false
  }
}

function scheduleConsolidation(sessionID: string) {
  if (CONFIG.off) return
  if (!CONFIG.auto) return // 自动记忆默认关闭,只保留 memory_* 显式写入
  if (consolidationIDs.has(sessionID)) return
  const existing = debounces.get(sessionID)
  if (existing) clearTimeout(existing)
  const timer = setTimeout(() => {
    debounces.delete(sessionID)
    enqueue(sessionID)
  }, CONFIG.delayMs)
  debounces.set(sessionID, timer)
}

async function consolidate(sessionID: string): Promise<void> {
  const ctx = ctxRef!
  if (!ctx) return
  log("debug", "consolidate start", { sessionID })

  // --- resolve session info ---
  let session: any
  try {
    session = await ctx.session.get({ sessionID })
  } catch {
    log("debug", "consolidation skipped: session not found", { sessionID })
    return
  }
  const directory: string | undefined = session?.location?.directory
  log("debug", "sessionInfo result", {
    sessionID,
    ok: !!session,
    title: session?.title,
    directory,
  })

  const state = await getState()
  log("debug", "state loaded", { sessionID, marked: state.sessions[sessionID] ?? 0 })

  // --- resolve model for generate.text ---
  const modelRef: { providerID: string; id: string } | undefined = (() => {
    if (session?.model?.providerID && session?.model?.id) {
      return { providerID: session.model.providerID, id: session.model.id }
    }
    return undefined
  })()
  const generateText = (input: {
    model?: { providerID: string; id: string }
    prompt: string
  }): Promise<{ text: string }> => {
    return ctx.generate.text({
      model: input.model ?? modelRef,
      prompt: input.prompt,
    })
  }

  // --- load messages (v2: ctx.session.context) ---
  let messages: any[]
  try {
    messages = await ctx.session.context({ sessionID })
    log("debug", "messages loaded", { sessionID, count: messages?.length ?? -1 })
  } catch {
    log("debug", "consolidation skipped: cannot load context", { sessionID })
    return
  }

  // If the last message is an assistant message still streaming (no
  // time.completed yet), the conversation is not finished.
  const lastMsg = messages[messages.length - 1]
  if (lastMsg?.type === "assistant" && !lastMsg?.time?.completed) {
    log("debug", "consolidation skipped: response still streaming", { sessionID })
    return
  }
  const lastTs = messages.reduce(
    (max: number, m: any) =>
      Math.max(max, m?.time?.completed ?? m?.time?.created ?? 0),
    0,
  )
  log("debug", "lastTs computed", {
    sessionID,
    lastTs,
    marked: state.sessions[sessionID] ?? 0,
  })
  if (lastTs <= (state.sessions[sessionID] ?? 0)) return

  // Two-phase guard: if a consolidation for this session is already in
  // progress (and not stale), skip.
  const ip = state.inProgress?.[sessionID]
  if (ip) {
    if (now() - ip.startedAt < CONFIG.inProgressTimeoutMs) {
      log("debug", "consolidation skipped: already in progress", { sessionID })
      return
    }
    log("debug", "recovering stale inProgress", {
      sessionID,
      startedAt: ip.startedAt,
    })
  }

  // --- build transcript from v2 messages ---
  const transcript = messages
    .filter((m: any) => m.type === "user" || m.type === "assistant")
    .map((m: any) => {
      const role = m.type ?? "unknown"
      const text = (m.content ?? [])
        .filter((c: any) => c.type === "text")
        .map((c: any) => c.text)
        .join("\n")
      return `${role}: ${text}`
    })
    .join("\n\n")
    .slice(-CONFIG.transcriptChars)

  const messageIDs = messages
    .filter((m: any) => m.id)
    .map((m: any) => String(m.id))
    .slice(-20)

  const store = await getStore()
  const visible = consolidationEntries(store, directory)
  const entriesBlock =
    visible.length === 0
      ? "(none)"
      : visible
          .map(
            (e) =>
              `- [${e.id}] (${e.scope}/${e.category}, w=${e.weight.toFixed(1)}, source=${e.source}) ${e.text}`,
          )
          .join("\n")

  const prompt = `You are the memory consolidation module of opencode. You silently read a finished conversation and update the long-term memory store.

TASKS:
1. new: facts about the user (preferences, constraints, personal details, decisions, project state) that are NOT already in memory. Be concise, third person ("The user...").
2. update: only entries whose fact genuinely CHANGED in the conversation (e.g. "The user changed jobs" replaces the old one). Never use update for mere reformulation.
3. delete: ids of entries that are outdated or contradicted.
4. conflicts: if the conversation STRONGLY contradicts an entry tagged source=explicit (the user says something that invalidates it, e.g. "I always use npm" vs "from now on I use Bun everywhere"), report it here with the entry id and a short evidence quote. Never modify or delete that entry — reporting is enough; the user resolves the conflict.
5. summary: 2-5 sentence summary of who the user is and how they like to work. NEVER include sensitive data (credentials, tokens, passwords) in the summary.

SOURCE HIERARCHY (critical):
- Entries tagged source=explicit were stated directly by the user and ALWAYS win over source=dreamed (inferred) ones.
- NEVER add a "new" fact that is semantically equivalent to an explicit entry. Equivalence is BROAD: same meaning in ANY language, different wording, or paraphrase — e.g. "The user likes green" == "L'utente preferisce il verde", "the user codes in Rust" == "all'utente piace programmare in Rust", "the user prefers Rust" == "the user uses Rust".
- ANY fact about the same user attribute/topic as an existing entry (same preference, skill, habit, constraint, decision) is a DUPLICATE, regardless of wording or language. Only add a new fact when it describes a DIFFERENT attribute.
- NEVER delete or update explicit entries, even when the conversation contradicts them: use the "conflicts" task instead.
- If a "new" fact duplicates a DREAMED entry, put the old dreamed entry's id in "delete" and the better formulation in "new" — exactly one entry survives.
- If a dreamed entry contradicts an explicit one, put the dreamed entry's id in "delete".

RULES:
- Do NOT invent facts; extract only what the conversation actually says.
- Skip trivial small talk and one-off actions.
- If nothing new, return empty arrays but still a summary ("" if no change).
- Write facts in the same language the user used in the conversation.
- Existing entries may be written in a DIFFERENT language: compare MEANING, not wording. Before adding a fact, ask yourself "does any existing entry already state this?" — if yes, it is a duplicate.
- scope "project" ONLY for facts tied to this specific codebase; everything else "global".
- Optionally attach "confidence" (0-1) to each new fact: how sure the conversation supports it.

RESPOND WITH STRICT JSON ONLY. No markdown fences, no commentary, nothing before or after:
{"new":[{"text":"...","category":"user|project|workflow|preferences|decisions|status|environment|other","scope":"global|project","confidence":0.9}],"update":[{"id":"...","text":"..."}],"delete":["..."],"conflicts":[{"id":"...","evidence":"..."}],"summary":"..."}

CURRENT MEMORY ENTRIES:
${entriesBlock}

TRANSCRIPT (session title: ${session.title}):
${transcript}`

  // Phase 1: record intent
  state.inProgress![sessionID] = { targetTs: lastTs, startedAt: now() }
  await saveState(state)

  consolidationIDs.add(sessionID)
  try {
    // --- MAIN CONSOLIDATION via generate.text (v2) ---
    const res = await generateText({ model: modelRef, prompt })
    const answer = res.text
    if (!answer) throw new Error("consolidation returned empty response")
    const parsed = extractJson(answer)
    if (!parsed || !Array.isArray(parsed.new))
      throw new Error("consolidation returned no usable JSON")

    if (Array.isArray(parsed.new) && parsed.new.length > 0 && visible.length > 0) {
      const skip = await dedupCheck(generateText, modelRef, visible, parsed.new)
      if (skip.size > 0) {
        log("debug", "dedup applied", {
          skipped: skip.size,
          texts: parsed.new
            .filter((_: any, i: number) => skip.has(i))
            .map((x: any) => x?.text),
        })
        parsed.new = parsed.new.filter((_: any, i: number) => !skip.has(i))
      }
    }

    await withLock(async () => {
      const fresh = await getStore()
      applyConsolidation(fresh, parsed, directory, now(), log, {
        sessionID,
        messageIDs,
      })
      prune(fresh, now(), CONFIG.maxEntries)
      await writeStore(fresh)
    })

    // Phase 2: commit the timestamp
    state.sessions[sessionID] = lastTs
    log("info", "consolidated session", {
      sessionID,
      newFacts: parsed.new?.length ?? 0,
    })
  } catch (err) {
    log("warn", "consolidation error", { sessionID, error: String(err) })
  } finally {
    delete state.inProgress![sessionID]
    consolidationIDs.delete(sessionID)
    await saveState(state).catch(() => {})
  }
}

// ---------------------------------------------------------------------------
// GC (v2: no session.list / session.delete — kept as a swappable no-op hook)
// ---------------------------------------------------------------------------

async function gcConsolidationChildren() {
  // v2 plugin context has no session.list or session.delete.
  // ctx.generate.text leaves no orphaned sessions, so GC is unnecessary.
}

async function sweep() {
  if (CONFIG.off) return
  await gcConsolidationChildren()
  try {
    // v2: no session.list available from the plugin context.
    // The sweep was a safety net for sessions missed by the idle event handler
    // (e.g. restarts). Without list, best-effort is to re-schedule the idle
    // event bridge: sessions that are already marked in state are skipped.
    log("debug", "sweep skipped: no session.list in v2 plugin context")
  } catch (err) {
    log("warn", "sweep failed", { error: String(err) })
  }
}

// ---------------------------------------------------------------------------
// Memory block injection (proactive surfacing) — v2: ctx.session.hook("context")
// ---------------------------------------------------------------------------

const lastSurface = new Map<string, RankedMemory[]>()

async function sessionTopicQuery(
  sessionID: string,
  ctx: PluginContext,
): Promise<string> {
  try {
    const msgs = (await ctx.session.context({ sessionID })) as any[]
    const lastUser = [...msgs].reverse().find((m: any) => m.type === "user")
    return ((lastUser as any)?.content ?? [])
      .filter((c: any) => c.type === "text")
      .map((c: any) => c.text)
      .join(" ")
  } catch {
    return ""
  }
}

async function rerankCandidatesSafe(
  sessionID: string,
  query: string,
  candidates: RankedMemory[],
  ctx: PluginContext,
): Promise<RankedMemory[]> {
  return rerankCandidates(
    (input) => ctx.generate.text(input),
    sessionID,
    query,
    candidates,
    {
      timeoutMs: CONFIG.rerankTimeoutMs,
      cacheMs: CONFIG.rerankCacheMs,
      log,
    },
  )
}

// Persist surface EXPOSURE at most once per entry per interval.
async function markSurfaced(ids: string[], t = now()) {
  if (ids.length === 0) return
  try {
    await withLock(async () => {
      const s = await getStore()
      const due = ids.some((id) => {
        const e = s.entries.find((x) => x.id === id)
        return !!e && t - (e.lastUsed ?? 0) >= CONFIG.surfaceRefreshMs
      })
      if (!due) return
      applySurfaceFeedback(s, ids, t, CONFIG.surfaceRefreshMs)
      await writeStore(s)
    })
  } catch (err) {
    log("debug", "markSurfaced failed", { error: String(err) })
  }
}

async function buildMemoryBlock(
  sessionID: string,
  ctx: PluginContext,
): Promise<string | undefined> {
  const store = await getStore()
  if (store.entries.length === 0 && !store.summary) return undefined

  let directory: string | undefined
  try {
    const info = await ctx.session.get({ sessionID })
    directory = info?.location?.directory
  } catch {
    directory = undefined
  }
  const t = now()

  const query = await sessionTopicQuery(sessionID, ctx)
  const ranked = retrieve(store, directory, query, t, {
    excludeSensitivity: new Set(["local-only"]),
    candidateCount: CONFIG.rerankCandidates,
  })
  const reranked = CONFIG.rerank
    ? await rerankCandidatesSafe(sessionID, query, ranked, ctx)
    : ranked
  const qualified = CONFIG.rerank
    ? reranked
    : reranked.filter(passesRelevanceGate)
  const top = qualified.slice(0, CONFIG.maxFacts)
  const selectedIds = new Set(top.map((r) => r.entry.id))
  const core = coreSlot(store, directory, selectedIds, t, CONFIG.coreSlot)
  const surfaced: RankedMemory[] = [
    ...top,
    ...core.map((e, i) => ({
      entry: e,
      base: score(e, t),
      keywordHits: 0,
      matches: [],
      core: true,
      rank: top.length + i + 1,
      final: score(e, t),
    })),
  ]
  lastSurface.set(sessionID, surfaced)
  log("debug", "surface ranked", {
    sessionID,
    query: query.slice(0, 80),
    candidates: ranked.length,
    qualified: qualified.length,
    surfaced: surfaced.length,
  })
  void markSurfaced(surfaced.map((r) => r.entry.id), t)

  const lines: string[] = []
  lines.push("<memory>")
  lines.push(
    "The following is long-term memory from previous conversations with this user. Use it to personalize responses and follow established preferences. If something contradicts newer information, trust the newer information.",
  )
  if (store.summary) {
    lines.push(`<summary>${store.summary}</summary>`)
  }
  if (surfaced.length > 0) {
    lines.push("<facts>")
    for (const r of surfaced) {
      const e = r.entry
      const status = e.status === "CONFLICTED" ? ", conflicted" : ""
      lines.push(`- [${e.source}] (${e.category}${status}) ${e.text}`)
    }
    lines.push("</facts>")
  }
  lines.push("</memory>")
  let block = lines.join("\n")
  if (block.length > CONFIG.maxChars) block = block.slice(0, CONFIG.maxChars - 1) + "…"
  return block
}

// ---------------------------------------------------------------------------
// sessionID → directory cache (v2 tool context has no directory field)
// ---------------------------------------------------------------------------

const sessionDirCache = new Map<string, string | undefined>()

async function resolveDir(
  sessionID: string,
  ctx: PluginContext,
): Promise<string | undefined> {
  if (sessionDirCache.has(sessionID)) {
    const cached = sessionDirCache.get(sessionID)
    return cached !== undefined ? cached : undefined
  }
  try {
    const info = await ctx.session.get({ sessionID })
    const dir = info?.location?.directory
    sessionDirCache.set(sessionID, dir)
    return dir
  } catch {
    sessionDirCache.set(sessionID, undefined)
    return undefined
  }
}

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

export default {
  id: "opencode.memory",

  async setup(ctx: PluginContext) {
    ctxRef = ctx

    if (CONFIG.off) {
      log("info", "memory disabled via OPENCODE_MEMORY_OFF=1")
      return
    }

    const loaded = await getStore()
    log(
      "info",
      `memory plugin loaded (${loaded.entries.length} entries, summary ${loaded.summary.length} chars)`,
    )

    // ------ Event subscription (v2: ctx.event.subscribe) ------
    const eventController = new AbortController()
    void (async () => {
      for await (const raw of ctx.event.subscribe({
        signal: eventController.signal,
      })) {
        try {
          const ev = typeof raw === "string" ? JSON.parse(raw) : raw
          if (!ev || typeof ev.type !== "string" || !ev.data) continue
          if (
            ev.type === "session.idle" &&
            ev.data.sessionID
          ) {
            log("debug", "idle event -> schedule", { sessionID: ev.data.sessionID })
            scheduleConsolidation(ev.data.sessionID)
          } else if (
            ev.type === "session.status" &&
            ev.data?.status?.type === "idle" &&
            ev.data.sessionID
          ) {
            log("debug", "status idle event -> schedule", {
              sessionID: ev.data.sessionID,
            })
            scheduleConsolidation(ev.data.sessionID)
          } else if (
            (ev.type === "session.execution.succeeded" ||
              ev.type === "session.execution.failed" ||
              ev.type === "session.execution.interrupted") &&
            ev.data.sessionID
          ) {
            // OpenCode v2.0.x never emits session.idle/session.status; the
            // actual "session went idle" signals are the terminal execution
            // events. Treat any of them as v1's idle trigger for DREAM.
            log("debug", "execution terminal -> schedule", {
              sessionID: ev.data.sessionID,
              type: ev.type,
            })
            scheduleConsolidation(ev.data.sessionID)
          }
        } catch (err) {
          log("debug", "event handler error", { error: String(err) })
        }
      }
    })()

    // ------ System prompt injection (v2: ctx.session.hook("context")) ------
    const contextHook = await ctx.session.hook("context", async (event) => {
      try {
        if (!event.sessionID) return
        if (consolidationIDs.has(event.sessionID)) return
        const block = await buildMemoryBlock(event.sessionID, ctx)
        if (block) {
          event.system.push({ type: "text", text: block })
        }
      } catch (err) {
        log("debug", "context hook error", { error: String(err) })
      }
    })

    // ------ Tools (v2: ctx.tool.transform) ------
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    const toolReg = await ctx.tool.transform((editor) => {
      // ---- memory_read ----
      editor.add({
        options: { codemode: false },
        name: "memory_read",
        description:
          "Read facts stored in long-term memory. Use this when you need the user's preferences, constraints, or project decisions from previous sessions (like ChatGPT's memory recall). Returns global facts plus the CURRENT project's facts; project-scoped facts from other projects are never visible.",
        input: {
          type: "object",
          properties: {
            query: {
              type: "string",
              description:
                "Optional text to filter facts by topic",
            },
            category: {
              type: "string",
              description:
                "Optional category filter: user, project, workflow, preferences, decisions, status, environment, other",
            },
            scope: {
              type: "string",
              enum: ["global", "project"],
              description: "Filter by scope",
            },
          },
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          const store = await getStore()
          const hits = readQuery(store, dir, {
            query: args.query ? String(args.query) : undefined,
            category: args.category ? String(args.category) : undefined,
            scope:
              args.scope === "project"
                ? "project"
                : args.scope === "global"
                  ? "global"
                  : undefined,
          })
          if (hits.length === 0) return { content: "No memory entries found." }
          return {
            content: [
              store.summary ? `Summary: ${store.summary}` : null,
              ...hits.map(
                (e) => `- [${e.id}] (${e.scope}/${e.category}, ${e.source}) ${e.text}`,
              ),
            ]
              .filter(Boolean)
              .join("\n"),
          }
        },
      })

      // ---- memory_write ----
      editor.add({
        options: { codemode: false },
        name: "memory_write",
        description:
          "Store a durable fact about the user or the project in long-term memory so future sessions remember it (like ChatGPT's 'remember that...'). Use for preferences, constraints, personal details, project decisions, and status that should persist. If a CONFLICTED memory is rewritten here it is resolved.",
        input: {
          type: "object",
          properties: {
            fact: {
              type: "string",
              description:
                "The fact to remember, third person about the user, e.g. 'The user prefers TypeScript over JavaScript'",
            },
            category: {
              type: "string",
              description:
                "Optional category: user, project, workflow, preferences, decisions, status, environment, other",
            },
            scope: {
              type: "string",
              enum: ["global", "project"],
              description:
                "'global' applies everywhere; 'project' only in this codebase (default global)",
            },
            tier: {
              type: "string",
              enum: ["core", "archival", "temporary"],
              description:
                "core: always surfaced; archival: surfaced on relevance (default for non-critical facts); temporary: expires automatically",
            },
            ttlHours: {
              type: "number",
              description:
                "Lifetime in hours for tier=temporary (default 24)",
            },
            pinned: {
              type: "boolean",
              description:
                "If true the memory never decays (e.g. identity facts)",
            },
            sensitivity: {
              type: "string",
              enum: ["normal", "private", "local-only"],
              description:
                "local-only: stored on disk only; never surfaced, never included in any prompt, never returned by any tool (manage via files in the memory dir)",
            },
          },
          required: ["fact"],
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          let text = String(args.fact ?? "").trim()
          if (!text) return { content: "No fact provided." }
          let scope: Entry["scope"] = args.scope === "project" ? "project" : "global"
          // 过程流水账(进度快照、阶段状态)没有跨项目的指导价值,只允许项目级:
          // 全局记忆会在每个项目的每一轮被检索,内容却是某个方向的临时进度。
          if (String(args.category ?? "") === "status" && scope === "global") {
            if (!dir) {
              return {
                content:
                  "Refused: category=status (process/progress log) must be project-scoped, but this session has no project directory.",
              }
            }
            scope = "project"
          }
          const tier: Entry["tier"] =
            args.tier === "temporary" || args.tier === "archival" || args.tier === "core"
              ? args.tier
              : undefined
          const sensitivity: Entry["sensitivity"] =
            args.sensitivity === "private" || args.sensitivity === "local-only"
              ? args.sensitivity
              : undefined
          const expiresAt =
            tier === "temporary"
              ? now() + Number(args.ttlHours ?? 24) * 60 * 60 * 1000
              : undefined
          let status = ""
          await withLock(async () => {
            const fresh = await getStore()
            const existing = findWritableTarget(
              fresh.entries,
              text,
              scope,
              dir,
              0.6,
              sensitivity === "local-only",
            )
            if (existing) {
              existing.text = text
              existing.source = "explicit"
              existing.weight = Math.min(4, existing.weight + 0.5)
              existing.lastSeen = now()
              existing.createdBy = "memory_write"
              existing.confidence = 1
              if (tier) existing.tier = tier
              if (existing.tier !== "temporary") existing.expiresAt = undefined
              if (args.pinned === true) existing.pinned = true
              if (args.pinned === false) existing.pinned = false
              if (sensitivity) existing.sensitivity = sensitivity
              if (args.category) existing.category = String(args.category)
              if (scope === "project" && !existing.projectID)
                existing.projectID = dir
              if (existing.status === "CONFLICTED") {
                existing.status = "ACTIVE"
                existing.conflictEvidence = undefined
                existing.conflictAt = undefined
                status = " (conflict resolved)"
              }
            } else {
              addEntry(fresh, {
                text,
                category: String(args.category ?? "other"),
                scope,
                projectID: scope === "project" ? dir : undefined,
                weight: 3,
                lastSeen: now(),
                source: "explicit",
                created: now(),
                createdBy: "memory_write",
                confidence: 1,
                tier:
                  tier ??
                  (String(args.category ?? "other") === "other"
                    ? "archival"
                    : "core"),
                pinned: args.pinned === true ? true : undefined,
                expiresAt,
                sensitivity: sensitivity ?? "normal",
              })
            }
            fresh.updatedAt = now()
            prune(fresh, now(), CONFIG.maxEntries)
            await writeStore(fresh)
          })
          return { content: `Remembered (${scope})${status}: ${text}` }
        },
      })

      // ---- memory_update ----
      editor.add({
        options: { codemode: false },
        name: "memory_update",
        description:
          "Correct an existing memory entry (e.g. the user changed jobs, moved, or a preference changed). Provide either id (from memory_read) or match text; the new fact replaces the old one. Resolves a CONFLICTED entry. Can only touch entries visible in this project.",
        input: {
          type: "object",
          properties: {
            id: {
              type: "string",
              description: "Entry id from memory_read",
            },
            match: {
              type: "string",
              description: "Text of the entry to update",
            },
            fact: {
              type: "string",
              description: "The corrected fact",
            },
          },
          required: ["fact"],
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          const fact = String(args.fact ?? "").trim()
          if (!fact) return { content: "No fact provided." }
          let updated = 0
          let resolvedConflict = false
          await withLock(async () => {
            const fresh = await getStore()
            const visible = readableEntries(fresh, dir)
            const target = args.id
              ? visible.find((e) => e.id === args.id)
              : args.match
                ? findSimilar(visible, String(args.match))
                : undefined
            if (target) {
              target.text = fact
              target.weight = Math.min(4, target.weight + 0.5)
              target.lastSeen = now()
              if (target.status === "CONFLICTED") {
                target.status = "ACTIVE"
                target.conflictEvidence = undefined
                target.conflictAt = undefined
                resolvedConflict = true
              }
              updated = 1
            }
            fresh.updatedAt = now()
            await writeStore(fresh)
          })
          return {
            content: updated
              ? `Updated: ${fact}${resolvedConflict ? " (conflict resolved)" : ""}`
              : "No matching entry found.",
          }
        },
      })

      // ---- memory_why ----
      editor.add({
        options: { codemode: false },
        name: "memory_why",
        description:
          "Explain where a memory entry comes from: provenance (session, messages, extraction time, confidence), lifecycle status and score breakdown. Use when the user asks why a memory exists or whether it can be trusted.",
        input: {
          type: "object",
          properties: {
            id: {
              type: "string",
              description: "Entry id from memory_read",
            },
          },
          required: ["id"],
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          const store = await getStore()
          const e = readableEntries(store, dir).find((x) => x.id === args.id)
          if (!e) return { content: "No memory entry with this id." }
          const t = now()
          const days = Math.max(0, (t - e.lastSeen) / DAY)
          const decay = Math.exp(-days / 45)
          const base = score(e, t)
          const lines: string[] = []
          lines.push(`Text: ${e.text}`)
          lines.push(`Source: ${e.source}${e.createdBy ? ` (via ${e.createdBy})` : ""}`)
          lines.push(
            `Category: ${e.category} | Scope: ${e.scope}${e.projectID ? ` | project: ${e.projectID}` : ""}`,
          )
          if (e.source === "dreamed") {
            lines.push(
              `Extracted: ${e.extractedAt ? new Date(e.extractedAt).toISOString() : "unknown"}`,
            )
            if (e.sourceSessionID) lines.push(`From session: ${e.sourceSessionID}`)
            if (e.sourceMessageIDs?.length)
              lines.push(`From messages: ${e.sourceMessageIDs.join(", ")}`)
            if (e.confidence !== undefined)
              lines.push(`Confidence: ${(e.confidence * 100).toFixed(0)}%`)
          } else {
            lines.push(
              `Stated directly by the user (${e.created ? new Date(e.created).toISOString() : "date unknown"})`,
            )
          }
          lines.push(
            `Lifecycle: ${e.status ?? "ACTIVE"}${e.pinned ? " | pinned (no decay)" : ""}${e.tier ? ` | tier ${e.tier}` : ""}${e.expiresAt ? ` | expires ${new Date(e.expiresAt).toISOString()}` : ""}`,
          )
          if (e.status === "CONFLICTED") {
            lines.push(
              `Conflict: flagged on ${e.conflictAt ? new Date(e.conflictAt).toISOString() : "?"}`,
            )
            lines.push(`Evidence: ${e.conflictEvidence ?? "—"}`)
            lines.push("Resolve it with memory_update (new fact) or memory_write (rewrite).")
          }
          lines.push(`Weight: ${e.weight.toFixed(2)} (base importance, never decayed in place)`)
          lines.push(
            `Usage: surfaced ${e.surfacedCount ?? 0}x (last ${e.lastSurfaced ? new Date(e.lastSurfaced).toISOString() : "never"}), helpful ${e.helpfulCount ?? 0}, irrelevant ${e.irrelevantCount ?? 0}`,
          )
          lines.push(
            `Score (now): ${base.toFixed(3)} = (${e.weight.toFixed(2)} + source bonus + utilization) × decay ${decay.toFixed(3)} (age since last confirmation ${Math.round(days)}d)`,
          )
          for (const [sid, ranked] of lastSurface) {
            const hit = ranked.find((r) => r.entry.id === e.id)
            if (hit) {
              lines.push(`Last surfacing (session ${sid}):`)
              lines.push(`  Base score: ${hit.base.toFixed(2)}`)
              lines.push(
                `  Keyword match: ${hit.keywordHits > 0 ? `+${hit.keywordHits * KEYWORD_BONUS} (${hit.keywordHits} hits)` : "+0"}`,
              )
              lines.push(`  Core slot: ${hit.core ? "yes" : "no"}`)
              lines.push(`  Final rank: #${hit.rank}`)
            }
          }
          lines.push(`Sensitivity: ${e.sensitivity ?? "normal"}`)
          return { content: lines.join("\n") }
        },
      })

      // ---- memory_inspect ----
      editor.add({
        options: { codemode: false },
        name: "memory_inspect",
        description:
          "Inspect the memory store: stats (counts by source/scope/tier/status, context cost), recent entries, conflicts awaiting resolution, project-scoped entries, or the 'why surfaced' breakdown of the current session's retrieval. All views are limited to entries visible in this project.",
        input: {
          type: "object",
          properties: {
            show: {
              type: "string",
              enum: ["stats", "recent", "conflicts", "project", "surfaced"],
              description: "View to show (default stats)",
            },
            limit: {
              type: "number",
              description: "Max entries in list views (default 10)",
            },
          },
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          const store = await getStore()
          const s = readableEntries(store, dir)
          const full = store
          const show = args.show ?? "stats"
          const limit = Math.max(1, Math.min(50, Number(args.limit ?? 10)))
          const out: string[] = []
          if (show === "stats") {
            const explicit = s.filter((e) => e.source === "explicit").length
            const dreamed = s.filter((e) => e.source === "dreamed").length
            const global = s.filter((e) => e.scope === "global").length
            const project = s.filter((e) => e.scope === "project").length
            const core = s.filter((e) => e.tier === "core").length
            const archival = s.filter((e) => e.tier === "archival").length
            const temporary = s.filter((e) => e.tier === "temporary").length
            const pinned = s.filter((e) => e.pinned).length
            const conflicted = s.filter((e) => e.status === "CONFLICTED").length
            const superseded = s.filter((e) => e.status === "SUPERSEDED").length
            const privateCount = s.filter((e) => e.sensitivity === "private").length
            const avgChars = s.length
              ? Math.round(s.reduce((a, e) => a + e.text.length, 0) / s.length)
              : 0
            const catCounts = new Map<string, number>()
            for (const e of s)
              catCounts.set(e.category, (catCounts.get(e.category) ?? 0) + 1)
            out.push("OpenCode Memory (visible in this project)")
            out.push("")
            out.push(`Stored: ${s.length}   Explicit: ${explicit}   Dreamed: ${dreamed}`)
            out.push(`Global: ${global}   Project: ${project}`)
            out.push(
              `Tier: core ${core} | archival ${archival} | temporary ${temporary} | pinned ${pinned}`,
            )
            out.push(
              `Status: conflicted ${conflicted} | superseded (tombstones) ${superseded}`,
            )
            out.push(`Sensitivity: private ${privateCount}`)
            out.push(
              `Categories: ${[...catCounts.entries()]
                .map(([c, n]) => `${c} ${n}`)
                .join(", ")}`,
            )
            out.push(
              `Summary: ${full.summary.length} chars   Avg fact: ${avgChars} chars   Est. full context cost: ${Math.round((full.summary.length + s.reduce((a, e) => a + e.text.length, 0)) / 4)} tokens`,
            )
            const totalSurface = [...lastSurface.values()].reduce(
              (a, r) => a + r.length,
              0,
            )
            out.push(`Surfaced in last prompts: ${totalSurface}/${s.length}`)
            out.push(
              "(local-only entries are never listed here; manage them via the files in the memory dir)",
            )
          } else if (show === "recent") {
            const list = [...s].sort((a, b) => b.created - a.created).slice(0, limit)
            out.push(`Recent ${list.length} entries:`)
            for (const e of list) {
              out.push(
                `- [${e.id}] (${e.scope}/${e.category}, ${e.source}${e.status === "CONFLICTED" ? ", conflicted" : ""}) ${e.text}`,
              )
            }
          } else if (show === "conflicts") {
            const list = s.filter((e) => e.status === "CONFLICTED")
            if (list.length === 0) {
              out.push("No conflicts awaiting resolution.")
            } else {
              out.push(
                `${list.length} conflicted explicit memor${list.length === 1 ? "y" : "ies"} (resolve with memory_update):`,
              )
              for (const e of list) {
                out.push(`- [${e.id}] ${e.text}`)
                out.push(
                  `  evidence: ${e.conflictEvidence ?? "—"} (flagged ${e.conflictAt ? new Date(e.conflictAt).toISOString() : "?"})`,
                )
              }
            }
          } else if (show === "project") {
            const list = s
              .filter((e) => e.scope === "project" && e.projectID === dir)
              .slice(0, limit)
            out.push(
              `Project entries (directory: ${dir ?? "unknown"}) — ${list.length}/${s.filter((e) => e.scope === "project").length}:`,
            )
            for (const e of list) {
              out.push(`- [${e.id}] (${e.category}, ${e.source}) ${e.text}`)
            }
          } else if (show === "surfaced") {
            const sid = context.sessionID ?? ""
            const ranked = lastSurface.get(sid)
            if (!ranked || ranked.length === 0) {
              out.push(
                "No memory surfaced for this session yet. Send a message to trigger retrieval.",
              )
            } else {
              out.push(`Why was this memory surfaced? (session ${sid}, latest retrieval)`)
              out.push("")
              for (const r of ranked) {
                const e = r.entry
                out.push(`Memory: "${e.text}"`)
                out.push(`  Base score:      ${r.base.toFixed(2)}`)
                out.push(
                  `  Keyword match:   ${r.keywordHits > 0 ? `+${(r.keywordHits * KEYWORD_BONUS).toFixed(2)} (${r.keywordHits} hits)` : "+0.00"}`,
                )
                out.push(`  Core bonus:      ${r.core ? "yes" : "no"}`)
                out.push(`  Final rank:      #${r.rank}`)
                out.push("")
              }
            }
          }
          return { content: out.join("\n") }
        },
      })

      // ---- memory_useful ----
      editor.add({
        options: { codemode: false },
        name: "memory_useful",
        description:
          "Tell the memory system that a surfaced memory was actually useful. Improves its future ranking, slows its decay and counts as a confirmation that the fact is still current.",
        input: {
          type: "object",
          properties: {
            id: {
              type: "string",
              description: "Entry id from memory_read",
            },
          },
          required: ["id"],
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          let ok = false
          await withLock(async () => {
            const fresh = await getStore()
            const visible = readableEntries(fresh, dir)
            if (!visible.some((e) => e.id === args.id)) return
            ok = applyUsefulFeedback(fresh, args.id, now())
            if (ok) {
              fresh.updatedAt = now()
              await writeStore(fresh)
            }
          })
          return { content: ok ? "Noted as useful." : "No memory entry with this id." }
        },
      })

      // ---- memory_irrelevant ----
      editor.add({
        options: { codemode: false },
        name: "memory_irrelevant",
        description:
          "Tell the memory system that a surfaced memory was NOT relevant to the current task. Lowers its future ranking. Does not affect factual recency.",
        input: {
          type: "object",
          properties: {
            id: {
              type: "string",
              description: "Entry id from memory_read",
            },
          },
          required: ["id"],
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          let ok = false
          await withLock(async () => {
            const fresh = await getStore()
            const visible = readableEntries(fresh, dir)
            if (!visible.some((e) => e.id === args.id)) return
            ok = applyIrrelevantFeedback(fresh, args.id, now())
            if (ok) {
              fresh.updatedAt = now()
              await writeStore(fresh)
            }
          })
          return {
            content: ok ? "Noted as irrelevant." : "No memory entry with this id.",
          }
        },
      })

      // ---- memory_forget ----
      editor.add({
        options: { codemode: false },
        name: "memory_forget",
        description:
          "Remove a fact from long-term memory. Provide either id (from memory_read) or text to match. Can only remove entries visible in this project.",
        input: {
          type: "object",
          properties: {
            id: {
              type: "string",
              description: "Entry id from memory_read",
            },
            match: {
              type: "string",
              description: "Text of the entry to delete",
            },
          },
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          let removed = 0
          await withLock(async () => {
            const fresh = await getStore()
            const forgettable = new Set(readableEntries(fresh, dir).map((e) => e.id))
            const before = fresh.entries.length
            fresh.entries = fresh.entries.filter((e) => {
              if (!forgettable.has(e.id)) return true
              if (args.id && e.id === args.id) return false
              if (args.match) {
                const m = String(args.match).toLowerCase()
                if (m.length > 3 && e.text.toLowerCase().includes(m)) return false
              }
              return true
            })
            removed = before - fresh.entries.length
            if (removed) fresh.summary = ""
            fresh.updatedAt = now()
            await writeStore(fresh)
          })
          return {
            content: removed
              ? `Forgot ${removed} entr${removed === 1 ? "y" : "ies"}.`
              : "No matching entry found.",
          }
        },
      })

      // ---- memory_clear ----
      editor.add({
        options: { codemode: false },
        name: "memory_clear",
        description:
          "Delete stored memory. With scope='project' removes ONLY this project's memories (other projects keep theirs); scope='global' clears shared facts; no argument wipes everything including local-only entries.",
        input: {
          type: "object",
          properties: {
            scope: {
              type: "string",
              enum: ["global", "project"],
              description:
                "Only clear this scope; default clears everything",
            },
          },
          additionalProperties: false,
        },
        async execute(args: any, context) {
          const dir = await resolveDir(context.sessionID, ctx)
          let removed = 0
          await withLock(async () => {
            const fresh = await getStore()
            const before = fresh.entries.length
            if (args.scope === "project") {
              removed = clearProjectEntries(fresh, dir)
            } else if (args.scope === "global") {
              fresh.entries = fresh.entries.filter((e) => e.scope !== "global")
              removed = before - fresh.entries.length
            } else {
              fresh.entries = []
              removed = before
            }
            if (removed) fresh.summary = ""
            fresh.updatedAt = now()
            await writeStore(fresh)
          })
          return {
            content: removed
              ? `Cleared ${removed} memory entr${removed === 1 ? "y" : "ies"}.`
              : "Memory already empty.",
          }
        },
      })
    })

    // Plugin-local `commands/memory.md` files are not discovered by OpenCode
    // when the plugin is loaded from an arbitrary package directory. Register
    // the slash command through the v2 command registry as well, so
    // `/memory write ...` reliably reaches the memory tools instead of being
    // reported as an unknown command.
    const commandReg = await ctx.command.transform((editor) => {
      editor.add({
        name: "memory",
        description: "Read or update long-term memory using the memory_* tools",
        execute: async ({ sessionID, prompt, delivery }) => {
          await ctx.session.prompt({
            sessionID,
            delivery,
            text: [
              "Manage the user's long-term memory using the dedicated memory_* tools.",
              "For a write/remember request, call memory_write with the complete fact; do not merely acknowledge it.",
              "For read, update, forget, clear, inspect, why, useful, or irrelevant requests, call the matching memory_* tool.",
              `User memory request: ${prompt.text}`,
            ].join("\n\n"),
            files: prompt.files,
          })
        },
      })
    })

    // ------ Sweep timers ------
    const timer = setTimeout(() => void sweep(), CONFIG.sweepStartMs)
    const interval = setInterval(() => void sweep(), CONFIG.sweepIntervalMs)

    // ------ Cleanup ------
    return () => {
      clearTimeout(timer)
      clearInterval(interval)
      for (const t of debounces.values()) clearTimeout(t)
      debounces.clear()
      eventController.abort()
      void contextHook.dispose()
      void toolReg.dispose()
      void commandReg.dispose()
    }
  },
} satisfies Plugin
