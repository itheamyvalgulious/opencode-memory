import { describe, expect, test } from "bun:test"

// Contract check for headless LLM calls after the v2 port.
//
// v1 ran DREAM consolidation and semantic reranking in a headless **child
// session** and had to deny every tool with `{ "*": false }` on promptAsync.
// v2 uses `ctx.generate.text` instead: a bare prompt/response call with no
// session, no history and no tool surface at all. Containment is therefore
// structural — there is nothing to configure, so the regression guard is that
// the child-session plumbing never comes back.

const SOURCES = ["../src/rerank.ts", "../src/index.ts"]

describe("headless LLM calls have no tool surface (v2 generate.text)", () => {
  test("no child-session plumbing in the consolidation or rerank paths", async () => {
    for (const path of SOURCES) {
      const text = await Bun.file(new URL(path, import.meta.url)).text()
      expect(text).not.toContain("promptAsync")
      expect(text).not.toContain("enableTools")
      expect(text).not.toContain("session.create")
    }
  })

  test("generate.text is called with a prompt and never with a tools payload", async () => {
    const index = await Bun.file(new URL("../src/index.ts", import.meta.url)).text()
    const calls = index.match(/generate\.text\(\{[\s\S]*?\}\)/g) ?? []
    expect(calls.length).toBeGreaterThan(0)
    for (const call of calls) expect(call).toContain("prompt")
    for (const call of calls) expect(call).not.toContain("tools")
  })
})