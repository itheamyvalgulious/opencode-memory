# v1 → v2 迁移记录

## API 映射表

| v1 (OpenCode v1) | v2 (OpenCode v2.0.18) | 说明 |
|---|---|---|
| `export default async ({client}) => { ... return { tool, event, ... } }` | `export default { id: "opencode.memory", async setup(ctx) { ... return cleanup } } satisfies Plugin` | 类型仅从 `@opencode/plugin` 导入 (`import type { Plugin }`) |
| `client.app.log(...)` | `console.error / console.warn / console.log` | v2 无 app.log |
| `event: async ({event}) => { ... }` | `ctx.event.subscribe({signal})` 异步迭代 | 用 AbortController 停止订阅 |
| `"experimental.chat.system.transform"` | `ctx.session.hook("context", async (event) => { event.system.push({type:"text",text}) })` | 返回 Registration，cleanup 时 dispose |
| `tool: { memory_x: tool({ args, execute }) }` | `ctx.tool.transform((editor) => editor.add({ name, description, input, execute }))` | args → JSON Schema；execute 返回 `{ content }` |
| `tool.schema.string()` / `.enum(...)` | `{ type: "string" }` / `{ type: "string", enum: [...] }` | 纯 JSON Schema |
| `tool.schema.number()` / `.boolean()` | `{ type: "number" }` / `{ type: "boolean" }` | — |
| `Args.describe(...)` | 直接在 property 上写 `description` | — |
| `ctx.directory` (tool execute 上下文) | `ctx.session.get({ sessionID: context.sessionID }).location?.directory` | 工具上下文中无 directory 字段，需按 sessionID 查询 (带缓存) |
| `client.session.get({ path: { id } })` → `res.data` | `ctx.session.get({ sessionID })` → 直接返回 info | 无 .data 包装 |
| `client.session.messages({ path: { id }, query })` → `res.data` | `ctx.session.context({ sessionID })` → `SessionMessage.Info[]` | 消息格式不同：v2 无 `info`/`parts`，改用 `type`/`content` |
| `client.session.create({ body: { title, parentID } })` → `created.data.id` | `ctx.session.create({ title })` → `Session.Info` | v2 create 无 parentID 参数 (不再需要 child session) |
| `client.session.promptAsync(...) + waitForReply(轮询)` | `ctx.generate.text({ model, prompt })` → `{ text }` | 同步返回，无轮询 |
| `client.session.delete` | 不存在 | v2 插件上下文无 session delete；generate.text 不产生孤儿 session |
| `client.session.list` | 不存在 | v2 插件上下文无 session list |
| `SESSION_TOOLS_DENY_ALL` | 不再需要 | generate.text 天然零工具、零历史、零 session |

## DREAM 改用 generate.text 的原因

v1 的 DREAM 流程创建一个 `parentID` 指向被 consolidate 会话的 child session，然后 `promptAsync` + `waitForReply` 循环轮询等待回复。完成后再 `session.delete` 清理 child session。

该方案在 v2 中有两个问题：

1. **v2 插件上下文没有 `session.delete`**。child session 会永久堆积，不可清理。
2. **v2 插件上下文没有 `session.list`**。无法遍历 session 做 GC。

因此 v2 改用 `ctx.generate.text()`。这是一个纯 LLM 调用，**不会创建任何 session**、不挂载任何工具、不携带任何历史记录。天然满足 v1 通过 `SESSION_TOOLS_DENY_ALL` 实现的工具隔离。两步 DREAM（主 consolidation prompt + semantic dedup 二次询问）各自独立调用 `ctx.generate.text`。

## 其他变化

- **Sweep / GC**: v1 的 sweep 在后台周期扫描 `session.list` 寻找未 consolidate 的会话。v2 因无 `session.list` 和 `session.delete`，sweep 降级为空操作。空闲时的 DREAM consolidation 仍通过 idle 事件正常触发。
- **Rerank**: 同样从 child session 改为 `ctx.generate.text`（带 timeout + cache）。
- **清理**: setup 返回 cleanup 函数，清除 timer/interval、abort 事件订阅、dispose 所有 registration。
- **存储格式**: `store.json` / `state.json` / `SUMMARY.md` 完全不变。