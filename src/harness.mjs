// The harness: a Claude Agent SDK agent loop with the context engine wired in.
//   SessionStart      -> session resume / post-compaction digest
//   UserPromptSubmit  -> assemble + inject context for the prompt
//   assistant stream  -> ingest decisions / rejections / pitfalls, track context fill
//   PostCompact       -> open a new epoch so the digest is re-injected
//   after each turn   -> self-refinement, then proactive /compact when due

import { query as sdkQuery, tool, createSdkMcpServer } from "@anthropic-ai/claude-agent-sdk";
import { z } from "zod/v4";
import { ContextEngine } from "./engine.mjs";

const TOOL_NAMES = ["ctx_build", "ctx_inject", "ctx_compact"].map((n) => `mcp__ctx__${n}`);

const APPEND = `# Context engine
This harness has a context engine. Text inside <context-engine> tags is memory it recalled from earlier work in this project.
- ctx_build: search that memory when you need an earlier decision, rejected approach or pitfall that is not in view.
- ctx_inject: store a fact worth keeping across sessions and compactions (a decision, a rejected approach and why, an API pitfall, a standing instruction).
- ctx_compact: request compaction once the current turn ends, when the conversation holds a lot that is no longer needed.`;

const text = (t) => ({ content: [{ type: "text", text: String(t) }] });

/**
 * @param {object} o
 * @param {string} [o.cwd]
 * @param {ContextEngine} [o.engine]
 * @param {object} [o.config]      engine config overrides (see DEFAULTS)
 * @param {object} [o.sdkOptions]  passed through to the SDK's query() options
 * @param {Function} [o.queryFn]   SDK query(), replaceable in tests
 */
export function createHarness({ cwd = process.cwd(), engine, config, sdkOptions = {}, queryFn = sdkQuery } = {}) {
  engine ??= new ContextEngine({ cwd, config });
  let sessionId = sdkOptions.resume;
  let model;
  let awaitingUserPrompt = false;

  const ctxServer = createSdkMcpServer({
    name: "ctx",
    version: "0.1.0",
    tools: [
      tool("ctx_build", "Search the context engine's memory (decisions, rejected approaches, API pitfalls, notes) for a query.", { query: z.string().min(1), tokenBudget: z.number().int().min(100).max(8000).optional() }, async (a) => text(engine.build(a.query, a.tokenBudget))),
      tool(
        "ctx_inject",
        "Store a fact in the context engine so it survives compaction and is recalled in later sessions.",
        {
          text: z.string().min(1).max(2000),
          kind: z.enum(["confirmed", "rejected", "pitfall", "note"]).optional().describe("confirmed = a decision made; rejected = an approach ruled out; pitfall = an API gotcha"),
          role: z.enum(["authority", "exemplar", "constraint", "rubric", "metadata"]).optional().describe("authority = standing instruction, injected in every session"),
          confidence: z.number().min(0).max(1).optional(),
        },
        async (a) => {
          const it = engine.addItem({ ...a, sessionId, pinned: true });
          engine.save();
          return text(`stored ${it.id} (${it.kind}/${it.role})`);
        },
      ),
      tool("ctx_compact", "Ask the harness to compact the conversation after this turn. Decisions, rejections and pitfalls are re-injected afterwards.", { reason: z.string().optional() }, async () => {
        if (!sessionId) return text("no active session yet");
        engine.requestCompact(sessionId);
        return text("compaction will run when this turn ends");
      }),
    ],
  });

  const inject = (event, ctx) => (ctx ? { hookSpecificOutput: { hookEventName: event, additionalContext: ctx } } : {});
  const ours = {
    SessionStart: async (i) => inject("SessionStart", engine.onSessionStart(i.session_id, i.source)),
    // Only the prompt the harness itself just sent is a user turn. Later
    // UserPromptSubmit events in the same run are system-injected (a subagent's
    // task prompt, a subagent hand-back, a background-task notification).
    UserPromptSubmit: async (i) => {
      if (!awaitingUserPrompt || i.agent_id || i.prompt.startsWith("/")) return {};
      awaitingUserPrompt = false;
      return inject("UserPromptSubmit", engine.onPrompt(i.session_id, i.prompt));
    },
    PostCompact: async (i) => (engine.onCompacted(i.session_id, { summary: i.compact_summary }), {}),
  };
  const hooks = { ...sdkOptions.hooks };
  for (const [event, fn] of Object.entries(ours)) hooks[event] = [...(hooks[event] || []), { hooks: [fn] }];

  const sp = sdkOptions.systemPrompt;
  const systemPrompt = sp === undefined ? { type: "preset", preset: "claude_code", append: APPEND } : sp?.type === "preset" ? { ...sp, append: [sp.append, APPEND].filter(Boolean).join("\n\n") } : sp;

  // Our own tools never need approval. With a canUseTool callback, approve them
  // there; listing them in allowedTools as well makes the SDK warn on every turn.
  const ask = sdkOptions.canUseTool;
  const canUseTool = ask && ((name, input, o) => (TOOL_NAMES.includes(name) ? { behavior: "allow", updatedInput: input } : ask(name, input, o)));

  async function* run(prompt) {
    awaitingUserPrompt = true;
    const q = queryFn({
      prompt,
      // forwardSubagentText: without it the SDK sends only subagent tool calls, and their findings never reach the digest.
      options: { forwardSubagentText: true, ...sdkOptions, cwd, resume: sessionId, hooks, systemPrompt, mcpServers: { ...sdkOptions.mcpServers, ctx: ctxServer }, allowedTools: [...(sdkOptions.allowedTools || []), ...(ask ? [] : TOOL_NAMES)], ...(ask && { canUseTool }) },
    });
    for await (const m of q) {
      if (m.session_id) sessionId = m.session_id;
      if (m.type === "system" && m.subtype === "init") model = m.model;
      if (m.type === "system" && m.subtype === "compact_boundary" && sessionId) engine.onCompacted(sessionId, { postTokens: m.compact_metadata?.post_tokens });
      if (m.type === "assistant") {
        // A subagent's report arrives as the input of its SubagentHandback call, not as a text block.
        const said = (m.message?.content || []).map((b) => (b.type === "text" ? b.text : b.type === "tool_use" && b.name === "SubagentHandback" ? b.input?.message : "")).filter(Boolean).join("\n");
        engine.onAssistantText(sessionId, said, m.parent_tool_use_id ? "subagent" : "agent");
        if (!m.parent_tool_use_id) engine.onUsage(sessionId, m.message?.usage);
      }
      if (m.type === "result" && sessionId) {
        const mu = m.modelUsage || {};
        const contextWindow = mu[model]?.contextWindow ?? Math.max(0, ...Object.values(mu).map((u) => u.contextWindow || 0));
        engine.onTurnEnd(sessionId, { costUsd: m.total_cost_usd, contextWindow });
      }
      yield m;
    }
  }

  // NOTE: one SDK process per turn (resume by session id). Simple and
  // crash-safe, costs ~1s of startup per turn; switch to streaming input if that matters.
  async function* send(prompt) {
    yield* run(prompt);
    if (!sessionId || String(prompt).startsWith("/compact")) return;
    const d = engine.shouldCompact(sessionId);
    if (!d.compact) return;
    yield { type: "ctx", subtype: "compacting", reason: d.reason };
    yield* run("/compact " + engine.compactInstructions(sessionId));
  }

  return {
    engine,
    send,
    get sessionId() {
      return sessionId;
    },
    status: () => engine.status(sessionId),
  };
}
