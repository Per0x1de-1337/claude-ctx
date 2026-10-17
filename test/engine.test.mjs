import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { ContextEngine, classify, extractDigest, estimateTokens } from "../src/engine.mjs";
import { createHarness } from "../src/harness.mjs";

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "claude-ctx-test-"));
const mk = (home = tmp(), config = {}) => new ContextEngine({ cwd: "/proj/demo", home, config });

test("classify: decisions, rejections, pitfalls, and what must not match", () => {
  assert.equal(classify("We decided to use Postgres for the orders database because we need transactions.").kind, "confirmed");
  assert.equal(classify("We abandoned the Redis queue approach because it lost jobs on restart.").kind, "rejected");
  assert.equal(classify("Calling fs.renameSync across devices fails with EXDEV on Linux.").kind, "pitfall");
  assert.equal(classify("我们决定采用 SQLite 作为本地存储方案。").kind, "confirmed");
  assert.equal(classify("Maybe we decided on something, should we use Mongo instead"), null, "hedged");
  assert.equal(classify("Have we decided which database to use?"), null, "question");
  assert.equal(classify("We should use Kafka here."), null, "weak signal without a reason");
  assert.equal(classify("We should use Kafka here because ordering across partitions matters to us.").confidence, 0.75);
  assert.equal(classify("The build finished and all files were written."), null);
  assert.equal(classify("The command ran with no output and no error, so `denied.txt` should exist."), null, "all-clear is not a pitfall");
});

test("extractDigest ignores code blocks", () => {
  const got = extractDigest("Summary:\n```js\n// we decided to use eval because reasons\n```\nWe went with the streaming parser because the files are large.");
  assert.equal(got.length, 1);
  assert.match(got[0].text, /streaming parser/);
});

test("estimateTokens counts CJK per character", () => {
  assert.equal(estimateTokens("abcdefgh"), 2);
  assert.equal(estimateTokens("决定采用"), 4);
});

test("cross-session recall, persistence, and no self-recall", () => {
  const home = tmp();
  const a = mk(home);
  a.onSessionStart("s1", "startup");
  assert.equal(a.onPrompt("s1", "We decided to use Postgres for the orders database because we need transactions."), undefined, "a prompt must not recall itself");
  a.onAssistantText("s1", "Noted. We abandoned the Redis queue approach because it lost jobs on restart.");
  a.onTurnEnd("s1", { costUsd: 0.01, contextWindow: 200000 });
  assert.equal(a.onPrompt("s1", "Which database stores the orders?"), undefined, "still in view in the same session");

  const b = mk(home); // new process, new session
  const resume = b.onSessionStart("s2", "startup");
  assert.match(resume, /Previous session/);
  assert.match(resume, /Postgres/);
  assert.match(resume, /rejected[\s\S]*Redis queue/);
  assert.equal(b.onPrompt("s2", "Which database stores the orders?"), undefined, "already injected this epoch, not repeated");
  const c = mk(home); // SDK did not fire SessionStart: the first prompt carries the resume
  assert.match(c.onPrompt("s3", "hello there"), /Previous session[\s\S]*/);
  assert.match(mk(home).onPrompt("s4", "hello there"), /Postgres/);
  assert.match(b.build("orders database"), /Postgres/);
});

test("confidence gate drops low-confidence items; budget caps the rest", () => {
  const e = mk();
  e.addItem({ text: "The orders database is Postgres.", kind: "confirmed", confidence: 0.2, sessionId: "old" });
  assert.equal(e.onPrompt("s1", "Which database stores orders?"), undefined);
  for (let i = 0; i < 50; i++) e.addItem({ text: `Orders database note number ${i}: ${"detail ".repeat(20)}`, kind: "note", confidence: 0.9, sessionId: "old" });
  const out = mk(e.home, { injectBudget: 200 }).onPrompt("s3", "Tell me about the orders database");
  assert.ok(estimateTokens(out) < 320, `over budget: ${estimateTokens(out)}`);
});

test("digest is re-injected exactly once after compaction, rejected first", () => {
  const e = mk();
  e.onPrompt("s1", "We decided to use Postgres for the orders database because we need transactions.");
  e.onAssistantText("s1", "Calling fs.renameSync across devices fails with EXDEV. We abandoned the Redis queue approach because it lost jobs.");
  e.onTurnEnd("s1", {});
  e.onCompacted("s1", { summary: "Chose Postgres." });
  const out = e.onSessionStart("s1", "compact") ?? e.onPrompt("s1", "continue with the next step");
  assert.match(out, /Postgres/);
  assert.match(out, /EXDEV/);
  assert.ok(out.indexOf("Redis") > 0);
  assert.equal(e.onPrompt("s1", "and the step after that one"), undefined, "not injected twice");
});

test("pinned authority items are injected in every new session", () => {
  const home = tmp();
  const a = mk(home);
  a.addItem({ text: "Never push to main directly.", role: "authority", pinned: true, sessionId: "s1" });
  a.save();
  assert.match(mk(home).onSessionStart("s9", "startup"), /Standing instructions[\s\S]*Never push to main/);
});

test("self-refinement: used items gain confidence, ignored ones decay", () => {
  const e = mk();
  const used = e.addItem({ text: "The orders database is Postgres with pgbouncer pooling.", kind: "confirmed", confidence: 0.8, sessionId: "old" });
  const ignored = e.addItem({ text: "The orders export job writes parquet files nightly.", kind: "confirmed", confidence: 0.8, sessionId: "old" });
  assert.ok(e.onPrompt("s1", "How do orders reach the database?"));
  e.onAssistantText("s1", "Orders are written to the Postgres database through pgbouncer pooling.");
  e.onTurnEnd("s1", {});
  assert.ok(used.confidence > 0.8 && used.uses === 1);
  assert.ok(ignored.confidence < 0.8);
});

test("proactive compaction: threshold, floor, cooldown, cap, explicit request", () => {
  const e = mk();
  const s = e.session("s1");
  Object.assign(s, { contextTokens: 40000, contextWindow: 50000 });
  assert.equal(e.shouldCompact("s1").compact, false, "below minTokens");
  Object.assign(s, { contextTokens: 160000, contextWindow: 200000 });
  assert.equal(e.shouldCompact("s1").compact, true);
  e.onCompacted("s1");
  e.onCompacted("s1"); // hook + stream report the same compaction
  assert.equal(s.compactions, 1);
  assert.equal(e.shouldCompact("s1").reason, "cooldown");
  s.lastCompactAt = 0;
  s.compactions = 5;
  assert.equal(e.shouldCompact("s1").reason, "max compactions reached");
  e.requestCompact("s1");
  assert.equal(e.shouldCompact("s1").compact, true);
  assert.equal(mk(tmp(), { autoCompact: false }).shouldCompact("x").compact, false);
});

test("drift fires on the second consecutive off-topic prompt", () => {
  const e = mk();
  for (let i = 0; i < 6; i++) e.onPrompt("s1", "refactor the postgres orders migration schema indexes and constraints");
  assert.equal(e.onPrompt("s1", "write a haiku about autumn leaves falling over quiet mountain rivers"), undefined);
  assert.match(e.onPrompt("s1", "draft a birthday poem celebrating grandma with flowers cake candles"), /Topic drift/);
});

test("addItem validates input", () => {
  const e = mk();
  assert.throws(() => e.addItem({ text: "  " }), /text is required/);
  assert.throws(() => e.addItem({ text: "x", kind: "bogus" }), /kind must be/);
  assert.equal(e.addItem({ text: "x", confidence: 7 }).confidence, 0.95);
});

test("harness wires hooks, ingests the stream, and compacts when asked", async () => {
  const home = tmp();
  const prior = mk(home);
  prior.addItem({ text: "We decided to use Postgres for the orders database.", kind: "confirmed", confidence: 0.9, sessionId: "old" });
  prior.save();

  const calls = [];
  const queryFn = ({ prompt, options }) =>
    (async function* () {
      calls.push({ prompt, resume: options.resume });
      const base = { session_id: "sess-1", transcript_path: "", cwd: "/proj/demo" };
      const hook = (ev, input) => options.hooks[ev][0].hooks[0]({ ...base, hook_event_name: ev, ...input });
      yield { type: "system", subtype: "init", model: "m", session_id: "sess-1" };
      if (prompt.startsWith("/compact")) {
        await hook("PostCompact", { trigger: "manual", compact_summary: "summary" });
        yield { type: "result", subtype: "success", total_cost_usd: 0, modelUsage: {}, session_id: "sess-1" };
        return;
      }
      calls.at(-1).start = await hook("SessionStart", { source: options.resume ? "resume" : "startup" });
      calls.at(-1).prompt_ctx = await hook("UserPromptSubmit", { prompt });
      const ctxTool = options.mcpServers.ctx.instance._registeredTools?.ctx_compact;
      if (prompt.includes("compact please")) await (ctxTool?.handler ?? ctxTool?.callback)({}, {});
      await hook("UserPromptSubmit", { prompt: "subagent task prompt", agent_id: "a1" });
      await hook("UserPromptSubmit", { prompt: '<agent-message from="a1">We decided to use Kafka for streaming.</agent-message>' });
      yield { type: "assistant", parent_tool_use_id: "t1", session_id: "sess-1", message: { content: [{ type: "tool_use", name: "SubagentHandback", input: { message: "Calling fs.renameSync across devices fails with EXDEV." } }], usage: { input_tokens: 5 } } };
      yield { type: "assistant", parent_tool_use_id: null, session_id: "sess-1", message: { content: [{ type: "text", text: "We abandoned the Redis queue approach because it lost jobs." }], usage: { input_tokens: 10, cache_read_input_tokens: 990, output_tokens: 100 } } };
      yield { type: "result", subtype: "success", total_cost_usd: 0.02, modelUsage: { m: { contextWindow: 200000 } }, session_id: "sess-1" };
    })();

  const h = createHarness({ cwd: "/proj/demo", engine: mk(home), queryFn });
  for await (const _ of h.send("hello")) ;
  assert.match(calls[0].start.hookSpecificOutput.additionalContext, /Postgres/, "session resume injected");
  assert.equal(h.sessionId, "sess-1");
  assert.deepEqual(h.status().session.contextTokens, 1100);
  assert.equal(h.status().session.costUsd, 0.02);
  assert.equal(h.status().items.rejected, 1, "assistant text ingested");
  assert.equal(h.engine.store.items.find((it) => it.kind === "pitfall")?.actor, "subagent", "subagent handback ingested");
  assert.equal(h.status().session.turns, 1, "subagent task prompts and hand-backs are not user turns");
  assert.equal(h.status().items.confirmed, 1, "hand-back prompt not ingested as user text");

  const seen = [];
  for await (const m of h.send("compact please")) seen.push(m.type + (m.subtype ? ":" + m.subtype : ""));
  assert.equal(calls[1].resume, "sess-1", "second turn resumes the session");
  assert.ok(seen.includes("ctx:compacting"));
  assert.match(calls[2].prompt, /^\/compact Preserve every decision/);
  assert.equal(h.status().session.compactions, 1);

  for await (const _ of h.send("next step")) ;
  assert.match(calls[3].prompt_ctx.hookSpecificOutput.additionalContext, /Redis queue/, "digest re-injected after compaction");
});
