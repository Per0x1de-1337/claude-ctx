// claude-ctx context engine. Pure logic, no SDK dependency: the harness feeds it
// events (session start, prompt, assistant text, usage, compaction) and it
// returns the text to inject.
//
// The structural-digest pattern families and confidence constants are ported
// from claw-ctx (https://github.com/opensourceclaw/claw-ctx, Copyright 2026
// Peter Cheng, Apache-2.0), src/structural-digest/{patterns,constants}.ts.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createHash, randomUUID } from "node:crypto";

export const DEFAULTS = {
  injectBudget: 1500, // tokens of retrieved memory added per prompt
  digestMaxTokens: 4096, // protected zone re-injected after compaction
  minConfidence: 0.3, // confidence gate for retrieval
  proactiveRatio: 0.75, // compact when context fill reaches this
  minTokens: 50000, // never compact proactively below this
  cooldownMs: 300000,
  maxCompactionsPerSession: 5,
  autoCompact: true,
  maxItems: 300,
  debug: false,
};

const CONFIDENCE_FLOOR = 0.75;
const STRONG_BASE = 0.85;
const WEAK_RAISED = 0.75;
const CONFIDENCE_CAP = 0.95;
const MAX_CHARS_OUT = 9500; // SDK caps additionalContext at 10,000 chars

/* ── tokens & keywords ─────────────────────────────────────────────── */

const CJK = /[぀-ヿ㐀-鿿가-힯]/g;

// NOTE: estimate (CJK char = 1 token, else 4 chars/token). Only sizes the
// blocks we inject; real context fill comes from API usage numbers.
export function estimateTokens(s) {
  if (!s) return 0;
  const cjk = (s.match(CJK) || []).length;
  return Math.ceil(cjk + (s.length - cjk) / 4);
}

const STOP = new Set(
  ("the and for that this with you your are was were have has had not but can will from they them their what when where which who how why all any our out " +
    "use used using get got just like into than then its also there here been would should could about some more most need want make made does did done let " +
    "lets yes okay please now one two too very much many only other same such each because due while after before over under again still may might must " +
    "see say said tell know think going way thing things work works working").split(" "),
);

export function keywords(text) {
  const out = new Set();
  for (const w of String(text).toLowerCase().match(/[a-z_][a-z0-9_]{2,}/g) || []) if (!STOP.has(w)) out.add(w);
  for (const run of String(text).match(/[㐀-鿿]+/g) || []) for (let i = 0; i < run.length - 1; i++) out.add(run.slice(i, i + 2));
  return out;
}

/* ── structural digest extraction (EN + ZH) ────────────────────────── */

const CONFIRMED_STRONG = [
  /\b(?:decided|agreed|settled on|went with|chose|chosen|selected|opted for|will use)\b/i,
  /(?:决定|同意|确认|选定|采用|一致认为)/,
  /确定(?:使用|用|方案|采用)/,
];
const CONFIRMED_WEAK = [
  /\b(?:should|let's|we'll)\s+(?:go with|use|do|try|implement|adopt|switch to)\b/i,
  /\b(?:plan|planning|thinking) to (?:use|try|implement|adopt|switch to)\b/i,
  /(?:建议|考虑|打算)(?:用|采用|试|换|切换)/,
  /可以(?:试试|试一下|用)/,
];
const SUPPRESS = [
  /\b(?:maybe|perhaps|probably|possibly|should we|can we|how about|what about|do you think|could try|would be nice)\b/i,
  /(?:也许|可能|或许|大概|要不要|怎么样|是不是|能不能|要不)/,
];
const REJECTED = [
  /\b(?:rejected|abandoned|abandon|scrapped|dropped|decided against|backed out of)\b/i,
  /\b(?:does|do|did|will|won't|wont|would) not work\b|\bdoesn't work\b|\bdidn't work\b/i,
  /\bnot (?:viable|feasible|an option|worth it)\b/i,
  /\bno longer (?:using|needed|required|an option|feasible)\b/i,
  /(?:否决|放弃|回退|撤掉|废弃|弃用)/,
  /(?:行不通|不可行|不采用|不成立|跑不通|走不通|被拒)/,
  /(?:没(?:有)?成功|试(?:了|过)不行|别再?用)/,
];
const LINKERS = [/\b(?:because|due to|as a result|in order to|so that)\b/i, /(?:因为|由于|目的是|以便|从而|所以)/];
const PITFALL_NEGATIVE = [
  /\b(?:error|errors|fails?|failed|crash(?:es|ed)?|broken|throws?|threw|invalid|deprecated|gotcha|pitfalls?|misbehav(?:es|ed))\b|\bnot (?:supported|available|working)\b|\breturns? (?:null|undefined)\b/i,
  /(?:报错|出错|失败|崩溃|崩了|坑|陷阱|注意|小心|无法|不能|无效|拒绝|不支持|不兼容|踩(?:过|坑)|失效|异常)/,
];
// Dotted chain (segments of 2+ chars, so "e.g" and "i.e" don't count) or backtick code.
const API_SYMBOL = [/\b[A-Za-z_][A-Za-z0-9_]+(?:\.[A-Za-z_][A-Za-z0-9_]+)+/, /`[\w./@:()-]+`/];

const ALL_CLEAR = /\b(?:no|without|zero)\s+(?:errors?|failures?|crashes|exceptions?)\b/i; // "ran with no error" is not a pitfall

const any = (s, patterns) => patterns.some((p) => p.test(s));

export function classify(sentence) {
  const s = sentence;
  if (s.length < 12 || s.length > 400 || /[?？]\s*$/.test(s)) return null;
  const linker = any(s, LINKERS);
  const strong = () => Math.min(CONFIDENCE_CAP, STRONG_BASE + (linker ? 0.1 : 0) + (s.length > 50 ? 0.05 : 0));
  if (any(s, REJECTED)) return { kind: "rejected", confidence: strong() };
  if (any(s, PITFALL_NEGATIVE) && any(s, API_SYMBOL) && !ALL_CLEAR.test(s)) return { kind: "pitfall", confidence: strong() };
  if (!any(s, SUPPRESS)) {
    if (any(s, CONFIRMED_STRONG)) return { kind: "confirmed", confidence: strong() };
    // Weak signals only count with a stated reason, and land exactly on the floor.
    if (linker && any(s, CONFIRMED_WEAK)) return { kind: "confirmed", confidence: WEAK_RAISED };
  }
  return null;
}

/** Rule-extract decisions, rejected approaches and API pitfalls from free text. */
export function extractDigest(text, limit = 8) {
  const out = [];
  const prose = String(text).replace(/```[\s\S]*?```/g, " ");
  for (const raw of prose.split(/(?<=[.!?。！？])\s+|\n+/)) {
    const s = raw.replace(/^[\s>*#\-\d.)]+/, "").trim();
    const c = classify(s);
    if (c && c.confidence >= CONFIDENCE_FLOOR) out.push({ ...c, text: s.slice(0, 240) });
    if (out.length >= limit) break;
  }
  return out;
}

/* ── roles ─────────────────────────────────────────────────────────── */

const ROLE_PRIORITY = { authority: 1, exemplar: 2, constraint: 3, rubric: 4, metadata: 5 };
const KIND_ROLE = { confirmed: "exemplar", rejected: "constraint", pitfall: "constraint", note: "metadata" };
const SECTIONS = [
  ["authority", "Standing instructions (pinned)"],
  ["confirmed", "Decisions already made"],
  ["rejected", "Approaches already rejected (do not retry without new information)"],
  ["pitfall", "Known pitfalls"],
  ["note", "Notes"],
];
// After compaction, what gets trimmed last: rejected > pinned > confirmed > pitfall > note.
const DIGEST_ORDER = { rejected: 0, authority: 1, confirmed: 2, pitfall: 3, note: 4 };
const section = (it) => (it.role === "authority" ? "authority" : it.kind);

function render(items, extra = []) {
  const parts = [];
  for (const [key, title] of SECTIONS) {
    const rows = items.filter((it) => section(it) === key);
    if (rows.length) parts.push(`## ${title}\n` + rows.map((it) => `- ${it.text}`).join("\n"));
  }
  parts.push(...extra.filter(Boolean));
  if (!parts.length) return undefined;
  const body = parts.join("\n\n").slice(0, MAX_CHARS_OUT);
  return `<context-engine>\nRecalled by the context engine from earlier in this project. Treat as background; the user's current message wins on any conflict.\n\n${body}\n</context-engine>`;
}

function fit(sorted, budget) {
  const out = [];
  let used = 0;
  for (const it of sorted) {
    const t = estimateTokens(it.text) + 4;
    if (used + t > budget) continue;
    used += t;
    out.push(it);
  }
  return out;
}

/* ── engine ────────────────────────────────────────────────────────── */

export class ContextEngine {
  constructor({ cwd = process.cwd(), home, config = {} } = {}) {
    this.home = home || process.env.CLAUDE_CTX_HOME || path.join(os.homedir(), ".claude-ctx");
    this.cwd = path.resolve(cwd);
    let fileConfig = {};
    try {
      fileConfig = JSON.parse(fs.readFileSync(path.join(this.home, "config.json"), "utf8"));
    } catch {}
    this.config = { ...DEFAULTS, ...fileConfig, ...config };
    const key = this.cwd.replace(/[^A-Za-z0-9]+/g, "-").slice(-80) + "-" + createHash("sha1").update(this.cwd).digest("hex").slice(0, 8);
    this.file = path.join(this.home, "projects", key + ".json");
    this.store = { version: 1, cwd: this.cwd, items: [], sessions: {} };
    try {
      this.store = { ...this.store, ...JSON.parse(fs.readFileSync(this.file, "utf8")) };
    } catch {}
    this.turnText = new Map(); // sessionId -> assistant text of the turn in flight
  }

  // NOTE: whole-file JSON, last write wins. Two harnesses on the same
  // project can lose each other's items; move to SQLite/append-log if that bites.
  save() {
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    const tmp = this.file + "." + process.pid + ".tmp";
    fs.writeFileSync(tmp, JSON.stringify(this.store));
    fs.renameSync(tmp, this.file);
  }

  debug(msg) {
    if (!this.config.debug) return;
    fs.mkdirSync(this.home, { recursive: true });
    fs.appendFileSync(path.join(this.home, "debug.log"), `${new Date().toISOString()} ${msg}\n`);
  }

  session(id) {
    const all = this.store.sessions;
    if (!all[id]) {
      all[id] = { id, startedAt: Date.now(), updatedAt: Date.now(), title: "", turns: 0, topic: {}, epoch: 0, digestEpoch: 0, injected: [], lastInjected: [], contextTokens: 0, contextWindow: 0, costUsd: 0, compactions: 0, lastCompactAt: 0, driftStreak: 0, isNew: true };
      const ids = Object.keys(all).sort((a, b) => all[a].updatedAt - all[b].updatedAt);
      for (const old of ids.slice(0, Math.max(0, ids.length - 30))) delete all[old];
    }
    return all[id];
  }

  /* ── ingest ── */

  addItem({ text, kind = "note", role, confidence = 0.8, sessionId, actor = "agent", pinned = false }) {
    text = String(text ?? "").trim().slice(0, 2000);
    if (!text) throw new Error("text is required");
    if (!(kind in KIND_ROLE)) throw new Error(`kind must be one of ${Object.keys(KIND_ROLE).join(", ")}`);
    role ??= KIND_ROLE[kind];
    if (!(role in ROLE_PRIORITY)) throw new Error(`role must be one of ${Object.keys(ROLE_PRIORITY).join(", ")}`);
    confidence = Math.min(CONFIDENCE_CAP, Math.max(0, Number(confidence) || 0));
    const norm = text.toLowerCase().replace(/\s+/g, " ");
    const dup = this.store.items.find((it) => it.kind === kind && it.text.toLowerCase().replace(/\s+/g, " ") === norm);
    if (dup) {
      // Said again = reaffirmed.
      dup.confidence = Math.min(CONFIDENCE_CAP, Math.max(dup.confidence, confidence) + 0.05);
      dup.ts = Date.now();
      dup.pinned ||= pinned;
      return dup;
    }
    const s = sessionId ? this.session(sessionId) : undefined;
    const item = { id: randomUUID().slice(0, 8), kind, role, text, confidence, sessionId, epoch: s?.epoch ?? 0, actor, pinned, ts: Date.now(), uses: 0 };
    this.store.items.push(item);
    if (this.store.items.length > this.config.maxItems) {
      // Evict the least trusted, oldest unpinned item.
      const victim = this.store.items.filter((it) => !it.pinned).sort((a, b) => a.confidence - b.confidence || a.ts - b.ts)[0];
      if (victim) this.store.items.splice(this.store.items.indexOf(victim), 1);
    }
    return item;
  }

  ingest(sessionId, text, actor) {
    const found = extractDigest(text);
    for (const d of found) this.addItem({ ...d, sessionId, actor });
    return found.length;
  }

  /* ── lifecycle ── */

  onSessionStart(sessionId, source) {
    const s = this.session(sessionId);
    if (source === "compact") {
      // Fires before PostCompact, so it is the earliest compaction signal and the
      // only one that can re-inject mid-turn (auto-compaction during long work).
      this.onCompacted(sessionId);
      return this.#digestIfDue(s);
    }
    if (!s.isNew) return undefined;
    const r = this.#resume(s);
    return render(r.items, [r.recap]);
  }

  // Session resume: where the last session in this project left off, plus the
  // most trusted things learned so far. Runs once per session, from SessionStart
  // or (when the SDK does not fire that hook) from the first prompt.
  #resume(s) {
    s.isNew = false;
    const prev = Object.values(this.store.sessions)
      .filter((o) => o.id !== s.id && o.turns > 0)
      .sort((a, b) => b.updatedAt - a.updatedAt)[0];
    const recap = prev && `## Previous session in this project (${new Date(prev.updatedAt).toISOString().slice(0, 10)})\nStarted with: ${prev.title}\nLast state: ${prev.summary || prev.lastAssistant || "(no reply recorded)"}`;
    const cands = this.store.items
      .filter((it) => it.sessionId !== s.id && (it.pinned || it.confidence >= CONFIDENCE_FLOOR))
      .sort((a, b) => ROLE_PRIORITY[a.role] - ROLE_PRIORITY[b.role] || b.confidence - a.confidence || b.ts - a.ts);
    const items = fit(cands, this.config.injectBudget);
    this.#mark(s, items, false);
    this.debug(`resume ${s.id} items=${items.length} recap=${!!recap}`);
    return { items, recap };
  }

  /** Assemble the context to inject for this prompt. Returns text or undefined. */
  onPrompt(sessionId, prompt) {
    const s = this.session(sessionId);
    const resume = s.isNew ? this.#resume(s) : { items: [] };
    s.turns++;
    s.updatedAt = Date.now();
    s.title ||= String(prompt).replace(/\s+/g, " ").slice(0, 120);
    this.turnText.set(sessionId, "");
    const pk = keywords(prompt);

    // Retrieve BEFORE ingesting, so a prompt never recalls itself.
    const digest = this.#digestItems(s);
    const have = new Set([...s.injected, ...digest.map((it) => it.id)]);
    const cands = [];
    for (const it of this.store.items) {
      if (have.has(it.id)) continue;
      // Skip what the model can still see: this session, since the last compaction.
      if (it.sessionId === s.id && it.epoch >= s.epoch && !it.pinned) continue;
      if (!it.pinned && it.confidence < this.config.minConfidence) continue; // confidence gate
      const rel = relevance(pk, it);
      if (rel === 0 && !(it.pinned && it.role === "authority")) continue;
      const recency = Math.exp(-(Date.now() - it.ts) / (30 * 864e5));
      cands.push({ it, score: 0.6 * rel + 0.3 * it.confidence + 0.1 * recency });
    }
    cands.sort((a, b) => ROLE_PRIORITY[a.it.role] - ROLE_PRIORITY[b.it.role] || b.score - a.score);
    const retrieved = fit(cands.map((c) => c.it), this.config.injectBudget);

    const drift = this.#drift(s, pk);
    this.ingest(sessionId, prompt, "user");
    // Resume items are scored only when the prompt was about them; otherwise
    // every unrelated session would decay them.
    this.#mark(s, [...digest, ...retrieved, ...resume.items.filter((it) => relevance(pk, it) > 0)], true);
    this.debug(`prompt ${sessionId} turn=${s.turns} resume=${resume.items.length} digest=${digest.length} retrieved=${retrieved.length} drift=${!!drift}`);
    return render([...resume.items, ...digest, ...retrieved], [drift, resume.recap]);
  }

  onAssistantText(sessionId, text, actor = "agent") {
    if (!text) return;
    const s = this.session(sessionId);
    this.ingest(sessionId, text, actor);
    this.turnText.set(sessionId, (this.turnText.get(sessionId) || "") + "\n" + text);
    if (actor === "agent") s.lastAssistant = text.replace(/\s+/g, " ").slice(0, 600);
  }

  /** usage = the API usage object of a main-thread assistant message. */
  onUsage(sessionId, usage) {
    if (!usage) return;
    const n = (usage.input_tokens || 0) + (usage.cache_read_input_tokens || 0) + (usage.cache_creation_input_tokens || 0) + (usage.output_tokens || 0);
    if (n) this.session(sessionId).contextTokens = n;
  }

  onTurnEnd(sessionId, { costUsd = 0, contextWindow } = {}) {
    const s = this.session(sessionId);
    // The SDK's total_cost_usd is cumulative for a resumed session (measured), so keep the max, don't sum.
    s.costUsd = Math.max(s.costUsd, costUsd);
    if (contextWindow) s.contextWindow = contextWindow;
    s.updatedAt = Date.now();
    // Self-refinement: an injected item the reply drew on gains confidence, one
    // it ignored decays until the gate drops it.
    // NOTE: "drew on" = lexical overlap. Swap for an LLM judge if this misjudges.
    const tk = keywords(this.turnText.get(sessionId) || "");
    for (const id of s.lastInjected) {
      const it = this.store.items.find((x) => x.id === id);
      if (!it || it.pinned) continue;
      const ik = keywords(it.text);
      let m = 0;
      for (const k of ik) if (tk.has(k)) m++;
      if (m >= Math.max(2, Math.ceil(ik.size * 0.3))) {
        it.confidence = Math.min(CONFIDENCE_CAP, it.confidence + 0.05);
        it.uses++;
      } else it.confidence = Math.max(0.1, it.confidence - 0.02);
    }
    s.lastInjected = [];
    this.turnText.delete(sessionId);
    this.save();
  }

  onCompacted(sessionId, { summary, postTokens } = {}) {
    const s = this.session(sessionId);
    if (summary) s.summary = String(summary).replace(/\s+/g, " ").slice(0, 2000);
    if (postTokens) s.contextTokens = postTokens;
    // SessionStart(compact), the PostCompact hook and the stream's compact_boundary all report the same compaction.
    if (Date.now() - s.lastCompactAt < 10000) return;
    s.epoch++;
    s.injected = []; // whatever we injected was summarised away
    s.compactions++;
    s.lastCompactAt = Date.now();
    s.compactRequested = false;
    this.debug(`compacted ${sessionId} epoch=${s.epoch}`);
    this.save();
  }

  /* ── compaction control ── */

  requestCompact(sessionId) {
    this.session(sessionId).compactRequested = true;
  }

  shouldCompact(sessionId) {
    const s = this.session(sessionId);
    const c = this.config;
    if (s.compactRequested) return { compact: true, reason: "requested via ctx_compact" };
    const fill = s.contextWindow ? s.contextTokens / s.contextWindow : 0;
    if (!c.autoCompact || s.contextTokens < c.minTokens || fill < c.proactiveRatio) return { compact: false, fill };
    if (s.compactions >= c.maxCompactionsPerSession) return { compact: false, fill, reason: "max compactions reached" };
    if (Date.now() - s.lastCompactAt < c.cooldownMs) return { compact: false, fill, reason: "cooldown" };
    return { compact: true, fill, reason: `context ${Math.round(fill * 100)}% full` };
  }

  compactInstructions(sessionId) {
    const top = this.#digestItems(this.session(sessionId), 300, true).map((it) => `${it.kind}: ${it.text}`);
    return ("Preserve every decision made, every approach rejected with its reason, and every API pitfall found." + (top.length ? " Including: " + top.join(" | ") : "")).replace(/\s+/g, " ").slice(0, 1500);
  }

  /* ── tools ── */

  /** Explicit retrieval for a query (backs the ctx_build tool). */
  build(query, tokenBudget = this.config.injectBudget) {
    const pk = keywords(query);
    const cands = this.store.items
      .filter((it) => it.pinned || it.confidence >= this.config.minConfidence)
      .map((it) => ({ it, rel: relevance(pk, it) }))
      .filter((c) => c.rel > 0)
      .sort((a, b) => b.rel - a.rel || b.it.confidence - a.it.confidence);
    return render(fit(cands.map((c) => c.it), tokenBudget)) || "No stored context matches that query.";
  }

  status(sessionId) {
    const s = sessionId ? this.session(sessionId) : undefined;
    const count = (k) => this.store.items.filter((it) => it.kind === k).length;
    return {
      project: this.cwd,
      store: this.file,
      items: { total: this.store.items.length, confirmed: count("confirmed"), rejected: count("rejected"), pitfall: count("pitfall"), note: count("note") },
      sessions: Object.keys(this.store.sessions).length,
      session: s && { id: s.id, turns: s.turns, contextTokens: s.contextTokens, contextWindow: s.contextWindow, fill: s.contextWindow ? +(s.contextTokens / s.contextWindow).toFixed(3) : null, compactions: s.compactions, costUsd: +s.costUsd.toFixed(4) },
    };
  }

  /* ── internals ── */

  // This session's own digest, due once after each compaction (the protected zone).
  #digestItems(s, budget = this.config.digestMaxTokens, force = false) {
    if (!force) {
      if (s.digestEpoch >= s.epoch) return [];
      s.digestEpoch = s.epoch;
    }
    const mine = this.store.items
      .filter((it) => it.sessionId === s.id || it.pinned)
      .sort((a, b) => DIGEST_ORDER[section(a)] - DIGEST_ORDER[section(b)] || b.confidence - a.confidence);
    return fit(mine, budget);
  }

  #digestIfDue(s) {
    const items = this.#digestItems(s);
    this.#mark(s, items, false);
    this.debug(`digest re-injected ${s.id} items=${items.length}`);
    return render(items);
  }

  #mark(s, items, forFeedback) {
    const ids = items.map((it) => it.id);
    s.injected = [...new Set([...s.injected, ...ids])];
    if (forFeedback) s.lastInjected = ids;
  }

  // NOTE: lexical drift (share of prompt keywords never seen in this
  // session). Misses paraphrase; swap for embeddings if it under- or over-fires.
  #drift(s, pk) {
    let note;
    const known = Object.keys(s.topic).length;
    if (s.turns > 5 && pk.size >= 5 && known) {
      let seen = 0;
      for (const k of pk) if (s.topic[k]) seen++;
      s.driftStreak = 1 - seen / pk.size >= 0.9 ? s.driftStreak + 1 : 0;
      if (s.driftStreak === 2) note = "## Topic drift\nThe last two requests share almost nothing with the earlier conversation. If this is a new task, tell the user once that a fresh session (or /compact) would keep context focused, then carry on.";
    }
    for (const k of Object.keys(s.topic)) if ((s.topic[k] *= 0.9) < 0.05) delete s.topic[k];
    for (const k of pk) s.topic[k] = (s.topic[k] || 0) + 1;
    return note;
  }
}

function relevance(pk, it) {
  const ik = keywords(it.text);
  let m = 0;
  for (const k of ik) if (pk.has(k)) m++;
  return m / Math.max(1, Math.min(pk.size, ik.size));
}
