#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline/promises";
import { parseArgs } from "node:util";
import { createHarness } from "./harness.mjs";
import { ContextEngine } from "./engine.mjs";

const HELP = `claude-ctx - agent harness on the Claude Agent SDK with a built-in context engine

Usage:
  claude-ctx                      interactive session
  claude-ctx -p "prompt"          one prompt, then exit
  claude-ctx status|digest|cost|doctor   inspect the engine for this project

Options:
  -p, --print <prompt>      run one prompt non-interactively
  -r, --resume <sessionId>  continue an earlier session
  -m, --model <id>          model to use
      --permission-mode <m> default | acceptEdits | plan | bypassPermissions ...
      --cwd <dir>           project directory (default: current)
      --no-auto-compact     never compact proactively
      --debug               log engine decisions to $CLAUDE_CTX_HOME/debug.log

In a session: /ctx (status)  /digest  /compact  /exit. Other /commands go to the agent.
Data lives in $CLAUDE_CTX_HOME (default ~/.claude-ctx).`;

const { values: opt, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    print: { type: "string", short: "p" },
    resume: { type: "string", short: "r" },
    model: { type: "string", short: "m" },
    "permission-mode": { type: "string" },
    cwd: { type: "string" },
    "no-auto-compact": { type: "boolean" },
    debug: { type: "boolean" },
    help: { type: "boolean", short: "h" },
  },
});

const cwd = path.resolve(opt.cwd || process.cwd());
const config = { ...(opt.debug && { debug: true }), ...(opt["no-auto-compact"] && { autoCompact: false }) };
const dim = (s) => (process.stdout.isTTY ? `\x1b[2m${s}\x1b[0m` : s);

function digestText(engine) {
  const rows = [...engine.store.items].sort((a, b) => a.kind.localeCompare(b.kind) || b.confidence - a.confidence);
  return rows.length ? rows.map((it) => `${it.kind.padEnd(9)} ${it.confidence.toFixed(2)} ${it.pinned ? "pin " : "    "}${it.text}`).join("\n") : "(digest is empty)";
}

function costText(engine) {
  const rows = Object.values(engine.store.sessions).sort((a, b) => a.updatedAt - b.updatedAt);
  if (!rows.length) return "(no sessions recorded)";
  const total = rows.reduce((n, s) => n + s.costUsd, 0);
  return rows.map((s) => `${new Date(s.updatedAt).toISOString().slice(0, 16)}  $${s.costUsd.toFixed(4)}  ${String(s.turns).padStart(3)} turns  ${s.compactions} compactions  ${s.id.slice(0, 8)}  ${s.title.slice(0, 50)}`).join("\n") + `\ntotal $${total.toFixed(4)}`;
}

function doctor(engine) {
  const checks = [];
  const major = +process.versions.node.split(".")[0];
  checks.push([major >= 18, `node ${process.versions.node} (need >= 18)`]);
  try {
    fs.mkdirSync(engine.home, { recursive: true });
    fs.accessSync(engine.home, fs.constants.W_OK);
    checks.push([true, `data dir writable: ${engine.home}`]);
  } catch (e) {
    checks.push([false, `data dir not writable: ${engine.home} (${e.message})`]);
  }
  const home = process.env.HOME || "";
  const auth = process.env.ANTHROPIC_API_KEY ? "ANTHROPIC_API_KEY" : fs.existsSync(path.join(home, ".claude", ".credentials.json")) ? "Claude Code login" : null;
  checks.push([!!auth, auth ? `credentials: ${auth}` : "no credentials: set ANTHROPIC_API_KEY or log in with `claude`"]);
  checks.push([true, `store: ${engine.file} (${engine.store.items.length} items, ${Object.keys(engine.store.sessions).length} sessions)`]);
  for (const [ok, msg] of checks) console.log(`${ok ? "ok  " : "FAIL"} ${msg}`);
  return checks.every(([ok]) => ok) ? 0 : 1;
}

function render(m) {
  if (m.type === "assistant") {
    for (const b of m.message?.content || []) {
      if (b.type === "text" && b.text.trim()) console.log((m.parent_tool_use_id ? dim("  (subagent) ") : "") + b.text);
      if (b.type === "tool_use") console.log(dim(`  > ${b.name} ${JSON.stringify(b.input).slice(0, 140)}`));
    }
  } else if (m.type === "ctx") console.log(dim(`  [ctx] compacting: ${m.reason}`));
  else if (m.type === "system" && m.subtype === "compact_boundary") console.log(dim(`  [ctx] compacted ${m.compact_metadata?.pre_tokens ?? "?"} -> ${m.compact_metadata?.post_tokens ?? "?"} tokens`));
  else if (m.type === "result" && m.subtype !== "success") console.log(`  [${m.subtype}] ${(m.errors || []).join("; ")}`);
}

function footer(h) {
  const s = h.status().session;
  if (s) console.log(dim(`  [ctx] context ${s.contextTokens.toLocaleString()}${s.contextWindow ? "/" + s.contextWindow.toLocaleString() + " (" + Math.round(s.fill * 100) + "%)" : ""} | $${s.costUsd.toFixed(4)} | session ${s.id}`));
}

async function main() {
  if (opt.help || positionals[0] === "help") return console.log(HELP);
  const cmd = positionals[0];
  if (["status", "digest", "cost", "doctor"].includes(cmd)) {
    const engine = new ContextEngine({ cwd, config });
    if (cmd === "doctor") return process.exit(doctor(engine));
    return console.log(cmd === "status" ? JSON.stringify(engine.status(), null, 2) : cmd === "digest" ? digestText(engine) : costText(engine));
  }
  if (cmd) {
    console.error(`unknown command: ${cmd}\n\n${HELP}`);
    return process.exit(2);
  }

  const sdkOptions = { ...(opt.resume && { resume: opt.resume }), ...(opt.model && { model: opt.model }), ...(opt["permission-mode"] && { permissionMode: opt["permission-mode"] }) };

  if (opt.print !== undefined) {
    const h = createHarness({ cwd, config, sdkOptions });
    let failed = false;
    for await (const m of h.send(opt.print)) {
      render(m);
      if (m.type === "result" && m.subtype !== "success") failed = true;
    }
    footer(h);
    return process.exit(failed ? 1 : 0);
  }

  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  const always = new Set();
  // Interactive permission prompt for tools the permission mode does not auto-allow.
  sdkOptions.canUseTool = async (name, input) => {
    if (always.has(name)) return { behavior: "allow", updatedInput: input };
    const a = (await rl.question(`  allow ${name} ${JSON.stringify(input).slice(0, 200)} ? [y]es / [a]lways / [N]o: `)).trim().toLowerCase();
    if (a === "a") always.add(name);
    return a === "y" || a === "a" ? { behavior: "allow", updatedInput: input } : { behavior: "deny", message: "The user declined this tool call." };
  };
  const h = createHarness({ cwd, config, sdkOptions });
  console.log(dim(`claude-ctx | ${cwd} | /ctx /digest /compact /exit`));
  for (;;) {
    let line;
    try {
      line = (await rl.question("\n> ")).trim();
    } catch {
      break; // stdin closed
    }
    if (!line) continue;
    if (line === "/exit" || line === "/quit") break;
    if (line === "/ctx") {
      console.log(JSON.stringify(h.status(), null, 2));
      continue;
    }
    if (line === "/digest") {
      console.log(digestText(h.engine));
      continue;
    }
    try {
      for await (const m of h.send(line)) render(m);
      footer(h);
    } catch (e) {
      console.error(`  [error] ${e.message}`);
    }
  }
  rl.close();
}

main().catch((e) => {
  console.error(e.message);
  process.exit(1);
});
