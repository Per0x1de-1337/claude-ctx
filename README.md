# claude-ctx

An agent harness on the [Claude Agent SDK](https://www.npmjs.com/package/@anthropic-ai/claude-agent-sdk) with a context engine built in. The SDK runs the agent loop; the engine decides what the model is reminded of and when to compact.

## Install

```bash
npm install
npm test
```

Needs Node 18+ and either `ANTHROPIC_API_KEY` or a Claude Code login.

## Usage

```bash
node src/cli.mjs                 # interactive session
node src/cli.mjs -p "prompt"     # one prompt
node src/cli.mjs doctor          # check the setup
node src/cli.mjs digest          # what the engine has stored
node src/cli.mjs cost            # cost per session
```

In a session: `/ctx`, `/digest`, `/compact`, `/exit`.

As a library:

```js
import { createHarness } from "claude-ctx";

const harness = createHarness({
  cwd: "/path/to/project",
  sdkOptions: { permissionMode: "acceptEdits" }, // any Agent SDK option
});

for await (const msg of harness.send("Refactor the orders module")) {
  // Agent SDK messages
}
```

## What it does

- **Digest** – picks up decisions, rejected approaches and API pitfalls from the conversation (English and Chinese).
- **Survives compaction** – the digest is put back after every compaction.
- **Memory across sessions** – relevant items from earlier sessions are added to each prompt, within a token budget.
- **Session resume** – a new session starts with a short recap of the last one.
- **Confidence** – items the model uses gain confidence, ignored ones fade out.
- **Proactive compaction** – compacts on its own when the context fills up.
- **Drift hint** – notices when the conversation has moved to an unrelated task.
- **Tools for the agent** – `ctx_build` (search memory), `ctx_inject` (store a fact), `ctx_compact`.

## Configuration

Pass `config` to `createHarness`, or put it in `~/.claude-ctx/config.json`:

| Key | Default | |
| --- | --- | --- |
| `injectBudget` | 1500 | tokens of memory added per prompt |
| `digestMaxTokens` | 4096 | digest size after compaction |
| `minConfidence` | 0.3 | items below this are never injected |
| `proactiveRatio` | 0.75 | context fill that triggers compaction |
| `minTokens` | 50000 | no proactive compaction below this |
| `autoCompact` | true | |

Data is stored per project under `~/.claude-ctx` (override with `CLAUDE_CTX_HOME`).

## Limits

- Extraction is rule-based and relevance is keyword-based, so both miss paraphrase.
- One JSON store per project; two sessions on the same project at once can overwrite each other.

## License

Apache-2.0
