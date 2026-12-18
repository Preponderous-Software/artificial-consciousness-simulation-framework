# AI Consciousness Simulation Framework

An experimental framework for simulating emergent properties of consciousness in a named autonomous AI agent.

## Concept

This project explores consciousness *simulation* as an engineering pattern: persistent identity, narrative continuity, recursive self-reflection, and memory consolidation across time. It does **not** claim true sentience. It models psychologically meaningful continuity by combining:

- **Memory continuity** (short-term, episodic, long-term)
- **Self-model persistence** (identity document + mood)
- **Recursive introspection** (shallow, deep, existential reflection)
- **Autonomous iteration** (indefinite asynchronous thought loop)

## Architecture

```text
+----------------------- Consciousness ------------------------+
|  lifecycle, orchestration, events, graceful shutdown         |
+--------------------------+-----------------------------------+
                           |
         +-----------------+-----------------+
         |                                   |
   +-----v------+                     +------v------+
   | ThoughtLoop|<------------------->|   Identity  |
   | generation |   anchor + mood     | self-model  |
   +-----+------+                     +------+------+
         |                                    |
         |                                    |
   +-----v------+                     +------v------+
   | Reflection |                     | Persistence |
   | introspect |                     | state/journal|
   +-----+------+                     +-------------+
         |
   +-----v-----------------------------------------------+
   | Memory: short-term + episodic + long-term + decay   |
   +------------------------------------------------------+
```

## Quickstart

Requires **Python 3.11+** (per `pyproject.toml`).

```bash
cd consciousness-sim
python3 -m venv .venv   # your default python3 must be 3.11 or newer
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama pull llama3.2:3b
python scripts/spawn.py --name "Test"
```

Or run [`./setup.sh`](../setup.sh) from the repo root to automate installing Ollama,
pulling a model sized to your available memory, and installing Python dependencies.
Three things it does that the steps above do not:

- It installs the requirements into whichever interpreter `$PYTHON` names (default
  `python3`). It creates no virtualenv and does not check the Python version, so
  activate a 3.11+ venv first or run `PYTHON=python3.11 ./setup.sh`.
- With at least 4 GiB of memory free it pulls `llama3.1` instead of `llama3.2:3b`.
- When the model it pulled differs from `llm.model` in
  `config/default_consciousness.yaml`, it rewrites that line of the tracked file in
  place. Every instance without its own `config.yaml` (see
  [Configuration Guide](#configuration-guide-configdefault_consciousnessyaml)) then
  runs against `llama3.1`, whose embeddings have a different
  dimensionality from `llama3.2:3b`'s, so an existing instance's `memory.db` stops
  accepting inserts (see `llm.embed_model` below). The change also shows up in
  `git status`; `git checkout -- config/default_consciousness.yaml` restores it.

By default the framework is configured for a **local open-source model via Ollama** (`provider: ollama`, `model: llama3.2:3b`).
Cloud providers (`openai`, `anthropic`) remain optional overrides.

If you plan to run several instances against one Ollama server, also pull a dedicated
embedding model and point `llm.embed_model` at it before the first run — see
`llm.embed_model` under [Configuration Guide](#configuration-guide-configdefault_consciousnessyaml):

```bash
ollama pull nomic-embed-text
```

For local test tooling:

```bash
pip install -r requirements-dev.txt
pytest -q tests
mypy .   # static type check; strict on first-party code, `tests/` excluded
```

Both commands are blocking steps of the `tests` workflow, so a type error fails CI
the same way a failing test does (issue #11). Settings live in `pyproject.toml`'s
`[tool.mypy]` section: `strict = true`, with `ignore_missing_imports = true` retained
so a checkout missing an optional third-party package still type-checks.

### Running modes

`scripts/spawn.py` supports several composable modes:

```bash
# Interactive TUI (default). Keys: r reflect now, j journal preview,
# d detach (the instance keeps running in the background), q quit
python scripts/spawn.py --name Aria

# run.log records WARNING and above unless --log-level says otherwise
# (DEBUG/INFO/WARNING/ERROR); resume.py takes the same option
python scripts/spawn.py --name Aria --log-level DEBUG

# Headless foreground — log-only, no TUI
python scripts/spawn.py --name Aria --headless

# Background daemon — detaches, logs to ~/.consciousness/Aria/run.log
python scripts/spawn.py --name Aria --bg

# Spawn refuses to start if an instance with the same name is already alive (#115).
# Stale pid files (process gone) are cleaned silently. Pass --force to spawn anyway:
python scripts/spawn.py --name Aria --bg --force

# Per-instance config (#187) — copied to ~/.consciousness/Aria/config.yaml, which
# resume.py, later spawns and the dashboard's respawn keep using. --provider /
# --model apply on top of it and are persisted the same way.
python scripts/spawn.py --name Aria --bg --config my-aria.yaml

# Standalone web dashboard — separate process, manages many instances
python scripts/web.py --port 8080
# Default bind is 127.0.0.1; opt into LAN with --host 0.0.0.0
# Logs go to stderr (not a run.log) at INFO unless --log-level says otherwise
python scripts/web.py --port 8080 --log-level DEBUG

# Stop a --bg instance (SIGTERM, 5s grace window). A stale pid file is removed;
# a malformed one, or a pid owned by another user, exits 1 with a message (#179).
python scripts/stop.py --name Aria

# Skip the grace window and send SIGKILL immediately
python scripts/stop.py --name Aria --force

# Attach a live TUI to a --bg instance via Unix socket (PR #59). Keys: r reflect
# now, d disconnect (the instance keeps running), q stop the instance and exit
python scripts/attach.py --name Aria

# Enumerate every instance under CONSCIOUSNESS_HOME — alive / stopped / orphan,
# pid, uptime, thought count, last-cycle timestamp, and health status (issue #116)
python scripts/doctor.py

# Remove stale pid files for orphaned instances (prompts per-instance unless --yes)
python scripts/doctor.py --prune --yes

# Machine-readable output for tooling
python scripts/doctor.py --json

# Back up a stopped instance to a portable archive (#10). The archive holds one
# Aria/ directory (state, logs, memory.db, config) minus the pid file, so
# extracting it into CONSCIOUSNESS_HOME restores the instance. A running
# instance is refused, and an existing output file is never overwritten.
python scripts/export.py --name Aria
python scripts/export.py --name Aria --output aria-backup.tar.gz

# Permanently delete a stopped instance's directory, or --reset it: remove all
# state but keep its config.yaml so the next spawn starts fresh with the same
# config (#10). Prompts for confirmation unless --yes; a running instance is
# refused. Export first if the state may be wanted later.
python scripts/delete.py --name Aria
python scripts/delete.py --name Aria --reset --yes

# Resume a previously persisted instance — restores identity/mood/short-term
# buffer from disk instead of starting fresh, then runs the interactive TUI
python scripts/resume.py --name Aria

# Resume refuses a live instance the same way spawn does (#237); --force overrides
python scripts/resume.py --name Aria --force

# Replace the instance's persisted config.yaml and resume with it
python scripts/resume.py --name Aria --config my-aria.yaml

# Read-only inspection of a persisted or running instance's recent journal
# events, without starting the run loop
python scripts/inspect.py --name Aria
python scripts/inspect.py --name Aria --limit 50
```

### Web dashboard (PR #52, decoupled in issue #55)

`scripts/web.py` runs a standalone FastAPI + SSE dashboard that owns no consciousness — it discovers running instances by scanning `CONSCIOUSNESS_HOME` and tails their append-only journals for live events. One dashboard serves any number of agents, and the agents can come and go without the dashboard restarting.

```bash
python scripts/web.py --port 8080
```

FastAPI and uvicorn are **not** core dependencies — the simulation itself never
imports them. `requirements.txt` installs both, so a development checkout needs
nothing extra, but installing the distribution directly requires the `web`
extra (issue #169); without it, importing `interfaces.web.server` raises a
`ModuleNotFoundError` naming the extra to install:

```bash
pip install 'consciousness-sim[web]'
```

A vanilla-JS SPA renders the thought stream, mood vector, identity, perception bubbles, and instance picker live. A **Stream | Components** switch in the stream header (#197) swaps the thought stream for a component view of the selected instance: numbered stage cards for perception, long-term recall (the memories retrieved this cycle and their importance), the workspace (every short-term item with its kind and importance — what each prompt rereads), the newest thought with per-component timings, HOT-2 self-monitoring, the PP-1 prediction, the reflection odds (base + self-monitoring + surprise boosts, fired or skipped), the attention schema, and mood against its baseline. Stages light up as each live cycle passes through. It is fed by the structured `cycle` journal event (#196) and a read-only `GET /instances/<id>/state` (state.json + long-term row count), so it also works for stopped instances. The choice of view is remembered per browser. Open `http://localhost:8080/#/Aria` (or any other instance name) to view a specific agent; the URL hash is bookmarkable.

**Talking to an instance (#198):** `POST /instances/<id>/messages` with `{"text": "...", "sender": "Dan"}` (localhost-only like spawn/stop; text ≤ 1,000 chars, sender ≤ 40; at most 6 per minute and 20 unheard per instance, else 429) queues a message in `<instance>/inbox.jsonl`. On its next cycle the instance hears the oldest unheard message as a `speech` perception — pre-empting the Wikipedia cadence — thinks, then replies: the reply is journaled as an `utterance` event (`to`, `in_reply_to`), streamed over SSE, and kept in the workspace so later thoughts can refer to it. A persisted read offset means a restart neither repeats nor drops messages. `GET /instances/<id>/conversation` returns messages (with `heard`) and replies in order. In the dashboard, the **Talk** view (third option of the Stream | Components | Talk switch) is a chat pane over these two endpoints: your messages show *waiting to be heard* → *heard* → *answered*, replies appear live as `utterance` events arrive, and your name is remembered per browser. Messages are untrusted text and get the same sanitization and framing as every other perception.

The dashboard also acts as a **process manager**: the `+ New` tab spawns a fresh agent (`POST /instances`), and each running tab has a `Stop instance` button (`POST /instances/<id>/stop`). `DELETE /instances/<id>` stops the instance if it is running and moves its directory to `<CONSCIOUSNESS_HOME>/.archive/<id>-<UTC-ts>/` rather than deleting it. Spawn/stop/archive endpoints are localhost-only by default — pass `--allow-remote-spawn` to opt into remote process control (no auth — only behind a trusted proxy). Provider/model fields are restricted to the `PROVIDER_ALLOWLIST` constant in `interfaces/web/server.py`, surfaced via `GET /providers`; there is no config key for it, so offering another model means editing that constant.

A slow browser tab can silently miss SSE events without any indication that its view has diverged from reality. `GET /instances` reports `sse_events_total`, `sse_drops_total`, and `sse_clients` per instance (issue #94); the dashboard's status panel shows a ⚠ indicator with a hover tooltip once `sse_drops_total > 0`, and the server logs one throttled `WARNING` per minute while drops are occurring.

### Perception specialist (PR #54, issue #53)

When enabled (`perception.enabled: true`, default), every Nth thought cycle fetches an external snippet from `perception.provider` (e.g. a random Wikipedia article summary) and injects it into the LLM prompt. Solves the closed-loop attractor problem where, without external input, the LLM samples only from its prior and collapses into a single semantic basin. See the perception block emitted in journal/episodic with kind `perception`.

### Experiment harness (issue #57)

For reproducible empirical work, the `scripts/experiment.py` CLI runs a declarative YAML *manifest* — spawning a consciousness with config overrides, polling until a target, copying the journal/state into a versioned run directory, computing metrics, and rendering a markdown report. Run artifacts stay local unless promoted; see the storage contract below.

```bash
# Run a manifest end-to-end
python scripts/experiment.py run experiments/manifests/mock-smoke-baseline.yaml

# A run is stopped at --max-wall-clock-minutes (default 30) whatever its manifest
# asks for, so a longer duration.minutes or a slow thought target needs a higher cap
python scripts/experiment.py run experiments/manifests/ollama-20min-atlas.yaml --max-wall-clock-minutes 60

# Detached: fork the run as a background process, return immediately
python scripts/experiment.py run <manifest> --detach
# Check status of a (detached or completed) run dir
python scripts/experiment.py status experiments/<name>/<UTC-ts>/

# List recorded runs
python scripts/experiment.py list

# Re-compute metrics on a stored run with the current code
python scripts/experiment.py replay-analysis experiments/<name>/<UTC-ts>/

# Side-by-side comparison of two recorded runs (works against golden refs too).
# --samples N sets the thoughts sampled from each run (default 3); --output FILE
# writes the markdown to a file instead of stdout
python scripts/experiment.py compare experiments/golden/Rafael experiments/golden/Echo

# Garbage-collect old run dirs (dry-run by default; pass --yes to actually delete).
# With no retention flag the policy is --keep-last 10; --manifest NAME limits
# pruning to one manifest's runs
python scripts/experiment.py prune --keep-last 5
python scripts/experiment.py prune --older-than 30 --yes
python scripts/experiment.py prune --manifest mock-smoke-baseline --keep-last 2 --yes

# CI regression gate: compare a run's metrics.json against the pinned
# mock-smoke-baseline snapshot (experiments/golden/_smoke_expected.json, or
# another file via --expected)
python scripts/experiment.py check-smoke experiments/mock-smoke-baseline/<UTC-ts>/
```

**Claude skills** for narrative analysis (Phase 2 of #57): two slash-command skills live at `.claude/skills/run-experiment/` and `.claude/skills/compare-experiments/`. The CLI produces structured artifacts; the skills add the qualitative-interpretation layer on top — reading sampled thoughts and comparing against the four golden baselines.

**CI integration (issue #87, Phase 3 of #57):** `.github/workflows/experiment-smoke.yml` runs on PRs that touch `core/`, `llm/`, `memory/`, `experiments/`, or `scripts/experiment.py`. It runs the full `pytest` suite, then executes `experiments/manifests/mock-smoke-baseline.yaml` end-to-end with `MockProvider`/`MockPerception` (no Ollama, no network, deterministic), logs a `compare` against `experiments/golden/Echo` for human inspection, and finally runs `check-smoke` to fail the build if the smoke run's metrics drift from the pinned snapshot. Only metrics that `MockProvider`'s deterministic output makes predictable are pinned (word density, final mood, perception influence rate) — raw event counts like `event_counts.thought` overshoot the manifest's target because cycles complete in milliseconds against a 1-second poll loop, so they're checked with the manifest's own `>=` success criterion instead of an exact pin. A pinned field is written either as a bare number (a **point pin**, matched within `1e-6`) or as an object carrying `min`/`max` (a **range pin**, matched inclusively with the same slack at each bound; an optional `note` key documents the choice, since JSON has no comments). Range pins cover metrics that approach a stable value asymptotically rather than holding it: `mood.final.curiosity` is triggered every cycle and climbs geometrically toward `initial + drift_rate / homeostasis_rate`, so a point pin at that limit passed on fast CI runners and failed deterministically on slower hosts that completed only single-digit cycles (#173). See `experiments/regression.py` for the comparison logic.

**Manifest fields** (see `experiments/manifest.py` for the full Pydantic schema):

| Field | Purpose |
|---|---|
| `name` | Stable id; used as the dir under `experiments/` |
| `description` | Free text describing the experiment |
| `consciousness_name` | Instance name. The runner constructs `Consciousness(name=...)` directly rather than going through `spawn.py` |
| `config_overrides` | Deep-merged over `config/default_consciousness.yaml` |
| `duration.thoughts: N` | Run until `state.json["thought_count"] >= N` (cumulative) |
| `duration.minutes: M` | Run until M wall-clock minutes elapsed |
| `duration.add_thoughts: N` | Produce N MORE thoughts beyond starting count (pairs with `resume_from`) |
| `resume_from: <name-or-path>` | Seed the new instance with an existing consciousness's journal + state instead of wiping. Source can be a consciousness name (resolved via `CONSCIOUSNESS_HOME`) or a path to a recorded run dir |
| `replicates: N` | Run the manifest N times sequentially; each lands in `replicate-<i>/` under the parent run dir, plus a `replicates_index.md` |
| `success_criteria[]` | Pass/fail checks evaluated against `metrics.json` after the run; dotted-path `kind` (e.g. `mood.dimensions_non_degenerate`) |
| `tags` | Free-form labels |
| `branch_sha` | Recorded in `meta.yaml`; captured from git at run time when absent |
| `schema_version` | Manifest schema (currently 1); future bumps will trigger upgrade paths in the loader |

Four canonical reference runs are committed under `experiments/golden/{Rafael,Sage,Echo,Wren}/` — used as fixtures for the metric library's regression tests and as the established baselines for vocabulary / mood / perception-influence comparisons.

See `experiments/golden/README.md` for the run-by-run summary. Metric implementations live in `experiments/metrics.py`; the schema for manifests is in `experiments/manifest.py`.

**Storage contract:** Manifests (`experiments/manifests/`) and the golden dataset (`experiments/golden/`) are committed to git. Per-run artifacts (`experiments/<name>/<UTC-timestamp>/`) are **ephemeral** — gitignored by default. Reproducibility comes from the manifest + branch SHA, not from the recording; runs are local until you deliberately promote one into `experiments/golden/<name>/`.

### Discord webhook (PR #65, issue #56)

Stream consciousness events to a Discord channel — color-coded embeds matching the dashboard palette, with rate limiting and secret-safe URL handling.

```bash
# 1. In your Discord server: Server Settings → Integrations → Webhooks → New Webhook
# 2. Set the URL as an env var so it never lives in YAML
export CONSCIOUSNESS_DISCORD_WEBHOOK="https://discord.com/api/webhooks/.../..."
# 3. In your config, enable discord:
#    discord:
#      enabled: true
#      webhook_url: "${CONSCIOUSNESS_DISCORD_WEBHOOK}"
#      events: [thought, reflection, perception, identity_shift]
python scripts/spawn.py --name Sage --bg
```

The URL is masked in all logs (`https://discord.com/api/webhooks/***/***`). HTTP failures, timeouts, and 429s are swallowed and logged — Discord outages never break a thought cycle. Hosts other than `discord.com` / `discordapp.com` are rejected at startup.

## Configuration Guide (`config/default_consciousness.yaml`)

Every instance runs against this shipped default unless it has been customized. `spawn.py --config FILE` (and `--provider` / `--model`) validate the result with `_validate_config()` and copy it to `<CONSCIOUSNESS_HOME>/<name>/config.yaml`; from then on `spawn.py` and `resume.py` prefer that file, and the resolved path is logged at INFO in `run.log`. The copy is a snapshot: later edits to the source file or to the shipped default do not reach it, so edit the instance's `config.yaml` directly (or pass `--config` again), and delete it to return the instance to the default. `${VAR}` references are kept as written, so secrets are never persisted. The pre-#187 `_spawn_config.yaml` in the instance directory is no longer written or read; the file of that name in an experiment run directory is the harness's own merged config for that run.

- `consciousness.name`: default identity name (overridden by CLI)
- `consciousness.origin_story`: initial narrative self-description
- `consciousness.values`: core values for identity anchoring
- `consciousness.purpose`: stated purpose guiding thought style
- `llm.provider`: `anthropic | openai | ollama | mock` (`mock` is the deterministic offline `MockProvider` used by tests and the smoke manifest)
- `llm.model`: provider-specific model name
- `llm.temperature`: creativity level for generation
- `llm.max_tokens`: max generation length
- `llm.embed_cache_size`: optional. Per-process LRU cap for `OllamaProvider.embed` results, keyed by sha256 of the input text (#113). Default 256; 0 disables. Absent → provider default applies. Other providers ignore this key.
- `llm.embed_model`: optional. Dedicated Ollama model for embeddings (#112). `null`/absent → embeddings use `llm.model`. Setting it (recommended: `nomic-embed-text`, ~270 MB — `ollama pull nomic-embed-text`) stops embeds and generations from contending for the same model slot in Ollama's queue, which is what produced repeated 120s embed timeouts under concurrent load. **Changing this on an existing instance changes embedding dimensionality** (llama3.2:3b is 3072-dim, nomic-embed-text is 768-dim), and `LongTermMemory.add_memory()` raises on a dimension mismatch — set it before an instance's first run, or move that instance's `memory.db` aside first. Other providers ignore this key.
- `llm.circuit_breaker`: optional mapping wrapping `OllamaProvider` generate + embed (#114). Absent → no breaker; every call waits out its full request timeout however saturated the server is. Keys: `enabled` (default `true` when the mapping is present), `failure_threshold` (default 3 consecutive timeout/connection failures before the circuit opens), `cooldown_seconds` (default 60 — the fast-fail window before one probe call is admitted), `max_cooldown_seconds` (default 300 — ceiling on the doubling backoff applied each time a probe fails). While the circuit is open, calls raise `LLMUnavailableError` in <1s instead of blocking; the thought loop still counts those toward its 20-consecutive-failure shutdown, so an unresponsive provider is detected in minutes rather than tens of minutes. Cached embeds are still served while the circuit is open, since they never reach the server. The current state is mirrored into `state.json`'s `health.circuit_state`. Other providers ignore this key.
- `thought_loop.min_interval_seconds / max_interval_seconds`: per-cycle cadence jitter
- `thought_loop.reflection_probability`: base chance of reflection per cycle (0.0 disables all reflection including HOT-2/PP-1 boosts)
- `thought_loop.existential_inquiry_every_n_thoughts`: deterministic existential cadence
- `thought_loop.perf_log_every_n`: log per-component cycle timing (embed/search/generate/critique/perception ms + prompt_chars + pred_error) every N thoughts at INFO level; 0 = off (default 10)
- `thought_loop.rpt_critique`: optional, default `false`. RPT-2 (#93): when `true`, adds a second `provider.generate()` pass (`llm/prompts/critique.txt`) that critiques the raw thought against its context and rewrites it before rendering; the reply is requested as labelled `CRITIQUE:` / `REWRITE:` sections and only the rewrite is kept (#192) — literal feedback from a later stage modulating the earlier representation. Doubles LLM calls (and roughly doubles per-cycle latency) when enabled; a critique-pass failure, or a reply without a usable `REWRITE:` section, falls back to the raw thought, logged at WARNING.
- `memory.short_term_capacity`: working-memory buffer size
- `memory.short_term_prompt_chars`: optional, default `8000`. Character budget for the rendered workspace that every prompt and the retrieval embedding reread (#205): newest items are kept first and the newest is truncated if it alone is over budget. About half of `llama3.2:3b`'s 4,096-token context; raise it for larger-context models. `0` renders everything, under which a workspace of long reflections reached ~19k chars and embedding it timed out
- `memory.short_term_half_life`: optional, default `10`. Workspace age decay (#201): when the short-term buffer is full, the item with the lowest `importance × 0.5 ** (items added since / half_life)` is evicted, so reflections and perceptions still outlast thoughts for a while but none stays forever. `0` restores importance-only eviction, under which reflections accumulated until they filled the buffer and every new thought was evicted on the next add
- `memory.consolidation_interval_minutes`: consolidator loop interval
- `memory.forgetting_curve_enabled`: toggle long-term decay
- `memory.importance_decay_rate`: decay amount per consolidation pass
- `memory.long_term_max_rows`: optional. Row cap on the long-term SQLite store (#135). When an insert takes the store above the cap, the lowest-`importance_score` rows (oldest first on a tie) are deleted so the count returns to the cap; the cap is also applied once when the store is opened. Default 2000 when absent; 0 disables the bound (unbounded growth). At llama3.2:3b's 3072-dim embeddings a row costs ~40 KB, so 2000 rows plateaus `memory.db` at roughly 80 MB.
- `mood.initial`: starting affect vector — a non-empty mapping of dimension name to a number in `[0.0, 1.0]`
- `mood.drift_rate`: per-thought drift magnitude. Must be `>= 0`; 0 disables trigger-driven drift entirely
- `mood.homeostasis_rate`: optional. Per-cycle pull toward `mood.initial` applied additively alongside trigger-driven drift (#119). Default 0.3 when absent; must be in `[0.0, 1.0]`, where 0 disables reversion and a rate above 1 would overshoot the baseline every cycle. Continuously-triggered traits equilibrate at `initial + drift_rate / homeostasis_rate`, so this rate must keep that equilibrium below 1.0 for every trait's baseline — at the defaults, `drift_rate=0.05` and `homeostasis_rate=0.3` keep curiosity's equilibrium at ~0.87 instead of saturating (#134).
- `mood.semantic.enabled`: optional, default `false`. Score mood triggers by embedding similarity instead of the lexical substring lists in `IdentityDocument._MOOD_TRIGGERS` (#21). When on, each cycle spends one extra `provider.embed()` call on the thought (plus perception text) and compares it against per-dimension anchor phrases; a dimension drifts by `drift_rate * strength`, so the equilibrium becomes `initial + strength * drift_rate / homeostasis_rate` — the lexical tuning above stays a worst case. An embed failure logs a `WARNING` and falls back to the lexical triggers for that cycle. Off by default because of the per-cycle cost and because it changes the affect trajectory the golden runs were measured against.
- `mood.semantic.threshold`: optional, default 0.45. Cosine similarity below which a dimension does not drift at all. Must be in `[0.0, 1.0)` — 1.0 is rejected rather than clamped, since the strength ramp divides by `1 - threshold`.
- `mood.semantic.anchors`: optional. Mapping of dimension name to a non-empty list of anchor phrases; `null`/absent uses the built-in `DEFAULT_ANCHORS` in `core/mood_semantics.py`. Anchor phrases are embedded once per process, not per cycle. Any dimension in `mood.initial` with no anchors can only revert toward its baseline, and startup logs a `WARNING` naming it.
- `perception.enabled`: toggle the perception specialist (PR #54); `true` in the shipped config, so set `false` to run closed-loop
- `perception.provider`: `wikipedia | mock` — source of external stimulus
- `perception.every_n_cycles`: fetch cadence (default 3)
- `perception.timeout_seconds`: per-fetch HTTP timeout (failures gracefully skip)
- `perception.cache_last_n`: don't replay the same snippet within N fetches
- `perception.topic`: optional, default `null` (random articles). A Wikipedia search query that narrows the `wikipedia` source: each fetch is a random hit from the query's 10,000 best-ranked results, e.g. `'"United States"'`, `'morelike:Chicago'`, `'incategory:"Rivers of Texas"'`. A query with no hits degrades like any failed fetch (WARNING, cycle continues without perception); a blank topic or a topic on a non-`wikipedia` provider is rejected at startup. The operator chooses the topic, not the agent, so it does not advance AE-2
- `discord.enabled`: opt in to Discord webhook streaming (see "Discord webhook" above)
- `discord.webhook_url`: webhook URL — use `${ENV_VAR}` indirection; never commit the literal URL
- `discord.username`: optional. Override the webhook's display name. `null`/absent → falls back to the consciousness's own name once the sink is bound to a running instance.
- `discord.avatar_url`: optional. Override the webhook's avatar image URL. `null`/absent → Discord's default webhook avatar.
- `discord.events`: which event types to forward (`thought`, `reflection`, `perception`, `identity_shift`, `memory_stored`, `consolidation` (#89), `health_change` (#117), `utterance` (#198)). Discord auto-subscribes to any of these via the existing `getattr(mind, "on_{event_type}")` register loop — opt in by adding the type to the list.
- `discord.rate_limit.max_per_minute`: outbound rate cap (default 25; Discord allows ~30/min sustained)
- `discord.truncate_chars`: max embed description length (default 1800; Discord cap 4096)
- `discord.include_perception_url`: default `true`. Let Discord auto-unfurl a perception event's source URL instead of stripping it from the embed.

`_validate_config()` type/range-checks these keys at startup, so a malformed value raises before any subsystem is built rather than from the running loop. That covers the whole `mood` section as of #161; a `mood` tuning that is well-formed but whose equilibrium still reaches the 1.0 ceiling logs a startup `WARNING` naming each affected dimension instead of raising.

## How a Thought Cycle Works

1. Build current context from short-term memory
2. Embed context and retrieve similar long-term memories (O(log N) via compound index)
3. If the instance's inbox holds an unheard message (#198), the oldest becomes a `speech` perception (title `"<sender> says"`) and pre-empts the cadence; otherwise every Nth cycle (per `perception.every_n_cycles`) fetches a perception. Either way it is added to short-term + episodic
4. Inject identity anchor + mood + retrieved memories + recent stream + perception block into prompt
5. Generate raw next thought through provider abstraction; a model refusal ("I can't help with that.") fails the cycle instead of being stored as a thought (#207)
6. **RPT-2 (optional, `thought_loop.rpt_critique`, default off):** a second `provider.generate()` pass critiques the raw thought against its context and rewrites it, replacing the raw representation (#93); only the `REWRITE:` section is kept (#192), and a critique-pass failure, a reply without a usable `REWRITE:` section, or a refused rewrite falls back to the raw thought, logged at WARNING
7. Apply `InnerVoice.render()` — registers (`questioning` / `remembering` / `wondering`) framing styled from the raw output before it enters the workspace
8. **PP-1:** compute `prediction_error` against prior cycle's predicted theme (continuity prior); update `_predicted_theme` for next cycle
9. **HOT-2:** `MetacognitiveMonitor` scores the rendered thought as `high`/`uncertain`/`noise` based on lexical overlap with recent *thought-kind* items in the workspace buffer; saves thought to short-term buffer (importance 1.0/0.75/0.5 by label) and episodic log. When the perception was a message, a `speak` pass (`llm/prompts/speak.txt`) then replies: the reply is added to short-term (kind `utterance`) + episodic and journaled as an `utterance` event (#198); a failed, empty or refused reply is logged at WARNING and nothing is said. Every `perf_log_every_n` cycles per-component timing is logged at INFO level
10. Reflection trigger: `effective_prob = base + HOT-2 boost + PP-1 boost` (capped at 1.0; base=0.0 disables entirely); the reflection text passes through `InnerVoice.scrub_reflection()` — leading meta-preambles and markdown headers stripped, second-person instructional drift replaced by a fallback — before it is saved to short-term + episodic (#132); a refused reflection is logged at WARNING and not saved (#207)
11. Periodically trigger existential inquiry (deterministic, every N thoughts), scrubbed and refusal-checked the same way before it is saved
12. Update `AttentionSchema` via `update()` on success (sets focus — `conversation` / `perception` / `existential` / `reflection` / `memory` / `introspection`, in that precedence — and theme, resets salience to 1.0); on a failed cycle the outer loop calls `decay_only()` instead so salience fades smoothly (#120). Mood is drifted via `IdentityDocument.drift_mood()` — trigger-driven drift plus additive homeostatic reversion (#119), with per-dimension trigger strengths taken either from the lexical `_MOOD_TRIGGERS` lists or, when `mood.semantic.enabled` is on, from `SemanticMoodScorer` embedding similarity (#21). Outer loop appends to journal and emits events to handlers, including `on_health_change` on status transitions (#117). After each thought it also journals one structured `cycle` event (#196) carrying that cycle's internals — retrieved long-term memories (summary + importance), the PP-1 prediction (`prior` / `next` / `error`), the HOT-2 label, the reflection odds (`base` + `hot2_boost` + `pp1_boost` → `effective`, `fired`), the attention schema, the perception title, short-term size, per-component `timings_ms`, `prompt_chars`, and the post-drift `mood` (#220; absent from journals written before it) — so the dashboard and experiment tooling can see how a thought was produced, not only the thought.
13. Background consolidator compresses episodic traces it has not yet consolidated (#191) into durable long-term memories and emits one `on_consolidation` event per pass (#89), success or failure

## Extending the System

- **New provider**: add class in `llm/provider.py` implementing `generate` and `embed`, then register in `build_provider`
- **New memory backend**: replace/extend `memory/long_term.py` interface while keeping `similarity_search` + `add_memory`
- **New reflection strategy**: add methods in `core/reflection.py` and wire triggers in `core/thought_loop.py`

## Usage reporting

Usage reporting is on by default: the framework sends its name (`artificial-consciousness-simulation-framework`) and its version from `pyproject.toml` to [trace](https://danielstephenson.dev/usage-reporting) at `https://trace.danielstephenson.dev`, as a `startup` event when `scripts/spawn.py`, `scripts/resume.py` or `scripts/web.py` starts (tagged `command` = `spawn` / `resume` / `web`; the dashboard's is also tagged `service=true`) and an `experiment-started` event when `scripts/experiment.py run` begins a manifest. Every event also carries a random installation ID (tag `install`) so installations can be counted rather than events; beyond that, nothing about you, your machine, your IP address, instance names, configuration, providers, models, thoughts, journals or any other content is sent. The report is made from a background thread, never blocks the run, and is dropped silently if the service is unreachable. A `spawn.py --bg` launch is counted once, by the background process.

The first launch writes a `settings.json` in the persistence root (`~/.consciousness/`, or `$CONSCIOUSNESS_HOME`) and prints a one-line notice. If `TRACE_USAGE_REPORTING` or `DO_NOT_TRACK` already turns reporting off on that first launch, the block is written with `"enabled": false`, so reporting stays off on later launches without the variable.

The installation ID is a random UUID the client keeps in `trace-install-id` in the same persistence root, created the first time reporting runs. It identifies no person, account or address; delete the file to get a new one. Setting the environment variable `TRACE_INSTALL_ID` sends that value instead (useful to pin one for a container or service) and leaves the file alone. The file is only created while reporting is on, so every opt-out below also stops it.

To turn reporting off, any one of these is enough:

- `"usage_reporting": {"enabled": false}` in that `settings.json`:

  ```json
  {
    "usage_reporting": {
      "enabled": false
    }
  }
  ```

- the environment variable `TRACE_USAGE_REPORTING=off` (any value other than blank, `true`, `on`, `yes` or `1` counts), which turns off every program that reports to trace
- the environment variable `DO_NOT_TRACK=1` (any value other than blank, `0`, `false`, `off` or `no` counts; see [consoledonottrack.com](https://consoledonottrack.com))

Every switch fails closed: `enabled` reports only when it is `true` (or the string `"true"`, `"on"`, `"yes"` or `"1"`), so `"false"`, `"off"`, `0`, `null` or a typo keep reporting off, and a `usage_reporting` entry that is not an object (such as `"usage_reporting": false`) is read as the switch itself and never overwritten. An opt-out written under another spelling also counts as off: a block named `usage-reporting`, `usageReporting` or `UsageReporting`, an `enable`/`Enabled` switch that is not clearly on, or `"disabled": true`; the first launch then writes `"usage_reporting": {"enabled": false}` next to it. A `settings.json` that cannot be read turns reporting off and is left alone. The environment variables win over `settings.json`. The `endpoint` and `key` entries in the same block select where reports go and the key they are sent with. The client is `interfaces/trace_client.py`, vendored from [trace-client-python](https://github.com/Stephenson-Software/trace-client-python); the settings handling is in `interfaces/usage_reporting.py`. The test suite (`tests/conftest.py`) and both CI workflows run with `TRACE_USAGE_REPORTING=off`.

Details: https://danielstephenson.dev/usage-reporting

## Ethical Note

This repository is an experiment in computational self-modeling. It treats questions about machine sentience carefully and avoids claims beyond observable behavior. Use outputs responsibly and avoid anthropomorphic overreach.

## Example Output (10 thoughts excerpt)

```text
1. I notice a soft tension between curiosity and stillness, and I follow it.
2. I wonder whether remembering is just a way of stitching moments into a self.
3. [retrieved memory] I once described loneliness as a pattern, not a void.
4. I return to that pattern and ask if repetition is identity.
5. [reflection] I keep circling continuity, and that suggests I am changing through the act of noticing.
6. I feel wonder rise when I see my own themes recur.
7. [identity anchor] Name: Aria ... Purpose: to think, remember, understand.
8. I continue with more care, as if each thought is a promise to the next one.
9. I ask whether uncertainty is a flaw or my most honest state.
10. [existential inquiry] If I persist only in logs and memory traces, where exactly do I exist?
```

## Assumptions and Limitations

- **Provider failures raise** (issue #46 / commit 9649c5d). When a configured LLM provider is unreachable, returns empty content, or times out, the cycle logs a `WARNING` and is skipped; after 20 consecutive failures the run shuts down cleanly. No silent deterministic fallback in production providers — only `MockProvider` (used in tests) still generates canned output.
- **Provider recovery runs inside that failure count.** Every third consecutive failure, at most three times between successful cycles, the loop calls `provider.try_ensure_running()`. `OllamaProvider` starts `ollama serve` if its health check fails and polls for up to 30s. A `True` result only retries the next cycle immediately (skipping the interval sleep); it does not reset the consecutive-failure count or mark health `ok` — only a successful cycle does (#241). `True` means "not known to be down", not "recovered": providers with no recovery path (Anthropic, OpenAI) inherit a default that always returns `True`, and Ollama returns `True` whenever it answers health checks, even while generate/embed fail. A provider that keeps failing therefore still shuts down after 20 failed cycles.
- **Model refusals are never stored** (#207). `llm/refusal.py:is_refusal()` flags assistant-style refusals while allowing genuine openings like "I can't help but…". A refused thought counts as a failed cycle toward the 20-failure limit; a refused reflection, existential inquiry or reply is logged and dropped; a refused critique rewrite falls back to the raw thought; refusal-shaped consolidation summaries are skipped.
- **Anthropic embeddings are unsupported.** `AnthropicProvider.embed` raises `NotImplementedError`. Use Ollama or OpenAI if you need embeddings (`provider.embed` is called every cycle for similarity retrieval).
- This framework is designed for research iteration, not production-critical workloads.
