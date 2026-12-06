# Unattended Dyno-Lean rounds

The [whole-system campaign](DYNAMO-FRONTIER.md) documents the research priorities and fixed-offer serving queue.

The Linux workstation runs `dyno-lean-campaign.timer` through its user systemd manager. The timer starts a round every two hours on Pacific time. The timer catches up once when the workstation comes back after a missed interval. The user manager has lingering enabled, so the timer can run with your Mac disconnected.

Each component round runs three Codex CLI agents in order. A GPT‑6.2 Sol designer chooses one bounded experiment at extra-high effort. A GPT‑6 Luna executor prepares and tests it at max effort in the isolated checkout. A GPT‑6.2 Astra reviewer audits the evidence at high effort. The designer and reviewer use read-only shells, and the executor uses workspace-write. A clean checkout can fast-forward to the local framework revision while the Dynamo pin is the same. Local experiment edits and divergent history stay in the checkout.

The [system portfolio](CAMPAIGN-PORTFOLIO.md) registers bounded checks for KVCR, Atrium, SCALA, Dynamo Sandbox, and ARX under the same campaign lock.

## Optimize a component

1. The designer names one target case before seeing timings and explains the expected reduction in CPU work. The initial tracks are request hashing and KV-transfer summary construction.
2. The executor supplies a patch for the named Dynamo source file. The controller copies that patch into the round record and builds the pinned baseline and candidate from a separate clean checkout.
3. The existing benchmark compares the two native outputs, checks both in Lean, and takes 16 alternating-order pairs on one logical CPU for every case. The controller recomputes the paired intervals from the raw samples.
4. The target's 95% interval must support a CPU time improvement of at least 2%, and each control's interval must stay within the 5% slowdown budget for its upper bound. The reviewer must also approve the shortlist. Ambiguous cases and regressions retain their raw evidence for subsequent rounds.

These thresholds shortlist local changes for a matched serving run. GPU runs are a separate execution step, where throughput and latency can be measured on real model workers. Each new designer receives recent outcomes and proposed follow-ups.

## Follow the work

- `.lake/agent-campaign/DASHBOARD.html` is the dashboard artifact. The workstation's `dyno-lean-dashboard.service` refreshes the file as results change and serves the live version at `http://127.0.0.1:8769/`. It shows the active phase, next scheduled round, parallel workstreams, and links to the measured run data. Open the URL in a Codex desktop Browser tab. When the Browser runs on your Mac, forward desk port 8769 through your existing SSH connection first.
- `.lake/agent-campaign/STATUS.md` shows the current phase, experiment, and recent outcomes. It updates as phases change. The current agent's JSONL event log shows activity within the phase.
- `.lake/agent-campaign/SHOWCASE.md` is the benchmark thread draft. It starts with linked benchmark evidence already in this repo. The loop adds reviewed CPU benchmark results and keeps proof and simulation results in the status history.
- `.lake/agent-campaign/runs/` stores each round's inputs, model responses, CLI event logs, code status and tracked diffs, and final verdict. Raw benchmark outputs may also live in the isolated `.lake/agent-campaign/checkout/.lake/campaign/` tree. A result is always read with its workload and measurement scope.

The showcase stays local. The round can run local CPU tests and benchmarks within the executor's sandbox. A GPU or other cluster benchmark uses its separate approved launch path. The underlying `codex exec` sessions are ephemeral and their event logs are retained in the round directory.

The dashboard refreshes every ten seconds and listens only on loopback. Its evidence routes serve the selected benchmark JSON files and reviewed round results. For a manual preview, run `python3 -B -m experiments.campaign_dashboard --port 8769` from the repo root. Manage the installed view with `systemctl --user status dyno-lean-dashboard.service`.

The GB300 AgentX panel reads `.lake/agent-campaign/agentx/status.json`. Record `state` and `summary` while preparing the run, then record the numeric `job_id` returned by Slurm. Stage that job’s output receipts under `agentx/<job_id>/` in the same dashboard state directory. The panel links `run.json` and `pair-result.json`. It displays the A/B metrics when both AgentX profiles pass submission validity and their imported ARM64 runtimes match `input-lock.json`, `baseline-imports.json`, and `candidate-imports.json`. A smoke pass appears as startup status. Publish each downloaded receipt with an atomic rename so refreshes see complete files. When Slurm completes and the receipts pass validation, the desk collector records `Completed and verified` and regenerates the thread draft with the same paired metrics.

## Control the timer

```bash
systemctl --user list-timers dyno-lean-campaign.timer
systemctl --user status dyno-lean-campaign.service
journalctl --user -u dyno-lean-campaign.service -n 30
```

Run an extra round with `systemctl --user start --no-block dyno-lean-campaign.service`. One lock covers the entire round so a second invocation cannot compete with the first. Use `systemctl --user disable --now dyno-lean-campaign.timer` to pause future starts and `systemctl --user stop dyno-lean-campaign.service` to stop an active round. Re-enable the timer with `systemctl --user enable --now dyno-lean-campaign.timer`.

If a model loses access or credentials can no longer refresh, the runner writes `.lake/agent-campaign/BLOCKED`. After restoring access, remove that marker and start another round. Each failed attempt retains its logs. For a manual run on a configured workstation, use `python3 -B -m experiments.campaign_loop` from the repo root with Codex and the repository toolchains on `PATH`.
