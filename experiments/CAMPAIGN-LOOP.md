# Unattended Dyno-Lean rounds

The [whole-system campaign](DYNAMO-FRONTIER.md) documents the research priorities and fixed-offer serving queue.

The desk runs the campaign at :10 and :40 Pacific and checks for new evidence at :00 and :30. The timers catch up once when the workstation recovers from a missed interval. The workstation's user manager has lingering enabled, so the timers can run with your Mac disconnected.

The component round uses Aria's division of work. The controller verifies the framework and Dynamo pins, then a source reader traces a mechanism through the pinned source. A GPT‑6.2 Sol designer chooses a falsifiable experiment at extra-high effort and a separate skeptic challenges the mechanism and controls. A GPT‑6 Luna developer prepares the change at max effort. The controller runs the Lean checks and matched measurements from a separate checkout, then a GPT‑6.2 Astra reviewer audits the evidence at high effort. When a phase fails, a fixer records the earliest recoverable cause and a proposed check. The controller reuses a clean component checkout and keeps a checkout with local edits at its original path when starting a successor.

The independent evidence review uses the SOLIS Auto modelling, kernels, and serving areas. Each area receives excerpts from at most two distinct receipts, along with their paths and checksums. The modelling area checks predicted limits and the measurements that could refute them. The kernels area estimates which measured operation is worth optimizing. The serving area checks placement, handoff, admission, and user-visible metrics. The review timer invokes up to two area agents at a time and reviews unchanged evidence only once per review version and pinned revision. Astra gets the full evidence index and checks the specialists' conclusions.

The role boundaries follow [Aria's Codex agent definitions](https://gitlab-master.nvidia.com/nbommi/aria-op/-/tree/ee7974ec96a158566a4f50a89562eff0f298f9fc/.codex/agents). The three areas and realignment cadence follow the [SOLIS Auto core playbooks](https://gitlab-master.nvidia.com/compute/solis/solis-auto-core/-/tree/056347cb3f542370b8bcd24a182e2e9d160993f9). The independent reviewer and Lean evidence gates remain part of Dyno-Lean's own controller.

Each review opens read-only copies of the input files captured at the start of its round. The round's `input.json` hashes those copies, and `source-index.json` maps them back to their originals. Edits to a live source during a review stay eligible for the next round. The current verdict applies to the archived bytes it cites.

The [system portfolio](CAMPAIGN-PORTFOLIO.md) registers bounded checks for KVCR, Atrium, SCALA, Dynamo Sandbox, and ARX under the same campaign lock.

## Optimize a component

1. The designer names one target case before seeing timings and explains the expected reduction in CPU work. The initial tracks are request hashing and KV-transfer summary construction.
2. The executor supplies a patch for the named Dynamo source file. The controller copies that patch into the round record and builds the pinned baseline and candidate from a separate clean checkout.
3. The existing benchmark compares the two native outputs, checks both in Lean, and takes 16 alternating-order pairs on one logical CPU for every case. The controller recomputes the paired intervals from the raw samples.
4. The target's 95% interval must support a CPU time improvement of at least 2%, and each control's interval must stay within the 5% slowdown budget for its upper bound. The reviewer must also approve the shortlist. Ambiguous cases and regressions retain their raw evidence for subsequent rounds.

An automated component round skips a repeat when an earlier round retained a benchmark with the same resulting source bytes, baseline, case, benchmark sources, and local measurement configuration. The round links the earlier receipt. An independently designed replication can still use the direct paired runner.

The source reader and designer receive the recent executor's evidence when a round ends inconclusively. When the same local preflight has already failed, they look for a changed input or a provisioned runtime before proposing another attempt. An independent experiment can proceed while the prerequisite remains open. Cluster records carry their last observation time so an old state can be checked before a new launch.

When the skeptic finds that the proposed experiment cannot answer its question, the controller records the missing control and ends the round before starting the executor. The next designer can use that result to pick a smaller diagnostic or a different mechanism. A usable plan can still include a focused control that fits the round.

The skeptic receives the designer's proposal and the pinned source-reader findings together. It checks the decisive claim with the relevant source or receipt and returns a verdict before the executor starts. A replay of the December 10 03:40 Pacific round kept the same model, effort, and 180-second deadline. It produced a valid verdict in 41.75 seconds. The verdict held the serving candidate until the checker can show that the slowest decode rank permits an earlier gather.

These thresholds shortlist local changes for a matched serving run. GPU runs are a separate execution step, where throughput and latency can be measured on real model workers. Each new designer receives recent outcomes and proposed follow-ups.

## Follow the work

- `.lake/agent-campaign/DASHBOARD.html` is the dashboard artifact. The workstation's `dyno-lean-dashboard.service` refreshes the file as results change and serves the live version at `http://127.0.0.1:8769/`. It shows the active phase, next scheduled round, parallel workstreams, and links to the measured run data. Open the URL in a Codex desktop Browser tab. When the Browser runs on your Mac, forward desk port 8769 through your existing SSH connection first.
- `.lake/agent-campaign/STATUS.md` shows the current phase, experiment, and recent outcomes. It updates as phases change. The current agent's JSONL event log shows activity within the phase.
- `.lake/agent-campaign/SHOWCASE.md` is the benchmark thread draft. It starts with linked benchmark evidence already in this repo. The loop adds reviewed CPU benchmark results and keeps proof and simulation results in the status history.
- `.lake/agent-campaign/runs/` stores each round's inputs, model responses, CLI event logs, source pins, tracked diffs, and final verdict. The checkout recorded in `infra.json` contains any raw files the developer wrote under `.lake/campaign/<round>/`. Independent evidence reviews and area replies are under `.lake/agent-campaign/reviews/`.

The showcase stays local. The round can run local CPU tests and benchmarks within the executor's sandbox. A GPU or other cluster benchmark uses its separate approved launch path. The underlying `codex exec` sessions are ephemeral and their event logs are retained in the round directory.

The dashboard refreshes every ten seconds and listens only on loopback. Its evidence routes serve the selected benchmark JSON files and reviewed round results. For a manual preview, run `python3 -B -m experiments.campaign_dashboard --port 8769` from the repo root. Manage the installed view with `systemctl --user status dyno-lean-dashboard.service`.

The GB300 AgentX panel reads `.lake/agent-campaign/agentx/status.json`. Record `state` and `summary` while preparing the run, then record the numeric `job_id` returned by Slurm. Stage that job’s output receipts under `agentx/<job_id>/` in the same dashboard state directory. The panel links `run.json` and `pair-result.json`. It displays the A/B metrics when both AgentX profiles pass submission validity and their imported ARM64 runtimes match `input-lock.json`, `baseline-imports.json`, and `candidate-imports.json`. A smoke pass appears as startup status. Publish each downloaded receipt with an atomic rename so refreshes see complete files. When Slurm completes and the receipts pass validation, the desk collector records `Completed and verified` and regenerates the thread draft with the same paired metrics.

The Rubin GLM handoff collector records Slurm completion before fetching the archive. A transient download error keeps collection pending on the same job. A missing capture file or failed evidence check records `check_failed` and saves `check-failure.json` beside the local capture. After correcting the cause, run `python3 -B -m experiments.collect_glm_frontend_arm64 --name <tracker> --retry-check` to check the same allocation again. The private dashboard carries the checked ready-only comparison even while the repository replay is being archived. It shows the captured padding-pass count and the overlap with the checked intake windows for the padding trace.

## Control the timer

```bash
systemctl --user list-timers dyno-lean-campaign.timer
systemctl --user status dyno-lean-campaign.service
journalctl --user -u dyno-lean-campaign.service -n 30
```

Run an extra round with `systemctl --user start --no-block dyno-lean-campaign.service`. One lock covers the entire round so a second invocation cannot compete with the first. Use `systemctl --user disable --now dyno-lean-campaign.timer` to pause future starts and `systemctl --user stop dyno-lean-campaign.service` to stop an active round. Re-enable the timer with `systemctl --user enable --now dyno-lean-campaign.timer`.

If a model loses access or credentials can no longer refresh, the runner writes `.lake/agent-campaign/BLOCKED`. After restoring access, remove that marker and start another round. Each failed attempt retains its logs. For a manual run on a configured workstation, use `python3 -B -m experiments.campaign_loop` from the repo root with Codex and the repository toolchains on `PATH`.
