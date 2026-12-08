# Learn Lean through Dyno-Lean

Start with a serving question. If we change how Dynamo queues requests or how an engine batches tokens, can we get more requests within their latency targets while preserving the behavior we rely on? Lean helps us say exactly what must hold. Replays and benchmarks show what happened under a particular workload.

Work through the [math exercises](#2-lean-in-mathematics), then run the [routing lab](#4-follow-a-real-dynamo-experiment) and the [capacity lab](#5-estimate-the-room-for-improvement). Each uses the same research habit. Predict what should happen, run the check, and explain what would make your prediction fail.

## 1. What a proof assistant does

A **type** says what kind of value you have. `Nat` is the type of natural numbers, including zero. `Bool` contains `true` and `false`. `Prop` is the type of propositions, which are statements you can try to prove. Writing a theorem means supplying evidence of its proposition. Lean's kernel checks that the evidence fits the statement. [Propositions and proofs](https://leanprover.github.io/theorem_proving_in_lean4/Propositions-and-Proofs/)

In this example, the function makes a decision about concrete inputs. The theorem at the bottom checks that the boundary value is accepted. The `by` block gives Lean a tactic, which is a program for constructing part or all of a proof. `decide` uses a decision procedure for the concrete proposition. [Lean tactic reference](https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/)

```lean
import Std

def withinLimit (elapsed limit : Nat) : Bool :=
  decide (elapsed ≤ limit)

#check withinLimit        -- Nat → Nat → Bool
#eval withinLimit 5 5     -- true
#eval withinLimit 6 5     -- false

example : withinLimit 5 5 = true := by
  decide
```

`#check` displays a type. `#eval` runs the expression with the given inputs. A theorem can go further and cover every input of the stated type. Here `results` can be any list of Boolean results. `countP` counts the entries for which its predicate returns `true`. We can reuse a theorem from Lean's standard library to prove that the count is at most the list length.

```lean
import Std

theorem qualifyingCountLeLength (results : List Bool) :
    results.countP (fun passed => passed) ≤ results.length := by
  exact List.countP_le_length
```

Read the statement before the proof. The goal follows the final `:`. `exact` supplies evidence that matches that goal. For file-based practice, save one Lean block per scratch file and run `lake env lean <path>` from this checkout. The repository pins Lean 4.24.0. [Lean learning resources](https://lean-lang.org/learn/)

## 2. Lean in mathematics

Mathematicians use Lean to write definitions and proofs in a form that other people can check and build on. **Mathlib** is a shared library of those definitions and theorems, covering areas such as algebra, analysis, and topology. Much of the work is splitting a big argument into smaller lemmas and making their assumptions explicit so the pieces fit together. [Mathlib community](https://leanprover-community.github.io/) · [Mathlib paper](https://arxiv.org/abs/1910.09336)

- **Learning and teaching.** Terence Tao's Lean companion to *Analysis I* lets you practice formalizing arguments from the textbook. [Analysis I companion](https://github.com/teorth/analysis)
- **Checking research proofs.** The Liquid Tensor Experiment formalized a theorem of Clausen and Scholze on liquid vector spaces. Yaël Dillies, Terence Tao, and collaborators also organized a Lean formalization of the proof of Marton's conjecture in additive combinatorics. Both projects assembled many smaller results into a proof that Lean can check. [Liquid Tensor Experiment](https://leanprover-community.github.io/blog/posts/lte-final/) · [Marton's conjecture project](https://github.com/teorth/pfr)

### A proof for every natural number

To prove `0 + n = n` for every `n`, **induction** asks for a base case at zero and a step that shows how a proof at `n` yields a proof at `n + 1`. In the step, `ih` is the induction hypothesis, `0 + n = n`. The `rw` tactic rewrites using equalities. `Nat.add_succ` moves the successor outside the addition, then `ih` reduces the remaining `0 + n` to `n`. The examples here use Lean's included `Std` library. [Induction and recursion](https://leanprover.github.io/theorem_proving_in_lean4/Induction-and-Recursion/)

```lean
import Std

example (n : Nat) : 0 + n = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.add_succ, ih]
```

### Learn from three mistakes

Run each starter in its own scratch file with `lake env lean <path>`. Each starter has a deliberate error. Before looking at the answers, write down what Lean needs to prove, what you gave it, and one change you think will help.

**Exercise 1. A boundary mistake.** Suppose a budget of five means using all five units is allowed. Predict whether the statement below is true, then run it. Repair the statement to express the intended rule.

```lean
import Std

example : (5 : Nat) < 5 := by
  decide
```

**Exercise 2. A tactic that needs more evidence.** `rfl` closes an equality when both sides reduce to the same expression. Try proving `0 + n = n` in one step with `rfl`. Next swap the sides of the *addition* to `n + 0` and compare. Use the working induction above or find a standard library lemma to prove the original statement.

```lean
import Std

example (n : Nat) : 0 + n = n := by
  rfl
```

**Exercise 3. Evidence for a different claim.** Given `h : used ≤ budget`, we want to show that adding one to both sides preserves the inequality. Try supplying `h` directly. Read both types in Lean's error and find a lemma that turns one into the other.

```lean
import Std

example (used budget : Nat) (h : used ≤ budget) : used + 1 ≤ budget + 1 := by
  exact h
```

### Check your repairs

1. `5 < 5` is false. The allowance includes equality, so use `≤`. The same distinction matters for a request that meets its TTFT limit exactly.
2. `0 + n = n` is true. Lean's definition of natural-number addition reduces on the second argument, so `n + 0` reduces directly and `0 + n` needs an argument when `n` is unknown. Use the induction proof or reuse `Nat.zero_add`.
3. The type of `h` is `used ≤ budget`. The goal is `used + 1 ≤ budget + 1`. `Nat.add_le_add_right` takes the first proposition's proof and returns evidence for the second.

```lean
import Std

example : (5 : Nat) ≤ 5 := by decide

example (n : Nat) : n + 0 = n := by rfl
example (n : Nat) : 0 + n = n := Nat.zero_add n

example (used budget : Nat) (h : used ≤ budget) : used + 1 ≤ budget + 1 := by
  exact Nat.add_le_add_right h 1
```

The same debugging habit applies to Dynamo. A strict boundary can drop a valid request. A theorem may need an extra premise about the workload. A proof about one quantity must be connected to the quantity we actually measure.

## 3. Turn a serving question into a check

Say we offer two requests, A and B. We want to count completions with time to first token (TTFT) at most **5 μs** and mean time between output tokens (ITL) at most **2 μs**. These toy units keep the arithmetic visible. Each request produces three tokens, so there are **two** inter-token intervals.

| Request | Arrival | First token | Last token | TTFT | Mean ITL | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A | 0 μs | 5 μs | 9 μs | 5 μs | (9 − 5) / 2 = 2 μs | Yes |
| B | 0 μs | 5 μs | 10 μs | 5 μs | (10 − 5) / 2 = 2.5 μs | No |

The **offered workload** is the independent list of what we asked the system to do. The **completion ledger** records what the system reported. The checker matches IDs, arrival times, and token counts, checks that the timestamps are in order, then computes the score. It compares `last − first` with `limit × (output tokens − 1)` to handle fractional means exactly with integer arithmetic. [Engine replay checker](DynamoVerification/EngineReplay.lean)

This example calls the actual Dyno-Lean function. Run `lake build` before importing it.

```lean
import DynamoVerification.EngineReplay

open DynamoVerification.EngineReplay

def requestA : Request := ⟨"A", 0, 8, 3⟩
def requestB : Request := ⟨"B", 0, 8, 3⟩
def finishedA : Completion := ⟨requestA, 5, 9, 9⟩
def finishedB : Completion := ⟨requestB, 5, 10, 10⟩
def limits : Limits := ⟨5, 2⟩

#eval check limits [requestA, requestB] [finishedA, finishedB] -- some 1
#eval check limits [requestA, requestB] [finishedA, finishedA] -- none

example : check limits [requestA, requestB] [finishedA, finishedB] = some 1 := by
  decide

#check accepted_count_le_offered
```

`some 1` means the ledger passed validation and one request qualified. `none` means the ledger failed validation. An accepted ledger could also return `some 0` if every completion missed a target. The repo's general theorem says that whenever `check` returns a count, that count is at most the length of the offered workload. Read its proof in three moves. Acceptance gives us a matching list of requests, matching lists have the same length, and counting qualifying rows cannot exceed that length. [Theorem and proof](DynamoVerification/EngineReplay.lean#L86)

**Try it.** Change B's last-token and terminal times from 10 to 9, then predict the result before running it. Keeping the original first example's assertion gives you a proof failure to read. Update the assertion to `some 2` after you have explained why. Next, try removing B's completion or making A arrive after its first token. Predict which errors invalidate the entire ledger.

## 4. Follow a real Dynamo experiment

An inference request has two stages. **Prefill** reads the prompt and builds the model state needed for generation. **Decode** uses that state to generate the response. Dynamo can run prefill on a separate worker and transfer the state, or let the decode worker handle prefill locally. Local prefill saves a transfer and uses time on the worker that is also generating responses for other requests.

### How can a router tell whether a worker is busy?

The cache index answers which worker has seen part of a prompt. The serving router's booking state answers which requests are still occupying the workers. We used two native Dynamo routers and two CPU Mocker workers with router state synchronization disabled. Both routers saw the cache update. The router that sent four requests saw all four bookings, while the other router still reported zero. A load-aware policy needs the serving router's own view in this setup.

```mermaid
flowchart LR
    S[Serving router] -->|Sends four requests| W[Worker]
    W -->|Publishes cached blocks| S
    W -->|Publishes cached blocks| O[Observer router]
    S --> A[Reports four bookings]
    O --> B[Reports zero bookings]
```

Lean checks the recorded worker and rank IDs, three cached blocks in both views, four bookings only in the serving view, and zero bookings after the requests finish. It also checks that the worker returned eight tokens on each request. Try changing the observer's busy count from zero to four in a copy of the receipt's `receipt` object and run `dyno-lean check-router-local-observation` on that object. The result becomes `inconclusive` because the observations no longer establish that only the serving router sees the load. This tells us where to read a decision input. The size of a serving gain needs a matched GPU run. [Recorded observations](experiments/results/dynamo-router-local-observation-cpu-mocker.json)

### How can a warm worker look cold to the router?

vLLM can reuse cached tokens even when its event publisher has no connection to Dynamo. On GB300, vLLM reported 384 cached tokens for each of four prefixes while the router saw zero blocks. We opened the exact vLLM build's publisher source and found that a literal TCP loopback address tells it to connect. Dynamo also connects. A private Unix socket tells the publisher to listen, giving Dynamo a place to connect. On CPU, that one change took the same test store from no handshake or relay delivery to one observed handshake and one delivered store. The GPU run also needs to check that the received events describe the blocks vLLM actually reuses. [CPU transport comparison](experiments/results/deepseek-v41-ipc-publisher-cpu.json) · [GB300 cache miss receipt](experiments/results/deepseek-v41-routing-4097436.json)

```mermaid
flowchart LR
    VA[vLLM publisher] -->|Tries to connect| X[Address with no listener]
    DA[Dynamo relay] -->|Tries to connect| X
    VB[vLLM publisher] -->|Listens on| U[Private Unix socket]
    DB[Dynamo relay] -->|Connects to| U
    U -->|Carries cached-block events| R[Router index]
```

**Try it.** In a scratch copy of the GB300 receipt, find `wireAttribution` and `leanVerdict`. Explain how the wire capture can be incomplete while Lean still rejects the residency claim. The Lean check compares the pinned worker's actual reuse and the router's view. The connection observations narrow down where those views diverge.

### Why check the request that was sent?

A session can stay associated with one worker even when a single turn runs on a less busy worker. The router first holds the original session binding, then authorizes a specific worker and rank for that turn. The outgoing payload tells the engine which rank actually gets the work. If the router checked only its plan when committing the send, a changed payload could pass. The native replay changed only the outgoing rank, watched the real router stop the request before returning tokens, then checked that the next turn still used the original worker. [Lean-checked native replay](experiments/results/deepseek-v41-one-turn-affinity-normal-path.json)

**Try it.** Extract the receipt object and run `dyno-lean check-normal-guard-replay` on it. In the `wrong_rank` case, change only `commitTarget.rank` from `1` to `0`, leaving `sent.rank` at `1`. Lean rejects the ledger because the commit checked a different rank from the one recorded at the transport boundary. Restore it, then add one token to that row. The checker also rejects this attempted response leak.

### How do we tell whether the draft model affects the answer?

Speculative decoding uses a draft model to propose tokens that the serving engine verifies. On GB300, the same worker gave different first tokens when the cache was cold and warm, even with the same cache salt. To test whether DSpark plays a role, run it on one pair of GPUs and turn it off on the other. Restart both workers and swap the modes. Each GPU pair now supplies its own comparison. Lean checks that the prompts, seeds, cache salts and counts of reused tokens match, then compares the output token lists. [Original GB300 quality receipt](experiments/results/deepseek-v41-routing-4097632.json) · [Crossover checker](DynamoVerification/QualityControls.lean)

**Try it.** Suppose DSpark on reuses 512 tokens and DSpark off reuses 384 for the same warm request. Even if the answers differ, that pair cannot isolate the effect of DSpark. Explain which part of the checker would discard it and why the startup logs still matter.

### What can go wrong when the router acts on load?

```mermaid
flowchart LR
    offer[Request arrives] --> choose{Router chooses a path}
    choose -->|Remote| prefill[Prefill worker builds model state]
    prefill --> transfer[Transfer model state]
    transfer --> generate[Decode worker generates output]
    choose -->|Local| local[Decode worker also does prefill]
    local --> generate
```

In one GB300 experiment, a load-aware policy took more requests through the latency targets than a fixed short-prompt policy. Two 720-offer comparisons moved from **641 to 720** and **659 to 720** on timing. Each load-aware arm also produced **15 outputs** that differed from the frozen token reference. The static arms had zero such differences. The collector and output diagnosis assigned every mismatch to a long prompt handled locally. The arm-level quality gate withheld both candidate scores. That result suggests a sharper hypothesis. Let idle prefill workers take short prompts when they can, and preserve the existing remote path for long prompts. [GB300 run 4083517](experiments/results/gb300-conditional-length-abba-4083517.json) · [Output diagnosis](experiments/results/conditional-topology-output-4083517.json) · [Guarded follow-up](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#guarded-short-load-follow-up)

This is how the Lean score gate treats those inputs. Save the block as another scratch file after `lake build`. `true` means the reference covers the offered workload. The second input is the mismatch count, and the third is the timing count.

```lean
import DynamoVerification.EngineReplay

open DynamoVerification.CoDesign

#eval referenceValidatedCount true 0 641    -- some 641
#eval referenceValidatedCount true 15 720   -- none
#eval referenceValidatedCount false 0 720  -- none
```

The last line represents an incomplete reference. If the evidence is incomplete, a reported zero mismatches cannot establish agreement. [Quality gate and proof](DynamoVerification/EngineReplay.lean#L154)

### Run the routing lab

The static rule allows local prefill when the prompt has fewer than 128 tokens and the decode guard is open. The candidate adds one requirement. We must have observed that the selected prefill worker is busy. In Lean, `some true` means it was observed busy, `some false` means it was observed idle, and `none` means its state was unavailable. [Executable policy and four proofs](experiments/conditional_short_load_oracle.lean)

From the repository root, create a scratch copy of the real model and check it.

```bash
mkdir -p .lake/learning
cp experiments/conditional_short_load_oracle.lean .lake/learning/RouteContract.lean
lake env lean .lake/learning/RouteContract.lean
```

Append this Lean block to the scratch file. Predict each result before running the command again. The second argument is whether the decode guard is busy.

```lean
open ConditionalShortLoad

#eval loadBypass 127 false (some true)   -- true
#eval loadBypass 128 false (some true)   -- false
#eval loadBypass 127 true (some true)    -- false
#eval loadBypass 127 false none         -- false

example (tokens : Nat) (busy : Option Bool)
    (long : 128 ≤ tokens) : loadBypass tokens false busy = false := by
  exact loadBypass_rejects_long tokens false busy long
```

**Break the contract.** Change `< 128` to `≤ 128` in the scratch definition of `staticBypass`. Rerun Lean. The 128-token case now returns `true`, and the proof that all prompts at least 128 tokens stay remote fails. Restore the original comparison. Then replace `(prefillBusy == some true)` with `(prefillBusy != some false)` in `loadBypass`. The unknown-state case now returns `true`. Which proof flags it? Restore the comparison and check that the file passes again.

<details>
<summary>Check your reasoning</summary>

`loadBypass_rejects_long` covers every natural number at or above 128. The first edit makes the boundary case a counterexample. `loadBypass_requires_observed_busy_prefill` checks what happens without a prefill observation. The second edit treats an unknown state as permission. In both cases, start with the concrete counterexample before inspecting the failed proof tactic.

</details>

| Evidence | What this experiment learned |
| --- | --- |
| Lean theorem | Every bypass the guarded policy allows is also allowed by the static policy. Long prompts, a busy decoder, and missing prefill observations prevent bypass in the model. [Proofs](experiments/conditional_short_load_oracle.lean) |
| Native differential test | Dynamo agreed with the executable model on 64 observed dispatches across both policy orders. The fixture included 127 and 128 tokens, idle and busy prefill, and both decode-guard states. The fixture served synthetic tokens. [Replay receipt](experiments/results/conditional-short-load-replay.json) |
| Matched GPU measurement | Job 4083517 measured the earlier policy's timing and found output differences. The guarded follow-up kept long prompts remote and preserved all 4,320 outputs. Both comparisons qualified fewer requests under the guarded rule, and the static calibration varied by more than either difference. [Guarded GPU result](experiments/results/gb300-conditional-short-load-abba-4085803.json) |

## 5. Estimate the room for improvement

Suppose there are eight time slots. Prefill and decode each occupy one slot per request. A shared handoff occupies two slots per request, so a handoff can use only the six slots left between the earliest possible prefill and the latest possible decode. At most three requests can finish. A schedule that finishes three is a **witness** that this upper bound is achievable under those rules. The actual `Envelope` model makes these stages and capacity rules explicit. [Bound and optimality theorem](DynamoVerification/Envelope.lean)

Run `lake build` and save this as `.lake/learning/Capacity.lean`. Check it with `lake env lean .lake/learning/Capacity.lean`.

```lean
import DynamoVerification.Envelope

open DynamoVerification.Envelope

def offers : List (Nat × Nat) := [(0, 0), (1, 1), (2, 2), (3, 3)]
def profile : Profile := ⟨8, 2, 1, 1⟩
def schedule : List Job :=
  [⟨0, 0, 0, 1, 3, 0⟩, ⟨1, 1, 1, 3, 5, 0⟩, ⟨2, 2, 2, 5, 7, 0⟩]

#eval upperBound offers profile  -- 3
example : Feasible offers profile schedule := by decide
example : schedule.length = upperBound offers profile := by decide

example (candidate : List Job) (valid : Feasible offers profile candidate) :
    candidate.length ≤ schedule.length := by
  have optimal := tightWitnessIsOptimal offers profile schedule (by decide) (by decide) (by decide)
  exact optimal.2 candidate valid
```

**Try it.** Change the second field of `profile` from `2` to `1`. The old schedule still fits. Predict the new upper bound and construct a schedule that reaches it. Hint. Give request `i` prefill slot `i`, handoff slot `i + 1`, and decode slot `i + 2`. Then think of one real constraint that could make this schedule unrealistic, such as a link shared by several worker pairs.

This is one use of a **performance model**. It tells you which resource caps throughput under explicit assumptions. For real GPUs, start with measured bytes moved, independently measured usable link bandwidth, and observed engine phases. A transfer of `B` bytes over a link with peak usable rate `R` takes at least `B / R` seconds. Work on another resource may overlap. Measure the critical path before interpreting the gap between the real run and the model as room for a speedup. [Shared-link model](DynamoVerification/ResourceFloor.lean)

## 6. Use agents to explore, and keep the experiment fixed

Two examples show where the method transfers. Cedar's team wrote an executable Lean model and checked that the production implementation agreed with it on generated cases. AlphaProof used Lean's proof states and proof checking as feedback during proof search. In Dyno-Lean, an agent can search over policy changes, schedule witnesses, tests, and proofs. We keep the workload, claims, and score under independent control, then run the same checks for every candidate. A passed check is feedback for the search. An actual training loop would need a separate decision about how to collect and use that feedback. [Cedar verification-guided development](https://www.amazon.science/publications/how-we-built-cedar-a-verification-guided-approach) · [AlphaProof paper](https://www.nature.com/articles/s41586-025-09833-y) · [Fixed scheduling reward](reward/fixed_schedule.py)

```mermaid
flowchart LR
    hypothesis[Pick one bottleneck and a prediction] --> contract[Freeze the rule, workload, and score]
    contract --> propose[Agent proposes a change and a counterexample]
    propose --> check[Lean checks the claim and native code replays the cases]
    check --> measure[Matched benchmark checks quality and performance]
    measure --> review[Reviewer checks the evidence and records the next question]
    review --> hypothesis
```

The reviewed claim matters as much as the proof. An agent could accurately prove that counting a list never exceeds its length while forgetting to check that the list includes every request. Test the checker by deliberately removing a slow offer, duplicating another, and changing one output token. A trustworthy score requires those cases to be rejected by the appropriate evidence gate. Keep the candidate patch separate from the held-out workload, the output reference, and the scorer. [Ledger checks](DynamoVerification/EngineReplay.lean#L128) · [Campaign roles and review](experiments/CAMPAIGN-LOOP.md)

| Next experiment | Lean's contribution | What the system must show |
| --- | --- | --- |
| Guarded routing on GB300 | Specify exactly which offers may change path, and use the complete ledger and output-reference gates to score the run. | The route and output checks passed. The performance screen did not pass. Use the measured drift and stage timings to design a more discriminating routing experiment. |
| Prefill-to-decode handoff | Check that decode starts only after the right attempt has the whole prefix, even when cancel, completion, and retry events arrive out of order. | Join real attempt IDs across workers and verify that the adapter captures the relevant events. Measure transport wait, engine scheduling wait, and the cost of tracing. [Handoff proofs](DynamoVerification/HandoffReplay.lean) |
| Engine scheduling on GB300 and Vera Rubin | Model admitted work, per-step token budgets, and resource ownership. Prove a capacity bound only when the model has a clear resource constraint. | Measure whether the candidate actually uses the added budget, then compare output quality, goodput, latency tails, and repeated work with the matched baseline. Extend a result to another engine or workload with a separate run. [Scheduling study](experiments/ENGINE-SCHEDULING.md) |

Use Lean when you can name a precise rule or an auditable score. Reach first for a profiler or a matched benchmark when the question is which real GPU operation dominates. The [experiment explainer](explainer.md) traces both kinds of evidence through the campaign's findings.

This is worth exploring because the same checker can catch inconsistent observations and score a candidate that an optimizer proposes. An AI agent could search over schedules, while Lean verifies the resulting schedule against a pinned workload and constraints. Hardware measurements can then tell us which checked candidates actually improve serving. [Fixed scheduling reward](reward/fixed_schedule.py)
