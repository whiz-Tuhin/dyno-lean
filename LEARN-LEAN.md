# Learn Lean through Dyno-Lean

Start with a serving question. If we change how Dynamo queues requests or how an engine batches tokens, can we get more requests within their latency targets while preserving the behavior we rely on? Lean helps us say exactly what must hold. Replays and benchmarks show what happened under a particular workload.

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

The same debugging habit applies to Dynamo. A strict boundary can drop a valid request. A theorem may need an extra premise about the workload. And a proof about one quantity must be connected to the quantity we actually measure.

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

`some 1` means the ledger passed validation and one request qualified. `none` means the ledger failed validation. An accepted ledger could also return `some 0` if every completion missed a target. The repo's general theorem says that whenever `check` returns a count, that count is at most the length of the offered workload. Read its proof in three moves. Acceptance gives us a matching list of requests, matching lists have the same length, and counting qualifying rows cannot exceed that length. [Theorem and proof](DynamoVerification/EngineReplay.lean#L41-L51)

**Try it.** Change B's last-token and terminal times from 10 to 9, then predict the result before running it. Keeping the original first example's assertion gives you a proof failure to read. Update the assertion to `some 2` after you have explained why. Next, try removing B's completion or making A arrive after its first token. Predict which errors invalidate the entire ledger.

## 4. What has happened so far

| Evidence | Result | Scope |
| --- | --- | --- |
| Lean models and checks | We check selected behaviors in Dynamo's lifecycle traces, cache-prefix projections, request hashing, worker picker, and KV transfer. We also check candidate schedules and prove capacity bounds for explicit service models. | Each property applies to its stated inputs and assumptions. [Framework](README.md) |
| Component benchmarks | KV transfer summary construction was 7–9% faster on the tested mixed-source inputs. Short text hashing improved by up to 10% in isolation. One projection patch lowered projection p99 by 26% and raised add p99 by 12%. The follow-up patch passed 139 native tests. | The revised projection patch still needs concurrent timing. [Component results](experiments/README.md) · [Projection campaign](experiments/PROJECTION-CAMPAIGN.md) |
| Live serving | Dynamo's real frontend handled 115,200 requests with zero errors across two CPU Mocker rounds. The latest picker repeat showed +0.16% throughput, with four of eight pairs faster. | Mocker supplies model work. This workload used about 31% of one frontend core in the picker repeat. [Live serving results](experiments/LIVE-SERVING.md) |
| Cross-layer CPU replay | Lean independently scored 5,760 completions from 120 runs. At the higher arrival rate and a fixed 96-token setting, the vLLM model qualified 46/48 requests with router queuing disabled and 20/48 with the 0.35 threshold. The TensorRT-LLM model qualified 48/48 in both settings. | Dynamo's native router was paired with modeled engines and fixed forward-pass times. [Replay and Astra review](experiments/ENGINE-SCHEDULING.md) |
| GB300 | The two-model AgentX plan passed local dry runs. | A broker-enabled connection and matched ARM64 builds are still pending. [GPU benchmark approach](experiments/LIVE-SERVING.md#gpu-showcase) |

The latest experiment used the same idea as the two-request example. Produce the offered workload independently, capture each completion, and check the count from the rows. We also read the actual scheduler source. vLLM allocates work within a per-step token budget, SGLang has its own prefill and cache rules, and TensorRT-LLM separates capacity and microbatch decisions. We need to record those engine-specific decisions before claiming that a property holds inside the engine. [Engine scheduler sources](experiments/ENGINE-SCHEDULING.md#source-review)

**Can Lean help us find a speedup?** It can prove that a cheaper algorithm preserves an output under stated conditions, or show how much headroom a scheduling model leaves. The benchmark measures the effect. Our projection work shows why both matter. The earlier patch lowered p99 projection time by 26% and raised p99 add time by 12% in the same replay. The revised model proves that copying a terminal rank snapshot and filling the result after releasing the read guard preserves overlap depths for the same observed trie path. The next replay needs to measure both operation types to show whether releasing the guard earlier helps writers. [Projection theorem](DynamoVerification/ProjectionFusion.lean) · [Measured tradeoff](experiments/PROJECTION-CAMPAIGN.md)

## 5. What we're focusing on now

**The active focus is Dynamo admission plus engine scheduling.** Dynamo decides which worker receives the request and when it leaves the router queue. The engine decides which requests get tokens in each iteration. Their interaction affects how long a request waits for its first token and how often it gets subsequent tokens.

1. **Model one real queue transition.** Start with one request occupying capacity and a waiting request with an explicit deadline. Advance the clock, release capacity, and check whether the waiting request dispatches or expires. Run the same event sequence through the actual Dynamo queue and the Lean model, then compare decisions.
2. **Add the engine side.** Join the router's decision to vLLM's iteration records by request and attempt. Account for reserved capacity, scheduled work, emitted tokens, and cleanup after cancellation or preemption. Add SGLang and TensorRT-LLM once their adapters can provide equivalent observations.
3. **Measure the performance question.** Run matched configurations under a fixed offered load. Compare requests meeting the latency targets per second, p99 time to first token, and work repeated after preemption. The CPU replay helps select configurations. The real-engine run supplies the hardware measurements. [Experiment design](experiments/ENGINE-SCHEDULING.md#where-to-extend-dyno-lean)

The **speed-of-light** question starts by naming the constraint. If a model says there are at most 10 steps and each can issue at most 16 tokens, then at most 160 tokens can be issued in that model. A valid schedule reaching 160 makes the bound tight. Connecting that claim to GB300 means checking how long representative steps take and what resources the real engine can use together. We already have this pattern in a simple prefill, handoff, and decode model. [Capacity-bound proof](DynamoVerification/Envelope.lean)

This is worth exploring because the same checker can catch inconsistent observations and score a candidate that an optimizer proposes. An AI agent could search over schedules, while Lean verifies the resulting schedule against a pinned workload and constraints. Hardware measurements can then tell us which checked candidates actually improve serving. [Fixed scheduling reward](reward/fixed_schedule.py)
