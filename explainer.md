# Dyno-Lean, from first principles

Dyno-Lean asks two questions about a change to NVIDIA Dynamo. **Does it make the right decision?** And **does that decision cost the serving system less time or work?** We need separate evidence for each question. A proof can explain why a change preserves a decision. A benchmark measures how much that change costs on the path a request actually takes.

## Where Dynamo fits

A request reaches Dynamo while other requests may already be using the model workers. Admission decides when it can go, and routing picks a worker. These decisions can interact when a request has to wait for a particular worker. The engine on that worker decides how to fit the request into GPU batches, then generates and streams tokens. A change in one of those steps can be cheap in isolation and still have little effect on the total time a user spends waiting.

```mermaid
flowchart LR
    A[Request arrives] --> B[Dynamo queues and routes the request]
    B --> C[Engine schedules GPU work]
    C --> D[Tokens reach the user]
```

Lean is a tool for writing precise rules and checking conclusions from them. Here, we write a small model of one decision, run the real Dynamo code on the same inputs, and compare the recorded outcomes. The model can also support a proof that covers all inputs within its assumptions. The native comparison tells us whether the real implementation agreed on the cases we exercised.

## Example 1. What happens when a slot opens at a deadline?

Imagine one busy worker and one waiting request. A deadline means the request is eligible to expire once the clock reaches that time. There are two operations. The expiry operation checks the clock and removes a due request. The capacity operation takes an eligible request off the queue and returns it to the scheduler for dispatch. At this queue interface, the capacity operation receives no clock value.

The test gives the request a deadline one nanosecond before the slot opens, then exactly when it opens. For each deadline it runs the two callbacks in both possible orders, using a controlled clock. The first operation that removes the request determines what the second operation sees.

```text
One request is waiting. Its deadline is already due.

Expiry first     → removes the request as expired → capacity finds an empty queue
Capacity first   → removes it for dispatch        → expiry finds an empty queue
```

| Deadline relative to the slot opening | Expiry callback first | Capacity callback first |
| --- | --- | --- |
| One nanosecond before | Request expires | Request is dispatched |
| At the same time | Request expires | Request is dispatched |

Take the exact deadline case. Call the moment the slot opens **10 ns**, and set the deadline to **10 ns**. The rule `deadline ≤ now` makes `10 ≤ 10` true. If expiry checks first, it removes the request. When dispatch comes next, there is nothing to send. If dispatch comes first, it removes the request from the queue. The expiry check still sees that the deadline is due, but the request is gone. Both paths leave an empty queue, so counting the remaining requests alone would miss the difference.

```mermaid
flowchart TD
    start[At 10 ns, one request is waiting] --> expiry[Check expiry first]
    start --> dispatch[Dispatch first]
    expiry --> expired[One expiry, no dispatch, zero waiting]
    dispatch --> sent[No expiry, one dispatch, zero waiting]
```

Lean computes those three outputs from its own rules. Rust records the same three outputs from the real queue. The checker matches the rows case by case. A mismatch in any output would fail the comparison, even if both queues ended empty. [Comparison script](experiments/admission-queue-deadline/check.py)

Real Rust and the independent Lean model agreed on **all four cases**, including the final queue size. That establishes why the direct queue operations are order-sensitive. A separate test of the scheduler that calls this queue found that due requests expired in all four tested deadline-boundary cases, including when release was posted before the scheduler's next poll. That extra test matters because posting an event and processing it are distinct steps. The evidence here describes decisions under controlled clocks. The experiment collected no performance timings. [Queue report](experiments/admission-queue-deadline/README.md) · [Native results](experiments/admission-queue-deadline/native.json) · [Lean model](DynamoVerification/AdmissionQueue.lean) · [Scheduler results](experiments/results/admission-actor-boundary.json)

To rerun the four-case comparison, use the repository's pinned Lean and Rust toolchains and prepare the adapter as described in the setup instructions. [Build instructions](README.md#build-and-test)

```bash
python3 -B experiments/admission-queue-deadline/check.py
```

## Example 2. Why a quicker worker pick may leave serving speed unchanged

In one routing mode, Dynamo gives workers weights and picks one from a random draw. Suppose the weights are **2, 3, and 5**, and the draw is **0.15**. The total weight is 10. The first worker covers draws through 0.20, so it wins. The original code divides all three weights by 10 before it checks the draw. The candidate divides each weight as it reaches it and stops after the first division in this example.

Lean shows that for the same ordered weights and draw, computing each division as needed gives the same comparison at every row reached, so both methods pick the same row. The CPU experiment then times those implementations. Early draws made the isolated sampler about **4–12% faster**. One late-draw case at 64 rows was **12% slower**. The original loop can use vector instructions to divide several values together. The modified loop can skip work on an early return, but it divides one value at a time on the way there. [Picker proof](DynamoVerification/Picker.lean) · [Component benchmark](experiments/README.md#default-worker-picker-sampling)

The serving repeat ran the real Dynamo HTTP and routing path with CPU Mocker workers, which simulate model generation. Both builds used the same workload, and the runner alternated their order across eight pairs. All **57,600 requests** completed with the expected output. The candidate served **0.16% more requests per second** at the median of the paired ratios and was faster in four of eight pairs. The p95 time to the first token rose **0.82%**. These results establish roughly flat throughput for this workload. The frontend used about 31% of one logical core, and the run measured no GPU model execution. [Serving experiment](experiments/LIVE-SERVING.md#picker-repeat-with-ram-backed-logs) · [Paired measurements](experiments/results/live-picker-tmpfs.json)

## Example 3. Does cheaper request hashing help on GB300?

Dynamo groups prompt tokens into blocks and computes short identifiers called **hashes**. These help it match a prompt prefix to work the service has already cached. Imagine a block needs four tokens. A request with three tokens contains no complete block, so this path has nothing to hash. The candidate returns before creating a temporary buffer. For plain text on little-endian machines, it also skips a buffer that the code already knows how to do without. Both builds should still emit the same block identifiers. [Patch](experiments/patches/skip-text-hash-scratch.patch)

1. **Check the input boundary.** Lean proves that the formula for counting complete windows agrees with the rule that a complete window must fit inside the input. For example, with four-token blocks, both rules give zero blocks for three tokens and one block for four tokens. The test then compares the hashes produced by both native builds with a reference that writes out the bytes for each window. The proof covers the window rule. The hash comparison covers the tested inputs. [Lean proof](DynamoVerification/HashLayout.lean) · [Native comparison](experiments/README.md#compare-dynamo-request-hashing)
2. **Measure the operation.** In the isolated CPU benchmark, the patch cut allocation calls from two to one for the tested 16-token text and keyed cases. Median CPU time fell about 9% and 10% respectively. That gives us a concrete reason to try the patch in a full serving run. [Paired CPU data](experiments/results/request-hash-cpu.json)
3. **Measure the whole request.** Replay the same AgentX workload against DeepSeek V4.1 Flash on the same four GB300 GPUs. A **baseline** is the original build. The **candidate** is the same source with the text-hash patch applied. Keep the model, engine image, replay settings, and warmup policy fixed. Start each arm with fresh serving processes and caches. The short startup check exercises both arms. The timed run measures both arms and records which native library each one actually loaded. [GPU experiment design](experiments/LIVE-SERVING.md#gpu-showcase) · [Evidence checks](experiments/agentx_dashboard.py)

```mermaid
flowchart LR
    build[Build original and patched Dynamo for ARM64] --> smoke[Short startup check for both builds]
    smoke --> base[Time baseline on four GB300 GPUs]
    base --> fresh[Restart serving and reset caches]
    fresh --> candidate[Time candidate on the same four GPUs]
    candidate --> verify[Check both profiles and compare metrics]
```

Read the comparison in terms a user can feel. **Time to first token** measures how long the first word-like piece takes to appear. **Inter-token latency** measures the gap between pieces after generation starts. **p90** is the value that 90% of observations are at or below. **Tokens per second per GPU** measures how much work each GPU gets through. A useful result may improve one metric while making another worse, so the dashboard shows them together. [Dashboard publication rules](experiments/CAMPAIGN-LOOP.md#follow-the-work)

As of December 5, 2026, the project has CPU hash measurements and no completed GB300 pair. Once both AgentX profiles pass validation, their numbers describe that pair. Repeating the run with the candidate first checks whether running in a particular order affected the difference.

## How to read a Dyno-Lean result

| Evidence | What it lets us conclude |
| --- | --- |
| Lean proof and matching native traces | Which rule holds in the model, and whether the real code followed it on the tested inputs. |
| Paired CPU benchmark | How much faster or slower the touched operation was for a specified input. |
| Full Dynamo HTTP run with Mocker | What happened to request latency and throughput across real serving and routing code with modeled workers. |
| Matched GPU serving run | What changed for an actual model, hardware configuration, and workload. For the planned AgentX comparison, that means valid baseline and candidate profiles with the same inputs and verified runtime builds. |

For a first exercise, move the queue deadline from **10 ns** to **11 ns** and leave the slot opening at **10 ns**. Predict whether either callback order will expire the request at 10 ns. Then read `takeExpired` in the Lean model and check which comparison changed. [Lean queue model](DynamoVerification/AdmissionQueue.lean) · [Learn Lean with runnable examples](LEARN-LEAN.md) · [Experiment index](experiments/README.md)
