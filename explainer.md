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

## What Lean does in this campaign

Lean is a programming language and a proof assistant. Think of a **theorem** as a statement we want to hold, and a **proof** as the chain of reasons that establishes it. For instance, if a request's cache became ready at 10 ms and its engine scheduled it at 14 ms, its scheduling wait was 4 ms. We can prove a broader rule once: whenever readiness comes before scheduling, this wait cannot be negative. Lean checks the reasoning that makes the rule true for every input it describes.

We also write programs in Lean that check real records. Give one a list of 720 offered requests, the response for each request, and a time limit. It can check that all 720 have outcomes, that none is counted twice, and that the requests marked within the time limit really passed. If a benchmark supplied exact expected token IDs, the checker can look for differences. The person designing the experiment still decides what to record and which rules matter.

```mermaid
flowchart LR
    R[Write precise rules for queues, requests or timing] --> K[Lean checks the proof against the rules]
    C[Run original and candidate code] --> T[Record requests, times and token IDs]
    R --> V[Write an executable Lean checker]
    T --> V
    V --> E[Accept or reject the records against the rules]
    E --> M[Compare the measured outcomes]
```

The clocks and GPU counters supply the measurements. Lean supplies a check on what those measurements can count as. A missing or mismatched request ID can invalidate a comparison even if both runs printed a higher throughput number. A clean check still depends on the experiment capturing the right events and holding the right conditions fixed. [Runnable Lean introduction](LEARN-LEAN.md)

**How to read the numbers.** The baseline is the reference configuration and the candidate is the one change being tested. **Goodput** counts the requests that meet the chosen latency limits per second or per GPU-second. An SLO is a latency target, such as first token within 150 ms. Some comparisons additionally require exact output tokens. **p95** is the latency at or below which 95% of the measured requests fall. A **CPU fixture** runs real software against controlled test inputs. A **GPU qualification** establishes that a particular model or path ran.

## Find the explanation for a result

| Finding | Walkthrough |
| --- | --- |
| A larger engine setting raised goodput in the tested vLLM and SGLang workloads | [vLLM prefill budget](#vllm-prefill-budget) · [SGLang chunk size](#sglang-chunk-size) |
| Splitting prefill and decode had a cost in one layout, and conditional routing helped on one tray | [Serving on one worker or splitting the work](#serving-on-one-worker-or-splitting-the-work) · [Conditional prefill and decode](#conditional-prefill-and-decode) |
| The shuffled GB300 run exposed output differences, and the follow-up proves which requests may change route | [Guarded routing walkthrough and exercise](LEARN-LEAN.md#4-follow-a-real-dynamo-experiment) |
| Two latency counters measured too short or too long an interval | [First-token reporting](#first-token-reporting) · [Inter-token reporting](#inter-token-reporting) |
| Decode readiness gave us a way to locate one part of a wait | [Where a request waits after prefill](#example-5-where-does-a-request-wait-after-prefill) |
| Archived Kimi requests waited much longer for the KV completion report than for admission after it | [Which wait can move Kimi's p90?](#which-wait-can-move-kimis-p90) |
| Kimi's prefill burst concentrated work in requests that reused no prefix tokens | [What happens if we move only cold requests?](experiments/KIMI-COLD-PREFILL.md) |
| Earlier cache notification and more active decode slots addressed two separate waits | [Early receive and decode slots](#early-receive-and-decode-slots) |
| CUDA graphs accelerated decode and exposed a context-sensitive token difference | [CUDA graphs and exact output](#cuda-graphs-and-exact-output) |
| A returning turn used a less busy peer in the native replay while keeping its original session binding | [One-turn session routing](#one-turn-session-routing) |
| The split budgets had different effects between runs | [Split budgets and run-order effects](#split-budgets-and-run-order-effects) |
| Some CPU code became cheaper with little change at the service boundary | [KV-transfer planning](#kv-transfer-planning) · [Slot tracker](#slot-tracker) · [Worker picker](#example-2-why-a-quicker-worker-pick-may-leave-serving-speed-unchanged) |
| The hash change had different effects on AgentX throughput and latency | [Request hashing and AgentX](#example-3-does-cheaper-request-hashing-help-on-gb300) |
| We checked the queue's behavior at a deadline and learned why controls matter | [Deadline and dispatch](#example-1-what-happens-when-a-slot-opens-at-a-deadline) · [Testing two changes together](#example-4-do-two-individually-measured-changes-work-well-together) |
| Several hardware paths now have receipts for real work | [KV handoff and peer reuse](#kv-handoff-and-peer-reuse) · [TensorRT-LLM and Vera Rubin](#tensorrt-llm-and-vera-rubin) |
| A faster KV read helps only when it advances the GPU's last dependency | [GLM transfer timing](#when-does-an-earlier-glm-cache-read-help-the-gpu) |
| Four Rubin GPUs shared a much slower path when reading the other CPU socket's memory | [SCALA memory placement](#why-does-scala-care-which-cpu-socket-holds-its-memory) |
| KVCR spent less CPU allocating cache slots under eviction | [How do we know KVCR had to evict?](#how-do-we-know-kvcr-had-to-evict) |
| KVCR staged the first layer early and restored the rest in one batch | [Can the GPU start before the whole cache page arrives?](#can-the-gpu-start-before-the-whole-cache-page-arrives) |
| Skipping short KVCR restores cut copies and sped up the first token for those requests | [When is KVCR reuse worth a read?](#when-is-kvcr-reuse-worth-a-read) |
| The portfolio checked shared-link limits, cache ownership and tool retries | [Related system checks](#related-system-checks) |
| You want to learn Lean and apply it with AI agents | [Math exercises](LEARN-LEAN.md#2-lean-in-mathematics) · [Capacity lab](LEARN-LEAN.md#5-estimate-the-room-for-improvement) · [Agent experiment loop](LEARN-LEAN.md#6-use-agents-to-explore-and-keep-the-experiment-fixed) |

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

```mermaid
flowchart LR
    D[Same draw and worker weights] --> A[Original divides all weights first]
    D --> B[Candidate divides each weight as it visits it]
    A --> W[Same worker selected]
    B --> W
    W --> H[HTTP benchmark measures the full request path]
```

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

Two GB300 AgentX pairs exercised the hashing change in opposite orders. Total tokens per second per GPU increased **0.61% and 1.64%**, and output tokens per second per GPU increased **0.55% and 0.95%**. At the same time, p90 first-token latency rose **2.59% and 8.19%**. The profiles served different request counts, and one baseline recorded an empty response. Lean's window proof and the native hash checks explain why the patch can do less work on the tested inputs while preserving hashes. The AgentX validator checks the benchmark profiles. The pairs leave the effect on latency-qualified goodput open. [Paired results and limits](experiments/DYNAMO-FRONTIER.md#from-a-model-to-a-real-run)

## Example 4. Do two individually measured changes work well together?

Dynamo decides when and where to send requests. The engine decides how much generation work it can take in each step. Changing Dynamo's queue can change the batch that reaches an engine, so we test the four combinations on identical arrivals.

```mermaid
flowchart LR
    A[Same 48 requests and latency targets] --> B[Neither change]
    A --> C[Dynamo queue only]
    A --> D[Engine token budget only]
    A --> E[Both changes]
    B & C & D & E --> F[Lean checks each offer and counts requests meeting the targets]
```

In one vLLM Mocker replay the four counts were 16, 10, 46, and 20. The queue-only change cost six qualified requests and the engine-only change added 30. If those changes added independently, applying both would score 40. The observed score was 20. We call that 20-request shortfall the **interaction**. It is a reason to profile where the queue holds work as the engine's budget changes. The engine timings in this replay came from a model. [Experiment and evidence](experiments/DYNAMO-FRONTIER.md#dynamo--engine-experiment)

**Exercise.** Imagine the queue-only run leaves a failed request out of its log. All other rows show the same outputs and timings. Would the four-way comparison still be valid? Then try recomputing the interaction if the joint score were 40. Lean's two checks follow the same reasoning. Every scheduled request needs an outcome, and a score of 40 would imply zero interaction. [Checker and proof](DynamoVerification/EngineReplay.lean)

## Example 5. Where does a request wait after prefill?

In split serving, one GPU worker reads the prompt and produces a **KV cache**, the saved information the next worker needs to generate tokens. The decode worker receives that cache, then waits for its scheduler to choose the request. The client sees a token later, after the engine has produced it and the server has streamed it.

The diagram follows one request. The timestamps for the two outlined boxes come from the same decode process.

```mermaid
flowchart LR
    A[Prefill finishes] --> B[Decode scheduler receives notice that the KV cache is ready]
    B --> C[Decode scheduler first selects the request]
    C --> D[Client receives the first token]
    style B stroke:#406aa6,stroke-width:2px
    style C stroke:#406aa6,stroke-width:2px
```

The hard part is making sure the two timestamps describe **the same attempt**. The client names each offer. Dynamo maps that offer to its request ID. vLLM adds an engine attempt ID, which can change if it retries. The checker follows those IDs and asks Lean to verify that each planned offer has one distinct attempt, with readiness recorded at or before scheduling. Choosing the right endpoints in the actual engine is part of the instrumentation. The proof checks the records the instrument produces. [Lean readiness check](DynamoVerification/DecodeReadiness.lean) · [Hardware evidence check](experiments/check_loaded_decode_readiness.py)

The first GB300 run replayed one request at a time. All 32 split requests joined successfully, and their median ready-to-scheduled wait was about **1.16 ms** at both budgets. The loaded experiment sends 72 requests per second. It writes the probe's buffer after it finishes timing each group and repeats the settings in reverse order on the same node. This lets us compare budget settings while keeping the hardware and workload fixed. [Isolated run](experiments/results/gb300-decode-readiness-4082565.json) · [Loaded experiment](experiments/DYNAMO-FRONTIER.md#dynamo--engine-experiment)

**Exercise.** A request's cache becomes ready at 10 ms and the scheduler selects it at 14 ms. The first-token deadline is 150 ms and the client measures 162 ms. How much does this one wait contribute? Eliminating the entire 4 ms still leaves 158 ms if everything else stays fixed. If the two timestamps came from different engine attempts, the checker would reject the subtraction.

### Why a ready request can still wait

The decode worker has a limit on how many requests can generate tokens at once. Imagine 16 requests are already active and eight more have their cache ready. A limit of 16 leaves zero openings. A limit of 24 leaves eight openings if the other resources can fit them. In the experiment, both settings used the same two GPUs and reserved space for 32 decode requests. We changed how many the scheduler could admit at once.

```mermaid
flowchart LR
    A[16 active requests and eight with cache ready] --> B[Active limit 16]
    A --> C[Active limit 24]
    B --> D[Zero openings for new requests]
    C --> E[Up to eight openings for new requests]
```

Read the matched comparison in [Early receive and decode slots](#early-receive-and-decode-slots).

**Exercise.** There are 18 active requests, nine ready requests, and a limit of 24. What is the largest number the scheduler could admit before considering other resources? If the token budget could fit only three more requests, how many could enter this batch?

### Which wait can move Kimi's p90?

When a worker receives a request, it may wait to begin the transfer, wait for the cache to arrive, wait for a batch, and then wait for the GPU to start. A scheduler change that acts only after the completion report can save at most the wait it acts on. In archived Kimi GB300 rows, the interval leading up to that report was 114–204 ms at p90. The wait from that report to scheduling was about 0.10 ms at p90, one tick of the recording clock. A fresh Kimi trace needs the moment the transfer finishes on the worker and the first GPU launch to distinguish copy work from time spent waiting for the report. [Kimi timing evidence](experiments/KIMI-DECODE-WAIT.md)

```mermaid
flowchart LR
    A[Decode request arrives] --> B[Begin KV copy]
    B --> C[KV ready]
    C --> D[Scheduler includes request in a batch]
    D --> E[GPU begins work]
    E --> F[Engine emits first token]
```

**What Lean contributed.** The checker computes the decode-only timings and screens cross-worker records before calculating an end-to-end estimate. It removes a selected wait from each individual request and then sorts the resulting times again. With ten requests, nearest-rank p90 is the ninth time in the sorted list. If the fastest eight each save 20 ms and the last two are unaffected, the ninth time stays the same. This is how the Kimi audit can show a measured wait and still find no shift in the screened p90 when that wait disappears. [Audit and proof](DynamoVerification/DecodeWaitAudit.lean)

GPU traces also need to say which worker's clock and batch IDs they use. One worker's batch 73 can be unrelated to another worker's batch 73. The scoped checker keeps them independent and still requires members of the same batch on one worker to agree on that batch's launch timestamps. [Archived validation](experiments/results/gb300-scoped-device-timeline-validation.json)

## vLLM prefill budget

Before a model can generate an answer, it has to process the prompt. That stage is called **prefill**. The vLLM scheduler's token budget limits how much work it can schedule in one step. At load, a small budget can force long prompts to wait across several steps while new work keeps arriving.

```mermaid
flowchart LR
    I[Same arriving prompts] --> S[128-token budget]
    I --> L[512-token budget]
    S --> Q[More prompts finish after the deadline]
    L --> F[More prompts finish within all deadlines]
```

**What we found.** With the router queue disabled, the GB300 Qwen3-0.6B test went from **29 to 960** qualifying requests at 96 requests/s and from **18 to 1,200** at 120 requests/s in the high-client-concurrency repeat. At 72 requests/s both settings qualified all 720 requests. The larger setting mattered where the smaller one was already limiting the offered workload.

**What Lean contributed.** The checker takes the same scheduled offers for both arms, checks that every offer has a valid outcome, and counts the responses satisfying the time limits. The reference check confirmed the output tokens for every completion in these pairs. The GPU and client clock supply the performance difference. [96 requests/s receipts](experiments/results/gb300-engine-codesign-4081319.json) · [120 requests/s repeat](experiments/results/gb300-engine-codesign-4081183.json)

## SGLang chunk size

SGLang can divide a long prompt into chunks. Each chunk is some prompt work scheduled at once. Smaller chunks let the scheduler move between requests sooner. Larger chunks can get a waiting prompt to the end of prefill sooner. In this test the advertised budget stayed fixed while the chunk size changed.

```mermaid
flowchart LR
    P[Same set of prompts] --> A[128-token chunks]
    P --> B[512-token chunks]
    A --> X[Compare with Dynamo queue off and on]
    B --> X
    X --> R[Repeat in reverse order on another allocation]
```

**What we found.** At 72 requests/s, with the queue off, the 128-to-512-token change moved the count of exact-output requests within all latency limits from **0 to 99** in the first run and **2 to 110** in reverse, out of 720 each time. Adding the queue yielded 108 and 95. The chunk improvement held across the two orders. The added queue's effect changed direction.

**What Lean contributed.** It checked the four complete offer ledgers against the same rules in each run. The expected tokens came from SGLang, which lets us compare the change within one engine. The reversed order tests whether the observation survives changing which configuration runs first. [Original run](experiments/results/gb300-sglang-loaded-4082976.json) · [Reverse run](experiments/results/gb300-sglang-loaded-reverse-4083177.json)

We then held those 512-token chunks fixed and enabled CUDA graphs only during decode. Replaying the recorded GPU operations cut the p95 inter-token delay by **16–33 ms**. Three graph runs changed the fifth generated token for some copies of the same prompt. Lean's comparison kept the expected answer fixed and held the result at **inconclusive**, despite the timing gain. The recurring prompt gives us a small case to retest at different batch sizes. [Checked SGLang graph experiment](experiments/ENGINE-SCHEDULING.md#checked-sglang-decode-graph-result)

The first follow-up put eager and graph decode on each of two physical GPUs per node. All 2,944 outputs matched. A batch can have nine real requests and use a graph with 12 slots already recorded. That shape returned the expected token with the peer groups in the first follow-up. Restoring continuous load recovered the original result, and stepping the exact group of requests together made the token difference repeatable. [GPU swaps and diagrams](experiments/SGLANG-TOKEN-DRIFT.md#trace-the-batch-that-generated-token-five) · [Controlled replay](experiments/SGLANG-PEER-REPLAY.md)

**Why the number of slots mattered.** Imagine reusing a recorded GPU program set up for 12 requests when only nine are ready. SGLang fills the three remaining slots for that replay. We gave it a recorded program with exactly nine slots as well, then held the nine requests, their order, and their earlier tokens fixed. The 12-slot replay produced the same wrong fifth token in all **64** matched pairs. The nine-slot replay returned the expected answer in every pair. This identifies a configuration to test at serving load. The next comparison measures both exact outputs and latency with traffic flowing continuously. [Diagram, checks, and GB300 receipts](experiments/SGLANG-GRAPH-PADDING.md#adding-the-nine-slot-capture-restored-the-exact-output)

## Serving on one worker or splitting the work

One worker can process a prompt and generate the answer. A split layout dedicates a worker to each stage. The two stages can then be scaled separately, but the decode worker has to receive the prompt's saved model state, called **KV cache**. That adds a handoff and another scheduler.

```mermaid
flowchart LR
    I[Same prompt] --> A[One worker reads and generates]
    I --> P[Prefill worker reads prompt]
    P --> K[Transfer saved model state]
    K --> D[Decode worker generates]
    A --> C[Client receives tokens]
    D --> C
```

**What we found.** On the particular two-GPU Qwen test at 72 requests/s and a 512-token budget, aggregate serving qualified **720 of 720** offers. The split layout qualified **129 of 720** on latency and returned **30 completed outputs** that differed from the aggregate token reference. A separate one-request-at-a-time check still saw eight output differences among 16 requests in each split arm. The tested split setup had an output difference even at low concurrency.

**What Lean contributed.** It checked that every scheduled request appeared and that latency qualification used the same boundaries for both configurations. The recorded token comparison exposed the topology difference. The experiment tells us which layout and workload to debug. The underlying source of the token divergence remains open. [Loaded comparison](experiments/results/gb300-engine-codesign-4081679.json) · [Isolated comparison](experiments/results/gb300-handoff-isolation-4081743.json)

## First-token reporting

Time to first token answers how long the caller waits before seeing part of the answer. In a split request the trace could mark an internal prefill event as the first token. The client would still have to wait for the handoff, decode scheduling, and a response token.

```mermaid
flowchart LR
    S[Request starts] --> P[Internal prefill event]
    P --> H[Handoff and first decode step]
    H --> F[First answer token reaches client]
    P --> O[Old trace stops here]
    F --> N[Corrected trace uses the first response token]
```

**What we found.** In the loaded 512-token split test, the median gap between the client clock and Dynamo trace fell from **132.55 ms to 0.39 ms**. Both builds returned identical token IDs for all 2,880 matched outputs across the experiment. In the primary split pair the client's latency-qualified count went from 54 to 28. The reliable finding is that the corrected trace measures the intended event.

**What Lean contributed.** It checked the offered requests and terminal records. The experiment joined the frontend trace and client recording for each request and compared those clocks only on matching responses. That made it possible to check measurement agreement and serving latency as different questions. [Loaded comparison](experiments/results/gb300-loaded-ttft-pair-4082183.json)

## Inter-token reporting

Once the first response token arrives, inter-token latency describes the pauses before the following tokens. For four tokens, mean inter-token latency is the span from the first to the fourth divided by three. Starting that span at an earlier prefill event includes part of the wait for the first token.

```mermaid
flowchart LR
    P[Internal prefill event] --> F[First response token]
    F --> T[Second and third response tokens]
    T --> L[Last response token]
    F --> M[Mean ITL starts here]
```

**What we found.** At 72 requests/s, the 512-token split arm's p95 absolute error between trace and client mean ITL fell from **15.79 ms to 0.11 ms**. The primary arm's latency-qualified count was 376 versus 147 in that pair, so the supported change concerns reporting accuracy.

**What Lean contributed.** It checked the outcome ledger, including unfinished requests. The run also required matching completed request IDs and token sequences, then compared the reported interval with the client interval for each match. This checks the clock boundary with the same output on both sides. [Checked timing comparison](experiments/results/gb300-loaded-itl-pair-4082335.json)

## Split budgets and run-order effects

Split serving has two schedulers. A larger prefill budget changes how quickly completed prompt state reaches decode. A larger decode budget changes how much work decode can schedule. To isolate one effect, keep the other budget constant and run the comparison in opposite orders. Running the same baseline twice also tells us how much the result can move with time alone.

```mermaid
flowchart TD
    P[Hold one worker's budget fixed] --> F[Baseline then candidate]
    P --> R[Candidate then baseline]
    P --> A[Two runs of the same baseline]
    F --> J[Compare directions with the baseline variation]
    R --> J
    A --> J
```

- **Larger decode budget.** Holding prefill at 512, the two allocations moved **341 to 207** and **320 to 448** within SLO. The directions disagreed. [Decode-budget pair](experiments/results/gb300-split-budget-pair-4082385-4082388.json)
- **Larger prefill budget with a readiness probe.** Holding decode at 512, two orders on one node moved **197 to 254** and **142 to 323**. The probe connected all 5,760 offers to their attempts. Of 432 requests that crossed the first-token deadline in the higher-prefill arms, 407 would still have missed if their original ready-to-scheduled wait alone had disappeared. Another stage accounts for at least part of the change. [Loaded readiness check](experiments/results/gb300-loaded-decode-readiness-4082705.json)
- **Larger prefill budget with stock vLLM.** With the probe off the same budget contrast moved **217 to 458** and **348 to 345**. Adjacent runs of the same stock baseline differed by 131 qualifying requests. These controls bound what we can attribute to the budget by itself. [Probe crossover](experiments/results/gb300-prefill-probe-crossover-4082922.json)

**What Lean contributed.** It checked fixed offers, chronology, and the join between request and attempt wherever the probe supplied those events. Matching ledgers make the three results interpretable. The different directions come from the measured runs and determine whether a setting is ready for a broader test.

## Conditional prefill and decode

A split server usually sends each request to prefill first. For a short prompt, a worker that already generates tokens may be able to read the prompt itself. That avoids a transfer and an extra queue while taking some time from decode. The conditional router consults worker load before it chooses the path.

```mermaid
flowchart LR
    A[Request arrives] --> R[Dynamo chooses a path]
    R --> P[Remote prefill worker]
    P --> H[Move KV cache to decode]
    H --> D[Decode generates the answer]
    R --> L[Decode worker reads prompt locally]
    L --> D
```

**What we found.** The first GB300 allocation compared the two configurations in opposite orders. Exact outputs within the latency targets went from **395 to 720** and **320 to 685** out of 720. Both candidate arms sent all 360 short prompts locally and all 360 longer prompts to remote prefill. An independent repeat on another node reversed the full order and measured **350 to 718** and **420 to 716**. All 5,760 output sequences across the two allocations matched the same reference. In the repeat, client p95 first-token latency fell by about 34 and 29 ms, while p95 mean inter-token latency rose by about 0.4 and 1.2 ms. The trace alternated prompt lengths, so a rule based on prompt length alone might produce the same behavior. A shuffled length-balanced test against that simpler rule would distinguish the explanations. [Original allocation](experiments/results/gb300-conditional-routes-4083256.json) · [Independent repeat](experiments/results/gb300-conditional-routes-4083358.json)

**What Lean contributed.** It checked one outcome for each planned offer across all four runs and applied the same output and latency rules. The native route and handoff receipts showed where the requests actually went. Joining these two kinds of evidence connects the measured change to a real alternate path and leaves the load-versus-length question open. [Checked route, token and latency results](experiments/results/gb300-conditional-routes-4083256.json)

The follow-up uses original prompt length for the short-prompt control and keeps the same decode-load guard in both policies. The independent GPU repeat already showed one 64-token request going remote and one 256-token request going local in the same candidate arm. In 24 CPU router cases, the policies made different choices when a short prompt saw idle prefill and when a long prompt saw busy prefill. The held-out workload shuffles the same number of short and long offers and preserves their timing slots. [Holdout design and checks](experiments/CONDITIONAL-LENGTH-HOLDOUT.md)

On that shuffled workload, the two static calibration runs met the latency targets on 651 and 660 of 720 requests. In the comparisons, load-aware routing moved the timing count from **641 to 720** and **659 to 720**. Each load-aware arm also returned **15 outputs that differed from the fixed token reference**, compared with zero under the static policy. The routing receipts put every mismatch on a request handled locally by decode. The same two prompt sequences had produced the same path-specific token differences in an earlier concurrency-one test. The quality gate held the candidate before replication. [Checked shuffled holdout](experiments/results/gb300-conditional-length-abba-4083517.json) · [Per-prompt diagnosis](experiments/results/conditional-topology-output-4083517.json)

A guarded follow-up tested a smaller change. Only short prompts with spare decode capacity and a confirmed busy prefill worker could take the local path. Lean proved that this policy cannot add local routes beyond those allowed by the static policy, and the native dispatches agreed on all 64 tested cases. The GB300 run kept every long prompt remote and preserved all 4,320 output sequences. The guard moved 95 and 96 short offers to idle prefill in the paired comparisons. Qualified counts fell from 520 to 504 and from 598 to 497, and two identical static starts differed by 124 requests. This run verified the intended behavior and left the guard without a measured speedup. [Routing lab](LEARN-LEAN.md#run-the-routing-lab) · [Native replay](experiments/results/conditional-short-load-replay.json) · [GB300 result](experiments/results/gb300-conditional-short-load-abba-4085803.json)

A separate native fixture held prefill load at 64 of 512 tokens, or 12.5%, then changed its threshold from 5% to 15%. With spare decode capacity, the request switched from local decode to remote prefill. With decode above its own 25% threshold, the request stayed remote. The result held in both arm orders across eight cases, and the fixture checked which worker handled each request. This isolates a routing decision in the native runtime with controlled inputs. [Native threshold check](experiments/results/conditional-guard-threshold-native.json)

## Early receive and decode slots

Prefill reads the prompt and builds a cache that decode needs to generate the first token. In split serving, the receiving worker tells the scheduler when the cache has arrived. Decode can then add the request to a batch if it has room. Both the notice and the slot can make a request wait.

```mermaid
flowchart LR
    P[Prefill builds the cache] --> R[Decode worker receives the cache]
    R --> N[Scheduler processes the ready result]
    N --> A{Is there an active decode slot?}
    A -->|Yes| S[Add the request to a decode batch]
    A -->|No| W[Wait for a slot]
    W --> A
    S --> T[Send the first token]
```

**Early receive changes when the scheduler sees the result.** On one GB300 diagnostic, vLLM picked up a ready result about 22 ms after the worker published it. The engine normally started another batch before processing that result. Reading the ready result first brought **250–489 to 719–720** exact outputs within the latency targets per 720 offers on Qwen3-0.6B at **72 requests/s**. P95 first-token latency fell **37–49 ms** in the four comparisons. [Timing diagnostic and matched run](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#matched-early-receive-result-on-gb300)

**More slots change how many ready requests can run.** In the **96 requests/s** early-receive comparison, 20–27 of 960 offers in the candidate arms met every latency target. In a separate comparison, both arms had early receive enabled and a fixed physical runner. Raising the active limit from **16 to 24** brought **18–22 to 958–960** exact outputs within target and lowered p95 first-token latency from **1.43–1.68 s to 123–132 ms**. Each result applies to the measured workload and configuration. [Matched decode admission runs](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#matched-decode-admission-result-on-gb300)

**Holding the slot count fixed separates the effects.** With 24 active slots in both arms, early receive took the qualifying count from **159–226 to 958–960** per 960 offers. All outputs matched. One run exceeded the permitted inter-token latency change, so the campaign recorded the result as **inconclusive**. A request can meet its overall targets and still contribute to a regression in how steadily tokens arrive. [Fixed-capacity crossover](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#fixed-capacity-early-receive-crossover-on-gb300)

**Timing each token helps locate the slowdown.** The repeat recorded one client arrival for each of the eight output tokens in every request. Early receive improved goodput again, and the only comparison with slower token arrivals shifted all seven gaps. Each shift was within the variation measured with the same setting. Lean checked that every chunk belonged in the scored stream by checking its order, token count and endpoints. This narrows the next question to what happens across repeated decode steps. [Checked chunk-timing repeat](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#fixed-capacity-chunk-timing-result-on-gb300)

**What Lean contributed.** Lean checked proofs about the small model. It establishes that a ready result for an inactive attempt cannot trigger a wake and that a full active batch admits zero additional requests. The executable checker independently accounts for the reported waiting intervals and scores every scheduled offer against the fixed output reference and latency limits. The GPU runs supply the times and check whether changing one rule actually helps. [Lean model](DynamoVerification/HandoffWake.lean) · [Experiment checker](experiments/collect_early_receive.py)

## CUDA graphs and exact output

For each output token, the host submits a series of operations to the GPU. A CUDA graph records that series in advance and lets the host replay it with less submission work. The attention operation still needs to know how much prior context it may read. In this vLLM build, eager decode uses the current batch's length and graph capture uses the configured upper limit.

```mermaid
flowchart LR
    A[Same prompt and KV handoff] --> B[Eager submits GPU operations]
    A --> C[Graph replays recorded GPU operations]
    B --> D[Compare exact token IDs and latency]
    C --> D
    D --> E[Lean checks the declared timing and runtime conditions]
```

With a 4,096-token limit, each graph arm changed **30 of 240 outputs**. Setting a **272-token limit** in both arms covered every prompt and its output on this workload. Across both GB300 runs, all **2,880 outputs** matched, and p95 inter-token latency fell from roughly **28–29 ms to 3.8 ms**. Lean still withheld qualification because the protocol required observed early dispatches, and those counters were zero with graphs. The native counters showed all KV transfers completed. [Checked 272-token result](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#matched-272-token-decode-graph-result-on-gb300)

A fresh run disabled early receive in both arms and passed. P95 inter-token latency fell from about **25 ms to 3.8 ms** and every output matched. Lean checked that the gain was larger than the variation between fresh eager starts, while graph replay, goodput, and the other latency thresholds held. [Checked graph-only result](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#matched-graph-only-result-on-gb300)

To find where the time went, we turned on a GPU profiler for one eager and one graph start per allocation. Think of this as another experimental change. Recording operations takes work while the server is trying to serve the next token. Profiled eager added **18–20 ms** to the inter-token tail and changed **26 outputs** across the two starts. Every unprofiled eager and graph output still matched. The trace fails the conditions for explaining the earlier speedup. A lighter probe can collect fewer timing checkpoints and use the wait the engine already performs before reading its output. [Profiler-on and profiler-off results](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#torch-profiling-changes-the-workload-under-measurement)

For mixed lengths, imagine a batch with one 64-token request and one 512-token request. The worker can serve both with its 4,096-token limit. The 512-token request exceeds the captured graph's bound, so that particular batch runs eagerly. On GB300 this happened often enough that only **17.5%** of candidate forwards replayed the graph. Lean checked the recorded batch lengths and confirmed that every replay fit. Separately, the output check found that eager and graph decode agreed with each other under load, while both changed the same two prompts against isolated eager. Those checks tell us to study batching before treating the short-only gain as a mixed-workload gain. [Checked mixed-context result](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#matched-mixed-context-result-on-gb300)

We then let short and long requests take turns in separate batches. Graph replay covered more than half of scheduled tokens, and the candidate matched every reference output. The first token arrived sooner, while the later gaps between tokens grew. Lean separately checked the grouping rule and the timing rules. That distinction lets us retain evidence about the scheduler behavior even though the strict alternation policy missed the performance gate. [Matched length-batching experiment](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#matched-vllm-length-batching-result-on-gb300)

```mermaid
flowchart TD
  A[Short group's turn] --> B{Which group is ready?}
  B -->|Only long| C[Let the long group take the turn]
  B -->|Short or both| D[Keep the short group's turn]
  B -->|Neither| F[Wait for work]
  C --> E[Check exact output and latency independently]
  D --> E
```

Giving the only ready group a turn removed empty attempts. In the shuffled test, it also meant more small batches, so the same number of tokens needed more GPU forwards. Goodput went down again. Lean checked that each observed step followed the grouping rule and fit the active-slot limit. GPU measurements counted how many correct responses met their latency limits. A rule can pass its correctness check and still make serving slower. [Checked shuffled-arrival result](experiments/CONDITIONAL-LENGTH-HOLDOUT.md#matched-shuffled-arrival-holdout-on-gb300)

## KV-transfer planning

A worker can sometimes borrow cached prompt state instead of calculating it again. Dynamo builds a short list of places to fetch it from. If two eligible sources already cover more of the missing prompt than a third, the third can sometimes be skipped. Ties matter because the later source might win the deterministic tie-break.

```mermaid
flowchart LR
    K[Recorded cache locations] --> C[Compare eligible sources]
    C --> S[Keep useful candidates and preserve ties]
    S --> W[Choose a source and return a fetch hint]
    W --> B[Measure the full request path as well as the chooser]
```

**What we found.** The targeted list-building operation took **10.07% less CPU time** at 256 continuations. The real Dynamo HTTP route with six CPU workers measured **0.48% less frontend CPU time per request**, inside the range seen with two identical builds. Both versions delivered **500 within-SLO requests/s** at that offered rate. The fixture supplied synthetic cache locations and did not move GPU cache bytes. [Constructor timing](experiments/results/kv-transfer-continuation-guard-cpu.json) · [HTTP comparison and A/A control](experiments/LIVE-SERVING.md#kv-continuation-patch-through-the-http-request-path)

**What Lean contributed.** The component checker checks the selected worker and the returned prefix against an independent model under its stated input restrictions. The HTTP test uses Lean to check the completion ledgers. The native guard test separately establishes that the prune and tie case occurred. Fetch hints in the timed HTTP run establish the path was available. A dedicated guard counter would establish how often it actually fired. [Transfer choice model](DynamoVerification/TransferChoice.lean) · [Native guard diagnostic](experiments/results/kv-continuation-guard.json)

## Slot tracker

Dynamo can estimate how much new work each worker would take by comparing the incoming prompt with prompts already active there. The slot tracker reads a tree of shared prefixes and also changes that tree when work arrives or leaves. A faster tree lookup can make updates more expensive.

```mermaid
flowchart LR
    P[Incoming prompt] --> R[Read current prefix overlap]
    R --> S[Estimate added work for each worker]
    A[Add or remove active requests] --> T[Update the same tree]
    S --> D[Read cost and write cost both affect serving]
    T --> D
```

**What we found.** In 11 paired CPU replays, the p99 lookup cost fell **26%**, while p99 cost to add a request rose **12%**. The CPU HTTP Mocker pilot showed **0.7% lower throughput** for the tested change, and the pilot had no direct count of the changed branch. A follow-on design copies a small snapshot under the read lock and does the rest after releasing it. Its native tests passed. Its concurrent performance still needs measurement.

**What Lean contributed.** It proved that the snapshot model preserves the overlap depths seen along the same observed tree path. A native comparison checked the projected rows. The proof allows us to consider a different lock boundary while preserving the modeled answer. The concurrent run will test how that changes reader and writer latency together. [Proof](DynamoVerification/ProjectionFusion.lean) · [CPU replay](experiments/results/slot-tracker-active-sequences.json) · [Follow-on design](experiments/PROJECTION-CAMPAIGN.md)

## KV handoff and peer reuse

There are two different reasons to move KV cache. In a prefill-to-decode handoff, the state has just been made for the request that is still running. In peer reuse, an earlier request left useful state on another worker, and a later request borrows it.

```mermaid
flowchart TD
    P[Current request's prefill] --> N[NIXL transfers fresh cache state to decode]
    O[Earlier request left cached state] --> K[KVCR fetches matching blocks for a later request]
    N --> D[Worker can use external prompt state]
    K --> D
```

**What we found.** The NIXL smoke recorded two transfers and **768 externally supplied prompt tokens**. The decode worker recorded zero locally computed prompt tokens. In the separate KVCR smoke, each distinct native build fetched **28 blocks** and reused **1,792 prompt tokens**. These are live checks that the mechanisms ran. A speed claim would need a matched workload that changes whether those transfers occur.

**What Lean contributed.** The qualification numbers come from native request, worker-role and counter checks. Lean's request and attempt rules are used in the comparative runs that build on these paths. The smoke answers whether real data moved, which is a prerequisite for testing how much time or recomputation it saves. [NIXL receipt](experiments/results/gb300-nixl-smoke-4081466.json) · [KVCR receipt](experiments/results/gb300-kvcr-smoke-4081304.json)

KVCR also has its own recovery tests. Think of the journal as a list of cache changes and the Guard as the standby that copies that list. It checks the list every millisecond while a worker owns the pool. We measured what happens when the writer rings a Linux notification counter after adding a record. Lean generated a schedule in which a writer decides it can skip the signal just as the Guard finishes its last check. The real journal replay showed that the new record had arrived while the Guard's notification probe still saw nothing. The matched CPU experiment measures how much sooner the Guard can copy that record with a signal. [Sequence diagram and results](experiments/KVCR-CAMPAIGN.md#waking-the-recovery-guard)

An SSD optimization helps serving only when the engine requests the faster read. KVCR can read one layer from disk while leaving the rest there. In the replay, SGLang saw that the page was absent from host memory and skipped it. When the harness forced confirmation, SGLang asked KVCR to fetch both layers into DRAM. Lean checked the cache tier, requested layers, transferred byte counts, and claim release. The separate NVMe benchmark measures how fast KVCR can complete a sparse read when a caller actually asks for one. [Diagram and matched results](experiments/KVCR-CAMPAIGN.md#can-the-sglang-linker-reach-the-sparse-ssd-path)

In a separate KVCR experiment, a transfer thread already busy with one request can sleep for 1 ms before noticing a second request. The candidate lets a new request wake that thread early and keeps the timeout for transfers that finish silently. Lean describes each possible ordering in a short list of events. The harness drives the same ordering through KVCR's real loop and sends the observed result back to Lean. A separate native benchmark times actual transfers and checks each destination's bytes. [Sequence diagram and experiment](experiments/KVCR-CAMPAIGN.md#waking-the-kvcr-transfer-thread)

## How do we know KVCR had to evict?

While a model reads a prompt, it computes attention state that it can reuse the next time it sees that prefix. KV Cache Runner can keep a copy in host memory. We call this part of the cache G2. Think of it as a shelf with 32 slots. To add a block to a full shelf, the allocator must find a slot it can safely reuse. If something is still reading from a slot, KVCR has to protect it.

```mermaid
flowchart LR
    P[New prompt creates cache blocks] --> S{G2 has a free slot}
    S -->|Yes| A[Store in the free slot]
    S -->|No| V[Find a victim and check for active claims]
    V --> E[Retire the victim and store the new block]
    A --> L[Record the admitted key]
    E --> L
```

Imagine a shelf with two slots holding keys `A` and `B`. The trace records that KVCR retires `A`, then stores `C`. Lean can replay this from the observed starting keys and expect `B` and `C` at the end. A trace that tries to retire `Z` fails because `Z` was absent. This is stronger than checking that occupancy stayed at two. A full shelf can also stay untouched throughout the test.

On Rubin, Lean replayed the native key records and reconciled them with snapshots of the worker's occupancy. With spare capacity, 144 admissions caused zero evictions. With 32 slots and sustained pressure, 162 admissions caused 162 removals. Now the timed comparison can exercise the allocation path with the expensive history logging off. A separate checker verifies that every offered request completed and applies the same time limits to both builds. It takes the timing values from the benchmark, and the collector compares the streamed token IDs. [Calibration receipt](experiments/results/kvcr-engine-calibration-269310.json) · [Lean replay](DynamoVerification/KvcrG2Allocation.lean) · [Live timing comparison](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

**Try it.** Start with `A` and `B` in two slots. You see “add `C`” and then “remove `A`”. The final occupancy looks fine. At which event should the checker reject the trace?

<details>
<summary>Answer</summary>

The add temporarily requires three slots, so it fails at the first event. The checker follows every event in order. The final occupancy is a separate check.

</details>

## Can the GPU start before the whole cache page arrives?

Think of KVCR's disk tier as keeping an earlier request's attention data for each layer of the model. A whole-page read waits for every layer to reach host memory before it begins the first copy to the GPU. Reading each layer separately gives the first layer a head start and creates a lot of small operations. The two-read experiment sends layer zero on its own and batches layers 1–15. Both reads can be in flight while the host waits for completion. [Transfer diagram and matched Rubin runs](experiments/KVCR-CAMPAIGN.md#an-early-first-layer-and-a-batched-tail)

**What Lean contributed.** A pinned host buffer is temporary storage the GPU can read directly. If KVCR writes a new layer into that buffer while the GPU is still copying the previous layer, the GPU can get the wrong bytes. Lean checks that disk completion was observed before the GPU copy was issued, and that CUDA completion was observed before the staging slot was released. For the two-read plan it also checks that the two operations use separate buffer spans and that the tail was posted before the first completion was observed. The native benchmark supplies the times and checks the finished GPU bytes. [Lean checker](DynamoVerification/KvcrStagedGpu.lean) · [Native result](experiments/results/kvcr-rubin-g3-batched-271291.json)

**What the engine can use.** An eager forward can wait for each layer as it reaches it. A full CUDA graph can jump straight to GPU reads without passing through those Python wait points. On Rubin, we made the final layer arrive first and replayed a small captured graph through SGLang's wait method. It read two old buffers before they were replaced. The fix waits for every independent layer before starting the graph, while the eager read can still use layer zero as soon as it arrives. [SGLang experiment and Lean proof](experiments/KVCR-CAMPAIGN.md#sglang-must-wait-for-every-layer-before-full-graph-replay)

**Try it.** A layer arrives from disk at 2 ms and its GPU copy completes at 4 ms. The staging slot is given to another read at 3 ms. The next read finishes at 5 ms. Why should the checker reject the trace?

<details>
<summary>Answer</summary>

A native read can start writing before its completion is reported. From 3 to 4 ms, the new read and the old GPU copy may access the same slot. The safe condition is to wait for the GPU copy to complete before issuing work that can overwrite the slot.

</details>

## When is KVCR reuse worth a read?

A returning request can reuse the attention state for the part of its prompt it shares with an earlier request. If the GPU has already cleared that state, the engine can compute it again or fetch the retained blocks from KVCR. In this Rubin test, 64 prompt tokens correspond to one 7 MiB block. A 768-token prefix needs 12 blocks, or 84 MiB, when fetched in full. The saved GPU work has to cover moving those bytes and waiting for the engine to schedule their use.

```mermaid
flowchart LR
    A[Returning request with a matching prefix] --> B[Compute the prefix on GPU]
    A --> C[Copy KVCR blocks into primary host staging]
    C --> D[Schedule staged blocks for use on GPU]
    B --> E[Generate the first token]
    D --> E
```

At 32 requests per second, recomputing the two shorter prefix lengths cut total KVCR reads in half and reduced their first-token p90 by roughly 7–15 ms. The full workload’s completion p90 increased by 4.60–4.91 ms. The change in on-time requests per GPU-second was within the variation between two stock runs. [Matched Rubin result](experiments/results/kvcr-loaded-restore-269994.json)

A separate Dynamo/vLLM run proved that the same returning prefix was on disk in both arms. With an isolated Qwen3-0.6B request, recomputing delivered the first token in about 22 ms at the median, compared with about 32 ms for a 256-token disk restore and 47 ms for a 768-token disk restore. Lean checked that the restored bytes matched the expected prefix size and that both paths returned identical token IDs. A loaded run can now test whether the extra GPU work limits how many requests finish on time. [Disk restore experiment](experiments/KVCR-CAMPAIGN.md#does-vllm-save-time-by-restoring-a-disk-resident-prefix)

At 96 requests per second, one stock round counted 16,567 successful transfers into staging. A single intended restore can use several blocks, and a completed transfer can still leave the engine unable to use that block in time. KVCR counted 60,988 physical blocks read while the engine credited only 4,096 reused tokens, equivalent to 64 blocks for this model. One request timed out, so the round cannot support a matched speed claim. Those counters describe the whole round. To identify which keys were repeatedly copied, a trace needs to follow a key from promotion through actual use by a request. [High-load diagnostic](experiments/results/kvcr-loaded-response-diagnostic-269996.json)

Increasing staging from 128 MiB to 448 MiB reduced failed allocations from 178 to 2 and from 206 to 0 in the two run orders. The engine reused far more tokens in both comparisons. All 720 offers returned, but one output changed even between two identical stock runs. The result establishes that the larger buffer helped the cache serve reuse under pressure. The strict comparison still needs matching outputs before it can claim a serving gain. [Capacity crossover diagnostic](experiments/results/kvcr-loaded-response-diagnostic-270114.json)

The follow-up trace gives every block copy a request and key. In one stock round, two long requests copied their 16-block prefixes hundreds of times before recomputing the full prompts. Across all four 128 MiB rounds, 59–82% of copies repeated a key for the same request. Both 448 MiB rounds eliminated repeat copies. Lean joined each completion to the correct submitted job and counted each later copy of the same key. The client also kept the actual output tokens, which exposed one second-token difference alongside changes in both cache use and batch size. [Checked promotion and token trace](experiments/results/kvcr-loaded-promotion-trace-270223.json)

The next experiment keeps the smaller buffer and gives each request two successful reservations per cache key. An allocation can fail because someone else is using the buffer. That failure leaves both successful reservations available. If the request later uses both and misses again, the engine follows its ordinary miss path and can recompute. The Lean model checks this rule for each request and key independently. [Retry experiment and Lean proof](experiments/KVCR-CAMPAIGN.md#can-128-mib-avoid-the-repeated-copy-loop)

The output replay illustrates why a test checks what the GPU actually did. Two requests can arrive together while their cache loads finish in different batches. The replay matched 14 of 16 controls. One prompt kept the same output in every round. The other changed its second token in two warm rounds whose GPU batches split prefill and decode. Lean reports those two cells as unmatched, so the replay leaves the cause of that change open. [Replay and observed token IDs](experiments/KVCR-CAMPAIGN.md#which-condition-moves-the-second-token)

**What Lean contributed.** For the isolated test, Lean checked that the short-prefix requests switched from restoring to recomputing, that the longer prefixes still restored the expected number of blocks, and that the output tokens matched. Under load, Lean scored each offer using its scheduled start time and the same latency limits. The collector checked exact output digests and the engine's token and byte counters separately. [Isolated Lean checker](DynamoVerification/KvcrReturningTurn.lean) · [Loaded collector](experiments/collect_kvcr_loaded_restore.py)

**Try it.** A 768-token request fetches all 12 blocks, loses them from staging, and fetches them again before the engine uses them. How much data moved, and how many prompt tokens can the engine credit for this request?

<details>
<summary>Answer</summary>

The two copies move 24 blocks, or 168 MiB. The request can credit 768 prompt tokens once. Counting each copy as a new reused token would double the apparent reuse.

</details>

## One-turn session routing

When a conversation returns to the same worker, that worker may still have its prompt cache. A busy worker can make the request wait long enough that a peer would reach the first token sooner. Keep the conversation’s home worker recorded throughout the request. If an exception qualifies, send this turn to the peer and return the following turn to the home worker.

```mermaid
flowchart LR
    A[Returning turn] --> B{Fresh observations for both workers?}
    B -->|No| H[Send to the home worker]
    B -->|Yes| C{Slowest peer estimate plus margin beats fastest home estimate?}
    C -->|No| H
    C -->|Yes| P[Send one turn to the peer and retain the home binding]
    P --> N[Next ordinary turn goes home]
```

The replay uses a home estimate of 15–18 ms, a peer estimate of 8–12 ms and a 2 ms margin. The slowest peer estimate plus the margin is 14 ms, which beats the fastest home estimate of 15 ms. For the exercise, change the peer’s upper estimate to 13 ms. The total reaches 15 ms, so the decision keeps the home worker. A missing observation, a stale worker generation or an explicit placement request also keeps the home worker in the tested route.

**What Lean contributed.** Lean checks the route using the recorded inputs independently of the Rust implementation. It accepted all 11 turns in the native replay. One turn moved, the binding stayed home, and a forced unauthorized dispatch stopped before the client received output. The replay uses fixed test measurements and output tokens. Real GB300 runs separately exposed missing KV residency information and native token differences, so a serving gain still needs a matched GPU comparison. [Decision and proof](DynamoVerification/SessionRouting.lean) · [Native replay](experiments/results/deepseek-v41-one-turn-affinity-guard.json)

### How can the same cache contents be stale evidence?

Suppose the router sees two cached blocks on a worker. The worker evicts them and later caches the same prompt again. The count and the prompt hash are back where they started. An older routing decision could still rely on the original cache lifetime. The device index now records a version change as it applies the eviction. The router reads the version on both sides of its lookup and declines if an affected eviction is in progress or the versions disagree.

```mermaid
flowchart LR
    A["Read two cached blocks at version 0"] --> B["Evict blocks and advance version"]
    B --> C["The same blocks return at version 1"]
    C --> D["Reject the old observation"]
```

**What Lean contributed.** The model proves that an open mutation marker prevents an observation, that finishing one of two overlapping mutations still prevents observation, and that a completed mutation invalidates the earlier version. The independent checker then uses native CPU logs to compare hashes and versions in two real indexers. It checked ten instances where an old observation was rejected after the same prefix returned. A live serving trial still needs to check event delivery and measure how much of the request's time can be saved. [Lean clock model](DynamoVerification/PrimaryResidency.lean) · [Checked native receipt](experiments/results/deepseek-v41-primary-residency-fence.json)

**Try it.** Save the `receipt` object from the native result and run `dyno-lean check-primary-route-residency` on it. In the second indexer, change the third value in `localRankVersions` from 2 to 1. The hashes still agree, but the checker rejects the receipt. Explain which cache change the unchanged version missed.

The next fixture joined that check to the normal serving route. Both arms saw one active booking at home and none at the peer. Stock affinity still picked home. The candidate used its test costs to make one exception and kept the home binding. An explicit pin stayed home, as did the next turn after the load cleared. When the fixture evicted the peer's cache after the router had booked it, the router stopped before the send and released the booking. Lean recomputed the cost decision from the observations and verified the observed dispatch and binding for each case. [Checked serving-route fixture](experiments/results/deepseek-v41-live-retained-affinity.json)

### How do we decide which measured costs the router can use?

We first pin probes to both workers under the same prompt and cache conditions. Suppose the home worker's first-token times fall between 15 and 18 ms, and the peer's fall between 8 and 12 ms. Measure new prompts under the same observed load as a check on those intervals. If the peer takes 14 ms on a held-out prompt, the original upper bound failed. Lean withholds the profile and the frontend keeps using stock affinity. The calibration code passed this exercise with synthetic data. It still needs the matching GPU samples. [Calibration model](DynamoVerification/RouteCalibration.lean) · [Rehearsal result](experiments/results/deepseek-v41-affinity-calibration-readiness.json)

### What happened when a real frontend received the turn?

We ran Dynamo's HTTP frontend with two CPU Mocker workers. Four scripted requests occupied the conversation's home worker. The peer was idle, and neither worker could reuse the returning prompt. With stock affinity, the turn waited behind that queue. With a test profile enabled, the returning turn went to the peer and the following turn went home. Median time to first token fell from **4.652 seconds to 22.7 milliseconds** over four comparisons in opposite orders. The largest difference between two stock repeats was **15.1 milliseconds**. Mocker generated the same eight prescribed tokens in every arm. The deliberately slow queue makes this a test of the routing mechanism. The DeepSeek GPU result still depends on measured cache and queue costs and natural outputs. [HTTP runner](experiments/ops/deepseek-v41-routing/check_affinity_http.py) · [Checked receipt](experiments/results/deepseek-v41-affinity-http-cpu.json)

**What Lean contributed.** The checker inspected the wheel identifiers, observed queue pressure, worker assignments, cache counts, and output IDs. It then recomputed all four latency differences and checked that each exceeded the largest difference between stock repeats. Try changing the candidate's `followingWorker` to its `returnWorker` in a copy of the inner `receipt`. `dyno-lean check-affinity-http-crossover` rejects it because the later turn failed to return home.

### What if a queue changes before the turn is sent?

A worker can finish its last queued request between the router's decision and the send. Another conversation can also take the slot on the peer. In the native test, the first version kept the peer in both cases even though the cache contents stayed the same. The updated router checks the home load again and checks that the returning turn has the only booking on the peer. In two independent starts per build, the original sent four turns on stale information. The candidate sent zero, released its bookings and kept each session's original home. Lean checked both queue transitions and the stable routing controls against the native receipts. This initial check ended the affected request before any tokens reached the client. [Native comparison and checker verdict](experiments/results/deepseek-v41-affinity-dispatch-load.json)

The follow-up keeps the user's turn alive. Dynamo frees the obsolete peer booking, asks the scheduler for a new booking at the session's home worker, and makes one send. It keeps the same request ID and checks that the session still belongs to that home. The earlier test rejected the two changed-queue cases before sending. The follow-up completed both, plus a cache-eviction case, on home across two fresh processes. Two cancelled requests sent nothing. Lean checked that each successful turn produced its two expected tokens and that every case released its bookings. [Recovery receipt](experiments/results/deepseek-v41-affinity-home-recovery.json)

The endpoint's request tracker writes the worker once. The first recovery build filled that field before it knew whether the peer would serve, so the report showed the peer even when the user's tokens came from home. Dynamo now records worker and cache attribution after choosing the final route. Lean matched the reported worker and rank to every actual send and checked that cancelled turns had no reported worker. [Tracker comparison](experiments/results/deepseek-v41-affinity-home-tracker.json)

```mermaid
flowchart LR
    P[Book the peer while keeping the home binding] --> Q{Queue and cache observations still current?}
    Q -->|Yes| S[Record the peer and send once]
    Q -->|No| R[Release the peer booking]
    R --> C{Client still waiting?}
    C -->|No| X[End before sending]
    C -->|Yes| H[Admit at the original ranked home]
    H --> V{Home booking and session still current?}
    V -->|Yes| D[Record home and send once]
    V -->|No| X
```

**Try it.** Copy the inner `receipt` from the tracker comparison. In a recovered case, change `tracked` from `[1, 0]` to `[2, 0]` and keep `sent` as `[[1, 0]]`. Run `dyno-lean check-affinity-home-tracking` on the copy. The checker rejects the same mismatch that the old serving path produced.

### Can the queue change while the network sets up the response?

Dynamo does several things after selecting a worker. It creates a place for the worker's response to arrive, ties that response to the worker, and then sends the request. Setting up the response can yield to other work. We exercised the actual router and TCP response path and drained home in that interval. In both fresh starts, the request went to the peer using the original booking, even though home had become idle. The two workers still had the same cached prefix. This is a routing regression reproduced with scripted worker responses. Its frequency and latency impact in live serving remain open. [Native receipt](experiments/results/deepseek-v41-affinity-transport-boundary.json)

```mermaid
sequenceDiagram
    participant R as Dynamo router
    participant T as Response transport
    participant P as Peer worker
    R->>R: Book peer and confirm home is busy
    R->>T: Associate the response stream with peer
    Note over R,T: Home finishes its last request
    T->>P: Send using the existing peer booking
```

**What Lean contributed.** It checked that the queue changed at the intended boundary, that there was one send with the original request ID, and that the following turn and session binding both pointed home. It also rejected altered receipts with a duplicate send, incorrect rank, changed output, or a booking left behind. To try this, change `sendCount` on the late-drain case in both runs of a copy of the receipt and run `dyno-lean check-affinity-transport-boundary`.

The fix checks again after the transport prepares the request. If the home worker is now idle, the transport returns the original turn before it starts a send. Dynamo releases the peer booking and admits the turn at home. Both matching test runs then sent the late-drain turn once to home. When the client cancelled, there was no send. When the send had already started and its outcome was uncertain, Dynamo returned the error without sending again to home. [Patched fixture receipt](experiments/results/deepseek-v41-affinity-transport-fence.json)

The HTTP test repeated with the new wheels and stable queues. Median first-token time stayed at **about 4.65 seconds with hard affinity and 23.3 milliseconds with the override** in the CPU Mocker setup. All four paired improvements cleared the **19.2 ms** largest difference between stock repeats. This checks that the new guard still allows the intended move when the peer remains idle until the returning turn books it. [Checked HTTP rerun](experiments/results/deepseek-v41-affinity-http-fenced-cpu.json)

### Which booking owns the turn while it waits?

A request keeps the same ID when it moves. The scheduler gives each booking its own attempt number so it can tell the old reservation from the new one. In the replay, the peer had attempt 4. After home became idle, the router gave up attempt 4 and acquired attempt 5 at home. Two fixture requests held the transport busy long enough for the returning turn to enter the native TCP queue.

```mermaid
flowchart LR
    P[Peer booking 4] --> R[Release peer booking 4]
    R --> H[Create home booking 5]
    H --> Q[Queue the same request with booking 5 active]
    Q --> W[Home rank 0 receives the request with parent 5]
    W --> F[Send the response and release booking 5]
```

**What Lean contributed.** It joined the scheduler's live booking, the queued request, and the attempt ID that arrived at the worker. A test changed just the received attempt ID from 5 to 4. The same home worker still returned the same two tokens, but Lean rejected the mismatched owner. This test adds an ownership check to the CPU transport replay. [Native receipts](experiments/results/deepseek-v41-affinity-booking-ancestry.json)

### What if the peer clears its cache before the send?

The router keeps an index of the prefix blocks a worker has reported. A worker can clear its own cache while that index still shows the old blocks. We used two CPU vLLM processes and cleared the peer just before the router sent the request. The queue stayed the same in both arms.

```mermaid
flowchart LR
    R[Peer already has a booking] --> C[Peer clears its cache]
    C -->|Router receives the clear| H[Release peer booking and send once to warm home]
    C -->|Clear is withheld| P[Send to peer using the old index]
    H --> L[Home issues 1 prompt token]
    P --> F[Peer issues all 33 prompt tokens]
```

**What Lean contributed.** It checked that the clear belonged to the peer, the delivered event changed the peer's index version, and the original request reached the correct engine once. Both arms produced identical output tokens. The engine's reuse count exposed the extra work in the withheld arm. The test bridge controls delivery timing. A live GPU run still has to measure how often events lag and what that does to latency. [Paired cache-clear receipt](experiments/results/deepseek-v41-affinity-engine-cache-clear.json)

## TensorRT-LLM and Vera Rubin

To compare optimizations safely on another engine, first make sure the right runtime serves the model, then record a reference for that engine's own outputs. A deterministic response can be compared by token ID. Practical benchmarks with variable output use their own quality rules.

```mermaid
flowchart LR
    I[Pin model, runtime and hardware] --> S[Serve a real request]
    S --> R[Repeat reference prompts and check outputs]
    R --> M[Design a matched original and candidate benchmark]
```

- **TensorRT-LLM on GB300.** The smoke returned eight Qwen3-0.6B tokens through separate workers. The follow-up captured 48 prompt cases twice and got identical token ID sequences for each prompt across the two passes. The checks created a token reference for the loaded experiment. [Split-serving smoke](experiments/results/gb300-trtllm-smoke-4083071.json) · [Native token reference](experiments/results/gb300-trtllm-reference-4083234.json)

  The loaded overlap test used those references for four runs of 720 requests. Native iteration counters confirmed the desired scheduler mode in all four arms. Exact outputs within the latency targets went from **720 to 720** in the first off/on pair and from **703 to 693** in the repeat pair. Eight outputs differed from the reference in the repeat with overlap off, and 16 differed with overlap on. Matched p95 first-token latency rose by 25.6 ms and 33.4 ms with overlap. Lean checked the offered workload and timing counts, and the exact token comparison held the candidate. Output drift in the baseline means this run alone cannot explain what caused the token differences. [Checked overlap test](experiments/results/gb300-trtllm-prefill-overlap-4083469.json)
- **DeepSeek V4.1 Flash on Vera Rubin.** The Hecate smoke served two natural responses with 25 and 64 output tokens on four GPUs at a 32,768-token context limit. On Rhea, the pinned build served a **983,040-token request** and then completed a separate wave of **16 overlapping requests** on four GPUs. The native collector checked the logged context limit, token counts, and overlap using the request timestamps. These qualifications tell us which matched workloads are ready to measure. [Hecate receipt](experiments/results/vera-rubin-deepseek-smoke-1500611.json) · [Rhea receipt](experiments/results/vera-rubin-long-context-253158.json)

### Can GLM read its KV cache from two GPUs at once?

The KV cache stores attention state that the model can reuse instead of recomputing it. When pieces of that state live on two peer GPUs, the pool asks NIXL to copy them into a local buffer. If the peers write to separate areas, the pool can start both reads before waiting. A lease reserves that buffer until each submitted read finishes.

```text
Serial   submit A → wait for A → submit B → wait for B → release buffer
Overlap  submit A → submit B → wait for both            → release buffer
Fault    submit A → B setup fails → wait for A          → release and report failure
```

The third line is the correctness test. On two Vera Rubin GPUs the original code released the buffer while read A was still active, so that read could still write after the pool considered the buffer free. The candidate waited. Lean checked the event order and the hardware test compared the copied bytes. An isolated measurement on the same kind of GPU found that two 1 or 4 MiB reads could finish about **48–49% sooner** at the stock 200 µs polling interval. At 16 MiB, the saving was about **1%**. [Native lease test](experiments/results/glm-nixl-native-drain-1523244.json) · [Transport timing](experiments/results/glm-nixl-native-peer-overlap-1523309.json)

The adapter itself has to sort requests by peer and turn each group into a transfer. Rhea job `262859` includes that work in the timer, then checks that both arms copied the same bytes. Even a fast result here would still need a GLM serving trace to tell us how often real requests have multiple peers and how much of their first-token delay comes from those reads. [Adapter experiment](experiments/PRIORITY-MODELS.md#transfer-failure-before-a-read-lease-is-released)

### When does an earlier GLM cache read help the GPU?

The first GPU work for an offer can start only after its inputs are ready, the scheduler releases the batch, and any required earlier GPU work lets it proceed. Think of the start as the latest of these times. If the scheduler already releases the batch after the cache arrives, moving the cache earlier leaves the modeled GPU start where it was.

```mermaid
flowchart LR
    A[Cache ready on the last rank] --> D[Latest required time determines readiness]
    B[Batch released by scheduler] --> D
    C[Earlier work on the same stream completes] --> D
    D --> E[First correlated GPU kernel can start]
```

Lean checks timestamps and byte counts for each peer read, counts overlapping transfer intervals once, and calculates how much the latest required time could move. In the rehearsal, KV originally became ready at **35 ms** and the simulated change moved it to **27 ms**. With a fixed scheduler release at **20 ms**, the modeled start moved **8 ms**. With a release at **38 ms**, it moved **0 ms**. The actual archive supplied all **92,272** measured first-token timings, while the transfer, scheduler, and GPU events were simulated for one offer at the p90 boundary. That one changed offer moved p90 by **0.143 ms** in the first case. A matched GB300 run is needed to measure the effect on serving. [Checked rehearsal](experiments/results/glm-c640-prefill-attribution-qualification.json) · [Lean replay](DynamoVerification/ServingTraceTail.lean)

A CUDA graph can submit several kernels together. In a fixture, the setup kernel started **15 ns earlier** while the kernel that reads KV started at exactly the same time. The checker now separates those two observations. The archived workload also shows why a short profile has a limited role. A 15-second capture on each worker can intersect at most **667** offers that could count toward the tested p90 cutoff, which needs **916** offers to move to or below it. Short traces help identify the dependency. The benchmark comparison needs wider evidence. [Graph and coverage checks](experiments/results/glm-c640-prefill-attribution-qualification.json)

The same idea was tested with real CUDA work on one Rubin tray. Two peer GPUs each sent 1 GiB of KV data. The GPU operation that sampled both destination buffers finished **37.0–48.2 ms earlier** when the two reads overlapped and its stream was quiet. When earlier work occupied that stream, the GPU operation finished at nearly the same point in both runs. Lean checked when the full GPU operation entered the queue and when the earlier work ended. The queued read timings varied enough that the experiment could only confirm the quiet-stream gain against its serial repeats. A serving trace would show how often real requests have that quiet-stream opportunity. [Matched Rubin experiment](experiments/results/glm-nixl-native-consumer-275131.json)

### Why check the Kimi warmup on two Rubin runs?

A decode rank is one of the engine's destinations for generating the next token. The rank logs a peer registration the first time it establishes that connection to prefill. If a rank registers late, the log helps locate which part of warmup to investigate. To measure idle GPU time, we also need to see when work was offered to the rank and when that rank first issued work on the GPU.

```mermaid
flowchart LR
    P[Prefill produces the cache] --> R[Decode logs its first peer registration]
    R --> I[Decode issues work on the GPU]
    I --> T[The request streams its first token]
```

The Hecate run with transfer errors logged registrations for eight ranks promptly and the other eight 12 minutes 38 seconds after the first. The clean Rhea run logged all 16 within 26 seconds. Lean checked that every expected rank appeared exactly once and calculated the spreads from the saved observations. The clean-run result makes it cheaper to test the placement idea. First confirm a skew in actual decode assignments or GPU issue on a healthy run before launching a full benchmark. [Checked logs](experiments/results/kimi-k31-rubin-peer-registration.json)

### Why does SCALA care which CPU socket holds its memory?

SCALA keeps some model state in host memory and moves it to the GPU when needed. On a Rubin tray, two GPUs are closer to each Grace CPU socket. If all four read from the other socket, those transfers compete for the path between sockets.

```mermaid
flowchart LR
    M[Host memory on socket A] --> A[Local GPU pair]
    M --> L[Shared path between sockets]
    L --> B[GPU pair on socket B]
```

One GPU copying from the opposite socket measured **39.2 GB/s**. Four simultaneous copies from opposite sockets totaled about **67.1 GB/s**, or about **16.8 GB/s per GPU**. Four simultaneous copies from local memory totaled **1.39–1.42 TB/s**. Lean checked the repeated rates after the collector confirmed the placement of every buffer. At the observed **16.8 GB/s**, transferring the **5.48 GB** reported by a sampled rank in a separate Kimi run would take about **326 ms**, close to the **329 ms** estimated per step with forced opposite placement. The comparison explains why checking actual page placement matters before attributing a throughput loss to the engine. [Matched copy benchmark](experiments/results/scala-rubin-copy-273915.json) · [Separate Kimi measurement](experiments/results/scala-rhea-numa-272606.json)

## Related system checks

These experiments show the same pattern beyond an engine scheduler. State a rule, capture the events that could violate it, then measure whichever cost the rule makes possible to change.

```mermaid
flowchart LR
    R[Choose a system rule] --> E[Record the relevant events]
    E --> C[Check the rule, ownership or bound]
    C --> M[Measure the cost after the behavior is known]
```

| System | What to picture | What the check established |
| --- | --- | --- |
| SCALA | Several copies share a link with a fixed total byte rate. | The Lean certificate checks a lower bound of **81.252 ms** to move about 28 GB across a 345 GB/s link. One archived client estimate was 84.100 ms. The bound depends on the bytes assigned to that link and its capacity. |
| Atrium | A directory says who owns the main copy of each cache object as it moves. | A deterministic simulator replay recorded 3,147 main-copy handoffs and 2,735 snapshot hits over 3,031 requests. Those scenario counts describe the tested model, and motivate measuring real memory and latency next. |
| Dynamo Sandbox | A tool computes a verdict, saves it, and the reply is lost. | In the CPU fixture, a durable receipt let the retry recover the same verdict with **one verifier start**. Response-only retry started it twice. Lean generated and checked 24 operations against the local SQLite prototype, including same-run recovery and rejection of changed inputs. |
| ARX | Two tool-placement setups should produce the same observable answers. | Archived Firecracker runs had zero failed sessions and two differing matched outcomes at each of three concurrency levels. Checking the outcome prevents a timing comparison from hiding behavior changes. |
| KVCR routing | A returning request prefers the worker holding its relevant cache blocks. | Four CPU replay tests passed, including a repeat routed to the owner of two matching blocks and a draining owner becoming ineligible. This gives a testable ownership rule before measuring real transfers. |

SCALA uses Lean to check a physical lower bound from declared inputs. Dynamo Sandbox uses Lean to describe how a saved verdict should behave when a caller retries, then checks real local operations against that description. [Portfolio scope and rerun commands](experiments/CAMPAIGN-PORTFOLIO.md)

## Learn Lean by running a small experiment

Open the [runnable tutorial](LEARN-LEAN.md) for types, tactics, and examples from mathematics. This example expresses a queue rule as a comparison between two numbers. `Nat` is the type of whole numbers starting at zero. A line with `#eval` runs the function on concrete inputs. The word `theorem` introduces a claim, and `:=` separates the claim from the proof Lean must check.

```lean
import Std

def isDue (deadline now : Nat) : Bool :=
  decide (deadline ≤ now)

#eval isDue 10 10  -- true
#eval isDue 11 10  -- false

theorem deadlineIsDueAtItsBoundary (t : Nat) : isDue t t = true := by
  simp [isDue]
```

Put the example in a scratch `Learning.lean` file and run `lake env lean Learning.lean` from the repository. `simp` is a tactic that simplifies the claim using known rules. Here it unfolds `isDue` and uses the fact that every number is at most itself. A code editor with Lean support can show the remaining goal as you step through the proof. The proof says the predicate marks a due deadline. Determining which callback consults that predicate is a separate systems question.

| Try this first | Then check your reasoning |
| --- | --- |
| Change `≤` to `<` and predict the two outputs and what happens to the theorem. | The exact deadline now returns false and the theorem fails. The original proof exposed the inclusive boundary. |
| Use the real two-request ledger from the tutorial and replace the second completion with another copy of the first. | The executable checker rejects the ledger. It has two rows, but it lacks one expected request ID and repeats the other. |
| Subtract 4 ms of engine wait from a request that took 162 ms to reach its first token under the 150 ms target. | It would still take 158 ms if all other stages stayed fixed. This is the kind of calculation the loaded readiness experiment performs for matching offers. |
| Design a test that distinguishes the conditional route's effect from always routing short prompts locally. | Shuffle prompt lengths and arrival patterns, include a static short-prompt arm, and count the routes actually taken. Use fixed offers, the same hardware, and a second allocation with the order reversed. |

## Using Lean in an agent experiment loop

Systems research has several kinds of questions. For **correctness**, write a rule that should always hold, such as releasing reserved blocks at most once after cancellation. Then test real retry and callback traces against it. For **algorithm redesign**, prove that two small models choose the same worker under explicit assumptions, then time the different implementations. For **performance limits**, model a resource and prove a bound on how much work it can do. If a path must move `B` bytes over one shared link whose maximum rate is `R` bytes per second, it needs at least `B / R` seconds on that link. Measuring a gap to such a bound can focus the next experiment. Whether a real system can approach it also depends on work on other stages and which costs overlap.

```mermaid
flowchart LR
    H[Agents propose one mechanism and a measurable prediction] --> S[Independent skeptic checks assumptions]
    S --> P[Pin code, workload, hardware and pass criteria]
    P --> B[Run baseline and candidate in isolation]
    B --> L[Check behavior, coverage and output with Lean and native receipts]
    L --> D[Measure latency, goodput and costs]
    D --> A[Astra reviews the evidence and selects a follow-up]
    A --> H
```

An AI agent can write a candidate patch, propose edge cases, or attempt a proof. The controller supplies the inputs, runs the checker, and times the code. If you use these checks as feedback for an agent, reward it for passing fixed correctness rules and improving a held-out measurement. Hold the offered workload and acceptance criteria outside the candidate's control. Otherwise an agent could improve its score by dropping slow requests, weakening the checker, or optimizing only the prompts it has already seen.

The next experiments target gaps in the current evidence.

| What to improve next | What to check | What to measure |
| --- | --- | --- |
| Conditional prefill/decode routing | Join every offer to the actual local or remote path and check outputs and retry accounting. Shuffle prompt lengths and compare with the static short-prompt rule. | Qualified goodput, first-token and inter-token tails, bytes transferred, and both workers' load on two allocations. |
| GPU and network limits | Record the time spent in prefill, transport, decode-ready wait, and decode with one joinable attempt ID. Use the same clock for intervals where possible and measure the probe's cost. | Compare a measured rate with a bound from actual bytes, bandwidth, compute or batching. Then test the stage where the gap is largest under a matched workload. |
| Cross-engine and benchmark coverage | Use each engine's own quality reference and keep native AgentX and AgentPerf v2 scoring rules for their workloads. Require the expected path to engage. | The same latency and goodput questions on vLLM, SGLang, and TensorRT-LLM, then a held-out model or load. |
| Agent feedback | Seed a checker test with a missing request, wrong token, late callback, or impossible clock. Verify that it fails before trusting the signal. | Track how often agent proposals lead to a valid, independently reproduced change and how much experiment time that takes. |

[Campaign role and evidence flow](experiments/CAMPAIGN-LOOP.md) · [Research directions](experiments/DYNAMO-FRONTIER.md)

## How to read a Dyno-Lean result

| Evidence | What it lets us conclude |
| --- | --- |
| Lean proof and matching native traces | Which rule holds in the model, and whether the real code followed it on the tested inputs. |
| Paired CPU benchmark | How much faster or slower the touched operation was for a specified input. |
| Full Dynamo HTTP run with Mocker | What happened to request latency and throughput across real serving and routing code with modeled workers. |
| Matched GPU serving run | What changed for an actual model, hardware configuration, and workload. For AgentX, compare valid baseline and candidate profiles with the same inputs and verified runtime builds. |

For a first exercise, move the queue deadline from **10 ns** to **11 ns** and leave the slot opening at **10 ns**. Predict whether either callback order will expire the request at 10 ns. Then read `takeExpired` in the Lean model and check which comparison changed. [Lean queue model](DynamoVerification/AdmissionQueue.lean) · [Learn Lean with runnable examples](LEARN-LEAN.md) · [Experiment index](experiments/README.md)
