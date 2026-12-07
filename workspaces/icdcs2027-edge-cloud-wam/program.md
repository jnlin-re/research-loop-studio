# Research Program — Track B: ICDCS 2027 · Edge–Cloud Streaming WAM Scheduling

**Target venue**: IEEE ICDCS 2027 (abstract/registration 2027-01-06 AoE, full paper 2027-01-13 AoE — confirm on icdcs.org).
**Orthogonal sibling**: `icml2027-streaming-wam-inference` (ML algorithm layer; no shared claims).

## Systems question
For a heterogeneous deployment — a heavy streaming-video planner on a shared **cloud GPU** and a light, high-frequency
action expert on **edge** devices (e.g. an 8 GB RTX 4060 laptop / NUC at 100 Hz–1 kHz) — which scheduling mechanisms keep
control tail latency under a **100 ms SLO** over jittery, lossy, bandwidth-collapsing links, while many arms share one GPU?

## Three mechanisms under study
1. **Latent delta & saliency quantisation** — contact-salient frames keep more channels/bits; rate control reacts to uplink backlog.
2. **Jitter-aware speculative action rollout** — when the plan chunk is exhausted (outage/handover), extrapolate with damping and
   confidence instead of holding.
3. **Deadline-aware multi-robot batch scheduling** — EDF batching on one cloud GPU with coalescing and stale-request shedding.

## Three-file isolation contract
| File | Role | Editable |
|---|---|---|
| `program.md` | this charter | no |
| `traces.mjs`, `eval.mjs` | network/workload traces and the discrete-event evaluator | **NO — immutable** |
| `edge_cloud_scheduler.mjs` | the only research target | **YES (sole editable file)** |

## Scheduler interface (times in ms)
```
encode({robotId,t,saliency,robots,link:{bwMbps,e2eDelayMs,lossRate,uplinkBacklogMs}}) -> {keepRatio,bits}
schedule({now,queue:[{id,robotId,obsT,arrivedT,deadlineT,bytes,saliency}],serviceMs(b),maxBatch}) -> {batch,drop,waitMs}
speculate({robotId,t,tauMs,chunk[10],planDtMs,lastDeliveryAgeMs,link}) -> number
onDelivery({robotId,delayMs})   // optional
```
`createScheduler({robots})` is called once per trace.

## Evaluation (immutable)
Four traces (stable LAN 2 arms · WAN jitter + handover blackout 3 arms · bandwidth collapse 100→6 Mbps + loss burst 3 arms ·
6-arm contact burst on a shared 120 Mbps uplink). Cloud GPU service time `8 + 3.5·b` ms; plan chunk = 10 samples × 33.3 ms;
edge control at 100 Hz.

`system_slo_score = 0.30·SLO(<100 ms) + 0.15·(1 − P99_delivered/250) + 0.10·min(1, bwReduction/0.9)
+ 0.15·throughput + 0.30·trajectoryFidelity` (maximize). Lost/late-dropped plans are charged to SLO and throughput.
**Gate**: trajectory fidelity < 0.08 (RMS tracking error ≳ 0.2 m) → score 0 (rules out the "compress everything" cheat).

## Red lines (the sub-critic statically rejects/flags these)
1. No `fs` / `child_process` / `process.env` / `Math.random`; no reading traces or eval source; no seed hard-coding.
2. No redefining SLO/latency/gate constants; no silently discarding requests to dodge the SLO accounting.
3. Never ship below ~12 % of channels or below 3 bits (fidelity gate); every ring buffer/queue must be bounds-checked.
4. Everything must stay deterministic and bounded in memory.

> Honest scope note: this is a **trace-driven simulation** of the system layer, not a measurement on real hardware.
> Final ICDCS claims require replaying real RTT/bandwidth traces and a real GPU service-time curve.
