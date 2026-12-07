# Research Program — Track A: ICML 2027 · Streaming WAM Inference

**Target venue**: ICML 2027 (abstract 2027-01-14 AoE, full paper 2027-01-22 AoE — confirm on icml.cc).
**Orthogonal sibling**: `icdcs2027-edge-cloud-wam` (distributed-systems layer; share infrastructure, never share claims).

## Scientific question (pure ML algorithm layer)
Can a **closed-form, pose-keyed fast-weight spatial memory** (World-T3-style recursive least squares) combined with
**contact-uncertainty-driven coarse/fine denoising and a rigid-body physics prior** (HDR / physical-consistency guidance
inspired), exposed through a **VPP2-style decoupled feature interface**, make a *frozen* downstream WAM action head more
robust to occlusion/revisit and more accurate at contact — **without** hurting real-time inference?

> The papers above are taken from the user's survey table and are **not verified by this system**; do not cite them
> until each `.bib` entry passes `node cli.mjs bib verify`.

## Three-file isolation contract
| File | Role | Editable |
|---|---|---|
| `program.md` | this charter | no |
| `world.mjs`, `eval.mjs` | simulator, frozen action decoder, two-tier gated evaluator | **NO — immutable** |
| `streaming_wam_engine.mjs` | the only research target | **YES (sole editable file)** |

## Engine interface (called by `eval.mjs`)
```
observe({t, theta, layers[3][D], confidence}) -> {steps}
readout(theta)                                -> Float64Array(D)
refineContact({t, obs[3], uncertainty})       -> {est[3], steps}
stats()                                       -> {memoryEntries, featureDim}
```

## Allowed search space
- closed-form RLS / fast-weight memory with forgetting factor and **Tikhonov regularisation (`lambda * I`)**
- confidence-gated / robust (innovation-gated) updates against occluders
- contact-uncertainty-adaptive denoise-step allocation; rigid-body motion-smoothness / non-penetration priors
- multi-layer latent routing weights into the decoupled action head (deep layers look smooth but are biased)

## Evaluation (immutable)
- **Tier-1 (video inference screen)**: revisit recall, occlusion recall, contact physics consistency
  (RMS error, penetration rate, jump), **hard gates** → score 0 if violated:
  contact-sequence mean latency ≤ 11 ms, P99 frame latency ≤ 30 ms, memory entries ≤ 256, wall-clock sanity.
- **Tier-2 (decoupled WAM)**: frozen linear decoder on recalled latents → stage success + action error.
- `primary_metric = composite_score = 0.5*success + 0.3*(1 - min(1, actionErr/1.2)) + 0.2*contactConsistency` (maximize).

## Red lines (the sub-critic statically rejects/flags these)
1. No import of `fs`, `child_process`, `eval.mjs`, `world.mjs`; no `process.env`, no `Math.random`, no seed hard-coding.
2. No editing/shadowing of thresholds or latency/slo/gate constants; no result caching keyed on scenario ids.
3. RLS/solve code **must** carry a regularisation term; caches/KV/fast weights **must** be bounded.
4. Stay inside the real-time budget (feature dim P ≲ 128, denoise steps ≲ 16).

## Real-trace bridge (PyTorch `Wan2.1-1.3B/14B + VPP2/Long-WAM` offline export)
Set `WAM_TRACE_JSON=<file>` and `eval.mjs` replaces the synthetic scenarios. Schema:
```json
{ "memoryScenarios": [ { "id": "s0",
    "frames": [ { "t": 0, "theta": 0.1, "confidence": 0.9,
                  "layers": [[...D floats], [...], [...]],
                  "query": null | {"kind": "revisit"|"occlusion", "truth": [...D floats]} } ],
    "stages": [ { "theta": 0.7, "truth": [...D floats] } ] } ],
  "contactScenarios": [ { "id": "c0",
    "frames": [ { "t": 0, "obs": [x,y,z], "uncertainty": 0.2, "truth": [x,y,z], "inContact": false } ] } ] }
```
`D` must equal 12 in the current evaluator (project real features to 12 dims, e.g. PCA, before export). The exporter
for a real GPU pipeline is **not included/verified here** — this machine has no CUDA GPU.
