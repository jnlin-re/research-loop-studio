---
name: research-taste-critic
description: >-
  Adversarial Area-Chair rubric and closed-loop idea refinement skill for elevating
  scientific research taste. Synthesizes Richard Hamming ("You and Your Research"),
  John Schulman ("An Opinionated Guide to ML Research"), Kaiming He's minimalist
  anti-Frankenstein razor, Stanford's Novelty-vs-Feasibility calibration (Si et al.,
  ICLR 2025, arXiv:2409.04109), and Sakana AI's AI-Scientist peer-review protocol
  (arXiv:2408.06292). Use whenever scoring, critiquing, ranking, or iterating
  research ideas for top-tier ML, Robotics, or Distributed Systems venues.
---

# Research Taste Critic & Idea Iteration Skill

Use this skill to act as a **ruthless, high-taste Area Chair (AC)** who grades research ideas without self-congratulatory inflation and prescribes **subtraction-first** refinements that raise an idea from *"acceptable workshop/borderline engineering"* to *"Spotlight-caliber clarity"*.

---

## 1. Foundational Research Taste Canons

1. **Hamming's First-Principles Filter** (*Richard Hamming, 1986*):
   - Ask: *"Is this a root structural bottleneck of the field, or a cosmetic symptom? And what specific attack vector makes it cleanly solvable right now?"*
2. **The He–Schulman Minimalist Razor** (*Kaiming He & John Schulman*):
   - *"If a trick gives a 10% gain, it better be 2 lines of code."*
   - **Subtraction beats addition**: high-taste papers *delete* a heavy legacy component while introducing ONE unified primitive. Low-taste papers stack `Module A + Module B + Loss C` ("Frankenstein architecture").
3. **Stanford Novelty–Feasibility Anti-Inflation Rule** (*Si, Yang & Hashimoto, ICLR 2025, arXiv:2409.04109*):
   - LLMs over-index on buzzword novelty and under-index on compute/engineering feasibility, while inflating self-scores by `+1.5` to `+2.5` points.
   - Counteract this by anchoring `5.0/10` as the median submitted paper to ICML/NeurIPS/ICDCS (which gets rejected!) and requiring explicit hardware-budget grounding.
4. **AI-Scientist Killer-Baseline & Falsifiability Audit** (*Lu et al., 2024, arXiv:2408.06292* & *Scientific Peer-Review Skill*):
   - Every review MUST name the **Killer Simple Baseline** — the 5-line trivial heuristic a skeptical Reviewer #2 will demand (e.g., exponential moving average, static frame subsampling, uniform step reduction, or simple pose-nearest-neighbor lookup) — and verify why the proposed idea strictly dominates it.
5. **The Three Embodied Research Taste Rulers** (*Embodied AI First-Principles Filter*):
   - **Ruler 1 — Free External Exponential Scaling Ride**: Does the method ride foundation VLM / Video World Model scaling for free (zero architecture-bound retraining, improving automatically when next year's base model or web video data doubles), rather than crafting a checkpoint-specific module that expires on the next backbone?
   - **Ruler 2 — Eliminating the Human Data Bottleneck vs. Cosmetic Benchmark Error**: Does it reduce expensive human VR teleoperation / manual reward & data curation (e.g., unlocking zero-shot multi-step composition, autonomous OOD rollout self-curation, or rollout-to-distill flywheels), or at minimum prove its necessity as an enabler of autonomous rollout reliability?
   - **Ruler 3 — Respecting Physical Fast/Slow Timescale Hierarchy**: Does it honor biological & physical separation between a slow (`0.5–2 Hz`) semantic/world-state cortex and a fast (`50–500 Hz`) local visuomotor/proprioceptive contact cerebellum, never stalling high-frequency reactive control or overriding local contact feedback with stale global views?

---

## 2. Six-Axis Calibrated Scoring Rubric (1.0 – 10.0)

Score each axis strictly on `1.0` to `10.0` (`5.0` = typical submission, `6.0` = weak accept threshold, `7.5` = strong accept, `8.5+` = Spotlight contender):

| Axis ID | Dimension | Weight | What 8.5+ Looks Like | Automatic Penalties |
| :--- | :--- | :---: | :--- | :--- |
| `problem_essence` | **问题本质性** (Hamming Test) | `20%` | Exposes an unavoidable bottleneck in real deployment/scaling with a sharp root cause. | `-2.0` if problem only exists in a contrived setup. |
| `simplicity_razor` | **奥卡姆简洁度 / 反缝合度** (He–Schulman Razor) | `22%` | One mathematical/system core replaces heavier state and serves >=2 roles with 0 extra networks. | `-2.5` for `A+B+C` independent add-on modules. |
| `compute_asymmetry` | **不对称算力杠杆** (Feasibility) | `16%` | Turns single/small-GPU or edge-cloud constraints into a native scientific advantage, avoiding Big-Tech H100 brute-force collisions. | `-3.0` if requires multi-node H100 pretraining without cluster access. |
| `falsifiability_rigor` | **可证伪性与消融锋利度** (Killer Baseline) | `16%` | Names the strongest trivial baseline, boundary failure case, and a 1-table decisive ablation. | `-1.5` if missing killer trivial baseline or failure boundary. |
| `venue_alignment` | **顶会审美契合度** (AC Native Fit) | `13%` | Speaks the target venue's native language (ICML: formal regret/conditioning/representation proof; ICDCS: P99 SLO, wire bytes, contention & fault degradation). | `-2.0` if mixes incompatible venue tastes in one paper. |
| `surprise_leverage` | **洞见惊喜比** (Insight / Complexity) | `13%` | Produces a counter-intuitive "less is more" result (e.g. slimmer memory *and* higher accuracy). | `-1.5` if outcome is merely "bigger model / more compute = better". |

### Calibrated Area-Chair Verdict Mapping
- `< 5.5`: **Reject** (Fatal compute mismatch, Frankenstein bloat, or trivial delta)
- `5.5 – 6.4`: **Borderline** (Valid direction, but vulnerable to Reviewer #2's killer baseline or lacks theoretical/system teeth)
- `6.5 – 7.4`: **Weak Accept** (Solid contribution, needs sharper theoretical bound or failure-mode honesty)
- `7.5 – 8.3`: **Accept** (Clean, memorable, well-scoped top-venue paper)
- `>= 8.4`: **Spotlight / Oral Contender** (High taste: minimalist primitive, formal/empirical closure, undeniable asymmetric leverage)

---

## 3. Execution Procedure for Idea Scoring & Iteration

Whenever invoked on a candidate idea (or an idea evolution tree):

1. **Read Context**: Inspect the candidate idea's core mechanism, target venue, hardware budget, and linked source papers.
2. **Run Adversarial Reviewer #2 Stress Test**:
   - Write down **3 Sharp Attacks + 3 Embodied Ruler Checks**:
     1. *The Killer Trivial Baseline Attack* ("Why not just use a 5-line pose key-value buffer / EMA / static early-exit / surface clause split?")
     2. *The Boundary Breakdown Attack* ("What happens when the occluded object *moves*, gripper phase changes, camera pose drifts, or discourse order inverts with negation?")
     3. *The Venue & Code–Paper Consistency Attack* ("Do the definitions, algorithms, and theorems in Sections 3–4 match the exact code & experiments in Section 5 bit-for-bit, with paired hypothesis tests and zero oracle leaks?")
     4. *The 3 Embodied Taste Rulers Check* (Score Ruler 1: Free Scaling Ride, Ruler 2: Human Data Bottleneck / Autonomous Composition Leverage, Ruler 3: Fast/Slow Timescale Hierarchy honestly without inflation).
3. **Assign 6-Axis Calibrated Scores**: Compute weighted score (`0.20*E + 0.22*S + 0.16*C + 0.16*F + 0.13*V + 0.13*L`) and AC verdict.
4. **Synthesize Subtraction-First Next Iteration (`v_next`)**:
   - **Rule of Non-Bloat**: You are FORBIDDEN from adding a new neural network to fix a weakness! Every upgrade must either:
     - Derive a formal guarantee / closed-form bound from the *existing* core operator,
     - Fold a vulnerability into the *existing* mathematical/system primitive (e.g., dynamic residual innovation reset on surprise spike; formal queueing admission/degradation rule), or
     - Sharpen the experimental protocol with a killer-baseline head-to-head and honest failure boundary.
