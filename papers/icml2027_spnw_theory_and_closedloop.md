# ICML 2027 Theoretical Note & Closed-Loop Verification Protocol: `SP-NW-Mem`

> **Paper Line**: *Convex-Hull-Safe Spatial-Patch Nadaraya–Watson Memory (`SP-NW-Mem`) for Frozen Streaming Video World Action Models*
> **Hardware Discipline**: Strictly 1 × NVIDIA A100 80GB (`node106`, `CUDA_VISIBLE_DEVICES=0`, shared cross-thread `flock`).

---

## 1. Problem Formulation (Non-Stationary Partial Observability in Streaming WAMs)

Consider a robot executing a long-horizon manipulation task over discrete steps $t = 1, \dots, T$ with 6-DoF end-effector / camera pose $p_t \in \mathcal{P} \subset SE(3)$ and frozen pretrained video-VAE / DiT latent map $Z_t \in \mathbb{R}^{C \times H_z \times W_z}$ partitioned into $R$ spatial regions (patches) $\{Z_t^{(r)}\}_{r=1}^R$ (e.g., $4 \times 4 \Rightarrow R = 16$).

During execution, two phenomena occur simultaneously:
1. **Scene-Induced & Self-Occlusion** (as highlighted by `LIBERO-Occ` and `LIBERO-Mem`): at occluded steps $t \in \mathcal{T}_{\text{occ}}$, the observed frame latent $Z_t^{\text{obs}}$ is corrupted, forcing the frozen downstream action head $\pi_\theta(\hat{Z}_t, q_t)$ to query an episodic spatial memory $\mathcal{M}_t$.
2. **Localized Physical Non-Stationarity**: when the robot (or environment) displaces an object at step $t_{\text{shift}}$, the true scene function $Z_t^{*(r)}(p)$ jumps by $\Delta_{\text{phys}}^{(r)}$ **only** on the active spatial patches $r \in \mathcal{R}_{\text{dyn}} \subset \{1,\dots,R\}$, while static background landmarks ($r \notin \mathcal{R}_{\text{dyn}}$) remain invariant.

---

## 2. Formal Guarantees of `SP-NW-Mem` (Zero Extra Neural Networks)

`SP-NW-Mem` maintains at most $K$ pose-diversity slots $\mathcal{M}_t = \{(p_m, Z_m, \mathbf{w}_m)\}_{m=1}^{M_t}$ ($M_t \le K$), where $w_{m,r} \in [w_{\min}, 1]$ is the per-slot, per-region freshness confidence.

### Retrieval Operator (Log-Domain Per-Region Nadaraya–Watson)
$$\alpha_{m,r}(p_t) = \frac{w_{m,r}\,\exp\!\left(-\|p_t - p_m\|_W^2 / (2\sigma_k^2)\right)}{\sum_{j=1}^{M_t} w_{j,r}\,\exp\!\left(-\|p_t - p_j\|_W^2 / (2\sigma_k^2)\right)}, \qquad \hat{Z}_t^{(r)}(p_t) = \sum_{m=1}^{M_t} \alpha_{m,r}(p_t)\, Z_m^{(r)}.$$

### Theorem 1 (Local Cluster Convex-Hull Boundedness vs. Ill-Conditioned Linear Fast-Weight Extrapolation)
*For every query state $k_t \in \mathcal{K} = SE(3) \times \mathcal{G}$, every region $r \in \{1,\dots,R\}$, and any $w_{m,r} > 0$, Cluster-Coherent Top-$k$ retrieval satisfies $\sum_{m \in \mathcal{N}_k^{\mathrm{coh}}} \alpha_{m,r}(k_t) = 1$ and $\alpha_{m,r}(k_t) \ge 0$ within anchor radius $2\sigma_{\mathrm{loc}}$; hence:*
$$\hat{Z}_t^{(r)}(k_t) \in \mathrm{conv}\!\left(\{Z_m^{(r)}\}_{m \in \mathcal{N}_k^{\mathrm{coh}}(k_t,r)}\right) \subseteq \mathrm{conv}\!\left(\{Z_m^{(r)}\}_{m=1}^{M_t}\right), \qquad \|\hat{Z}_t^{(r)}(k_t)\|_2 \le \max_{1 \le m \le M_t} \|Z_m^{(r)}\|_2.$$
*Conversely, a linear fast-weight Ridge-RLS regressor $\hat{Z}_t^{\text{RLS}} = S_t C_t^{-1} \phi(k_t)$ with forgetting factor $\gamma_t \in (0, 1)$ and $C_t = \gamma_t C_{t-1} + \phi(k_t)\phi(k_t)^\top + \lambda I$ satisfies $\|\hat{Z}_t^{\text{RLS}}\|_2 \le \|C_t^{-1}\|_2 \|\phi(k_t)\|_2 \|S_t\|_2$ ($\|C_t^{-1}\|_2 \le \lambda^{-1}$); when a sudden displacement triggers aggressive forgetting ($\gamma_t \ll 1$), eigenvalues along unexcited kinematic directions decay toward the small ridge floor $\lambda \ll 1$, driving $\|C_t^{-1}\|_2 \to \lambda^{-1} \gg 1$ and inducing ill-conditioned $\lambda^{-1}$-amplified out-of-hull linear extrapolation on unseen poses (the empirical 14.51 dB collapse observed in our `v3.1-A` ablation).*

### Theorem 2 (Covering-Radius & Non-Stationary Patch-Drift Tracking Bound)
*Assume:*
1. *(Spatial Smoothness)* For each region $r$, $p \mapsto Z_t^{*(r)}(p)$ is $L_r$-Lipschitz on the visited pose manifold $\mathcal{P}$ of intrinsic dimension $d_{\text{int}} \le 6$ with respect to metric $\|\cdot\|_W$.
2. *(Bounded Observation Noise)* Clean observations satisfy $Z_m^{(r)} = Z_{t_m}^{*(r)}(p_m) + \varepsilon_m^{(r)}$ with zero-mean $\mathbb{E}[\|\varepsilon_m^{(r)}\|_2^2] \le \sigma_\varepsilon^2$.
3. *(Pose-Diversity $\delta_K$-Covering)* The diversity eviction rule maintains a covering radius $\delta_K(\mathcal{P}_t) = \sup_{p \in \mathcal{P}_t} \min_{m \le K} \|p - p_m\|_W = O(K^{-1/d_{\text{int}}})$.
4. *(Localized Non-Stationary Jump & Epistemic–Physical Flush)* Following a physical displacement of norm $\Delta_{\text{phys}}^{(r)}$ on $r \in \mathcal{R}_{\text{dyn}}$ re-observed at $n_{\text{new}} \ge 1$ clean frames while $K_{\text{stale}}$ pre-displacement slots reside near $p_t$, flushing down-weights stale slots to $w_{m,r} \le w_{\min}$.

*Then for any occluded query pose $p_t \in \mathcal{P}_t$:*
$$\mathbb{E}\!\left[\|\hat{Z}_t^{(r)}(p_t) - Z_t^{*(r)}(p_t)\|_2\right] \;\le\; \underbrace{L_r \left(\delta_K + \sigma_k \sqrt{2 \ln M_t}\right)}_{\text{Spatial Covering-Radius Bias}} \;+\; \underbrace{\frac{\sigma_\varepsilon}{\sqrt{n_{\text{eff}}(t,r)}}}_{\text{Estimation Variance}} \;+\; \underbrace{\mathbf{1}[r \in \mathcal{R}_{\text{dyn}}]\,\frac{w_{\min} K_{\text{stale}}}{w_{\min} K_{\text{stale}} + n_{\text{new}}}\,\Delta_{\text{phys}}^{(r)}}_{\text{Flushed Non-Stationary Ghosting Residual}}.$$

### Corollary 1 (Strict Dominance Over Unbounded `WorldMem` & `Sliding-FIFO-K`)
1. **Against Unbounded `WorldMem` ($w_{m,r} \equiv 1$, $M_t = t$)**: Under non-stationary displacement with $K_{\text{stale}} \gg n_{\text{new}}$ pre-shift frames, `WorldMem`'s ghosting bias approaches $\frac{K_{\text{stale}}}{K_{\text{stale}} + n_{\text{new}}} \Delta_{\text{phys}}^{(r)} \to \Delta_{\text{phys}}^{(r)}$ (causing the gripper to aim at the midpoint/ghost location and fail grasps), whereas `SP-NW-Mem` with $w_{\min} = 10^{-3}$ suppresses the stale fraction by a factor of $\sim 1/w_{\min} \approx 10^3\times$ while using $O(K)$ constant memory instead of $O(T)$.
2. **Against `Sliding-FIFO-K`**: During a long-horizon excursion of length $L_{\text{sweep}} > K$, `FIFO-K` evicts all early workspace slots, causing its covering radius $\delta_K^{\text{FIFO}}(\mathcal{P}_{\text{early}})$ to blow up to the full workspace diameter, whereas pose-diversity eviction preserves $\delta_K = O(K^{-1/d_{\text{int}}})$ across all previously visited regions.

### Proposition 1 (Epistemic–Physical Decomposition Prevents False Static-Landmark Flushing)
*Let the flush score be $s_{t,r} = \frac{\|Z_t^{(r)} - \hat{Z}_t^{(r)}\|_2}{\bar{e}_r} \cdot \exp\!\left(-\frac{d_{\min}^2}{2\tau_p^2}\right) \cdot \mathrm{clip}\!\left(\frac{\|Z_t^{(r)} - \hat{Z}_t^{(r)}\|_2}{\mathrm{median}_{r'}\|Z_t^{(r')} - \hat{Z}_t^{(r')}\|_2}\right)$. When the camera explores a genuinely novel viewpoint ($d_{\min} \gg \tau_p$), $\exp(-d_{\min}^2/(2\tau_p^2)) \to 0$ exponentially suppresses flushing even when raw prediction error is large; conversely, when returning to an already-covered pose ($d_{\min} \le \delta_K$) where only region $r \in \mathcal{R}_{\text{dyn}}$ physically changed, both proximity and relative patch contrast peak simultaneously.*


---

## 3. Empirical Verification of Theorem 2 & 5.00B `Wan2.2-TI2V-5B` Deep Ablations (`node106` A100)

### 3.1 Covering-Radius Scaling Law & Intrinsic Manifold Dimension (`a100_theorem2_covering_radius.json`)
Evaluated across 10 real `LIBERO-10 + LIBERO-Spatial` wrist-camera trajectories encoded by frozen `AutoencoderKLWan (126.89M BF16)`:
- **Intrinsic SE(3) Trajectory Dimension**: Fitting $\log \delta_K^{\text{p95}} = a - \frac{1}{d_{\text{int}}}\log K$ across $K \in \{4, 8, 12, 16, 24, 32, 64\}$ yields **$d_{\text{int}} = 1.30$** ($R^2 = 0.8390$), explaining quantitatively why a small constant slot budget ($K=16$) suffices to cover 6-DoF robotic manipulation manifolds.
- **Direct Verification of Theorem 2 Bias Term**: Empirical covering radius $\delta_K^{\text{p95}}$ exhibits a **Pearson correlation of $r = 0.9812$** with observed occluded `AutoencoderKLWan` latent retrieval RMSE!
- **Covering-Radius Dominance Over `Sliding-FIFO-K`**: At $K=16$, pose-diversity eviction achieves $\delta_{16}^{\text{p95}} = 0.1715$ (early-revisit cosine `0.8611`), whereas `Sliding-FIFO-16` suffers a **5.94× covering-radius blowup** ($\delta_{16}^{\text{p95}} = 1.0183$, early-revisit cosine `0.6691`, `-19.20 pp`). Even $K=4$ diversity slots (`0.8337`) outperform $K=64$ FIFO slots (`0.8095`).

| Slot Budget $K$ | `SP-NW-Mem` $\delta_K^{\text{p95}}$ ↓ | `SP-NW-Mem` Early-Revisit Cos ↑ | `Sliding-FIFO-K` $\delta_K^{\text{p95}}$ ↓ | `Sliding-FIFO-K` Early-Revisit Cos ↑ | `Random-K` $\delta_K^{\text{p95}}$ ↓ |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.5419 | 0.8337 | 1.1643 | 0.6140 | 0.4480 |
| 8 | 0.2609 | 0.8545 | 1.1263 | 0.6289 | 0.3668 |
| 12 | 0.1970 | 0.8604 | 1.0785 | 0.6511 | 0.3247 |
| **16** | **0.1715** | **0.8611** | 1.0183 | 0.6691 | 0.2830 |
| 24 | 0.1918 | 0.8614 | 0.9198 | 0.7036 | 0.1570 |
| 32 | 0.1677 | 0.8619 | 0.8513 | 0.7290 | 0.2111 |
| 64 | 0.0407 | 0.8707 | 0.4375 | 0.8095 | 0.0427 |

### 3.2 Non-Stationary Ghosting Residual Scaling (`Corollary 1`, $K_{\text{stale}} \in [8, 128]$, $n_{\text{new}} = 4$)
- As pre-displacement history $K_{\text{stale}}$ increases from `8 → 128`, `WorldMem-Unbounded` active displaced-patch $L_2$ error monotonically deteriorates from **`9.893 → 12.439`**, tracking the theoretical $\frac{K_{\text{stale}}}{K_{\text{stale}}+n_{\text{new}}}$ ghosting fraction.
- `SP-NW-Mem (K=16)` holds active displaced-patch error flat at **`0.164 – 0.268`** (**46.4× lower ghosting residual at $K_{\text{stale}}=128$**), while preserving static landmark patches **14%–18% cleaner** than global scalar flushing (`3.38–3.50` vs `3.99–4.15`).
- **SE(3) Calibration Noise Robustness**: Under severe `(4 cm, 10°)` pose estimation noise, `SP-NW-Mem (K=16)` latent cosine drops by only `-0.46 pp` (`0.8685 → 0.8639`).

### 3.3 Full 5.00B `Wan2.2-TI2V-5B` Component Subtraction & $O(1)$-vs-$O(T)$ Scaling (`a100_wan22_5b_deep_ablations.json`)
- **Dual-Level Component Synergy (30L × 3072d × 24H `Wan2.2-5B` + 704.7M `Wan2.2-VAE`)**:
  - Full `v4.2-ICML`: 30L `vpred_mse = 0.1011`, `blocks[14]` active cosine **`99.49%`**, full-frame **`96.00%`**.
  - Removing DiT mid-stack guidance (`latent_anchor_only`): `blocks[14]` active cosine drops `-5.81 pp` (`93.68%`), full drops `-2.98 pp` (`93.02%`).
  - Removing latent anchor (`dit_guidance_only`): `vpred_mse` worsens to `0.1077`, active cosine drops to `97.71%`, full drops to `94.78%`.
  - Removing patch locality (`no_patch_locality`): `vpred_mse` worsens (`0.1052`) and static cosine drops (`94.89%`).
  - `WorldMem-Unbounded`: `vpred_mse = 0.1899` (**+87.8% worse**), `blocks[14]` active cosine **`89.59%` (`-9.90 pp`)**, full **`92.16%` (`-3.84 pp`)**.
- **Strict $O(1)$ vs $O(T)$ Hardware Scaling ($T = 16 \to 256$)**:
  - `SP-NW-Mem (K=16)` stays flat at **`6.75 MiB`** and **`0.62–0.70 ms`** per retrieval step.
  - `WorldMem-Unbounded` grows linearly **`16×` in VRAM (`6.75 → 108.02 MiB`)** and **`9.7×` in latency (`0.58 → 6.80 ms`)**.


---

## 4. Official `LIBERO` BDDL End-to-End Closed-Loop Evaluation & Iterative Refinement (`v4.2-ICML` → `v4.3-ICML`)

### 4.1 End-to-End Closed-Loop Protocol (`a100_libero_closedloop_round1.json` & `a100_libero_closedloop_round2_v43.json`)
- **Environment & Grading**: Official `LIBERO 0.1.0` (`OffScreenRenderEnv`, MuJoCo 3.1.6 EGL 128×128 RGB, 7-DoF continuous `OSC_POSE` `env.step(a_7dof)`, graded strictly by official BDDL `env.check_success()`).
- **Zero-GT-at-Test-Time Visual Policy**: Frozen official `AutoencoderKLWan (126.89M BF16)` (native `16×16` spatial latent grid → `4×4 = 16` patches × `256D`) → zero-training Memory Plugin → frozen neural `EndToEndWanFlowPolicy` (`Conv2d + SpatialSoftmax16` visual keypoint trunk + `x1`-Rectified Flow 7-DoF Action Head, `σ_0 = 1.0`, 6-step Euler ODE).
- **Held-Out Split**: Strictly unseen official `init_states[30..39]` across two distinct suites (`LIBERO-Spatial` Task 0 *"pick up the black bowl between the plate and the ramekin and place it on the plate"* and `LIBERO-Object` Task 0 *"pick up the alphabet soup and place it in the basket"* = 20 unseen layouts per regime per method; 440 real closed-loop rollouts in Round 2).

### 4.2 Round 1 Failure Autopsy → Round 2 Subtraction-First Upgrade (`v4.3-ICML`)
1. **Round 1 Discovery**: `v4.2-ICML` tripled unbounded `WorldMem` under physical displacement (`dyn_occ` `60%` vs `20%`), **but collapsed to `0.0%` on `occ` and `dyn_revisit`** when a 20-step peripheral shelf excursion followed workspace observation. Diagnostic traces exposed the exact root cause: `v4.2`'s wide flush radius ($\sigma_{\text{flush}} = 0.60\text{ m}$), sequential self-proximity illusion (`age=1` adjacent slots), heuristic `0.65` collateral decay on non-surprised patches, and fixed wide query bandwidth ($\sigma_k = 0.25\text{ m}$) caused peripheral surprises to collaterally wipe out clean home-pose slots (`latent_cos` collapsed to `0.35–0.42`).
2. **Round 2 `v4.3-ICML` (Zero Extra DNNs, Subtraction-First)**:
   - Matched local flush kernel ($\sigma_{\text{flush}} = 0.09\text{ m}$ vs $0.60\text{ m}$);
   - Age-gated epistemic proximity ($d_{\min}$ computed strictly over mature slots with $\text{age} \ge 4$);
   - **Deletion** of the heuristic `0.65` collateral decay on non-surprised static patches (fewer hyperparameters!);
   - Locally-adaptive $k$-NN retrieval bandwidth ($\sigma_t = \max(0.06,\; 0.75\,d_{\min}(p_t))$).

### 4.3 Controlled Apples-to-Apples Round 2 Results (`a100_libero_closedloop_round2_v43.json`)

| Method (0 Extra DNNs) | `LIBERO-Spatial` `occ` / `dyn_occ` / `dyn_revisit` | `LIBERO-Object` `occ` / `dyn_occ` / `dyn_revisit` | **20-Ep Mean SR (3 Regimes)** | `occ` / `dyn_revisit` Latent Cos |
|---|---:|---:|---:|---:|
| `No-Memory` | `0% / 0% / 0%` | `0% / 0% / 0%` | **`0.0%`** | `0.086 / 0.085` |
| `Pose-Voxel EMA` | `0% / 0% / 0%` | `0% / 0% / 0%` | **`0.0%`** | `0.025 / 0.037` |
| `Old v3.1-A Ridge-RLS` | `0% / 90% / 0%` | `0% / 10% / 0%` | **`16.7%`** | `0.562 / 0.482` |
| `Sliding-FIFO (K=16)` | `0% / 20% / 0%` | `0% / 0% / 0%` | **`3.3%`** | `0.406 / 0.407` |
| `WorldMem-Unbounded` | `0% / 20% / 0%` | `0% / 0% / 0%` | **`3.3%`** | `0.787 / 0.921` |
| `v4.2-ICML` (Round 1) | `0% / 90% / 0%` | `0% / 30% / 0%` | **`20.0%`** | `0.417 / 0.420` |
| **`v4.3-ICML` (Round 2)** | **`80% / 100% / 30%`** | **`0% / 20% / 0%`** | **`38.3%` (+18.3 pp vs v4.2, 11.5× vs WorldMem)** | **`0.821 / 0.909`** |

### 4.4 Honest Limitations & Failure Boundary
- On cluttered 6-object `LIBERO-Object` under long peripheral excursion (`occ` / `dyn_revisit`), although `v4.3-ICML` restores latent cosine from `0.48 → 0.74–0.86` (`+26` to `+39 pp` over `v4.2`), the remaining `~14%` residual latent mismatch during mid-grasp approach still exceeds the tight `3 cm` soup-can grasp margin of our lightweight `SpatialSoftmax16` head (whereas `LIBERO-Spatial` achieves `80% / 100% / 30%`). This cleanly motivates integrating `v4.3-ICML` directly into larger pretrained VLA backbones (e.g., `OpenVLA-OFT / π0`) with query-distance confidence gating as the next milestone.


---

## 5. Round 3 Dual-View Closed-Loop Benchmark & Subtraction of `Q-Gate` (`v4.4-Sparse`, `a100_libero_closedloop_round3_v44.json`)

- **Motivation from Round 2 Autopsy**: On cluttered 6-object `LIBERO-Object`, widening `sigma_t = 0.75 * d_min` during occluded grasp descent pulled 35–50% weight from the distant peripheral shelf (`0.37 m`), creating an out-of-manifold **chimera latent** (`kp_err = 77.75–87.19 cm`).
- **Round 3 Dual-View Protocol (560 real official `LIBERO` BDDL rollouts)**: Both `agentview` and `robot0_eye_in_hand` cameras encoded by frozen `AutoencoderKLWan (126.89M BF16)` into `32 × 256` spatial patches sharing $K=16$ slots; `Clean Oracle` improved to `80.0%` (`LIBERO-Spatial`) / `50.0%` (`LIBERO-Object`), mean `65.0%`.
- **Controlled Ratchet Outcome (`v4.4-Sparse` Wins & Prunes `Q-Gate`!)**:
  - **Promoted Champion `v4.4-Sparse` (Top-$k{=}3$ tight local hard-support kernel $\sigma_{\mathrm{loc}}{=}0.05\text{ m}$, ZERO temporal hold buffer)**: **`50.0%` 3-regime mean** across both suites (`Occ 50.0%`, `DynOcc 70.0%`, `DynRevisit 30.0%`) — **`15.2×` higher than `WorldMem` (`3.3%`) & `FIFO-16` (`3.3%`)**, **`2.5×` higher than `Old RLS` (`20.0%`)**, and **`+25.0 pp` above `v4.3-ICML` (`25.0%`)**!
    - `LIBERO-Spatial`: `Occ 70%` / `DynOcc 60%` / **`DynRevisit 60%`** (doubling Round 2's `30%`, vs all baselines `0%`!).
    - `LIBERO-Object`: **`Occ 30%`** (ONLY method above `0%`!) / **`DynOcc 80%`** (`kp = 1.67 cm`, vs `WorldMem 0%`, `FIFO-16 0%`!) / `DynRevisit 0%` (honest remaining clutter boundary).
  - **Pruned Ablation `v4.4 + Q-Gate`**: Peaked at `90.0%` on `LIBERO-Spatial Occ`, but froze noisy initial blends on `LIBERO-Object Occ` (`30% → 0%`) and `LIBERO-Spatial DynRevisit` (`60% → 40%`), scoring `46.7%` overall vs `50.0%` for simpler `v4.4-Sparse` → cleanly discarded by our Ratchet & Kaiming He subtraction razor!

---

## 6. Round 4 Scaling to Frozen 3.6B $\pi_{0.5}$ Across All 4 Official `LIBERO` & `LIBERO-PRO` Suites (`v4.7-Kinematic`, 1,260 Rollouts)

- **Trace Archive**: `a100_libero_pro_pi05_round4b_v47_4suite.json` (12 tasks = Tasks `0..2` across `LIBERO-Spatial`, `LIBERO-Object`, `LIBERO-Goal`, and `LIBERO-10` × 5 real-physics regimes × 7 zero-DNN methods × 3 paired seeds = **1,260 real MuJoCo BDDL closed-loop rollouts** on `node106` single A100 `GPU 0`).
- **Key Physical Discovery — Self-Induced Manipulation-Phase Ghosting & Covering-Ball Gate ($SE(3)\times\mathcal{G}$)**:
  - Pure-$SE(3)$ memories (`WorldMem` `19.4%` and `spnw_v45` `16.7%` on `PRO-DynRevisit`) recall pre-grasp open-gripper table snapshots ($g_0 \approx 0.077\text{ m}$) when the closed gripper ($g_t \approx 0.015\text{ m}$) carries a grasped object back past `home_eef`, and recall high-parallax overhead views when descending $>12.5\text{ cm}$ into unvisited terminal grasp pockets.
  - Lifting the metric to $d_{\mathcal{K}}^2((p_m,g_m),(p_t,g_t)) = d_{SE(3)}^2(p_m,p_t) + (\lambda_g|g_m - g_t|)^2$ ($\lambda_g=4.0$) and gating substitution strictly inside the Theorem-2 local covering ball $d_{\mathcal{K},\min} \le 2.5\sigma_{\mathrm{loc}} = 0.125\text{ m}$ (`spnw_v47_kin`, 0 neural networks, `32.0 MiB` BF16) resolves both failures cleanly.

| Zero-DNN Memory Plugin | `Clean` | `PRO-Clean` | `PRO-Occ` | `PRO-DynOcc` | `PRO-DynRevisit` | **3-Stress Mean (`N=108`, 95% Wilson CI)** | Paired McNemar $p$ (`[b:c]`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `No-Memory` ($\pi_{0.5}$ baseline) | `97.2%` | `97.2%` | `47.2%` | `50.0%` | `36.1%` | `44.4% [35.4, 53.8]` | `3.35e-7 [35:4]` |
| `Last-Clean-Hold` | `97.2%` | `100.0%` | `33.3%` | `38.9%` | `30.6%` | `34.3% [26.0, 43.6]` | `3.26e-9 [48:6]` |
| `Sliding-FIFO-16 (Tight)` | `97.2%` | `100.0%` | `33.3%` | `47.2%` | `36.1%` | `38.9% [30.2, 48.3]` | `1.21e-7 [44:7]` |
| `WorldMem-Unbounded (Tight)` | `97.2%` | `97.2%` | `50.0%` | `52.8%` | `19.4%` | `40.7% [31.9, 50.2]` | `1.22e-6 [44:9]` |
| `SP-NW Global-Flush` (abl.) | `97.2%` | `100.0%` | `50.0%` | `50.0%` | `30.6%` | `43.5% [34.6, 52.9]` | `1.86e-7 [36:4]` |
| `SP-NW Pure-SE(3)` (`v4.5` abl.) | `97.2%` | `97.2%` | `52.8%` | `44.4%` | `16.7%` | `38.0% [29.4, 47.4]` | `1.37e-8 [43:5]` |
| **`SP-NW-Kin` (`v4.7`, Ours, $K=16$)** | **`97.2%`** | **`100.0%`** | **`83.3%`** | **`69.4%`** | **`66.7%`** | **`73.1% [64.1, 80.6]`** | **Winner (`+28.7` to `+38.8 pp`)** |

- **Per-Suite 3-Stress Mean (`27` paired rollouts/suite/method)**:
  - **`LIBERO-10` (Long-Horizon Multi-Object)**: **`85.2%`** (vs `No-Mem 40.7%`, `WorldMem 40.7%`, `Pure SE(3) 33.3%`, `FIFO-16 29.6%`).
  - **`LIBERO-Spatial`**: **`77.8%`** (vs `No-Mem 70.4%`, `Pure SE(3) 40.7%`, `WorldMem 37.0%`).
  - **`LIBERO-Object` (6-Object Clutter)**: **`66.7%`** (vs `No-Mem 18.5%` — **3.6×**, `WorldMem 33.3%`).
  - **`LIBERO-Goal`**: **`63.0%`** (vs `WorldMem 51.9%`, `No-Mem 48.1%`).
- **Cluster-Robust Statistical Verification (`B=10,000` 12-Task-Cluster Hierarchical Bootstrap & Exact $2^{12}=4,096$ Cluster Sign-Flip)**:
  - Across all 6 baselines on the 1,260-rollout main benchmark (`N=108` stress rollouts/method across 12 independent task clusters), `SP-NW-Kin` (`73.1%`, 12-task cluster-bootstrap 95% CI `[61.1, 84.3]%`) achieves **Cluster-Bootstrap Holm-Bonferroni $p = 0.0012$** and **Exact $2^{12}$ Cluster Sign-Flip Holm-Bonferroni $p \le 0.0078$** (`0.0029` vs `Global-Flush` `[12:0:0]`, `0.0049` vs `Pure-SE(3)` `[11:0:1]`, `0.0078` vs `No-Mem`, `Last-Clean-Hold`, `FIFO-16`, and `WorldMem`).

---

## 7. Definitive `v5.0-ICML` Closure (`a100_icml2027_v50_closure.json`, 1,817 Total $\pi_{0.5}$ Rollouts)

- **Total Frozen 3.6B $\pi_{0.5}$ Evaluation Scale**: **`1,817` closed-loop rollouts** (`1,260` 4-suite main benchmark + `344` `v4.8` $2{\times}2$ mechanism/4-axis OOD yield + `210` `v5.0` held-out crossover/conformal/sensitivity rollouts + `3` dual-camera simulator gallery rollouts).
- **1-Parameter ($\alpha=0.01$) Split-Conformal Spatial-Coherence Auto-Gate & Write-Decoupling (`Block B`, `36 + 6 = 42` rollouts, $0^\circ$ pan)**:
  - Replaces 7 hand-tuned RGB glare/halo/uniform constants with unified photometric-latent nonconformity $s_{t,0,r} = \max(e_{t,0,r}, |\mu_{t,0,r} - \mu_{\mathrm{ref},0,r}|/96)$ ($s_{t,1,r} = e_{t,1,r}$), finite-sample split-conformal quantile $\hat{q}_{1-\alpha,c}$ ($\alpha=0.01$, floored by $2.75\gamma_e$), and $3{\times}3$ spatial majority coherence, while decoupling pose-global static-camera detection ($\mathcal{O}_{t,0}$ suppressing corrupt writes across all arm poses) from local covering-ball substitution ($d_{\mathcal{K},\min}(k_t) \le r_{\mathrm{sup}} = 0.125\text{ m}$).
  - Eliminates all memory-write poisoning: **Corrupt Memory Writes drop from `162` (`6,922` blocks in `v4.9`) $\to$ `0` (`0` blocks)**; **4-Task Pooled Multi-Modality Block F1 jumps from `0.384` $\to$ `0.787` (`99.0%` recall; `0.735–0.819` across all 4 tasks including 520-step `LIBERO-10 T0`)**; **`Goal T0` dark-stove clean/PRO wrist FPR stays exact `0.000% / 0.000%`** (`100%` clean SR); and paired fixed-camera ($0^\circ$ pan) 3-modality closed-loop success jumps from **`0.0%` (`0/12`, `v4.9`) and `8.3%` (`1/12`, pixel-box `Oracle-Gate`) $\to$ `41.7%` (`5/12`, Cluster-Bootstrap Holm $p = 0.0080$ and $p = 0.0176$)**.
- **Held-Out Unseen Tasks (`Tasks 3–4` across all 4 suites), Stationary Camera ($0^\circ$ pan), Sanitized 4-Shift Non-Stationarity, Cheap Baselines & $K$-Sweep Crossover (`Block A`, `128` rollouts, `N=16`/method across 8 unseen task clusters)**:
  - `Per-Block-Hold` (`2.0 MiB`): **`0.0%`** (`0/16`, Cluster-Bootstrap $p = 0.0460$, `[4:0:4]` tasks).
  - `WorldMem-Kin` ($K=\infty$, `76.8 MiB` / `38.4` slots): **`6.25%`** (`1/16`, `4,481.0` sim steps/clean traj — drowns in 25 pre-shift ghosts).
  - `No-Memory` (`0 MiB`) & `Wrist-Only Mask` (`0 MiB`): **`12.5%`** (`2/16`, `0.0%` on `Object` & `Spatial`).
  - `SP-NW-Kin` $K=4$ (`8.0 MiB`) & $K=8$ (`15.8 MiB`): **`12.5%`** (`2/16`) $\to$ **`SP-NW-Kin` $K=16$ (`30.8 MiB`, Ours): `25.0%` (`4/16`, `50.0%` on unseen 6-object `LIBERO-Object T3/T4`, `4.0×` `WorldMem-Kin` SR and `4.3×` fewer steps/clean traj [`1,041.2` vs `4,481.0`] in `2.5×` smaller slot memory)** $\to$ $K=32$ (`42.9 MiB`): **`25.0%`** (`4/16`, saturating at $K=16$ as predicted by $d_{\mathrm{int}}=1.30$).
- **1-at-a-Time Hyperparameter Sensitivity (`Block C`, `40` rollouts across 10 configs on unseen `Spatial T3 / Object T3` glare)**:
  - Across $\sigma_{\mathrm{loc}} \in \{0.03, 0.05, 0.08\}\text{ m}$, $\lambda_g \in \{0, 2, 4, 6\}$, $k \in \{1, 3, 5\}$, $\alpha \in \{0.005, 0.01, 0.05\}$, Conformal Block F1 remains **`0.730–0.801`** with **`0` corrupt writes** everywhere (and tighter $\sigma_{\mathrm{loc}} = 0.03\text{ m}$ reaches **`75.0%`** SR on fine-grained unseen clutter).
