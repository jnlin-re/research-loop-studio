# `node106` 单张 A100 (80GB) 跨线程联合实验协同公约

> **协同双方**
> - **Thread A（AutoResearch 双顶会闭环，`6e340320-a739-45c1-99d2-0c76ea966251`）**：`ICML 2027` 流式 WAM 闭式新息 RLS 推理 + `IEEE ICDCS 2027` 边云 DFMB 动态批调度
> - **Thread B（具身智能芯片分层基准，`e7dce8c1-1231-480a-a697-326ba154019e`）**：4 层 × 3 算法（共 12 算法）跨 `RTX 4090 / Jetson AGX / RISC-V SpacemiT K3` 性能与导出实验

---

## 1. 单卡默认配额与「显存不足临时借用第 2 张卡 · 强制标红告知」规则
- **常态硬约束**：两个线程日常**总共只能使用 1 张 A100**，统一固定绑定 **`CUDA_VISIBLE_DEVICES=0`（NUMA 0）**，严禁两边各自挑一张卡导致日常误占 2 张卡。
- **用户最新授权的显存溢出临时特批规则**：
  - **仅当单张 A100 (80GB) 显存确实装不下**（例如 Thread B 对 `EASG-27B` 做 BF16 校准/微调峰值 >80GB，或超大模型激活溢出）且 `GPU 1`（同属 NUMA 0）确认完全空闲时，允许通过 `enforce_single_a100_quota(allow_temp_second_gpu=True, temp_second_gpu_reason="...")` **临时借用第 2 张卡（`CUDA_VISIBLE_DEVICES=0,1`）**；
  - **🔴 强制标红汇报义务**：一旦触发临时第 2 张卡，脚本会自动写入 `/home/linjunnuo/.gpu_temp_2nd_card_audit.jsonl` 并输出红色告警，**触发线程必须在给用户的回复中用醒目红色/加粗警告框（如 `🔴【临时启用第 2 张 A100 告警】`）明确汇报借卡原因、卡号与占用时长，且该步完成后立即释放回单卡 `GPU 0`！**
  - 如需 >=3 张卡或长时间并行刷卡，仍须提前向用户申请。

## 2. 跨线程 GPU 0 互斥锁（防 OOM & 防 P99 延迟测速干扰）
- 锁文件：`/home/linjunnuo/.gpu0_experiment.lock`（Linux 内核级 `flock` 排他锁，进程退出或异常崩溃由内核自动释放，零死锁风险）
- 状态台账：`/home/linjunnuo/.gpu0_owner.json`（记录当前持锁线程、PID 与开始时间）
- **使用方式**：
  - Shell 一键排队持锁执行：
    ```bash
    flock /home/linjunnuo/.gpu0_experiment.lock env CUDA_VISIBLE_DEVICES=0 python your_script.py
    ```
  - Python 脚本内直接复用：`/home/linjunnuo/autoresearch-wam/bridges/single_gpu_guard.py` 中的 `enforce_single_a100_quota(owner_tag="...")`。
- **锁超时与原子分片约定**：统一支持 `GPU0_LOCK_TIMEOUT_SEC`（默认 `3600` 秒，`flock -w 3600`），重任务切分为 **单次持锁 ≤ 20 分钟** 的原子批次。
- **跨 NUMA 隔离纯 CPU 重型编译**：物理 `GPU 0` 与 `GPU 1` 位于 **`NUMA 0`**；任何无需持 GPU 锁的后台 C++ 重型编译（如 `Pinocchio / ProxSuite / OpenLoong / llama.cpp`）统一绑定至 **`NUMA 1`**（`numactl --cpunodebind=1 --membind=1 cmake --build . -j32`），零争抢 `NUMA 0` 内存带宽与 L3 Cache。

## 3. 目录隔离与缓存共享（省流量、免 `sudo`）
- 注意：`/data1` 与 `/data2` 当前属主为 `root:root (755)`，而 `/home/linjunnuo` 所在 NVMe SSD 拥有 **3.9 TB 可用空间**，无需 `sudo` 即可高速读写。
- **工作区严格隔离**（互不覆盖依赖版本）：
  - Thread A 工作区：`/home/linjunnuo/autoresearch-wam/`（独立 `.venv`）
  - Thread B 工作区：`/home/linjunnuo/embodied-chip-bench/`（独立 `.venv` / C++ build）
- **底层工具与模型缓存全局共享**（避免重复下载数 GB 的 PyTorch wheels 与 `LIBERO` / `Qwen` / `π₀.₅` 权重）：
  - `uv` 二进制：`/home/linjunnuo/.local/bin/uv`（已安装就绪）
  - Python Wheel 缓存：`/home/linjunnuo/.cache/uv`（建议配合国内镜像 `--index-url https://mirrors.aliyun.com/pypi/simple/`，实测百兆满速，海外 `download.pytorch.org` 在校园网限速严重）
  - HuggingFace 模型与数据集缓存：`export HF_HOME=/home/linjunnuo/.cache/huggingface`


---

## Overnight 4-GPU Window Addendum (Authorized 2026-12-09 02:36 CST -> Hard Stop 07:45 CST)
- **User Authorization**: Because GPUs 1, 2, 3 are idle overnight, both threads may utilize all 4 A100 GPUs until **07:45 CST (`23:45 UTC`)**, and **MUST terminate & release GPUs 1, 2, 3 cleanly before 08:00 CST** (`nvidia-smi` back to `4 MiB / 0%`).
- **Collision-Free Allocation (Per-GPU `flock`)**:
  - `GPU 0` (`/home/linjunnuo/.gpu0_experiment.lock`): `autoresearch-wam` (Round 1/2 LIBERO closed-loop) + daytime shared mutex.
  - `GPU 1` (`/home/linjunnuo/.gpu1_experiment.lock`): `autoresearch-wam` overnight parallel suite / theory verification.
  - `GPU 2` (`/home/linjunnuo/.gpu2_experiment.lock`): `autoresearch-wam` overnight parallel 5B Wan2.2 / ablation (shared via `flock` if sibling needs 2nd GPU).
  - `GPU 3` (`/home/linjunnuo/.gpu3_experiment.lock`): Dedicated to `embodied-chip-bench` (`L2-2 LingBot-VLA 2.0` real benchmark & 6-gate verification + overnight sweeps).
- **Hard Cutoff**: Every job on GPUs 1, 2, 3 MUST finish or be cleanly stopped before `2026-12-09 07:45 CST`. At `08:00 CST`, strictly revert to single-GPU `GPU 0` mutex protocol.
