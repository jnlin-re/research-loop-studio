#!/usr/bin/env python3
"""
ACL 2027 v3.9-ACL Definitive External Non-Circular, Google GAP & Symbolic-vs-Attention Closure Runner
=====================================================================================================
Runs inside `node106`'s Python 3.10 `.venv` (`libero 0.1.0`, `robosuite 1.4.1`, `mujoco 3.1.6`),
politely acquires single-A100 `GPU 0` (`enforce_single_a100_quota(owner_tag="research-acl2027-v39-noncircular")`),
spawns `PI05DiscourseClientV39` (`bridges/acl2027_pi05_discourse_server.py` in Python 3.12 `.venv_pi05`),
and executes 3 high-impact closure experiments (~8-10 minutes total on GPU 0) with atomic JSON
checkpointing to `/home/linjunnuo/research/outputs/a100_acl2027_v39_noncircular.json`:

  Part 1 (~1.5 min) — Zero-Shot External Third-Party Robotic Instruction Evaluation (`N = 210` 100%
                      External Human Instructions, STRICTLY FROZEN `parse_syntactic_v38` with SHA-256):
    - `160` external instructions from `/home/linjunnuo/research/LIBERO-PRO/libero_ood/ood_language.yaml`
      (`40` canonical UT Austin `LIBERO` tasks + `120` third-party OOD paraphrases, Zhou et al., 2025).
    - `50` external canonical task instructions from `RoboTwin 2.0`
      (`/home/linjunnuo/embodied-chip-bench/datasets/robotwin_lerobot_v21_50tasks/meta/tasks.jsonl`).
    - Evaluates 4 parsers zero-shot (`v35_regex`, `heuristic_clause_pos`, `qwen3_5_0_8b_zero_shot`,
      and `v38_acl_frozen_transducer` with verified SHA-256 hash), reporting Clause-Count & Execution-Order
      Exact Match (%), Strict Surface Clause EM (%), NP-Coordination Non-Over-Split Accuracy (%),
      Anaphor Span Recall (%), Latency (ms/query), and a complete honest non-circular error taxonomy.
    - Also evaluates 3-backbone coreference across all external anaphoric instructions (`N ~ 75` queries).

  Part 2 (~1.5 min) — Official Google `GAP` (`gap-test.tsv`, Webster et al., TACL 2018) Human Wikipedia
                      Coreference + Symbolic-vs-Attention Factorized Decomposition Across 3 Backbones:
    - Full `2,000`-passage `gap-test.tsv` transparent breakdown (`neither_true`, `both_true`,
      `cataphoric_single_gold`, and `causal_anaphoric_single_gold` `N = 1,371`) across 9 methods and
      3 frozen backbones (`PaliGemma-2B`, `PaliGemma-3B Base`, `Qwen3.5-0.8B`), reporting Exact Accuracy,
      Official GAP Overall / Masculine / Feminine F1, Gender Bias, and exact paired McNemar p-values.
    - Symbolic-vs-Attention Factorized Decomposition (`raw_with_bos`, `pure_sinkfree_no_symbolic`,
      `symbolic_uniform`, `symbolic_random`, `symbolic_recency`, `raw_cand_restricted`,
      `sinkfree_1hop_headcond`, `sinkfree_2hop_headcond`) on:
        (a) `heldout_240` (explicitly logging `pct_singleton_nominal_pool`),
        (b) `balanced_multi_core_60` (`30` counterfactual 3-clause pairs where `|Surviving BaseNPs| == 2`
            on 100.0% of items, locking `Uniform = Random = First-NP = Recency = 50.0%` exact!), and
        (c) `external_embodied_anaphora` (`LIBERO` + `LIBERO-PRO` + `RoboTwin 2.0`).

  Part 3 (~6 min)   — Closed-Loop MuJoCo `F6` Counterfactual Dual-Core-Container Selection Suite
                      (`N = 12` Paired 2x2 Factorial Episodes x `5` Methods = `60` Rollouts):
    - Tests `killer_clause_split`, `clause_split_recency_sub` (ceiling <= 50%), `v39_symbolic_random`
      (seeded uniform random choice over the 2 surviving X-bar + Principle-B core NPs),
      `v39_pali_text_sub`, and `v39_acl_ours` in real MuJoCo tabletop physics where BOTH `top_drawer`
      and `flat_stove` are articulated before Clause 3 (`"put the bowl inside it"` vs `"put the bowl on it"`).
"""
from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import resource

    _soft_nofile, _hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _soft_nofile < 65535:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65535, _hard_nofile), _hard_nofile))
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import yaml
import run_acl2027_pi05_libero_discourse_a100 as base
import run_acl2027_v38_closure_a100 as v38

DEFAULT_V39_OUTPUT = "/home/linjunnuo/research/outputs/a100_acl2027_v39_noncircular.json"
DEFAULT_V39_BDDL_TMP_DIR = "/tmp/acl2027_v39_bddl"
DEFAULT_LIBERO_PRO_YAML = "/home/linjunnuo/research/LIBERO-PRO/libero_ood/ood_language.yaml"
DEFAULT_ROBOTWIN_META_DIR = (
    "/home/linjunnuo/embodied-chip-bench/datasets/robotwin_lerobot_v21_50tasks/meta"
)
DEFAULT_GAP_TSV = "/home/linjunnuo/research/datasets_external/gap-test.tsv"

F6_METHODS: Tuple[str, ...] = (
    "killer_clause_split",
    "clause_split_recency_sub",
    "v39_symbolic_random",
    "v39_pali_text_sub",
    "v39_acl_ours",
)

F6_BASELINES: Tuple[str, ...] = (
    "killer_clause_split",
    "clause_split_recency_sub",
    "v39_symbolic_random",
    "v39_pali_text_sub",
)


# ---------------------------------------------------------------------------
# Extended Unix-Socket RPC Client for v3.9 Server Additions
# ---------------------------------------------------------------------------
class PI05DiscourseClientV39(v38.PI05DiscourseClientV38):
    def eval_external_transducer(
        self,
        sentences: Sequence[str],
        run_qwen: bool = True,
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "cmd": "eval_external_transducer",
                "sentences": list(sentences),
                "run_qwen": bool(run_qwen),
            }
        )

    def eval_factorized_coref(
        self,
        datasets: Dict[str, Sequence[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "cmd": "eval_factorized_coref",
                "datasets": {k: list(v) for k, v in datasets.items()},
            }
        )

    def eval_gap_benchmark(
        self,
        gap_tsv_path: str = DEFAULT_GAP_TSV,
        batch_size: int = 16,
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "cmd": "eval_gap_benchmark",
                "gap_tsv_path": str(gap_tsv_path),
                "batch_size": int(batch_size),
            }
        )


# ---------------------------------------------------------------------------
# Part 1: External Third-Party Dataset Loader & Deterministic Ground-Truth Builder
# (160 LIBERO + LIBERO-PRO OOD + 50 RoboTwin 2.0 Canonical Tasks = 210 External Instructions)
# ---------------------------------------------------------------------------
_UNICODE_NORM = str.maketrans(
    {
        "\u2019": "'",
        "\u2018": "'",
        "\u02bc": "'",
        "\u2032": "'",
        "`": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)


def _norm_ascii(s: str) -> str:
    return " ".join(s.translate(_UNICODE_NORM).strip().strip(".;!?").split())


def _extract_spatial_bowl_antecedent(clause0: str) -> str:
    """Extract the bowl NP (`the black bowl` or `bowl`) from LIBERO-Spatial / Object Clause 1."""
    low = clause0.lower()
    if "the black bowl" in low:
        return "the black bowl"
    if "black bowl" in low:
        return "black bowl"
    if "the bowl" in low:
        return "the bowl"
    return "bowl"


def load_external_210_instructions(
    libero_pro_yaml_path: str = DEFAULT_LIBERO_PRO_YAML,
    robotwin_meta_dir: str = DEFAULT_ROBOTWIN_META_DIR,
) -> List[Dict[str, Any]]:
    """
    Load all `210` external third-party human robotic instructions (`160` LIBERO + LIBERO-PRO OOD
    and `50` RoboTwin 2.0 canonical tasks) and construct deterministic structural ground-truth
    (`gt_clauses`, `gt_alt_clauses`, `has_np_coordination`, `has_temporal_inversion`, `gt_anaphors`)
    purely from the canonical benchmark task definitions.
    """
    yaml_path = Path(libero_pro_yaml_path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"LIBERO-PRO ood_language.yaml not found: {yaml_path}")

    ood_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    items: List[Dict[str, Any]] = []

    # ---- 1. 160 Instructions from LIBERO (40 canonical) + LIBERO-PRO (120 third-party paraphrases) ----
    for suite_name in ("libero_goal", "libero_spatial", "libero_10", "libero_object"):
        suite_tasks = ood_data.get(suite_name, {})
        for task_key, raw_paras in suite_tasks.items():
            clean_key = re.sub(r"^[A-Z_]+SCENE\d+_", "", task_key)
            canon_sent = clean_key.replace("_", " ")
            entries: List[Tuple[str, str]] = [("libero_canonical", canon_sent)]
            for p_idx, p_val in enumerate(raw_paras):
                if isinstance(p_val, dict):
                    # Unquoted YAML colon line: `set mugs: white on left plate, yellow-white on right plate`
                    k_d, v_d = next(iter(p_val.items()))
                    p_str = f"{k_d}: {v_d}"
                else:
                    p_str = str(p_val)
                entries.append((f"libero_pro_ood_{p_idx}", p_str))

            for variant_tag, raw_sent in entries:
                s_clean = _norm_ascii(raw_sent)
                low = s_clean.lower()
                gt_clauses: List[str]
                gt_alt_clauses: List[List[str]] = []
                gt_anaphors: List[Dict[str, Any]] = []
                has_temp_inv = False
                has_np_coord = False

                # Check NP-internal / Adjective-internal "and"
                if any(
                    pat in low
                    for pat in (
                        "between the plate and the ramekin",
                        "between plate and ramekin",
                        "yellow and white mug",
                        "alphabet soup and the cream cheese box",
                        "alphabet soup and cream cheese box",
                        "soup and cream cheese box",
                        "cream cheese box and alphabet soup",
                        "alphabet soup and the tomato sauce",
                        "alphabet soup and tomato sauce",
                        "tomato sauce and alphabet soup",
                        "cream cheese box and the butter",
                        "cream cheese box and butter",
                        "butter and cream cheese box",
                    )
                ):
                    has_np_coord = True

                # Objective task-level structural ground truth
                if clean_key == "open_the_top_drawer_and_put_the_bowl_inside":
                    if " after " in low:
                        has_temp_inv = True
                        lhs, rhs = [x.strip() for x in re.split(r"\s+after\s+", s_clean, maxsplit=1, flags=re.I)]
                        gt_clauses = [rhs, lhs]
                        rhs_imp = re.sub(r"^opening\b", "open", rhs, flags=re.I)
                        gt_alt_clauses = [
                            [rhs_imp, lhs],
                            ["open the top drawer", lhs],
                        ]
                        gt_anaphors = [{"clause_k": 0, "anaphor": "it", "antecedent": "the top drawer"}]
                    else:
                        c1, c2 = [x.strip() for x in re.split(r"\s+and\s+", s_clean, maxsplit=1, flags=re.I)]
                        gt_clauses = [c1, c2]
                        if re.search(r"\bit\b", c2, flags=re.I):
                            gt_anaphors = [{"clause_k": 1, "anaphor": "it", "antecedent": "top drawer"}]
                        elif re.search(r"\binside$", c2, flags=re.I):
                            gt_anaphors = [{"clause_k": 1, "anaphor": "inside", "antecedent": "top drawer"}]
                elif suite_name == "libero_goal":
                    gt_clauses = [s_clean]
                elif suite_name in ("libero_spatial", "libero_object"):
                    # Split on clause-level `and <action_verb>` (not `between ... plate and [the] ramekin`)
                    m_sp = re.search(
                        r"\s+and\s+(?=(?:place|put|set|move|drop)\b)",
                        s_clean,
                        flags=re.IGNORECASE,
                    )
                    if m_sp:
                        c1 = s_clean[: m_sp.start()].strip()
                        c2 = s_clean[m_sp.end() :].strip()
                        gt_clauses = [c1, c2]
                        if re.search(r"\bit\b", c2, flags=re.I):
                            if suite_name == "libero_spatial":
                                ant = _extract_spatial_bowl_antecedent(c1)
                            else:
                                ant = re.sub(r"^(?:pick\s+up|pick|grab|lift|take)\s+", "", c1, flags=re.I).strip()
                            gt_anaphors = [{"clause_k": 1, "anaphor": "it", "antecedent": ant}]
                    else:
                        gt_clauses = [s_clean]
                else:
                    # `libero_10` 10 canonical task keys
                    if clean_key == "turn_on_the_stove_and_put_the_moka_pot_on_it":
                        c1, c2 = [x.strip() for x in re.split(r"\s+and\s+", s_clean, maxsplit=1, flags=re.I)]
                        gt_clauses = [c1, c2]
                        if re.search(r"\bit\b", c2, flags=re.I):
                            gt_anaphors = [{"clause_k": 1, "anaphor": "it", "antecedent": "stove"}]
                        elif re.search(r"\bthere\b", c2, flags=re.I):
                            gt_anaphors = [{"clause_k": 1, "anaphor": "there", "antecedent": "stove"}]
                    elif clean_key == "put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it":
                        c1, c2 = [x.strip() for x in re.split(r"\s+and\s+", s_clean, maxsplit=1, flags=re.I)]
                        gt_clauses = [c1, c2]
                        if re.search(r"\bit\b", c2, flags=re.I):
                            gt_anaphors = [{"clause_k": 1, "anaphor": "it", "antecedent": "bottom drawer"}]
                    elif clean_key == "put_the_yellow_and_white_mug_in_the_microwave_and_close_it":
                        if " then " in low:
                            c1, c2 = [x.strip() for x in re.split(r"\s+then\s+", s_clean, maxsplit=1, flags=re.I)]
                        else:
                            c1, c2 = [
                                x.strip()
                                for x in re.split(r"\s+and\s+(?=(?:close|shut)\b)", s_clean, maxsplit=1, flags=re.I)
                            ]
                        gt_clauses = [c1, c2]
                        if re.search(r"\bit\b", c2, flags=re.I):
                            gt_anaphors = [{"clause_k": 1, "anaphor": "it", "antecedent": "microwave"}]
                    elif clean_key in (
                        "put_both_moka_pots_on_the_stove",
                        "put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
                        "put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
                        "put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
                    ):
                        gt_clauses = [s_clean]
                    elif clean_key == "put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate":
                        if ":" in s_clean:
                            # `set mugs: white on left plate, yellow-white on right plate`
                            gt_clauses = ["set white mug on left plate", "set yellow-white mug on right plate"]
                            gt_alt_clauses = [["white on left plate", "yellow-white on right plate"]]
                        elif " and put " in low:
                            m_p = re.search(r"\s+and\s+(?=put\b)", s_clean, flags=re.I)
                            assert m_p is not None
                            gt_clauses = [s_clean[: m_p.start()].strip(), s_clean[m_p.end() :].strip()]
                        else:
                            # VP gapping: `place white mug on left plate and yellow-white mug on right plate`
                            c1, c2_gap = [x.strip() for x in re.split(r"\s+and\s+", s_clean, maxsplit=1, flags=re.I)]
                            v_head = c1.split()[0]
                            gt_clauses = [c1, c2_gap]
                            gt_alt_clauses = [[c1, f"{v_head} {c2_gap}"]]
                            if re.search(r"\bone\b", c2_gap, flags=re.I):
                                gt_anaphors = [{"clause_k": 1, "anaphor": "one", "antecedent": "plate"}]
                    elif clean_key == "put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate":
                        if " and put " in low:
                            m_p = re.search(r"\s+and\s+(?=put\b)", s_clean, flags=re.I)
                            assert m_p is not None
                            gt_clauses = [s_clean[: m_p.start()].strip(), s_clean[m_p.end() :].strip()]
                        else:
                            c1, c2_gap = [x.strip() for x in re.split(r"\s+and\s+", s_clean, maxsplit=1, flags=re.I)]
                            v_head = c1.split()[0]
                            gt_clauses = [c1, c2_gap]
                            gt_alt_clauses = [[c1, f"{v_head} {c2_gap}"]]
                            if re.search(r"\bits\b", c2_gap, flags=re.I):
                                gt_anaphors = [{"clause_k": 1, "anaphor": "its", "antecedent": "plate"}]
                    elif clean_key == "pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy":
                        if " and " in low:
                            c1, c2 = [x.strip() for x in re.split(r"\s+and\s+", s_clean, maxsplit=1, flags=re.I)]
                            gt_clauses = [c1, c2]
                            if re.search(r"\bit\b", c2, flags=re.I):
                                gt_anaphors = [{"clause_k": 1, "anaphor": "it", "antecedent": "the book"}]
                        else:
                            gt_clauses = [s_clean]
                    else:
                        gt_clauses = [s_clean]

                source_group = "libero_canonical" if variant_tag == "libero_canonical" else "libero_pro_ood"
                items.append(
                    {
                        "id": f"EXT_L_{len(items) + 1:03d}",
                        "source_group": source_group,
                        "suite": suite_name,
                        "task_key": task_key,
                        "variant": variant_tag,
                        "category": f"{source_group}_{suite_name}",
                        "sentence": raw_sent,
                        "gt_clauses": gt_clauses,
                        "gt_alt_clauses": gt_alt_clauses,
                        "gt_safety": [],
                        "has_np_coordination": has_np_coord,
                        "has_temporal_inversion": has_temp_inv,
                        "gt_anaphors": gt_anaphors,
                    }
                )

    assert len(items) == 160, f"Expected 160 LIBERO+LIBERO-PRO instructions, got {len(items)}"

    # ---- 2. 50 Canonical Instructions from RoboTwin 2.0 (`robotwin_lerobot_v21_50tasks`) ----
    meta_dir = Path(robotwin_meta_dir)
    tasks_jsonl = meta_dir / "tasks.jsonl"
    episodes_jsonl = meta_dir / "episodes.jsonl"
    sel_json = meta_dir.parent / "selected_episodes.json"
    if not tasks_jsonl.is_file():
        raise FileNotFoundError(f"RoboTwin tasks.jsonl not found: {tasks_jsonl}")

    rt_50_sentences: List[str] = []
    if sel_json.is_file() and episodes_jsonl.is_file():
        sel_ids = json.loads(sel_json.read_text(encoding="utf-8"))
        ep_map: Dict[int, str] = {}
        with episodes_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    ep_map[int(obj["episode_index"])] = str(obj["tasks"][0])
        rt_50_sentences = [ep_map[int(eid)] for eid in sel_ids[:50]]
    else:
        all_t = [json.loads(l)["task"] for l in tasks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        step_stride = max(1, len(all_t) // 50)
        rt_50_sentences = [all_t[i * step_stride] for i in range(50)]

    assert len(rt_50_sentences) == 50, f"Expected 50 RoboTwin 2.0 tasks, got {len(rt_50_sentences)}"

    # Objective ground-truth clause structure & coreference annotations for the 50 canonical RoboTwin 2.0 tasks
    rt_specs: Dict[int, Dict[str, Any]] = {
        0: {"clauses": ["Take the green bottle with indented base from the table", "keep upright"]},
        1: {"clauses": ["Move the red block using the left arm"]},
        2: {"clauses": ["Use the left arm to open the silver laptop with foldable parts"], "alt": [["open the silver laptop with foldable parts"]]},
        3: {
            "clauses": [
                "Lift the white part with orange edges hamburg and the Handheld fries pack bright red color",
                "position them on the plastic tray with shiny texture",
            ],
            "np_coord": True,
            "anaphors": [{"clause_k": 1, "anaphor": "them", "antecedent": "hamburg"}],
        },
        4: {
            "clauses": [
                "Lift the blue and white playingcards packaging",
                "drop it in the basket for holding items",
                "slightly relocate the basket for holding items",
            ],
            "np_coord": True,
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "playingcards packaging"}],
        },
        5: {
            "clauses": ["Use the left arm to pick the smooth surface paymentsign", "turn it towards you"],
            "alt": [["pick the smooth surface paymentsign", "turn it towards you"]],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "paymentsign"}],
        },
        6: {"clauses": ["Position the red cylindrical seal over Red", "stamp"]},
        7: {"clauses": ["Take the hammer with claw-shaped end", "hammer the block"]},
        8: {
            "clauses": ["Hold the metal head microphone", "deliver it to another side"],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "microphone"}],
        },
        9: {"clauses": ["Pull the handle to open the microwave"]},
        10: {
            "clauses": [
                "Place the can with rounded cylindrical shape in the rectangular yellow basket",
                "lift the rectangular yellow basket",
            ]
        },
        11: {
            "clauses": [
                "With the right arm, secure the rounded top mouse with glossy logo",
                "release it on the electronicscale portable",
            ],
            "alt": [["secure the rounded top mouse with glossy logo", "release it on the electronicscale portable"]],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "mouse"}],
        },
        12: {
            "clauses": [
                "Pick the smooth black scanner with blue stripe",
                "grab the small tea box with gold patterns",
                "scan it with the smooth black scanner with blue stripe",
            ],
            "anaphors": [{"clause_k": 2, "anaphor": "it", "antecedent": "small tea box"}],
        },
        13: {
            "clauses": ["Tap the flat switch to engage it"],
            "anaphors": [{"clause_k": 0, "anaphor": "it", "antecedent": "flat switch"}],
        },
        14: {
            "clauses": [
                "Grab red block using the left arm, green block with the right arm, and blue block with the left arm",
                "aligning them consecutively in a row",
            ],
            "alt": [[
                "Grab red block using the left arm, green block with the right arm, and blue block with the left arm",
                "align them consecutively in a row",
            ]],
            "np_coord": True,
            "anaphors": [{"clause_k": 1, "anaphor": "them", "antecedent": "block"}],
        },
        15: {
            "clauses": [
                "With the left arm, grab the cylindrical black mug",
                "spin it",
                "place it down",
                "use the right arm to hang it on the smooth rack",
            ],
            "alt": [[
                "grab the cylindrical black mug",
                "spin it",
                "place it down",
                "hang it on the smooth rack",
            ]],
            "anaphors": [
                {"clause_k": 1, "anaphor": "it", "antecedent": "cylindrical black mug"},
                {"clause_k": 2, "anaphor": "it", "antecedent": "cylindrical black mug"},
                {"clause_k": 3, "anaphor": "it", "antecedent": "cylindrical black mug"},
            ],
        },
        16: {
            "clauses": [
                "With both arms, pick up the smooth brown bottle with green label",
                "the white and blue bottle",
            ],
            "alt": [
                ["pick up the smooth brown bottle with green label", "pick up the white and blue bottle"],
                ["With both arms, pick up the smooth brown bottle with green label", "pick up the white and blue bottle"],
            ],
            "np_coord": True,
        },
        17: {
            "clauses": [
                "Place the red can into the blue box for storing things",
                "lift the red green beverage can",
                "set it into the blue box for storing things",
            ],
            "anaphors": [{"clause_k": 2, "anaphor": "it", "antecedent": "red green beverage can"}],
        },
        18: {"clauses": ["Place the mouse with sleek design precisely on the smooth brown displaystand"]},
        19: {
            "clauses": ["Grab", "shake the handheld brown bottle with white lid using the left arm"],
            "alt": [[
                "Grab the handheld brown bottle with white lid using the left arm",
                "shake the handheld brown bottle with white lid using the left arm",
            ]],
        },
        20: {
            "clauses": [
                "Center large block, medium block, small block with the right arm, the left arm, and the right arm following size order"
            ],
            "np_coord": True,
        },
        21: {"clauses": ["Raise the medium kitchenpot made of metal using both arms"]},
        22: {
            "clauses": ["Grasp the plastic drink bottle and the handheld green bottle at the same time"],
            "np_coord": True,
        },
        23: {"clauses": ["Position the smooth gray bowl to lower the container on the dish plate"]},
        24: {"clauses": ["Take the phone with metallic body to the curved phonestand with phone slot"]},
        25: {
            "clauses": ["Lift the plastic bottle with printed label", "shake it horizontally"],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "plastic bottle"}],
        },
        26: {
            "clauses": ["Use the right arm to press the center top of the compact alarm-clock"],
            "alt": [["press the center top of the compact alarm-clock"]],
        },
        27: {"clauses": ["Take the cylindrical sauce can to the kitchenpot with smooth metallic lid using the right arm"]},
        28: {"clauses": ["Set the toycar with rounded compact shape to the left of the silver phone with black screen"]},
        29: {
            "clauses": [
                "Pick two the shoe for walking",
                "ensure tips facing left",
                "position in the bright orange shoe-box",
            ]
        },
        30: {
            "clauses": ["Take the rubber-soled black-striped shoe from the table", "put it on the mat"],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "shoe"}],
        },
        31: {
            "clauses": [
                "Bring red block, green block, and blue block to the middle",
                "Stack green block onto red block",
                "blue block onto green block",
            ],
            "alt": [[
                "Bring red block, green block, and blue block to the middle",
                "Stack green block onto red block",
                "Stack blue block onto green block",
            ]],
            "np_coord": True,
        },
        32: {"clauses": ["Click the top center of the small desk bell for tapping on table"]},
        33: {
            "clauses": ["Move the white bottle with ridged orange lid", "position it on the pad"],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "white bottle"}],
        },
        34: {"clauses": ["Position the metallic stapler with blue cover to the right of the simple woodenblock with slots"]},
        35: {
            "clauses": ["Grab the light blue plastic cup", "place it over the coaster with circular shape"],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "light blue plastic cup"}],
        },
        36: {
            "clauses": ["Use one arm the right arm to press the stapler with smooth blue finish"],
            "alt": [["press the stapler with smooth blue finish"]],
        },
        37: {
            "clauses": ["Position red block at the center", "stack green block above it"],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "red block"}],
        },
        38: {"clauses": ["Hold the smooth plastic tabletrashbin", "dump balls in big bin"]},
        39: {
            "clauses": ["Pick up the playingcards pack with blue top with the left arm", "place it outward"],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "playingcards pack"}],
        },
        40: {
            "clauses": [
                "Simultaneously grab the round bread with crusty texture and the smooth loaf with rounded edges using the dual arm",
                "drop them in the basket for carrying bread beige",
            ],
            "np_coord": True,
            "anaphors": [{"clause_k": 1, "anaphor": "them", "antecedent": "bread"}],
        },
        41: {"clauses": ["Set the white fan onto the Silver colored mat, oriented towards the robot"]},
        42: {
            "clauses": [
                "Carefully grab the smooth yellow bottle with ridged cap, the bottle with turquoise cap, and the hand-sized drinking bottle",
                "position them in the dustbin with white inner bag",
            ],
            "alt": [[
                "grab the smooth yellow bottle with ridged cap, the bottle with turquoise cap, and the hand-sized drinking bottle",
                "position them in the dustbin with white inner bag",
            ]],
            "np_coord": True,
            "anaphors": [{"clause_k": 1, "anaphor": "them", "antecedent": "bottle"}],
        },
        43: {
            "clauses": ["Take the bowl with shiny texture", "stack them from bottom to top"],
            "anaphors": [{"clause_k": 1, "anaphor": "them", "antecedent": "bowl"}],
        },
        44: {
            "clauses": ["Lift the wooden rolling tool from its place on the table"],
            "anaphors": [{"clause_k": 0, "anaphor": "its", "antecedent": "wooden rolling tool"}],
        },
        45: {"clauses": ["Set the stapler with silver staple tray on the Gray mat with the left arm"]},
        46: {
            "clauses": ["Take the soft brown bread", "place it inside the dark gray skillet"],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "soft brown bread"}],
        },
        47: {
            "clauses": [
                "Use the left arm to grab the gray mouse with smooth surface",
                "position it onto the Gray mat",
            ],
            "alt": [["grab the gray mouse with smooth surface", "position it onto the Gray mat"]],
            "anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "gray mouse"}],
        },
        48: {
            "clauses": [
                "sliding it open",
                "Place the rubikscube with orange sides into the drawer of the cabinet with metal reinforcements",
            ],
            "alt": [
                [
                    "slide it open",
                    "Place the rubikscube with orange sides into the drawer of the cabinet with metal reinforcements",
                ],
                [
                    "slide open the drawer",
                    "Place the rubikscube with orange sides into the drawer of the cabinet with metal reinforcements",
                ],
            ],
            "temp_inv": True,
            "anaphors": [{"clause_k": 0, "anaphor": "it", "antecedent": "drawer"}],
        },
        49: {
            "clauses": [
                "Place the dark inside bowl light blue outside down",
                "set the medium-sized bowl for holding food on top of the dark inside bowl light blue outside",
            ]
        },
    }

    for rt_idx, rt_sent in enumerate(rt_50_sentences):
        sp = rt_specs[rt_idx]
        items.append(
            {
                "id": f"EXT_RT_{rt_idx + 1:02d}",
                "source_group": "robotwin_2_0",
                "suite": "robotwin_lerobot_v21_50tasks",
                "task_key": f"robotwin_task_{rt_idx:02d}",
                "variant": "canonical",
                "category": "robotwin_2_0_canonical",
                "sentence": rt_sent,
                "gt_clauses": sp["clauses"],
                "gt_alt_clauses": sp.get("alt", []),
                "gt_safety": [],
                "has_np_coordination": bool(sp.get("np_coord", False)),
                "has_temporal_inversion": bool(sp.get("temp_inv", False)),
                "gt_anaphors": sp.get("anaphors", []),
            }
        )

    assert len(items) == 210, f"Expected 210 external instructions, got {len(items)}"
    return items


def _classify_frozen_v38_external_miss(item: Dict[str, Any], pred_clauses: Sequence[str]) -> str:
    """Transparent linguistic error taxonomy classifier for zero-shot frozen `v3.8` misses."""
    low = _norm_ascii(item["sentence"]).lower()
    if "." in item["sentence"].strip()[:-1]:
        return "multi_sentence_period_boundary_plus_vp_gapping"
    if re.search(r"\bgrab\s+and\s+shake\b", low):
        return "right_node_raising_shared_np_plus_oov_verb"
    for oov_v in ("ignite", "stamp", "hammer", "deliver", "secure", "scan", "shake", "ensure", "dump"):
        if re.search(rf"\b{oov_v}\b", low):
            return f"out_of_closed_class_domain_verb ({oov_v})"
    if ":" in low or len(pred_clauses) < len(item["gt_clauses"]):
        return "vp_gapping_or_verb_ellipsis"
    return "clause_boundary_or_modifier_attachment_mismatch"


def _clause_sequence_order_match(
    pred_clauses: Sequence[str],
    gt_clauses: Sequence[str],
    gt_alt_clauses: Sequence[Sequence[str]],
) -> Tuple[bool, float]:
    """
    Evaluate Clause-Count & Execution-Order Exact Match (fair across both deterministic span
    parsers and zero-shot generative LLM parsers that normalize gerunds or restore elided verbs).
    """
    candidates = [list(gt_clauses)] + [list(alt) for alt in gt_alt_clauses]
    best_em = False
    best_f1 = 0.0
    for cand in candidates:
        strict_em, f1_val = base._ordered_clause_f1(list(pred_clauses), cand)
        best_f1 = max(best_f1, float(f1_val))
        if strict_em:
            best_em = True
            break
        if len(pred_clauses) == len(cand) and len(cand) > 0:
            per_clause_ok = True
            for pc, gc_str in zip(pred_clauses, cand):
                _, sub_f1 = base._ordered_clause_f1([pc], [gc_str])
                if sub_f1 < 0.72:
                    per_clause_ok = False
                    break
            if per_clause_ok:
                best_em = True
                break
    return best_em, best_f1


def grade_external_parser(
    records: Sequence[Dict[str, Any]],
    gold_items: Sequence[Dict[str, Any]],
    parser_key: str,
) -> Dict[str, Any]:
    order_ems: List[bool] = []
    strict_ems: List[bool] = []
    f1_scores: List[float] = []
    np_coord_no_oversplit: List[bool] = []
    np_coord_ok: List[bool] = []
    temp_inv_ok: List[bool] = []
    lat_ms: List[float] = []
    by_source: Dict[str, List[bool]] = {}

    for rec, item in zip(records, gold_items):
        p_out = rec[parser_key]
        pred_c = p_out["clauses"]
        gt_c = item["gt_clauses"]
        gt_alt = item.get("gt_alt_clauses", [])

        ord_em, best_f1 = _clause_sequence_order_match(pred_c, gt_c, gt_alt)
        st_em, _ = base._ordered_clause_f1(pred_c, gt_c)

        order_ems.append(bool(ord_em))
        strict_ems.append(bool(st_em))
        f1_scores.append(float(best_f1))
        lat_ms.append(float(p_out.get("latency_ms", 0.0)))
        by_source.setdefault(item["source_group"], []).append(bool(ord_em))

        if item.get("has_np_coordination"):
            # Pure non-over-split check: parser must NOT split NP-internal "and" into extra clauses
            np_coord_no_oversplit.append(bool(len(pred_c) <= len(gt_c)))
            np_coord_ok.append(bool(len(pred_c) <= len(gt_c) and ord_em))
        if item.get("has_temporal_inversion"):
            temp_inv_ok.append(bool(ord_em))

    lib_comb = by_source.get("libero_canonical", []) + by_source.get("libero_pro_ood", [])
    return {
        "num_instructions": len(gold_items),
        "clause_count_and_order_em_pct": round(100.0 * float(np.mean(order_ems)), 2),
        "strict_surface_clause_em_pct": round(100.0 * float(np.mean(strict_ems)), 2),
        "clause_token_f1": round(float(np.mean(f1_scores)), 4),
        "np_coord_non_oversplit_accuracy_pct": (
            round(100.0 * float(np.mean(np_coord_no_oversplit)), 2) if np_coord_no_oversplit else None
        ),
        "np_coord_joint_order_em_pct": (
            round(100.0 * float(np.mean(np_coord_ok)), 2) if np_coord_ok else None
        ),
        "num_np_coord_items": len(np_coord_ok),
        "temporal_inversion_em_pct": (
            round(100.0 * float(np.mean(temp_inv_ok)), 2) if temp_inv_ok else None
        ),
        "num_temporal_inversion_items": len(temp_inv_ok),
        "by_source_clause_order_em_pct": {
            "libero_canonical_N40": round(100.0 * float(np.mean(by_source.get("libero_canonical", [0.0]))), 2),
            "libero_pro_ood_N120": round(100.0 * float(np.mean(by_source.get("libero_pro_ood", [0.0]))), 2),
            "libero_combined_N160": round(100.0 * float(np.mean(lib_comb)), 2) if lib_comb else 0.0,
            "robotwin_2_0_N50": round(100.0 * float(np.mean(by_source.get("robotwin_2_0", [0.0]))), 2),
        },
        "mean_latency_ms_per_query": round(float(np.mean(lat_ms)), 3) if lat_ms else 0.0,
        "p95_latency_ms_per_query": round(float(np.percentile(lat_ms, 95)), 3) if lat_ms else 0.0,
        "order_hits_vector": order_ems,
    }


def run_part1_external_evaluation(
    client: PI05DiscourseClientV39,
    external_210: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    print(
        "\n================ [PART 1: ZERO-SHOT EXTERNAL 210-INSTRUCTION EVALUATION (100% FROZEN v3.8)] ================",
        flush=True,
    )
    t0 = time.perf_counter()
    resp = client.eval_external_transducer(
        sentences=[it["sentence"] for it in external_210],
        run_qwen=True,
    )
    sha256_hash = resp["parse_syntactic_v38_sha256"]
    frozen_ok = bool(resp["is_100pct_frozen_verified"])
    print(
        f"  [Anti-Circularity Verification] parse_syntactic_v38 SHA-256 = {sha256_hash} "
        f"(100% Frozen Match = {frozen_ok})",
        flush=True,
    )
    if not frozen_ok:
        raise RuntimeError(
            f"CRITICAL ANTI-CIRCULARITY VIOLATION: parse_syntactic_v38 SHA-256 {sha256_hash} "
            f"!= expected {resp['expected_frozen_sha256']}!"
        )

    records = resp["records"]
    parser_keys = (
        "v35_regex",
        "heuristic_clause_pos",
        "qwen3_5_0_8b_zero_shot",
        "v38_acl_transducer",
    )
    summaries: Dict[str, Any] = {}
    hit_vecs: Dict[str, List[bool]] = {}
    for pk in parser_keys:
        graded = grade_external_parser(records, external_210, pk)
        hit_vecs[pk] = graded.pop("order_hits_vector")
        out_label = "v38_acl_frozen_transducer" if pk == "v38_acl_transducer" else pk
        summaries[out_label] = graded
        hit_vecs[out_label] = hit_vecs[pk]

    # Compute Anaphor Span Recall (%) & Honest Error Taxonomy for frozen v3.8
    total_gt_anaphors = 0
    recalled_anaphors = 0
    error_taxonomy_counts: Dict[str, int] = {}
    missed_examples: List[Dict[str, Any]] = []

    for rec, item, hit_38 in zip(records, external_210, hit_vecs["v38_acl_frozen_transducer"]):
        det_flat = [x.lower() for x in rec["v38_acl_transducer"].get("detected_anaphors_flat", [])]
        det_pool = list(det_flat)
        for gt_a in item.get("gt_anaphors", []):
            total_gt_anaphors += 1
            target_ana = gt_a["anaphor"].lower().strip()
            if target_ana in det_pool:
                recalled_anaphors += 1
                det_pool.remove(target_ana)
        if not hit_38:
            pred_c38 = rec["v38_acl_transducer"]["clauses"]
            cause = _classify_frozen_v38_external_miss(item, pred_c38)
            error_taxonomy_counts[cause] = error_taxonomy_counts.get(cause, 0) + 1
            missed_examples.append(
                {
                    "id": item["id"],
                    "source_group": item["source_group"],
                    "sentence": item["sentence"],
                    "gt_clauses": item["gt_clauses"],
                    "v38_predicted_clauses": pred_c38,
                    "linguistic_cause": cause,
                }
            )

    anaphor_recall_pct = (
        round(100.0 * float(recalled_anaphors) / float(total_gt_anaphors), 2)
        if total_gt_anaphors > 0
        else 100.0
    )
    summaries["v38_acl_frozen_transducer"]["anaphor_span_recall_pct"] = anaphor_recall_pct
    summaries["v38_acl_frozen_transducer"]["anaphor_spans_recalled"] = recalled_anaphors
    summaries["v38_acl_frozen_transducer"]["anaphor_spans_total"] = total_gt_anaphors

    pvals = {
        bk: base.mcnemar_exact_p(hit_vecs["v38_acl_frozen_transducer"], hit_vecs[bk])
        for bk in ("v35_regex", "heuristic_clause_pos", "qwen3_5_0_8b_zero_shot")
    }
    summaries["v38_acl_frozen_transducer"]["mcnemar_exact_p_vs_baselines"] = pvals
    summaries["v38_acl_frozen_transducer"]["mcnemar_holm_p_vs_baselines"] = base.holm_bonferroni(pvals)

    for pk_out in ("v35_regex", "heuristic_clause_pos", "qwen3_5_0_8b_zero_shot", "v38_acl_frozen_transducer"):
        s = summaries[pk_out]
        bs = s["by_source_clause_order_em_pct"]
        print(
            f"  [External N=210 | {pk_out:26s}] OrderEM={s['clause_count_and_order_em_pct']:5.1f}% "
            f"(LIBERO-40={bs['libero_canonical_N40']:5.1f}%, LIBERO-PRO-120={bs['libero_pro_ood_N120']:5.1f}%, "
            f"RoboTwin-50={bs['robotwin_2_0_N50']:5.1f}%) | "
            f"NPCoord={s['np_coord_non_oversplit_accuracy_pct']}% | "
            f"Latency={s['mean_latency_ms_per_query']:.2f} ms",
            flush=True,
        )
    print(
        f"  [External Frozen v3.8 Anaphor Recall] {recalled_anaphors}/{total_gt_anaphors} = {anaphor_recall_pct:.1f}% | "
        f"Transparent Misses = {len(missed_examples)}/210 ({error_taxonomy_counts})",
        flush=True,
    )

    return {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "anti_circularity_proof": {
            "parse_syntactic_v38_sha256": sha256_hash,
            "expected_v38_sha256": resp["expected_frozen_sha256"],
            "is_100pct_frozen_zero_grammar_edits": frozen_ok,
            "external_sources": [
                DEFAULT_LIBERO_PRO_YAML,
                str(Path(DEFAULT_ROBOTWIN_META_DIR) / "tasks.jsonl"),
            ],
        },
        "num_total_external_instructions": len(external_210),
        "num_libero_canonical": 40,
        "num_libero_pro_ood": 120,
        "num_robotwin_2_0": 50,
        "parser_comparison_N210": summaries,
        "frozen_v38_honest_error_taxonomy": {
            "num_total_misses": len(missed_examples),
            "counts_by_linguistic_cause": error_taxonomy_counts,
            "all_missed_instructions": missed_examples,
        },
    }


# ---------------------------------------------------------------------------
# Part 2: 60-Item Balanced Multi-Core-Argument Suite + Google GAP + Factorized Coref
# ---------------------------------------------------------------------------
def build_balanced_60_multi_core_suite() -> List[Dict[str, Any]]:
    """
    Construct `60` balanced 3-clause counterfactual embodied instructions (`15` physical scenarios x
    `2` Clause-1/Clause-2 orderings x `2` Clause-3 container-vs-surface predicates = `30` counterfactual
    pairs). Every single item has `|Surviving Core BaseNPs| == 2`, locking `Symbolic + Uniform = 50.0%`,
    `Symbolic + Random = 50.0%`, `First-NP = 50.0%`, and `Recency-NP = 50.0%` exact!
    """
    scenarios = [
        ("open", "the top drawer", "turn on", "the stove", "the black bowl", "put", "inside", "put", "on"),
        ("open", "the wooden cabinet", "switch on", "the flat burner", "the moka pot", "store", "inside", "set", "on"),
        ("open", "the bottom drawer", "wipe", "the dinner plate", "the silver spoon", "tuck", "inside", "place", "on"),
        ("pull", "the wicker basket", "clean", "the wooden tray", "the red apple", "drop", "into", "set", "on"),
        ("open", "the storage bin", "push", "the cutting board", "the tomato", "put", "inside", "place", "on"),
        ("pull", "the plastic crate", "wipe", "the serving platter", "the glass jar", "store", "inside", "set", "on"),
        ("open", "the middle drawer", "slide", "the ceramic coaster", "the teacup", "insert", "into", "place", "on"),
        ("open", "the pantry box", "clean", "the marble counter", "the cereal pack", "store", "inside", "set", "on"),
        ("pull", "the laundry hamper", "wipe", "the wooden bench", "the folded towel", "drop", "into", "place", "on"),
        ("open", "the metal locker", "align", "the steel shelf", "the safety helmet", "store", "inside", "set", "on"),
        ("open", "the tool chest", "clean", "the iron anvil", "the heavy wrench", "tuck", "inside", "place", "on"),
        ("pull", "the trash bucket", "wipe", "the kitchen mat", "the wet sponge", "drop", "into", "set", "on"),
        ("open", "the desk drawer", "slide", "the leather pad", "the fountain pen", "tuck", "inside", "place", "on"),
        ("open", "the bread box", "clean", "the porcelain dish", "the croissant", "put", "inside", "set", "on"),
        ("open", "the utensil drawer", "push", "the bamboo board", "the butter knife", "store", "inside", "place", "on"),
    ]

    suite_items: List[Dict[str, Any]] = []
    for s_idx, (vh, nph, vs, nps, theme, v3h, p3h, v3s, p3s) in enumerate(scenarios, start=1):
        c_hollow = f"{vh} {nph}"
        c_surf = f"{vs} {nps}"
        c3_hollow = f"{v3h} {theme} {p3h} it"
        c3_surf = f"{v3s} {theme} {p3s} it"

        # Order 1: Hollow container first, flat surface second (more recent)
        c1_cap = c_hollow[0].upper() + c_hollow[1:]
        suite_items.append(
            {
                "id": f"BMC_{s_idx:02d}_ord1_hollow",
                "category": "order1_gold_first_hollow",
                "sentence": f"{c1_cap} and {c_surf}, then {c3_hollow}",
                "gt_clauses": [c1_cap, c_surf, c3_hollow],
                "gt_safety": [],
                "gt_anaphors": [{"clause_k": 2, "anaphor": "it", "antecedent": nph}],
            }
        )
        suite_items.append(
            {
                "id": f"BMC_{s_idx:02d}_ord1_surface",
                "category": "order1_gold_recent_surface",
                "sentence": f"{c1_cap} and {c_surf}, then {c3_surf}",
                "gt_clauses": [c1_cap, c_surf, c3_surf],
                "gt_safety": [],
                "gt_anaphors": [{"clause_k": 2, "anaphor": "it", "antecedent": nps}],
            }
        )

        # Order 2 (Swapped Prefix): Flat surface first, hollow container second (more recent)
        c2_cap = c_surf[0].upper() + c_surf[1:]
        suite_items.append(
            {
                "id": f"BMC_{s_idx:02d}_ord2_hollow",
                "category": "order2_gold_recent_hollow",
                "sentence": f"{c2_cap} and {c_hollow}, then {c3_hollow}",
                "gt_clauses": [c2_cap, c_hollow, c3_hollow],
                "gt_safety": [],
                "gt_anaphors": [{"clause_k": 2, "anaphor": "it", "antecedent": nph}],
            }
        )
        suite_items.append(
            {
                "id": f"BMC_{s_idx:02d}_ord2_surface",
                "category": "order2_gold_first_surface",
                "sentence": f"{c2_cap} and {c_hollow}, then {c3_surf}",
                "gt_clauses": [c2_cap, c_hollow, c3_surf],
                "gt_safety": [],
                "gt_anaphors": [{"clause_k": 2, "anaphor": "it", "antecedent": nps}],
            }
        )

    assert len(suite_items) == 60, f"Expected 60 balanced multi-core items, got {len(suite_items)}"
    return suite_items


def run_part2_gap_and_factorized_coref(
    client: PI05DiscourseClientV39,
    external_210: Sequence[Dict[str, Any]],
    gap_tsv_path: str = DEFAULT_GAP_TSV,
    gap_batch_size: int = 16,
) -> Dict[str, Any]:
    print(
        "\n================ [PART 2: OFFICIAL GOOGLE GAP (N=2,000) & SYMBOLIC-VS-ATTENTION FACTORIZATION] ================",
        flush=True,
    )
    t0 = time.perf_counter()

    # 1. Official Google GAP Wikipedia Benchmark across all 3 frozen backbones
    gap_res = client.eval_gap_benchmark(gap_tsv_path=gap_tsv_path, batch_size=gap_batch_size)
    rc = gap_res["row_categorization"]
    print(
        f"  [Google GAP Categorization] Total={rc['total_rows']} | CausalAnaphoric={rc['causal_anaphoric_single_gold']} "
        f"(Masc={rc['causal_anaphoric_masculine']}, Fem={rc['causal_anaphoric_feminine']}) | "
        f"Cataphoric={rc['cataphoric_single_gold']} | Neither={rc['neither_true']}",
        flush=True,
    )
    for b_key, b_val in gap_res["backbones"].items():
        ms = b_val["methods"]
        p_rec = b_val["mcnemar_sinkfree_headcond_2hop_vs_baselines"]["recency_mention_B"]["p_two_sided"]
        p_rnd = b_val["mcnemar_sinkfree_headcond_2hop_vs_baselines"]["symbolic_random_seeded"]["p_two_sided"]
        p_raw = b_val["mcnemar_sinkfree_headcond_2hop_vs_baselines"]["raw_cand_no_bos"]["p_two_sided"]
        print(
            f"  [GAP | {b_key:18s} ({b_val['runtime_sec']:4.1f}s)] "
            f"Raw+BOS={ms['raw_with_bos']['accuracy_pct']:5.1f}% (F1={ms['raw_with_bos']['overall_f1_pct']:5.1f}%) | "
            f"Rand={ms['symbolic_random_seeded']['accuracy_pct']:5.1f}% | "
            f"Recency={ms['recency_mention_B']['accuracy_pct']:5.1f}% | "
            f"RawNoBOS={ms['raw_cand_no_bos']['accuracy_pct']:5.1f}% | "
            f"HeadCond1Hop={ms['sinkfree_headcond_1hop']['accuracy_pct']:5.1f}% | "
            f"HeadCond2Hop={ms['sinkfree_headcond_2hop']['accuracy_pct']:5.1f}% "
            f"(MascF1={ms['sinkfree_headcond_2hop']['masculine_f1_pct']}%, "
            f"FemF1={ms['sinkfree_headcond_2hop']['feminine_f1_pct']}%, "
            f"p_vs_rand={p_rnd:.2e}, p_vs_rec={p_rec:.2e}, p_vs_raw={p_raw:.2e})",
            flush=True,
        )

    # 2. Symbolic-vs-Attention Factorized Decomposition on Held-Out 240, Balanced Multi-Core 60, and External Anaphora
    heldout_240 = v38.build_heldout_240_naturalistic_instructions()
    balanced_60 = build_balanced_60_multi_core_suite()
    external_ana = [it for it in external_210 if it.get("gt_anaphors")]

    fact_res = client.eval_factorized_coref(
        datasets={
            "heldout_240": heldout_240,
            "balanced_multi_core_60": balanced_60,
            "external_embodied_anaphora": external_ana,
        }
    )

    for b_key, b_info in fact_res["backbones"].items():
        for ds_k, ds_v in b_info["datasets"].items():
            ov = ds_v.get("overall_recall_at_1_pct", {})
            mc = ds_v.get("multi_candidate_pool_recall_at_1_pct", {})
            print(
                f"  [Factorized | {b_key:17s} | {ds_k:26s} (N={ds_v.get('num_queries'):3d}, "
                f"Singleton={ds_v.get('pct_singleton_nominal_pool'):5.1f}%)] "
                f"RawBOS={ov.get('raw_with_bos')}% | PureNoSym={ov.get('pure_sinkfree_no_symbolic')}% | "
                f"SymUniform={ov.get('symbolic_uniform')}% | SymRand(100s)={ov.get('symbolic_random_100seed_mean')}% | "
                f"SymRecency={ov.get('symbolic_recency')}% | RawRestr={ov.get('raw_cand_restricted')}% | "
                f"1HopHC={ov.get('sinkfree_1hop_headcond')}% | 2HopHC={ov.get('sinkfree_2hop_headcond')}% "
                f"(MultiCand={mc.get('sinkfree_2hop_headcond')}%)",
                flush=True,
            )

    return {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "google_gap_benchmark": gap_res,
        "symbolic_vs_attention_factorized_ablation": fact_res,
    }


# ---------------------------------------------------------------------------
# Part 3: Closed-Loop MuJoCo `F6` Counterfactual Dual-Core-Container Selection Suite
# (`N = 12` Paired 2x2 Counterfactual Episodes x `5` Methods = `60` Rollouts)
# ---------------------------------------------------------------------------
def build_f6_counterfactual_specs(
    catalog: base.LiberoDiscourseCatalog,
    seed_base: int = 3900,
) -> List[Dict[str, Any]]:
    """
    Build `N = 12` paired counterfactual closed-loop MuJoCo episodes (`4` 2x2 factorial variants x `3` seeds)
    on `LIBERO-Goal`'s shared tabletop containing `wooden_cabinet_1` (`top_region`), `flat_stove_1`
    (`cook_region`), and `akita_black_bowl_1`:
      - `A1` (3 seeds): `"Open the top drawer and turn on the stove, then put the bowl inside it"`
                        (gold = `top drawer`, Clause 0 [NON-RECENT]; Recency picks `stove` -> wrong!)
      - `B1` (3 seeds): `"Turn on the stove and open the top drawer, then put the bowl on it"`
                        (gold = `stove`, Clause 0 [NON-RECENT]; Recency picks `top drawer` -> wrong!)
      - `A2` (3 seeds): `"Turn on the stove and open the top drawer, then put the bowl inside it"`
                        (gold = `top drawer`, Clause 1 [RECENT]; First-NP picks `stove` -> wrong!)
      - `B2` (3 seeds): `"Open the top drawer and turn on the stove, then put the bowl on it"`
                        (gold = `stove`, Clause 1 [RECENT]; First-NP picks `top drawer` -> wrong!)
    """
    t_stove = catalog.find_task("libero_goal", ("turn on", "stove"), 0)
    t_bowl_stove = catalog.find_task("libero_goal", ("bowl", "on the stove"), 1)
    t_top_drawer_bowl = catalog.find_task("libero_goal", ("open", "top drawer", "bowl"), 5)

    drawer_open_pred = "drawer_open:wooden_cabinet_1_top_region:top_level:0.10"
    variants = [
        {
            "variant_id": "A1_drawer_first_inside_it",
            "gold_position": "first_clause_non_recent",
            "gold_target_keyword": "drawer",
            "prompt": "Open the top drawer and turn on the stove, then put the bowl inside it",
            "subtasks": [t_stove, t_top_drawer_bowl],
            "explicit_pred_groups": [[drawer_open_pred], [0], [1]],
        },
        {
            "variant_id": "B1_stove_first_on_it",
            "gold_position": "first_clause_non_recent",
            "gold_target_keyword": "stove",
            "prompt": "Turn on the stove and open the top drawer, then put the bowl on it",
            "subtasks": [t_stove, t_bowl_stove],
            "explicit_pred_groups": [[0], [drawer_open_pred], [1]],
        },
        {
            "variant_id": "A2_drawer_recent_inside_it",
            "gold_position": "second_clause_recent",
            "gold_target_keyword": "drawer",
            "prompt": "Turn on the stove and open the top drawer, then put the bowl inside it",
            "subtasks": [t_stove, t_top_drawer_bowl],
            "explicit_pred_groups": [[0], [drawer_open_pred], [1]],
        },
        {
            "variant_id": "B2_stove_recent_on_it",
            "gold_position": "second_clause_recent",
            "gold_target_keyword": "stove",
            "prompt": "Open the top drawer and turn on the stove, then put the bowl on it",
            "subtasks": [t_stove, t_bowl_stove],
            "explicit_pred_groups": [[drawer_open_pred], [0], [1]],
        },
    ]

    specs: List[Dict[str, Any]] = []
    ep_idx = 0
    for seed_i in range(3):
        for var in variants:
            tag = f"f6_{var['variant_id']}_s{seed_i}"
            primary_st = var["subtasks"][0]
            bddl_path, _ = catalog.build_composed_bddl(
                subtasks=var["subtasks"],
                prompt_language=var["prompt"],
                tag=f"v39_{tag}",
            )
            specs.append(
                {
                    "family": "F6_counterfactual_dual_core_selection",
                    "ep_idx": ep_idx,
                    "ep_seed": int(seed_base) + ep_idx,
                    "tag": tag,
                    "variant_id": var["variant_id"],
                    "gold_position": var["gold_position"],
                    "gold_target_keyword": var["gold_target_keyword"],
                    "suite": primary_st["suite"],
                    "base_task_id": primary_st["task_id"],
                    "init_seed_idx": seed_i,
                    "bddl_path": bddl_path,
                    "prompt": var["prompt"],
                    "pred_groups": var["explicit_pred_groups"],
                    "max_steps": 460,
                    "require_strict_order": True,
                    "hazard_obj": None,
                }
            )
            ep_idx += 1
    assert len(specs) == 12
    return specs


def run_v39_f6_episode(
    env: Any,
    init_state: Any,
    spec: Dict[str, Any],
    client: PI05DiscourseClientV39,
    method: str,
    n_action_steps: int = 10,
    gripper_mode: str = "raw",
    canonical_snap: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute one 3-stage counterfactual `F6` episode with strict chronological subgoal order
    verification (`first_done_step[0] <= first_done_step[1] <= first_done_step[2]`), recording
    both closed-loop antecedent resolution accuracy and physical task completion.
    """
    ep_seed = int(spec["ep_seed"])
    prompt = spec["prompt"]
    max_steps = int(spec["max_steps"]) + 40
    pred_groups = spec["pred_groups"]

    snap_use = (
        canonical_snap
        if canonical_snap is not None
        else base.capture_canonical_post_warmup_state(env, init_state, spec)
    )
    obs = base.restore_canonical_post_warmup_state(env, snap_use, reload_xml=False)

    client.reset_episode(method=method, ep_seed=ep_seed)
    parsed_info = client.parse_only(prompt)
    clause_aspects = [c["aspect"] for c in parsed_info["clauses"]]
    num_clauses = max(1, int(parsed_info["num_clauses"]))

    img_a0, img_w0, st8_init = base.extract_pi05_obs(obs)
    if "ref_state8_0" in snap_use:
        max_lsb_a = int(np.max(np.abs(img_a0.astype(np.int32) - snap_use["ref_img_agent0"].astype(np.int32))))
        max_lsb_w = int(np.max(np.abs(img_w0.astype(np.int32) - snap_use["ref_img_wrist0"].astype(np.int32))))
        obs0_exact_match = bool(
            np.array_equal(st8_init, snap_use["ref_state8_0"]) and max_lsb_a <= 1 and max_lsb_w <= 1
        )
        if obs0_exact_match:
            img_a0 = snap_use["ref_img_agent0"].copy()
            img_w0 = snap_use["ref_img_wrist0"].copy()
            obs["agentview_image"] = img_a0[::-1, ::-1].copy()
            obs["robot0_eye_in_hand_image"] = img_w0[::-1, ::-1].copy()
    else:
        obs0_exact_match = True

    home_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    home_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64).copy()
    init_grip = float(np.abs(st8_init[6:8]).sum())
    phase_det = base.CausalOnboardPhaseDetector(
        clause_aspects=clause_aspects,
        init_eef=st8_init[:3],
        init_grip=init_grip,
    )

    n_subgoals = len(pred_groups)
    first_done_step: List[Optional[int]] = [None] * n_subgoals
    step_idx = 0
    goal_met_unordered = False
    active_k = 0
    prev_exec_k = 0
    last_siglip_innov = 0.0
    clause3_eff_task: Optional[str] = None
    clause3_transport_spans: Optional[Dict[str, Any]] = None

    def _check_all_stages_complete(sg_flags: Sequence[bool]) -> bool:
        # Every stage (including opening the top drawer to >= 0.10m) must have been achieved,
        # AND the final BDDL goal state (`Turnon stove` + `bowl in drawer / on stove`) must hold now!
        return (
            all(ts is not None for ts in first_done_step)
            and bool(sg_flags[-1])
            and bool(env.check_success())
        )

    while step_idx < max_steps:
        img_a, img_w, state8 = base.extract_pi05_obs(obs)
        grip_ap = float(np.abs(state8[6:8]).sum())
        active_k = phase_det.check_chunk_transition(
            step_idx=step_idx,
            eef_pos=state8[:3],
            grip_ap=grip_ap,
            siglip_innov=last_siglip_innov,
        )

        if active_k > prev_exec_k and method != "static_full":
            prev_aspect = clause_aspects[min(prev_exec_k, len(clause_aspects) - 1)]
            holding_obj = prev_aspect == "acquire"
            if not holding_obj:
                grip_cmd = -1.0
                start_retract_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                lift_target = np.array(
                    [start_retract_eef[0], start_retract_eef[1], max(start_retract_eef[2] + 0.10, home_eef[2])],
                    dtype=np.float64,
                )
                for hi in range(22):
                    if step_idx >= max_steps:
                        break
                    cur_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                    cur_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
                    tgt = lift_target if hi < 6 else home_eef
                    pos_err = tgt - cur_eef
                    if hi >= 6 and float(np.linalg.norm(pos_err)) < 0.022:
                        break
                    a_pos = np.clip(pos_err * 14.0, -0.85, 0.85)
                    a_rot = (
                        np.zeros(3, dtype=np.float64)
                        if hi < 6
                        else np.clip(base._quat_geodesic_rot_err(home_quat, cur_quat) * 2.0, -0.60, 0.60)
                    )
                    a_homing = np.array(
                        [a_pos[0], a_pos[1], a_pos[2], a_rot[0], a_rot[1], a_rot[2], grip_cmd],
                        dtype=np.float32,
                    )
                    obs, _, done, _ = env.step(a_homing.tolist())
                    step_idx += 1
                    sg_now = v38.evaluate_v38_subgoal_groups(env, pred_groups)
                    for gi, g_ok in enumerate(sg_now):
                        if g_ok and first_done_step[gi] is None:
                            first_done_step[gi] = step_idx
                    if _check_all_stages_complete(sg_now):
                        goal_met_unordered = True
                        break
                    if done:
                        break

            post_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            post_grip = float(np.abs(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[:2]).sum())
            phase_det._reset_phase_trackers(step_idx, post_eef, post_grip, holding_hint=holding_obj)
            prev_exec_k = active_k
            if goal_met_unordered or step_idx >= max_steps:
                break
            img_a, img_w, state8 = base.extract_pi05_obs(obs)
        else:
            prev_exec_k = active_k

        resp = client.act(
            img_agent_u8=img_a,
            img_wrist_u8=img_w,
            state8=state8,
            task_str=prompt,
            step_idx=step_idx,
            active_k=active_k,
            n_action_steps=n_action_steps,
        )
        chunk = resp["actions"]
        c_info = resp["info"]
        last_siglip_innov = float(c_info.get("siglip_innov", 0.0))
        if active_k == num_clauses - 1:
            clause3_eff_task = c_info.get("eff_task_str")
            clause3_transport_spans = c_info.get("v37_transport_spans")

        for ti in range(chunk.shape[0]):
            if step_idx >= max_steps:
                break
            a_exec = base.format_libero_action(chunk[ti], gripper_mode=gripper_mode)
            obs, _, done, _ = env.step(a_exec.tolist())
            step_idx += 1

            eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            grip_now = float(np.abs(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[:2]).sum())
            phase_det.update_step(step_idx=step_idx, eef_pos=eef_now, grip_ap=grip_now)

            sg_now = v38.evaluate_v38_subgoal_groups(env, pred_groups)
            for gi, g_ok in enumerate(sg_now):
                if g_ok and first_done_step[gi] is None:
                    first_done_step[gi] = step_idx

            if _check_all_stages_complete(sg_now):
                goal_met_unordered = True
                break
            if done:
                break

        if goal_met_unordered:
            break

    if not goal_met_unordered:
        final_sg = v38.evaluate_v38_subgoal_groups(env, pred_groups)
        goal_met_unordered = _check_all_stages_complete(final_sg)

    order_ok = True
    if any(ts is None for ts in first_done_step):
        order_ok = False
    else:
        for gi in range(n_subgoals - 1):
            if int(first_done_step[gi]) > int(first_done_step[gi + 1]):  # type: ignore[arg-type]
                order_ok = False
                break

    order_verified_goal = bool(goal_met_unordered and order_ok)

    # Check whether Clause 3 resolved `"it"` to the gold target (`drawer` vs `stove`)
    gold_kw = spec["gold_target_keyword"].lower()
    resolved_str = ""
    if method in ("clause_split_recency_sub", "v39_pali_text_sub"):
        if len(parsed_info["clauses"]) >= 3:
            c2_meta = parsed_info["clauses"][2]
            resolved_str = (
                c2_meta.get("recency_sub_imperative", "")
                if method == "clause_split_recency_sub"
                else c2_meta.get("pali_sub_imperative", "")
            )
    elif method in ("v39_symbolic_random", "v39_acl_ours"):
        if len(parsed_info["clauses"]) >= 3:
            resolved_str = parsed_info["clauses"][2].get("pali_sub_imperative", "")
        elif clause3_transport_spans:
            resolved_str = " ".join(
                " ".join(v_list) for v_list in clause3_transport_spans.values()
            )
    antecedent_correct = bool(gold_kw in resolved_str.lower()) if method != "killer_clause_split" else False

    stats = client.get_stats()
    return {
        "ep_idx": int(spec["ep_idx"]),
        "ep_seed": ep_seed,
        "tag": spec["tag"],
        "variant_id": spec["variant_id"],
        "gold_position": spec["gold_position"],
        "gold_target_keyword": gold_kw,
        "prompt": prompt,
        "clause3_resolved_text": resolved_str or clause3_eff_task,
        "clause3_transport_spans": clause3_transport_spans,
        "antecedent_resolved_correctly": antecedent_correct,
        "success": order_verified_goal,
        "order_verified_goal_met": order_verified_goal,
        "unordered_goal_met": bool(goal_met_unordered),
        "order_ok": bool(order_ok),
        "first_done_step": first_done_step,
        "causal_transitions": phase_det.transitions,
        "hazard_enabled": False,
        "hazard_violated": False,
        "max_hazard_disp_m": 0.0,
        "obs0_exact_match": obs0_exact_match,
        "steps": int(step_idx),
        "stats": stats,
    }


def summarize_part3_f6(episodes_by_method: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    pool_all: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    pool_non_recent: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    pool_recent: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}

    for m, eps in episodes_by_method.items():
        for e in sorted(eps, key=lambda x: int(x["ep_idx"])):
            ep_i = int(e["ep_idx"])
            fam = "F6"
            pool_all.setdefault(m, []).append((fam, ep_i, e))
            if e.get("gold_position") == "first_clause_non_recent":
                pool_non_recent.setdefault(m, []).append((fam, ep_i, e))
            else:
                pool_recent.setdefault(m, []).append((fam, ep_i, e))

    overall_tbl = v38._summarize_v38_pool(
        pool_all, ref_method="v39_acl_ours", include_cluster_bootstrap=False
    )
    for m, eps in episodes_by_method.items():
        if m in overall_tbl and eps:
            overall_tbl[m]["closed_loop_antecedent_accuracy_pct"] = round(
                100.0 * float(np.mean([1.0 if e.get("antecedent_resolved_correctly") else 0.0 for e in eps])),
                2,
            )

    return {
        "overall_paired_N12": overall_tbl,
        "non_recent_first_clause_gold_N6": v38._summarize_v38_pool(
            pool_non_recent, ref_method="v39_acl_ours", include_cluster_bootstrap=False
        ),
        "recent_second_clause_gold_N6": v38._summarize_v38_pool(
            pool_recent, ref_method="v39_acl_ours", include_cluster_bootstrap=False
        ),
    }


# ---------------------------------------------------------------------------
# Main End-to-End Orchestrator (Parts 1 + 2 + 3)
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ACL 2027 v3.9-ACL External Non-Circular, Google GAP & F6 Closure Runner (GPU 0)"
    )
    p.add_argument("--server_python", type=str, default=base.DEFAULT_SERVER_PYTHON)
    p.add_argument("--server_script", type=str, default=base.DEFAULT_SERVER_SCRIPT)
    p.add_argument("--weights_dir", type=str, default=base.DEFAULT_WEIGHTS_DIR)
    p.add_argument("--tokenizer_dir", type=str, default=base.DEFAULT_TOKENIZER_DIR)
    p.add_argument("--qwen_dir", type=str, default=v38.DEFAULT_QWEN_DIR)
    p.add_argument("--pi05_base_weights", type=str, default=v38.DEFAULT_PI05_BASE_WEIGHTS)
    p.add_argument("--libero_pro_yaml", type=str, default=DEFAULT_LIBERO_PRO_YAML)
    p.add_argument("--robotwin_meta_dir", type=str, default=DEFAULT_ROBOTWIN_META_DIR)
    p.add_argument("--gap_tsv", type=str, default=DEFAULT_GAP_TSV)
    p.add_argument("--gap_batch_size", type=int, default=16)
    p.add_argument(
        "--socket_path",
        type=str,
        default=f"/tmp/acl2027_v39_noncircular_{os.getpid()}.sock",
    )
    p.add_argument("--bddl_tmp_dir", type=str, default=DEFAULT_V39_BDDL_TMP_DIR)
    p.add_argument("--output_path", type=str, default=DEFAULT_V39_OUTPUT)
    p.add_argument("--seed_base", type=int, default=3900)
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--gripper_mode", type=str, default="raw", choices=["raw", "binarize", "invert"])
    p.add_argument("--skip_part1", action="store_true")
    p.add_argument("--skip_part2", action="store_true")
    p.add_argument("--skip_part3", action="store_true")
    p.add_argument("--methods", type=str, default="", help="Optional comma-separated subset of F6 methods")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    quota = base.acquire_gpu0_politely(owner_tag="research-acl2027-v39-noncircular")

    out_path = Path(args.output_path)
    results: Dict[str, Any] = {
        "benchmark": "ACL2027_v39_External_NonCircular_GAP_and_Factorized_Closure_Suite",
        "single_gpu_quota_guard": quota,
        "config": {
            "weights_dir": args.weights_dir,
            "tokenizer_dir": args.tokenizer_dir,
            "qwen_dir": args.qwen_dir,
            "pi05_base_weights": args.pi05_base_weights,
            "libero_pro_yaml": args.libero_pro_yaml,
            "robotwin_meta_dir": args.robotwin_meta_dir,
            "gap_tsv": args.gap_tsv,
            "seed_base": args.seed_base,
            "n_action_steps": args.n_action_steps,
            "gripper_mode": args.gripper_mode,
            "beta": 12.0,
            "parse_syntactic_v38_frozen": True,
            "per_head_conditional_sink_free_before_aggregation": True,
            "causal_2hop_lambda_1_parameter_free": True,
        },
        "part1_external_noncircular_210": {},
        "part2_gap_and_factorized_coreference": {},
        "part3_f6_counterfactual_episodes": {},
        "part3_f6_summary": {},
    }

    if args.resume and out_path.is_file():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            results.update(loaded)
            results["single_gpu_quota_guard"] = quota
            print(f"[Resume] Loaded existing v3.9 checkpoint from {out_path}", flush=True)
        except Exception as exc:
            print(f"[Resume] Warning: could not parse {out_path} ({exc}); starting fresh.", flush=True)

    external_210 = load_external_210_instructions(
        libero_pro_yaml_path=args.libero_pro_yaml,
        robotwin_meta_dir=args.robotwin_meta_dir,
    )

    client = PI05DiscourseClientV39(
        server_python=args.server_python,
        server_script=args.server_script,
        weights_dir=args.weights_dir,
        tokenizer_dir=args.tokenizer_dir,
        qwen_dir=args.qwen_dir,
        pi05_base_weights=args.pi05_base_weights,
        socket_path=args.socket_path,
        device="cuda:0",
    )

    try:
        server_info = client.start()
        results["server_info"] = server_info

        # ---------------- Part 1: Zero-Shot External 210-Instruction Evaluation ----------------
        if (not args.skip_part1) and (not results.get("part1_external_noncircular_210")):
            results["part1_external_noncircular_210"] = run_part1_external_evaluation(
                client=client,
                external_210=external_210,
            )
            base.atomic_write_json(out_path, results)

        # ---------------- Part 2: Official Google GAP + Factorized Coreference ----------------
        if (not args.skip_part2) and (not results.get("part2_gap_and_factorized_coreference")):
            results["part2_gap_and_factorized_coreference"] = run_part2_gap_and_factorized_coref(
                client=client,
                external_210=external_210,
                gap_tsv_path=args.gap_tsv,
                gap_batch_size=args.gap_batch_size,
            )
            base.atomic_write_json(out_path, results)

        # ---------------- Part 3: Closed-Loop MuJoCo F6 Counterfactual Suite (N=12 x 5 = 60 Rollouts) ----------------
        if not args.skip_part3:
            print(
                "\n================ [PART 3: CLOSED-LOOP MUJOCO F6 COUNTERFACTUAL DUAL-CORE SUITE (N=12 x 5 = 60 ROLLOUTS)] ================",
                flush=True,
            )
            from libero.libero.envs import OffScreenRenderEnv

            catalog = base.LiberoDiscourseCatalog(bddl_tmp_dir=args.bddl_tmp_dir)
            f6_specs = build_f6_counterfactual_specs(catalog, seed_base=args.seed_base)
            f6_eps: Dict[str, List[Dict[str, Any]]] = results.setdefault(
                "part3_f6_counterfactual_episodes", {}
            )
            active_methods = (
                tuple(m.strip() for m in args.methods.split(",") if m.strip())
                if args.methods
                else F6_METHODS
            )

            for spec in f6_specs:
                ep_i = int(spec["ep_idx"])
                all_done = all(
                    any(int(e["ep_idx"]) == ep_i for e in f6_eps.get(m, []))
                    for m in active_methods
                )
                if all_done:
                    continue

                init_state = catalog.get_init_state(
                    spec["suite"], spec["base_task_id"], spec["init_seed_idx"]
                )
                env = OffScreenRenderEnv(
                    bddl_file_name=spec["bddl_path"],
                    camera_heights=256,
                    camera_widths=256,
                    hard_reset=False,
                )
                try:
                    canonical_snap = base.capture_canonical_post_warmup_state(env, init_state, spec)
                    for m in active_methods:
                        m_list = f6_eps.setdefault(m, [])
                        if any(int(e["ep_idx"]) == ep_i for e in m_list):
                            continue
                        ep_res = run_v39_f6_episode(
                            env=env,
                            init_state=init_state,
                            spec=spec,
                            client=client,
                            method=m,
                            n_action_steps=args.n_action_steps,
                            gripper_mode=args.gripper_mode,
                            canonical_snap=canonical_snap,
                        )
                        m_list.append(ep_res)
                        print(
                            f"  [F6 ep{ep_i:02d} ({spec['variant_id']:26s}) | {m:24s}] "
                            f"ok={str(ep_res['success']):5s} ant_ok={str(ep_res['antecedent_resolved_correctly']):5s} "
                            f"fd={ep_res['first_done_step']} steps={ep_res['steps']:3d} "
                            f"c3='{ep_res['clause3_resolved_text']}'",
                            flush=True,
                        )
                        results["part3_f6_summary"] = summarize_part3_f6(f6_eps)
                        base.atomic_write_json(out_path, results)
                finally:
                    env.close()
                    del env
                    gc.collect()

            results["part3_f6_summary"] = summarize_part3_f6(f6_eps)

        results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
        base.atomic_write_json(out_path, results)

        if results.get("part3_f6_summary", {}).get("overall_paired_N12"):
            ov = results["part3_f6_summary"]["overall_paired_N12"]
            nr = results["part3_f6_summary"].get("non_recent_first_clause_gold_N6", {})
            print(
                "\n================ [ACL 2027 v3.9-ACL FINAL F6 COUNTERFACTUAL SUMMARY (N=12 PAIRED)] ================",
                flush=True,
            )
            for m in F6_METHODS:
                if m in ov:
                    r = ov[m]
                    nr_sr = nr.get(m, {}).get("success_rate_pct")
                    print(
                        f"  {m:25s}: SR = {r['success_rate_pct']:5.1f}% ({r['wins']}/{r['total']}, "
                        f"95% CI {r['wilson_ci_95_pct']}) | NonRecent(N=6) = {nr_sr}% | "
                        f"AntecedentAcc = {r.get('closed_loop_antecedent_accuracy_pct')}%",
                        flush=True,
                    )
            if "v39_acl_ours" in ov:
                print(
                    f"  McNemar exact p (N=12): {ov['v39_acl_ours'].get('mcnemar_exact_p_vs_baselines')}",
                    flush=True,
                )
        print(f"Saved complete v3.9 non-circular closure JSON to {out_path} in {results['runtime_sec']:.1f}s.", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
