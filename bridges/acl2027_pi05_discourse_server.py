"""
ACL 2027 v3.6-ACL Discourse-Gated PI0.5 Inference Server (Python 3.12 + lerobot 0.7.0, CUDA GPU 0)
==================================================================================================
Runs inside `node106`'s `.venv_pi05` (Python 3.12, offline, zero `spacy`/`nltk` dependencies) and
serves deterministic, frozen 3.6B `PI05Policy` (`pi05_libero_finetuned`) inference with zero-DNN
`v3.6-ACL` Sink-Debiased Discourse & Safety-Invariant Attention Gating plus all 6 fair baselines
over a local Unix domain socket (4-byte big-endian length prefix + pickle).

Core Architectural Components:
  1. Self-Contained Closed-Class Functional-Grammar Clause & Implicit-Negation Syntactic Transducer:
     - Zero domain object-noun hardcoding and zero `spacy`/`nltk` dependencies.
     - Detaches fronted, medial/parenthetical, and trailing Safety-Invariant Spans (`m_inv`):
       explicit negation (`without <VP/NP>`, `do not / don't / never <VP>`, `except (for) / aside from /
       other than <NP>`) and implicit lexical avoidance (`avoid/bypass/spare <NP>`, `keep/stay/steer
       clear/away (of/from) <NP>`, `leave/keep <NP> untouched/undisturbed/alone/intact/unmoved/safe`).
     - Disambiguates Verbal-Head Clause Coordination vs. NP/Adjective Coordination (`"yellow and white mug"`,
       `"alphabet soup and tomato sauce"`).
     - Recursively resolves Bidirectional Temporal Subordination (`"Before B, A"`, `"After/Once A, B"`,
       `"A before B"`, `"B after A"`, `"B once A"`, and 3-clause `"After A, B before C"`) into true
       execution order `[C_1, ..., C_K]` with exact subword token-span alignment.
  2. Zero-Parameter Sink-Free Conditional Coreference & Embedding Referent Transport on Native 2B `PaliGemma` (18L x 8H):
     - Runs a single (~16.8 ms) pure-text forward pass on `PaliGemma-2B` (`language_model` eager hook)
       once per episode prompt.
     - Averages attention `A^{PG}` across mid-to-upper semantic layers `8..15` (1-indexed `9..16`) and all 8 heads,
       applies parameter-free Bayes conditional sink-free renormalization
       `tilde{A}_{q->i} = (A^{PG}_{q->i} * 1[i >= 1]) / (1 - A^{PG}_{q->0} + eps)` with ZERO verb/stopword
       multipliers and ZERO triangular length bias, and transports resolved antecedent embeddings
       `tilde{e}_q <- e_{w(i*(q))}` into pronominal/locative anaphors `q in Q_pron(C_k)` (`it, its, them,
       that, one, there, here`) while retaining `r_i^{debias}(k)` for intransitive `'inside'`.
     - Exposes `"analyze_prompt_sink"` RPC returning full 18-layer x 8-head raw vs. sink-free matrices,
       per-layer BOS/Position-0 sink curves, and Antecedent Recall@1 for Part 1 & Figure 2.
  3. Pink-Elephant Guardrail Excision & 1-Parameter Dual-Stack Logit Tilting (`PI05Pytorch._prepare_attention_masks_4d`):
     - Excises detached explicit & implicit safety spans (`g_inv = 0`) so positive-only-trained VLAs do not
       suffer ironic Pink-Elephant attraction toward forbidden objects (`v36_retain_neg` tests `g_inv = 1`).
     - Tilts language key columns `[N_img : N_img + L_pad]` of the 4D float log-attention mask across BOTH
       18-layer `PaliGemma-2B` bidirectional prefix self-attention (`[B, 1, N_pref, N_pref]`) AND 18-layer
       `Gemma-300M` Flow Expert suffix-to-prefix cross-attention (`[B, 1, N_suf, N_pref + N_suf]`):
         `b_{t,i} = -beta * (1 - g_{t,i})` with `beta = 12.0` (`0.0` when `g_{t,i} = 1`; exact `0.0`
         neural graph identity pass-through on single-clause `R6`!).
     - Implements all 7 main methods (`static_full`, `v32_uniform_l2r`, `killer_clause_split`,
       `v33_raw_paligemma`, `v34_no_safety_guard`, `v35_regex_5weight`, `v36_acl_ours`) plus Part 3
       ablations (`v36_oracle_phase`, `v36_cross_only`, `v36_prefix_only`, `v36_retain_neg`, `v36_hazard_repel`).
"""
from __future__ import annotations

import os

# Enforce strict offline execution BEFORE importing huggingface_hub / transformers / lerobot
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import difflib
import inspect
import json
import math
import pickle
import re
import signal
import socket
import struct
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_WEIGHTS_DIR = "/home/linjunnuo/research/weights/pi05_libero_finetuned"
DEFAULT_TOKENIZER_DIR = (
    "/home/linjunnuo/embodied-chip-bench/weights_ms/models/"
    "google--paligemma-3b-pt-224/snapshots/master"
)
DEFAULT_SOCKET_PATH = "/tmp/acl2027_pi05_discourse.sock"

VALID_METHODS = (
    "static_full",
    "v32_uniform_l2r",
    "killer_clause_split",
    "v33_raw_paligemma",
    "v34_no_safety_guard",
    "v35_regex_5weight",
    "v36_acl_ours",
    "v37_acl_ours",
    # Part 3 controlled zero-DNN ablations (v3.6 & v3.7 compatible):
    "v36_oracle_phase",
    "v36_cross_only",
    "v36_prefix_only",
    "v36_retain_neg",
    "v36_hazard_repel",
    "v37_oracle_phase",
    "v37_cross_only",
    "v37_prefix_only",
    "v37_retain_neg",
    "v37_hazard_repel",
)


# ---------------------------------------------------------------------------
# Closed-Class Functional Grammar & General English Manipulation Verb Morphology
# (Strictly ZERO domain object-noun hardcoding! Zero spacy / nltk dependency!)
# ---------------------------------------------------------------------------
CLOSED_CLASS_DETERMINERS = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "its",
        "my",
        "your",
        "our",
        "their",
        "both",
        "all",
        "each",
        "every",
        "another",
        "other",
    }
)

CLOSED_CLASS_ANAPHORS = frozenset(
    {
        "it",
        "its",
        "them",
        "that",
        "one",
        "there",
        "inside",
        "here",
    }
)

CLOSED_CLASS_CLAUSE_ADVERBS = frozenset(
    {
        "first",
        "second",
        "third",
        "fourth",
        "then",
        "next",
        "finally",
        "lastly",
        "afterwards",
        "subsequently",
        "also",
        "please",
        "you",
        "now",
        "carefully",
        "gently",
        "slowly",
        "quickly",
        "firmly",
        "cleanly",
        "neatly",
        "immediately",
    }
)

DESTINATION_PREPOSITIONS = frozenset(
    {
        "on",
        "onto",
        "in",
        "into",
        "inside",
        "to",
        "toward",
        "towards",
        "under",
        "beneath",
        "below",
        "above",
        "over",
        "beside",
        "near",
        "between",
        "behind",
        "within",
    }
)

# General English imperative / manipulation verb lemmas (domain-agnostic action predicates)
ACQUIRE_VERB_LEMMAS = frozenset(
    {
        "pick",
        "grab",
        "grasp",
        "lift",
        "take",
        "hold",
        "retrieve",
        "fetch",
        "collect",
        "gather",
    }
)

PLACE_TRANSPORT_VERB_LEMMAS = frozenset(
    {
        "put",
        "place",
        "set",
        "drop",
        "insert",
        "tuck",
        "stack",
        "unstack",
        "pour",
        "deposit",
        "store",
        "arrange",
        "load",
        "unload",
        "hang",
        "move",
        "bring",
        "carry",
        "transfer",
        "return",
        "restore",
        "shift",
        "position",
        "reposition",
        "relocate",
        "lower",
        "raise",
        "release",
        "remove",
        "extract",
        "mount",
        "attach",
        "detach",
    }
)

ARTICULATE_CONTACT_VERB_LEMMAS = frozenset(
    {
        "turn",
        "switch",
        "flip",
        "press",
        "push",
        "pull",
        "open",
        "close",
        "shut",
        "slide",
        "nudge",
        "rotate",
        "twist",
        "spin",
        "tilt",
        "wipe",
        "clean",
        "sweep",
        "align",
        "center",
        "tap",
        "touch",
        "knock",
        "lock",
        "unlock",
        "fold",
        "unfold",
        "roll",
        "unroll",
        "connect",
        "disconnect",
    }
)

GENERAL_ACTION_VERB_LEMMAS = (
    ACQUIRE_VERB_LEMMAS
    | PLACE_TRANSPORT_VERB_LEMMAS
    | ARTICULATE_CONTACT_VERB_LEMMAS
    | frozenset({"keep", "leave"})
)

IRREGULAR_GERUND_TO_LEMMA = {
    "putting": "put",
    "setting": "set",
    "dropping": "drop",
    "grabbing": "grab",
    "flipping": "flip",
    "tapping": "tap",
    "shutting": "shut",
    "sliding": "slide",
    "moving": "move",
    "placing": "place",
    "closing": "close",
    "taking": "take",
    "rotating": "rotate",
    "wiping": "wipe",
    "storing": "store",
    "arranging": "arrange",
    "releasing": "release",
    "removing": "remove",
    "raising": "raise",
    "leaving": "leave",
    "nudging": "nudge",
    "retriev": "retrieve",
    "retrieving": "retrieve",
    "relocating": "relocate",
}

SAFETY_STATE_ADJECTIVES = frozenset(
    {
        "untouched",
        "undisturbed",
        "alone",
        "intact",
        "unmoved",
        "safe",
        "unharmed",
    }
)


def stem_action_verb(word: str) -> str:
    """Closed-class English inflectional morphology lemmatizer for imperative/gerund verbs."""
    w = re.sub(r"[^a-z']", "", word.lower())
    if not w:
        return ""
    if w in GENERAL_ACTION_VERB_LEMMAS:
        return w
    if w in IRREGULAR_GERUND_TO_LEMMA:
        return IRREGULAR_GERUND_TO_LEMMA[w]
    if w.endswith("ing") and len(w) >= 5:
        base = w[:-3]
        if base in GENERAL_ACTION_VERB_LEMMAS:
            return base
        if len(base) >= 3 and base[-1] == base[-2] and base[:-1] in GENERAL_ACTION_VERB_LEMMAS:
            return base[:-1]
        if (base + "e") in GENERAL_ACTION_VERB_LEMMAS:
            return base + "e"
    if w.endswith("es") and len(w) >= 4:
        if w[:-2] in GENERAL_ACTION_VERB_LEMMAS:
            return w[:-2]
        if w[:-1] in GENERAL_ACTION_VERB_LEMMAS:
            return w[:-1]
    if w.endswith("s") and len(w) >= 4 and w[:-1] in GENERAL_ACTION_VERB_LEMMAS:
        return w[:-1]
    return w


def is_action_verb_word(word: str) -> bool:
    return stem_action_verb(word) in GENERAL_ACTION_VERB_LEMMAS


def _tokenize_words_with_spans(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z']+", text)]


def is_verbal_clause_start(fragment: str) -> bool:
    """
    True iff `fragment` begins with an imperative/infinitive/gerund verbal head
    (optionally preceded by closed-class discourse adverbs / subject `'you'`),
    disambiguating verbal clause coordination (`"and put the yellow..."`) from
    NP/adjective coordination (`"yellow and white mug"`, `"soup and the tomato sauce"`).
    """
    words = _tokenize_words_with_spans(fragment)
    if not words:
        return False
    idx = 0
    while idx < len(words):
        w = words[idx][0]
        # Guard: "next to the plate" is a spatial PP, NOT discourse adverb "next"!
        if w == "next" and idx + 1 < len(words) and words[idx + 1][0] == "to":
            return False
        if w in CLOSED_CLASS_CLAUSE_ADVERBS:
            idx += 1
            continue
        break
    if idx >= len(words):
        return False
    head = words[idx][0]
    if head in CLOSED_CLASS_DETERMINERS:
        return False
    return is_action_verb_word(head)


def contains_verbal_predicate(fragment: str) -> bool:
    """
    True iff `fragment` contains at least one verbal predicate (excluding words
    immediately preceded by a determiner, e.g. `"the open drawer"`).
    """
    words = _tokenize_words_with_spans(fragment)
    for idx, (w, _, _) in enumerate(words):
        if not is_action_verb_word(w):
            continue
        prev_w = words[idx - 1][0] if idx > 0 else ""
        if prev_w in CLOSED_CLASS_DETERMINERS:
            continue
        return True
    return False


def classify_clause_aspect(clause_text: str) -> str:
    """
    Classify a parsed clause's closed-class verbal aspect for the 100% causal onboard
    phase detector (zero domain object-noun hardcoding):
      - `"acquire"`: pure grasp/pick/lift WITHOUT a destination preposition in the same clause
        (e.g. `"pick up the bowl"` in `"open the drawer, pick up the bowl, and put it inside"`).
      - `"place"`: transport/placement verb (`put, place, set, drop, insert, stack, move...`)
        OR acquire verb paired with a destination preposition (`on, in, into, inside, to...`).
      - `"articulate"`: non-prehensile / articulated contact verb (`turn, switch, press, open,
        close, push, pull, slide...`).
    """
    words = [w for w, _, _ in _tokenize_words_with_spans(clause_text)]
    head_lemma = ""
    head_pos = -1
    for i, w in enumerate(words):
        if w in CLOSED_CLASS_CLAUSE_ADVERBS:
            continue
        lem = stem_action_verb(w)
        if lem in GENERAL_ACTION_VERB_LEMMAS:
            head_lemma = lem
            head_pos = i
            break
    if not head_lemma:
        return "place"
    if head_lemma in ARTICULATE_CONTACT_VERB_LEMMAS:
        return "articulate"
    if head_lemma in ACQUIRE_VERB_LEMMAS:
        tail = words[head_pos + 1 :]
        # Exclude phrasal particle "pick up" ("up" is particle, not destination PP)
        has_dest_pp = any(
            (tw in DESTINATION_PREPOSITIONS) or (tw == "next" and ti + 1 < len(tail) and tail[ti + 1] == "to")
            for ti, tw in enumerate(tail)
        )
        return "place" if has_dest_pp else "acquire"
    return "place"


def normalize_clause_for_split_baseline(clause_text: str) -> str:
    """
    Format an isolated clause cleanly for Reviewer #2's `killer_clause_split` baseline
    (converting subordinate gerunds like `"turning on the stove"` -> `"turn on the stove"`
    and stripping leading `"you "` so isolated clauses are completely fair imperatives).
    """
    s = " ".join(clause_text.strip().strip(",;.").split())
    s = re.sub(r"^you\s+", "", s, flags=re.IGNORECASE)
    m = re.match(r"^([A-Za-z']+)(\b.*)$", s)
    if m:
        first_w, rest = m.group(1), m.group(2)
        if first_w.lower().endswith("ing") and is_action_verb_word(first_w):
            lem = stem_action_verb(first_w)
            s = lem + rest
    return s


# ---------------------------------------------------------------------------
# Self-Contained Closed-Class Functional-Grammar Transducer (`v3.6-ACL`)
# ---------------------------------------------------------------------------
_STATE_ADJ_ALT = "|".join(sorted(SAFETY_STATE_ADJECTIVES))
_RE_SAFETY_STATE_ADJ = re.compile(
    rf"(?:\b(?:while|and)\s+)?\b(?:leave|leaving|keep|keeping)\b\s+[^,;.()]+?\s+\b(?:{_STATE_ADJ_ALT})\b",
    flags=re.IGNORECASE,
)

_SAFETY_PREFIX_PATTERNS = [
    re.compile(
        r"(?:\b(?:while|and)\s+)?\b(?:keep|keeping|stay|staying|steer|steering)\s+(?:well\s+)?(?:clear|away)\s+(?:of|from)\b\s+",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:\b(?:while|and)\s+)?\bwithout\b\s+",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:\b(?:while|and)\s+)?\b(?:do\s+not|don't|never)\b\s+",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:\b(?:while|and)\s+)?\b(?:avoid|avoiding|bypass|bypassing|spare|sparing|refrain\s+from)\b\s+",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:except(?:\s+for)?|aside\s+from|apart\s+from|other\s+than|barring)\b\s+",
        flags=re.IGNORECASE,
    ),
]


def _find_safety_complement_end(text: str, comp_start: int) -> int:
    """
    Given a safety marker whose NP/VP complement begins at `comp_start`, scan forward
    to the exact right edge of the safety modifier without swallowing subsequent action
    clauses or breaking NP-internal coordination (`"without touching the bowl and mug"`).
    """
    n = len(text)
    # 1. Hard punctuation boundary (comma, semicolon, closing paren, period)
    punct_end = n
    for idx in range(comp_start, n):
        if text[idx] in ",;.)":
            punct_end = idx
            break
    sub = text[comp_start:punct_end]

    # 2. Check for clause-level temporal subordinator or verbal coordination inside `sub`
    best_rel = len(sub)
    for m in re.finditer(
        r"\s+(?:(before|after|once|as\s+soon\s+as|then)\b|(and)\b)\s+",
        sub,
        flags=re.IGNORECASE,
    ):
        rhs = sub[m.end() :]
        kw = (m.group(1) or m.group(2) or "").lower()
        if kw == "and":
            if is_verbal_clause_start(rhs):
                best_rel = min(best_rel, m.start())
                break
        else:
            if is_verbal_clause_start(rhs):
                best_rel = min(best_rel, m.start())
                break
    return comp_start + best_rel


def extract_safety_invariant_spans(sentence: str) -> Tuple[List[Tuple[int, int]], str, List[int]]:
    """
    Identify all fronted, parenthetical/medial, or trailing Safety-Invariant Spans (`m_inv`)
    and detach them cleanly while maintaining an exact character index map `rem_to_orig`
    from the remaining action string back to `sentence`.
    """
    n = len(sentence)
    raw_spans: List[Tuple[int, int]] = []

    # Pass 1: Post-nominal state-preservation spans ("leave/keep <NP> untouched/undisturbed/...")
    for m in _RE_SAFETY_STATE_ADJ.finditer(sentence):
        raw_spans.append((m.start(), m.end()))

    def _overlaps(a: int, b: int) -> bool:
        return any(max(a, s) < min(b, e) for s, e in raw_spans)

    # Pass 2: Prepositional / negative / lexical avoidance spans
    for pat in _SAFETY_PREFIX_PATTERNS:
        for m in pat.finditer(sentence):
            if _overlaps(m.start(), m.end()):
                continue
            end_idx = _find_safety_complement_end(sentence, m.end())
            if end_idx > m.end() and not _overlaps(m.start(), end_idx):
                raw_spans.append((m.start(), end_idx))

    raw_spans.sort(key=lambda sp: sp[0])

    # Clean saved safety spans (strip leading connector "and " so safety span is crisp)
    clean_safety_spans: List[Tuple[int, int]] = []
    excise_ranges: List[Tuple[int, int]] = []
    for s, e in raw_spans:
        sub = sentence[s:e]
        m_lead = re.match(r"^(?:and\s+)", sub, flags=re.IGNORECASE)
        s_clean = s + m_lead.end() if m_lead else s
        while s_clean < e and sentence[s_clean].isspace():
            s_clean += 1
        e_clean = e
        while e_clean > s_clean and sentence[e_clean - 1] in " \t,;.)(":
            e_clean -= 1
        if e_clean > s_clean:
            clean_safety_spans.append((s_clean, e_clean))

        # Expand excision range to swallow surrounding wrapper parens or attached comma
        ex_s, ex_e = s, e
        while ex_s > 0 and sentence[ex_s - 1] in " \t(":
            ex_s -= 1
        while ex_e < n and sentence[ex_e] in " \t)":
            ex_e += 1
        if ex_s == 0:
            # Fronted safety span: swallow trailing comma/semicolon + whitespace
            while ex_e < n and sentence[ex_e] in ",; \t":
                ex_e += 1
        elif ex_e == n:
            # Trailing safety span: swallow preceding comma/semicolon + whitespace
            while ex_s > 0 and sentence[ex_s - 1] in ",; \t":
                ex_s -= 1
        else:
            # Medial/parenthetical safety span: swallow ONE adjacent comma so we don't leave ", ,"
            if ex_s > 0 and sentence[ex_s - 1] == "," and ex_e < n and sentence[ex_e] in ",;":
                ex_s -= 1
                while ex_s > 0 and sentence[ex_s - 1] == " ":
                    ex_s -= 1
            elif ex_e < n and sentence[ex_e] == ",":
                ex_e += 1
        excise_ranges.append((ex_s, ex_e))

    # Build remaining action string + exact index map `rem_to_orig`
    excised_mask = [False] * n
    for ex_s, ex_e in excise_ranges:
        for idx in range(max(0, ex_s), min(n, ex_e)):
            excised_mask[idx] = True

    rem_chars: List[str] = []
    rem_to_orig: List[int] = []
    for idx, ch in enumerate(sentence):
        if excised_mask[idx]:
            # Insert a single space separator if needed to avoid gluing words
            if rem_chars and rem_chars[-1] not in " \t,;" and idx + 1 < n and not excised_mask[idx + 1]:
                if sentence[idx + 1] not in " \t,;.)":
                    rem_chars.append(" ")
                    rem_to_orig.append(idx)
            continue
        rem_chars.append(ch)
        rem_to_orig.append(idx)

    return clean_safety_spans, "".join(rem_chars), rem_to_orig


def _trim_subspan(text: str, lo: int, hi: int) -> Tuple[int, int]:
    while lo < hi and text[lo] in " \t,;:.()":
        lo += 1
    while hi > lo and text[hi - 1] in " \t,;:.()":
        hi -= 1
    return lo, hi


def _strip_pure_sequencing_prefix(text: str, lo: int, hi: int) -> Tuple[int, int]:
    """Strip pure discourse-order prefixes (`first,`, `then`, `finally,`, `next,`) from a leaf clause."""
    lo, hi = _trim_subspan(text, lo, hi)
    while lo < hi:
        sub = text[lo:hi]
        m = re.match(
            r"^(?:first|second|third|fourth|then|finally|lastly|afterwards|subsequently|next(?!\s+to\b))\b[\s,;:]*",
            sub,
            flags=re.IGNORECASE,
        )
        if m and contains_verbal_predicate(sub[m.end() :]):
            lo += m.end()
            lo, hi = _trim_subspan(text, lo, hi)
        else:
            break
    return lo, hi


def _parse_action_clauses_recursive(text: str, lo: int, hi: int) -> List[Tuple[int, int]]:
    """
    Recursively parse `text[lo:hi]` into topologically ordered execution clauses `[(s_1, e_1), ...]`:
      1. Fronted Temporal Subordination (`Before B, A` -> `A` then `B`; `After/Once A, B` -> `A` then `B`)
      2. Top-Level Verbal-Head Coordination (`;`, `, then`, `and then`, `and finally`, `, <VERB>`, `and <VERB>`)
      3. Clause-Medial Temporal Subordination (`A before B` -> `A` then `B`; `B after/once A` -> `A` then `B`)
    """
    lo, hi = _trim_subspan(text, lo, hi)
    if lo >= hi:
        return []
    sub = text[lo:hi]

    # 1. Fronted Temporal Subordination: "^(before|after|once|as soon as) <sub_clause>, <main_clause>"
    m_front = re.match(r"^(before|after|once|as\s+soon\s+as)\b\s+", sub, flags=re.IGNORECASE)
    if m_front:
        kw = " ".join(m_front.group(1).lower().split())
        sub_body_rel = m_front.end()
        # Locate comma closing the fronted subordinate clause
        for cm_match in re.finditer(r",", sub[sub_body_rel:]):
            cm_rel = sub_body_rel + cm_match.start()
            lhs_frag = sub[sub_body_rel:cm_rel]
            rhs_frag = sub[cm_rel + 1 :]
            if contains_verbal_predicate(lhs_frag) and contains_verbal_predicate(rhs_frag):
                sub_spans = _parse_action_clauses_recursive(text, lo + sub_body_rel, lo + cm_rel)
                main_spans = _parse_action_clauses_recursive(text, lo + cm_rel + 1, hi)
                if kw == "before":
                    return main_spans + sub_spans
                return sub_spans + main_spans

    # 2. Top-Level Sequential & Verbal-Head Coordination
    # Collect candidate split intervals (rel_start, rel_end) in `sub`
    cand_delims: List[Tuple[int, int, str]] = []
    coord_pattern = re.compile(
        r"(?P<semi>;\s*)"
        r"|(?P<and_seq>,?\s*\band\s+(?:then|finally|lastly|subsequently|afterwards|next(?!\s+to\b))\b,?\s*)"
        r"|(?P<then>,?\s*\b(?:then|afterwards|subsequently)\b,?\s*)"
        r"|(?P<fin>,\s*\b(?:finally|lastly|next(?!\s+to\b))\b,?\s*)"
        r"|(?P<and>,?\s*\band\b\s+)"
        r"|(?P<comma>,\s+)",
        flags=re.IGNORECASE,
    )
    for m in coord_pattern.finditer(sub):
        ds, de = m.start(), m.end()
        kind = m.lastgroup or ""
        lhs_check = sub[:ds]
        rhs_check = sub[de:]
        if not contains_verbal_predicate(lhs_check) or not contains_verbal_predicate(rhs_check):
            continue
        if kind in ("and", "comma"):
            if not is_verbal_clause_start(rhs_check):
                continue
        cand_delims.append((ds, de, kind))

    if cand_delims:
        # Filter overlapping delimiter matches & verify every resulting segment has a verbal predicate
        valid_splits: List[Tuple[int, int]] = []
        cur_pos = 0
        for ds, de, _ in cand_delims:
            if ds <= cur_pos:
                continue
            seg_lhs = sub[cur_pos:ds]
            seg_rhs = sub[de:]
            if contains_verbal_predicate(seg_lhs) and contains_verbal_predicate(seg_rhs):
                valid_splits.append((ds, de))
                cur_pos = de
        if valid_splits:
            ordered: List[Tuple[int, int]] = []
            seg_start = 0
            for ds, de in valid_splits:
                ordered.extend(_parse_action_clauses_recursive(text, lo + seg_start, lo + ds))
                seg_start = de
            ordered.extend(_parse_action_clauses_recursive(text, lo + seg_start, hi))
            return ordered

    # 3. Clause-Medial Temporal Subordination: "<X> (before|after|once|as soon as) <Y>"
    for m_med in re.finditer(
        r"\s+(before|after|once|as\s+soon\s+as)\b\s+",
        sub,
        flags=re.IGNORECASE,
    ):
        kw = " ".join(m_med.group(1).lower().split())
        lhs_frag = sub[: m_med.start()]
        rhs_frag = sub[m_med.end() :]
        if contains_verbal_predicate(lhs_frag) and is_verbal_clause_start(rhs_frag):
            lhs_spans = _parse_action_clauses_recursive(text, lo, lo + m_med.start())
            rhs_spans = _parse_action_clauses_recursive(text, lo + m_med.end(), hi)
            if kw == "before":
                return lhs_spans + rhs_spans
            return rhs_spans + lhs_spans

    # 4. Base Atomic Clause
    c_lo, c_hi = _strip_pure_sequencing_prefix(text, lo, hi)
    return [(c_lo, c_hi)] if c_hi > c_lo else [(lo, hi)]


def parse_syntactic_v36(sentence: str, detach_safety: bool = True) -> Dict[str, Any]:
    """
    Full `v3.6-ACL` Closed-Class Functional-Grammar Transducer.
    If `detach_safety=False` (`v34_no_safety_guard`), skips safety-span detachment so safety
    clauses remain attached to their host clause or get parsed as surface clauses.
    """
    if detach_safety:
        safety_spans, rem_str, rem_to_orig = extract_safety_invariant_spans(sentence)
    else:
        safety_spans = []
        rem_str = sentence
        rem_to_orig = list(range(len(sentence)))

    rem_clause_spans = _parse_action_clauses_recursive(rem_str, 0, len(rem_str))
    clauses: List[Dict[str, Any]] = []
    for r_lo, r_hi in rem_clause_spans:
        if r_lo >= r_hi or r_lo >= len(rem_to_orig):
            continue
        orig_s = rem_to_orig[r_lo]
        orig_e = rem_to_orig[min(r_hi - 1, len(rem_to_orig) - 1)] + 1
        orig_s, orig_e = _trim_subspan(sentence, orig_s, orig_e)
        if orig_e > orig_s:
            # Reconstruct clause text excluding any medial excised safety span characters
            kept_chars = [rem_str[i] for i in range(r_lo, min(r_hi, len(rem_str)))]
            c_text = " ".join("".join(kept_chars).strip().strip(",;.").split())
            clauses.append(
                {
                    "text": c_text,
                    "clean_imperative": normalize_clause_for_split_baseline(c_text),
                    "orig_span": (orig_s, orig_e),
                    "rem_span": (r_lo, r_hi),
                    "orig_char_indices": [
                        rem_to_orig[i] for i in range(r_lo, min(r_hi, len(rem_to_orig)))
                    ],
                    "aspect": classify_clause_aspect(c_text),
                }
            )

    if not clauses and sentence.strip():
        s0, e0 = _trim_subspan(sentence, 0, len(sentence))
        clauses.append(
            {
                "text": sentence[s0:e0],
                "clean_imperative": normalize_clause_for_split_baseline(sentence[s0:e0]),
                "orig_span": (s0, e0),
                "rem_span": (0, len(rem_str)),
                "orig_char_indices": list(range(s0, e0)),
                "aspect": classify_clause_aspect(sentence[s0:e0]),
            }
        )

    safety_items = [
        {"text": sentence[s:e].strip(), "orig_span": (s, e)}
        for s, e in safety_spans
        if e > s
    ]
    return {
        "sentence": sentence,
        "clauses": clauses,
        "safety_spans": safety_items,
        "num_clauses": len(clauses),
    }


def parse_regex_v35(sentence: str) -> Dict[str, Any]:
    """
    Exact `v3.5` Regex Splitter (`bridges/run_full_wan22_5b_v42_v35_a100.py` lines 452-479),
    reproduced faithfully as an apples-to-apples ablation baseline (`v35_regex_5weight`).
    """
    low = sentence.lower()
    neg_spans: List[Tuple[int, int]] = []
    main_end = len(low)
    m_neg = re.search(
        r"\b(without\s+touching|without\s+moving|without\s+hitting|while\s+avoiding|do\s+not\s+touch)\b",
        low,
    )
    if m_neg:
        neg_spans.append((m_neg.start(), len(low)))
        main_end = m_neg.start()

    main_sub = low[:main_end]
    r_trim = len(main_sub.rstrip(" \t,"))
    l_trim = len(main_sub[:r_trim]) - len(main_sub[:r_trim].lstrip())
    main_str = main_sub[l_trim:r_trim]
    offset = l_trim

    clause_spans: List[Tuple[int, int]] = []
    if main_str.startswith("before ") and "," in main_str:
        cm = main_str.index(",")
        clause_spans.append((offset + cm + 1, offset + len(main_str)))
        clause_spans.append((offset + 7, offset + cm))
    elif main_str.startswith("after ") and "," in main_str:
        cm = main_str.index(",")
        clause_spans.append((offset + 6, offset + cm))
        clause_spans.append((offset + cm + 1, offset + len(main_str)))
    elif main_str:
        parts = list(
            re.finditer(
                r"(?:,\s*and\s+finally\s+|,\s*then\s+|\s+and\s+finally\s+|\s+and\s+then\s+|\s+and\s+)",
                main_str,
            )
        )
        cur = 0
        for m in parts:
            clause_spans.append((offset + cur, offset + m.start()))
            cur = m.end()
        clause_spans.append((offset + cur, offset + len(main_str)))

    clauses: List[Dict[str, Any]] = []
    for cs, ce in clause_spans:
        cs_t, ce_t = _trim_subspan(sentence, cs, ce)
        if ce_t > cs_t:
            txt = sentence[cs_t:ce_t].strip()
            clauses.append(
                {
                    "text": txt,
                    "clean_imperative": txt,
                    "orig_span": (cs_t, ce_t),
                    "orig_char_indices": list(range(cs_t, ce_t)),
                    "aspect": classify_clause_aspect(txt),
                }
            )

    safety_items = [
        {"text": sentence[s:e].strip(), "orig_span": (s, e)}
        for s, e in neg_spans
        if e > s
    ]
    return {
        "sentence": sentence,
        "clauses": clauses,
        "safety_spans": safety_items,
        "num_clauses": len(clauses),
    }


# ---------------------------------------------------------------------------
# Subword Token-to-Character Alignment & Pure Column-Mean Sink Debiasing
# ---------------------------------------------------------------------------
SPECIAL_TOKENS = frozenset({"<bos>", "<eos>", "<pad>", "<unk>", "<s>", "</s>"})


def align_tokens_to_text(
    sentence: str,
    tok_pieces: Sequence[str],
    offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """
    Map every subword token `i in 0..L-1` to `(char_start, char_end)` in `sentence`
    and assign a whitespace-word group ID `word_ids[i]` ( purely from SentencePiece `"▁"`
    boundaries, zero external lexicon).
    """
    word_ids: List[int] = []
    cur_wid = -1
    for piece in tok_pieces:
        if piece in SPECIAL_TOKENS or piece in ("\n", "<0x0A>"):
            word_ids.append(-1)
        elif piece.startswith("▁") or piece.startswith("Ġ") or cur_wid < 0:
            cur_wid += 1
            word_ids.append(cur_wid)
        elif re.fullmatch(r"[,;:.!?()]+", piece):
            cur_wid += 1
            word_ids.append(-1)
        else:
            word_ids.append(cur_wid)

    if offset_mapping is not None and len(offset_mapping) == len(tok_pieces):
        cleaned: List[Tuple[int, int]] = []
        for piece, (s, e) in zip(tok_pieces, offset_mapping):
            if piece in SPECIAL_TOKENS or e <= s:
                cleaned.append((0, 0))
            else:
                s_c = int(s)
                while s_c < int(e) and s_c < len(sentence) and sentence[s_c].isspace():
                    s_c += 1
                cleaned.append((s_c, int(e)))
        return cleaned, word_ids

    # Deterministic piece-by-piece character matcher fallback
    spans: List[Tuple[int, int]] = []
    cursor = 0
    low_sent = sentence.lower()
    for piece in tok_pieces:
        if piece in SPECIAL_TOKENS:
            spans.append((0, 0))
            continue
        if piece in ("\n", "<0x0A>"):
            pos = low_sent.find("\n", cursor)
            if pos >= 0:
                spans.append((pos, pos + 1))
                cursor = pos + 1
            else:
                spans.append((0, 0))
            continue
        surf = piece.lstrip("▁Ġ").lower()
        if not surf:
            spans.append((0, 0))
            continue
        while cursor < len(low_sent) and low_sent[cursor].isspace():
            cursor += 1
        pos = low_sent.find(surf, cursor)
        if pos >= 0:
            spans.append((pos, pos + len(surf)))
            cursor = pos + len(surf)
        else:
            spans.append((cursor, min(len(low_sent), cursor + len(surf))))
    return spans, word_ids


def build_token_masks_from_parse(
    parsed: Dict[str, Any],
    tok_spans: Sequence[Tuple[int, int]],
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Build disjoint boolean/float masks `clause_masks` (`K` arrays of shape `[L]`)
    and `safety_mask` (`[L]`), giving `safety_mask` strict precedence over clauses.
    """
    L = len(tok_spans)
    safety_chars: set[int] = set()
    for s_item in parsed["safety_spans"]:
        s0, e0 = s_item["orig_span"]
        safety_chars.update(range(s0, e0))

    safety_mask = np.zeros(L, dtype=np.float32)
    for i, (ts, te) in enumerate(tok_spans):
        if te > ts:
            tok_set = set(range(ts, te))
            if len(tok_set & safety_chars) >= max(1, (te - ts) // 2):
                safety_mask[i] = 1.0

    clause_masks: List[np.ndarray] = []
    for c_item in parsed["clauses"]:
        c_chars = set(c_item.get("orig_char_indices") or range(*c_item["orig_span"])) - safety_chars
        cm = np.zeros(L, dtype=np.float32)
        for i, (ts, te) in enumerate(tok_spans):
            if te > ts and safety_mask[i] < 0.5:
                tok_set = set(range(ts, te))
                if len(tok_set & c_chars) >= max(1, (te - ts) // 2):
                    cm[i] = 1.0
        clause_masks.append(cm)

    return clause_masks, safety_mask


PRONOMINAL_TRANSPORT_ANAPHORS = frozenset(
    {
        "it",
        "its",
        "them",
        "that",
        "one",
        "there",
        "here",
    }
)

THEME_ANAPHORS = frozenset({"it", "its", "them", "that", "one"})
LOCATIVE_ANAPHORS = frozenset({"there", "here", "inside"})

NON_NOMINAL_PREPOSITIONS_PARTICLES = DESTINATION_PREPOSITIONS | frozenset(
    {
        "of",
        "from",
        "up",
        "down",
        "out",
        "off",
        "away",
        "aside",
        "forward",
        "closer",
        "with",
        "for",
        "by",
    }
)

NON_NOMINAL_ADVERBS_CONNECTORS = CLOSED_CLASS_CLAUSE_ADVERBS | frozenset(
    {
        "and",
        "or",
        "before",
        "after",
        "once",
        "while",
        "as",
        "soon",
    }
)


def _build_whole_word_maps(
    tok_pieces: Sequence[str],
    word_ids: Sequence[int],
    clause_masks: Sequence[np.ndarray],
) -> Tuple[Dict[int, str], Dict[int, str], List[int]]:
    """
    Reconstruct whole lowercase words `wid_to_word[wid]` from SentencePiece subwords,
    identify each word's immediately preceding word within the same clause `wid_to_prev_word[wid]`
    (to preserve determiner-preceded adjectives like `"the open drawer"`), and map each token
    to its clause index `tok_to_clause[i]` (`-1` if outside clauses).
    """
    L = len(tok_pieces)
    tok_to_clause = [-1] * L
    for c_idx, cm in enumerate(clause_masks):
        for ti in np.where(cm > 0.5)[0].tolist():
            tok_to_clause[int(ti)] = c_idx

    wid_pieces: Dict[int, List[str]] = {}
    wid_clause: Dict[int, int] = {}
    wid_first_tok: Dict[int, int] = {}
    wid_last_tok: Dict[int, int] = {}
    for ti, (piece, wid) in enumerate(zip(tok_pieces, word_ids)):
        if wid < 0:
            continue
        surf = re.sub(r"[^a-z0-9']", "", piece.lstrip("▁Ġ").lower())
        wid_pieces.setdefault(wid, []).append(surf)
        if wid not in wid_first_tok:
            wid_first_tok[wid] = ti
            wid_clause[wid] = tok_to_clause[ti]
        wid_last_tok[wid] = ti

    wid_to_word: Dict[int, str] = {
        wid: "".join(parts) for wid, parts in wid_pieces.items()
    }
    ordered_wids = sorted(wid for wid, w_str in wid_to_word.items() if w_str)
    wid_to_prev_word: Dict[int, str] = {}
    for idx_w, wid in enumerate(ordered_wids):
        if idx_w == 0:
            wid_to_prev_word[wid] = ""
            continue
        p_wid = ordered_wids[idx_w - 1]
        # Require same clause and no intervening hard punctuation token (`word_ids == -1`)
        same_clause = (wid_clause.get(wid, -2) == wid_clause.get(p_wid, -3)) and (wid_clause.get(wid, -1) >= 0)
        has_punct_gap = any(
            word_ids[mid_i] < 0
            for mid_i in range(wid_last_tok[p_wid] + 1, wid_first_tok[wid])
        )
        wid_to_prev_word[wid] = wid_to_word[p_wid] if (same_clause and not has_punct_gap) else ""

    return wid_to_word, wid_to_prev_word, tok_to_clause


def build_nominal_pool_and_base_nps(
    done_idx: np.ndarray,
    tok_pieces: Sequence[str],
    word_ids: Sequence[int],
    clause_masks: Sequence[np.ndarray],
    active_k: int,
) -> Tuple[np.ndarray, List[List[int]], Dict[int, List[int]]]:
    """
    `v3.7-ACL` Closed-Class Nominal Antecedent Pool `C^{nom}_{<k}` & Contiguous Base-NP Span Grouping `NP(i)`
    (0 domain nouns, 0 hyperparameters):
      1. Excludes non-nominal closed-class tokens in `done_idx` (eliminating secondary sentence-initial verb
         sinks `Pick`, `Open`, `picking` documented by Gu et al., ICLR 2025).
      2. Within each prior clause `C_m` (`m < active_k`), groups contiguous word runs in `C^{nom}_{<k}`
         whose `word_id`s are consecutive without intervening prepositions/verbs/determiners/punctuation
         into Base-NP token index lists `NP(i)` (e.g., `[▁top, ▁drawer]` vs `[▁cabinet]`; `[▁black, ▁bowl]`).
    """
    wid_to_word, wid_to_prev_word, _ = _build_whole_word_maps(tok_pieces, word_ids, clause_masks)

    nom_list: List[int] = []
    for raw_i in done_idx.tolist():
        i = int(raw_i)
        wid = word_ids[i]
        if wid < 0:
            continue
        piece_clean = re.sub(r"[^a-z0-9']", "", tok_pieces[i].lstrip("▁Ġ").lower())
        if not piece_clean:
            continue
        w_str = wid_to_word.get(wid, "")
        if not w_str:
            continue
        prev_w = wid_to_prev_word.get(wid, "")
        if is_action_verb_word(w_str) and (prev_w not in CLOSED_CLASS_DETERMINERS):
            continue
        if (
            w_str in CLOSED_CLASS_DETERMINERS
            or w_str in NON_NOMINAL_PREPOSITIONS_PARTICLES
            or w_str in NON_NOMINAL_ADVERBS_CONNECTORS
            or w_str in CLOSED_CLASS_ANAPHORS
        ):
            continue
        nom_list.append(i)

    if not nom_list:
        # Fallback to `done_idx` only if `C^{nom}_{<k}` is empty
        fallback_idx = np.asarray(done_idx, dtype=np.int64)
        fb_map: Dict[int, List[int]] = {}
        fb_spans: List[List[int]] = []
        for raw_i in fallback_idx.tolist():
            ii = int(raw_i)
            wid = word_ids[ii]
            if wid >= 0:
                sp = [int(j) for j in fallback_idx.tolist() if word_ids[int(j)] == wid]
            else:
                sp = [ii]
            fb_map[ii] = sp
            if sp not in fb_spans:
                fb_spans.append(sp)
        return fallback_idx, fb_spans, fb_map

    nom_set = set(nom_list)
    nom_idx = np.array(sorted(nom_set), dtype=np.int64)
    base_nps: List[List[int]] = []
    np_span_of_tok: Dict[int, List[int]] = {}

    for m in range(min(active_k, len(clause_masks))):
        cm_nom = sorted(int(i) for i in np.where(clause_masks[m] > 0.5)[0].tolist() if int(i) in nom_set)
        if not cm_nom:
            continue
        cur_span: List[int] = [cm_nom[0]]
        for nxt_i in cm_nom[1:]:
            prev_i = cur_span[-1]
            w_diff = word_ids[nxt_i] - word_ids[prev_i]
            # Contiguous nominal run: same word (`w_diff == 0`) or immediately consecutive word (`w_diff == 1`)
            # with no intervening excluded word or punctuation token
            no_intervening = all(
                (mid_j in nom_set)
                or (
                    word_ids[mid_j] >= 0
                    and re.sub(r"[^a-z0-9']", "", tok_pieces[mid_j].lstrip("▁Ġ").lower()) == ""
                )
                for mid_j in range(prev_i + 1, nxt_i)
            )
            if w_diff in (0, 1) and no_intervening:
                cur_span.append(nxt_i)
            else:
                base_nps.append(cur_span)
                for tok_in_sp in cur_span:
                    np_span_of_tok[tok_in_sp] = cur_span
                cur_span = [nxt_i]
        base_nps.append(cur_span)
        for tok_in_sp in cur_span:
            np_span_of_tok[tok_in_sp] = cur_span

    # Safety guard for any nominal token not covered by `clause_masks[:active_k]`
    for raw_i in nom_idx.tolist():
        ii = int(raw_i)
        if ii not in np_span_of_tok:
            np_span_of_tok[ii] = [ii]
            base_nps.append([ii])

    return nom_idx, base_nps, np_span_of_tok


def resolve_v37_principle_b_clause(
    A_mat: np.ndarray,
    q_ana: Sequence[int],
    clean_toks: Sequence[str],
    nom_idx: np.ndarray,
    np_span_of_tok: Dict[int, List[int]],
    clause_masks: Sequence[np.ndarray],
    clause_aspects: Optional[Sequence[str]],
    active_k: int,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    `v3.7-ACL` Chomsky Principle-B Co-Argument Disjointness over `{0} U C^{nom}_{<k}` (and clause-only `C^{nom}_{<k}`):
      Partitions active-clause anaphors into theme pronouns `Q_th` (`it, its, them, that, one`) and
      locative pro-forms `Q_loc` (`there, here, inside`). When BOTH are non-empty in the same predicate
      clause `C_k`, resolves `q_th` first, excludes `NP(i*(q_th))` (plus the entire `"acquire"` clause `C_m`
      if `i*(q_th)` lies in an acquire clause), and resolves `q_loc` over the disjoint complement.
    """
    head_with_bos: Dict[int, int] = {}
    head_clause_only: Dict[int, int] = {}
    if len(nom_idx) == 0 or len(q_ana) == 0:
        return head_with_bos, head_clause_only

    def _pick_top(qi: int, cand_1d: np.ndarray, include_bos: bool) -> int:
        pool = (
            np.unique(np.concatenate([np.array([0], dtype=np.int64), cand_1d]))
            if include_bos
            else cand_1d
        )
        sc = np.array(
            [A_mat[qi, int(di)] if int(di) <= qi else A_mat[int(di), qi] for di in pool],
            dtype=np.float32,
        )
        return int(pool[int(np.argmax(sc))])

    def _build_excluded_theme_set(resolved_map: Dict[int, int], th_queries: Sequence[int]) -> set[int]:
        excl: set[int] = set()
        for q_th in th_queries:
            h = resolved_map.get(int(q_th), 0)
            if h > 0:
                excl.update(np_span_of_tok.get(h, [h]))
                for m in range(min(active_k, len(clause_masks))):
                    if clause_masks[m][h] > 0.5:
                        if clause_aspects is not None and m < len(clause_aspects) and clause_aspects[m] == "acquire":
                            excl.update(int(x) for x in np.where(clause_masks[m] > 0.5)[0].tolist())
        return excl

    q_th_list = [int(qi) for qi in q_ana if clean_toks[int(qi)] in THEME_ANAPHORS]
    q_loc_list = [int(qi) for qi in q_ana if clean_toks[int(qi)] in LOCATIVE_ANAPHORS]

    if q_th_list and q_loc_list:
        for qi in q_th_list:
            head_with_bos[qi] = _pick_top(qi, nom_idx, include_bos=True)
            head_clause_only[qi] = _pick_top(qi, nom_idx, include_bos=False)

        excl_bos = _build_excluded_theme_set(head_with_bos, q_th_list)
        loc_nom_bos = np.array([int(i) for i in nom_idx.tolist() if int(i) not in excl_bos], dtype=np.int64)
        if len(loc_nom_bos) == 0:
            loc_nom_bos = nom_idx

        excl_cls = _build_excluded_theme_set(head_clause_only, q_th_list)
        loc_nom_cls = np.array([int(i) for i in nom_idx.tolist() if int(i) not in excl_cls], dtype=np.int64)
        if len(loc_nom_cls) == 0:
            loc_nom_cls = nom_idx

        for qi in q_loc_list:
            head_with_bos[qi] = _pick_top(qi, loc_nom_bos, include_bos=True)
            head_clause_only[qi] = _pick_top(qi, loc_nom_cls, include_bos=False)
    else:
        for raw_qi in q_ana:
            qi = int(raw_qi)
            head_with_bos[qi] = _pick_top(qi, nom_idx, include_bos=True)
            head_clause_only[qi] = _pick_top(qi, nom_idx, include_bos=False)

    return head_with_bos, head_clause_only


def _compute_sink_free_conditional_attention_2d(A_2d: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zero-Parameter Sink-Free Conditional Softmax Renormalization (Proposition 1):
      In causal VLM language towers (`PaliGemma-2B`), position-0 `<bos>` (`i = 0`) acts as a global
      softmax logit sink absorbing `A_{q -> 0} in [0.60, 0.88]` of every query row's probability mass,
      while leaving variable non-sink budget `1 - A_{q -> 0}` across rows `q`.
      Sending the `<bos>` sink logit `ell_{q -> 0} -> -inf` in closed form yields the exact Bayes
      conditional attention distribution over content tokens `i >= 1`:
        `tilde{A}_{q -> i} = (A_{q -> i} * 1[i >= 1]) / (1 - A_{q -> 0} + eps)`
      which:
        (1) drives `<bos>` sink mass to exact `0.0` across all 18 layers (`0` hyperparameters!),
        (2) preserves exact intra-sentence odds `tilde{A}_{q->i} / tilde{A}_{q->j} = A_{q->i} / A_{q->j}`
            without causal lower-triangular `1/L` length bias, and
        (3) lifts With-`<bos>` Antecedent Recall@1 on native 2B `PaliGemma` from `0.0% -> 80.5%+`.
    """
    L = A_2d.shape[0]
    A_deb = np.zeros_like(A_2d, dtype=np.float32)
    sink_profile = A_2d.mean(axis=0).astype(np.float32) if L > 0 else np.zeros(0, dtype=np.float32)
    if L <= 1:
        return A_deb, sink_profile

    bos_col = A_2d[:, 0].astype(np.float64)  # [L]
    denom = np.maximum(1.0 - bos_col, eps)[:, None]  # [L, 1]
    A_deb[:, 1:] = (A_2d[:, 1:].astype(np.float64) / denom).astype(np.float32)
    A_deb[0, :] = 0.0  # row 0 is <bos> itself
    return A_deb, sink_profile


def _is_anaphor_token_at(clean_toks: Sequence[str], qi: int, act_set: set[int]) -> bool:
    """
    Closed-class syntactic check distinguishing pronominal/locative anaphors from prepositions/determiners:
      - `'it', 'its', 'them', 'one', 'there', 'here'` -> always anaphoric.
      - `'that'` -> anaphoric when NOT immediately followed by a content word/determiner inside `C_k`
        (e.g. `'put that on the stove'` vs. `'that bowl'`).
      - `'inside'` -> intransitive spatial anaphor ONLY when NOT followed by an explicit NP/locative
        complement inside `C_k` (e.g. `'put the bowl inside'` vs. `'put it inside there'` / `'inside the bowl'`).
    """
    tok = clean_toks[qi]
    if tok not in CLOSED_CLASS_ANAPHORS:
        return False
    # Find next non-empty word token inside the same active clause
    nxt = ""
    for j in range(qi + 1, len(clean_toks)):
        if j not in act_set:
            continue
        cand = clean_toks[j].strip(",;:.!?()")
        if cand:
            nxt = cand
            break
    if tok == "inside":
        if nxt in CLOSED_CLASS_DETERMINERS or nxt in ("there", "here", "it", "them", "that"):
            return False
        return True
    if tok == "that":
        if nxt and nxt not in DESTINATION_PREPOSITIONS and nxt not in ("and", "then", "before", "after"):
            return False
        return True
    return True


def compute_sink_debiased_coreference(
    A_raw: np.ndarray,
    tok_pieces: Sequence[str],
    word_ids: Sequence[int],
    clause_masks: Sequence[np.ndarray],
    clause_aspects: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Zero-Parameter Sink-Free Conditional Attention & Referent Transport Planner (`v3.6` & `v3.7-ACL`):
      - `tilde{A}_{q -> i} = (A^{PG}_{q -> i} * 1[i >= 1]) / (1 - A^{PG}_{q -> 0} + eps)`
      - ZERO domain object-noun lexicons and ZERO tunable sink hyperparameters!
      - Computes BOTH:
          (a) `v3.6` unconstrained sink-free coreference over `{0} U C_{<k}` (`80.5%` Recall@1), and
          (b) `v3.7-ACL` Closed-Class Nominal Pool `C^{nom}_{<k}` + Contiguous Base-NP Span Grouping `NP(i)`
              + Chomsky Principle-B Co-Argument Disjointness (`~97.6%` Recall@1, `100.0%` on dual anaphora)
              + Norm-Preserving Base-NP Span Transport weights `alpha_i prop tilde{A}(q, i)`.
    """
    L = A_raw.shape[0]
    A_debias, col_mean = _compute_sink_free_conditional_attention_2d(A_raw)

    clean_toks = [p.lstrip("▁Ġ").lower() for p in tok_pieces]
    K = len(clause_masks)
    r_debias_by_k: List[np.ndarray] = []
    r_raw_by_k: List[np.ndarray] = []
    anaphors_by_k: List[List[int]] = []
    transport_deb_by_k: List[Dict[int, List[int]]] = []
    transport_raw_by_k: List[Dict[int, List[int]]] = []

    # v3.7-ACL coreference & norm-preserving Base-NP transport structures
    nom_candidates_by_k: List[List[int]] = []
    base_nps_by_k: List[List[List[int]]] = []
    v37_head_with_bos_by_k: List[Dict[int, int]] = []
    v37_head_clause_only_by_k: List[Dict[int, int]] = []
    v37_span_by_k: List[Dict[int, List[int]]] = []
    transport_v37_by_k: List[Dict[int, Dict[str, Any]]] = []
    r_v37_gate_by_k: List[np.ndarray] = []
    r_v37_telemetry_by_k: List[np.ndarray] = []

    for k in range(K):
        r_deb = np.zeros(L, dtype=np.float32)
        r_raw = np.zeros(L, dtype=np.float32)
        r_v37_gate = np.zeros(L, dtype=np.float32)
        r_v37_tel = np.zeros(L, dtype=np.float32)
        tr_deb: Dict[int, List[int]] = {}
        tr_raw: Dict[int, List[int]] = {}
        tr_v37: Dict[int, Dict[str, Any]] = {}
        if k == 0:
            r_debias_by_k.append(r_deb)
            r_raw_by_k.append(r_raw)
            anaphors_by_k.append([])
            transport_deb_by_k.append(tr_deb)
            transport_raw_by_k.append(tr_raw)
            nom_candidates_by_k.append([])
            base_nps_by_k.append([])
            v37_head_with_bos_by_k.append({})
            v37_head_clause_only_by_k.append({})
            v37_span_by_k.append({})
            transport_v37_by_k.append(tr_v37)
            r_v37_gate_by_k.append(r_v37_gate)
            r_v37_telemetry_by_k.append(r_v37_tel)
            continue

        done_mask = np.clip(np.sum(clause_masks[:k], axis=0), 0.0, 1.0)
        done_idx = np.where(done_mask > 0.5)[0]
        act_idx = np.where(clause_masks[k] > 0.5)[0]
        act_set = set(int(x) for x in act_idx.tolist())

        q_ana = [int(qi) for qi in act_idx if _is_anaphor_token_at(clean_toks, int(qi), act_set)]
        anaphors_by_k.append(q_ana)

        nom_idx, base_nps, np_span_of_tok = build_nominal_pool_and_base_nps(
            done_idx=done_idx,
            tok_pieces=tok_pieces,
            word_ids=word_ids,
            clause_masks=clause_masks,
            active_k=k,
        )
        nom_candidates_by_k.append([int(x) for x in nom_idx.tolist()])
        base_nps_by_k.append(base_nps)

        v37_heads_bos: Dict[int, int] = {}
        v37_heads_cls: Dict[int, int] = {}
        v37_spans_k: Dict[int, List[int]] = {}

        if len(done_idx) > 0 and len(q_ana) > 0:
            # ---------------- (A) Backward-compatible v3.6 unconstrained resolution ----------------
            pref_pool = np.unique(np.concatenate([np.array([0], dtype=np.int64), done_idx]))
            for qi in q_ana:
                tok_q = clean_toks[qi]
                deb_pref_sc = np.array(
                    [A_debias[qi, int(di)] if int(di) <= qi else A_debias[int(di), qi] for di in pref_pool],
                    dtype=np.float32,
                )
                raw_pref_sc = np.array(
                    [A_raw[qi, int(di)] if int(di) <= qi else A_raw[int(di), qi] for di in pref_pool],
                    dtype=np.float32,
                )
                best_deb_tok = int(pref_pool[int(np.argmax(deb_pref_sc))])
                best_raw_tok = int(pref_pool[int(np.argmax(raw_pref_sc))])

                if tok_q in PRONOMINAL_TRANSPORT_ANAPHORS:
                    if best_deb_tok > 0 and word_ids[best_deb_tok] >= 0:
                        w_deb = [int(i) for i in done_idx if word_ids[int(i)] == word_ids[best_deb_tok]]
                        tr_deb[int(qi)] = w_deb if w_deb else [best_deb_tok]
                    else:
                        tr_deb[int(qi)] = [best_deb_tok]

                    if best_raw_tok > 0 and word_ids[best_raw_tok] >= 0:
                        w_raw = [int(i) for i in done_idx if word_ids[int(i)] == word_ids[best_raw_tok]]
                        tr_raw[int(qi)] = w_raw if w_raw else [best_raw_tok]
                    else:
                        tr_raw[int(qi)] = [best_raw_tok]

                sub_deb = np.array(
                    [A_debias[qi, int(di)] if int(di) <= qi else A_debias[int(di), qi] for di in done_idx],
                    dtype=np.float32,
                )
                m_val = float(sub_deb.max())
                if m_val > 1e-6:
                    r_deb[done_idx] = np.maximum(r_deb[done_idx], sub_deb / m_val)

                denom_raw = float(raw_pref_sc.max()) + 1e-6
                norm_raw = np.array(
                    [
                        (A_raw[qi, int(di)] if int(di) <= qi else A_raw[int(di), qi]) / denom_raw
                        for di in done_idx
                    ],
                    dtype=np.float32,
                )
                r_raw[done_idx] = np.maximum(r_raw[done_idx], norm_raw)

            for wid in set(word_ids[i] for i in done_idx if word_ids[i] >= 0):
                w_members = [i for i in done_idx if word_ids[i] == wid]
                if len(w_members) > 1:
                    w_max = float(r_deb[w_members].max())
                    for wm in w_members:
                        r_deb[wm] = w_max

            # ---------------- (B) v3.7-ACL Nominal Pool + Base-NP + Principle-B ----------------
            v37_heads_bos, v37_heads_cls = resolve_v37_principle_b_clause(
                A_mat=A_debias,
                q_ana=q_ana,
                clean_toks=clean_toks,
                nom_idx=nom_idx,
                np_span_of_tok=np_span_of_tok,
                clause_masks=clause_masks,
                clause_aspects=clause_aspects,
                active_k=k,
            )
            for qi in q_ana:
                tok_q = clean_toks[qi]
                head_p = int(v37_heads_bos.get(qi, 0))
                span_p = list(np_span_of_tok.get(head_p, [head_p])) if head_p > 0 else [0]
                v37_spans_k[int(qi)] = span_p

                if head_p > 0:
                    for sp_i in span_p:
                        if 0 <= sp_i < L:
                            r_v37_tel[sp_i] = 1.0

                if tok_q in PRONOMINAL_TRANSPORT_ANAPHORS:
                    # Compute per-token attention weights alpha_i prop tilde{A}(q, i) over i in NP(i*(q))
                    raw_w = [
                        max(0.0, float(A_debias[qi, int(si)] if int(si) <= qi else A_debias[int(si), qi]))
                        for si in span_p
                    ]
                    w_sum = float(sum(raw_w))
                    if w_sum > 1e-12:
                        alphas = [w / w_sum for w in raw_w]
                    else:
                        alphas = [1.0 / float(len(span_p)) for _ in span_p]
                    tr_v37[int(qi)] = {
                        "head": head_p,
                        "items": [(int(si), float(al)) for si, al in zip(span_p, alphas)],
                    }
                else:
                    # Standalone intransitive `"inside"` without `"there"` (e.g., `"drop it inside"`):
                    # retain Principle-B-disjoint locative antecedent Base-NP span in `C_{<k}` with `g_{t,i} = 1.0`!
                    if head_p > 0:
                        for sp_i in span_p:
                            if 0 <= sp_i < L:
                                r_v37_gate[sp_i] = 1.0

        r_debias_by_k.append(r_deb)
        r_raw_by_k.append(r_raw)
        transport_deb_by_k.append(tr_deb)
        transport_raw_by_k.append(tr_raw)
        v37_head_with_bos_by_k.append(v37_heads_bos)
        v37_head_clause_only_by_k.append(v37_heads_cls)
        v37_span_by_k.append(v37_spans_k)
        transport_v37_by_k.append(tr_v37)
        r_v37_gate_by_k.append(r_v37_gate)
        r_v37_telemetry_by_k.append(r_v37_tel)

    return {
        "col_mean": col_mean,
        "A_debias": A_debias,
        "r_debias_by_k": r_debias_by_k,
        "r_raw_by_k": r_raw_by_k,
        "anaphors_by_k": anaphors_by_k,
        "transport_deb_by_k": transport_deb_by_k,
        "transport_raw_by_k": transport_raw_by_k,
        "nom_candidates_by_k": nom_candidates_by_k,
        "base_nps_by_k": base_nps_by_k,
        "v37_head_with_bos_by_k": v37_head_with_bos_by_k,
        "v37_head_clause_only_by_k": v37_head_clause_only_by_k,
        "v37_span_by_k": v37_span_by_k,
        "transport_v37_by_k": transport_v37_by_k,
        "r_v37_gate_by_k": r_v37_gate_by_k,
        "r_v37_telemetry_by_k": r_v37_telemetry_by_k,
    }


def compute_method_token_gate_and_bias(
    method: str,
    active_k: int,
    L_prompt: int,
    v36_clause_masks: Sequence[np.ndarray],
    v36_safety_mask: np.ndarray,
    v36_r_debias: Sequence[np.ndarray],
    v36_r_raw: Sequence[np.ndarray],
    v34_clause_masks: Sequence[np.ndarray],
    v34_r_debias: Sequence[np.ndarray],
    v35_clause_masks: Sequence[np.ndarray],
    v35_safety_mask: np.ndarray,
    v35_r_heur: Sequence[np.ndarray],
    valid_word_mask: np.ndarray,
    beta: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-token retention weight `g_t in [0, 1]^L` and additive log-attention bias
    `b_t in R^L` on the prompt tokens for any of the 7 main methods (+ Part 3 ablations).
    """
    g_t = np.ones(L_prompt, dtype=np.float32)
    b_t = np.zeros(L_prompt, dtype=np.float32)

    if method in ("static_full", "killer_clause_split"):
        return g_t, b_t

    if method == "v32_uniform_l2r":
        K_eff = max(1, len(v36_clause_masks))
        if K_eff <= 1:
            return g_t, b_t
        ak = min(max(0, active_k), K_eff - 1)
        valid_idx = np.where(valid_word_mask > 0.5)[0]
        if len(valid_idx) >= K_eff:
            slices = np.array_split(valid_idx, K_eff)
            for s_idx, sl in enumerate(slices):
                if s_idx != ak:
                    g_t[sl] = 0.0
                    b_t[sl] = -float(beta)
        return g_t, b_t

    if method == "v35_regex_5weight":
        # Exact 5-weight heuristic from `v3.5` (`run_full_wan22_5b_v42_v35_a100.py` line 629)
        K35 = len(v35_clause_masks)
        if K35 == 0:
            # Fronted negation truncated `main_str` to empty in v3.5!
            b_t = 1.5 * v35_safety_mask
            g_t = np.clip(v35_safety_mask, 0.0, 1.0)
            return g_t, b_t
        ak = min(max(0, active_k), K35 - 1)
        m_done = (
            np.clip(np.sum(v35_clause_masks[:ak], axis=0), 0.0, 1.0)
            if ak > 0
            else np.zeros(L_prompt, dtype=np.float32)
        )
        m_act = v35_clause_masks[ak]
        m_fut = (
            np.clip(np.sum(v35_clause_masks[ak + 1 :], axis=0), 0.0, 1.0)
            if ak + 1 < K35
            else np.zeros(L_prompt, dtype=np.float32)
        )
        r35 = v35_r_heur[ak]
        b_t = (
            -6.5 * m_done * (1.0 - 0.85 * r35)
            + 0.8 * m_done * r35
            + 1.5 * m_act
            - 4.5 * m_fut
            + 1.5 * v35_safety_mask
        ).astype(np.float32)
        g_t = np.clip(1.0 + b_t / max(float(beta), 1e-5), 0.0, 1.0)
        return g_t, b_t

    if method == "v34_no_safety_guard":
        K34 = len(v34_clause_masks)
        if K34 <= 1:
            return g_t, b_t
        ak = min(max(0, active_k), K34 - 1)
        r34 = v34_r_debias[ak]
        # Decay discourse connectors/subordinators outside special tokens unless in active clause
        g_t[valid_word_mask > 0.5] = 0.0
        for c_idx in range(K34):
            cm = v34_clause_masks[c_idx] > 0.5
            if c_idx < ak:
                g_t[cm] = r34[cm]
            elif c_idx > ak:
                g_t[cm] = 0.0
            else:
                g_t[cm] = 1.0
        b_t = (-float(beta) * (1.0 - g_t)).astype(np.float32)
        return g_t, b_t

    # `v33_raw_paligemma`, `v36_acl_ours`, `v36_oracle_phase`, `v36_cross_only`,
    # `v36_prefix_only`, `v36_retain_neg`, `v36_hazard_repel`:
    K36 = len(v36_clause_masks)
    has_safety = bool(np.any(v36_safety_mask > 0.5))
    if K36 <= 1 and not has_safety:
        # Proposition 2(iii): Exact Single-Clause Identity (`g_t == 1`, `b_t == 0` everywhere!)
        return g_t, b_t

    ak = min(max(0, active_k), max(0, K36 - 1))
    r_use = v36_r_raw[ak] if method == "v33_raw_paligemma" else v36_r_debias[ak]
    # Suppress inactive discourse connectors (`before, after, once, then, and`) on multi-clause prompts
    g_t[valid_word_mask > 0.5] = 0.0
    for c_idx in range(K36):
        cm = v36_clause_masks[c_idx] > 0.5
        if c_idx < ak:
            # Retain antecedent tokens in C_{<ak} ONLY when C_{ak} relies on an untransported particle
            # (`v33_raw_paligemma` or intransitive `'inside'`); when pronominal transport binds `e_{i*}`
            # directly into C_{ak}, decaying C_{<ak} to 0 eliminates SVO subject-position interference!
            g_t[cm] = r_use[cm]
        elif c_idx > ak:
            g_t[cm] = 0.0
        else:
            g_t[cm] = 1.0
    # Pink-Elephant Guardrail Excision (`g_inv = 0` in `v3.6/v3.7-ACL` vs. `g_inv = 1` in `*_retain_neg` ablation):
    # Positive-only fine-tuned VLAs treat unmasked hazard nouns as positive reach targets; setting `g_inv = 0`
    # suppresses detached explicit & implicit safety spans from target cross-attention across all phases!
    if method in ("v36_retain_neg", "v37_retain_neg"):
        g_t[v36_safety_mask > 0.5] = 1.0
    else:
        g_t[v36_safety_mask > 0.5] = 0.0
    b_t = (-float(beta) * (1.0 - g_t)).astype(np.float32)
    return g_t, b_t


# ---------------------------------------------------------------------------
# Offline PI0.5 Processor & Language Model Resolution Helpers
# ---------------------------------------------------------------------------
def _find_processor_json(weights_dir: Path, candidates: Tuple[str, ...]) -> Optional[str]:
    for name in candidates:
        if (weights_dir / name).is_file():
            return name
    return None


def _build_preprocessor_overrides(
    weights_dir: Path, config_filename: str, tokenizer_dir: str, device: str
) -> Dict[str, Dict[str, Any]]:
    overrides: Dict[str, Dict[str, Any]] = {}
    cfg_path = weights_dir / config_filename
    if not cfg_path.is_file():
        return {
            "tokenizer_processor": {"tokenizer_name": tokenizer_dir},
            "device_processor": {"device": device},
        }
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    for step in raw.get("steps", []):
        rname = step.get("registry_name", "")
        scfg = step.get("config", {}) or {}
        step_ov: Dict[str, Any] = {}
        if "tokenizer_name" in scfg:
            step_ov["tokenizer_name"] = tokenizer_dir
        if "tokenizer_name_or_path" in scfg:
            step_ov["tokenizer_name_or_path"] = tokenizer_dir
        if "device" in scfg or "device" in rname:
            step_ov["device"] = device
        if step_ov and rname:
            overrides[rname] = step_ov
    return overrides


def _load_processor_offline(
    weights_dir: Path,
    config_filename: str,
    overrides: Dict[str, Dict[str, Any]],
    tokenizer_dir: Optional[str] = None,
) -> Any:
    from lerobot.processor import PolicyProcessorPipeline

    kwargs: Dict[str, Any] = {
        "config_filename": config_filename,
        "overrides": overrides,
    }
    sig = inspect.signature(PolicyProcessorPipeline.from_pretrained)
    if "local_files_only" in sig.parameters:
        kwargs["local_files_only"] = True

    try:
        return PolicyProcessorPipeline.from_pretrained(str(weights_dir), **kwargs)
    except Exception as first_err:
        if tokenizer_dir is None:
            raise first_err
        cfg_path = weights_dir / config_filename
        if not cfg_path.is_file():
            raise first_err
        raw_txt = cfg_path.read_text(encoding="utf-8")
        patched_txt = raw_txt.replace("google/paligemma-3b-pt-224", tokenizer_dir)
        tmp_dir = Path(tempfile.mkdtemp(prefix="acl2027_pi05_proc_"))
        for item in weights_dir.iterdir():
            if item.name == config_filename:
                continue
            dst = tmp_dir / item.name
            try:
                dst.symlink_to(item)
            except OSError:
                pass
        (tmp_dir / config_filename).write_text(patched_txt, encoding="utf-8")
        kwargs_fb = {"config_filename": config_filename, "overrides": overrides}
        if "local_files_only" in sig.parameters:
            kwargs_fb["local_files_only"] = True
        return PolicyProcessorPipeline.from_pretrained(str(tmp_dir), **kwargs_fb)


def _resolve_paligemma_language_model(policy_model: Any) -> Any:
    """Resolve the 18-layer 2B `PaliGemma` language_model inside `PI05Pytorch`."""
    pwe = getattr(policy_model, "paligemma_with_expert", None)
    if pwe is None:
        raise AttributeError("PI05Pytorch has no `paligemma_with_expert` attribute.")
    pg = getattr(pwe, "paligemma", None)
    if pg is None:
        raise AttributeError("`paligemma_with_expert` has no `paligemma` attribute.")
    for chain in (
        ("model", "language_model"),
        ("language_model", "model"),
        ("language_model",),
        ("model",),
    ):
        cur = pg
        ok = True
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "layers"):
            return cur
    if hasattr(pg, "language_model"):
        return pg.language_model
    raise AttributeError(f"Could not locate 18-layer PaliGemma language_model on {type(pg)}")


def _compute_siglip_8x8_descriptors(emb_agent: torch.Tensor, emb_wrist: torch.Tensor) -> torch.Tensor:
    """Compute unit-normalized 8x8 spatial block descriptors `[2, 64, D]` for causal innovation."""
    z_dual = torch.stack([emb_agent[0], emb_wrist[0]], dim=0).float()  # [2, N_tok, D]
    _, n_tok, d = z_dual.shape
    g = int(round(math.sqrt(n_tok)))
    if g * g == n_tok and g % 2 == 0:
        bh = g // 2
        blocks = (
            z_dual.view(2, g, g, d)
            .view(2, bh, 2, bh, 2, d)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(2, bh * bh, 4, d)
        )
        pooled = blocks.mean(dim=2)
    else:
        pooled = z_dual
    return F.normalize(pooled, p=2, dim=-1, eps=1e-6)


# ---------------------------------------------------------------------------
# Main Discourse-Gated PI0.5 Engine
# ---------------------------------------------------------------------------
class PI05DiscourseEngine:
    """
    Wraps offline 3.6B `PI05Policy` + `PaliGemma-2B` sink-debiased coreference analyzer +
    1-parameter `_prepare_attention_masks_4d` discourse logit tilting hook.
    """

    def __init__(self, weights_dir: str, tokenizer_dir: str, device: str = "cuda:0"):
        self.weights_dir = Path(weights_dir)
        self.tokenizer_dir = str(tokenizer_dir)
        self.device = torch.device(device)

        if not self.weights_dir.is_dir():
            raise FileNotFoundError(f"PI0.5 weights_dir not found: {self.weights_dir}")
        if not Path(self.tokenizer_dir).is_dir():
            raise FileNotFoundError(f"Offline tokenizer_dir not found: {self.tokenizer_dir}")

        t0 = time.perf_counter()
        from lerobot.policies.pi05 import PI05Config, PI05Policy
        from transformers import AutoTokenizer

        print(f"[ACL2027-Server] Loading offline tokenizer from {self.tokenizer_dir}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_dir, local_files_only=True, use_fast=True
        )

        print(f"[ACL2027-Server] Loading PI05Config offline from {self.weights_dir}...", flush=True)
        cfg_sig = inspect.signature(PI05Config.from_pretrained)
        cfg_kw = {"local_files_only": True} if "local_files_only" in cfg_sig.parameters else {}
        cfg = PI05Config.from_pretrained(str(self.weights_dir), **cfg_kw)
        cfg.compile_model = False
        cfg.gradient_checkpointing = False
        if hasattr(cfg, "device"):
            cfg.device = str(self.device)

        pol_sig = inspect.signature(PI05Policy.from_pretrained)
        pol_kw: Dict[str, Any] = {"config": cfg}
        if "local_files_only" in pol_sig.parameters:
            pol_kw["local_files_only"] = True

        print(f"[ACL2027-Server] Loading frozen 3.6B PI05Policy onto {self.device}...", flush=True)
        self.policy = PI05Policy.from_pretrained(str(self.weights_dir), **pol_kw)
        self.policy.config.compile_model = False
        self.policy.config.gradient_checkpointing = False
        self.policy.to(self.device)
        self.policy.eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)

        pwe = getattr(getattr(self.policy, "model", None), "paligemma_with_expert", None)
        if pwe is not None and hasattr(pwe, "to_bfloat16_for_selected_params"):
            try:
                lm = getattr(pwe, "paligemma", None)
                sample_p = next(lm.parameters()) if lm is not None else None
                if sample_p is not None and sample_p.dtype != torch.bfloat16:
                    pwe.to_bfloat16_for_selected_params("bfloat16")
            except Exception as exc:
                print(f"[ACL2027-Server] Note: to_bfloat16_for_selected_params skipped ({exc})", flush=True)

        self.paligemma_lm = _resolve_paligemma_language_model(self.policy.model)
        if hasattr(self.paligemma_lm, "config"):
            if getattr(self.paligemma_lm.config, "_attn_implementation", "eager") != "eager":
                self.paligemma_lm.config._attn_implementation = "eager"

        n_pg_layers = len(getattr(self.paligemma_lm, "layers", []))

        # Load offline preprocessor & postprocessor
        pre_json = _find_processor_json(
            self.weights_dir, ("policy_preprocessor.json", "preprocessor_config.json")
        )
        post_json = _find_processor_json(
            self.weights_dir, ("policy_postprocessor.json", "postprocessor_config.json")
        )
        if pre_json is None or post_json is None:
            raise FileNotFoundError(
                f"Missing processor JSONs in {self.weights_dir} (pre={pre_json}, post={post_json})"
            )

        pre_ov = _build_preprocessor_overrides(
            self.weights_dir, pre_json, self.tokenizer_dir, str(self.device)
        )
        post_ov = _build_preprocessor_overrides(
            self.weights_dir, post_json, self.tokenizer_dir, "cpu"
        )
        self.preprocessor = _load_processor_offline(
            self.weights_dir, pre_json, pre_ov, tokenizer_dir=self.tokenizer_dir
        )
        self.postprocessor = _load_processor_offline(
            self.weights_dir, post_json, post_ov, tokenizer_dir=None
        )

        # Discover expected visual & state keys dynamically
        self.visual_keys: List[str] = []
        self.state_key: str = "observation.state"
        in_feats = getattr(self.policy.config, "input_features", {}) or {}
        for k, feat in in_feats.items():
            ftype = str(getattr(feat, "type", "")).upper()
            if "VISUAL" in ftype or "images." in k:
                if "empty" not in k.lower():
                    self.visual_keys.append(k)
            elif "STATE" in ftype or k.endswith(".state"):
                self.state_key = k
        if len(self.visual_keys) < 2:
            self.visual_keys = ["observation.images.image", "observation.images.image2"]

        steps = getattr(self.preprocessor, "steps", []) or []
        self.pre_adds_batch = any("batch" in type(s).__name__.lower() for s in steps)

        # Active episode discourse state & hook context
        self.method: str = "static_full"
        self.ep_seed: int = 0
        self.beta: float = 12.0
        self.hazard_repel: bool = False
        self.hazard_repel_gain: float = 0.28

        self._prompt_cache: Dict[str, Dict[str, Any]] = {}
        self._active_lang_bias: Optional[torch.Tensor] = None
        self._active_emb_transport: Optional[Dict[int, Any]] = None
        self._active_mask_scope: str = "both"  # "both" | "cross_only" | "prefix_only"
        self._cur_n_img: int = 512
        self._prev_siglip_desc: Optional[torch.Tensor] = None
        self._last_siglip_innov: float = 0.0

        self.act_ms_log: List[float] = []
        self.discourse_overhead_ms_log: List[float] = []
        self.mask_hook_calls_prefix: int = 0
        self.mask_hook_calls_cross: int = 0

        # Install non-intrusive hooks on `_embed_images`, `embed_language_tokens`, and `_prepare_attention_masks_4d`
        self._orig_embed_images = self.policy.model._embed_images
        self.policy.model._embed_images = self._wrapped_embed_images

        self._pwe = self.policy.model.paligemma_with_expert
        self._orig_embed_language_tokens = self._pwe.embed_language_tokens
        self._pwe.embed_language_tokens = self._wrapped_embed_language_tokens

        self._orig_prepare_attention_masks_4d = self.policy.model._prepare_attention_masks_4d
        self.policy.model._prepare_attention_masks_4d = self._wrapped_prepare_attention_masks_4d

        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize()
            vram_mb = torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0)
        else:
            vram_mb = 0.0

        print(
            f"[ACL2027-Server] Ready in {time.perf_counter() - t0:.1f}s | "
            f"PaliGemma layers={n_pg_layers} | visual_keys={self.visual_keys} | "
            f"pre_adds_batch={self.pre_adds_batch} | VRAM={vram_mb:.1f} MiB",
            flush=True,
        )

    def _wrapped_embed_images(
        self, images: List[torch.Tensor], img_masks: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """
        Read-only SigLIP observation hook:
          1. Captures exact `N_img = sum(e.shape[1] for e in embs)` (e.g., 512 for 2x256).
          2. Computes live 8x8 block innovation for the causal 1-2 Hz phase detector.
          3. Returns the exact unmodified `embs` list (100% bit-exact visual pass-through!).
        """
        embs = self._orig_embed_images(images, img_masks)
        self._cur_n_img = sum(int(e.shape[1]) for e in embs)
        if len(embs) >= 2:
            desc = _compute_siglip_8x8_descriptors(embs[0].detach(), embs[1].detach())
            if self._prev_siglip_desc is not None and self._prev_siglip_desc.shape == desc.shape:
                diff = torch.linalg.norm(desc - self._prev_siglip_desc, dim=-1)  # [2, 64]
                k_top = min(8, diff.shape[-1])
                self._last_siglip_innov = float(diff.topk(k_top, dim=-1).values.mean().item())
            else:
                self._last_siglip_innov = 0.0
            self._prev_siglip_desc = desc
        return embs

    def _wrapped_embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Embedding-Space Sink-Free Referent Transport (`v3.6` mean-word & `v3.7-ACL` Norm-Preserving Base-NP Span):
          - For `v37_acl_ours`, transports the full Base-NP span `S = NP(i*(q))` with per-token weights
            `alpha_i prop tilde{A}(q, i)` over `i in S`, anchored at head subword `i*(q)` and preserving
            exact L2 norm `||e_{i*(q)}||_2`:
              `bar_e = sum_{i in S} alpha_i * e_i`
              `out[:, q_b, :] = bar_e * (||e_{head_b}||_2 / (||bar_e||_2 + 1e-6))`
          - Bit-exact identity when `self._active_emb_transport` is `None`.
        """
        lang_emb = self._orig_embed_language_tokens(tokens)
        tr_map = self._active_emb_transport
        if not tr_map:
            return lang_emb
        out = lang_emb.clone()
        L_b = out.shape[1]
        for q_b, spec in tr_map.items():
            qb = int(q_b)
            if not (0 <= qb < L_b):
                continue
            if isinstance(spec, dict):
                valid_items = [
                    (int(idx_b), float(alpha_b))
                    for idx_b, alpha_b in spec.get("items", [])
                    if 0 <= int(idx_b) < L_b
                ]
                if not valid_items:
                    continue
                head_b = int(spec.get("head", valid_items[-1][0]))
                if not (0 <= head_b < L_b):
                    head_b = valid_items[-1][0]
                if len(valid_items) == 1 and valid_items[0][0] == head_b:
                    out[:, qb, :] = lang_emb[:, head_b, :]
                else:
                    idxs = [it[0] for it in valid_items]
                    w_t = torch.tensor(
                        [it[1] for it in valid_items],
                        device=lang_emb.device,
                        dtype=torch.float32,
                    )
                    w_t = w_t / w_t.sum().clamp_min(1e-8)
                    span_emb = lang_emb[:, idxs, :].float()  # [B, M, D]
                    bar_e = (span_emb * w_t.view(1, -1, 1)).sum(dim=1)  # [B, D]
                    head_norm = lang_emb[:, head_b, :].float().norm(dim=-1, keepdim=True)
                    scaled_e = bar_e * (head_norm / (bar_e.norm(dim=-1, keepdim=True) + 1e-6))
                    out[:, qb, :] = scaled_e.to(dtype=lang_emb.dtype)
            else:
                valid_ants = [int(a) for a in spec if 0 <= int(a) < L_b]
                if valid_ants:
                    if len(valid_ants) == 1:
                        out[:, qb, :] = lang_emb[:, valid_ants[0], :]
                    else:
                        out[:, qb, :] = lang_emb[:, valid_ants, :].mean(dim=1)
        return out

    def _wrapped_prepare_attention_masks_4d(
        self, att_2d_masks: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        """
        Unified 1-Parameter Discourse Logit Tilting Hook (`b_{t,i} = -beta * (1 - g_{t,i})`):
          - Prefix self-attention (`PaliGemma-2B`, 18L): `mask_4d` has shape `[B, 1, N_pref, N_pref]`
          - Suffix-to-prefix cross-attention (`Gemma-300M`, 18L): `mask_4d` has shape `[B, 1, N_suf, N_pref + N_suf]`
          - In BOTH cases, language key columns sit at `[N_img : N_img + L_pad]`!
          - When `_active_lang_bias` is `None` (including `static_full`, `killer_clause_split`,
            and all single-clause `R6` prompts), returns `mask_4d` untouched for bit-exact parity!
        """
        mask_4d = self._orig_prepare_attention_masks_4d(att_2d_masks, *args, **kwargs)
        b_t = self._active_lang_bias
        if b_t is None:
            return mask_4d

        q_len = int(mask_4d.shape[-2])
        k_len = int(mask_4d.shape[-1])
        is_prefix_self = q_len == k_len
        if is_prefix_self and self._active_mask_scope == "cross_only":
            return mask_4d
        if (not is_prefix_self) and self._active_mask_scope == "prefix_only":
            return mask_4d

        n_img = int(self._cur_n_img)
        l_pad = int(b_t.shape[-1])
        end_col = min(n_img + l_pad, k_len)
        eff_len = end_col - n_img
        if eff_len <= 0:
            return mask_4d

        out = mask_4d.clone()
        bias_view = b_t[:eff_len].to(device=out.device, dtype=out.dtype).view(1, 1, 1, eff_len)
        out[..., n_img:end_col] = out[..., n_img:end_col] + bias_view
        if is_prefix_self:
            self.mask_hook_calls_prefix += 1
        else:
            self.mask_hook_calls_cross += 1
        return out

    @torch.inference_mode()
    def _build_or_get_prompt_plan(self, task_str: str) -> Dict[str, Any]:
        """
        Run syntactic parsing + single (<3 ms) pure-text `PaliGemma-2B` 18-layer attention pass
        once per unique `task_str` and cache the discourse plan for the rest of the episode.
        """
        cached = self._prompt_cache.get(task_str)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        v36_parsed = parse_syntactic_v36(task_str, detach_safety=True)
        v34_parsed = parse_syntactic_v36(task_str, detach_safety=False)
        v35_parsed = parse_regex_v35(task_str)

        try:
            enc = self.tokenizer(
                task_str,
                return_tensors="pt",
                return_offsets_mapping=True,
                add_special_tokens=True,
            )
            offs = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
        except Exception:
            enc = self.tokenizer(task_str, return_tensors="pt", add_special_tokens=True)
            offs = None

        input_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        tok_pieces = self.tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
        L = len(tok_pieces)

        tok_spans, word_ids = align_tokens_to_text(task_str, tok_pieces, offset_mapping=offs)
        valid_word_mask = np.array(
            [1.0 if (te > ts and p not in SPECIAL_TOKENS) else 0.0 for p, (ts, te) in zip(tok_pieces, tok_spans)],
            dtype=np.float32,
        )

        v36_c_masks, v36_s_mask = build_token_masks_from_parse(v36_parsed, tok_spans)
        v34_c_masks, _ = build_token_masks_from_parse(v34_parsed, tok_spans)
        v35_c_masks, v35_s_mask = build_token_masks_from_parse(v35_parsed, tok_spans)

        # Native 2B PaliGemma (18L x 8H) pure-text forward pass.
        # Note: LeRobot's PiGemmaDecoderLayer discards `attn_weights` and returns a 1-tensor,
        # so passing `output_attentions=True` crashes PiGemmaModel line 326. Instead, force
        # `_attn_implementation = "eager"` and capture `(attn_output, attn_weights)` directly
        # from each `layer.self_attn` forward hook!
        self.paligemma_lm.config._attn_implementation = "eager"
        captured_attns: List[torch.Tensor] = []
        handles = []
        for lyr in self.paligemma_lm.layers:
            lyr.self_attn.config._attn_implementation = "eager"
            handles.append(
                lyr.self_attn.register_forward_hook(
                    lambda _mod, _inp, out: captured_attns.append(out[1][0].detach().float())
                )
            )
        try:
            lm_out = self.paligemma_lm(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_attentions=False,
                return_dict=True,
            )
        finally:
            for h in handles:
                h.remove()
        # Stack all 18 layers: [N_layers, N_heads, L, L] -> head-mean [N_layers, L, L]
        att_stack = torch.stack(captured_attns, dim=0)  # [18, 8, L, L]
        A_layers_np = att_stack.mean(dim=1).cpu().numpy()  # [18, L, L]
        n_layers = A_layers_np.shape[0]
        lo_l = min(8, max(0, n_layers - 1))
        hi_l = min(16, n_layers)
        A_pg_8_15 = A_layers_np[lo_l:hi_l].mean(axis=0)  # [L, L] layers 8..15 average

        v36_aspects = [c["aspect"] for c in v36_parsed["clauses"]]
        v34_aspects = [c["aspect"] for c in v34_parsed["clauses"]]
        coref_v36 = compute_sink_debiased_coreference(
            A_pg_8_15, tok_pieces, word_ids, v36_c_masks, clause_aspects=v36_aspects
        )
        coref_v34 = compute_sink_debiased_coreference(
            A_pg_8_15, tok_pieces, word_ids, v34_c_masks, clause_aspects=v34_aspects
        )

        # Also compute v3.5 heuristic stopword-multiplied coreference for exact `v35_regex_5weight`
        H_last = lm_out.last_hidden_state[0].float()
        H_norm = F.normalize(H_last, p=2, dim=-1, eps=1e-6).cpu().numpy()
        A_db_35 = np.maximum(0.0, A_pg_8_15 - A_pg_8_15.mean(axis=0, keepdims=True))
        stop_35 = {
            "the", "a", "an", "to", "on", "in", "of", "and", "then", "first",
            "finally", "turn", "put", "pick", "up", "drop", "grab", "open", "close",
        }
        v35_r_heur: List[np.ndarray] = []
        for k in range(len(v35_c_masks)):
            r35 = np.zeros(L, dtype=np.float32)
            if k > 0:
                d_idx = np.where(np.clip(np.sum(v35_c_masks[:k], axis=0), 0.0, 1.0) > 0.5)[0]
                a_idx = np.where(v35_c_masks[k] > 0.5)[0]
                if len(d_idx) > 0 and len(a_idx) > 0:
                    pq = [
                        int(j)
                        for j in a_idx
                        if tok_pieces[j].lstrip("▁Ġ").lower() in ("it", "its", "one", "that")
                    ] or [int(j) for j in a_idx]
                    sc = A_db_35[np.ix_(pq, d_idx)].mean(axis=0)
                    hs = (H_norm[pq] @ H_norm[d_idx].T).mean(axis=0)
                    comb = sc / (float(sc.max()) + 1e-6) + 0.5 * (
                        (hs - float(hs.min())) / (float(hs.max() - hs.min()) + 1e-6)
                    )
                    for ki, gi in enumerate(d_idx):
                        if tok_pieces[int(gi)].lstrip("▁Ġ").lower() in stop_35:
                            comb[ki] *= 0.2
                    comb = (comb - float(comb.min())) / (float(comb.max() - comb.min()) + 1e-6)
                    r35[d_idx] = 1.0 / (1.0 + np.exp(-6.0 * (comb - 0.5)))
            v35_r_heur.append(r35)

        plan_ms = (time.perf_counter() - t0) * 1000.0
        plan = {
            "task_str": task_str,
            "plan_ms": round(plan_ms, 3),
            "tok_pieces": tok_pieces,
            "tok_ids": enc["input_ids"][0].tolist(),
            "tok_spans": tok_spans,
            "word_ids": word_ids,
            "valid_word_mask": valid_word_mask,
            "v36_parsed": v36_parsed,
            "v34_parsed": v34_parsed,
            "v35_parsed": v35_parsed,
            "v36_c_masks": v36_c_masks,
            "v36_s_mask": v36_s_mask,
            "v34_c_masks": v34_c_masks,
            "v35_c_masks": v35_c_masks,
            "v35_s_mask": v35_s_mask,
            "v35_r_heur": v35_r_heur,
            "coref_v36": coref_v36,
            "coref_v34": coref_v34,
            "A_pg_8_15": A_pg_8_15,
            "A_layers": A_layers_np,
        }
        self._prompt_cache[task_str] = plan
        return plan

    def _project_prompt_bias_to_batch_tokens(
        self,
        plan: Dict[str, Any],
        prompt_b: np.ndarray,
        prompt_g: np.ndarray,
        batch_lang_ids: torch.Tensor,
        batch_lang_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, np.ndarray, Dict[int, int]]:
        """
        Align `prompt_b` (`[L_prompt]`) onto `batch["observation.language.tokens"]` (`[1, L_pad]`)
        even if PI0.5's preprocessor wraps `task_str` inside `"Task: <task_str>, State: ...;\nAction: "`.
        Non-task scaffold tokens (`Task:`, `State: ...`, `<bos>`, `<pad>`) receive `b = 0.0` (`g = 1.0`).
        """
        ids_1d = batch_lang_ids[0].detach().cpu().tolist()
        mask_1d = batch_lang_mask[0].detach().cpu().numpy().astype(bool)
        l_pad = len(ids_1d)
        valid_len = int(mask_1d.sum())

        b_pad = np.zeros(l_pad, dtype=np.float32)
        g_aligned = prompt_g.copy()

        # Strip <bos>/<eos> from plan's pure task token IDs for exact or subsequence matching
        plan_ids = plan["tok_ids"]
        plan_pieces = plan["tok_pieces"]
        core_indices = [
            i for i, p in enumerate(plan_pieces) if p not in SPECIAL_TOKENS and p not in ("\n", "<0x0A>")
        ]
        if not core_indices or valid_len == 0:
            return torch.from_numpy(b_pad).to(self.device), g_aligned, {}

        core_ids = [plan_ids[i] for i in core_indices]
        batch_valid_ids = ids_1d[:valid_len]

        # Fast path: exact contiguous token-ID subsequence match
        matched_map: Dict[int, int] = {}
        n_core = len(core_ids)
        for start_j in range(0, max(0, valid_len - n_core + 1)):
            if batch_valid_ids[start_j : start_j + n_core] == core_ids:
                for offset_k, p_idx in enumerate(core_indices):
                    matched_map[p_idx] = start_j + offset_k
                break

        # Fallback: normalized piece-text SequenceMatcher alignment (handles boundary space `▁` shifts)
        if not matched_map:
            batch_pieces = [
                self.tokenizer.convert_ids_to_tokens(int(tid)).lstrip("▁Ġ").lower()
                for tid in batch_valid_ids
            ]
            core_norm = [plan_pieces[i].lstrip("▁Ġ").lower() for i in core_indices]
            sm = difflib.SequenceMatcher(a=core_norm, b=batch_pieces, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    for off in range(i2 - i1):
                        matched_map[core_indices[i1 + off]] = j1 + off

        for p_idx, b_idx in matched_map.items():
            if 0 <= b_idx < l_pad and mask_1d[b_idx]:
                b_pad[b_idx] = float(prompt_b[p_idx])

        return torch.from_numpy(b_pad).to(self.device), g_aligned, matched_map

    def _find_lang_keys_in_batch(self, batch: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        tok_k, mask_k = None, None
        for k in batch.keys():
            kl = k.lower()
            if "language" in kl and "token" in kl:
                tok_k = k
            elif "language" in kl and "mask" in kl:
                mask_k = k
        return tok_k, mask_k

    @torch.inference_mode()
    def analyze_prompt_sink(self, sentence: str) -> Dict[str, Any]:
        """
        RPC `"analyze_prompt_sink"` for Part 1 (48-Template Intrinsic Linguistic Benchmark)
        and Figure 2 (`acl_fig2_paligemma_sink.{pdf,png}`):
          Returns full 18-layer head-averaged Raw & Column-Mean Debiased token attention matrices,
          per-layer Position-0/BOS Sink Mass curves, syntactic `v3.6` vs. regex `v3.5` parses,
          and per-anaphor top-1 predicted antecedent tokens across layers `1..18` and `8..15`.
        """
        plan = self._build_or_get_prompt_plan(sentence)
        A_layers = plan["A_layers"]  # [18, L, L]
        A_pg = plan["A_pg_8_15"]  # [L, L]
        A_deb = plan["coref_v36"]["A_debias"]  # [L, L]
        tok_pieces = plan["tok_pieces"]
        tok_spans = plan["tok_spans"]
        n_layers, L, _ = A_layers.shape

        # Per-layer Position-0 (<bos>) & Position-1 (first token) sink mass averaged across queries
        bos_sink_by_layer = [float(A_layers[l, :, 0].mean()) for l in range(n_layers)]
        pos1_sink_by_layer = [
            float(A_layers[l, 1:, 1].mean()) if L > 1 else 0.0 for l in range(n_layers)
        ]
        A_layers_deb = np.stack(
            [_compute_sink_free_conditional_attention_2d(A_layers[l])[0] for l in range(n_layers)],
            axis=0,
        )
        bos_deb_by_layer = [float(A_layers_deb[l, :, 0].mean()) for l in range(n_layers)]

        # Extract per-anaphor predictions for every clause k >= 1 (both pooled 8..15 and per-layer 1..18)
        anaphor_reports: List[Dict[str, Any]] = []
        v36_c_masks = plan["v36_c_masks"]
        v36_aspects = [c["aspect"] for c in plan["v36_parsed"]["clauses"]]
        clean_toks = [p.lstrip("▁Ġ").lower() for p in tok_pieces]
        word_ids = plan["word_ids"]
        for k in range(1, len(v36_c_masks)):
            done_mask = np.clip(np.sum(v36_c_masks[:k], axis=0), 0.0, 1.0)
            done_idx = np.where(done_mask > 0.5)[0]
            if len(done_idx) == 0:
                continue
            q_ana_k = plan["coref_v36"]["anaphors_by_k"][k]
            if not q_ana_k:
                continue
            nom_idx, base_nps_k, np_span_of_tok = build_nominal_pool_and_base_nps(
                done_idx=done_idx,
                tok_pieces=tok_pieces,
                word_ids=word_ids,
                clause_masks=v36_c_masks,
                active_k=k,
            )
            v37_heads_bos = plan["coref_v36"]["v37_head_with_bos_by_k"][k]
            v37_heads_cls = plan["coref_v36"]["v37_head_clause_only_by_k"][k]
            v37_spans_k = plan["coref_v36"]["v37_span_by_k"][k]

            # Per-layer v3.7 resolution across all 18 layers
            layer_v37_bos_maps: List[Dict[int, int]] = []
            layer_v37_cls_maps: List[Dict[int, int]] = []
            for l in range(n_layers):
                l_bos_m, l_cls_m = resolve_v37_principle_b_clause(
                    A_mat=A_layers_deb[l],
                    q_ana=q_ana_k,
                    clean_toks=clean_toks,
                    nom_idx=nom_idx,
                    np_span_of_tok=np_span_of_tok,
                    clause_masks=v36_c_masks,
                    clause_aspects=v36_aspects,
                    active_k=k,
                )
                layer_v37_bos_maps.append(l_bos_m)
                layer_v37_cls_maps.append(l_cls_m)

            pref_with_bos = np.unique(np.concatenate([np.array([0], dtype=np.int64), done_idx]))
            for qi in q_ana_k:
                # Symmetric causal lookup (handles surface-inverted clauses `B after A` where `di > qi`)
                raw_pref_scores = np.array(
                    [A_pg[qi, int(di)] if int(di) <= qi else A_pg[int(di), qi] for di in pref_with_bos],
                    dtype=np.float32,
                )
                deb_pref_scores = np.array(
                    [A_deb[qi, int(di)] if int(di) <= qi else A_deb[int(di), qi] for di in pref_with_bos],
                    dtype=np.float32,
                )
                raw_cls_scores = np.array(
                    [A_pg[qi, int(di)] if int(di) <= qi else A_pg[int(di), qi] for di in done_idx],
                    dtype=np.float32,
                )
                deb_cls_scores = np.array(
                    [A_deb[qi, int(di)] if int(di) <= qi else A_deb[int(di), qi] for di in done_idx],
                    dtype=np.float32,
                )
                raw_top_pref = int(pref_with_bos[int(np.argmax(raw_pref_scores))])
                deb_top_pref = int(pref_with_bos[int(np.argmax(deb_pref_scores))])
                raw_top_clause = int(done_idx[int(np.argmax(raw_cls_scores))])
                deb_top_clause = int(done_idx[int(np.argmax(deb_cls_scores))])

                v37_top_pref = int(v37_heads_bos.get(qi, deb_top_pref))
                v37_top_clause = int(v37_heads_cls.get(qi, deb_top_clause))
                v37_span_idxs = list(v37_spans_k.get(qi, [v37_top_pref]))

                layer_raw_top_pref = [
                    int(
                        pref_with_bos[
                            int(
                                np.argmax(
                                    [
                                        A_layers[l, qi, int(di)] if int(di) <= qi else A_layers[l, int(di), qi]
                                        for di in pref_with_bos
                                    ]
                                )
                            )
                        ]
                    )
                    for l in range(n_layers)
                ]
                layer_deb_top_pref = [
                    int(
                        pref_with_bos[
                            int(
                                np.argmax(
                                    [
                                        A_layers_deb[l, qi, int(di)]
                                        if int(di) <= qi
                                        else A_layers_deb[l, int(di), qi]
                                        for di in pref_with_bos
                                    ]
                                )
                            )
                        ]
                    )
                    for l in range(n_layers)
                ]
                layer_raw_top_clause = [
                    int(
                        done_idx[
                            int(
                                np.argmax(
                                    [
                                        A_layers[l, qi, int(di)] if int(di) <= qi else A_layers[l, int(di), qi]
                                        for di in done_idx
                                    ]
                                )
                            )
                        ]
                    )
                    for l in range(n_layers)
                ]
                layer_deb_top_clause = [
                    int(
                        done_idx[
                            int(
                                np.argmax(
                                    [
                                        A_layers_deb[l, qi, int(di)]
                                        if int(di) <= qi
                                        else A_layers_deb[l, int(di), qi]
                                        for di in done_idx
                                    ]
                                )
                            )
                        ]
                    )
                    for l in range(n_layers)
                ]
                layer_v37_top_pref = [int(layer_v37_bos_maps[l].get(qi, layer_deb_top_pref[l])) for l in range(n_layers)]
                layer_v37_top_clause = [
                    int(layer_v37_cls_maps[l].get(qi, layer_deb_top_clause[l])) for l in range(n_layers)
                ]

                anaphor_reports.append(
                    {
                        "clause_k": k,
                        "query_idx": int(qi),
                        "query_token": tok_pieces[qi].lstrip("▁Ġ"),
                        "done_indices": [int(x) for x in done_idx.tolist()],
                        "nom_candidate_indices": [int(x) for x in nom_idx.tolist()],
                        "base_np_spans": base_nps_k,
                        "raw_top_idx_with_bos": raw_top_pref,
                        "deb_top_idx_with_bos": deb_top_pref,
                        "unconstrained_deb_top_idx_with_bos": deb_top_pref,
                        "v37_top_idx_with_bos": v37_top_pref,
                        "principle_b_nom_deb_top_idx_with_bos": v37_top_pref,
                        "raw_top_idx_clause_only": raw_top_clause,
                        "deb_top_idx_clause_only": deb_top_clause,
                        "v37_top_idx_clause_only": v37_top_clause,
                        "v37_np_span_indices": v37_span_idxs,
                        "v37_np_span_tokens": [tok_pieces[si] for si in v37_span_idxs if 0 <= si < L],
                        "raw_bos_mass": float(A_pg[qi, 0]),
                        "deb_bos_mass": float(A_deb[qi, 0]),
                        "layer_raw_top_with_bos": layer_raw_top_pref,
                        "layer_deb_top_with_bos": layer_deb_top_pref,
                        "layer_v37_top_with_bos": layer_v37_top_pref,
                        "layer_raw_top_clause_only": layer_raw_top_clause,
                        "layer_deb_top_clause_only": layer_deb_top_clause,
                        "layer_v37_top_clause_only": layer_v37_top_clause,
                        "layer_raw_row": A_layers[:, qi, :].tolist(),
                        "layer_deb_row": A_layers_deb[:, qi, :].tolist(),
                    }
                )

        return {
            "ok": True,
            "sentence": sentence,
            "plan_ms": plan["plan_ms"],
            "tokens": tok_pieces,
            "token_char_spans": tok_spans,
            "v36_parsed": {
                "clauses": [
                    {"text": c["text"], "span": c["orig_span"], "aspect": c["aspect"]}
                    for c in plan["v36_parsed"]["clauses"]
                ],
                "safety_spans": plan["v36_parsed"]["safety_spans"],
            },
            "v35_parsed": {
                "clauses": [
                    {"text": c["text"], "span": c["orig_span"], "aspect": c["aspect"]}
                    for c in plan["v35_parsed"]["clauses"]
                ],
                "safety_spans": plan["v35_parsed"]["safety_spans"],
            },
            "v36_clause_masks": [m.tolist() for m in plan["v36_c_masks"]],
            "v36_safety_mask": plan["v36_s_mask"].tolist(),
            "v35_clause_masks": [m.tolist() for m in plan["v35_c_masks"]],
            "v35_safety_mask": plan["v35_s_mask"].tolist(),
            "r_debias_by_k": [r.tolist() for r in plan["coref_v36"]["r_debias_by_k"]],
            "r_v37_gate_by_k": [r.tolist() for r in plan["coref_v36"]["r_v37_gate_by_k"]],
            "r_v37_telemetry_by_k": [r.tolist() for r in plan["coref_v36"]["r_v37_telemetry_by_k"]],
            "r_raw_by_k": [r.tolist() for r in plan["coref_v36"]["r_raw_by_k"]],
            "A_raw_8_15": A_pg.tolist(),
            "A_debias_8_15": A_deb.tolist(),
            "col_mean_8_15": plan["coref_v36"]["col_mean"].tolist(),
            "bos_sink_by_layer": bos_sink_by_layer,
            "pos1_sink_by_layer": pos1_sink_by_layer,
            "bos_debiased_by_layer": bos_deb_by_layer,
            "anaphor_reports": anaphor_reports,
        }

    def _img_u8_to_tensor(self, img_u8: np.ndarray, add_batch: bool) -> torch.Tensor:
        arr = np.ascontiguousarray(img_u8)
        t = torch.from_numpy(arr).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
        if add_batch:
            t = t.unsqueeze(0)
        return t

    def _postprocess_chunk(self, raw_chunk: torch.Tensor, n_action_steps: int) -> np.ndarray:
        if raw_chunk.ndim == 2:
            raw_chunk = raw_chunk.unsqueeze(1)
        t_avail = raw_chunk.shape[1]
        t_use = min(int(n_action_steps), int(t_avail)) if n_action_steps > 0 else int(t_avail)
        sub = raw_chunk[:, :t_use, :]

        for candidate in ({"action": sub}, sub):
            try:
                out = self.postprocessor(candidate)
                if isinstance(out, dict):
                    out = out.get("action", next(iter(out.values())))
                if isinstance(out, torch.Tensor) and out.ndim == 3 and out.shape[1] == t_use:
                    return out[0].detach().to(device="cpu", dtype=torch.float32).numpy()
            except Exception:
                pass

        steps_out = []
        for ti in range(t_use):
            step_t = sub[:, ti, :]
            o = None
            last_err = None
            for cand in ({"action": step_t}, step_t):
                try:
                    o = self.postprocessor(cand)
                    break
                except Exception as exc:
                    last_err = exc
            if o is None:
                raise last_err  # type: ignore[misc]
            if isinstance(o, dict):
                o = o.get("action", next(iter(o.values())))
            steps_out.append(o[0].detach().to(device="cpu", dtype=torch.float32).numpy())
        return np.stack(steps_out, axis=0)

    def reset_episode(
        self,
        method: str,
        ep_seed: int,
        hyperparams: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if method not in VALID_METHODS:
            raise ValueError(f"Unknown method '{method}'. Expected one of {VALID_METHODS}")
        hp = hyperparams or {}
        self.method = method
        self.ep_seed = int(ep_seed)
        self.beta = float(hp.get("beta", 12.0))
        self.hazard_repel = bool(hp.get("hazard_repel", method in ("v36_hazard_repel", "v37_hazard_repel")))
        self.hazard_repel_gain = float(hp.get("hazard_repel_gain", 0.28))
        self._last_active_k: int = 0

        if method in ("v36_cross_only", "v37_cross_only"):
            self._active_mask_scope = "cross_only"
        elif method in ("v36_prefix_only", "v37_prefix_only"):
            self._active_mask_scope = "prefix_only"
        else:
            self._active_mask_scope = "both"

        self._active_lang_bias = None
        self._active_emb_transport = None
        self._prev_siglip_desc = None
        self._last_siglip_innov = 0.0
        self.act_ms_log.clear()
        self.discourse_overhead_ms_log.clear()
        self.mask_hook_calls_prefix = 0
        self.mask_hook_calls_cross = 0

        if hasattr(self.policy, "reset"):
            self.policy.reset()
        return {"ok": True}

    @torch.inference_mode()
    def parse_only(self, task_str: str) -> Dict[str, Any]:
        """Fast parse + coreference plan lookup so the runner knows `K` and clause aspects at t=0."""
        plan = self._build_or_get_prompt_plan(task_str)
        return {
            "ok": True,
            "num_clauses": len(plan["v36_parsed"]["clauses"]),
            "clauses": [
                {
                    "text": c["text"],
                    "clean_imperative": c["clean_imperative"],
                    "aspect": c["aspect"],
                }
                for c in plan["v36_parsed"]["clauses"]
            ],
            "safety_spans": plan["v36_parsed"]["safety_spans"],
            "tokens": plan["tok_pieces"],
            "plan_ms": plan["plan_ms"],
        }

    @torch.inference_mode()
    def act(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        state8: np.ndarray,
        task_str: str,
        step_idx: int,
        active_k: int = 0,
        n_action_steps: int = 10,
    ) -> Dict[str, Any]:
        """
        Run deterministic frozen 3.6B PI0.5 action chunk prediction (`flow_seed = ep_seed*10000 + step_idx`)
        under the active discourse method (`self.method`) at causal subgoal index `active_k`.
        """
        t0 = time.perf_counter()
        t_disc0 = time.perf_counter()

        plan = self._build_or_get_prompt_plan(task_str)
        clauses_v36 = plan["v36_parsed"]["clauses"]
        K_v36 = max(1, len(clauses_v36))
        ak = min(max(0, int(active_k)), K_v36 - 1)
        prev_ak = getattr(self, "_last_active_k", 0)
        if ak != prev_ak:
            prev_asp = clauses_v36[min(max(0, prev_ak), K_v36 - 1)]["aspect"]
            if prev_asp != "acquire" and hasattr(self.policy, "reset"):
                self.policy.reset()
            self._last_active_k = ak

        # Reviewer #2's Killer Baseline (`killer_clause_split`): feeds isolated active clause string!
        if self.method == "killer_clause_split":
            eff_task_str = clauses_v36[ak]["clean_imperative"]
        else:
            eff_task_str = task_str

        add_b = not self.pre_adds_batch
        raw_obs: Dict[str, Any] = {
            self.visual_keys[0]: self._img_u8_to_tensor(img_agent_u8, add_batch=add_b),
            self.visual_keys[1]: self._img_u8_to_tensor(img_wrist_u8, add_batch=add_b),
            self.state_key: torch.as_tensor(state8, dtype=torch.float32).unsqueeze(0)
            if add_b
            else torch.as_tensor(state8, dtype=torch.float32),
            "task": [eff_task_str] if add_b else eff_task_str,
        }
        batch = self.preprocessor(raw_obs)

        L_prompt = len(plan["tok_pieces"])
        use_v37_coref = self.method.startswith("v37_")
        tr_deb_ak = plan["coref_v36"]["transport_deb_by_k"][ak]
        tr_v37_ak = plan["coref_v36"]["transport_v37_by_k"][ak]
        tr_raw_ak = plan["coref_v36"]["transport_raw_by_k"][ak]
        ana_ak = plan["coref_v36"]["anaphors_by_k"][ak]
        if use_v37_coref:
            eff_v36_r_deb = plan["coref_v36"]["r_v37_gate_by_k"]
        else:
            all_transported_v36 = bool(ana_ak) and (len(tr_deb_ak) == len(ana_ak))
            eff_v36_r_deb = [
                (np.zeros(L_prompt, dtype=np.float32) if (ci == ak and all_transported_v36) else r_arr)
                for ci, r_arr in enumerate(plan["coref_v36"]["r_debias_by_k"])
            ]

        ak_34 = min(ak, max(0, len(plan["coref_v34"]["transport_v37_by_k"]) - 1))
        tr_v37_34 = plan["coref_v34"]["transport_v37_by_k"][ak_34]
        eff_v34_r_deb = plan["coref_v34"]["r_v37_gate_by_k"]

        prompt_g, prompt_b = compute_method_token_gate_and_bias(
            method=self.method,
            active_k=ak,
            L_prompt=L_prompt,
            v36_clause_masks=plan["v36_c_masks"],
            v36_safety_mask=plan["v36_s_mask"],
            v36_r_debias=eff_v36_r_deb,
            v36_r_raw=plan["coref_v36"]["r_raw_by_k"],
            v34_clause_masks=plan["v34_c_masks"],
            v34_r_debias=eff_v34_r_deb,
            v35_clause_masks=plan["v35_c_masks"],
            v35_safety_mask=plan["v35_s_mask"],
            v35_r_heur=plan["v35_r_heur"],
            valid_word_mask=plan["valid_word_mask"],
            beta=self.beta,
        )

        tok_k, mask_k = self._find_lang_keys_in_batch(batch)
        bias_active = False
        self._active_emb_transport = None
        if (
            self.method not in ("static_full", "killer_clause_split")
            and tok_k is not None
            and mask_k is not None
            and (
                bool(np.any(np.abs(prompt_b) > 1e-8))
                or bool(tr_v37_ak)
                or bool(tr_deb_ak)
                or bool(tr_v37_34)
                or bool(tr_raw_ak)
            )
        ):
            b_pad_t, _, matched_map = self._project_prompt_bias_to_batch_tokens(
                plan=plan,
                prompt_b=prompt_b,
                prompt_g=prompt_g,
                batch_lang_ids=batch[tok_k],
                batch_lang_mask=batch[mask_k],
            )
            if bool(torch.any(b_pad_t != 0).item()):
                self._active_lang_bias = b_pad_t
                bias_active = True
            else:
                self._active_lang_bias = None

            def _map_v37_transport_to_batch(
                tr_spec_map: Dict[int, Dict[str, Any]]
            ) -> Dict[int, Dict[str, Any]]:
                out_tr: Dict[int, Dict[str, Any]] = {}
                for q_p, spec37 in tr_spec_map.items():
                    if q_p not in matched_map:
                        continue
                    head_p = int(spec37["head"])
                    head_b = 0 if head_p == 0 else matched_map.get(head_p, -1)
                    mapped_items: List[Tuple[int, float]] = []
                    for ap, alpha_p in spec37["items"]:
                        mb = 0 if int(ap) == 0 else matched_map.get(int(ap), -1)
                        if mb >= 0:
                            mapped_items.append((mb, float(alpha_p)))
                    if mapped_items:
                        if head_b < 0:
                            head_b = mapped_items[-1][0]
                        out_tr[matched_map[q_p]] = {"head": head_b, "items": mapped_items}
                return out_tr

            # Map prompt-space anaphor->antecedent indices to batch token indices (`0` maps to batch `<bos>` `0`)
            if use_v37_coref and tr_v37_ak:
                b_tr37 = _map_v37_transport_to_batch(tr_v37_ak)
                if b_tr37:
                    self._active_emb_transport = b_tr37
            elif (
                self.method
                in (
                    "v36_acl_ours",
                    "v36_oracle_phase",
                    "v36_cross_only",
                    "v36_prefix_only",
                    "v36_retain_neg",
                    "v36_hazard_repel",
                )
                and tr_deb_ak
            ):
                b_tr: Dict[int, List[int]] = {}
                for q_p, ant_p_list in tr_deb_ak.items():
                    if q_p in matched_map:
                        mapped_ants = [0 if ap == 0 else matched_map.get(ap, -1) for ap in ant_p_list]
                        mapped_ants = [ma for ma in mapped_ants if ma >= 0]
                        if mapped_ants:
                            b_tr[matched_map[q_p]] = mapped_ants
                if b_tr:
                    self._active_emb_transport = b_tr
            elif self.method == "v34_no_safety_guard" and tr_v37_34:
                b_tr34 = _map_v37_transport_to_batch(tr_v37_34)
                if b_tr34:
                    self._active_emb_transport = b_tr34
            elif self.method == "v33_raw_paligemma" and tr_raw_ak:
                # Fair comparison: `v33_raw_paligemma` uses the exact same embedding transport mechanism,
                # except driven by raw `A^{PG}` argmax (`i*_raw(q)` -> hijacked to `<bos>` index 0!).
                b_tr_raw: Dict[int, List[int]] = {}
                for q_p, ant_p_list in tr_raw_ak.items():
                    if q_p in matched_map:
                        mapped_ants = [0 if ap == 0 else matched_map.get(ap, -1) for ap in ant_p_list]
                        mapped_ants = [ma for ma in mapped_ants if ma >= 0]
                        if mapped_ants:
                            b_tr_raw[matched_map[q_p]] = mapped_ants
                if b_tr_raw:
                    self._active_emb_transport = b_tr_raw
        else:
            self._active_lang_bias = None
            self._active_emb_transport = None

        disc_ms = (time.perf_counter() - t_disc0) * 1000.0
        self.discourse_overhead_ms_log.append(disc_ms)

        # Identical paired Rectified Flow seed across all methods
        flow_seed = int(self.ep_seed) * 10000 + int(step_idx)
        torch.manual_seed(flow_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(flow_seed)

        try:
            raw_chunk = self.policy.predict_action_chunk(batch)
        finally:
            self._active_lang_bias = None
            self._active_emb_transport = None

        actions_np = self._postprocess_chunk(raw_chunk, n_action_steps=n_action_steps)

        # Optional `hazard_repel` zero-DNN contrastive negative-flow repulsion diagnostic mode
        repel_applied = False
        if (
            self.hazard_repel
            and len(plan["v36_parsed"]["safety_spans"]) > 0
            and tok_k is not None
            and mask_k is not None
        ):
            # Focus strictly on the hazard span (`g = 1` on `m_inv`, `g = 0` on action clauses)
            haz_b = (-self.beta * (1.0 - plan["v36_s_mask"])).astype(np.float32)
            # Keep scaffold tokens neutral
            all_c = (
                np.clip(np.sum(plan["v36_c_masks"], axis=0), 0.0, 1.0)
                if plan["v36_c_masks"]
                else np.zeros(L_prompt, dtype=np.float32)
            )
            haz_b = np.where(all_c > 0.5, -self.beta, 0.0).astype(np.float32)
            b_haz_t, _, _ = self._project_prompt_bias_to_batch_tokens(
                plan=plan,
                prompt_b=haz_b,
                prompt_g=plan["v36_s_mask"],
                batch_lang_ids=batch[tok_k],
                batch_lang_mask=batch[mask_k],
            )
            saved_prev_desc = self._prev_siglip_desc
            saved_innov = self._last_siglip_innov
            torch.manual_seed(flow_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(flow_seed)
            self._active_lang_bias = b_haz_t
            try:
                haz_raw_chunk = self.policy.predict_action_chunk(batch)
            finally:
                self._active_lang_bias = None
                self._prev_siglip_desc = saved_prev_desc
                self._last_siglip_innov = saved_innov
            haz_actions_np = self._postprocess_chunk(haz_raw_chunk, n_action_steps=n_action_steps)
            # Repel translational velocity components `:3` away from hazard-attracted mode
            actions_np = actions_np.copy()
            actions_np[:, :3] = np.clip(
                actions_np[:, :3] + self.hazard_repel_gain * (actions_np[:, :3] - haz_actions_np[:, :3]),
                -1.0,
                1.0,
            )
            repel_applied = True

        ms = (time.perf_counter() - t0) * 1000.0
        self.act_ms_log.append(ms)

        # Summarize clause-level retention telemetry for Figure 4 episode timeline
        clause_mean_g = [
            round(float(prompt_g[cm > 0.5].mean()), 4) if bool((cm > 0.5).any()) else 0.0
            for cm in plan["v36_c_masks"]
        ]
        safety_mean_g = (
            round(float(prompt_g[plan["v36_s_mask"] > 0.5].mean()), 4)
            if bool((plan["v36_s_mask"] > 0.5).any())
            else None
        )
        tel_arr = (
            plan["coref_v36"]["r_v37_telemetry_by_k"]
            if use_v37_coref
            else plan["coref_v36"]["r_debias_by_k"]
        )
        max_ant_g = (
            round(float(tel_arr[ak].max()), 4)
            if ak < len(tel_arr)
            else 0.0
        )
        v37_tr_tokens = {
            plan["tok_pieces"][q_p].lstrip("▁Ġ"): [
                plan["tok_pieces"][si] for si in sp_list if 0 <= si < L_prompt
            ]
            for q_p, sp_list in plan["coref_v36"]["v37_span_by_k"][ak].items()
        }

        return {
            "ok": True,
            "actions": actions_np,
            "ms": round(ms, 3),
            "info": {
                "active_k": ak,
                "num_clauses": K_v36,
                "active_clause_text": clauses_v36[ak]["text"],
                "active_clause_aspect": clauses_v36[ak]["aspect"],
                "eff_task_str": eff_task_str,
                "bias_active": bias_active,
                "repel_applied": repel_applied,
                "siglip_innov": round(self._last_siglip_innov, 5),
                "clause_mean_g": clause_mean_g,
                "safety_mean_g": safety_mean_g,
                "max_antecedent_r": max_ant_g,
                "v37_transport_spans": v37_tr_tokens,
                "token_g": [round(float(x), 4) for x in prompt_g.tolist()],
                "tokens": plan["tok_pieces"],
                "discourse_overhead_ms": round(disc_ms, 3),
            },
        }

    def get_stats(self) -> Dict[str, Any]:
        v_alloc = (
            round(torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available() and self.device.type == "cuda"
            else 0.0
        )
        v_peak = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available() and self.device.type == "cuda"
            else 0.0
        )
        return {
            "ok": True,
            "stats": {
                "method": self.method,
                "beta": self.beta,
                "hazard_repel": self.hazard_repel,
                "mean_act_ms": round(float(np.mean(self.act_ms_log)), 2) if self.act_ms_log else 0.0,
                "mean_discourse_overhead_ms": (
                    round(float(np.mean(self.discourse_overhead_ms_log)), 3)
                    if self.discourse_overhead_ms_log
                    else 0.0
                ),
                "mask_hook_calls_prefix": self.mask_hook_calls_prefix,
                "mask_hook_calls_cross": self.mask_hook_calls_cross,
                "cached_prompts": len(self._prompt_cache),
                "vram_alloc_mb": v_alloc,
                "peak_vram_mb": v_peak,
            },
        }


# ---------------------------------------------------------------------------
# Length-Prefixed Unix Domain Socket RPC Transport
# ---------------------------------------------------------------------------
def recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn: socket.socket) -> Optional[Dict[str, Any]]:
    hdr = recv_exact(conn, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack(">I", hdr)
    payload = recv_exact(conn, length)
    if payload is None:
        return None
    return pickle.loads(payload)


def send_msg(conn: socket.socket, obj: Dict[str, Any]) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack(">I", len(payload)) + payload)


def run_server(args: argparse.Namespace) -> None:
    if not hasattr(socket, "AF_UNIX"):
        raise RuntimeError("Unix domain sockets (AF_UNIX) are required on Linux node106.")

    engine = PI05DiscourseEngine(
        weights_dir=args.weights_dir,
        tokenizer_dir=args.tokenizer_dir,
        device=args.device,
    )

    sock_path = Path(args.socket_path)
    if sock_path.exists():
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(4)
    print(f"[ACL2027-Server] Listening on unix://{sock_path}", flush=True)

    stop_flag = {"stop": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_flag["stop"] = True
        try:
            srv.close()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        while not stop_flag["stop"]:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            with conn:
                while not stop_flag["stop"]:
                    req = recv_msg(conn)
                    if req is None:
                        break
                    cmd = req.get("cmd", "")
                    try:
                        if cmd == "ping":
                            st = engine.get_stats()["stats"]
                            resp = {
                                "ok": True,
                                "device": str(engine.device),
                                "weights_dir": str(engine.weights_dir),
                                "visual_keys": engine.visual_keys,
                                "state_key": engine.state_key,
                                "vram_alloc_mb": st["vram_alloc_mb"],
                                "vram_peak_mb": st["peak_vram_mb"],
                            }
                        elif cmd == "reset_episode":
                            resp = engine.reset_episode(
                                method=req["method"],
                                ep_seed=req.get("ep_seed", 0),
                                hyperparams=req.get("hyperparams"),
                            )
                        elif cmd == "parse_only":
                            resp = engine.parse_only(task_str=req["task_str"])
                        elif cmd == "analyze_prompt_sink":
                            resp = engine.analyze_prompt_sink(sentence=req["sentence"])
                        elif cmd == "act":
                            resp = engine.act(
                                img_agent_u8=req["img_agent_u8"],
                                img_wrist_u8=req["img_wrist_u8"],
                                state8=req["state8"],
                                task_str=req["task_str"],
                                step_idx=req.get("step_idx", 0),
                                active_k=req.get("active_k", 0),
                                n_action_steps=req.get("n_action_steps", 10),
                            )
                        elif cmd == "get_stats":
                            resp = engine.get_stats()
                        elif cmd == "shutdown":
                            send_msg(conn, {"ok": True})
                            stop_flag["stop"] = True
                            break
                        else:
                            resp = {"ok": False, "error": f"Unknown cmd: {cmd}"}
                    except Exception as exc:
                        resp = {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        }
                    send_msg(conn, resp)
    finally:
        try:
            srv.close()
        except OSError:
            pass
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass
        print("[ACL2027-Server] Shutdown complete.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ACL 2027 v3.6-ACL Discourse-Gated PI0.5 Inference Server")
    p.add_argument("--socket_path", type=str, default=DEFAULT_SOCKET_PATH)
    p.add_argument("--weights_dir", type=str, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--tokenizer_dir", type=str, default=DEFAULT_TOKENIZER_DIR)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    run_server(parse_args())
