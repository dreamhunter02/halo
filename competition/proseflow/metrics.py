from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Optional

# Curated AI-slop lexical phrases (drawn from EQ-Bench Slop / Antislop literature)
SLOP_PHRASES = [
    r"\bdelve(?:s|d|ing)?\b",
    r"\btapestry\b",
    r"\btestament to\b",
    r"\bbeacon of\b",
    r"\bunderscore(?:s|d|ing)?\b",
    r"\bpivotal\b",
    r"\bparamount\b",
    r"\bmultifaceted\b",
    r"\bseamless(?:ly)?\b",
    r"\bfoster(?:s|ed|ing)?\b",
    r"\belevate(?:s|d|ing)?\b",
    r"\brealm of\b",
    r"\blandscape of\b",
    r"\bin today's (?:rapidly evolving|fast-paced|digital) (?:world|landscape|era)\b",
    r"\bit is (?:worth noting|crucial to note|important to note|essential to understand) that\b",
    r"\bin conclusion,\b",
    r"\bfurthermore,\b",
    r"\bmoreover,\b",
    r"\bgame[- ]changer\b",
    r"\bunlock(?:s|ed|ing)? (?:the )?(?:full )?potential\b",
    r"\bholistic approach\b",
    r"\bnavigate the complexities\b",
    r"\bembark on a journey\b",
    r"\brobust framework\b",
    r"\bcutting[- ]edge\b",
    r"\bsynergy\b",
    r"\bleverage(?:s|d|ing)?\b",
]

# Structural AI-slop patterns (contrastive negations, theatrical staccato fragments)
STRUCTURAL_SLOP_PATTERNS = [
    r"\b(?:is|are|was|were|'s) not (?:just|merely|only|simply) [^.;!?]{2,60}[,;—–-]\s*(?:it's|it is|they are|but|rather)\b",
    r"\bnot only [^.;!?]{2,60}, but also\b",
    r"\bmore than just [^.;!?]{2,40}[—–;:]\b",
]

_SLOP_REGEXES = [re.compile(p, re.IGNORECASE) for p in SLOP_PHRASES]
_STRUCT_REGEXES = [re.compile(p, re.IGNORECASE) for p in STRUCTURAL_SLOP_PATTERNS]
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD_RE = re.compile(r"[A-Za-z0-9'-]+")


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    sents = [s.strip() for s in _SENT_SPLIT.split(cleaned) if s.strip()]
    return sents if sents else [cleaned]


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def compute_prosody_and_slop(text: str) -> dict[str, float]:
    words = tokenize_words(text)
    n_words = max(len(words), 1)
    sents = split_sentences(text)
    sent_lengths = [len(tokenize_words(s)) for s in sents] or [0]

    mean_len = sum(sent_lengths) / len(sent_lengths)
    if len(sent_lengths) > 1:
        var = sum((x - mean_len) ** 2 for x in sent_lengths) / len(sent_lengths)
        std_len = math.sqrt(var)
    else:
        std_len = 0.0
    burstiness_cv = std_len / mean_len if mean_len > 0 else 0.0

    # Consecutive short sentences (<= 6 words) — staccato AI cadence indicator
    short_sent_ratio = sum(1 for x in sent_lengths if 0 < x <= 6) / len(sent_lengths)

    commas = text.count(",")
    em_dashes = text.count("—") + text.count("--") + text.count(" – ")
    colons = text.count(":")

    lexical_hits = sum(len(rx.findall(text)) for rx in _SLOP_REGEXES)
    struct_hits = sum(len(rx.findall(text)) for rx in _STRUCT_REGEXES)
    total_slop_hits = lexical_hits + 2 * struct_hits  # weight structural clichés higher
    slop_per_100w = (total_slop_hits / n_words) * 100.0

    return {
        "word_count": float(len(words)),
        "sentence_count": float(len(sents)),
        "mean_sentence_len": round(mean_len, 2),
        "sentence_len_std": round(std_len, 2),
        "burstiness_cv": round(burstiness_cv, 3),
        "short_sentence_ratio": round(short_sent_ratio, 3),
        "commas_per_100w": round((commas / n_words) * 100.0, 2),
        "em_dashes_per_100w": round((em_dashes / n_words) * 100.0, 2),
        "colons_per_100w": round((colons / n_words) * 100.0, 2),
        "slop_hits": float(total_slop_hits),
        "slop_per_100w": round(slop_per_100w, 3),
    }


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_sari(source: str, prediction: str, reference: str) -> float:
    """Standard corpus-level/sentence-level SARI (Xu et al., 2016) in [0, 100]."""
    src = tokenize_words(source)
    pred = tokenize_words(prediction)
    ref = tokenize_words(reference)

    add_scores, keep_scores, del_scores = [], [], []
    for n in range(1, 5):
        s_ng = set(_ngrams(src, n).keys())
        p_ng = set(_ngrams(pred, n).keys())
        r_ng = set(_ngrams(ref, n).keys())

        # Keep
        s_keep = s_ng & r_ng
        p_keep = s_ng & p_ng
        keep_match = s_keep & p_keep
        kp = len(keep_match) / len(p_keep) if p_keep else (1.0 if not s_keep else 0.0)
        kr = len(keep_match) / len(s_keep) if s_keep else (1.0 if not p_keep else 0.0)
        keep_scores.append(2 * kp * kr / (kp + kr) if (kp + kr) > 0 else 0.0)

        # Add
        p_add = p_ng - s_ng
        r_add = r_ng - s_ng
        add_match = p_add & r_add
        ap = len(add_match) / len(p_add) if p_add else (1.0 if not r_add else 0.0)
        ar = len(add_match) / len(r_add) if r_add else (1.0 if not p_add else 0.0)
        add_scores.append(2 * ap * ar / (ap + ar) if (ap + ar) > 0 else 0.0)

        # Delete (precision-focused per Xu et al.)
        p_del = s_ng - p_ng
        r_del = s_ng - r_ng
        del_match = p_del & r_del
        dp = len(del_match) / len(p_del) if p_del else (1.0 if not r_del else 0.0)
        del_scores.append(dp)

    sari = (sum(add_scores) / 4.0 + sum(keep_scores) / 4.0 + sum(del_scores) / 4.0) / 3.0
    return round(sari * 100.0, 2)


def compute_content_overlap(source: str, prediction: str) -> dict[str, float]:
    """Lightweight proxy for content/number preservation (supplemented by NLI/LLM claim check)."""
    src_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", source))
    pred_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", prediction))
    num_recall = len(src_nums & pred_nums) / len(src_nums) if src_nums else 1.0

    src_words = tokenize_words(source)
    pred_words = tokenize_words(prediction)
    s_set, p_set = set(src_words), set(pred_words)
    inter = len(s_set & p_set)
    prec = inter / len(p_set) if p_set else 0.0
    rec = inter / len(s_set) if s_set else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    len_ratio = len(pred_words) / max(len(src_words), 1)

    return {
        "number_recall": round(num_recall, 3),
        "vocab_f1": round(f1, 3),
        "length_ratio": round(len_ratio, 3),
        "is_copied_verbatim": 1.0 if source.strip() == prediction.strip() else 0.0,
    }


def evaluate_pair(
    source: str,
    prediction: str,
    reference: Optional[str] = None,
) -> dict[str, Any]:
    src_m = compute_prosody_and_slop(source)
    pred_m = compute_prosody_and_slop(prediction)
    overlap = compute_content_overlap(source, prediction)
    result: dict[str, Any] = {
        "source_slop_per_100w": src_m["slop_per_100w"],
        "pred_slop_per_100w": pred_m["slop_per_100w"],
        "slop_delta": round(pred_m["slop_per_100w"] - src_m["slop_per_100w"], 3),
        "source_burstiness_cv": src_m["burstiness_cv"],
        "pred_burstiness_cv": pred_m["burstiness_cv"],
        "burstiness_delta": round(pred_m["burstiness_cv"] - src_m["burstiness_cv"], 3),
        "source_commas_per_100w": src_m["commas_per_100w"],
        "pred_commas_per_100w": pred_m["commas_per_100w"],
        "pred_em_dashes_per_100w": pred_m["em_dashes_per_100w"],
        "pred_short_sentence_ratio": pred_m["short_sentence_ratio"],
        "pred_mean_sentence_len": pred_m["mean_sentence_len"],
        **overlap,
    }
    if reference:
        result["sari"] = compute_sari(source, prediction, reference)
    return result
