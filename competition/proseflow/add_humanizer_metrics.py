from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean

# Humanizer-17 deterministic tell detectors mapped to blader/humanizer v4.0 §1-§23
PATTERNS = {
    "s1_not_x_but_y": [
        r"\b(?:is|are|was|were|'s) not (?:just|merely|only|simply) [^.;!?]{2,70}[,;—–-]\s*(?:it's|it is|they are|but|rather)\b",
        r"\bnot only [^.;!?]{2,70}, but also\b",
        r"\bmore than just [^.;!?]{2,50}[—–;:]\b",
        r"\bit's not about [^.;!?]{2,60}[.;—–-]\s*it's about\b",
    ],
    "s3_s4_staged_sayings": [
        r"\blet that sink in\b",
        r"\bhere's the (?:thing|truth|reality|kicker|catch)\s*[:—-]",
        r"\bthe reality is\b",
        r"\bthink about it\b",
        r"\bmake no mistake\b",
        r"\bat the end of the day\b",
        r"\bin a world where\b",
        r"\bwhen it comes to\b",
    ],
    "s6_forced_triads": [
        r"\b[A-Za-z-]{3,20},\s+[A-Za-z-]{3,20},\s+and\s+[A-Za-z-]{3,20}\b",
    ],
    "s12_ai_vocab": [
        r"\bdelve(?:s|d|ing)?\b", r"\btapestry\b", r"\bunderscore(?:s|d|ing)?\b",
        r"\bpivotal\b", r"\bparamount\b", r"\bmultifaceted\b", r"\bseamless(?:ly)?\b",
        r"\bfoster(?:s|ed|ing)?\b", r"\belevate(?:s|d|ing)?\b", r"\bleverage(?:s|d|ing)?\b",
        r"\bnuanced\b", r"\bintricate\b", r"\bmeticulous(?:ly)?\b", r"\bcomprehensive\b",
        r"\btransformative\b", r"\bgroundbreaking\b", r"\bvibrant\b", r"\bcrucial\b",
        r"\bvital\b", r"\bmoreover,\b", r"\bfurthermore,\b", r"\bin conclusion,\b",
    ],
    "s13_inflated_sig": [
        r"\btestament to\b", r"\bbeacon of\b", r"\brealm of\b", r"\blandscape of\b",
        r"\bin today's (?:rapidly evolving|fast-paced|digital) (?:world|landscape|era)\b",
        r"\bembark on a (?:transformative )?journey\b",
        r"\bmarks? a (?:pivotal|significant|major) (?:milestone|shift|turning point)\b",
        r"\breshaping the (?:future|landscape|way)\b",
    ],
    "s15_shallow_ing": [
        r",\s+(?:highlighting|underscoring|showcasing|ensuring|reflecting|fostering|demonstrating|illustrating|emphasizing|paving the way|serving as|marking|signaling)\b",
    ],
    "s16_sales_lang": [
        r"\bgame[- ]changer\b", r"\bunlock(?:s|ed|ing)? (?:the )?(?:full )?potential\b",
        r"\bholistic approach\b", r"\bnavigate the complexities\b", r"\brobust framework\b",
        r"\bcutting[- ]edge\b", r"\bsynergy\b", r"\bnext[- ]generation\b", r"\bworld[- ]class\b",
    ],
    "s17_borrowed_auth": [
        r"\b(?:experts|analysts|observers|critics|industry leaders|researchers) (?:say|note|agree|argue|suggest|point out)\b",
        r"\bstudies show\b", r"\bresearch suggests\b", r"\bit is widely (?:known|believed|accepted)\b",
    ],
    "s18_avoid_be_have": [
        r"\b(?:serves|stands|acts) as a\b", r"\bboasts? (?:a|an)\b", r"\brepresents? a (?:key|major|significant|pivotal)\b",
    ],
    "s19_bold_decor": [
        r"\*\*[A-Za-z0-9][^*]{2,40}:\*\*",
        r"\*\*[A-Za-z0-9][^*]{2,40}\*\*:",
    ],
    "s22_s23_chatbot_disclaimers": [
        r"^(?:sure|certainly|absolutely|great question|here is|here's)[!:,]",
        r"\bi hope this helps\b", r"\blet me know if you\b",
        r"\bit is (?:worth noting|crucial to note|important to note|essential to understand) that\b",
        r"\bas of my last update\b",
    ],
}

COMPILED = {k: [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in v] for k, v in PATTERNS.items()}
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
WORD_RE = re.compile(r"[A-Za-z0-9'-]+")
HYPHEN_PAIR_RE = re.compile(r"\b[a-z]{3,}-[a-z]{3,}\b", re.IGNORECASE)


def score_humanizer_17(text: str) -> dict[str, float]:
    words = WORD_RE.findall(text.lower())
    n_words = max(len(words), 1)
    sents = [s.strip() for s in SENT_SPLIT.split(re.sub(r"\s+", " ", text.strip())) if s.strip()]
    sent_lens = [len(WORD_RE.findall(s)) for s in sents] or [0]

    counts = {k: sum(len(rx.findall(text)) for rx in rxs) for k, rxs in COMPILED.items()}
    counts["s2_short_frags"] = sum(1 for l in sent_lens if 0 < l <= 5)

    rep_open = 0
    for i in range(1, len(sents)):
        w0 = WORD_RE.findall(sents[i - 1].lower())
        w1 = WORD_RE.findall(sents[i].lower())
        if w0 and w1 and w0[0] == w1[0] and w0[0] not in ("the", "a", "an"):
            rep_open += 1
    counts["s7_rep_openings"] = rep_open
    counts["s8_dashes"] = text.count("—") + text.count("--") + text.count(" – ")
    counts["s10_hyphen_pairs"] = len(HYPHEN_PAIR_RE.findall(text))
    counts["s21_curly_quotes"] = sum(text.count(c) for c in ["\u201c", "\u201d", "\u2018", "\u2019"])

    core_keys = [
        "s1_not_x_but_y", "s2_short_frags", "s3_s4_staged_sayings", "s6_forced_triads",
        "s7_rep_openings", "s8_dashes", "s12_ai_vocab", "s13_inflated_sig",
        "s15_shallow_ing", "s16_sales_lang", "s17_borrowed_auth", "s18_avoid_be_have",
        "s19_bold_decor", "s22_s23_chatbot_disclaimers",
    ]
    core_hits = sum(counts[k] for k in core_keys)
    all_hits = core_hits + counts["s10_hyphen_pairs"] + counts["s21_curly_quotes"]
    return {
        "humanizer_core_per_100w": round(core_hits / n_words * 100.0, 2),
        "humanizer_all_per_100w": round(all_hits / n_words * 100.0, 2),
        **{f"{k}_per_100w": round(v / n_words * 100.0, 2) for k, v in counts.items()},
    }


def main() -> None:
    runs = [
        ("Input Drafts (raw)", "results/gemma4_e4b_skill_predictions.jsonl", "draft"),
        ("coedit-large (770M)", "results/coedit_large_predictions.jsonl", "prediction"),
        ("Qwen3-4B + Our Skill", "results/qwen3_4b_skill_predictions.jsonl", "prediction"),
        ("Gemma-4 E4B + Our Skill", "results/gemma4_e4b_skill_predictions.jsonl", "prediction"),
        ("Gemma-4 E4B + blader/humanizer v4.0", "results/gemma4_e4b_blader_humanizer_predictions.jsonl", "prediction"),
        ("GPT-5.4-mini + blader/humanizer v4.0", "results/gpt54_mini_blader_humanizer_predictions.jsonl", "prediction"),
        ("ProseFlow Gemma-4 E4B (ft-gemma)", "results/gemma4_e4b_halo_sft_dpo_gentle_predictions.jsonl", "prediction"),
        ("ProseFlow Inkling-2-Mini (ft-inkling)", "results/inkling2_mini_halo_sft_predictions.jsonl", "prediction"),
        ("ProseFlow Muse-Glimmer-30B (ft-meta)", "results/muse_glimmer_30b_halo_sft_predictions.jsonl", "prediction"),
    ]

    header = f"{'System':40s} | {'All127 Core':>11s} | {'AntiSlop':>8s} | {'Tone':>6s} | {'s6 Triad':>8s} | {'s15 -ing':>8s} | {'s8 Dash':>7s} | {'s12 Voc':>7s}"
    print(header)
    print("-" * len(header))
    out_summary = {}
    for name, path, field in runs:
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        all_s = [score_humanizer_17(r[field]) for r in rows]
        anti_s = [score_humanizer_17(r[field]) for r in rows if r.get("track") == "antislop_prosody"]
        tone_s = [score_humanizer_17(r[field]) for r in rows if str(r.get("track", "")).startswith("tone_")]
        row_m = {
            "all_core": round(mean(x["humanizer_core_per_100w"] for x in all_s), 2),
            "antislop_core": round(mean(x["humanizer_core_per_100w"] for x in anti_s), 2),
            "tone_core": round(mean(x["humanizer_core_per_100w"] for x in tone_s), 2),
            "s6_triads": round(mean(x["s6_forced_triads_per_100w"] for x in all_s), 2),
            "s15_ing": round(mean(x["s15_shallow_ing_per_100w"] for x in all_s), 2),
            "s8_dashes": round(mean(x["s8_dashes_per_100w"] for x in all_s), 2),
            "s12_ai_vocab": round(mean(x["s12_ai_vocab_per_100w"] for x in all_s), 2),
        }
        out_summary[name] = row_m
        print(
            f"{name:40s} | {row_m['all_core']:11.2f} | {row_m['antislop_core']:8.2f} | "
            f"{row_m['tone_core']:6.2f} | {row_m['s6_triads']:8.2f} | {row_m['s15_ing']:8.2f} | "
            f"{row_m['s8_dashes']:7.2f} | {row_m['s12_ai_vocab']:7.2f}"
        )

    Path("results/humanizer17_rescore_summary.json").write_text(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
