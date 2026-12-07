#!/usr/bin/env python3
"""Self-contained 1-command ProseFlow-Bench evaluator for White Circle Halo Competition.

Uses only libraries pre-installed in the public Halo image (torch, transformers, datasets, peft).
Evaluates a base model (Skill Baseline) or fine-tuned checkpoint across 3 seeds and prints
the headline ProseFlow Composite Score (0-100) + per-track breakdown.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from metrics import evaluate_pair  # noqa: E402

PROMPTS_DIR = THIS_DIR / "prompts"
BUILTIN_TONES = json.loads((PROMPTS_DIR / "tones.json").read_text(encoding="utf-8"))
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def clean_output(text: str) -> str:
    text = _THINK_RE.sub("", text)
    text = re.sub(r"^\s*to=user\s*", "", text)
    text = re.sub(r"^```[a-zA-Z]*\n|```$", "", text.strip())
    return text.strip()


def format_user_prompt(row: dict) -> str:
    tone = row["tone"]
    guide = row.get("tone_guide") or (BUILTIN_TONES[tone]["guide"] if tone in BUILTIN_TONES else None)
    lines = ["<rewrite_request>", f"  <tone>{tone}</tone>"]
    if guide:
        lines.append(f"  <tone_guide>{guide}</tone_guide>")
    if row.get("instruction"):
        lines.append(f"  <instruction>{row['instruction']}</instruction>")
    if row.get("style_reference"):
        lines.append(f"  <style_reference>\n{row['style_reference'].strip()}\n  </style_reference>")
    lines.append(f"  <intervention>{row.get('intervention', 'balanced')}</intervention>")
    lines.append("</rewrite_request>\n")
    lines.append("<draft>")
    lines.append(row["draft"].strip())
    lines.append("</draft>")
    return "\n".join(lines)


def compute_composite_score(tracks: dict[str, dict]) -> float:
    """Deterministic sample-proportional ProseFlow Composite Score in [0, 100]:
    - 50% Established Editing SARI (mean of iterater_doc & coedit SARI; 91/127 items)
    - 25% Fidelity (mean number_recall across all tracks, scaled 0-100)
    - 15% Length Discipline (penalizes runaway chatter/truncation vs 1.0 ideal)
    - 10% Punctuation & Slop Cleanliness (em-dash & anti-slop penalty)
    """
    iter_sari = tracks.get("iterater_doc", {}).get("sari", 0.0)
    coedit_sari = tracks.get("coedit", {}).get("sari", 0.0)
    sari_part = 0.5 * (iter_sari + coedit_sari)

    recalls = [t.get("number_recall", 0.0) for t in tracks.values()]
    fidelity_part = (sum(recalls) / max(len(recalls), 1)) * 100.0

    len_penalties = [max(0.0, 100.0 - 40.0 * abs(t.get("length_ratio", 1.0) - 1.0)) for t in tracks.values()]
    len_part = sum(len_penalties) / max(len(len_penalties), 1)

    em_dashes = sum(t.get("pred_em_dashes_per_100w", 0.0) for t in tracks.values()) / max(len(tracks), 1)
    anti_slop = tracks.get("antislop_prosody", {}).get("pred_slop_per_100w", 8.0)
    clean_part = max(0.0, 100.0 - 40.0 * em_dashes - 4.0 * anti_slop)

    return round(0.50 * sari_part + 0.25 * fidelity_part + 0.15 * len_part + 0.10 * clean_part, 2)


def load_model_and_tokenizer(model_id: str, adapter: str | None, revision: str | None, chat_template_path: str | None):
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left", trust_remote_code=True)
    if chat_template_path and Path(chat_template_path).exists():
        tok.chat_template = Path(chat_template_path).read_text(encoding="utf-8")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or "<|endoftext|>"

    kwargs = dict(dtype=torch.bfloat16, trust_remote_code=True)
    if revision:
        kwargs["revision"] = revision
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model = model.to("cuda:0" if torch.cuda.is_available() else "cpu")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate ProseFlow-Bench v1 across 3 seeds.")
    p.add_argument("--model", required=True, help="HF model ID or local path")
    p.add_argument("--adapter", default=None, help="Optional LoRA adapter HF repo or local path")
    p.add_argument("--revision", default=None)
    p.add_argument("--mode", choices=["skill", "sft"], default="sft")
    p.add_argument("--dataset", default="saivineethks/proseflow-bench-v1")
    p.add_argument("--chat-template", default=None)
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    ds = load_dataset(args.dataset, split="train")
    rows = [dict(r) for r in ds]
    sys_prompt = (PROMPTS_DIR / ("skill_baseline.md" if args.mode == "skill" else "sft_runtime.md")).read_text(encoding="utf-8").strip()

    model, tok = load_model_and_tokenizer(args.model, args.adapter, args.revision, args.chat_template)
    eos_id = model.generation_config.eos_token_id or tok.eos_token_id

    prompts = []
    for r in rows:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": format_user_prompt(r)}]
        for extra in ({"enable_thinking": False}, {"reasoning_effort": "none"}, {}):
            try:
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra))
                break
            except TypeError:
                continue

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    seed_scores = []
    last_tracks = {}
    t0 = time.time()

    for seed in seeds:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        preds = []
        for i in range(0, len(prompts), args.batch_size):
            chunk = prompts[i : i + args.batch_size]
            inp = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            with torch.inference_mode():
                gen = model.generate(
                    **inp,
                    max_new_tokens=384,
                    do_sample=True,
                    temperature=0.3,
                    top_p=0.9,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=eos_id,
                )
            plen = inp["input_ids"].shape[1]
            decoded = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
            preds.extend(clean_output(d) for d in decoded)

        by_track = defaultdict(list)
        for r, pred in zip(rows, preds):
            by_track[r["track"]].append(evaluate_pair(r["draft"], pred, r.get("reference")))

        tracks = {}
        for t, items in by_track.items():
            agg = {"n": len(items)}
            for k in ["pred_slop_per_100w", "pred_burstiness_cv", "pred_commas_per_100w",
                      "pred_em_dashes_per_100w", "number_recall", "length_ratio", "sari"]:
                vals = [it[k] for it in items if k in it and it[k] is not None]
                if vals:
                    agg[k] = round(sum(vals) / len(vals), 4)
            tracks[t] = agg
        score = compute_composite_score(tracks)
        seed_scores.append(score)
        last_tracks = tracks
        print(f"[seed={seed}] ProseFlow Composite Score = {score:.2f}")

    mean_score = round(sum(seed_scores) / len(seed_scores), 2)
    result = {
        "model": args.model,
        "adapter": args.adapter,
        "mode": args.mode,
        "seeds": seeds,
        "seed_scores": seed_scores,
        "mean_composite_score": mean_score,
        "elapsed_sec": round(time.time() - t0, 1),
        "tracks": last_tracks,
    }
    print(f"HEADLINE ProseFlow Composite Score (mean over {len(seeds)} seeds): {mean_score:.2f}")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
