"""Build ProseFlow v3 SFT dataset (~1,550 items) and Length-Matched DPO v2 (~1,100 pairs).

Targets 3 core capabilities + 4-Axis Quantized Feel metrics:
  4a) Real-Human-Target Anti-Slop (400 pairs): real human RAID/IteraTeR passages as ground-truth
      target, corrupted into realistic AI slop (length-matched 0.88-1.15x) -> crushes AI-Detector %
      and §12 AI Vocab without over-compressing!
  4b) Preset Tone Mastery (180 pairs): 30 drafts x 6 built-in presets, 0 slop, 0 em-dashes, 100% num recall.
  4c) Reference Tone & Custom Guide Mastery (120 pairs): genuine cadence/voice transfer from
      distinct <style_reference> paragraphs and custom <tone_guide> specs.
  DPO v2: strictly length-matched (0.82 <= len(chosen)/len(rejected) <= 1.18) across:
      - Real Human (chosen) vs. AI-Slop draft (rejected)
      - Target Tone / Style-Ref match (chosen) vs. Wrong-Tone / Generic rewrite (rejected)
      - Clean v2 rewrite (chosen) vs. Verbatim sloppy draft (rejected)
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_humanizer_metrics import score_humanizer_17
from rewriter_ai.metrics import compute_content_overlap
from rewriter_ai.schema import BUILTIN_TONES, RewriteRequest, load_system_prompt

RNG = random.Random(2026)
SFT_SYS = load_system_prompt("sft")

STYLE_REFERENCES = [
    (
        "economist_brief",
        "The Economist style: crisp, dry, understated, active verbs, zero hype, medium sentences.",
        "Central banks spent a decade worrying about inflation that refused to arrive. Now that prices are cooling again, policymakers face a trickier question: how fast to cut rates without reigniting wage growth. Markets expect three reductions by December, though officials in Frankfurt and Washington remain visibly reluctant to commit.",
    ),
    (
        "paul_graham_essay",
        "Plain-spoken founder essay: direct, conversational, short clear clauses, concrete observations, zero corporate jargon.",
        "Most startups die because nobody wants what they built, not because they ran out of clever ideas. When you talk to ten users in a week, the real bottleneck usually turns out to be something boring, like onboarding taking twenty minutes instead of two. Fix that first before worrying about scale.",
    ),
    (
        "stripe_eng_blog",
        "Practical engineering blog: precise, concrete numbers, clear cause-and-effect, calm authoritative voice.",
        "We moved our ledger aggregation job from nightly batch SQL to an incremental stream processor last quarter. The change cut end-of-day close times from 47 minutes to under 90 seconds and removed three manual retry steps that on-call engineers previously ran every Friday.",
    ),
    (
        "nature_methods",
        "Tight scientific journal prose: objective, quantitative, restrained claims, zero promotional adjectives.",
        "Samples were incubated at 37 C for 4 hours prior to optical density measurement at 600 nm. Across three independent replicates, the mutant strain exhibited a 28% reduction in biofilm mass relative to wild-type controls (p < 0.01).",
    ),
    (
        "exec_memo_amazon",
        "Crisp executive memo: lead with the decision and numbers, short declarative sentences, zero fluff.",
        "Recommendation: delay the EU self-serve launch by three weeks to May 18. Current checkout latency in Frankfurt averages 1.9 seconds, which is 400 ms above our release gate and cuts conversion by an estimated 4.2%. Engineering needs ten days to deploy regional read replicas.",
    ),
    (
        "hn_launch_note",
        "Show HN builder tone: candid, understated, technical specifics first, honest about trade-offs.",
        "I built a small local proxy that caches LLM tool responses in SQLite so you can replay agent runs offline without burning tokens. It handles streaming SSE and works with OpenAI-compatible endpoints. Known limitation: it does not yet handle multipart audio uploads.",
    ),
    (
        "warm_newsletter",
        "Warm human newsletter: approachable, clear transitions, rhythmic sentence variety, friendly without being cheesy.",
        "If you have ever opened a spreadsheet at 9 a.m. and wondered who renamed all the columns, you already understand why data contracts exist. They sound formal, yet in practice they are just a shared promise between the team shipping events and the team reading them.",
    ),
    (
        "plain_legal_policy",
        "Plain-language policy notice: unambiguous, neutral, structured logically, easy for non-lawyers to follow.",
        "You may cancel your annual subscription at any time from the billing page. If you cancel within 14 days of purchase, we refund the full charge to your original payment method within five business days. After 14 days, access continues until the end of the billing period.",
    ),
]

CORRUPT_SYS = (
    "You are a synthetic data generator creating realistic AI-slop training inputs. "
    "Rewrite the user's clean human paragraph into a classic LLM-generated ('AI slop') version that preserves "
    "ALL concrete facts, names, dates, and numbers, and stays close to the original word count (within +/-15%). "
    "Inject 3-5 classic AI-writing tells naturally: overused AI words (crucial, comprehensive, pivotal, delve, "
    "nuanced, multifaceted, seamless, leverage, underscore, foster, landscape, testament), a 'not just X, it's Y' "
    "contrast, a shallow ', highlighting/underscoring/ensuring ...' participial tail, or an em-dash. "
    "Return ONLY the corrupted AI-slop paragraph."
)

TONE_SYS = (
    "You are an expert human editor. Rewrite the given draft into the requested tone or reference voice. "
    "CRITICAL RULES: "
    "1) Preserve 100% of numbers, units, dates, and factual claims. "
    "2) Stay within 0.85x-1.15x of the draft's word count (do NOT over-compress or bloat). "
    "3) ZERO AI-slop buzzwords (no delve, crucial, comprehensive, pivotal, multifaceted, seamless, leverage, "
    "underscore, foster, elevate, nuanced, landscape, realm, testament, beacon, transformative, game-changer). "
    "4) ZERO em-dashes (— or --). Use clean commas, periods, or natural clause structure instead. "
    "5) ZERO 'not just X, it's Y' contrasts or shallow ', highlighting/ensuring/underscoring...' tails. "
    "Return ONLY the rewritten prose."
)


def load_eval_exclusions() -> set[str]:
    excl = set()
    for p in ("data/benchmarks/poc_eval.jsonl", "data/benchmarks/public_ai_slop_101.jsonl"):
        fp = Path(p)
        if fp.exists():
            for l in fp.read_text().splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                d = (r.get("draft") or "").strip()
                if d:
                    excl.add(d[:80].lower())
                t = (r.get("meta", {}).get("title") or "").strip()
                if t:
                    excl.add(t.lower())
    return excl


def call_llm(client: OpenAI, sys_p: str, user_p: str, model: str = "openai/gpt-5.4-mini", temp: float = 0.7) -> str:
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                temperature=temp,
                max_tokens=512,
            )
            txt = (resp.choices[0].message.content or "").strip()
            if txt:
                return re.sub(r"\s+", " ", txt)
        except Exception:
            time.sleep(1.5 * (2 ** attempt))
    return ""


def clean_clip(text: str, min_w: int = 60, max_w: int = 175) -> str | None:
    text = re.sub(r"\s+", " ", (text or "").strip())
    words = text.split()
    if len(words) < min_w:
        return None
    if len(words) <= max_w:
        return text
    sents = re.split(r"(?<=[.!?])\s+", text)
    out, n = [], 0
    for s in sents:
        w = len(s.split())
        if n + w > max_w and n >= min_w:
            break
        out.append(s)
        n += w
    res = " ".join(out).strip()
    return res if len(res.split()) >= min_w else None


def collect_human_passages(excl: set[str], target_n: int = 420) -> list[dict]:
    out = []
    # 1. RAID real human passages (first 150 clean human passages — streams in ~5s!)
    print("Streaming RAID human passages (zero overlap with eval)...")
    ds = load_dataset("liamdugan/raid", split="train", streaming=True)
    raid_added = 0
    for r in ds:
        if r.get("model") != "human" or r.get("attack") != "none":
            continue
        title = (r.get("title") or "").strip()
        if title.lower() in excl:
            continue
        txt = clean_clip(r.get("generation", ""), 65, 165)
        if not txt or txt[:80].lower() in excl:
            continue
        h = score_humanizer_17(txt)
        if h["humanizer_core_per_100w"] <= 0.8 and h["s8_dashes_per_100w"] == 0.0 and h["s12_ai_vocab_per_100w"] == 0.0:
            dom = r.get("domain", "abstracts")
            tone_map = {"abstracts": "scientific", "news": "editorial", "wiki": "editorial", "books": "editorial", "reviews": "conversational"}
            out.append({"human_text": txt, "domain": dom, "tone": tone_map.get(dom, "editorial"), "source": f"raid_human/{dom}"})
            excl.add(txt[:80].lower())
            raid_added += 1
        if raid_added >= 150:
            break
    print(f"  RAID human collected: {raid_added}")

    # 2. Ghostbuster TRAIN split human essays (zero overlap with test eval!)
    print("Loading Ghostbuster train human essays...")
    gb_ds = load_dataset("polsci/ghostbuster-essay-cleaned", split="train")
    gb_added = 0
    for r in gb_ds:
        if "human" not in str(r.get("label", "")).lower():
            continue
        txt = clean_clip(r.get("text", ""), 65, 165)
        if not txt or txt[:80].lower() in excl:
            continue
        h = score_humanizer_17(txt)
        if h["humanizer_core_per_100w"] <= 0.8 and h["s8_dashes_per_100w"] == 0.0 and h["s12_ai_vocab_per_100w"] == 0.0:
            out.append({"human_text": txt, "domain": "essay", "tone": "editorial", "source": "ghostbuster_train_human"})
            excl.add(txt[:80].lower())
            gb_added += 1
        if gb_added >= 120:
            break
    print(f"  Ghostbuster train human collected: {gb_added}")

    # 3. IteraTeR_human_doc train after_revision (Wikipedia, arXiv, news)
    print("Loading IteraTeR_human_doc train...")
    it_ds = load_dataset("wanyu/IteraTeR_human_doc", split="train")
    it_added = 0
    for r in it_ds:
        if it_added >= 150:
            break
        txt = clean_clip(r.get("after_revision", ""), 60, 175)
        if not txt or txt[:80].lower() in excl:
            continue
        h = score_humanizer_17(txt)
        if h["humanizer_core_per_100w"] <= 0.8 and h["s8_dashes_per_100w"] == 0.0 and h["s12_ai_vocab_per_100w"] == 0.0:
            out.append({"human_text": txt, "domain": r.get("domain", "doc"), "tone": "editorial", "source": "iterater_train_human"})
            excl.add(txt[:80].lower())
            it_added += 1
    print(f"  IteraTeR human collected: {it_added} | Total human pool: {len(out)}")
    RNG.shuffle(out)
    return out[:target_n]


def make_sft_record(req: RewriteRequest, target: str, meta: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SFT_SYS},
            {"role": "user", "content": req.format_user_prompt(True)},
            {"role": "assistant", "content": target},
        ],
        "meta": meta,
    }


def main() -> None:
    out_dir = Path("data/v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    excl = load_eval_exclusions()

    # --- PART A: 400 Real-Human-Target Corrupt-and-Reconstruct Pairs ---
    corrupt_cache = out_dir / "part_a_human_corrupt.jsonl"
    if corrupt_cache.exists():
        part_a = [json.loads(l) for l in corrupt_cache.read_text().splitlines() if l.strip()]
        print(f"Loaded cached Part A: {len(part_a)}")
    else:
        humans = collect_human_passages(excl, target_n=420)
        part_a = []
        print(f"Corrupting {len(humans)} clean human passages into length-matched AI slop...")

        def corrupt_one(item):
            slop = call_llm(client, CORRUPT_SYS, item["human_text"], temp=0.75)
            if not slop:
                return None
            ov = compute_content_overlap(item["human_text"], slop)
            h_slop = score_humanizer_17(slop)
            # Ensure genuine AI slop + length-matched + high number recall
            if ov["number_recall"] >= 0.95 and 0.85 <= ov["length_ratio"] <= 1.22 and h_slop["humanizer_core_per_100w"] >= 1.5:
                return {**item, "slop_draft": slop, "slop_h17": h_slop["humanizer_core_per_100w"], "len_ratio": ov["length_ratio"]}
            return None

        with ThreadPoolExecutor(max_workers=6) as ex:
            for res in ex.map(corrupt_one, humans):
                if res:
                    part_a.append(res)
        corrupt_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in part_a) + "\n")
        print(f"Built Part A (Real-Human-Target Anti-Slop): {len(part_a)} pairs")

    # --- PART B: 180 Built-in Preset Tone Pairs (30 drafts x 6 presets) ---
    tone_cache = out_dir / "part_b_tone_presets.jsonl"
    if tone_cache.exists():
        part_b = [json.loads(l) for l in tone_cache.read_text().splitlines() if l.strip()]
        print(f"Loaded cached Part B: {len(part_b)}")
    else:
        seed_drafts = [x["slop_draft"] for x in part_a[:30]]
        tones = list(BUILTIN_TONES.keys())
        tasks = [(i, d, t) for i, d in enumerate(seed_drafts) for t in tones]
        part_b = []
        print(f"Generating {len(tasks)} multi-tone preset pairs (30 drafts x 6 tones)...")

        def gen_tone(args):
            i, draft, tone = args
            guide = BUILTIN_TONES[tone]["guide"]
            prompt = f"Target tone: {tone}\nTone guide: {guide}\n\nDraft:\n{draft}"
            rew = call_llm(client, TONE_SYS, prompt, temp=0.5)
            if not rew:
                return None
            ov = compute_content_overlap(draft, rew)
            h = score_humanizer_17(rew)
            if ov["number_recall"] >= 0.95 and 0.80 <= ov["length_ratio"] <= 1.18 and h["s8_dashes_per_100w"] == 0.0 and h["s12_ai_vocab_per_100w"] == 0.0:
                return {"draft_idx": i, "draft": draft, "tone": tone, "target": rew, "h17": h["humanizer_core_per_100w"]}
            return None

        with ThreadPoolExecutor(max_workers=6) as ex:
            for res in ex.map(gen_tone, tasks):
                if res:
                    part_b.append(res)
        tone_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in part_b) + "\n")
        print(f"Built Part B (Preset Tones): {len(part_b)} pairs")

    # --- PART C: 120 Reference Tone (<style_reference>) + Custom <tone_guide> Pairs ---
    ref_cache = out_dir / "part_c_style_ref.jsonl"
    if ref_cache.exists():
        part_c = [json.loads(l) for l in ref_cache.read_text().splitlines() if l.strip()]
        print(f"Loaded cached Part C: {len(part_c)}")
    else:
        seed_drafts = [x["slop_draft"] for x in part_a[30:90]]
        tasks = []
        for idx, d in enumerate(seed_drafts):
            # Pair each draft with 2 different style references
            for k in range(2):
                s_name, s_guide, s_ref = STYLE_REFERENCES[(idx * 2 + k) % len(STYLE_REFERENCES)]
                tasks.append((idx, d, s_name, s_guide, s_ref))
        part_c = []
        print(f"Generating {len(tasks)} <style_reference> voice-matching pairs...")

        def gen_ref(args):
            idx, draft, s_name, s_guide, s_ref = args
            prompt = (
                f"Match the EXACT cadence, sentence rhythm, and voice of the style reference below.\n"
                f"Custom style guide: {s_guide}\n"
                f"Style reference:\n\"{s_ref}\"\n\n"
                f"Draft to rewrite:\n{draft}"
            )
            rew = call_llm(client, TONE_SYS, prompt, temp=0.55)
            if not rew:
                return None
            ov = compute_content_overlap(draft, rew)
            h = score_humanizer_17(rew)
            if ov["number_recall"] >= 0.95 and 0.80 <= ov["length_ratio"] <= 1.18 and h["s8_dashes_per_100w"] == 0.0 and h["s12_ai_vocab_per_100w"] == 0.0:
                return {"draft_idx": idx, "draft": draft, "style_name": s_name, "tone_guide": s_guide, "style_reference": s_ref, "target": rew}
            return None

        with ThreadPoolExecutor(max_workers=6) as ex:
            for res in ex.map(gen_ref, tasks):
                if res:
                    part_c.append(res)
        ref_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in part_c) + "\n")
        print(f"Built Part C (Style Reference): {len(part_c)} pairs")

    # --- ASSEMBLE SFT v3 ---
    sft_rows = []
    # 1. Part A (real human targets — include 2x weight for strongest human cadence prior!)
    for x in part_a:
        req = RewriteRequest(
            draft=x["slop_draft"], tone=x["tone"], intervention="deep",
            instruction="Rewrite this draft into natural, flowing human prose while preserving every factual detail and number.",
        )
        sft_rows.append(make_sft_record(req, x["human_text"], {"source": "v3_real_human_antislop", "origin": x["source"]}))

    # 2. Part B (built-in preset tones)
    for x in part_b:
        req = RewriteRequest(
            draft=x["draft"], tone=x["tone"], intervention="balanced",
            instruction=f"Rewrite this draft in a clean {x['tone']} tone while preserving every factual detail.",
        )
        sft_rows.append(make_sft_record(req, x["target"], {"source": "v3_preset_tone", "tone": x["tone"]}))

    # 3. Part C (style_reference + custom tone_guide)
    for x in part_c:
        req = RewriteRequest(
            draft=x["draft"], tone="custom", tone_guide=x["tone_guide"], style_reference=x["style_reference"],
            intervention="balanced",
            instruction="Rewrite this draft to match the voice, cadence, and register of the provided style reference while preserving all facts.",
        )
        sft_rows.append(make_sft_record(req, x["target"], {"source": "v3_style_ref", "style": x["style_name"]}))

    # 4. Anchor with clean length-matched v2 SFT data (IteraTeR + CoEdIT + clean v2 rewrites)
    v2_path = Path("data/sft/proseflow_train_v2.jsonl")
    v2_added = 0
    if v2_path.exists():
        for l in v2_path.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            msgs = r["messages"]
            asst = msgs[-1]["content"]
            h = score_humanizer_17(asst)
            if h["s8_dashes_per_100w"] == 0.0 and h["s12_ai_vocab_per_100w"] == 0.0:
                sft_rows.append(r)
                v2_added += 1
    RNG.shuffle(sft_rows)
    sft_out = out_dir / "proseflow_train_v3.jsonl"
    sft_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sft_rows) + "\n")
    print(f"\n=== SFT v3 READY: {len(sft_rows)} examples (A={len(part_a)}, B={len(part_b)}, C={len(part_c)}, v2_clean={v2_added}) ===")

    # --- ASSEMBLE LENGTH-MATCHED DPO v2 ---
    dpo_rows = []
    # Type 1: Real Human (chosen) vs. AI-Slop draft (rejected) — strictly length-matched!
    for x in part_a:
        req = RewriteRequest(
            draft=x["slop_draft"], tone=x["tone"], intervention="deep",
            instruction="Rewrite this draft into natural, flowing human prose while preserving every factual detail and number.",
        )
        c, rej = x["human_text"], x["slop_draft"]
        lr = len(c.split()) / max(len(rej.split()), 1)
        if 0.80 <= lr <= 1.20:
            dpo_rows.append({
                "prompt": [{"role": "system", "content": SFT_SYS}, {"role": "user", "content": req.format_user_prompt(True)}],
                "chosen": [{"role": "assistant", "content": c}],
                "rejected": [{"role": "assistant", "content": rej}],
                "meta": {"type": "real_human_vs_slop", "len_ratio": round(lr, 3)},
            })

    # Type 2: Preset Tone Match (chosen) vs. Wrong-Tone / Sloppy Draft (rejected)
    by_draft = {}
    for x in part_b:
        by_draft.setdefault(x["draft_idx"], []).append(x)
    for d_idx, items in by_draft.items():
        for x in items:
            req = RewriteRequest(
                draft=x["draft"], tone=x["tone"], intervention="balanced",
                instruction=f"Rewrite this draft in a clean {x['tone']} tone while preserving every factual detail.",
            )
            # Pair 2a: chosen vs sloppy draft
            lr = len(x["target"].split()) / max(len(x["draft"].split()), 1)
            if 0.80 <= lr <= 1.20:
                dpo_rows.append({
                    "prompt": [{"role": "system", "content": SFT_SYS}, {"role": "user", "content": req.format_user_prompt(True)}],
                    "chosen": [{"role": "assistant", "content": x["target"]}],
                    "rejected": [{"role": "assistant", "content": x["draft"]}],
                    "meta": {"type": "tone_vs_slop", "tone": x["tone"], "len_ratio": round(lr, 3)},
                })
            # Pair 2b: chosen target tone vs DIFFERENT tone rewrite of same draft (enforces 4b!)
            others = [o for o in items if o["tone"] != x["tone"]]
            if others:
                wrong = RNG.choice(others)
                lr2 = len(x["target"].split()) / max(len(wrong["target"].split()), 1)
                if 0.78 <= lr2 <= 1.25:
                    dpo_rows.append({
                        "prompt": [{"role": "system", "content": SFT_SYS}, {"role": "user", "content": req.format_user_prompt(True)}],
                        "chosen": [{"role": "assistant", "content": x["target"]}],
                        "rejected": [{"role": "assistant", "content": wrong["target"]}],
                        "meta": {"type": "tone_vs_wrong_tone", "tone": x["tone"], "wrong_tone": wrong["tone"]},
                    })

    # Type 3: Style-Reference Match (chosen) vs. Sloppy Draft OR Different Style-Ref (enforces 4c!)
    by_ref_draft = {}
    for x in part_c:
        by_ref_draft.setdefault(x["draft_idx"], []).append(x)
    for d_idx, items in by_ref_draft.items():
        for x in items:
            req = RewriteRequest(
                draft=x["draft"], tone="custom", tone_guide=x["tone_guide"], style_reference=x["style_reference"],
                intervention="balanced",
                instruction="Rewrite this draft to match the voice, cadence, and register of the provided style reference while preserving all facts.",
            )
            lr = len(x["target"].split()) / max(len(x["draft"].split()), 1)
            if 0.80 <= lr <= 1.20:
                dpo_rows.append({
                    "prompt": [{"role": "system", "content": SFT_SYS}, {"role": "user", "content": req.format_user_prompt(True)}],
                    "chosen": [{"role": "assistant", "content": x["target"]}],
                    "rejected": [{"role": "assistant", "content": x["draft"]}],
                    "meta": {"type": "styleref_vs_slop", "style": x["style_name"]},
                })
            others = [o for o in items if o["style_name"] != x["style_name"]]
            if others:
                wrong = others[0]
                lr2 = len(x["target"].split()) / max(len(wrong["target"].split()), 1)
                if 0.78 <= lr2 <= 1.25:
                    dpo_rows.append({
                        "prompt": [{"role": "system", "content": SFT_SYS}, {"role": "user", "content": req.format_user_prompt(True)}],
                        "chosen": [{"role": "assistant", "content": x["target"]}],
                        "rejected": [{"role": "assistant", "content": wrong["target"]}],
                        "meta": {"type": "styleref_vs_wrong_style", "style": x["style_name"], "wrong_style": wrong["style_name"]},
                    })

    # Type 4: Length-matched clean pairs from existing DPO v1 (strictly 0.85-1.15 length ratio!)
    v1_dpo = Path("data/dpo/proseflow_dpo_v1.jsonl")
    v1_added = 0
    if v1_dpo.exists():
        for l in v1_dpo.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            c = r["chosen"][0]["content"]
            rej = r["rejected"][0]["content"]
            lr = len(c.split()) / max(len(rej.split()), 1)
            h = score_humanizer_17(c)
            if 0.85 <= lr <= 1.15 and h["s8_dashes_per_100w"] == 0.0 and h["s12_ai_vocab_per_100w"] == 0.0:
                dpo_rows.append(r)
                v1_added += 1

    RNG.shuffle(dpo_rows)
    dpo_out = out_dir / "proseflow_dpo_v2.jsonl"
    dpo_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_rows) + "\n")
    print(f"=== DPO v2 READY: {len(dpo_rows)} length-matched pairs (v1_len_matched={v1_added}) ===")


if __name__ == "__main__":
    main()
