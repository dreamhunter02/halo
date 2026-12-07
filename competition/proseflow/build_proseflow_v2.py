#!/usr/bin/env python3
"""Build ProseFlow-Train v2: fixes v1 verbatim-copy bias by adding:
1. ~450 Corrupt-and-Reconstruct Anti-Slop -> Clean Prose pairs (via cheap gpt-6-luna corruption)
2. ~120 Explicit Multi-Tone & <style_reference> Voice-Match pairs (via Gemini 4 Hydrogen)
3. Filtered high-transformation Gemini 4 pairs (vocab_f1 < 0.90)
4. Only 100 light-touch IteraTeR_human_doc pairs (tagged intervention=light) + 150 non-trivial CoEdIT pairs
Strictly zero-overlap with data/benchmarks/poc_eval.jsonl.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from pathlib import Path
from datasets import load_dataset
from openai import AsyncOpenAI

from rewriter_ai.metrics import compute_content_overlap, compute_prosody_and_slop
from rewriter_ai.schema import BUILTIN_TONES, RewriteRequest, load_system_prompt

DOMAIN_TO_TONE = {"arxiv": "scientific", "news": "editorial", "wikipedia": "technical_docs"}

CORRUPT_SYSTEM = """You are a synthetic data generator. Rewrite the user's clean human prose into stiff, cliché-ridden "AI slop" while preserving EVERY single fact, name, and number accurately.
Include several of these AI writing flaws:
- Choppy, uniform 3-to-6-word staccato sentences ("It works. It scales. It delivers.")
- Contrastive negations ("It is not just X; it is Y", "more than just X—it is Y")
- Cliché filler ("in today's rapidly evolving landscape", "it is crucial to note", "delve into", "testament to", "pivotal", "seamless", "foster", "underscore", "tapestry", "leveraging")
- Excessive commas and em-dashes.
Output ONLY the corrupted AI-slop version, nothing else."""

STYLE_REFS = [
    ("crisp_essayist", "Good tools disappear into the work. You notice a bad editor every three minutes; a good one lets you finish a chapter before you look at the clock. The difference is rarely features—it is restraint."),
    ("clear_engineer", "Retries solve transient network drops, not overloaded databases. When a service slows down under load, blind retries multiply traffic and turn a brief blip into a full outage. Add jittered exponential backoff and a strict retry budget."),
    ("warm_colleague", "We ran into a small snag with the billing export this morning, so the CSV will land around 3 PM instead of noon. Nothing is lost and no action is needed on your end—I'll ping the channel as soon as the updated file is ready."),
    ("science_journal", "Across 14 field stations, soil moisture declined by 11% during the second drought cycle, whereas canopy transpiration remained stable until late July. These observations suggest deep-root buffering delays—but does not prevent—late-season water stress."),
]


def load_env(path: Path) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def norm_text(s: str) -> str:
    return " ".join(s.lower().split())


async def call_llm(client: AsyncOpenAI, sem: asyncio.Semaphore, model: str, sys_p: str, user_p: str, extra: dict | None = None) -> str | None:
    async with sem:
        for attempt in range(4):
            try:
                kwargs = dict(
                    model=model,
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    temperature=0.7,
                    max_tokens=1500,
                )
                if extra:
                    kwargs["extra_body"] = extra
                r = await client.chat.completions.create(**kwargs)
                return (r.choices[0].message.content or "").strip()
            except Exception:
                await asyncio.sleep(2 * (2 ** attempt))
    return None


async def build_v2() -> None:
    load_env(Path.home() / ".env.halo")
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    sft_sys = load_system_prompt("sft")
    skill_sys = load_system_prompt("skill")
    rng = random.Random(101)

    eval_drafts = {
        norm_text(json.loads(l)["draft"])
        for l in Path("data/benchmarks/poc_eval.jsonl").read_text().splitlines()
        if l.strip()
    }

    records: list[dict] = []
    seen_user: set[str] = set()

    def add_pair(user_content: str, assistant_content: str, source: str, allow_high_overlap: bool = False) -> bool:
        if not assistant_content or len(assistant_content.split()) < 6:
            return False
        draft = user_content.split("<draft>", 1)[1].split("</draft>", 1)[0].strip() if "<draft>" in user_content else user_content
        if norm_text(draft) in eval_drafts or norm_text(user_content) in seen_user:
            return False
        if norm_text(draft) == norm_text(assistant_content):
            return False
        ov = compute_content_overlap(draft, assistant_content)
        if ov["number_recall"] < 0.99:
            return False
        if not allow_high_overlap and ov["vocab_f1"] > 0.90:
            return False
        seen_user.add(norm_text(user_content))
        records.append({
            "messages": [
                {"role": "system", "content": sft_sys},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content.strip()},
            ],
            "source": source,
        })
        return True

    # 1. Keep high-transformation Gemini 4 pairs from v1 parts
    g4_clean_paragraphs: list[tuple[str, str]] = []
    g4_kept = 0
    for p in [Path("data/sft/proseflow_train_v1.jsonl"), Path("data/sft/proseflow_train_part2.jsonl")]:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            u = next(m["content"] for m in obj["messages"] if m["role"] == "user")
            a = next(m["content"] for m in obj["messages"] if m["role"] == "assistant")
            tone = "editorial"
            if "<tone>" in u and "</tone>" in u:
                tone = u.split("<tone>", 1)[1].split("</tone>", 1)[0].strip()
            if len(a.split()) >= 25 and compute_prosody_and_slop(a)["slop_hits"] == 0:
                g4_clean_paragraphs.append((tone, a))
            if add_pair(u, a, "gemini4_rewrite"):
                g4_kept += 1

    # Also collect clean human gold paragraphs from IteraTeR_human_doc train for corruption
    iter_train = load_dataset("wanyu/IteraTeR_human_doc", split="train")
    human_clean: list[tuple[str, str]] = []
    for row in iter_train:
        tgt = row["after_revision"].strip()
        if 35 <= len(tgt.split()) <= 200 and compute_prosody_and_slop(tgt)["slop_hits"] == 0:
            tone = DOMAIN_TO_TONE.get(row.get("domain", ""), "editorial")
            human_clean.append((tone, tgt))

    # 2. Corrupt-and-Reconstruct Anti-Slop pairs (450 pairs using ultra-cheap gpt-6-luna!)
    pool_to_corrupt = g4_clean_paragraphs[:250] + human_clean[:250]
    rng.shuffle(pool_to_corrupt)
    pool_to_corrupt = pool_to_corrupt[:450]
    sem_fast = asyncio.Semaphore(25)
    t0 = time.time()
    corrupted = await asyncio.gather(*[
        call_llm(client, sem_fast, "openai/gpt-6-luna", CORRUPT_SYSTEM, clean_txt)
        for _, clean_txt in pool_to_corrupt
    ])
    antislop_kept = 0
    for (tone, clean_txt), sloppy in zip(pool_to_corrupt, corrupted):
        if not sloppy or compute_prosody_and_slop(sloppy)["slop_hits"] < 1:
            continue
        req = RewriteRequest(
            draft=sloppy,
            tone=tone,
            intervention="balanced",
            instruction="Remove AI clichés and choppy staccato phrasing; rewrite with smooth, natural human flow.",
        )
        if add_pair(req.format_user_prompt(include_tone_guide=True), clean_txt, "corrupt_reconstruct_antislop"):
            antislop_kept += 1
    print(f"Corrupt-and-reconstruct done in {time.time()-t0:.1f}s: kept {antislop_kept}/{len(pool_to_corrupt)}")

    # 3. Generate 120 explicit Multi-Tone & <style_reference> Voice-Match pairs via Gemini 4 Hydrogen
    tone_keys = list(BUILTIN_TONES.keys())
    seed_drafts = [txt for _, txt in human_clean[250:320]]
    rng.shuffle(seed_drafts)
    mt_reqs: list[RewriteRequest] = []
    for i, d in enumerate(seed_drafts[:20]):
        # 4 different built-in tones per draft = 80 pairs
        for t in rng.sample(tone_keys, 4):
            mt_reqs.append(RewriteRequest(draft=d, tone=t, intervention="balanced"))
    for i, d in enumerate(seed_drafts[20:60]):
        # 40 <style_reference> voice-match pairs
        s_name, s_ref = STYLE_REFS[i % len(STYLE_REFS)]
        mt_reqs.append(RewriteRequest(
            draft=d,
            tone=f"match_{s_name}",
            tone_guide="Match the sentence cadence, rhythm, and voice of the provided style reference.",
            style_reference=s_ref,
            intervention="balanced",
        ))
    sem_g4 = asyncio.Semaphore(8)
    t1 = time.time()
    mt_outs = await asyncio.gather(*[
        call_llm(
            client, sem_g4, "google/gemini-4-hydrogen", skill_sys,
            req.format_user_prompt(include_tone_guide=True),
            extra={"reasoning": {"effort": "minimal"}},
        )
        for req in mt_reqs
    ])
    mt_kept = 0
    for req, out in zip(mt_reqs, mt_outs):
        if out and compute_prosody_and_slop(out)["slop_hits"] == 0:
            if add_pair(req.format_user_prompt(include_tone_guide=True), out, "gemini4_multitone_styleref"):
                mt_kept += 1
    print(f"Multi-tone + style_ref done in {time.time()-t1:.1f}s: kept {mt_kept}/{len(mt_reqs)}")

    # 4. Only 90 light-touch IteraTeR_human_doc pairs (explicitly intervention=light)
    iter_kept = 0
    for row in iter_train:
        if iter_kept >= 90:
            break
        tone = DOMAIN_TO_TONE.get(row.get("domain", ""), "editorial")
        req = RewriteRequest(
            draft=row["before_revision"].strip(),
            tone=tone,
            intervention="light",
            instruction="Revise this paragraph for clarity, fluency, and coherence while preserving all technical details.",
        )
        tgt = row["after_revision"].strip()
        if compute_prosody_and_slop(tgt)["slop_hits"] == 0:
            if add_pair(req.format_user_prompt(include_tone_guide=True), tgt, "iterater_light", allow_high_overlap=True):
                iter_kept += 1

    # 5. 150 non-trivial CoEdIT human edits
    coedit_train = load_dataset("grammarly/coedit", split="train")
    by_task: dict[str, list[dict]] = {}
    for row in coedit_train:
        by_task.setdefault(row["task"], []).append(row)
    coedit_kept = 0
    for task in ["coherence", "paraphrase", "clarity", "neutralize", "simplification"]:
        pool = by_task.get(task, [])
        rng.shuffle(pool)
        cnt = 0
        for row in pool:
            if cnt >= 30:
                break
            src = row["src"]
            instr, draft = src.split(":", 1) if ":" in src else ("Improve this text", src)
            tgt = row["tgt"].strip()
            if len(draft.split()) < 10 or compute_prosody_and_slop(tgt)["slop_hits"] > 0:
                continue
            req = RewriteRequest(
                draft=draft.strip(),
                tone="editorial" if task in {"coherence", "paraphrase"} else "technical_docs",
                intervention="balanced",
                instruction=instr.strip(),
            )
            if add_pair(req.format_user_prompt(include_tone_guide=True), tgt, f"coedit_{task}"):
                cnt += 1
                coedit_kept += 1

    rng.shuffle(records)
    out_path = Path("data/sft/proseflow_train_v2.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"FINAL ProseFlow-Train v2: {len(records)} examples -> {out_path}")
    print(f"  breakdown: gemini4={g4_kept}, antislop={antislop_kept}, multitone/styleref={mt_kept}, iterater_light={iter_kept}, coedit={coedit_kept}")


if __name__ == "__main__":
    asyncio.run(build_v2())
