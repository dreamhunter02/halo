# Submission — ProseFlow Muse-Glimmer-30B (`ft-meta`)

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@dreamhunter02`
- Branch of the public fork that holds the final code: `ft-meta`

## What changed and why

When prompted with a writing skill, base `meta-models/Muse-Glimmer-30B` suffers from multi-turn reasoning/chatter leakage (`length_ratio` 3.6x–4.5x), hurting editing precision (`CoEdIT` SARI `19.98`). We post-trained `meta-models/Muse-Glimmer-30B` with Halo single-GPU BF16 LoRA SFT (`examples/sft/muse_glimmer/muse-glimmer-30b-proseflow-lora.yaml`, `r=32`, `alpha=64` on language-model attention + MLP projections) on `saivineethks/proseflow-train-v2` (950 zero-overlap multi-tone, anti-slop, and `<style_reference>` examples distilled via OpenRouter Gemini 4 Hydrogen/Neon + corrupt-and-reconstruct). Training finished in 6m 04s on a single Modal B200 (`eval_loss=0.5565`, `eval_mean_token_accuracy=83.87%`), producing crisp direct prose (`length_ratio=0.95–1.03`), `+29.34` `CoEdIT` SARI, `0.00` em-dashes across tone tracks, and `100%` number recall.

## Result

Headline metric: **ProseFlow Composite Score (0–100)** on `saivineethks/proseflow-bench-v1` (127 held-out items, BF16, `temperature=0.3`, `top_p=0.9`, `max_new_tokens=384`, `batch_size=16`, 1× Modal B200): **48.32 (Skill Baseline) → 69.42 (Halo LoRA SFT, +21.10)**. Cross-family blind pairwise judge (`openai/gpt-5.4-mini`): **80.0% win-rate (72 wins vs. 18 losses, 1 tie)** over Skill Baseline (including `6–0` on `tone_extensibility` and `33–6` on `iterater_doc`).

- `ProseFlow Composite Score (0-100)`: `48.32` → **`69.42`** (`+21.10`)
- `CoEdIT SARI (N=40)`: `19.98` → **`49.32`** (`+29.34`)
- `IteraTeR_human_doc SARI (N=51)`: `32.43` → **`34.16`** (`+1.73`)
- `Anti-Slop Slop/100w (N=12)`: `2.514` → **`1.783`**
- `Tone Built-in / Extensibility Em-dashes/100w`: `0.09` → **`0.00`**

## How to reproduce

```bash
python competition/proseflow/eval_proseflow.py --model meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --adapter saivineethks/muse-glimmer-30b-proseflow-lora --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja --mode sft --batch-size 16 --seeds 42,43,44
```

Requires 1× B200 (180 GB VRAM) or 80 GB+ GPU; runs all 3 seeds in ~8 minutes.

## What it builds on

- `wanyu/IteraTeR_human_doc`
- `grammarly/coedit`

## Limits

Evaluated on English prose paragraphs up to 2,048 tokens on 1× B200.

## Acknowledgment

- Rules read and accepted by: @dreamhunter02, 2026-12-06
