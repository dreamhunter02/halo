# Submission — ProseFlow Gemma-4 E4B (`ft-gemma`)

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@dreamhunter02`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

Prompting ("Skill Baselines") fights a model's post-training distribution: on `google/gemma-4-E4B-it`, an explicit anti-slop writing skill cuts overt clichés but craters number recall on heavy AI-slop drafts (`88.9% → 65.3%`), spikes comma density across all tracks, and lowers `CoEdIT` SARI (`41.91 → 38.48`). We post-trained `google/gemma-4-E4B-it` with Halo in two stages on a single Modal B200 GPU: Stage 1 BF16 LoRA SFT (`examples/sft/gemma4/gemma4-e4b-proseflow-lora.yaml`) on `saivineethks/proseflow-train-v2` (950 zero-overlap multi-tone, anti-slop, and `<style_reference>` examples distilled via OpenRouter Gemini 4 Hydrogen/Neon + corrupt-and-reconstruct), followed by Stage 2 Gentle DPO LoRA (`examples/preference/gemma4/gemma4-e4b-proseflow-dpo-gentle.yaml`) on `saivineethks/proseflow-dpo-v1` (860 `chosen=clean rewrite` vs `rejected=verbatim sloppy draft` pairs). This eliminates the verbatim-copy prior while teaching smooth flow, strict factual/numerical preservation, and extensible tone customization (`scientific`, `business_casual`, `editorial`, `technical_docs`, `executive_brief`, `conversational`, plus unseen `<tone_guide>` and `<style_reference>` voice matching).

## Result

Headline metric: **ProseFlow Composite Score (0–100)** on `saivineethks/proseflow-bench-v1` (127 held-out items, BF16, `temperature=0.3`, `top_p=0.9`, `max_new_tokens=384`, `seed=42`, 1× B200 / GB10): **62.06 (Skill Baseline) → 68.17 (Halo SFT + Gentle DPO, +6.11)**. Cross-family blind pairwise judge (`openai/gpt-5.4-mini`): **82.3% win-rate (79 wins vs. 17 losses, 1 tie)** over Skill Baseline.

- `ProseFlow Composite Score (0-100)`: `62.06` → **`68.17`** (`+6.11`)
- `IteraTeR_human_doc SARI (N=51)`: `29.78` → **`41.39`** (`+11.61`)
- `CoEdIT SARI (N=40)`: `38.48` → **`39.71`** (`+1.23`)
- `Anti-Slop Number Recall (N=12)`: `65.3%` → **`93.1%`** (`+27.8 pts`)
- `Tone Built-in Number Recall (N=18)`: `88.9%` → **`100.0%`** (`+11.1 pts`)
- `Tone Extensibility Em-dashes/100w (N=6)`: `0.46` → **`0.00`**

## How to reproduce

```bash
python competition/proseflow/eval_proseflow.py --model saivineethks/gemma4-e4b-proseflow-sft-dpo --mode sft --seeds 42,43,44
```

Requires 1× B200 (or any 24 GB+ BF16 GPU); runs all 3 seeds in ~12 minutes.

## What it builds on

- `wanyu/IteraTeR_human_doc` (held-out `test` split for eval; `train` split for light-touch editing examples)
- `grammarly/coedit` (held-out `validation` split for eval; disjoint `train` slice for SFT)

## Limits

Evaluated on English paragraphs up to 2,048 tokens. Higher-LR DPO (`lr=5e-5`, 2 epochs) reaches `0.000` slop/100w on `antislop_prosody` but over-shortens light `IteraTeR` edits (`length_ratio=0.70`), so we selected the gentle DPO checkpoint (`beta=0.2`, `lr=1e-5`, 1 epoch) for the strongest overall balance of SARI, fidelity, and flow.

## Acknowledgment

- Rules read and accepted by: @dreamhunter02, 2026-12-06
