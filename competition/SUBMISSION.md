# Submission — ProseFlow Inkling-2-Mini (`ft-inkling`)

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@dreamhunter02`
- Branch of the public fork that holds the final code: `ft-inkling`

## What changed and why

Out of the box, prompting `thinkingmachines/Inkling-2-Mini` with a detailed writing skill produces severe verbosity bloat (`length_ratio` 4.2x–23.0x) and heavy em-dash overuse (`0.95–1.71` per 100 words), dragging down editing accuracy (`CoEdIT` SARI `19.51`). We post-trained `thinkingmachines/Inkling-2-Mini` with Halo single-GPU LoRA SFT (`examples/sft/inkling2/inkling2-mini-proseflow-lora.yaml`, `r=32`, `alpha=64` on text-tower attention projections with frozen NVFP4/MXFP8 experts) on `saivineethks/proseflow-train-v2` (950 zero-overlap multi-tone, anti-slop, and `<style_reference>` examples generated via OpenRouter Gemini 4 Hydrogen/Neon + corrupt-and-reconstruct). Training completed in 5m 26s on a single Modal B200 (`eval_loss=0.6447`, `eval_mean_token_accuracy=82.44%`), curing verbosity bloat (`length_ratio=0.99`), cutting em-dashes to `0.00–0.11`, and lifting both `IteraTeR` and `CoEdIT` SARI substantially.

## Result

Headline metric: **ProseFlow Composite Score (0–100)** on `saivineethks/proseflow-bench-v1` (127 held-out items, BF16, `temperature=0.3`, `top_p=0.9`, `max_new_tokens=384`, `batch_size=8`, 1× Modal B200): **44.08 (Skill Baseline) → 65.21 (Halo LoRA SFT, +21.13)**. Cross-family blind pairwise judge (`openai/gpt-5.4-mini`): **95.9% win-rate (94 wins vs. 4 losses)** over Skill Baseline.

- `ProseFlow Composite Score (0-100)`: `44.08` → **`65.21`** (`+21.13`)
- `IteraTeR_human_doc SARI (N=51)`: `32.98` → **`39.94`** (`+6.96`)
- `CoEdIT SARI (N=40)`: `19.51` → **`32.34`** (`+12.83`)
- `IteraTeR Em-dashes/100w (N=51)`: `1.14` → **`0.11`**
- `Tone Built-in Em-dashes/100w (N=18)`: `0.95` → **`0.00`**
- `CoEdIT Length Ratio (ideal=1.0)`: `23.0` → **`0.99`**

## How to reproduce

```bash
python competition/proseflow/eval_proseflow.py --model thinkingmachines/Inkling-2-Mini --adapter saivineethks/inkling2-mini-proseflow-lora --mode sft --batch-size 8 --seeds 42,43,44
```

Requires 1× B200 (180 GB VRAM) or 96 GB+ GPU; runs all 3 seeds in ~25 minutes.

## What it builds on

- `wanyu/IteraTeR_human_doc`
- `grammarly/coedit`

## Limits

Evaluated on English prose paragraphs; SFT alone remains somewhat conservative on already-clean `tone_builtin` drafts.

## Acknowledgment

- Rules read and accepted by: @dreamhunter02, 2026-12-06
