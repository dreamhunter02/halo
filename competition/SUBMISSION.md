# ProseFlow v5 (`ft-gemma`) — Halo Competition Submission

**ProseFlow v5** is a post-trained `google/gemma-4-E4B-it` prose editor built with **White Circle Halo** (BF16 LoRA SFT + Contrastive Length-Matched DPO on a single Modal B200). It removes AI-slop cadences while preserving facts and numbers, using **27.8× fewer prompt tokens** than the 504-line `blader/humanizer` v4.0 skill prompt.

## Quick Links

| Resource | Link / Reference |
| :--- | :--- |
| **Model Checkpoint** | [`saivineethks/gemma4-e4b-proseflow-sft-dpo`](https://huggingface.co/saivineethks/gemma4-e4b-proseflow-sft-dpo) (pinned BF16 merged rev `f054516a3eab8c67132c1f942887b8b2ef5e11a9`) |
| **Interactive Writeup & Demo** | [ProseFlow Halo Writeup Space](https://huggingface.co/spaces/saivineethks/proseflow-halo-writeup) |
| **SFT Dataset (v5)** | [`saivineethks/proseflow-train-v2`](https://huggingface.co/datasets/saivineethks/proseflow-train-v2) → `proseflow_train_v5.jsonl` (922 rows, SHA-256 `7b12f495...`) |
| **DPO Dataset (v4)** | [`saivineethks/proseflow-dpo-v1`](https://huggingface.co/datasets/saivineethks/proseflow-dpo-v1) → `proseflow_dpo_v4.jsonl` (975 pairs, SHA-256 `c2b6f820...`) |
| **Benchmark Dataset** | [`saivineethks/proseflow-bench-v1`](https://huggingface.co/datasets/saivineethks/proseflow-bench-v1) (127 items) + 100 held-out `RAID` & `Ghostbuster` AI-slop passages |

---

## 1. TL;DR

- **Beats Prompted Skills on Edit Quality:** `+8.08` ProseFlow Composite points over `Gemma-4 E4B + ProseFlow Skill` (`70.14` vs. `62.06`, 95% bootstrap CI `[+4.54, +11.68]`), with `+13.86` `IteraTeR` SARI and `+6.39` `CoEdIT` SARI.
- **Cleaner & Far More Factual Than `blader/humanizer` v4.0:** On 100 real `RAID` + `Ghostbuster` AI passages, v5 cuts prompt tokens by **27.8×** (`288` vs. `7,992`), reduces AI vocabulary **6×** (`0.05` vs. `0.29`/100w), lowers `Humanizer-17` tells (`1.15` vs. `1.46`), and preserves **97.8% vs. 40.6%** of numbers on drafts containing digits.
- **Honest Trade-Off:** v5 is a **high-fidelity surgical editor**, not an aggressive paraphraser. In a pure 3-way Claude Sonnet 5.5 blind readability test (no task prompt), Raw Input won `0/50`, while `blader/humanizer` led v5 `27–11` (`2` errors) on `RAID`/`Ghostbuster` by rewriting more aggressively at the cost of dropping numbers and facts.

---

## 2. Headline Results (Saved Run, Seed 42)

### 2a. `ProseFlow-Bench v1` (127 Held-Out Items)

| Metric | Skill Baseline (`Gemma-4 E4B`) | ProseFlow v5 | Delta |
| :--- | :---: | :---: | :---: |
| **ProseFlow Composite (0–100)** | 62.06 | **70.14** | **+8.08** |
| **`IteraTeR_human_doc` SARI (`N=51`)** | 29.78 | **43.64** | **+13.86** |
| **`CoEdIT` SARI (`N=40`)** | 38.48 | **44.87** | **+6.39** |
| **Tone Built-in Em-Dashes / 100w (`N=18`)** | 0.30 | **0.00** | **−0.30** |

### 2b. Real-World Public AI-Slop (`RAID` + `Ghostbuster`, `N=100`)

| Metric | `Gemma-4 + blader/humanizer` v4.0 | ProseFlow v5 | Takeaway |
| :--- | :---: | :---: | :--- |
| **Avg Prompt Tokens** | 7,992 | **288** | **27.8× cheaper context** |
| **Humanizer-17 Core / 100w** *(lower better)* | 1.46 | **1.15** | Fewer AI-slop tells |
| **`§12` AI Vocab / 100w** *(lower better)* | 0.29 | **0.05** | **6× cleaner vocabulary** |
| **Number Recall (`N=30` numeric drafts)** | 40.6% | **97.8%** | Overall `N=100`: **99.3% vs. 82.2%** |
| **Meaning Kept (BGE Cosine Sim)** | 97.7% | **99.1%** | 512-token input cap (`bge-small-en-v1.5`) |
| **Claude Sonnet 5.5 Blind Reader (`N=40`)** | **27** | 11 *(2 errors, 0 raw)* | `humanizer` paraphrases more boldly; v5 preserves facts |

---

## 3. What Worked (Ablation Summary `v1 → v5`)

1. **SFT + Contrastive Length-Matched DPO:** Stage 1 SFT (`922` examples: 78% modern non-fiction rewrites + 200 light-touch `IteraTeR`/`CoEdIT` edits tagged `<intervention>light</intervention>`) established clean editing discipline; Stage 2 Length-Matched DPO (`975` pairs) eliminated verbosity collapse and em-dash leakage without sacrificing factual recall.
2. **What Didn't Work (`v4` negative result):** Mixing 19th-century Project Gutenberg prose (`N8Programs/unslop-good`) lowered an open-source AI detector (`99.2% → 77.3%`) but introduced archaic Victorian cadence and dropped Bench-127 to `68.41` (`v3` scored `70.35`, `v5` reached `70.14` with the cleanest public-corpus metrics).

---

## 4. How to Reproduce

```bash
# 1. Stage SFT v5 and DPO v4 datasets (from HF datasets above) onto Modal Volume
modal volume put halo-runs proseflow_train_v5.jsonl /data/proseflow_train_v5.jsonl
modal volume put halo-runs proseflow_dpo_v4.jsonl /data/proseflow_dpo_v4.jsonl

# 2. Run Halo Stage 1 SFT v5 -> BF16 Merge -> Stage 2 DPO v4 -> BF16 Merge on 1x Modal B200
#    Image: public.ecr.aws/whitecircle/halo:blackwell-1.3.0 (whitehalo==1.3.0)
modal run competition/proseflow/train_gemma_v5_pipeline.py

# 3. Evaluate on ProseFlow-Bench v1 and compute Humanizer-17 metrics
python competition/proseflow/eval_proseflow.py \
  --model saivineethks/gemma4-e4b-proseflow-sft-dpo --mode sft --seeds 42
python competition/proseflow/add_humanizer_metrics.py
```

**Exact Halo Recipes & Hashes:**
- Stage 1 SFT: `examples/sft/gemma4/gemma4-e4b-proseflow-v5-sft.yaml` (`proseflow_train_v5.jsonl`, SHA-256 `7b12f4957fbe213674fcda747712d14266a6dfac10ec6875a3839927f883ca9f`)
- Stage 2 DPO: `examples/preference/gemma4/gemma4-e4b-proseflow-v5-dpo.yaml` (`proseflow_dpo_v4.jsonl`, SHA-256 `c2b6f820db15b95216234588c66f96aee91770e90725a32822e36e4efe5e3a4c`)

---

## 5. Limitations & Audit Disclosures

- **Single-seed v5 run:** Reported v5 numbers use `seed=42` (`repeats: 1`).
- **Near-duplicate sensitivity:** 1 of 51 `IteraTeR` test items (`iterater_doc_009`, arXiv `2005.03954`) had 93% word 5-gram overlap with an `iterater_light` v5 training example; removing it gives **70.18 vs. 62.12** (main conclusion unchanged).
- **Tone copy-rate:** v5 copied `7/18` preset-tone and `3/6` tone-extensibility drafts verbatim; stronger tone adherence on short prompts remains future work.
- **Cross-track judge denominators:** Historical `ft-inkling` (`94–4`, 98 valid / 127 attempted, 29 API errors) and `ft-meta` (`72–18`, 90 valid / 127 attempted, 37 API errors) exclude OpenRouter rate-limit errors.
