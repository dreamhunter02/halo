# ProseFlow v5 (`ft-gemma`) — Halo Competition Submission

- **Model:** [`saivineethks/gemma4-e4b-proseflow-sft-dpo`](https://huggingface.co/saivineethks/gemma4-e4b-proseflow-sft-dpo) (pinned BF16 merged revision `f054516a3eab8c67132c1f942887b8b2ef5e11a9`)
- **Interactive Writeup & Live Custom-Text Demo:** https://huggingface.co/spaces/saivineethks/proseflow-halo-writeup
- **Datasets (Public on HF):**
  - SFT v5 (`proseflow_train_v5.jsonl`, 922 rows, SHA-256 `7b12f4957fbe213674fcda747712d14266a6dfac10ec6875a3839927f883ca9f`) in [`saivineethks/proseflow-train-v2`](https://huggingface.co/datasets/saivineethks/proseflow-train-v2)
  - DPO v4 (`proseflow_dpo_v4.jsonl`, 975 pairs, SHA-256 `c2b6f820db15b95216234588c66f96aee91770e90725a32822e36e4efe5e3a4c`) in [`saivineethks/proseflow-dpo-v1`](https://huggingface.co/datasets/saivineethks/proseflow-dpo-v1)
  - Held-out Benchmark: [`saivineethks/proseflow-bench-v1`](https://huggingface.co/datasets/saivineethks/proseflow-bench-v1) (127 items) + 100 held-out `RAID` & `Ghostbuster` AI-slop passages.

## 1. Saved-Run Results (Seed 42)
| Benchmark / Metric | Baseline | ProseFlow v5 | Notes |
| :--- | :---: | :---: | :--- |
| **Bench-127 Composite (0–100)** | 62.06 *(ProseFlow Skill)* | **70.14** *(+8.08)* | 95% stratified bootstrap CI `[+4.54, +11.68]`; dropping near-dup `iterater_doc_009` gives **70.18 vs. 62.12** |
| **`IteraTeR_human_doc` SARI (`N=51`)** | 29.78 | **43.64** | +13.86 over Skill baseline |
| **`CoEdIT` SARI (`N=40`)** | 38.48 | **44.87** | +6.39 over Skill baseline |
| **RAID+Ghostbuster Humanizer-17 Core/100w (`N=100`)** | 1.46 *(`blader/humanizer` v4.0)* | **1.15** | Lower is better; 27.8× fewer prompt tokens (288 vs. 7,992) |
| **RAID+Ghostbuster `§12` AI Vocab/100w (`N=100`)** | 0.29 *(`blader/humanizer` v4.0)* | **0.05** | 6× lower AI buzzword rate |
| **RAID+Ghostbuster Number Recall (`N=30` numeric drafts)** | 40.6% *(`blader/humanizer` v4.0)* | **97.8%** | Overall `N=100` (incl. 70 non-numeric): **99.3% vs. 82.2%** |
| **RAID+Ghostbuster Mean BGE Cosine Sim (`N=100`)** | 97.7% | **99.1%** | 512-token input cap (`BAAI/bge-small-en-v1.5`) |
| **Claude Sonnet 5.5 3-Way Blind Reader (`N=40` RAID+GB)** | **27** *(`blader/humanizer`)* | 11 *(2 errors, 0 raw wins)* | Honest trade-off: `blader/humanizer` leads aggressive paraphrases while v5 leads factual/numeric fidelity, SARI, and 27.8× lower token cost |

## 2. Exact Training & Reproduction Pipeline
1. Stage `proseflow_train_v5.jsonl` and `proseflow_dpo_v4.jsonl` (downloaded from HF datasets above) onto Modal Volume `halo-runs` under `/data/`.
2. Run Halo Stage 1 SFT v5 (`examples/sft/gemma4/gemma4-e4b-proseflow-v5-sft.yaml`) → BF16 Merge → Stage 2 Contrastive Length-Matched DPO v4 (`examples/preference/gemma4/gemma4-e4b-proseflow-v5-dpo.yaml`) → BF16 Merge via `competition/proseflow/train_gemma_v5_pipeline.py` on 1× Modal B200 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, `whitehalo==1.3.0`).
3. Evaluate Bench-127 via `python competition/proseflow/eval_proseflow.py --model saivineethks/gemma4-e4b-proseflow-sft-dpo --mode sft --seeds 42`, and rescore `Humanizer-17` via `competition/proseflow/add_humanizer_metrics.py`.

## 3. Honest Limitations & Audit Disclosures
- **Single-seed v5 run:** Saved v5 numbers reflect `seed=42` (`v3` scored `70.35`, `v4` scored `68.41`).
- **Near-duplicate check:** 1 of 51 `IteraTeR` test items (`iterater_doc_009`, arXiv `2005.03954`) had 93% word 5-gram overlap with an `iterater_light` v5 training example; removing it yields **70.18 vs. 62.12**.
- **Tone copy-rate:** v5 copied `7/18` preset-tone and `3/6` tone-extensibility drafts verbatim; stronger tone-adherence evaluation and reduced copy-bias on short tone prompts remain future work.
- **Cross-track judge denominators:** Historical `ft-inkling` (`94–4`, 98 valid / 127 attempted, 29 API errors) and `ft-meta` (`72–18`, 90 valid / 127 attempted, 37 API errors) exclude OpenRouter rate-limit errors.
