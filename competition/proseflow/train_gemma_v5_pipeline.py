"""End-to-end Halo v5 pipeline on Modal B200: Stage 1 SFT v5 -> Merge -> Stage 2 Contrastive DPO v4 -> Merge."""
from pathlib import Path
import modal

app = modal.App("halo-ft-gemma-v5-pipeline")
HERE = Path(__file__).resolve().parent

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_file(str(HERE / "gemma4-e4b-proseflow-v5-sft.yaml"), remote_path="/workspace/examples/sft/gemma4/gemma4-e4b-proseflow-v5-sft.yaml")
    .add_local_file(str(HERE / "gemma4-e4b-proseflow-v5-dpo.yaml"), remote_path="/workspace/examples/preference/gemma4/gemma4-e4b-proseflow-v5-dpo.yaml")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _latest_ckpt(root: Path) -> Path:
    ckpts = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints in {root}")
    return ckpts[-1]


def _merge_lora(base_path: str, adapter_dir: Path, out_dir: Path) -> None:
    import gc, shutil, torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base_path)
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    for fname in ("processor_config.json", "chat_template.jinja"):
        src = adapter_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    del merged, base
    gc.collect()
    torch.cuda.empty_cache()


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def run_v5_pipeline() -> int:
    import os, subprocess
    import whitehalo as wh

    os.chdir("/workspace")

    print("=== STAGE 1: Halo SFT v5 ===")
    rc1 = wh.sft(wh.example("examples/sft/gemma4/gemma4-e4b-proseflow-v5-sft.yaml")).returncode
    volume.commit()
    if rc1 != 0:
        return rc1

    sft_ckpt = _latest_ckpt(Path("/mnt/halo/checkpoints/gemma4-e4b-proseflow-v5-sft"))
    sft_merged = Path("/mnt/halo/merged/gemma4-e4b-proseflow-v5-sft")
    print(f"Merging Stage 1 SFT ({sft_ckpt}) -> {sft_merged}")
    _merge_lora("google/gemma-4-E4B-it", sft_ckpt, sft_merged)
    volume.commit()

    print("=== STAGE 2: Halo Contrastive Length-Matched DPO v4 ===")
    rc2 = subprocess.run(["python", "scripts/training/preference/dpo.py", "examples/preference/gemma4/gemma4-e4b-proseflow-v5-dpo.yaml"]).returncode
    volume.commit()
    if rc2 != 0:
        return rc2

    dpo_ckpt = _latest_ckpt(Path("/mnt/halo/checkpoints/gemma4-e4b-proseflow-v5-dpo"))
    final_merged = Path("/mnt/halo/merged/gemma4-e4b-proseflow-v5-final")
    print(f"Merging Stage 2 DPO ({dpo_ckpt}) -> {final_merged}")
    _merge_lora(str(sft_merged), dpo_ckpt, final_merged)
    volume.commit()
    print(f"=== COMPLETE: Final ProseFlow v5 model ready at {final_merged} ===")
    return 0


@app.local_entrypoint()
def main() -> None:
    rc = run_v5_pipeline.remote()
    if rc != 0:
        raise SystemExit(rc)
