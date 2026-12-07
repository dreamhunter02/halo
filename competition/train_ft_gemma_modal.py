"""Launch Halo SFT for ft-gemma (google/gemma-4-E4B-it LoRA on ProseFlow-Train) on Modal B200."""
from pathlib import Path
import modal

app = modal.App("halo-ft-gemma-proseflow")

RECIPE_LOCAL = Path(__file__).resolve().parents[1] / "examples/sft/gemma4/gemma4-e4b-proseflow-lora.yaml"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .add_local_file(str(RECIPE_LOCAL), remote_path="/workspace/examples/sft/gemma4/gemma4-e4b-proseflow-lora.yaml")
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
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def train_sft(
    dataset_id: str = "saivineethks/proseflow-train-v1",
    hub_model_id: str = "saivineethks/gemma4-e4b-proseflow-lora",
    epochs: float = 3.0,
) -> int:
    import os
    import whitehalo as wh
    from huggingface_hub import HfApi

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    out_dir = "/mnt/halo/checkpoints/gemma4-e4b-proseflow-lora"
    overrides = [
        wh.override("output_dir", out_dir),
        wh.override("num_train_epochs", epochs),
        wh.override("report_to", "none"),
    ]
    if dataset_id != "saivineethks/proseflow-train-v1":
        overrides.append(wh.override("dataset", [f"{dataset_id}@train"]))

    result = wh.sft(
        wh.example("examples/sft/gemma4/gemma4-e4b-proseflow-lora.yaml"),
        overrides=overrides,
    )
    volume.commit()

    if result.returncode == 0 and hub_model_id:
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo_id=hub_model_id, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=out_dir,
            repo_id=hub_model_id,
            commit_message="Upload Halo SFT LoRA checkpoint for ft-gemma (ProseFlow)",
        )
        print(f"Uploaded checkpoint -> https://huggingface.co/{hub_model_id}")

    return result.returncode


@app.local_entrypoint()
def main(
    dataset_id: str = "saivineethks/proseflow-train-v1",
    hub_model_id: str = "saivineethks/gemma4-e4b-proseflow-lora",
    epochs: float = 3.0,
) -> None:
    rc = train_sft.remote(dataset_id=dataset_id, hub_model_id=hub_model_id, epochs=epochs)
    if rc != 0:
        raise SystemExit(rc)
