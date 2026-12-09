"""Blazing-fast serverless Modal FastAPI + vLLM endpoint serving ProseFlow v5 Final (Gemma-4 E4B BF16).
Uses vllm/vllm-openai:gemma4 (~150-250 tok/s -> <1s warm latency) at the exact same Modal URL."""
from __future__ import annotations

from pathlib import Path
import modal

app = modal.App("proseflow-v5-live-demo")
REPO_ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.from_registry("vllm/vllm-openai:gemma4", add_python="3.12")
    .entrypoint([])
    .pip_install("fastapi[standard]>=0.115.0")
    .env({"PYTHONPATH": "/opt/rewriter/src", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(str(REPO_ROOT / "src"), remote_path="/opt/rewriter/src")
    .add_local_dir(str(REPO_ROOT / "prompts"), remote_path="/opt/rewriter/prompts")
    .add_local_file(str(REPO_ROOT / "scripts/add_humanizer_metrics.py"), remote_path="/opt/rewriter/add_humanizer_metrics.py")
)
volume = modal.Volume.from_name("halo-runs", version=2)


@app.cls(
    image=image,
    gpu="L40S",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=300,
    timeout=300,
)
class ProseFlowService:
    @modal.enter()
    def load(self) -> None:
        import subprocess, sys, time, urllib.request
        from rewriter_ai.schema import load_system_prompt

        sys.path.insert(0, "/opt/rewriter")
        self.sys_prompt = load_system_prompt("sft")
        self.model_path = "/mnt/halo/merged/gemma4-e4b-proseflow-v5-final"

        # Start local vLLM OpenAI-compatible server inside the container
        self.vllm_proc = subprocess.Popen(
            [
                "vllm", "serve", self.model_path,
                "--host", "127.0.0.1",
                "--port", "8000",
                "--max-model-len", "4096",
                "--gpu-memory-utilization", "0.88",
                "--dtype", "bfloat16",
            ]
        )
        # Wait until vLLM /health responds 200
        for _ in range(180):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        print("vLLM server ready on 127.0.0.1:8000")
                        return
            except Exception:
                time.sleep(1)
        raise RuntimeError("vLLM server failed to start within 180s")

    @modal.asgi_app()
    def web(self):
        import json, time, urllib.request
        from fastapi import FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse
        from add_humanizer_metrics import score_humanizer_17
        from rewriter_ai.inference import clean_model_output
        from rewriter_ai.metrics import evaluate_pair
        from rewriter_ai.schema import RewriteRequest

        web_app = FastAPI(title="ProseFlow v5 Live API (vLLM)")
        web_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @web_app.get("/health")
        def health():
            return {"status": "ok", "engine": "vLLM", "model": "saivineethks/gemma4-e4b-proseflow-sft-dpo (v5 Final)"}

        @web_app.post("/rewrite")
        def rewrite(payload: dict):
            draft = str(payload.get("draft", "")).strip()
            if not draft:
                return JSONResponse({"error": "Empty draft"}, status_code=400)
            if len(draft) > 4000:
                draft = draft[:4000]

            tone = str(payload.get("tone", "editorial")).strip() or "editorial"
            tone_guide = str(payload.get("tone_guide", "") or "").strip() or None
            style_reference = str(payload.get("style_reference", "") or "").strip() or None
            interv = str(payload.get("intervention", "deep")).strip()
            if interv not in ("light", "balanced", "deep"):
                interv = "deep"
            instruction = str(payload.get("instruction", "") or "").strip() or (
                "Rewrite this draft into natural, flowing human prose while preserving every factual detail."
            )

            req = RewriteRequest(
                draft=draft, tone=tone, tone_guide=tone_guide,
                style_reference=style_reference, intervention=interv, instruction=instruction,
            )
            body = {
                "model": self.model_path,
                "messages": [
                    {"role": "system", "content": self.sys_prompt},
                    {"role": "user", "content": req.format_user_prompt(True)},
                ],
                "temperature": 0.3,
                "top_p": 0.9,
                "max_tokens": 448,
                "chat_template_kwargs": {"enable_thinking": False},
            }

            t0 = time.time()
            http_req = urllib.request.Request(
                "http://127.0.0.1:8000/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(http_req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            latency_ms = round((time.time() - t0) * 1000.0, 1)

            raw_out = data["choices"][0]["message"]["content"] or ""
            pred = clean_model_output(raw_out)
            usage = data.get("usage", {})
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))

            in_h17 = score_humanizer_17(draft)
            out_h17 = score_humanizer_17(pred)
            pair_m = evaluate_pair(draft, pred)

            return {
                "output": pred,
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "input_metrics": {
                    "humanizer17_core": in_h17["humanizer_core_per_100w"],
                    "s8_dashes": in_h17["s8_dashes_per_100w"],
                    "s12_ai_vocab": in_h17["s12_ai_vocab_per_100w"],
                },
                "output_metrics": {
                    "humanizer17_core": out_h17["humanizer_core_per_100w"],
                    "s8_dashes": out_h17["s8_dashes_per_100w"],
                    "s12_ai_vocab": out_h17["s12_ai_vocab_per_100w"],
                    "number_recall": pair_m["number_recall"],
                    "length_ratio": pair_m["length_ratio"],
                },
            }

        return web_app
