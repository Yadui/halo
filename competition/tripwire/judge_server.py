"""Self-hosted judge for Tripwire's `task` reward: an OpenAI-compatible vLLM server on Modal.

    modal deploy judge_server.py      # prints the URL; Halo's judge term points at <URL>/v1

Scales to zero when idle. Requests need `Authorization: Bearer $JUDGE_API_KEY` (Modal secret
`tripwire-judge`), because Halo's judge refuses a non-vendor host without a named key variable.
"""

from __future__ import annotations

import os
import subprocess

import modal

HALO_VER = "1.3.0"
JUDGE_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PORT = 8000

app = modal.App("tripwire-judge")
hf_cache = modal.Volume.from_name("tripwire-hf-cache", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VER}")
    .entrypoint([])
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
        "ln -sf \"$(command -v python3)\" /usr/local/bin/python",
    )
    # Plain serving: the RL dev routes (weight loading, pause) stay off on a reachable server.
    .env({"HF_HOME": "/cache/hf", "VLLM_SERVER_DEV_MODE": "0"})
)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/cache": hf_cache},
    secrets=[modal.Secret.from_name("tripwire-judge")],
    timeout=24 * 3600,
    scaledown_window=5 * 60,  # idle H200 time was about half of Modal spend on Dec 5
    min_containers=0,
)
@modal.concurrent(max_inputs=128)
@modal.web_server(port=PORT, startup_timeout=20 * 60)
def serve() -> None:
    subprocess.Popen(
        [
            "vllm", "serve", JUDGE_MODEL,
            "--served-model-name", "judge",
            "--port", str(PORT),
            "--host", "0.0.0.0",
            "--api-key", os.environ["JUDGE_API_KEY"],
            "--max-model-len", "32768",
            "--gpu-memory-utilization", "0.90",
            "--enable-prefix-caching",
        ]
    )
