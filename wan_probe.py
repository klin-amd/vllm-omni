"""Run from a clean, disposable vllm-omni export with this directory on PYTHONPATH."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

PIPELINE = Path("vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py")
MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
PROMPT = "A red fox running through a snowy forest at sunrise, cinematic, detailed fur"


def instrument():
    text = PIPELINE.read_text()
    for anchor, injection in [
        ("                if self.is_dmd:\n                    pred_clean =",
         "                if step_idx == 0:\n"
         "                    from wan_probe import capture_step\n"
         "                    capture_step(self.od_config.parallel_config, noise_pred, latents, t)\n"),
        ("                if decoded is not None and decoded.dim() == 5:",
         "                from wan_probe import capture_frames\n"
         "                capture_frames(decoded)\n"),
    ]:
        if text.count(anchor) != 1 or injection in text:
            raise RuntimeError("Expected one matching hook site in a clean source export")
        text = text.replace(anchor, injection + anchor)
    PIPELINE.write_text(text)


def record(key, fields):
    out = Path(os.environ["WAN_PROBE_OUT"])
    (out / (key + ".json")).write_text(json.dumps(fields, indent=2) + "\n")
    print("WAN_EVIDENCE", key, json.dumps(fields), flush=True)


def capture_step(config, prediction, latents, t):
    import torch
    if torch.distributed.get_rank() or latents.shape[-2:] != (30, 50):
        return
    x = prediction.detach().float().cpu().numpy()
    initial = latents.detach().float().cpu().numpy()
    assert x.shape == initial.shape and x.shape[2] == 13 and np.isfinite(x).all()
    np.save(Path(os.environ["WAN_PROBE_OUT"]) / "noise.npy", x)
    record("step", dict(shape=list(x.shape), timestep=float(t.item()),
                        initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                        mask=bool(config.mask_sp_padding), cfg=config.cfg_parallel_size,
                        ulysses=config.ulysses_degree, dtype=str(prediction.dtype)))


def capture_frames(decoded):
    import torch
    if decoded is None or tuple(decoded.shape) != (1, 3, 49, 480, 800):
        return
    video = decoded[0].detach().permute(1, 2, 3, 0).float().cpu().numpy()
    assert np.isfinite(video).all()
    rgb = np.clip(video * 0.5 + 0.5, 0, 1)
    out = Path(os.environ["WAN_PROBE_OUT"])
    np.save(out / ("rgb%d.npy" % torch.distributed.get_rank()), rgb)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["instrument", "cfg", "off", "on"])
    p.add_argument("--steps", type=int, choices=[2, 12], default=12)
    args = p.parse_args()
    if args.mode == "instrument":
        instrument()
        raise SystemExit
    import torch
    from vllm_omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    kwargs = dict(cfg_parallel_size=2) if args.mode == "cfg" else dict(
        ulysses_degree=2, mask_sp_padding=args.mode == "on")
    if args.steps == 12:
        kwargs["cache_backend"] = "cache_dit"
    settings = dict(num_inference_steps=args.steps, num_frames=49, height=480,
                    width=800, seed=42, guidance_scale=5.0, output_type="np")
    prompts = dict(prompt=PROMPT, negative_prompt="blurry")
    record("run", dict(model=MODEL, revision=os.environ["WAN_REV"], prompts=prompts,
                       settings=settings, parallel=kwargs, python=platform.python_version(),
                       vllm=version("vllm"), torch=torch.__version__, cuda=torch.version.cuda,
                       gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))
    omni = Omni(model=os.environ.get("WAN_MODEL_DIR", MODEL), **kwargs)
    result = omni.generate(prompts, OmniDiffusionSamplingParams(**settings))
    assert result
    print("WAN_EVIDENCE completed", flush=True)
