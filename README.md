# Wan2.2 sequence-parallel padding evidence

Reproduction data for [vllm-project/vllm-omni#10410](https://github.com/vllm-project/vllm-omni/pull/10410). This evidence branch is separate from the code under review.

## New two-GPU run

The [baseline](https://github.com/vllm-project/vllm-omni/commit/f4326df65b2f20fc4e50eb432d808ee7148e4f7f) is the second parent of [the PR head](https://github.com/vllm-project/vllm-omni/commit/30cbf153a42bb72261e7c6092a9e9f85cd6dc4ad). Both source exports used the same instrumentation. Runs used two NVIDIA H100 80GB HBM3 GPUs, vLLM 0.34.0, PyTorch 2.14.0+cu130, Python 3.12.16 and cache-dit 1.5.0 for the 12-step runs. The installed editable vllm-omni metadata reported 0.33.0rc2.dev658, triggering a version warning. The runner verified that Python loaded the package from each exported commit.

Each case uses Wan-AI/Wan2.2-TI2V-5B-Diffusers, 49 frames at 480 × 800 (4,875 tokens plus one pad for Ulysses 2), seed 42 and guidance 5. The prompt is “A red fox running through a snowy forest at sunrise, cinematic, detailed fur” with negative prompt “blurry”. The reference uses CFG parallelism across the two GPUs with no sequence split. All other cases use Ulysses 2. The runner checks the initial latent digest, timestep and effective settings within each suite.

| Run | Effective mask | Step 1 rel. L2 | 12-step PSNR | Video | Per-frame data |
| --- | --- | ---: | ---: | --- | --- |
| [CFG reference](rerun/2/cfg/) | No SP | 0 | Reference | [MP4](rerun/12/cfg/preview.mp4) | [CSV](rerun/12/cfg/frames.csv) |
| [Base, requested on](rerun/2/base-on/) | Off | 0.042152 | 26.6118 dB | [MP4](rerun/12/base-on/preview.mp4) | [CSV](rerun/12/base-on/frames.csv) |
| [PR, requested off](rerun/2/pr-off/) | Off | 0.042152 | 26.6118 dB | [MP4](rerun/12/pr-off/preview.mp4) | [CSV](rerun/12/pr-off/frames.csv) |
| [PR, requested on](rerun/2/pr-on/) | On | 0.035511 | 27.7495 dB | [MP4](rerun/12/pr-on/preview.mp4) | [CSV](rerun/12/pr-on/frames.csv) |

The step 1 relative L2 value comes from a two-step generation with no cache. PSNR comes from a separate 12-step cache-dit generation. Each link in the case column opens the per-run configuration and first-step record. See [two-step metrics](rerun/2/metrics.json) and [12-step metrics](rerun/12/metrics.json) for the complete comparisons. Each observations file contains selected worker messages. The previews are H.264 MP4s at 24 fps. The base and the disabled PR control produced identical first predictions and identical pre-encoding RGB arrays.

## Original PR measurements

The [historical files](historical/) are from the earlier two-H100 experiment on vLLM 0.33.0 described in the PR, with baseline `0f55c39eb`. Recalculating from the archived predictions gives the following relative L2 values. These belong to a different software revision from the new run.

| Model | Unpadded Ulysses 2 | Padded, mask off | Padded, baseline requested on | Padded, fixed on |
| --- | ---: | ---: | ---: | ---: |
| [TI2V-5B, 480×800](historical/5b-480x800.npz) | [0.017293](historical/5b-480x832.npz) | 0.033693 | 0.033693 | 0.017032 |
| [T2V-A14B, 464×816](historical/a14b-464x816.npz) | [0](historical/a14b-480x832.npz) | 0.016110 | 0.016110 | 0 |

The unpadded inputs were 480×832. The [unpadded Ring and AllGather records](historical/sp-480x832.npz) and [padded AllGather records](historical/sp-480x800.npz) use the same 5B reference at the matching resolution. Padded Ring with a mask is unsupported.

The original 12-step cache-dit videos compare the mask off and on **within the earlier patched code**. Their archived float32 RGB arrays reproduce 26.38225 and 28.53558 dB against CFG. [CFG video](historical/cfg.mp4) · [Mask off video](historical/off.mp4) · [Mask on video](historical/on.mp4). Per-frame records are available for [CFG](historical/cfg.csv), [off](historical/off.csv) and [on](historical/on.csv).

## Verification

Run `python verify.py` with NumPy from this checkout. It recomputes relative L2 from float32 predictions in NPZ files and PSNR from per-frame error sums in CSVs. These files contain measurements before video compression. The MP4s are for visual inspection. The full frame tensors and unfiltered host logs are omitted.

* Relative L2 is the Euclidean norm of the guided noise prediction difference divided by the CFG prediction norm, before the first scheduler update. The historical hook saved the rank-zero prediction at this same point.
* PSNR is −10 log10 of the mean squared error over all 49 × 480 × 800 × 3 decoded RGB values in [0, 1]. Each CSV includes one SHA-256 digest and one squared-error sum per frame. The hashes cover contiguous float32 RGB in height, width, channel order. No MP4 decoding enters the measurement.
* The reference measures numerical agreement for this prompt and seed. It does not establish a general perceptual quality improvement.

## Reproduce the new run

Use a vllm-omni source checkout containing both commits, a compatible CUDA environment with the packages above, imageio, imageio-ffmpeg and the model weights. Select two idle H100s. Optionally set `WAN_MODEL_DIR` to the local Diffusers checkpoint. The output path must be new.

```bash
python test_cpu.py
CUDA_VISIBLE_DEVICES=0,1 bash run.sh /path/to/vllm-omni /path/to/new-output
```

[run.sh](run.sh) exports both revisions to fresh directories, leaving the original checkout unchanged. [wan_probe.py](wan_probe.py) inserts the capture calls, [compare.py](compare.py) measures the resulting arrays and builds the previews, and [verify.py](verify.py) reads the published data without a GPU. The raw noise arrays are grouped by suite in the published NPZs. The CPU tests use synthetic inputs only. The new GPU runs cover TI2V-5B at the padded resolution. A14B, Ring and AllGather data above are historical.
