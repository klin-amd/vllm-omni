#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to two available GPUs}"
python - <<'PY'
import torch
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(devices) != 2 or any("H100" not in name for name in devices):
    raise SystemExit(f"Expected two visible H100 GPUs, found {devices}")
import imageio, imageio_ffmpeg
PY
repo=$(realpath "${1:?Pass the local vllm-omni repository}")
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${2:?Pass a new directory for results}")
mkdir "$out"
base=f4326df65b2f20fc4e50eb432d808ee7148e4f7f
pr=30cbf153a42bb72261e7c6092a9e9f85cd6dc4ad
for rev in "$base" "$pr"; do
    mkdir "$out/$rev"
    git -C "$repo" archive "$rev" | tar -x -C "$out/$rev"
    (cd "$out/$rev" && python "$here/wan_probe.py" instrument)
done
for steps in 2 12; do
    for case in cfg base-on pr-off pr-on; do
        rev=$pr
        if [[ "$case" == base-on ]]; then rev=$base; fi
        export WAN_PROBE_OUT="$out/$steps/$case" WAN_REV="$rev"
        mkdir -p "$WAN_PROBE_OUT"
        echo "Starting $steps $case"
        (
            cd "$out/$rev"
            export PYTHONPATH="$PWD:$here${PYTHONPATH:+:$PYTHONPATH}"
            python -c 'import pathlib,vllm_omni; assert pathlib.Path(vllm_omni.__file__).resolve().is_relative_to(pathlib.Path.cwd())'
            python -u "$here/wan_probe.py" "${case##*-}" --steps "$steps"
        ) >"$WAN_PROBE_OUT/private.log" 2>&1
        grep '^WAN_EVIDENCE' "$WAN_PROBE_OUT/private.log" || true
        test -s "$WAN_PROBE_OUT/noise.npy"
    done
done
python "$here/compare.py" "$out" --encode
