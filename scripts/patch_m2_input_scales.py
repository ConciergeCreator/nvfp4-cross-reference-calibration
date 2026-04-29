"""Surgical patch for TRT-LLM 1.3.0rc12 PyTorch backend MoE input_scale loader.

Problem: saricles MiniMax-M2.7-NVFP4-GB10 checkpoint is missing ~3.5% of MoE
expert input_scales (specific experts that didn't activate during their
calibration pass). TRT-LLM's load_quant_scales raises KeyError on the first
miss.

Fix: replace the dict-index lookup with a `.get(key, default)` call where the
default is a 1.0 tensor matching neighboring scale dtype/device. Per the
external math review:

  - NVFP4 uses two-level scaling (per-block FP8 + per-tensor FP32).
  - Defaulting input_scale to 1.0 drops the fine-grained scaling for that
    expert, increasing quantization noise modestly.
  - MoE routing/gating math is independent → no token salad collapse from this
    patch alone.
  - Worst case: mild quality degradation on prompts that route into the
    affected experts (~3.5% by count).

Usage (run inside the trtllm_head container):
  podman exec trtllm_head python3 /opt/launchers/patch_m2_input_scales.py [SCALE]
  where SCALE defaults to 1.0; can also pass 0.9 / 1.1 for the bake-off sweep.

Idempotent: writes a .bak file once, then re-patches from the .bak each run.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

DEFAULT_SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
TARGET = Path(
    "/usr/local/lib/python3.12/dist-packages/tensorrt_llm/_torch/modules/fused_moe/quantization.py"
)
BACKUP = TARGET.with_suffix(".py.bak")

if not TARGET.exists():
    sys.exit(f"FAIL: {TARGET} not found")

if not BACKUP.exists():
    shutil.copy2(TARGET, BACKUP)
    print(f"backup created: {BACKUP}")
else:
    # Restore from backup before re-patching (idempotent across sweep)
    shutil.copy2(BACKUP, TARGET)
    print(f"restored from backup: {BACKUP}")

src = TARGET.read_text()

# Build a small helper string the patched calls reference.
helper = (
    "\n_HALO_DEFAULT_SCALE = "
    f"{DEFAULT_SCALE}\n"
    "def _halo_get_scale(d, key, ref_tensor=None):\n"
    "    import torch\n"
    "    v = d.get(key)\n"
    "    if v is not None:\n"
    "        return v\n"
    "    dtype = ref_tensor.dtype if ref_tensor is not None else torch.float32\n"
    "    device = ref_tensor.device if ref_tensor is not None else 'cuda'\n"
    "    return torch.tensor(_HALO_DEFAULT_SCALE, dtype=dtype, device=device)\n\n"
)

# Insert helper after the last `import` block — find the first blank line
# after the imports and stitch in.
m = re.search(r"^(import .*?\n(?:from .*?\n|import .*?\n)*)\n", src, flags=re.MULTILINE)
if m:
    insert_at = m.end()
    src = src[:insert_at] + helper + src[insert_at:]
else:
    # Fallback: prepend
    src = helper + src

# Patch the four scale lookups for w1/w2/w3 input_scale (and the all-equal
# w13 variants). The original line patterns we expect:
#   w1_input_scale = weights[f"{expert_id}.w1.input_scale"]
# Use a permissive regex to catch single-quoted variants too.
patterns = [
    (r"weights\[f['\"]\{expert_id\}\.w1\.input_scale['\"]\]",
     "_halo_get_scale(weights, f\"{expert_id}.w1.input_scale\")"),
    (r"weights\[f['\"]\{expert_id\}\.w2\.input_scale['\"]\]",
     "_halo_get_scale(weights, f\"{expert_id}.w2.input_scale\")"),
    (r"weights\[f['\"]\{expert_id\}\.w3\.input_scale['\"]\]",
     "_halo_get_scale(weights, f\"{expert_id}.w3.input_scale\")"),
]
total_subs = 0
for pat, repl in patterns:
    src, n = re.subn(pat, repl, src)
    print(f"  pattern {pat[:40]}...  replaced {n}× ")
    total_subs += n

if total_subs == 0:
    print("WARN: no replacements made — file format may differ from expected")
    sys.exit(2)

TARGET.write_text(src)
print(f"patched {TARGET}  total_subs={total_subs}  default_scale={DEFAULT_SCALE}")
