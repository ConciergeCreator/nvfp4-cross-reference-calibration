"""
Merge saricles + lukealonso M2.7-NVFP4 input_scales.

Saricles is the production weights (TRT-LLM compatible). Lukealonso is a sibling
NVFP4 build of the same M2.7 base model with a different calibration corpus —
their gap pattern is different.

Cross-ref result (run on Spark1, 2026-04-28):
  saricles_gaps     = 201 expert.w*.input_scale tensors missing
  lukealonso_fills  = 183 of those 201
  still_missing     =  18 (genuinely rare-rare experts neither corpus triggered)

This script produces a NEW model directory `minimax-m2-nvfp4-merged/` that uses
saricles' weights everywhere but adopts lukealonso's input_scale values for the
183 fillable gaps. The remaining 18 are filled with median(activated input_scales
per layer) as a defensible heuristic — better than the synthetic 1.0 we've been
defaulting to via patch_m2_input_scales.py.

Usage (on Spark1, inside trtllm_head container):
  podman exec trtllm_head python3 /opt/launchers/merge_m2_input_scales.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys
from collections import defaultdict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SARICLES = "/models/minimax-m2-nvfp4"
LUKE = "/models/minimax-m2-nvfp4-lukealonso"
OUT = "/models/minimax-m2-nvfp4-merged"


def parse_tuple(key: str) -> tuple[int, int, str] | None:
    """Extract (layer_idx, expert_idx, w*) from an expert weight key."""
    if ".experts." not in key or not any(s in key for s in [".w1.", ".w2.", ".w3."]):
        return None
    parts = key.split(".")
    try:
        li = parts.index("layers") + 1
        ei = parts.index("experts") + 1
        return int(parts[li]), int(parts[ei]), parts[ei + 1]
    except (ValueError, IndexError):
        return None


def inventory(model_dir: str) -> dict:
    """Walk all .safetensors → for each (layer, expert, w*) tuple, record file
    locations of weight + input_scale tensors and the actual scale value."""
    inv: dict[tuple[int, int, str], dict] = defaultdict(dict)
    files = sorted(glob.glob(f"{model_dir}/*.safetensors"))
    for f in files:
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                tup = parse_tuple(k)
                if tup is None:
                    continue
                if k.endswith(".weight"):
                    inv[tup]["weight_file"] = f
                    inv[tup]["weight_key"] = k
                elif k.endswith(".input_scale"):
                    inv[tup]["scale_file"] = f
                    inv[tup]["scale_key"] = k
                    inv[tup]["scale_value"] = h.get_tensor(k).clone()
                elif k.endswith(".weight_scale"):
                    inv[tup].setdefault("weight_scale_key", k)
    return inv


def main():
    print("Inventorying saricles...")
    sar = inventory(SARICLES)
    print(f"  {len(sar)} expert tuples")
    print("Inventorying lukealonso...")
    luke = inventory(LUKE)
    print(f"  {len(luke)} expert tuples")

    # Find saricles' gaps (have weight, no input_scale)
    saricles_gaps = {tup for tup, info in sar.items()
                     if "weight_key" in info and "scale_key" not in info}
    luke_has_scale = {tup for tup, info in luke.items()
                      if "scale_value" in info}
    fillable = saricles_gaps & luke_has_scale
    still_missing = saricles_gaps - luke_has_scale

    print(f"\nCROSS-REF: saricles_gaps={len(saricles_gaps)}  "
          f"lukealonso_fills={len(fillable)}  still_missing={len(still_missing)}")

    if len(fillable) == 0:
        print("Nothing to merge. Aborting.")
        sys.exit(1)

    # Compute per-layer median scale (for the still_missing tail)
    per_layer_scales: dict[int, list] = defaultdict(list)
    for tup, info in sar.items():
        if "scale_value" in info:
            per_layer_scales[tup[0]].append(info["scale_value"])
    layer_medians = {layer: torch.stack(vals).median()
                     for layer, vals in per_layer_scales.items()}
    print(f"layer_medians computed for {len(layer_medians)} layers")

    # Group fillable gaps by which saricles file they belong to
    gaps_per_file: dict[str, list] = defaultdict(list)
    for tup in fillable:
        weight_file = sar[tup]["weight_file"]
        gaps_per_file[weight_file].append(tup)
    for tup in still_missing:
        weight_file = sar[tup]["weight_file"]
        gaps_per_file[weight_file].append(tup)

    # Stage output dir
    if os.path.exists(OUT):
        print(f"OUT dir {OUT} already exists; aborting (delete first if rebuild).")
        sys.exit(1)
    os.makedirs(OUT)

    # Symlink everything from saricles first (config, tokenizer, README, etc.)
    print(f"\nStaging output dir at {OUT}...")
    for entry in os.listdir(SARICLES):
        src = os.path.join(SARICLES, entry)
        dst = os.path.join(OUT, entry)
        if os.path.isdir(src):
            shutil.copytree(src, dst, symlinks=True)
        elif entry.endswith(".safetensors") and src in gaps_per_file:
            # Will rewrite this one below — skip symlink
            continue
        else:
            os.symlink(src, dst)

    # Rewrite each affected safetensors file with merged scales
    rewrite_count = 0
    for sar_file, gaps in gaps_per_file.items():
        print(f"\nRewriting {os.path.basename(sar_file)} ({len(gaps)} gaps to fill)...")
        # Load all tensors from saricles file
        tensors = {}
        metadata = {}
        with safe_open(sar_file, framework="pt") as h:
            metadata = h.metadata() or {}
            for k in h.keys():
                tensors[k] = h.get_tensor(k)
        # For each gap tuple in this file, add the input_scale
        added_from_luke = 0
        added_from_median = 0
        for tup in gaps:
            layer, expert, w = tup
            scale_key = f"model.layers.{layer}.block_sparse_moe.experts.{expert}.{w}.input_scale"
            if tup in luke and "scale_value" in luke[tup]:
                tensors[scale_key] = luke[tup]["scale_value"].clone()
                added_from_luke += 1
            else:
                # Use per-layer median (for the rare-rare 18)
                tensors[scale_key] = layer_medians[layer].clone()
                added_from_median += 1
        # Write to OUT
        out_file = os.path.join(OUT, os.path.basename(sar_file))
        save_file(tensors, out_file, metadata=metadata)
        rewrite_count += 1
        print(f"  +{added_from_luke} from lukealonso, +{added_from_median} from layer-median")

    print(f"\n=== MERGE COMPLETE ===")
    print(f"  Rewrote {rewrite_count} safetensors files")
    print(f"  Total gaps filled: {len(saricles_gaps)} "
          f"({len(fillable)} from lukealonso, {len(still_missing)} from layer-median)")
    print(f"  Output: {OUT}")


if __name__ == "__main__":
    main()
