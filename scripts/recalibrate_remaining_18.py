"""Replace the 18 layer-median input_scales in B-merged with nearest-neighbor
values from routing-gate cosine similarity.

Rationale (Chris directive 2026-04-28): no synthetic layer-median fallbacks
allowed. For each of the 18 (layer, expert, w*) tuples that the original merge
filled with layer-median:
  1. Read the layer's MoE gate weight matrix → row vector for each expert.
  2. For our missing-scale expert E, compute cos-similarity to every other
     expert in the same layer that DOES have an input_scale.
  3. Copy the input_scale from the highest-similarity expert.

This replaces "broad average across the whole layer" with "value from the
most-topologically-similar expert" — uses the model's own routing structure
to make the borrow defensible.

Run inside trtllm_head:
  podman exec trtllm_head python3 /opt/launchers/recalibrate_remaining_18.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil
from collections import defaultdict

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

SARICLES = "/models/minimax-m2-nvfp4"
LUKE = "/models/minimax-m2-nvfp4-lukealonso"
MERGED = "/models/minimax-m2-nvfp4-merged"
OUT = "/models/minimax-m2-nvfp4-merged-nn"  # new output


def parse_tup(k):
    if ".experts." not in k:
        return None
    parts = k.split(".")
    try:
        li = parts.index("layers") + 1
        ei = parts.index("experts") + 1
        return int(parts[li]), int(parts[ei]), parts[ei + 1]
    except (ValueError, IndexError):
        return None


def find_gate_weight_for_layer(model_dir: str, layer_idx: int):
    """Return the MoE router gate weight matrix for a given layer.
    Shape: (hidden_dim, num_experts) or (num_experts, hidden_dim) — whichever the
    underlying model uses. We just need expert row vectors.
    """
    # MiniMax-M2 stores gates at e.g. model.layers.{L}.block_sparse_moe.gate.weight
    pattern = f"model.layers.{layer_idx}.block_sparse_moe.gate.weight"
    for f in sorted(glob.glob(f"{model_dir}/*.safetensors")):
        with safe_open(f, framework="pt") as h:
            if pattern in h.keys():
                return h.get_tensor(pattern).float()  # cast for cossim safety
    return None


def main():
    # 1. Inventory: find the 18 (layer, expert, w*) tuples that used median.
    #    A median-filled scale is identifiable as the one that's identical to the
    #    layer's median of saricles' real scales — but easier: parse the merge
    #    log's reported counts. For robustness, re-derive: any tuple that was a
    #    saricles-gap AND not in lukealonso's set is the 18.
    print("Inventorying gaps...")
    sar_has, sar_exp = inventory(SARICLES)
    luke_has, _ = inventory(LUKE)
    sar_gaps = sar_exp - set(sar_has.keys())
    needs_nn = sorted(sar_gaps - set(luke_has.keys()))
    print(f"saricles_gaps={len(sar_gaps)}  lukealonso_fills={len(sar_gaps & set(luke_has.keys()))}")
    print(f"NEEDS_NEAREST_NEIGHBOR={len(needs_nn)}")
    print("Targets:")
    for tup in needs_nn:
        print(f"  layer={tup[0]} expert={tup[1]} w={tup[2]}")

    if len(needs_nn) == 0:
        print("Nothing to recalibrate.")
        return

    # 2. For each layer that has a missing-scale expert, load its gate weight.
    #    Build the lookup: layer_idx → (gate_matrix, list_of_experts_with_scale).
    layer_data = {}
    layers_needed = sorted({tup[0] for tup in needs_nn})
    for layer_idx in layers_needed:
        gate = find_gate_weight_for_layer(SARICLES, layer_idx)
        if gate is None:
            print(f"  WARN: no gate weight for layer {layer_idx}; falling back to lukealonso")
            gate = find_gate_weight_for_layer(LUKE, layer_idx)
        if gate is None:
            print(f"  CRITICAL: no gate weight at all for layer {layer_idx}; skip")
            continue
        # gate shape: (num_experts, hidden_dim) — typical for top-K routing
        if gate.shape[0] < gate.shape[1]:
            # likely (num_experts, hidden) — good
            num_experts = gate.shape[0]
        else:
            # transposed — fix
            gate = gate.T
            num_experts = gate.shape[0]
        layer_data[layer_idx] = (gate, num_experts)
        print(f"  layer {layer_idx}: gate shape {tuple(gate.shape)}, num_experts={num_experts}")

    # 3. For each tuple, compute top-K weighted median by gate cosine similarity.
    #    K=20 per advisor refinement (2026-04-28): single nearest is too noisy
    #    (one outlier can dominate); global layer median dilutes across unrelated
    #    routing patterns; top-K weighted median is the right balance — robust
    #    to outliers, focused on topologically-similar experts.
    K = 20
    nn_replacements = {}
    for tup in needs_nn:
        layer_idx, target_expert, w = tup
        if layer_idx not in layer_data:
            continue
        gate, num_experts = layer_data[layer_idx]
        target_vec = gate[target_expert].unsqueeze(0)
        cos = F.cosine_similarity(target_vec, gate, dim=-1)
        cos[target_expert] = -float("inf")
        ranked = torch.argsort(cos, descending=True).tolist()
        # Collect top-K experts that have a scale for this w-component.
        donors = []  # list of (cand_expert, scale, source, sim)
        for cand_expert in ranked:
            if len(donors) >= K:
                break
            cand_tup = (layer_idx, int(cand_expert), w)
            sim_val = float(cos[cand_expert])
            if cand_tup in sar_has:
                donors.append((int(cand_expert), sar_has[cand_tup], "saricles", sim_val))
            elif cand_tup in luke_has:
                donors.append((int(cand_expert), luke_has[cand_tup], "lukealonso", sim_val))
        if not donors:
            print(f"  WARN: no donors found for layer={layer_idx} expert={target_expert} w={w}")
            continue

        # Weighted median: weights = relu(cos_sim) (clamp negative to 0)
        weights = torch.tensor([max(0.0, d[3]) for d in donors])
        scales = torch.tensor([d[1] for d in donors])
        # Weighted median: sort by scale, find weight quantile=0.5
        order = torch.argsort(scales)
        sorted_w = weights[order]
        sorted_s = scales[order]
        cumw = torch.cumsum(sorted_w, dim=0)
        target_w = cumw[-1] / 2.0
        idx = int((cumw >= target_w).nonzero()[0].item())
        chosen_scale = float(sorted_s[idx])
        sources_used = sorted({d[2] for d in donors})
        nn_replacements[tup] = {
            "scale": chosen_scale,
            "k": len(donors),
            "sources": sources_used,
            "top1_sim": donors[0][3],
            "donors": donors,
        }
        print(f"  layer={layer_idx} expert={target_expert} w={w} → "
              f"weighted_median(top{len(donors)})={chosen_scale:.4f} "
              f"top1_cos={donors[0][3]:.4f} sources={sources_used}")

    print(f"\nFOUND nn replacements for {len(nn_replacements)}/{len(needs_nn)} tuples")

    # 4. Copy MERGED to OUT and rewrite the safetensors files containing the
    #    affected (layer, expert, w*) input_scales.
    if os.path.exists(OUT):
        print(f"OUT dir {OUT} exists; aborting.")
        return
    os.makedirs(OUT)
    print(f"\nStaging {OUT}...")
    for entry in os.listdir(MERGED):
        src = os.path.join(MERGED, entry)
        dst = os.path.join(OUT, entry)
        if os.path.isdir(src):
            shutil.copytree(src, dst, symlinks=True)
        else:
            os.symlink(src, dst)

    # Find which safetensor file in MERGED holds each affected scale
    file_for_scale = {}
    for f in sorted(glob.glob(f"{MERGED}/*.safetensors")):
        # Resolve symlinks (most are symlinks to saricles)
        real_f = os.path.realpath(f)
        with safe_open(real_f, framework="pt") as h:
            for k in h.keys():
                if not k.endswith(".input_scale"):
                    continue
                tup = parse_tup(k)
                if tup in nn_replacements:
                    file_for_scale[tup] = (f, real_f, k)

    # Group by the merged-dir filename so we rewrite each file once
    rewrites = defaultdict(list)
    for tup, (f, real_f, k) in file_for_scale.items():
        rewrites[real_f].append((tup, k, nn_replacements[tup]))

    # Rewrite each file: load all tensors, replace the affected input_scales,
    # write to OUT (replacing the symlink with a real file).
    for real_f, items in rewrites.items():
        out_basename = os.path.basename(real_f)
        out_file = os.path.join(OUT, out_basename)
        print(f"\nRewriting {out_basename} ({len(items)} scales)...")
        if os.path.islink(out_file):
            os.unlink(out_file)
        tensors = {}
        metadata = {}
        with safe_open(real_f, framework="pt") as h:
            metadata = h.metadata() or {}
            for k in h.keys():
                tensors[k] = h.get_tensor(k)
        for tup, scale_key, info in items:
            val = info["scale"]
            new_t = torch.tensor(val, dtype=tensors[scale_key].dtype)
            print(f"  {scale_key}: {tensors[scale_key].item():.4f} → {val:.4f} "
                  f"(weighted_median k={info['k']} top1_cos={info['top1_sim']:.4f})")
            tensors[scale_key] = new_t
        save_file(tensors, out_file, metadata=metadata)

    print(f"\n=== NEAREST-NEIGHBOR RECALIBRATION COMPLETE ===")
    print(f"Replaced {len(nn_replacements)} layer-median scales with NN donor values")
    print(f"Output: {OUT}")


def inventory(model_dir):
    has = {}
    expected = set()
    for f in sorted(glob.glob(f"{model_dir}/*.safetensors")):
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                if ".experts." not in k or not any(s in k for s in [".w1.", ".w2.", ".w3."]):
                    continue
                tup = parse_tup(k)
                if tup is None:
                    continue
                if k.endswith(".weight"):
                    expected.add(tup)
                elif k.endswith(".input_scale"):
                    has[tup] = h.get_tensor(k).item()
    return has, expected


if __name__ == "__main__":
    main()
