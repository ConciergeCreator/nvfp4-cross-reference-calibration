# NVFP4 MoE Cross-Reference Calibration with Topological Imputation

**Defensive publication.** Recovers usable per-expert `input_scale` tensors for
sparse Mixture-of-Experts language models that have been quantized to the NVFP4
format with incomplete calibration coverage.

> **Why this matters.** A community NVFP4 quantization of a frontier MoE often
> leaves 1-3% of experts with no measured `input_scale`. The standard runtime
> behavior on a missing scale is **silent quality degradation** — the affected
> expert returns output that's 40-200× off in dynamic range, producing CJK
> garbage / token salad / repeating substrings on prompts that route to the
> broken experts. The model loads, the API responds, the output looks
> plausible at first glance, but quality collapses on prompts that touch the
> miscalibrated experts.

## What's in here

```
.
├── README.md              ← this file
├── LICENSE                ← MIT
├── CITATION.cff           ← academic citation
└── scripts/
    ├── merge_m2_input_scales.py        ← Stage 1: cross-reference merge
    ├── recalibrate_remaining_18.py     ← Stage 2: topological imputation
    └── patch_m2_input_scales.py        ← runtime defensive patch
```

The methodology is general — it applies to any MoE NVFP4 quantization with
calibration gaps. The scripts here target the `MiniMaxAI/MiniMax-M2.7-NVFP4`
family because that's where the methodology was developed and validated.

> **Note on scripts.** These are reference implementations as they ran in our
> production environment (a two-node DGX Spark cluster, container-isolated
> TensorRT-LLM 1.3.0rc12). Hardcoded paths like `/opt/launchers/` and
> `/models/` reflect the original deployment topology — adapt to your own
> filesystem layout. The mathematical content (cross-reference merging logic
> in `merge_m2_input_scales.py`, weighted-median imputation in
> `recalibrate_remaining_18.py`, runtime fallback patch in
> `patch_m2_input_scales.py`) is portable.

## The problem

Post-training quantization of sparse MoE models to NVFP4 (Blackwell SM_100+
architecture) requires per-expert per-channel `input_scale` tensors derived
from a calibration corpus. Tail experts that activate rarely (or not at all)
on the calibration corpus produce **missing scale tensors**, causing one of
three runtime behaviors when those experts are eventually selected:

1. **Catastrophic crash** — KeyError, `cudaErrorMemoryAllocation`, segfault.
   The inference engine's MoE GEMM kernel cannot dispatch with a null scale
   pointer. Loud failure; easy to detect.
2. **Silent degradation** — the engine substitutes `1.0` as the default
   scale; the affected expert's output is 40-200× off in dynamic range. This
   is the most common production failure mode and it is **silent**: the model
   loads cleanly, the API serves 200s, and quality only collapses on inputs
   that route to the broken experts.
3. **Halt-and-default** — the engine raises a Python warning and skips the
   layer, producing garbage output for any token that hits an affected hop.

We hit silent degradation 3 times in 24h on `saricles/MiniMax-M2.7-NVFP4-GB10`
before the methodology below restored production quality.

## The method

### Stage 1 — Cross-reference merging between two independent quantizations

Given two NVFP4 quantizations `Q_A` and `Q_B` of the same base model, with
calibration sets that overlap but each cover their own tail of the expert
distribution: walk `Q_A`'s `.safetensors`; for every missing `input_scale`
key, look up the same path in `Q_B`. Inject when found.

For our M2.7 work this filled **183 of 201** saricles-build gaps from the
lukealonso build's measured scales.

```
saricles M2.7-NVFP4-GB10 measured scales:           47,415  ← primary
+ from lukealonso M2.7-NVFP4 (cross-reference):       +183  ← Stage 1 fills
                                                  ────────
                                                    47,598
remaining gaps:                                          18  ← Stage 2 imputes
                                                  ────────
total experts in M2.7:                              47,616
```

`scripts/merge_m2_input_scales.py` — implementation.

### Stage 2 — Topological imputation via gate-vector cosine similarity

For each residual missing expert `e`:

1. Extract the router gate weight matrix `W_gate ∈ ℝ^(N × d_hidden)` from
   the layer's MoE module.
2. Cast `W_gate` to FP32 to avoid sum-of-squares overflow during cosine
   similarity.
3. For target expert `e`, compute cosine similarity to every other expert:
   `s_i = cos(W_gate[e], W_gate[i])` for all `i ≠ e`.
4. Apply ReLU clamping: `w_i = max(0, s_i)`. This excludes orthogonal /
   opposite-direction donors that would corrupt the imputation.
5. Select top-K=20 donors by `w_i`.
6. Compute the **weighted median** of the donors' input_scales using the
   cumulative sum of `w_i` — the donor scale at the 0.5 quantile of the
   weight mass.

```
imputed_scale[e] = weighted_median(
    {(scale[i], w_i) for i in top_k(s, 20) if w_i > 0}
)
```

The choice of weighted **median** (rather than weighted mean) is deliberate:
the median is robust to a single outlier donor whose scale is
order-of-magnitude wrong. Top-K bounds compute; ReLU clamping bounds bias
from antagonistic experts.

`scripts/recalibrate_remaining_18.py` — implementation.

### Runtime defensive patch

`scripts/patch_m2_input_scales.py` is an inference-time monkey-patch that
replaces the engine's hardcoded 1.0 fallback with the merged scales (loaded
once at startup). It's defense-in-depth — Stage 1 + Stage 2 should cover
everything, but if a new expert's scale path is somehow not addressed by
the offline merge, the runtime patch catches it.

## Reproducibility

The scripts read source tensor files from disk and write the merged build to
a sibling directory; nothing depends on internet access at calibration time.
We tested on:

- Two NVIDIA DGX Spark nodes (GB10), 121 GiB unified memory each
- TensorRT-LLM 1.3.0rc12 inference server
- Cross-node TP=2 via mpirun + ConnectX-7

Verified outputs:

- 47,616 / 47,616 experts have non-default `input_scale`
- 0 silent-1.0 fallbacks at runtime
- 0 token-salad outputs across a 47-prompt diversity sweep including CJK,
  code, financial reasoning, and adversarial inputs

## Citation

If you use this method or code, please cite as in `CITATION.cff`.

## Strategic notes

This work was first released as a defensive publication rather than as a
patent application. Three reasons:

1. **§101 abstract-idea risk.** Weighted-median imputation + cosine
   similarity ranking + cross-reference merging are individually well-known.
   Their combination for the specific NVFP4-MoE-calibration-gap problem is
   inventive but USPTO §101 review of mathematical-method claims is harsh.
2. **§103 obviousness via combination.** Each component has prior art;
   adversarial review would likely find a §103 path.
3. **Infringement detectability is near-zero.** Cloud-hosted black-box APIs
   mask offline calibration choices entirely. A patent would be unenforceable
   in practice.

Defensive publication captures freedom-to-operate without the $30K-60K
patent-prosecution overhead.

## Acknowledgments

- **saricles** — original NVFP4-GB10 quantization of MiniMax-M2.7
- **lukealonso** — independent NVFP4 quantization of MiniMax-M2.7 used as
  the cross-reference source

## Related work

- Lin et al., *AWQ: Activation-aware Weight Quantization*, 2023
- Frantar & Alistarh, *GPTQ: Accurate Post-Training Quantization*, 2022
- Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated
  Mixture-of-Experts Layer*, 2017

## Author

Christopher Hildebrand — BarHil LLC
