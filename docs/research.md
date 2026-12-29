# Research

DeepTile is described in a journal paper published in *IEEE Access*,
[doi:10.1109/ACCESS.2026.3768414](https://doi.org/10.1109/ACCESS.2026.3768414).
This page summarizes its evaluation; [Reproduce the paper results](guides/reproduce-results.md)
regenerates every measurement on your own board.

<div class="grid cards" markdown>

-   :material-file-document-outline:{ .lg .middle } **DeepTile framework paper**

    ---

    The integrated accelerator, compiler and runtime; software gains on an
    unchanged bitstream; and a controlled study of spatial width and
    partial-sum buffering across five networks and five targets, with
    same-board comparisons against an AMD DPU core and cgra4ml.

    [:octicons-arrow-right-24: Read the paper](https://doi.org/10.1109/ACCESS.2026.3768414)

    [:octicons-arrow-right-24: Reproduce the results](guides/reproduce-results.md)

</div>

## Evaluation

The evaluation runs ResNet-50, ResNet-18, MobileNetV2, EfficientNet-Lite0 and
custom `vgg16_tilecnn` on five targets (P2 and P4 ping-pong; P2, P4 and P8
single-buffer). All 25 network–target combinations pass the bundled reference
checks, and each network's predictions are identical on every target.

- **Software on an unchanged bitstream.** On P4-PP, direct launch control,
  pointwise–depthwise fusion and the exact space-to-depth stem rewrite
  together reduce kernel time by 1.19–2.34× on four of the five networks, by
  2.23× for MobileNetV2 and 2.34× for EfficientNet-Lite0. The VGG-class
  network, whose launches are few and long, gains 1%.
- **Spatial width.** At single buffering, the first width doubling gives
  1.58–1.77× kernel speedup for the three dense networks and 1.26–1.30× for
  the two depthwise-separable ones; stride-1 3×3 convolutions alone speed up
  by 1.81–1.89×.
- **Partial-sum buffering.** At fixed width, ping-pong buffering reduces
  kernel time by 12–17% for the depthwise-separable networks and 2–9% for the
  dense ones, and speeds fused pointwise–depthwise launches by 1.28–1.30×.
- **Configuration.** A network's operator-class shares, profiled once on any
  evaluated target, decide whether added width pays; the decision held for
  each network when it was left out of the analysis.
- **Same board.** One AMD DPU core, with 1.5 times the arithmetic peak of the
  widest target P8-S, executes the dense networks 1.94–2.08× faster than P8-S
  and the depthwise-separable ones 1.12–1.43× faster. cgra4ml runs three of
  the five networks and spends 98–99% of its inference time on the Arm
  processor.

The [profiling and stall-tracing tools](https://github.com/mokweri/DeepTile/tree/main/scripts/profiling)
measure per-layer latency on your own targets.

## Citation

If you use DeepTile in your work, please cite the paper:

```bibtex
@article{mogaka2026deeptile,
  author  = {Mogaka, Obed M. and Forsberg, H{\aa}kan and Daneshtalab, Masoud},
  title   = {{DeepTile}: Reusable {INT8} {CNN} Inference with Fixed {FPGA}
             Hardware and Target-Aware Software},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3768414}
}
```

The [README](https://github.com/mokweri/DeepTile#citation) also gives the
Zenodo records of the software release and its models, run records and
baseline scripts.

If your work also uses FixQuant to quantize and export models, please cite the
FixQuant paper as well:

```bibtex
@inproceedings{mogaka2025fixquant,
  author    = {Mogaka, Obed M. and Forsberg, H{\aa}kan and Daneshtalab, Masoud},
  title     = {Bridging Quantization and Deployment: A Fixed-Point Workflow for
               {FPGA} Accelerators},
  booktitle = {2025 IEEE 28th International Symposium on Design and Diagnostics
               of Electronic Circuits and Systems (DDECS)},
  pages     = {123--126},
  year      = {2025},
  publisher = {IEEE},
  doi       = {10.1109/DDECS63720.2025.11006791}
}
```

DeepTile is licensed under the Apache License 2.0. The
[FixQuant](https://github.com/mokweri/FixQuantTool) submodule is a separate
project and retains its own license.
