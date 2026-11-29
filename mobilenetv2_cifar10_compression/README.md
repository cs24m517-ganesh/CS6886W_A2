# MobileNetV2 on CIFAR-10: Custom Weight & Activation Compression

This project trains a MobileNetV2 baseline on CIFAR-10 and evaluates
custom uniform quantization of model weights and intermediate
activations at multiple bit-widths. It is designed to run in Google
Colab.

## Implementation and memory measurement

The project includes:

-   Custom affine quantization using integer codes, scale and
    zero-point.
-   Custom bit-packing for weight-payload accounting.
-   Quantize/dequantize activation hooks.
-   Explicit accounting for per-tensor metadata.
-   A separate persistent packed-weight reference experiment.

**Important distinction:** The standard quantization evaluation uses
quantize/dequantize simulation in floating-point PyTorch. Standard
PyTorch convolution and linear operators still execute with FP32
tensors. Therefore, the packed-byte figures from this path are
packed-representation estimates; they do not prove an equivalent
reduction in runtime RAM or VRAM.

The activation hooks observe leaf-module outputs and simulate
quantization, then return dequantized FP32 tensors. The activation
measurement is the largest observed leaf-module output for one batch. It
is not the full allocator peak or the sum of all simultaneously live
activations, and must not be described as total peak VRAM.

## Google Colab setup

1.  Open a new Google Colab notebook.
2.  Select **Runtime → Change runtime type → T4 GPU**.
3.  Upload and extract this project, or clone your GitHub repository.
4.  Install dependencies:

``` bash
!pip install -r requirements.txt
```

## Train the baseline

Run:

``` bash
!python src/train.py --epochs 30 --batch_size 128 --lr 0.05 --output_dir outputs
```

The training script saves the baseline checkpoint and training history
under `outputs/`.

## Run one quantization configuration

The checkpoint argument is required:

``` bash
!PYTHONPATH=src python src/evaluate.py --checkpoint outputs/baseline_best.pt --weight_bits 8 --activation_bits 8 --output outputs/compression_8w8a.json
```

The script writes evaluation metrics and storage estimates to the
specified JSON file.

## Run the eight-configuration sweep

``` bash
!PYTHONPATH=src python src/sweep.py --checkpoint outputs/baseline_best.pt --wandb
```

Before using `--wandb`, authenticate in the notebook:

``` python
import wandb
wandb.login()
```

If W&B logging is not needed, omit `--wandb`. The sweep results are then
written to `outputs/sweep_results.json`.

## Persistent packed-weight experiment

The separate reference implementation in `src/packed_inference.py`
stores Conv2d and Linear weights in persistent bit-packed buffers using
4-, 6- or 8-bit codes. During each forward pass, the codes are unpacked
and dequantized into temporary FP32 tensors for standard PyTorch
operations. Biases and BatchNorm parameters and buffers remain FP32.

This experiment demonstrates a smaller **persistent model-storage
footprint**. It is not a native low-bit execution kernel, and temporary
FP32 tensors can affect peak runtime memory. The activation hooks remain
a quantize/dequantize simulation; they do not retain activations in
packed form between operators.

Run the memory comparison in the runtime containing your trained
checkpoint. By default, the script measures up to 20 test batches:

``` bash
!PYTHONPATH=src python src/measure_packed_memory.py \
  --checkpoint outputs/baseline_best.pt \
  --weight_bits 8 \
  --batch_size 128 \
  --max_batches 20 \
  --output outputs/packed_memory_report.json
```

Use `--max_batches 0` to evaluate the full test set. To compare weight
bit-widths, run the command separately with `--weight_bits 4`, `6` and
`8`.

The script reports persistent parameter-plus-buffer storage separately
from measured CPU RSS and CUDA peak allocated/reserved memory. For a
fair comparison, use the same device, batch size and number of batches
for the FP32 and packed runs. Save the JSON outputs and report only
values measured on your target hardware.

## Measured 8-bit packed-weight result

The following result was measured on an NVIDIA Tesla T4 using 2,560
samples (20 batches of 128):

  Metric                                   FP32 baseline   8-bit packed weights
  -------------------------------------- --------------- ----------------------
  Persistent model storage                      8.66 MiB               2.36 MiB
  Persistent storage compression ratio                1×                  3.67×
  Accuracy on measured samples                    89.84%                 89.57%
  CUDA peak allocated memory                  122.37 MiB             116.14 MiB
  CUDA peak reserved memory                      174 MiB                176 MiB
  CPU peak RSS                               1542.59 MiB            1672.34 MiB

Persistent model storage was reduced by approximately 72.7% in this
experiment. This is a persistent-storage comparison, not evidence of a
3.67× reduction in runtime GPU memory. The accuracy figures are measured
on 2,560 samples, not the complete CIFAR-10 test set. CPU RSS and CUDA
reserved memory did not decrease in this measurement.

## Limitations

-   The standard quantization sweep uses floating-point
    quantize/dequantize simulation; it does not execute standard PyTorch
    operators on packed low-bit tensors.
-   The persistent packed-weight reference path reduces persistent model
    storage, but unpacks weights to temporary FP32 tensors for
    computation.
-   This reference implementation does not provide a packed activation
    execution kernel. Do not claim actual activation RAM/VRAM savings
    from the activation hooks.
-   True end-to-end low-bit runtime memory reduction requires operators
    or custom kernels that consume packed weights and activations
    directly.
-   In the current `train.py` pipeline, the test loader is used for
    per-epoch checkpoint selection. Therefore, the test set is not an
    untouched final evaluation set. For a rigorous new experiment,
    create a separate validation split, select the checkpoint using
    validation accuracy, and evaluate the test set only once at the end.
    Existing results should be described as results from the current
    pipeline.

## Reproducibility and environment

Default random seed: `42`. The training script records its arguments and
history. The model uses `width_mult=1.0` by default. The torchvision
MobileNetV2 implementation uses `BatchNorm2d` with its standard defaults
(`eps=1e-5`, `momentum=0.1`, `affine=True`, and
`track_running_stats=True`); this project does not pass custom BatchNorm
settings.

Record the exact runtime package versions and hardware for each
experiment:

``` bash
python --version
python -m pip freeze
python -c "import torch, torchvision, numpy; print(torch.__version__, torchvision.__version__, numpy.__version__)"
```

The confirmed experiment environment was:

-   GPU: NVIDIA Tesla T4
-   Python: 3.13.16
-   PyTorch: 2.14.1+cu130
-   torchvision: 0.29.1+cu130
-   NumPy: 2.4.6
-   CUDA available: `True`

Also record the GPU model, training command and training duration.
Results can vary with software versions, hardware and random seeds.

## Repository contents

Keep the source code modular, with separate files for model
construction, data preparation, training, compression, evaluation,
sweeps and packed-weight measurement. Include the trained-checkpoint
instructions needed to run the evaluation commands above.
