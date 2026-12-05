# GLPER-Net

**Global–local perceptual-error readout and serial reconstruction for diffusion-generated image detection**  
Inference and evaluation artifacts · version 1.0.0

GLPER-Net reconstructs an image with a frozen Stable Diffusion 2-base autoencoder and compares the result with the input using VGG-based LPIPS. The **single-pass** detector reads nine statistics and 48 local windows from that error map. The **serial two-pass** detector feeds the first floating-point reconstruction back into the same autoencoder. Its global branch still reads the first error map; its local branch reads matching windows from both maps.

There are two ways to reproduce the results. To check numerical tables from the paper, start with the CPU command below. To run the detector on pixels, follow the model setup and try the included bedroom image.

## 1. Recalculate reported results on a CPU

From the directory containing this README, run with Python 3.11 or newer:

```console
python evaluation/replay.py --out replay-output
```

This uses the Python standard library and the supplied predictions and timing records. The expected result is **2,241 passing comparisons**. Inspect `replay-output/summary.json` for the outcome and `replay-output/checks.csv` for each comparison. Resampling intervals are provided as archived results. The timing check recomputes summaries of recorded requests; it does not measure the reader's hardware.

To trace a figure to its data, use the [table and figure guide](data/ARTIFACTS.md). For example, `data/r40/` contains the matched-capacity comparison behind the single-pass result, and `data/r42/` contains the external single, independent-repeat and serial comparison. The release provides frozen inference, fit and split records, and numerical replay. Re-fitting from the original pixels would additionally require the source datasets and a training workflow.

## 2. Set up inference

The reference pixel run used Windows x64, Python 3.11.17, an NVIDIA GeForce RTX 5090 D v2, PyTorch 2.14.1 with CUDA 13.0 and TorchVision 0.29.1. Use a Python 3.11 environment for the pinned pixel workflow. These PowerShell commands use the environment's interpreter explicitly:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 torchvision==0.29.1
& .\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
```

The measured versions and numerical settings are in [configs/environment_5090.json](configs/environment_5090.json). Use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to select a build appropriate to a different machine. The reference check below reports how closely that machine reproduces the logits.

**The trained GLPER heads are included.** Obtain the four external measurement files and put them at the following paths, relative to this README. Create the `checkpoints/sd2_base` subdirectory. The links point to the individual files:

| Save as | Download |
| --- | --- |
| `checkpoints/sd2_base/config.json` | [SD2-base VAE configuration](https://huggingface.co/sd2-community/stable-diffusion-2-base/resolve/f5bc1bd97485577aa0b946fa8a9004e2ec147402/vae/config.json?download=true) |
| `checkpoints/sd2_base/diffusion_pytorch_model.fp16.safetensors` | [SD2-base VAE weights, 167 MB](https://huggingface.co/sd2-community/stable-diffusion-2-base/resolve/f5bc1bd97485577aa0b946fa8a9004e2ec147402/vae/diffusion_pytorch_model.fp16.safetensors?download=true) |
| `checkpoints/vgg16-397923af.pth` | [TorchVision VGG16 weights, 553 MB](https://download.pytorch.org/models/vgg16-397923af.pth) |
| `checkpoints/lpips_v0.1_vgg.pth` | [LPIPS v0.1 VGG calibration weights, 7 KB](https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/082bb24f84c091ea94de2867d34c4544f68e0963/lpips/weights/v0.1/vgg.pth) |

The VAE file is distributed in FP16; the measured reconstruction and perceptual networks run in FP32. The VAE, rather than a text-to-image pipeline, is sufficient. Check the files, then score the reference JPEG:

```powershell
& .\.venv\Scripts\python.exe scripts/check_resources.py --seed all
& .\.venv\Scripts\python.exe scripts/run_image.py --verify
```

### Expected bedroom result

The example is a DRCT-2M SDXL-generated bedroom (ID `000000000632`), decoded at its native 1024 × 1024 resolution. Both heads below were fitted with seed 42. The CPU posterior sampler starts at seed 1 for the image; the second reconstruction uses the next draw.

| Readout | Reference logit | Frozen threshold | Decision |
| --- | ---: | ---: | --- |
| Single pass (`SYNC_SINGLE`) | 5.248829842 | 0.144154787 | generated |
| Forced serial two-pass (`DOUBLE_LOCAL`) | 6.239920616 | −0.063334048 | generated |

The original clean-directory pixel run on the 5090 matched both archived logits exactly. The command reads the JPEG, computes the scores and writes `outputs/prediction.json`. A passing replay prints `passed_single_and_serial_from_pixels`. It requires identical thresholds and decisions and checks each logit against the reference using the recorded tolerance, `0.0005 + 0.00005 × |reference logit|`. See the [observed values](verification/observed.json) and [score comparison](verification/score_comparison.csv). The bedroom lies outside the published review band: a selective run would stop after one pass. Forcing both paths here lets a reader check both scores on one image.

For a different image, omit `--verify`. The output reports raw logits; a score above the selected head's frozen threshold predicts generated. It also reports the actual input and map geometry. Examples:

```powershell
& .\.venv\Scripts\python.exe scripts/run_image.py --image "my-image.jpg" --mode SYNC_SINGLE --output outputs/single.json
& .\.venv\Scripts\python.exe scripts/run_image.py --image "my-image.jpg" --mode both --output outputs/both.json
```

`--view native` retains decoded dimensions and needs a short side of at least 64 pixels. `--view standardized` requires a short side of at least 256 pixels and applies a central 256 × 256 crop with JPEG95 encoding and decoding. The readout samples 6 × 8 windows of 32 × 32 map values in both views. The standardized map is 128 × 128; the native bedroom map is 512 × 512. These inputs yield different window coverage.

## 3. Check the readout without downloading the measurement networks

In the inference environment, run:

```powershell
& .\.venv\Scripts\python.exe scripts/check_readout.py
```

This CPU check starts from deterministic error fields at three input geometries. It checks window extraction and 18 logits across two heads and three fitted seeds. It is useful for isolating a readout problem from a backbone setup problem. The [inference provenance record](verification/inference_code_provenance.json) identifies the code used for the archived pixel check and the pieces retained in this release.

## 4. Files, attribution and reuse

| Path | Contents |
| --- | --- |
| [checkpoints/index.csv](checkpoints/index.csv) | 21 fitted heads across seven families, seeds 42–44, with selection steps, thresholds, parameter counts and digests. The pixel entry point supports the single-pass and serial heads. |
| [data/ARTIFACTS.md](data/ARTIFACTS.md) | Result tables, split identifiers, protocol records and mapping to the paper. |
| [configs/inference_assets.json](configs/inference_assets.json) | Expected digests for the four external files and six core fitted heads. |
| [verification/](verification/) | Historical pixel check, public readout reference and CPU result checks. |
| [THIRD_PARTY.md](THIRD_PARTY.md) | Source datasets, model files, paper links and attribution for the included image. |

Original project code and documentation are licensed under **MIT**. The authors’ fitted heads and derived numerical results are licensed under **CC BY 4.0**. When reusing the latter, credit the GLPER-Net contributors and this release, link the license and indicate changes. The bedroom JPEG retains the DRCT-2M publisher's **Apache 2.0** terms. See [LICENSING.md](LICENSING.md) for the file-level scope.
