"""Local SD2 VAE loader, run in FP32."""
import torch


def load_autoencoder(directory, config, device):
    import safetensors.torch  # required by the installed diffusers release
    from diffusers import AutoencoderKL

    options = dict(torch_dtype=torch.float32, use_safetensors=True,
                   local_files_only=True, low_cpu_mem_usage=False)
    if not config.startswith("SDXL"):
        options["variant"] = "fp16"
    ae = AutoencoderKL.from_pretrained(str(directory), **options)
    return ae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
