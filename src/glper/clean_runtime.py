"""Frozen GLPER pair: one shared first pass, one serial second pass, no fitted data access."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import sys


METHODS = ("SYNC_SINGLE", "DOUBLE_LOCAL")
HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
if not (RUNTIME / "r44_models.py").is_file():
    RUNTIME = HERE / "payload" / "runtime"


def package_versions():
    result = {"python": sys.version.split()[0]}
    for distribution, module in (
        ("torch", "torch"), ("torchvision", "torchvision"), ("numpy", "numpy"),
        ("Pillow", "PIL"), ("diffusers", "diffusers"), ("safetensors", "safetensors"),
        ("lpips", "lpips"),
    ):
        try:
            result[distribution] = metadata.version(distribution)
        except (metadata.PackageNotFoundError, OSError, ValueError):
            result[distribution] = str(getattr(sys.modules.get(module), "__version__", "unknown"))
    return result


def predict(image_path, model_root, view="native", seed=42, device="cuda", methods=METHODS):
    """Run the archived R44 measurement and readouts against explicitly staged assets."""
    methods = (methods,) if isinstance(methods, str) else tuple(methods)
    if not methods or len(set(methods)) != len(methods) or not set(methods).issubset(METHODS):
        raise ValueError(f"Choose one or both frozen readouts: {METHODS}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(RUNTIME))
    from PIL import Image
    import torch
    import lpips
    import r44_models as archived

    archived._use_bundled_scripts()
    import aeroblade13_bridge_maps as bridge
    import aeroblade27_data as data
    import aeroblade27_fit as fit
    import aeroblade32_numerics as numerics

    root = Path(model_root).resolve()
    ck = root / "checkpoints"
    sd2 = ck / "sd2_base"
    resources = {
        "sd2_config": sd2 / "config.json",
        "sd2_vae": sd2 / "diffusion_pytorch_model.fp16.safetensors",
        "vgg16": ck / "vgg16-397923af.pth",
        "lpips_vgg_v01": ck / "lpips_v0.1_vgg.pth",
        **{m: archived._head_path(root, m, seed) for m in methods},
    }
    for path in resources.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing staged resource: {path}")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected Python environment.")

    class LocalPair(archived.FrozenModels):
        """Only resource binding differs from R44; extraction and scoring are inherited."""
        def __init__(self):
            self.root, self.device = root, torch.device(device)
            self.family, self.seeds = "glper", (seed,)
            self.data = data
            self.numeric_settings = numerics.configure()["applied"]
            self.ae = self.metric = self.visual = None
            self.heads, self.saved, self.thresholds = {}, {}, {seed: {}}
            for method in methods:
                checkpoint = archived._saved(root, method, seed)
                head = fit.make_model(method, seed)
                head.load_state_dict(checkpoint["state_dict"], strict=True)
                self.heads[method, seed] = head.to(self.device).eval().requires_grad_(False)
                self.saved[method, seed] = {"normalization": checkpoint["normalization"]}
                self.thresholds[seed][method] = float(checkpoint["threshold"])
            self.ae = bridge.load_autoencoder(sd2, "SD2_NATIVE", self.device)
            # LPIPS uses torchvision's VGG loader. Point its only hub checkpoint
            # location to this package. Pass the metric's linear weights explicitly.
            torch.hub.set_dir(str(root))
            self.metric = lpips.LPIPS(
                net="vgg", version="0.1", model_path=str(resources["lpips_vgg_v01"]),
                verbose=False,
            ).to(device=self.device, dtype=torch.float32).eval().requires_grad_(False)
            if any(p.dtype != torch.float32 for net in (self.ae, self.metric) for p in net.parameters()):
                raise RuntimeError("The frozen reconstruction and perceptual backbones must both use FP32.")

    with Image.open(image_path) as source:
        original_size = list(source.size)
        image = source.convert("RGB")
    with image:
        if view == "standardized":
            prepared = data.standardize_image(image)
        elif view == "native":
            prepared = image
        else:
            raise ValueError(f"Unknown input view: {view}")
        try:
            archived.geometry(prepared.size)
            model = LocalPair()
            try:
                # score_all takes one VAE sample from x0, then another from x1
                # using the same CPU generator. E1 and VGG(x1) are reused.
                measured = model.score_all(prepared, methods=methods)
                geometry = measured["geometry"]
                records = {}
                for method in methods:
                    score = measured["scores"][str(seed)][method]
                    threshold = model.thresholds[seed][method]
                    records[method] = {
                        "score": score, "threshold": threshold,
                        "decision": int(score > threshold),
                    }
                numeric_settings = model.numeric_settings
            finally:
                model.close()
        finally:
            if prepared is not image:
                prepared.close()
    return {
        "models": records, "geometry": geometry, "source_size_wh": original_size,
        "view": view, "seed": seed, "posterior_cpu_seed": 1,
        "reconstruction_inputs": (["original_float_rgb", "first_reconstruction_float_rgb"]
                                  if "DOUBLE_LOCAL" in methods else ["original_float_rgb"]),
        "device": device, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(torch.device(device)) if torch.device(device).type == "cuda" else None,
        "numeric_settings": numeric_settings, "versions": package_versions(),
        "resources_relative_to_model_root": {k: p.relative_to(root).as_posix() for k, p in resources.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--view", choices=("native", "standardized"), default="native")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--mode", choices=("both", *METHODS), default="both")
    args = parser.parse_args()
    methods = METHODS if args.mode == "both" else (args.mode,)
    result = predict(args.image, args.model_root, args.view, args.seed, args.device, methods)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for method, record in result["models"].items():
        print(f"{method}: logit {record['score']:.9f}, threshold {record['threshold']:.9f}, "
              f"decision {record['decision']}")


if __name__ == "__main__":
    main()
