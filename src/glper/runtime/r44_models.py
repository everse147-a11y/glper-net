"""Frozen reconstruction and scoring paths. Checkpoints use a flat public layout."""
import gc
from pathlib import Path
import sys
import numpy as np
import torch

METHODS = GLPER_METHODS = ("SYNC_SINGLE", "DOUBLE_LOCAL")
ARCHIVED = {m: m for m in METHODS}
PARAMETERS = {"SYNC_SINGLE": 6179, "DOUBLE_LOCAL": 6252}

def _head_path(root, method, seed):
    return Path(root) / "checkpoints" / f"{method}_seed{seed}.pt"


def _use_bundled_scripts():
    path = str(Path(__file__).resolve().parent / "legacy")
    if path not in sys.path:
        sys.path.insert(0, path)


def _saved(root, method, seed):
    path = _head_path(root, method, seed)
    value = torch.load(path, map_location="cpu", weights_only=True)
    identity = (value.get("method"), int(value.get("seed", -1)), value.get("status"))
    if identity != (ARCHIVED[method], seed, "completed"):
        raise ValueError(f"冻结检测头身份或完成状态不符：{path}")
    if int(value["trainable_parameters"]) != PARAMETERS[method]:
        raise ValueError(f"冻结检测头参数量不符：{path}")
    if method != "CLIP_LINEAR" and int(value["budget_steps"]) != 4000:
        raise ValueError(f"GLPER 检测头并非原4000步协议：{path}")
    if not np.isfinite(float(value["threshold"])):
        raise ValueError(f"冻结检测头门槛非有限：{path}")
    return value


def geometry(input_size, error_shape=None):
    """Actual input/map dimensions and unique union coverage of the 48 windows."""
    width, height = map(int, input_size)
    mh, mw = map(int, error_shape if error_shape is not None else (height // 2, width // 2))
    if (mh, mw) != (height // 2, width // 2) or min(mh, mw) < 32:
        raise ValueError(f"输入图与VGG误差图尺寸不符或短边不足64：{input_size}/{(mh, mw)}")
    ys = np.rint(np.linspace(0, mh - 32, 6)).astype(int)
    xs = np.rint(np.linspace(0, mw - 32, 8)).astype(int)

    def covered(starts):
        end, total = -1, 0
        for start in starts:
            total += max(0, int(start) + 32 - max(int(start), end))
            end = max(end, int(start) + 32)
        return total

    pixels = covered(ys) * covered(xs)
    return dict(input_width=width, input_height=height, error_width=mw, error_height=mh,
                map_width=mw, map_height=mh, window_count=48, window_edge=32,
                unique_pixels=pixels, map_pixels=mw * mh, unique_coverage_pct=100.0 * pixels / (mw * mh),
                coverage=pixels / (mw * mh), visits_per_covered_pixel=48 * 32 * 32 / pixels,
                grid_rows=6, grid_columns=8, pad_right=(-width) % 8, pad_bottom=(-height) % 8)


class FrozenModels:
    """Measurement and scoring methods retained from the validated implementation."""

    def _seeds(self, seeds):
        requested = self.seeds if seeds is None else tuple(int(s) for s in seeds)
        if not set(requested) <= set(self.seeds):
            raise ValueError("请求的种子尚未加载。")
        return requested

    @torch.inference_mode()
    def extract_first(self, image):
        if self.ae is None:
            raise RuntimeError("当前实例未加载 SD2/VGG。")
        d = self.data
        x0 = d.image_tensor(image, self.device)
        generator = torch.Generator(device="cpu").manual_seed(1)
        x1, _ = d.reconstruct_float(x0, self.ae, generator)
        f0, f1 = d.normalized_vgg(self.metric, x0), d.normalized_vgg(self.metric, x1)
        e1 = d.error_map(self.metric, f0, f1)
        del f0, x0
        p1 = d.crop_error_regions(e1)
        full1 = -float(np.mean(e1.numpy(), dtype=np.float32))
        stats1 = d.distribution_features(p1, full1)
        return dict(raw=dict(stats1=stats1[None], p1=p1[None]), x1=x1, f1=f1,
                    generator=generator, geometry=geometry(image.size, e1.shape), owner=id(self))

    def _context(self, context):
        if context.get("owner") != id(self):
            raise ValueError("首遍特征不属于当前模型实例。")

    @torch.inference_mode()
    def _readout(self, context, methods, seeds=None):
        self._context(context)
        raw = context["raw"]
        scores = {str(s): {} for s in self._seeds(seeds)}
        for s in self._seeds(seeds):
            for method in methods:
                normalization = self.saved[method, s]["normalization"]
                n = normalization["stats1"]
                stats = ((np.asarray(raw["stats1"], dtype=np.float64) - np.asarray(n["mean"])) /
                         np.asarray(n["scale"])).astype(np.float32)
                inputs = dict(s1=torch.from_numpy(stats).to(self.device))
                keys = () if method == "STATS_ONLY" else (("p1", "p2") if method == "DOUBLE_LOCAL" else ("p1",))
                for key in keys:
                    value = np.array(raw[key], dtype=np.float32, copy=True)
                    value -= normalization[key]["mean"]
                    value /= normalization[key]["scale"]
                    inputs[key] = torch.from_numpy(value).to(self.device)
                score = float(self.heads[method, s](**inputs).item())
                if not np.isfinite(score):
                    raise ArithmeticError(f"非有限检测分数：{method}/{s}")
                scores[str(s)][method] = score
        return scores

    def score_first(self, context, seeds=None, methods=("STATS_ONLY", "SYNC_SINGLE")):
        if not set(methods) <= {"STATS_ONLY", "SYNC_SINGLE"}:
            raise ValueError("首遍只支持 STATS_ONLY/SYNC_SINGLE。")
        return self._readout(context, methods, seeds)

    @torch.inference_mode()
    def complete_second(self, context, seeds=None):
        self._context(context)
        if "p2" not in context["raw"]:
            if context.get("x1") is None:
                raise RuntimeError("首遍已释放，不能继续第二遍。")
            d = self.data
            x2, _ = d.reconstruct_float(context["x1"], self.ae, context["generator"])
            f2 = d.normalized_vgg(self.metric, x2)
            e2 = d.error_map(self.metric, context["f1"], f2)
            context["raw"]["p2"] = d.crop_error_regions(e2)[None]
            self.release(context)
        return self._readout(context, ("DOUBLE_LOCAL",), seeds)

    @staticmethod
    def release(context):
        """Release per-request GPU tensors after an early exit or completed E2."""
        context["x1"] = context["f1"] = context["generator"] = None

    @torch.inference_mode()
    def score_all(self, image, methods=None):
        available = METHODS if self.family == "all" else (GLPER_METHODS if self.family == "glper" else ("CLIP_LINEAR",))
        methods = tuple(available if methods is None else methods)
        if len(set(methods)) != len(methods) or not set(methods) <= set(available):
            raise ValueError("所请求的方法重复或不属于当前已加载模型族。")
        scores = {str(s): {} for s in self.seeds}
        geo = geometry(image.size)
        glper = tuple(m for m in methods if m in GLPER_METHODS)
        if glper:
            context = self.extract_first(image)
            try:
                geo = context["geometry"]
                first_methods = tuple(m for m in glper if m != "DOUBLE_LOCAL")
                if first_methods:
                    first = self.score_first(context, methods=first_methods)
                    for s in scores:
                        scores[s].update(first[s])
                if "DOUBLE_LOCAL" in glper:
                    second = self.complete_second(context)
                    for s in scores:
                        scores[s].update(second[s])
            finally:
                self.release(context)
        if "CLIP_LINEAR" in methods:
            for s, value in self.clip(image).items():
                scores[str(s)]["CLIP_LINEAR"] = value
        if not all(np.isfinite(v) for branch in scores.values() for v in branch.values()):
            raise ArithmeticError("非有限推理分数。")
        return dict(scores=scores, geometry=geo)

    def close(self):
        self.ae = self.metric = self.visual = None
        self.heads.clear()
        self.saved.clear()
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
