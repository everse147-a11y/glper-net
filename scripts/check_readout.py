"""Replay the two learned heads on deterministic error fields. No backbone weights required."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("SYNC_SINGLE", "DOUBLE_LOCAL")


def measure(model_root, runtime_dir):
    # Imports are intentionally shared with the live inference path.
    sys.path.insert(0, str(runtime_dir))
    import r44_models as runtime
    runtime._use_bundled_scripts()
    import aeroblade27_data as measurement
    import aeroblade27_fit as fitting
    import aeroblade32_numerics as numerics
    import numpy as np
    import torch

    numerics.configure()
    m = runtime.FrozenModels.__new__(runtime.FrozenModels)
    m.device, m.seeds = torch.device("cpu"), (42, 43, 44)
    m.heads, m.saved = {}, {}
    for seed in m.seeds:
        for method in METHODS:
            saved = runtime._saved(model_root, method, seed)
            head = fitting.make_model(method, seed)
            head.load_state_dict(saved["state_dict"], strict=True)
            m.heads[method, seed] = head.eval().requires_grad_(False)
            m.saved[method, seed] = {"normalization":saved["normalization"]}
    out = {}
    for width,height in ((256,256), (643,497), (1024,1024)):
        y,x = np.indices((height//2,width//2), dtype=np.int64)
        e1 = ((7*y + 19*x + (x*y)%41) % 137).astype(np.float32) / 4096
        e2 = ((13*y + 11*x + (x*y)%29) % 97).astype(np.float32) / 4096
        p1,p2 = (measurement.crop_error_regions(v) for v in (e1,e2))
        stats = measurement.distribution_features(p1,-float(e1.mean(dtype=np.float32)))
        context = {"owner":id(m), "raw":{"p1":p1[None],"p2":p2[None],"stats1":stats[None]}}
        inputs = {"p1":p1,"p2":p2,"stats1":stats}
        out[f"{width}x{height}"] = {
            "geometry":runtime.geometry((width,height),e1.shape),
            "features_sha256":{k:hashlib.sha256(v.astype("<f4",copy=False).tobytes()).hexdigest() for k,v in inputs.items()},
            "scores":m._readout(context,METHODS),
        }
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root",type=Path,default=ROOT)
    args=parser.parse_args()
    baseline=json.loads((ROOT/"verification"/"readout_cpu_reference.json").read_text(encoding="utf-8"))
    measured=measure(args.model_root,ROOT/"src"/"glper"/"runtime")
    for dims,item in measured.items():
        target=baseline["cases"][dims]
        if item["geometry"] != target["geometry"] or item["features_sha256"] != target["features_sha256"]:
            raise SystemExit(f"{dims}: geometry or window/statistic inputs differ")
        for seed,methods in item["scores"].items():
            for method,value in methods.items():
                expected=target["scores"][seed][method]
                if not math.isclose(value,expected,abs_tol=1e-5,rel_tol=1e-5):
                    raise SystemExit(f"{dims}, seed {seed}, {method}: {value} != {expected}")
    print("Passed: three window geometries, their statistics, and 18 frozen-head logits.")


if __name__=="__main__":
    main()
