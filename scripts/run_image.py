"""Run the frozen single-pass and/or serial two-pass GLPER-Net readouts from pixels."""
import argparse
import json
import math
from pathlib import Path
import sys

from check_resources import ROOT, METHODS, check, sha256

EXAMPLE = ROOT / "examples" / "bedroom_000000000632.jpg"
REFERENCE = ROOT / "verification" / "reference.json"


def compare_to_reference(observation, reference):
    if (observation["view"], observation["seed"]) != (reference["view"], reference["seed"]):
        raise ValueError("The observed view or readout seed does not match the reference.")
    rows = {}
    for method in METHODS:
        target, actual = reference["models"][method], observation["models"][method]
        logit = actual["score"]
        delta = abs(logit - target["score"])
        limit = 0.0005 + 0.00005 * abs(target["score"])
        rows[method] = {
            "reference_score": target["score"],
            "absolute_score_difference": delta,
            "allowed_absolute_difference": limit,
            "passed": (math.isfinite(logit) and delta <= limit
                       and actual["threshold"] == target["threshold"]
                       and actual["decision"] == target["decision"] == int(logit > actual["threshold"])),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=EXAMPLE)
    parser.add_argument("--model-root", type=Path, default=ROOT,
                        help="Directory containing checkpoints/ (default: this repository)")
    parser.add_argument("--mode", choices=("both", *METHODS), default="both")
    parser.add_argument("--view", choices=("native", "standardized"), default="native")
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "prediction.json")
    parser.add_argument("--verify", action="store_true", help="Check both scores of the native seed-42 reference JPEG")
    args = parser.parse_args()
    methods = METHODS if args.mode == "both" else (args.mode,)
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if args.verify:
        if (args.mode, args.view, args.seed) != ("both", "native", 42):
            parser.error("--verify requires --mode both --view native --seed 42")
        reference = json.loads(REFERENCE.read_text(encoding="utf-8-sig"))
        if sha256(args.image) != reference["image_sha256"]:
            parser.error("--verify expects the released, unmodified bedroom JPEG. For other images omit --verify.")
        problems = check(args.model_root, (args.seed,), methods)
        if problems:
            parser.exit(2, "\n".join(problems)+"\n")

    sys.path.insert(0, str(ROOT / "src"))
    from glper.clean_runtime import predict
    result = predict(args.image, args.model_root, args.view, args.seed, args.device, methods)
    result["image_sha256"] = sha256(args.image)
    for method, row in result["models"].items():
        label = "generated" if row["decision"] else "real"
        print(f"{method}: logit {row['score']:.9f}, threshold {row['threshold']:.9f}, {label}")
    if args.verify:
        result["comparison"] = compare_to_reference(result, reference)
        ok = all(r["passed"] for r in result["comparison"].values())
        result["status"] = "passed_single_and_serial_from_pixels" if ok else "reference_score_mismatch"
    else:
        result["status"] = "scored"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{result['status']}\nOutput: {args.output}")
    if result["status"] == "reference_score_mismatch":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
