"""Check the external backbones and frozen readouts against the pixel-run artifacts."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "configs" / "inference_assets.json"
METHODS = ("SYNC_SINGLE", "DOUBLE_LOCAL")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(root, seeds, methods=METHODS):
    files = json.loads(ASSETS.read_text(encoding="utf-8"))
    selected = {f"checkpoints/{method}_seed{seed}.pt" for method in methods for seed in seeds}
    problems = []
    for relative, record in files.items():
        if relative.endswith(".pt") and relative not in selected:
            continue
        path = root / relative
        if not path.is_file():
            problems.append(f"Missing: {path}")
        elif sha256(path) not in record["accepted_sha256"]:
            problems.append(f"Wrong SHA-256: {path}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=ROOT,
                        help="Directory containing checkpoints/ (default: this repository)")
    parser.add_argument("--seed", choices=("42", "43", "44", "all"), default="42")
    args = parser.parse_args()
    seeds = (42, 43, 44) if args.seed == "all" else (int(args.seed),)
    problems = check(args.model_root, seeds)
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Passed: four external model/config files and {2 * len(seeds)} frozen heads.")


if __name__ == "__main__":
    main()
