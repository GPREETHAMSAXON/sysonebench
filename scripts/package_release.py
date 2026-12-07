"""Assemble an OS1 adapter release folder (and optionally upload it to the Hugging Face Hub).

The folder gets: the adapter weights and tokenizer files, the model card as README.md, the runtime
calibration file as calibration.json, and the right LICENSE — the repo's Apache-2.0 text for an
Apache-2.0 card, otherwise the base model's own LICENSE downloaded from the Hub (the Qwen Research
License requires distributing a copy with derivative works).

    python scripts/package_release.py --card model_cards/os1-3b.md \
        --adapter results/os1-phase3-3B-results/runs/os1-3b/adapter \
        --calibration calib/os1-3b-policy-clean.json --out release/os1-3b

    # after `huggingface-cli login`; repos are created private unless --public
    python scripts/package_release.py ... --push your-name/os1-3b
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP = {"README.md", "training_args.bin"}  # peft's auto-generated card is replaced by ours


def front_matter(card: str) -> dict[str, str]:
    """Top-level `key: value` pairs of a model card's YAML header (lists are ignored)."""
    lines = card.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("model card must start with a YAML front-matter block (---)")
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return meta
        if line and not line.startswith((" ", "-")) and ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    raise ValueError("model card front matter is not closed with ---")


def fetch_base_license(base_model: str, dest: Path) -> None:
    from huggingface_hub import hf_hub_download

    shutil.copyfile(hf_hub_download(base_model, "LICENSE"), dest)


def package(card_path: str | Path, adapter: str | Path, calibration: str | Path | None, out: str | Path,
            license_fetcher=fetch_base_license) -> Path:
    card = Path(card_path).read_text(encoding="utf-8")
    meta = front_matter(card)
    adapter, out = Path(adapter), Path(out)
    cfg_path = adapter / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{adapter} has no adapter_config.json - is this the adapter folder?")
    base = json.loads(cfg_path.read_text(encoding="utf-8")).get("base_model_name_or_path", "")
    if meta.get("base_model") and base and base != meta["base_model"]:
        raise ValueError(f"adapter was trained on {base!r} but the card says {meta['base_model']!r}")

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in sorted(adapter.iterdir()):
        if f.is_file() and f.name not in SKIP:
            shutil.copy2(f, out / f.name)
    (out / "README.md").write_text(card, encoding="utf-8")
    if calibration:
        cal = json.loads(Path(calibration).read_text(encoding="utf-8"))
        if "entries" not in cal:
            raise ValueError(f"{calibration} is not an OS1 calibration file (no 'entries')")
        shutil.copyfile(calibration, out / "calibration.json")
    if meta.get("license") == "apache-2.0":
        shutil.copyfile(REPO_ROOT / "LICENSE", out / "LICENSE")
    else:
        license_fetcher(meta["base_model"], out / "LICENSE")
    return out


def push(folder: Path, repo_id: str, private: bool) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, commit_message="OS1 adapter release")
    return f"https://huggingface.co/{repo_id}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--card", required=True, help="model card markdown, e.g. model_cards/os1-3b.md")
    ap.add_argument("--adapter", required=True, help="folder with adapter_config.json")
    ap.add_argument("--calibration", default=None, help="runtime calibration file to ship as calibration.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", default=None, metavar="REPO_ID", help="upload to this Hub repo after packaging")
    ap.add_argument("--public", action="store_true", help="create the Hub repo public (default: private)")
    a = ap.parse_args(argv)
    out = package(a.card, a.adapter, a.calibration, a.out)
    total = sum(f.stat().st_size for f in out.iterdir())
    print(f"packaged {out}: {', '.join(sorted(f.name for f in out.iterdir()))} ({total / 1e6:.1f} MB)")
    if not a.calibration:
        print("note: no --calibration given; act will be null for every question", file=sys.stderr)
    if a.push:
        print("uploaded:", push(out, a.push, private=not a.public))


if __name__ == "__main__":
    main()
