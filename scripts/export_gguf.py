"""Export an OS1 adapter to a single GGUF file for CPU serving with llama.cpp.

Steps: merge the LoRA adapter into its base model, convert with llama.cpp's
convert_hf_to_gguf.py, optionally quantize with llama-quantize, and put the tokenizer files
(and the calibration file) next to the .gguf, which is where the gguf backend looks for them.

    git clone --depth 1 https://github.com/ggml-org/llama.cpp
    pip install gguf sentencepiece protobuf     # not llama.cpp's requirements file: it downgrades transformers
    python scripts/export_gguf.py --base Qwen/Qwen2.5-1.5B-Instruct \
        --adapter results/os1-v1-results/runs/os1-v1/adapter --llama-cpp llama.cpp \
        --outtype q8_0 --calibration calib/os1-v1-policy-clean.json --out gguf/os1-v1

    # 4-bit (smaller, faster, slightly less exact): build llama-quantize first
    #   cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build --target llama-quantize -j
    python scripts/export_gguf.py ... --quantize Q4_K_M --quantize-bin llama.cpp/build/bin/llama-quantize

Merging needs the base model in float16 in RAM: about 3.5 GB for 1.5B and 7 GB for 3B, so
export the 3B model on Kaggle or a machine with 16 GB; the exported file then runs on 8 GB.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
                   "vocab.json", "merges.txt", "added_tokens.json")


def merge(base: str, adapter: str, dest: Path, dtype: str = "float16") -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lm = AutoModelForCausalLM.from_pretrained(base, dtype=getattr(torch, dtype))
    merged = PeftModel.from_pretrained(lm, adapter).merge_and_unload()
    merged.save_pretrained(dest)
    tok_src = adapter if (Path(adapter) / "tokenizer_config.json").exists() else base  # hub ids: base tokenizer
    AutoTokenizer.from_pretrained(tok_src).save_pretrained(dest)


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def export(base: str, adapter: str, out: str | Path, outtype: str = "q8_0", llama_cpp: str | None = None,
           converter: str | None = None, quantize: str | None = None, quantize_bin: str | None = None,
           calibration: str | None = None, name: str | None = None, merge_dtype: str = "float16") -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    conv = [sys.executable, converter] if converter else \
        [sys.executable, str(Path(llama_cpp or "llama.cpp") / "convert_hf_to_gguf.py")]
    if not converter and not Path(conv[1]).is_file():
        raise FileNotFoundError(f"{conv[1]} not found - pass --llama-cpp <llama.cpp checkout>")
    if quantize and not (quantize_bin and Path(quantize_bin).is_file()):
        raise FileNotFoundError("--quantize needs --quantize-bin pointing at a built llama-quantize")
    name = name or Path(out).name
    with tempfile.TemporaryDirectory() as tmp:
        merged = Path(tmp) / "merged"
        merge(base, adapter, merged, merge_dtype)
        if quantize:
            f16 = Path(tmp) / f"{name}-f16.gguf"
            run(conv + [str(merged), "--outtype", "f16", "--outfile", str(f16)])
            final = out / f"{name}-{quantize.lower()}.gguf"
            run([quantize_bin, str(f16), str(final), quantize])
        else:
            final = out / f"{name}-{outtype}.gguf"
            run(conv + [str(merged), "--outtype", outtype, "--outfile", str(final)])
        for f in TOKENIZER_FILES:
            if (merged / f).exists():
                shutil.copy2(merged / f, out / f)
    if calibration:
        shutil.copyfile(calibration, out / "calibration.json")
    return final


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="base model the adapter was trained on")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True, help="output folder (gets the .gguf, tokenizer files, calibration)")
    ap.add_argument("--outtype", default="q8_0", choices=["q8_0", "f16", "bf16", "f32"],
                    help="converter output type when not quantizing further (default q8_0)")
    ap.add_argument("--llama-cpp", default="llama.cpp", help="path to a llama.cpp checkout")
    ap.add_argument("--converter", default=None, help="explicit path to convert_hf_to_gguf.py (overrides --llama-cpp)")
    ap.add_argument("--quantize", default=None, help="e.g. Q4_K_M or Q5_K_M (needs --quantize-bin)")
    ap.add_argument("--quantize-bin", default=None)
    ap.add_argument("--calibration", default=None, help="copy this calibration file next to the model")
    ap.add_argument("--name", default=None, help="file name stem (default: the output folder's name)")
    ap.add_argument("--merge-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    a = ap.parse_args(argv)
    final = export(a.base, a.adapter, a.out, a.outtype, a.llama_cpp, a.converter, a.quantize, a.quantize_bin,
                   a.calibration, a.name, a.merge_dtype)
    print(f"wrote {final} ({final.stat().st_size / 1e9:.2f} GB)")
    print(f"serve: python -m os1.server --backend gguf --model {final}"
          + (f" --calibration {Path(a.out) / 'calibration.json'}" if a.calibration else ""))


if __name__ == "__main__":
    main()
