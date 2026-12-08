"""Fetch CUAD, ACORD, and ContractNLI datasets from Hugging Face."""

import os
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import load_dataset
from huggingface_hub import hf_hub_download


RAW_DIR = Path("data/raw")


def fetch_all() -> None:
    """Download and cache CUAD, ACORD, and ContractNLI splits to data/raw."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    datasets_to_fetch = {
        "cuad": "chenghao/cuad_qa",
        "contract_nli": "presencesw/contract-nli",
    }

    for local_name, hf_id in datasets_to_fetch.items():
        print(f"\n=== Loading {local_name} ({hf_id}) ===")
        ds = load_dataset(hf_id)
        out_path = RAW_DIR / local_name
        ds.save_to_disk(str(out_path))
        print(f"Saved to {out_path}")
        for split_name, split_ds in ds.items():
            print(f"  Split '{split_name}': {len(split_ds)} rows | columns: {split_ds.column_names}")

    # ACORD is distributed on Hugging Face as 'ACORD Dataset & ReadMe.zip'
    acord_id = "theatticusproject/acord"
    print(f"\n=== Loading acord ({acord_id}) ===")
    try:
        zip_path = hf_hub_download(
            repo_id=acord_id,
            filename="ACORD Dataset & ReadMe.zip",
            repo_type="dataset",
        )
        out_dir = RAW_DIR / "acord"
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if member.endswith((".jsonl", ".tsv")):
                    rel = Path(member).relative_to("ACORD Dataset & ReadMe (external)")
                    dest = out_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, dest.open("wb") as dst:
                        dst.write(src.read())
        print(f"  Extracted ACORD files to {out_dir}")
    except Exception as exc:
        print(f"  Could not load {acord_id}: {exc}")


if __name__ == "__main__":
    fetch_all()
