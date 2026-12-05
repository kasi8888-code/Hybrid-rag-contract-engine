"""Fetch CUAD, ACORD, and ContractNLI datasets from Hugging Face."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import get_dataset_config_names, load_dataset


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

    # ACORD may have multiple configs (e.g., corpus, queries, qrels)
    acord_id = "theatticusproject/acord"
    print(f"\n=== Loading acord ({acord_id}) ===")
    try:
        configs = get_dataset_config_names(acord_id)
        print(f"  Available configs: {configs}")
        for cfg in configs:
            ds = load_dataset(acord_id, cfg)
            out_path = RAW_DIR / "acord" / cfg
            ds.save_to_disk(str(out_path))
            print(f"  Saved config '{cfg}' to {out_path}")
            for split_name, split_ds in ds.items():
                print(f"    Split '{split_name}': {len(split_ds)} rows | columns: {split_ds.column_names}")
    except Exception as exc:
        print(f"  Could not load {acord_id}: {exc}")


if __name__ == "__main__":
    fetch_all()
