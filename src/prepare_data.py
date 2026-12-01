"""Download official 2.18 GB PlantVillage archive + split lists and extract color photos.

Uses Hugging Face Hub instead of old custom load_dataset script (newer datasets may not
allow Python dataset scripts). Preserves official leaf-group-aware train/test lists.
"""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

REPO = "mohanty/PlantVillage"


def canonical(path):
    p = str(path).replace("\\", "/").lstrip("./")
    marker = "raw/color/"
    pos = p.lower().find(marker)
    return p[pos:] if pos >= 0 else ""


def leaf_id_for(rel, leaf_map):
    name = Path(rel).name
    ident = name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    ident = Path(ident).stem.strip()
    key = ident.lower()
    label = rel.split("/")[2]
    suggestions = leaf_map.get(key, [])
    if not isinstance(suggestions, list):
        suggestions = [str(suggestions)]
    if len(suggestions) == 1:
        return str(suggestions[0])
    for item in suggestions:
        if label in str(item):
            return str(item)
    # Distinct filename fallback; official train/test membership remains authoritative.
    return "fallback_" + Path(rel).stem


def crop_selected(label, crop_arg):
    if not crop_arg or crop_arg.lower() == "all":
        return True
    tokens = [s.strip().lower() for s in crop_arg.split(",") if s.strip()]
    crop = label.split("___", 1)[0].lower()
    return any(crop.startswith(token) for token in tokens)


def prepare(output, crops):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    print("Downloading official archive (~2.18 GB), split files and leaf-group metadata...")
    archive = Path(hf_hub_download(REPO, "data.zip", repo_type="dataset"))
    splitfiles = {
        split: Path(hf_hub_download(REPO, f"splits/color_{split}.txt", repo_type="dataset"))
        for split in ("train", "test")
    }
    leafmap_file = Path(hf_hub_download(REPO, "leaf_grouping/leaf-map.json", repo_type="dataset"))
    leaf_map = json.loads(leafmap_file.read_text(encoding="utf-8"))
    split_lists = {}
    for split, path in splitfiles.items():
        originals = [canonical(s.strip()) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
        selected = [s for s in originals if s and crop_selected(s.split("/")[2], crops)]
        split_lists[split] = selected
        print(f"Official {split}: {len(originals)} images; selected {len(selected)}")
    all_paths = set(split_lists["train"] + split_lists["test"])
    if not all_paths:
        raise ValueError("No images matched your --crops filter")
    with ZipFile(archive) as zf:
        lookup = {key: info for info in zf.infolist() if (key := canonical(info.filename)) and not info.is_dir()}
        missing = all_paths - set(lookup)
        if missing:
            raise RuntimeError(f"{len(missing)} official paths not found in archive; sample: {list(missing)[:3]}")
        for idx, rel in enumerate(sorted(all_paths), start=1):
            dest = output / rel
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(lookup[rel]) as src, dest.open("wb") as dst:
                import shutil
                shutil.copyfileobj(src, dst)
            if idx % 5000 == 0:
                print(f"Extracted {idx}/{len(all_paths)} selected images")
    for split, paths in split_lists.items():
        with (output / f"manifest_{split}.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=["path", "label", "leaf_id"])
            writer.writeheader()
            for rel in paths:
                writer.writerow({"path": rel, "label": rel.split("/")[2],
                                 "leaf_id": leaf_id_for(rel, leaf_map)})
    print(f"DONE: {output} ({len(all_paths)} images); manifests written")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="data")
    p.add_argument("--crops", default="Tomato,Potato,Pepper",
                   help='Tomato,Potato,Pepper (15 classes); "all" for 38 classes')
    args = p.parse_args()
    prepare(args.output, args.crops)


if __name__ == "__main__":
    main()
