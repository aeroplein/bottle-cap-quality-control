"""Read-only inventory of a Real-IAD category directory."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def inspect(root: Path) -> dict:
    if not (root / "OK").is_dir() or not (root / "NG").is_dir():
        raise ValueError("Expected OK/ and NG/ inside the category directory")
    counts = Counter()
    views = Counter()
    objects = defaultdict(set)
    missing_masks = []
    unexpected = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        parts = rel.parts
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            unexpected.append(str(rel))
            continue
        if path.suffix.lower() == ".png":
            counts["masks"] += 1
            continue
        if len(parts) == 3 and parts[0] == "OK":
            label = "OK"
            object_id = parts[1]
        elif len(parts) == 4 and parts[0] == "NG":
            label = "NG/" + parts[1]
            object_id = parts[2]
            if not path.with_suffix(".png").is_file():
                missing_masks.append(str(rel))
        else:
            unexpected.append(str(rel))
            continue
        counts[label] += 1
        objects[label].add(object_id)
        for token in path.stem.split("_"):
            if len(token) >= 2 and token[0] == "C" and token[1:].isdigit():
                views[token] += 1
                break
    return {
        "root": str(root),
        "image_counts": dict(counts),
        "object_counts": {k: len(v) for k, v in objects.items()},
        "view_counts": dict(views),
        "missing_mask_count": len(missing_masks),
        "missing_mask_examples": missing_masks[:10],
        "unexpected_count": len(unexpected),
        "unexpected_examples": unexpected[:10],
        "split_files_in_category": [str(p.relative_to(root)) for p in root.rglob("*.json*")],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.root), ensure_ascii=False, indent=2))
