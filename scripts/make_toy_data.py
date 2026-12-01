"""Generate fake leaves to test execution only: NOT a substitute for PlantVillage."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def main():
    root = Path("toy_data")
    rng = np.random.default_rng(42)
    for split, n in (("train", 24), ("test", 8)):
        rows = []
        for label, color in [("Tomato___healthy", (33, 155, 44)),
                             ("Tomato___Early_blight", (121, 103, 47))]:
            for i in range(n):
                rel = f"raw/color/{label}/{split}_{i:04d}.png"
                file = root / rel
                file.parent.mkdir(parents=True, exist_ok=True)
                im = Image.new("RGB", (110, 110), (240, 240, 240))
                draw = ImageDraw.Draw(im)
                dx, dy = rng.integers(-7, 8, size=2)
                draw.ellipse((12+dx, 8+dy, 99+dx, 102+dy), fill=color)
                if "Early_blight" in label:
                    for k in range(5):
                        x, y = rng.integers(32, 77, size=2)
                        draw.ellipse((int(x), int(y), int(x+9), int(y+9)), fill=(85, 48, 21))
                im.save(file)
                rows.append({"path": rel, "label": label, "leaf_id": f"{split}_{label}_{i}"})
        with (root / f"manifest_{split}.csv").open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=["path", "label", "leaf_id"])
            w.writeheader(); w.writerows(rows)
    print("Created synthetic toy_data: pipeline test ONLY; do not report its metrics as PlantVillage")

if __name__ == "__main__":
    main()
