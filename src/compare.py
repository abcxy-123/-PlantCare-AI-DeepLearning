"""Create side-by-side benchmark table only from measured results."""
import json
from pathlib import Path
import pandas as pd


def main():
    paths = sorted(Path("results").glob("*_metrics.json"))
    if not paths:
        raise SystemExit("No real evaluations yet. Run src.evaluate for both models first.")
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    table = pd.DataFrame(rows)
    table.to_csv("results/model_comparison.csv", index=False)
    print(table.to_string(index=False))
    print("Saved results/model_comparison.csv")


if __name__ == "__main__":
    main()
