import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

ABLATIONS = [
    {
        "name": "Base",
        "args": [
            "--use-residual",
            "--expand-mode",
            "none",
        ],
    },
    {
        "name": "Base+time",
        "args": [
            "--use-residual",
            "--use-time",
            "--expand-mode",
            "none",
        ],
    },
    {
        "name": "Base+tracking",
        "args": [
            "--use-residual",
            "--use-tracking",
            "--expand-mode",
            "none",
        ],
    },
    {
        "name": "Base+cyl",
        "args": [
            "--use-residual",
            "--expand-mode",
            "cylinder",
        ],
    },
    {
        "name": "Base+cyl+bbox",
        "args": [
            "--use-residual",
            "--expand-mode",
            "cylinder",
            "--use-bbox",
        ],
    },
    {
        "name": "Base+DBSCAN",
        "args": ["--use-residual", "--cluster", "dbscan"],
    },
    {
        "name": "Optimal",
        "args": [
            "--use-residual",
            "--use-time",
            "--use-tracking",
            "--use-bbox",
        ],
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("dataset_dir", type=Path)
    p.add_argument("--out", type=Path, default=Path("out_ablations"))
    p.add_argument("--python", type=str, default="python")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root: Path = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    for ab in ABLATIONS:
        name = ab["name"]
        run_dir = out_root / name.replace("/", "_").replace(" ", "_")
        run_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            args.python,
            "-m",
            "scripts.eval_metrics",
            str(args.dataset_dir),
            "--out",
            str(run_dir),
        ] + ab["args"]

        print(f"\n[RUN] {name}\n  {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

        summary_path = run_dir / "summary.json"
        with summary_path.open("r", encoding="utf-8") as f:
            summ = json.load(f)

        row = {"name": name, **summ}
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = out_root / "ablation_summary.csv"
    df.to_csv(csv_path, index=False)

    tex_path = out_root / "ablation_table.tex"
    with tex_path.open("w", encoding="utf-8") as f:
        f.write(
            df[
                [
                    "name",
                    "m1_before_median_med",
                    "m1_after_median_med",
                    "m3_flicker_mean",
                    "m2_disp_mean_last",
                    "m2_entropy_last",
                ]
            ].to_latex(index=False, float_format="%.4f")
        )

    print(f"\n[OK] wrote: {csv_path}")
    print(f"[OK] wrote: {tex_path}")


if __name__ == "__main__":
    main()
