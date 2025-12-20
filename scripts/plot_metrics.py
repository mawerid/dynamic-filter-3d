import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--metrics-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("out_plots"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_dir: Path = args.metrics_dir
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_dir / "metrics_frames.csv")
    df_map = (
        pd.read_csv(in_dir / "metrics_map.csv")
        if (in_dir / "metrics_map.csv").exists()
        else None
    )

    # --- M1 Boxplot: median residual before/after ---
    vals_before = df["m1_before_median"].dropna().values
    vals_after = df["m1_after_median"].dropna().values

    plt.figure()
    plt.boxplot([vals_before, vals_after], labels=["before", "after"], showfliers=False)
    plt.ylabel("NN residual median, m")
    plt.title("M1: per-frame median residual (before vs after)")
    plt.tight_layout()
    plt.savefig(out_dir / "m1_boxplot_median.png", dpi=200)
    plt.close()

    # --- M1 Timeseries: median and p90 ---
    plt.figure()
    plt.plot(df["t_rel"], df["m1_before_median"], label="before median")
    plt.plot(df["t_rel"], df["m1_after_median"], label="after median")
    plt.plot(df["t_rel"], df["m1_before_p90"], label="before p90", linestyle="--")
    plt.plot(df["t_rel"], df["m1_after_p90"], label="after p90", linestyle="--")
    plt.xlabel("t, s")
    plt.ylabel("NN residual, m")
    plt.title("M1: residual over time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "m1_timeseries.png", dpi=200)
    plt.close()

    # --- M3 Flicker timeseries ---
    plt.figure()
    plt.plot(df["t_rel"], df["m3_flicker"])
    plt.xlabel("t, s")
    plt.ylabel("Flicker")
    plt.title("M3: flicker over time")
    plt.tight_layout()
    plt.savefig(out_dir / "m3_flicker.png", dpi=200)
    plt.close()

    # --- M2 Map metrics over time ---
    if df_map is not None and not df_map.empty:
        plt.figure()
        plt.plot(df_map["t_rel"], df_map["dispersion_mean"], label="dispersion_mean")
        plt.plot(
            df_map["t_rel"],
            df_map["dispersion_p90"],
            label="dispersion_p90",
            linestyle="--",
        )
        plt.xlabel("t, s")
        plt.ylabel("m")
        plt.title("M2: voxel dispersion over time (lower ~ crisper map)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "m2_dispersion.png", dpi=200)
        plt.close()

        plt.figure()
        plt.plot(df_map["t_rel"], df_map["entropy"])
        plt.xlabel("t, s")
        plt.ylabel("entropy")
        plt.title("M2: voxel count entropy over time")
        plt.tight_layout()
        plt.savefig(out_dir / "m2_entropy.png", dpi=200)
        plt.close()

    print(f"[OK] plots in: {out_dir}")


if __name__ == "__main__":
    main()
