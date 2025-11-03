# analyze_benchmarks.py
import re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

CSV_FILES = {
    "Independent": "bench_independent_results.csv",
    "Prioritized": "bench_prioritized_results.csv",
    "CBS": "bench_cbs_results.csv",
    # "CBS-Disjoint": "bench_cbs_disjoint_results.csv",
}

AGENTS_RE  = re.compile(r"(\d+)\s*agents", re.IGNORECASE)
AGENTS_RE2 = re.compile(r"[_-](\d+)agents", re.IGNORECASE)

def infer_agents(file_path: str):
    m = AGENTS_RE.search(file_path)
    if m: return int(m.group(1))
    m = AGENTS_RE2.search(file_path)
    if m: return int(m.group(1))
    return None

def infer_map_id(file_path: str):
    name = Path(file_path).name
    name = name.rsplit(".", 1)[0]
    if "__" in name:
        return name.split("__", 1)[0]
    return name.split("_")[0]

def normalize_file_key(s: str) -> str:
    s = s.replace("\\", "/")
    return Path(s).name

def load_one(csv_path: Path, solver_name: str) -> pd.DataFrame:
    if not csv_path.exists():
        print(f"[skip] {solver_name}: {csv_path} not found")
        return pd.DataFrame()
    # If you later log time, change names=["file","cost","time"]
    df = pd.read_csv(csv_path, header=None, names=["file", "cost"])
    df["solver"]      = solver_name
    df["file_key"]    = df["file"].astype(str).apply(normalize_file_key)
    df["num_agents"]  = df["file_key"].apply(infer_agents)
    df["map_id"]      = df["file_key"].apply(infer_map_id)
    df["cost"]        = pd.to_numeric(df["cost"], errors="coerce")
    return df

def main():
    frames = [load_one(Path(fname), solver) for solver, fname in CSV_FILES.items()]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise SystemExit("No benchmark data loaded. Check CSV file names/paths in CSV_FILES.")

    print("\n=== ROW COUNTS (loaded) ===")
    print(df["solver"].value_counts())

    # ===== Summary by solver =====
    grp = df.groupby(["solver"]).agg(avg_cost=("cost","mean"), count=("cost","size")).reset_index()
    print("\n=== SUMMARY (by solver) ===")
    print(grp.to_string(index=False))

    # ===== Summary by solver & agents (if available) =====
    if df["num_agents"].notna().any():
        by_agents = (df.dropna(subset=["num_agents"])
                       .groupby(["solver","num_agents"])
                       .agg(avg_cost=("cost","mean"), n=("cost","size"))
                       .reset_index()
                       .sort_values(["solver","num_agents"]))
        print("\n=== SUMMARY (by solver & num_agents) ===")
        print(by_agents.to_string(index=False))

    # 1) Average cost per solver (bar)
    avg = grp.sort_values("avg_cost")
    plt.figure(figsize=(6,4))
    plt.bar(avg["solver"], avg["avg_cost"])
    plt.ylabel("Average sum of costs")
    plt.title("MAPF: Average cost per solver")
    ax = plt.gca()
    ax.ticklabel_format(style="plain", axis="y")
    for i, v in enumerate(avg["avg_cost"].round(2)):
        plt.text(i, avg["avg_cost"].iloc[i] + 0.5, str(v), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig("avg_cost_per_solver.png", dpi=300)
    print("Saved: avg_cost_per_solver.png")

    # 2) Average GAP-to-BEST per solver — use file_key to align instances
    best_per_file = df.groupby("file_key", as_index=False)["cost"].min().rename(columns={"cost":"best"})
    df_gap = df.merge(best_per_file, on="file_key", how="left")
    df_gap["gap"] = df_gap["cost"] - df_gap["best"]
    gap_avg = (df_gap.groupby("solver", as_index=False)["gap"].mean()
                     .sort_values("gap"))
    print("\n=== AVERAGE GAP-TO-BEST (lower is better) ===")
    print(gap_avg.to_string(index=False))

    # Standard gap bar
    plt.figure(figsize=(6,4))
    plt.bar(gap_avg["solver"], gap_avg["gap"])
    plt.ylabel("Average (cost - best) per instance")
    plt.title("MAPF: Average gap-to-best per solver")
    ax = plt.gca()
    ax.ticklabel_format(style="plain", axis="y")
    for i, v in enumerate(gap_avg["gap"].round(2)):
        plt.text(i, gap_avg["gap"].iloc[i] + 0.02, str(v), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig("avg_gap_per_solver.png", dpi=300)
    print("Saved: avg_gap_per_solver.png")

    # Tiny-gap bar (zoomed axis)
    plt.figure(figsize=(5.2,3.6))
    gap_sorted = gap_avg.sort_values("gap")
    plt.bar(gap_sorted["solver"], gap_sorted["gap"])
    plt.ylabel("Avg gap to best (cost)")
    plt.title("Average gap-to-best (zoomed)")
    ymax = max(0.05, float(gap_sorted["gap"].max()) * 1.4 if len(gap_sorted) else 0.05)
    plt.ylim(0, ymax)
    for i, v in enumerate(gap_sorted["gap"].round(2)):
        plt.text(i, gap_sorted["gap"].iloc[i] + 0.01, str(v), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig("avg_gap_zoomed.png", dpi=300)
    print("Saved: avg_gap_zoomed.png")

    # ---------- Diagnostic: identical per-instance costs? ----------
    piv = df.pivot_table(index="file_key", columns="solver", values="cost")
    equal_rows = (piv.max(axis=1) - piv.min(axis=1) == 0)
    print("\n=== DIAGNOSTIC ===")
    print(f"instances with identical costs across all solvers: {int(equal_rows.sum())} / {len(piv)}")
    if (~equal_rows).any():
        print("instances with differences (first 5):")
        print((piv[~equal_rows]).head())

    # 3) Per-instance costs — offset scatter (reveals overlaps) + annotate outliers
    files = list(piv.index)               # aligned by filename
    idx = {f:i for i,f in enumerate(files)}
    offsets = {"Independent": -0.18, "Prioritized": 0.0, "CBS": 0.18}
    markers = {"Independent": "o", "Prioritized": "s", "CBS": "^"}

    plt.figure(figsize=(10,4.8))
    for solver in piv.columns:
        x = [idx[f] + offsets.get(solver, 0.0) for f in files]
        y = piv[solver].values
        plt.scatter(x, y, label=solver, marker=markers.get(solver, "o"), s=40)
    plt.xlabel("Instance index (aligned by filename)")
    plt.ylabel("Sum of costs")
    plt.title("Per-instance costs by solver (offset to reveal overlaps)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("per_instance_costs_offset.png", dpi=300)
    print("Saved: per_instance_costs_offset.png")

    # Annotate any instance where a solver differs from CBS
    if "CBS" in piv.columns and piv.shape[1] > 1:
        diff = piv.subtract(piv["CBS"], axis=0)
        outlier_rows = diff.drop(columns=["CBS"], errors="ignore").abs().sum(axis=1) > 0
        if outlier_rows.any():
            plt.figure(figsize=(10,4.8))
            for solver in piv.columns:
                x = [idx[f] + offsets.get(solver, 0.0) for f in files]
                y = piv[solver].values
                plt.scatter(x, y, label=solver, marker=markers.get(solver, "o"), s=40)
            for f in piv.index[outlier_rows]:
                xi = idx[f]
                yi = piv.loc[f].mean()
                plt.annotate(f, (xi, yi), xytext=(5, 8), textcoords="offset points", fontsize=8, alpha=0.85)
            plt.xlabel("Instance index (aligned by filename)")
            plt.ylabel("Sum of costs")
            plt.title("Per-instance costs (outliers annotated)")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig("per_instance_costs_offset_annotated.png", dpi=300)
            print("Saved: per_instance_costs_offset_annotated.png")

    # (Optional) Differences to CBS per instance (0 line = equal)
    if "CBS" in piv.columns and piv.shape[1] > 1:
        diff = piv.subtract(piv["CBS"], axis=0)
        plt.figure(figsize=(10,4.2))
        for solver in diff.columns:
            if solver == "CBS":
                continue
            plt.plot(range(len(diff)), diff[solver], marker="o", linestyle="-", label=f"{solver} - CBS")
        plt.axhline(0, color="k", linewidth=1)
        plt.xlabel("Instance index")
        plt.ylabel("Cost difference")
        plt.title("Per-instance cost difference vs CBS")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("per_instance_diff_to_cbs.png", dpi=300)
        print("Saved: per_instance_diff_to_cbs.png")

    # 4) Boxplot per solver (distribution)
    plt.figure(figsize=(6.2,3.8))
    order = df.groupby("solver")["cost"].mean().sort_values().index.tolist()
    data = [df[df["solver"]==s]["cost"].values for s in order]
    plt.boxplot(data, labels=order, showmeans=True)
    plt.ylabel("Sum of costs")
    plt.title("Distribution of costs per solver")
    plt.tight_layout()
    plt.savefig("boxplot_costs_per_solver.png", dpi=300)
    print("Saved: boxplot_costs_per_solver.png")

    # 5) ECDF of costs
    plt.figure(figsize=(7.2,4.2))
    for s, sub in df.groupby("solver"):
        vals = sub["cost"].sort_values().values
        y = (pd.Series(range(1, len(vals)+1)) / len(vals)).values
        plt.step(vals, y, where="post", label=s)
    plt.xlabel("Sum of costs")
    plt.ylabel("Fraction of instances (≤ x)")
    plt.title("ECDF of costs by solver")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ecdf_costs.png", dpi=300)
    print("Saved: ecdf_costs.png")

    # Optional: per-map breakdown
    by_map = (df.groupby(["solver","map_id"])
                .agg(avg_cost=("cost","mean"), n=("cost","size"))
                .reset_index()
                .sort_values(["map_id","solver"]))
    print("\n=== SUMMARY (by solver & map) ===")
    print(by_map.to_string(index=False))

    # 6) (Optional) Average runtime per solver
    # If you log CPU time as the 3rd CSV column (and load it above), uncomment:
    # if "time" in df.columns:
    #     t = df.groupby("solver", as_index=False)["time"].mean().sort_values("time")
    #     plt.figure(figsize=(6,4))
    #     plt.bar(t["solver"], t["time"])
    #     plt.ylabel("Average CPU time (s)")
    #     plt.title("Average runtime per solver")
    #     for i, v in enumerate(t["time"].round(3)):
    #         plt.text(i, t["time"].iloc[i] + 0.01, str(v), ha="center", va="bottom", fontsize=9)
    #     plt.tight_layout()
    #     plt.savefig("avg_runtime_per_solver.png", dpi=300)
    #     print("Saved: avg_runtime_per_solver.png")

if __name__ == "__main__":
    main()
