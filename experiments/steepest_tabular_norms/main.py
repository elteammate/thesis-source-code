"""Entry point: run experiments then generate report."""
import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Optimal matrix norm geometry for MLP optimizers")
    parser.add_argument(
        "--mode",
        choices=["run", "analyze", "all"],
        default="all",
        help="run=experiments only, analyze=analysis+report only, all=both",
    )
    parser.add_argument("--no-layer-stats", action="store_true", help="Skip layer statistics collection")
    parser.add_argument("--datasets", nargs="*", default=None, help="Subset of dataset names")
    parser.add_argument("--norms", nargs="*", default=None, help="Subset of norm names")
    args = parser.parse_args()

    if args.mode in ("run", "all"):
        from experiment import run_all
        print("=" * 60)
        print("RUNNING EXPERIMENTS")
        print("=" * 60)
        df = run_all(
            dataset_names=args.datasets,
            norms=args.norms,
            collect_layer_stats=not args.no_layer_stats,
        )
        print(f"\nExperiments complete. {len(df)} total rows.")

    if args.mode in ("analyze", "all"):
        from analysis import load_results, generate_report
        print("\n" + "=" * 60)
        print("RUNNING ANALYSIS")
        print("=" * 60)
        df = load_results()
        print(f"Loaded {len(df)} result rows from {df['dataset'].nunique()} datasets.")
        report = generate_report(df)
        out = Path("results") / "report.md"
        out.write_text(report)
        print(f"\nReport written to {out}\n")
        print(report)


if __name__ == "__main__":
    main()
