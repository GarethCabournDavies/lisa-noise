from __future__ import annotations
import argparse
from pathlib import Path

from lisa_noise.config import load_config
from lisa_noise.diagnostics.verify import verify_segment, plot_verification


def _resolve_paths(args: argparse.Namespace, parser: argparse.ArgumentParser):
    """Derive the result file and data file from args (+ optional config)."""
    result, data = args.result, args.data
    if args.config is not None:
        general = load_config(args.config)["general"]
        result = result or general["output_directory"]
        data = data or general["input_file"]

    if result is None:
        parser.error("--result is required (or supply --config to derive it).")
    if data is None:
        parser.error("--data is required (or supply --config to derive it).")

    result = Path(result)
    if result.is_dir():
        if args.segment is None:
            parser.error("--segment N is required when --result is a directory.")
        result = result / f"segment_{args.segment}.h5"
    return str(result), str(data)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="lisa-noise-verify",
        description="Verify noise inference output for one segment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        metavar="CONFIG.yaml",
        help="Pipeline config; derives --result and --data when they are omitted.",
    )
    parser.add_argument(
        "--result",
        metavar="DIR_OR_FILE",
        help="Results directory (needs --segment) or a single segment HDF5.",
    )
    parser.add_argument(
        "--data",
        metavar="PROCESSED.h5",
        help="Processed segment data HDF5 (MojitoProcessor output).",
    )
    parser.add_argument(
        "--segment",
        type=int,
        metavar="N",
        help="Segment index; required when --result is a directory.",
    )
    parser.add_argument(
        "--output",
        metavar="PLOT.png",
        help="Save the figure here instead of showing it interactively.",
    )
    args = parser.parse_args()

    result_file, data_file = _resolve_paths(args, parser)

    v = verify_segment(result_file, data_file)
    print(f"Segment:      {v.segment_idx}")
    print(f"Science band: {v.science_band[0]:.2e} – {v.science_band[1]:.2e} Hz")
    print(f"Science bins: {len(v.freq)}")
    if v.whiteness is not None:
        w = v.whiteness
        print(
            "Whitened residual q_j against Gamma(3, 1): "
            f"mean {w['mean']:.4f} ± {w['std_error']:.4f} (expect 3), "
            f"variance {w['var']:.3f} (expect 3), KS p = {w['ks_p']:.3f}, "
            f"P(q > 10) = {100 * w['frac_above_10']:.2f}% "
            f"(expect {100 * w['frac_above_10_expected']:.2f}%), "
            f"lag-1 autocorrelation {w['autocorr_lag1']:+.3f}"
        )
        print(f"  {'band [Hz]':>22s} {'n':>6s} {'mean':>7s} {'std err':>8s}")
        for b in w["bands"]:
            print(
                f"  {b['lo']:.1e} – {b['hi']:.1e} {b['n']:6d} {b['mean']:7.3f} {b['std_error']:8.3f}"
            )

    fig = plot_verification(v)
    if args.output:
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"Saved → {args.output}")
    else:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
