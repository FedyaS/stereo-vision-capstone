"""Command line entry point.

::

    python -m bench list
    python -m bench run                                   # everything, Middlebury
    python -m bench run -a opencv scratch -d middlebury --limit 3
    python -m bench run -a opencv_sgbm_3way scratch_census_sgm4 --repeats 5
    python -m bench run -d synthetic:3 --threads 1
    python -m bench run -d notebooks/practice --downscale 6 -a opencv learned
    python -m bench run -a scratch_census_sgm8_lrfill --into 20261112-050312
    python -m bench explain                               # report for the latest run
    python -m bench explain results/20261105-035941 --pdf --open
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .algorithms import all_specs, select
from .datasets import list_middlebury_scenes, load_pair_folder, resolve_pairs
from .profiling import machine_info
from .report import write_all
from .runner import RunConfig, run_benchmark


def _cmd_list(args: argparse.Namespace) -> int:
    specs = all_specs()
    by_family: dict[str, list] = {}
    for s in specs:
        by_family.setdefault(s.family, []).append(s)

    print(f"{len(specs)} algorithms registered\n")
    for family, items in by_family.items():
        print(f"[{family}]")
        for s in items:
            ok, why = s.availability()
            flag = "  " if ok else "! "
            print(f"  {flag}{s.name:32s} {s.description}")
            if not ok:
                print(f"     unavailable: {why}")
            if args.verbose and s.tags:
                print(f"     tags: {', '.join(s.tags)}")
        print()

    scenes = list_middlebury_scenes()
    print("[datasets]")
    print(f"   middlebury        {len(scenes)} scenes with ground truth")
    if scenes:
        print(f"                     {', '.join(scenes)}")
    else:
        print("                     not downloaded -- run scripts/get_dataset.py")
    print("   synthetic[:N]     generated pairs with exact ground truth")
    print("   synth:<env>[:N]   ray-traced 3-D scenes, exact GT and occlusion")
    print("   <folder>          a folder with im0/im1 (e.g. `notebooks/practice`)")
    print("                     or a generated dataset (all of its samples)")
    print()
    from .synth import ENVIRONMENTS

    print(f"   synth environments: {', '.join(ENVIRONMENTS)}")
    print("   see `python -m bench synth environments` for what each one is")
    print()

    if args.verbose:
        print("[machine]")
        for k, v in machine_info().items():
            print(f"   {k:24s} {v}")
    return 0


def _dataset_spec(dataset: str) -> str:
    """Expand the split shorthands ``tune`` / ``heldout`` into scene lists."""
    from .splits import SPLITS, split_spec

    return split_spec(dataset) if dataset in SPLITS else dataset


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        specs = select(args.algorithms)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.dataset_given = args.dataset is not None
    if args.dataset is None:
        args.dataset = "middlebury"
    into = None
    if args.into:
        into = Path(args.into)
        if not into.is_dir():
            # Accept a bare run id such as `20261112-050312`.
            into = Path(args.out) / args.into
        if not (into / "results.csv").exists():
            print(f"error: {args.into} is not a run folder (no results.csv)",
                  file=sys.stderr)
            return 2
        _adopt_run_settings(args, into)

    args.dataset = _dataset_spec(args.dataset)
    # A path that exists wins over a spec keyword, so a folder that happens
    # to be called `synth` is still read from disk.
    is_folder = Path(args.dataset).is_dir()
    if not is_folder and args.dataset.split(":")[0] in (
        "middlebury", "synthetic", "synth",
    ):
        pairs = resolve_pairs(args.dataset, limit=args.limit)
    else:
        # A folder dataset: one pair, or every pair below it -- a generated
        # set, one split of one, or a directory of samples copied in by
        # hand. A bad path is reported as an error rather than a traceback,
        # because `-d` takes a folder and a typo lands here.
        try:
            pairs = load_pair_folder(
                args.dataset, limit=args.limit,
                downscale=args.downscale, ndisp=args.ndisp,
            )
        except (NotADirectoryError, FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            print(
                "-d takes `middlebury[:Scene,...]`, `synthetic[:N]`, "
                "`synth:<environment>`, or a folder with im0/im1 images in "
                "it or below it (try `-d notebooks/practice --downscale 6`).",
                file=sys.stderr,
            )
            return 2

    if not pairs:
        print(
            f"error: dataset {args.dataset!r} produced no pairs. "
            "Run `python scripts/get_dataset.py` to fetch Middlebury, "
            "or use `-d synthetic`.",
            file=sys.stderr,
        )
        return 2

    available = [s for s in specs if s.availability()[0]]
    print(
        f"{len(pairs)} pair(s) x {len(specs)} algorithm(s) "
        f"({len(specs) - len(available)} unavailable) = "
        f"{len(pairs) * len(specs)} cells\n"
    )

    config = RunConfig(
        repeats=args.repeats,
        warmup=args.warmup,
        threads=args.threads,
        eval_region=args.eval_region,
        save_maps=args.save_maps,
        save_figures=not args.no_figures,
        max_volume_gb=args.max_volume_gb,
        out_dir=Path(args.out),
    )

    results, out_dir = run_benchmark(pairs, specs, config, into=into)
    summary = write_all(results, out_dir)

    print(f"\nSummary: {summary}")
    print(f"Figures: {out_dir / 'figures'}")
    n_bad = int((results["status"] != "ok").sum())
    if n_bad:
        print(f"({n_bad} cell(s) skipped or failed -- see the summary)")
    return 0


def _adopt_run_settings(args: argparse.Namespace, run_dir: Path) -> None:
    """Make an appended run match the run it joins, so its rows compare fairly.

    The timing settings come from ``run.json`` and the scenes from
    ``results.csv``; an explicit ``-d`` still wins for the scenes.
    """
    import json

    import pandas as pd

    meta_path = run_dir / "run.json"
    cfg = json.loads(meta_path.read_text()).get("config", {}) if meta_path.exists() else {}
    for key in ("repeats", "warmup", "threads", "eval_region", "max_volume_gb"):
        if key in cfg:
            setattr(args, key, cfg[key])
    args.no_figures = not cfg.get("save_figures", True)

    if args.dataset_given:
        return
    scenes = list(pd.read_csv(run_dir / "results.csv")["scene"].drop_duplicates())
    if scenes and all(s.startswith("middlebury/") for s in scenes):
        args.dataset = "middlebury:" + ",".join(s.split("/", 1)[1] for s in scenes)
    else:
        raise SystemExit(
            f"error: cannot tell the dataset of {run_dir} from its scenes; "
            "pass it with -d"
        )
    print(f"Adding to {run_dir} (repeats={args.repeats}, warmup={args.warmup}, "
          f"threads={args.threads}, {len(scenes)} scene(s))")


def _cmd_sweep(args: argparse.Namespace) -> int:
    from datetime import datetime, timezone

    from . import sweep as sweep_mod
    from . import sweep_report
    from .profiling import set_thread_limit
    from .splits import describe

    try:
        specs = select(args.algorithms)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    grids = sweep_mod.GRID_SETS[args.grid]
    have_grid = [s for s in specs if grids.get(s.name)]
    available = [s for s in have_grid if s.availability()[0]]
    if not available:
        print(
            f"error: none of the selected algorithms has a {args.grid} grid. "
            f"Grids exist for: {', '.join(sorted(grids))}",
            file=sys.stderr,
        )
        return 2

    pairs = resolve_pairs(_dataset_spec(args.dataset), limit=args.limit)
    if not pairs:
        print(f"error: dataset {args.dataset!r} produced no pairs", file=sys.stderr)
        return 2

    set_thread_limit(args.threads)
    n_cfg = sum(len(sweep_mod.iter_configs(grids[s.name])) for s in available)
    print(describe())
    print(
        f"\nSweeping {len(available)} algorithm(s) with the {args.grid} grids, "
        f"{n_cfg} configurations "
        f"x {len(pairs)} scene(s) = {n_cfg * len(pairs)} runs\n"
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) / stamp
    all_cells, out_dir = sweep_mod.run_sweeps(
        [s.name for s in available],
        pairs,
        out_dir,
        grids=grids,
        eval_region=args.eval_region,
        max_volume_gb=args.max_volume_gb,
    )
    summary = sweep_report.write_all(
        all_cells,
        out_dir,
        tune_scenes=[p.name for p in pairs],
        tolerance_pp=args.tolerance,
        grids=grids,
    )
    print(f"\nSummary: {summary}")
    print(f"Figures: {out_dir / 'figures'}")
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    from .explain import write_report

    run_dir = Path(args.run) if args.run else _latest_run(Path(args.root))
    if run_dir is None:
        print(
            f"error: no runs found under {args.root!r}. "
            "Run `python -m bench run` first.",
            file=sys.stderr,
        )
        return 2
    if not run_dir.is_dir():
        print(f"error: {run_dir} is not a directory", file=sys.stderr)
        return 2

    try:
        out = write_report(
            run_dir,
            args.out,
            gallery_scenes=args.gallery_scenes,
            gallery_algorithms=args.gallery_algorithms,
            pdf=args.pdf,
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:  # no browser to print with
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Report: {out}")
    if args.pdf:
        print(f"HTML:   {out.with_suffix('.html')}")
    if args.open:
        import webbrowser

        webbrowser.open(out.resolve().as_uri())
    return 0


def _latest_run(root: Path) -> Path | None:
    """The most recent timestamped run folder under ``root``."""
    if not root.is_dir():
        return None
    runs = [d for d in root.iterdir() if d.is_dir() and (d / "results.csv").exists()]
    return max(runs, key=lambda d: d.name) if runs else None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m bench",
        description="Benchmark stereo matching algorithms on accuracy, time "
        "and compute resources.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command")

    pl = sub.add_parser("list", help="list algorithms, datasets and the machine")
    pl.add_argument("-v", "--verbose", action="store_true")
    pl.set_defaults(func=_cmd_list)

    pr = sub.add_parser("run", help="run the benchmark")
    pr.add_argument(
        "-a", "--algorithms", nargs="+", default=None,
        metavar="SELECTOR",
        help="names, families (opencv/scratch/torch/learned), tags, or globs. "
        "Default: all.",
    )
    pr.add_argument(
        "-d", "--dataset", default=None,
        help="middlebury[:Scene,...] | synthetic[:N] | a folder path. "
        "Default: middlebury.",
    )
    pr.add_argument(
        "--into", default=None, metavar="RUN",
        help="add the selected algorithms to an existing run (a folder or a "
        "run id under --out) using its scenes and timing settings, then "
        "rebuild its report. Rows of re-run algorithms are replaced.",
    )
    pr.add_argument("--limit", type=int, default=None,
                    help="use at most this many scenes")
    pr.add_argument("--repeats", type=int, default=1,
                    help="timed runs per cell; the median is reported")
    pr.add_argument("--warmup", type=int, default=1,
                    help="untimed runs before timing (keep >=1)")
    pr.add_argument("--threads", type=int, default=None,
                    help="pin every backend to N threads for a fair compute "
                    "comparison. Default: library defaults.")
    pr.add_argument("--eval-region", choices=("nonocc", "all"), default="nonocc",
                    help="score the non-occluded region (Middlebury standard) "
                    "or everything with ground truth")
    pr.add_argument("--downscale", type=float, default=1.0,
                    help="for folder datasets: divide image dimensions by this")
    pr.add_argument("--ndisp", type=int, default=None,
                    help="override the disparity search range")
    pr.add_argument("--max-volume-gb", type=float, default=4.0,
                    help="skip a cell whose cost volume would exceed this")
    pr.add_argument("--save-maps", action="store_true",
                    help="also write each disparity map as a .pfm")
    pr.add_argument("--no-figures", action="store_true",
                    help="skip PNG rendering (faster)")
    pr.add_argument("-o", "--out", default="results",
                    help="output root; a timestamped subfolder is created")
    pr.set_defaults(func=_cmd_run)

    ps = sub.add_parser(
        "sweep",
        help="sweep algorithm parameters on the tune split",
        description="Grid-search each algorithm's parameters on the tune "
        "scenes only. The held-out scenes are never loaded, so the benchmark "
        "run afterwards still measures generalisation.",
    )
    ps.add_argument(
        "-a", "--algorithms", nargs="+", default=None, metavar="SELECTOR",
        help="names, families, tags or globs. Default: everything with a grid.",
    )
    ps.add_argument(
        "-d", "--dataset", default="tune",
        help="tune | heldout | all | middlebury[:Scene,...] | synthetic[:N]. "
        "Default: tune.",
    )
    ps.add_argument("--limit", type=int, default=None,
                    help="use at most this many scenes")
    ps.add_argument(
        "--grid", choices=("default", "refined", "wta-extended"), default="default",
        help="which grid set to sweep. 'refined' is the coarse-to-fine second "
        "pass: it extends past the ranges the first sweep bottomed or topped "
        "out on, and bisects around the ones it landed inside.",
    )
    ps.add_argument("--threads", type=int, default=None,
                    help="pin every backend to N threads")
    ps.add_argument("--eval-region", choices=("nonocc", "all"), default="nonocc")
    ps.add_argument("--max-volume-gb", type=float, default=4.0)
    ps.add_argument(
        "--tolerance", type=float, default=0.5, metavar="PP",
        help="among configs within this many percentage points of the best "
        "bad2_all, pick the fastest (default: 0.5)",
    )
    ps.add_argument("-o", "--out", default="results/sweeps",
                    help="output root; a timestamped subfolder is created")
    ps.set_defaults(func=_cmd_sweep)

    pe = sub.add_parser(
        "explain",
        help="write an interactive HTML report explaining one run",
        description="Read a finished run and write report.html next to it: the "
        "leaderboard and figures, plus the controlled comparisons and the prose "
        "that says what they mean. The page is self-contained -- one file, no "
        "network -- and its print stylesheet makes 'Save as PDF' produce a "
        "document rather than a screenshot of a web app.",
    )
    pe.add_argument(
        "run", nargs="?", default=None,
        help="a run directory (results/<timestamp>). Default: the most recent.",
    )
    pe.add_argument("--root", default="results",
                    help="where to look for the most recent run")
    pe.add_argument("-o", "--out", default=None,
                    help="output path. Default: <run>/report.html")
    pe.add_argument("--pdf", action="store_true",
                    help="also print to PDF with a headless Chrome or Edge")
    pe.add_argument("--open", action="store_true",
                    help="open the result when it is written")
    pe.add_argument("--gallery-scenes", type=int, default=2,
                    help="how many scenes to show disparity maps for")
    pe.add_argument("--gallery-algorithms", type=int, default=6,
                    help="how many methods per gallery scene (the best, plus "
                    "the worst for contrast)")
    pe.set_defaults(func=_cmd_explain)

    from .synth.cli import add_subparser as _add_synth

    _add_synth(sub)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
