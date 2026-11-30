"""The `mda-impl` command.

    mda-impl run --arm fixed --worlds all --seeds 0,1,2 --jobs 24
    mda-impl icl --arm icl-mda --source runs/hybrid --batch --jobs 24
    mda-impl scilab --arm scilab --jobs 16
    mda-impl report --runs runs --out reports
    mda-impl report --site web/results/fig2 --title "Fig. 2, all four arms"

`run` runs one arm over a grid of worlds × seeds with `mda.grid.run_grid`, and resumes where an
earlier run with the same arm stopped. `icl` does the same for an ICL baseline with
`mda.icl.run_icl_grid`, and `scilab` for the LLM-AutoSciLab baseline with
`mda.scilab.run_scilab_grid`. `report` aggregates the arms' logs and draws the figures with
`mda.analysis.report`, and with `--site` also writes the report as a snapshot of the results site
with `mda.site.write_snapshot`. Paths are relative to the current directory, which is meant to be the
repository root: arms are read from `configs/<arm>.json` (ICL arms from `configs/icl/<arm>.json`,
the SciLab arm from `configs/scilab/<arm>.json`), logs go to `runs/<arm>/`, and LLM replies are
cached in `cache/`. The API key is read from `.env`.

The exit status is 0 when every cell is done, 1 when a cell failed (rerun to retry it), and 2 for
a usage error, an out dir that holds another arm's results, or an arm whose proposer cannot be
built.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from mda.grid import Arm, GridError, GridResult, run_grid, select_worlds
from mda.icl import ICLArm, run_icl_grid
from mda.llm import LLMError

CONFIGS_DIR = Path("configs")
ICL_CONFIGS_DIR = CONFIGS_DIR / "icl"
SCILAB_CONFIGS_DIR = CONFIGS_DIR / "scilab"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line `argv` (default `sys.argv[1:]`) and return the exit status."""
    parser = _parser()
    args = parser.parse_args(argv)
    # The variables already set win over those of the file
    load_dotenv(find_dotenv(usecwd=True))
    command = ["mda-impl", *(sys.argv[1:] if argv is None else argv)]  # as typed, for the manifest
    try:
        return args.run(args, command)
    except (ValueError, GridError) as e:
        print(f"mda-impl {args.command}: error: {e}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mda-impl", description="Reproduce the MDA ChemBench experiment."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    _add_run(commands)
    _add_icl(commands)
    _add_scilab(commands)
    _add_report(commands)
    return parser


def _add_run(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    run = commands.add_parser(
        "run",
        help="run one arm over worlds x seeds, resuming an earlier run",
        description="Run one arm over worlds x seeds. Cells whose log exists are skipped, so "
        "rerunning the same command resumes the grid and retries the cells that failed.",
    )
    run.add_argument(
        "--arm",
        required=True,
        help="an arm name, read from configs/<arm>.json, or the path of an arm file (*.json)",
    )
    run.add_argument(
        "--worlds",
        default="all",
        help="all (57), canonical (9), compound (48), or comma-separated world IDs, which can be "
        "shortened to their number, such as c0 (default: all)",
    )
    run.add_argument(
        "--seeds", default="0,1,2", type=_seeds, help="comma-separated seeds (default: 0,1,2)"
    )
    run.add_argument("--out", type=Path, help="the out dir (default: runs/<arm>)")
    run.add_argument(
        "--cache-dir", type=Path, default=Path("cache"), help="the LLM reply cache (default: cache)"
    )
    run.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="worker processes; each runs whole cells. 1 runs the cells in this process "
        "(default: 1)",
    )
    run.set_defaults(run=_run)


def _add_icl(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    icl = commands.add_parser(
        "icl",
        help="run an ICL baseline over worlds x seeds, resuming an earlier run",
        description="Run an ICL baseline over worlds x seeds: the LLM forecasts each cell's query "
        "set from the observations alone. Cells whose log exists are skipped, so rerunning the "
        "same command resumes the grid, retries the cells that failed, and collects a batch "
        "that an interrupted run left unfinished.",
    )
    icl.add_argument(
        "--arm",
        required=True,
        help="an ICL arm name, read from configs/icl/<arm>.json, or the path of an ICL arm file "
        "(*.json)",
    )
    icl.add_argument(
        "--source",
        type=Path,
        help="the out dir of the MDA arm whose logs ICL (+MDA design) replays (default: "
        "runs/hybrid); none for ICL (+LLM design)",
    )
    icl.add_argument(
        "--budgets",
        type=_icl_budgets,
        help="comma-separated budgets B to forecast at, such as 5,10,15,20,25; this changes the "
        "arm, so use another --out than a run with the arm file's budgets (default: the arm "
        "file's, every B from 3 to 25)",
    )
    icl.add_argument(
        "--batch",
        action="store_true",
        help="send the first attempt of every forecast through the Message Batches API at half "
        "price before the cells run (ICL (+MDA design) only); waits until the batch ends",
    )
    icl.add_argument(
        "--poll",
        type=float,
        default=60.0,
        help="seconds between checks of a batch's status (default: 60)",
    )
    _grid_arguments(icl)
    icl.set_defaults(run=_icl)


def _add_scilab(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    scilab = commands.add_parser(
        "scilab",
        help="run the LLM-AutoSciLab baseline over worlds x seeds, resuming an earlier run",
        description="Run the LLM-AutoSciLab baseline over worlds x seeds: per cell, one "
        "independent run of its pipeline at each budget, each ending with a PySR fit, which "
        "needs Julia (pysr installs it on first use). Cells whose log exists are skipped, so "
        "rerunning the same command resumes the grid and retries the cells that failed.",
    )
    scilab.add_argument(
        "--arm",
        required=True,
        help="a SciLab arm name, read from configs/scilab/<arm>.json, or the path of a SciLab "
        "arm file (*.json)",
    )
    scilab.add_argument(
        "--budgets",
        type=_icl_budgets,
        help="comma-separated budgets B, one run each, such as 5,10; this changes the arm, so "
        "use another --out than a run with the arm file's budgets (default: the arm file's, "
        "5,10,15,20,25)",
    )
    _grid_arguments(scilab)
    scilab.set_defaults(run=_scilab)


def _grid_arguments(parser: argparse.ArgumentParser) -> None:
    """The options `run`, `icl` and `scilab` share: worlds, seeds, out dir, cache dir and jobs."""
    parser.add_argument(
        "--worlds",
        default="all",
        help="all (57), canonical (9), compound (48), or comma-separated world IDs, which can be "
        "shortened to their number, such as c0 (default: all)",
    )
    parser.add_argument(
        "--seeds", default="0,1,2", type=_seeds, help="comma-separated seeds (default: 0,1,2)"
    )
    parser.add_argument("--out", type=Path, help="the out dir (default: runs/<arm>)")
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("cache"), help="the LLM reply cache (default: cache)"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="worker processes; each runs whole cells. 1 runs the cells in this process "
        "(default: 1)",
    )


def _run(args: argparse.Namespace, command: list[str]) -> int:
    path = Path(args.arm) if args.arm.endswith(".json") else CONFIGS_DIR / f"{args.arm}.json"
    if not path.is_file():
        raise ValueError(f"no arm file {path}")
    arm = Arm.load(path)
    result = run_grid(
        arm,
        select_worlds(args.worlds),
        args.seeds,
        out_dir=args.out if args.out is not None else Path("runs") / arm.name,
        cache_dir=args.cache_dir,
        jobs=args.jobs,
        command=command,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    return _summarise(result)


def _icl(args: argparse.Namespace, command: list[str]) -> int:
    path = Path(args.arm) if args.arm.endswith(".json") else ICL_CONFIGS_DIR / f"{args.arm}.json"
    if not path.is_file():
        raise ValueError(f"no ICL arm file {path}")
    arm = ICLArm.load(path)
    if args.budgets is not None:
        arm = replace(arm, icl=replace(arm.icl, budgets=args.budgets))
    source = args.source
    if arm.design == "mda" and source is None:
        source = Path("runs") / "hybrid"
    try:
        result = run_icl_grid(
            arm,
            select_worlds(args.worlds),
            args.seeds,
            out_dir=args.out if args.out is not None else Path("runs") / arm.name,
            source=source,
            cache_dir=args.cache_dir,
            jobs=args.jobs,
            batch=args.batch,
            poll_interval=args.poll,
            command=command,
            progress=lambda line: print(line, file=sys.stderr, flush=True),
        )
    except LLMError as e:  # the batch step failed; a rerun collects a batch already submitted
        print(f"mda-impl icl: batch failed: {e}; rerun the same command to resume", file=sys.stderr)
        return 1
    return _summarise(result)


def _scilab(args: argparse.Namespace, command: list[str]) -> int:
    # Imported here: the baseline brings in scikit-learn, pandas and sympy, which the other
    # commands do not need
    from mda.scilab import ScilabArm, run_scilab_grid

    path = Path(args.arm) if args.arm.endswith(".json") else SCILAB_CONFIGS_DIR / f"{args.arm}.json"
    if not path.is_file():
        raise ValueError(f"no SciLab arm file {path}")
    arm = ScilabArm.load(path)
    if args.budgets is not None:
        arm = replace(arm, scilab=replace(arm.scilab, budgets=args.budgets))
    result = run_scilab_grid(
        arm,
        select_worlds(args.worlds),
        args.seeds,
        out_dir=args.out if args.out is not None else Path("runs") / arm.name,
        cache_dir=args.cache_dir,
        jobs=args.jobs,
        command=command,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    return _summarise(result)


def _summarise(result: GridResult) -> int:
    """Print the run's summary line, and the failed cells, and return the exit status."""
    summary = f"{len(result.done)} done, {len(result.skipped)} skipped, {len(result.failed)} failed"
    if result.batch is not None:  # what the batch step stored in the cache, at half price
        b = result.batch
        tokens_in = b["input_tokens"] + b["cache_write_tokens"] + b["cache_read_tokens"]
        summary += (
            f"; batch: {b['calls_batched']} replies stored, {b['calls_failed']} unanswered, "
            f"{tokens_in:,} input and {b['output_tokens']:,} output tokens, ${b['cost_usd']:.4f}"
        )
    if result.llm is not None:  # what this invocation sent and paid; replayed replies are free
        t = result.llm
        tokens_in = t["input_tokens"] + t["cache_write_tokens"] + t["cache_read_tokens"]
        summary += (
            f"; LLM calls: {t['calls_sent']} sent, {t['calls_cached']} replayed from the cache, "
            f"{tokens_in:,} input and {t['output_tokens']:,} output tokens, ${t['cost_usd']:.4f}"
        )
    if result.ok:
        print(summary, file=sys.stderr)
        return 0
    for (world, seed), error in result.failed.items():
        print(f"\n{world} s{seed} failed:\n{error}", file=sys.stderr)
    print(f"{summary}; rerun the same command to retry the failed cells", file=sys.stderr)
    return 1


def _add_report(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    from mda import analysis as a  # light: matplotlib is imported when a figure is drawn

    report = commands.add_parser(
        "report",
        help="aggregate the arms' run logs: pass rates, contrasts, Figs. 2a, 2b, 6 and 7 and, "
        "with --llms, the LLM figure",
        description="Aggregate the run logs of the arms in a runs dir (spec §7) and draw the "
        "figures. An arm is the name of its out dir under --runs, or a path. An arm without logs "
        "is left out of what needs it, with a line saying so.",
    )
    report.add_argument(
        "--runs", type=Path, default=Path("runs"), help="the arms' out dirs (default: runs)"
    )
    report.add_argument(
        "--out", type=Path, default=Path("reports"), help="where to write (default: reports)"
    )
    report.add_argument(
        "--worlds", default="all", help="the worlds of the grid, as for run (default: all)"
    )
    report.add_argument(
        "--seeds", default="0,1,2", type=_seeds, help="the seeds of the grid (default: 0,1,2)"
    )
    report.add_argument(
        "--fig2a",
        type=_names,
        default=list(a.FIG2A_ARMS),
        help=f"the arms of Fig. 2a (default: {','.join(a.FIG2A_ARMS)})",
    )
    report.add_argument(
        "--fig2a-budgets",
        type=_budgets,
        default=list(a.FIG2A_BUDGETS),
        help="the budgets of Fig. 2a, as a list or a range such as 3-25 (default: 5,10,15,20,25)",
    )
    report.add_argument(
        "--fig6",
        type=_pair,
        default=a.FIG6_ARMS,
        help=f"the two arms of Fig. 6, A,B; contrasts are A minus B and A/B "
        f"(default: {','.join(a.FIG6_ARMS)})",
    )
    report.add_argument(
        "--fig7",
        type=_backend,
        action="append",
        metavar="LABEL=CMA,RANDOM",
        help="a backend of Fig. 7 and its CMA-ES and random-design arms; repeat for each "
        "(default: " + "; ".join(f"{label}={c},{r}" for label, c, r in a.FIG7_BACKENDS) + ")",
    )
    report.add_argument(
        "--control-budgets",
        type=_budgets,
        default=list(a.CONTROL_BUDGETS),
        help="the budgets of Figs. 6 and 7 (default: 3-15)",
    )
    report.add_argument(
        "--llms",
        type=_names,
        default=list(a.LLM_ARMS),
        help="the arms of the LLM figure, which is not one of the paper's: the hybrid arm on "
        "several LLMs, each an arm of its own, such as hybrid,hybrid-qwen3.5-27b,fixed "
        "(default: none, and no such figure)",
    )
    report.add_argument(
        "--llm-budgets",
        type=_budgets,
        default=list(a.LLM_BUDGETS),
        help="the budgets of the LLM figure (default: 5,10,15,20,25)",
    )
    report.add_argument(
        "--storyboard",
        type=_cell,
        default=a.STORYBOARD,
        metavar="ARM/WORLD/SEED",
        help="the cell of Fig. 2b (default: {}/{}/{})".format(*a.STORYBOARD),
    )
    report.add_argument(
        "--storyboard-budgets",
        type=_budgets,
        default=list(a.STORYBOARD_BUDGETS),
        help="the budgets of Fig. 2b (default: 3-15)",
    )
    report.add_argument(
        "--budget",
        type=int,
        default=a.HEADLINE_BUDGET,
        help=f"the budget of the paired contrasts (default: {a.HEADLINE_BUDGET})",
    )
    report.add_argument(
        "--n-boot",
        type=int,
        default=a.N_BOOT,
        help=f"world-bootstrap replicates (default: {a.N_BOOT})",
    )
    report.add_argument(
        "--level", type=float, default=a.LEVEL, help=f"interval level (default: {a.LEVEL})"
    )
    report.add_argument(
        "--boot-seed",
        type=int,
        default=a.BOOT_SEED,
        help=f"seed of the bootstrap (default: {a.BOOT_SEED})",
    )
    report.add_argument(
        "--ratio",
        choices=["log-ratio", "curve-ratio"],
        default="log-ratio",
        help="paired ratios: the world mean of the seeds' log-ratios (D19, the default), or the "
        "ratio of the two aggregated curves",
    )
    report.add_argument(
        "--format",
        type=_names,
        default=["png"],
        help="figure formats, such as png,pdf (default: png)",
    )
    report.add_argument(
        "--site",
        type=Path,
        metavar="DIR",
        help="also write the report as a snapshot of the results site: its data and figures in "
        "DIR, such as web/results/fig2, whose name is the snapshot's, and an entry in the "
        "index.json beside DIR. The figures are then drawn as png and pdf as well",
    )
    report.add_argument(
        "--title", help="with --site: the snapshot's title in the site's list (default: its name)"
    )
    report.add_argument(
        "--overwrite",
        action="store_true",
        help="with --site: replace the snapshot DIR if it exists. A published snapshot is not "
        "meant to be rewritten: a rerun of the report belongs in a new one",
    )
    report.set_defaults(run=_report)


def _report(args: argparse.Namespace, command: list[str]) -> int:
    from mda.analysis import FIG7_BACKENDS, report

    formats = args.format
    if args.site is None:
        if args.title is not None or args.overwrite:
            raise ValueError("--title and --overwrite go with --site")
    else:
        from mda.site import check_target, write_snapshot

        check_target(args.site, overwrite=args.overwrite)  # before the report is computed
        formats = list(dict.fromkeys([*args.format, "png", "pdf"]))  # the site links both
    summary = report(
        args.runs,
        args.out,
        worlds=select_worlds(args.worlds),
        seeds=args.seeds,
        fig2a=args.fig2a,
        fig2a_budgets=args.fig2a_budgets,
        fig6=args.fig6,
        fig7=args.fig7 if args.fig7 is not None else FIG7_BACKENDS,
        control_budgets=args.control_budgets,
        llms=args.llms,
        llm_budgets=args.llm_budgets,
        storyboard_cell=args.storyboard,
        storyboard_budgets=args.storyboard_budgets,
        headline_budget=args.budget,
        n_boot=args.n_boot,
        level=args.level,
        seed=args.boot_seed,
        ratio=args.ratio,
        formats=formats,
        say=print,
    )
    if args.site is not None:
        site = write_snapshot(args.site, summary, title=args.title, overwrite=args.overwrite)
        n_files = sum(p.is_file() for p in site.rglob("*"))
        print(
            f"\nSnapshot {site.name}: {n_files} files in {site}, listed in {site.parent / 'index.json'}"
        )
    return 0


def _names(text: str) -> list[str]:
    names = [t.strip() for t in text.split(",") if t.strip()]
    if not names:
        raise argparse.ArgumentTypeError(f"not a comma-separated list: {text!r}")
    return names


def _pair(text: str) -> tuple[str, str]:
    names = _names(text)
    if len(names) != 2:
        raise argparse.ArgumentTypeError(f"not two comma-separated arms: {text!r}")
    return names[0], names[1]


def _budgets(text: str) -> list[int]:
    """A comma-separated list of budgets, each an integer or a range `a-b` (inclusive)."""
    budgets: list[int] = []
    try:
        for token in _names(text):
            lo, _, hi = token.partition("-")
            budgets.extend(range(int(lo), int(hi or lo) + 1))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list of budgets: {text!r}") from None
    if not budgets:
        raise argparse.ArgumentTypeError(f"no budget in {text!r}")
    return sorted(set(budgets))


def _backend(text: str) -> tuple[str, str, str]:
    label, sep, arms = text.partition("=")
    if not sep or not label.strip():
        raise argparse.ArgumentTypeError(f"not LABEL=CMA,RANDOM: {text!r}")
    cma, rnd = _pair(arms)
    return label.strip(), cma, rnd


def _cell(text: str) -> tuple[str, str, int]:
    """`ARM/WORLD/SEED`, where the arm can be a path and the world a short ID such as c10."""
    parts = text.rsplit("/", 2)
    if len(parts) != 3 or not all(parts) or not parts[2].isdigit():
        raise argparse.ArgumentTypeError(f"not ARM/WORLD/SEED: {text!r}")
    try:
        world = select_worlds(parts[1])
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    if len(world) != 1:
        raise argparse.ArgumentTypeError(f"not one world: {parts[1]!r}")
    return parts[0], world[0], int(parts[2])


def _seeds(text: str) -> list[int]:
    try:
        seeds = [int(s) for s in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list of integers: {text!r}") from None
    if any(s < 0 for s in seeds):
        raise argparse.ArgumentTypeError(f"seeds must be non-negative: {text!r}")
    return list(dict.fromkeys(seeds))


def _icl_budgets(text: str) -> tuple[int, ...]:
    try:
        return tuple(sorted({int(b) for b in text.split(",")}))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list of integers: {text!r}") from None
