"""The `mda-impl` command.

    mda-impl run --arm fixed --worlds all --seeds 0,1,2 --jobs 24
    mda-impl icl --arm icl-mda --source runs/hybrid --batch --jobs 24

`run` runs one arm over a grid of worlds × seeds with `mda.grid.run_grid`, and resumes where an
earlier run with the same arm stopped. `icl` does the same for an ICL baseline with
`mda.icl.run_icl_grid`. Paths are relative to the current directory, which is meant to be the
repository root: arms are read from `configs/<arm>.json` (ICL arms from `configs/icl/<arm>.json`),
logs go to `runs/<arm>/`, and LLM replies are cached in `cache/`. The API key is read from `.env`.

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


def _grid_arguments(parser: argparse.ArgumentParser) -> None:
    """The options `run` and `icl` share: worlds, seeds, out dir, cache dir and jobs."""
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
