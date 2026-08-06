"""Command-line entry point. Grows a subcommand per stage.

Two kinds of command live behind the one `backoffice` name, routed by the
first argument. Hydra commands (`data`, and more as the stages land) take
`key=value` overrides, compose their config and validate it at the boundary.
`doctor` stays on plain argparse, deliberately: it is the thing you run when
everything else is broken, including when the config will not compose, so it
must not depend on composition working.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from backoffice import __version__, config
from backoffice.cloud import upload_run
from backoffice.llm import build_client
from backoffice.scoring.arms import compare_arms, load_episodes, render_comparison
from backoffice.scoring.bootstrap import N_BOOT_DEFAULT

# Hydra commands: name -> (module with a Hydra-decorated main, help text).
# Registered as data rather than an if/elif tree, matching config_driven_ml,
# so adding a stage's command is one line and the usage text follows.
HYDRA_COMMANDS: dict[str, tuple[str, str]] = {
    "data": ("backoffice.world_cmd", "Build the seeded world database (Stage 1)"),
    "tasks": ("backoffice.tasks_cmd", "Generate the task set with expected end states (Stage 3)"),
    "run": ("backoffice.run_cmd", "Run a system over the task set (Stage 5; dry run by default)"),
    "bakeoff": (
        "backoffice.bakeoff_cmd",
        "Tool-call validity and cost across the candidates (dry run by default)",
    ),
}


def _cmd_doctor(_: argparse.Namespace) -> int:
    """Report the resolved configuration without contacting anything."""
    print(f"backoffice {__version__}")
    print(f"project root      {config.PROJECT_ROOT}")
    print(f"seed              {config.SEED}")

    try:
        settings = config.load_settings()
    except ValueError as exc:
        print(f"\nconfiguration error: {exc}", file=sys.stderr)
        return 1

    print(f"backend           {settings.backend}")
    # Which credential the Foundry route presents: "key" reads the variable
    # below, "token" mints an Entra ID token from the ambient identity and
    # needs no key at all (the Azure job's mode; probed 2026-08-03).
    print(f"foundry auth      {settings.azure_foundry_auth}")

    # Report only whether a credential is present, never any part of its value.
    # A doctor command that prints a key prefix is a doctor command that ends up
    # pasted into a bug report. The container URL is an address rather than a
    # credential, but presence-only keeps this section one rule with no
    # exceptions to reason about.
    credentials = {
        "AZURE_FOUNDRY_RESOURCE": settings.azure_foundry_resource,
        "AZURE_FOUNDRY_API_KEY": settings.azure_foundry_api_key,
        "ANTHROPIC_API_KEY": settings.anthropic_api_key,
        "AZURE_RESULTS_CONTAINER_URL": settings.azure_results_container_url,
    }
    print("\ncredentials")
    for name, value in credentials.items():
        print(f"  {name:<28} {'set' if value else 'not set'}")

    print("\npaths")
    for name, path in (
        ("database", config.DATABASE_PATH),
        ("policies", config.POLICIES_DIR),
        ("tasks", config.TASKS_PATH),
        ("outputs", config.OUTPUTS_DIR),
    ):
        state = "present" if path.exists() else "not built yet"
        print(f"  {name:<24} {state:<14} {path}")

    workhorse = config.WORKHORSE
    print(
        "\nworkhorse model   "
        + (workhorse.label if workhorse else "not chosen yet (Stage 0 bake-off)")
    )
    # The dev model is one of the candidates (the cheapest), not a separate
    # spec, so it gets a line rather than a duplicate row in the table below.
    print(f"dev model         {config.DEV_MODEL.label} (cheapest candidate; used for smoke runs)")

    # Resolving each candidate through the real factory rather than printing a
    # table from the specs. It costs nothing, since no client is built until
    # the first call, and it means a broken wiring shows up here instead of
    # halfway through a paid bake-off run.
    print("\nbake-off candidates")
    print(f"  {'label':<24}{'backend':<10}{'api':<11}{'adapter':<24}$/Mtok in/out")
    for candidate in config.BAKEOFF_CANDIDATES:
        try:
            adapter = type(build_client(candidate, settings)).__name__
        except ValueError as exc:
            adapter = f"UNRESOLVED: {exc}"
        price = f"{candidate.input_price_per_mtok:.2f} / {candidate.output_price_per_mtok:.2f}"
        print(
            f"  {candidate.label:<24}{candidate.backend:<10}{candidate.api:<11}{adapter:<24}{price}"
        )
    print(
        "\n  Model IDs, prices, the api column and every reasoning switch are\n"
        "  confirmed on the wire, five probe runs, latest 2026-08-02. The\n"
        "  bake-off measured all three on real tasks the same day: 100%\n"
        "  tool-call validity each, prompt caching active on every route,\n"
        "  reasoning off held across all 345 calls."
    )
    return 0


def _resolve_run_dir(argument: str) -> Path:
    """Relative paths resolve against the project root, like everywhere else."""
    path = Path(argument)
    return path if path.is_absolute() else config.PROJECT_ROOT / path


def _cmd_compare(args: argparse.Namespace) -> int:
    """Pair two run directories on their shared tasks and print the
    differences with intervals. Free and offline: it reads only the
    episodes.jsonl files the runs already wrote."""
    run_a = _resolve_run_dir(args.run_a)
    run_b = _resolve_run_dir(args.run_b)
    try:
        comparison = compare_arms(
            load_episodes(run_a),
            load_episodes(run_b),
            label_a=run_a.name,
            label_b=run_b.name,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"cannot compare: {exc}", file=sys.stderr)
        return 1
    print(render_comparison(comparison))
    return 0


def _cmd_upload(args: argparse.Namespace) -> int:
    """Copy a run directory into the results blob container. The Azure job's
    exit path, equally runnable from a laptop. Upload only, on purpose:
    pulling results down is one `az storage blob download-batch` away and
    needs no code here."""
    settings = config.load_settings()
    url = settings.azure_results_container_url
    if not url:
        print(
            "AZURE_RESULTS_CONTAINER_URL is not set, so there is nowhere to upload.",
            file=sys.stderr,
        )
        return 1
    run_dir = _resolve_run_dir(args.run_dir)
    if not run_dir.is_dir():
        print(f"not a run directory: {run_dir}", file=sys.stderr)
        return 1
    for name in upload_run(run_dir, url):
        print(f"  uploaded {name}")
    return 0


def _run_hydra_command(name: str, overrides: list[str]) -> int:
    """Hand a command to Hydra, which reads sys.argv itself.

    sys.argv is swapped for the duration and restored afterwards, so calling
    this from tests or from another process leaves no trace. Hydra handles
    its own errors: a bad override or a failed validation raises SystemExit
    with a readable message rather than returning here.
    """
    module_name, _ = HYDRA_COMMANDS[name]
    saved_argv = sys.argv
    sys.argv = [f"backoffice {name}", *overrides]
    try:
        importlib.import_module(module_name).main()
    finally:
        sys.argv = saved_argv
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in HYDRA_COMMANDS:
        return _run_hydra_command(args[0], args[1:])

    hydra_lines = "\n".join(
        f"  {name:<10} {help_text}  (takes key=value overrides)"
        for name, (_, help_text) in HYDRA_COMMANDS.items()
    )
    epilog = f"hydra commands:\n{hydra_lines}\n\nexample:\n  backoffice data seed=123 customers=50"
    parser = argparse.ArgumentParser(
        prog="backoffice",
        description=__doc__,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser(
        "doctor", help="report the resolved configuration and what exists on disk"
    )
    doctor.set_defaults(func=_cmd_doctor)

    compare = subparsers.add_parser(
        "compare",
        help="pair two run directories on their shared tasks and print the"
        " differences with intervals (free, offline)",
    )
    compare.add_argument("run_a", help="run directory for arm A")
    compare.add_argument("run_b", help="run directory for arm B")
    compare.add_argument(
        "--n-boot",
        type=int,
        default=N_BOOT_DEFAULT,
        help=f"bootstrap resamples (default {N_BOOT_DEFAULT})",
    )
    compare.add_argument(
        "--seed", type=int, default=config.SEED, help=f"resampling seed (default {config.SEED})"
    )
    compare.set_defaults(func=_cmd_compare)

    upload = subparsers.add_parser(
        "upload",
        help="copy a run directory into the results blob container"
        " (the Azure job's exit path; authenticates with an Entra ID token)",
    )
    upload.add_argument("run_dir", help="run directory to upload")
    upload.set_defaults(func=_cmd_upload)

    parsed = parser.parse_args(args)
    return parsed.func(parsed)


if __name__ == "__main__":
    sys.exit(main())
