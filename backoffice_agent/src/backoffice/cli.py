"""Command-line entry point. Grows a subcommand per stage.

Right now it does one useful thing: report what the project can see, without
calling a model or needing a key. That is the fastest way to tell a broken
setup from a broken idea, which matters because this project talks to a paid
service over a network.
"""

from __future__ import annotations

import argparse
import sys

from backoffice import __version__, config
from backoffice.llm import build_client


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

    # Report only whether a credential is present, never any part of its value.
    # A doctor command that prints a key prefix is a doctor command that ends up
    # pasted into a bug report.
    credentials = {
        "AZURE_FOUNDRY_RESOURCE": settings.azure_foundry_resource,
        "AZURE_FOUNDRY_API_KEY": settings.azure_foundry_api_key,
        "ANTHROPIC_API_KEY": settings.anthropic_api_key,
    }
    print("\ncredentials")
    for name, value in credentials.items():
        print(f"  {name:<24} {'set' if value else 'not set'}")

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
        "  confirmed on the wire, four probe runs, 2026-07-30. Not yet measured:\n"
        "  prompt caching on a real-length prefix, which the bake-off checks by\n"
        "  reading cache-hit counts on repeated identical calls."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="backoffice", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser(
        "doctor", help="report the resolved configuration and what exists on disk"
    )
    doctor.set_defaults(func=_cmd_doctor)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
