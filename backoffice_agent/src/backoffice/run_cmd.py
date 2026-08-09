"""The run command: one system over the task set, through the Hydra boundary.

Dry by default. `backoffice run` composes, validates, prints the episode
count and a projected cost, and contacts nothing; spending requires
`dry_run=false`, typed deliberately. This is the cost dry-run the plan
deferred from Stage 1 to the first command able to spend.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import yaml

from backoffice import config
from backoffice.config_layer import config_command
from backoffice.config_models import ModelSpec, RunConfig
from backoffice.llm import build_client
from backoffice.scoring import render_report
from backoffice.systems.runner import (
    CLIENT_TIMEOUT_S,
    estimate_run,
    resolve_path,
    run_tasks,
)
from backoffice.tools import load_policies
from backoffice.tools.semantic import policy_index


def resolve_model(label: str) -> ModelSpec:
    """The ModelSpec behind a label: any bake-off candidate, the
    workhorse once the bake-off has chosen one, and from Stage 12 the
    ladder rungs (the ceiling arms, nano and the local model)."""
    candidates = {spec.label: spec for spec in config.BAKEOFF_CANDIDATES}
    if config.WORKHORSE is not None:
        candidates.setdefault(config.WORKHORSE.label, config.WORKHORSE)
    for spec in config.LADDER_MODELS:
        candidates.setdefault(spec.label, spec)
    spec = candidates.get(label)
    if spec is None:
        known = ", ".join(sorted(candidates))
        raise SystemExit(f"no model labelled {label!r}. The models are: {known}.")
    return spec


def run_directory_name(cfg: RunConfig, label: str, stamp: str) -> str:
    """The run directory's name. An injection condition joins it when it
    is a condition of the run, for the same reason it is in the report:
    the evidence must say what it is evidence of. It also keeps parallel
    sweep arms collision-proof when cloud executions start within the
    same second, since each arm's condition differs even if its stamp
    does not. The phantom marker carries the repeat limit because that
    limit is what separates Stage 11's two arms."""
    conditions = []
    if cfg.failure_rate > 0:
        conditions.append(f"failure{cfg.failure_rate:g}")
    if cfg.phantom_failure:
        conditions.append(f"phantom-repeat{cfg.s2_repeat_limit}")
    if cfg.retrieval != "keyword":
        conditions.append(f"retrieval-{cfg.retrieval}")
    marker = "".join(f"{condition}-" for condition in conditions)
    # Windows refuses ":" in paths and the llama label carries one, so
    # the directory name sanitises the label. Evidence directories get
    # committed, and a committed colon would break every Windows
    # checkout; the config snapshot and call log keep the real label.
    safe_label = label.replace(":", "-")
    return f"{cfg.system}-{safe_label}-{marker}{stamp}"


@config_command(RunConfig, config_path="configs", config_name="run")
def main(cfg: RunConfig) -> None:
    spec = resolve_model(cfg.model_label)
    projection = estimate_run(cfg, spec)
    print(f"system            {cfg.system}")
    print(f"model             {spec.label} (deployment {spec.model_id})")
    if cfg.failure_rate > 0:
        print(f"failure rate      {cfg.failure_rate:g} injected per tool call (Stage 9 layer)")
    if cfg.phantom_failure:
        print(
            "phantom failure   first state-changing success reports a timeout"
            f" (Stage 11 layer); repeat limit {cfg.s2_repeat_limit}"
        )
    if cfg.retrieval != "keyword":
        print("retrieval         semantic: rag_pipeline stack behind search_policy (Stage 12)")
    print("projection, arithmetic not measurement:")
    for key, value in projection.items():
        print(f"  {key:<24}{value}")
    if cfg.dry_run:
        print("\ndry run: nothing was called, nothing was spent. Add dry_run=false to run.")
        return

    # The OpenAI SDK's transport logs one INFO line per HTTP request, which
    # across a 150-episode sweep is 150 lines of noise between the progress
    # lines. Warnings and errors still surface. The azure loggers get the
    # same treatment: in token mode DefaultAzureCredential narrates its
    # whole credential probe at INFO (seen live in the 2026-08-06 smoke),
    # and those lines belong in neither a terminal nor the job's logs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("azure").setLevel(logging.WARNING)

    if cfg.retrieval == "semantic":
        # Fail here, before money moves, rather than at the first mid-run
        # search: building the index now surfaces a missing [retrieval]
        # extra while nothing has been spent, and the one-off model load
        # happens outside any episode's wall-clock. The index is cached
        # per corpus, so the episodes reuse exactly this one.
        index = policy_index(load_policies())
        print(
            f"retrieval index   {index.n_chunks} chunk(s) from"
            f" {index.n_documents} document(s), built before any spend"
        )

    settings = config.load_settings()
    client = build_client(spec, settings, timeout_s=CLIENT_TIMEOUT_S)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = resolve_path(cfg.out_dir) / run_directory_name(cfg, spec.label, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))

    print(f"\nrunning {projection['episodes']} episode(s), artifacts in {run_dir}")
    report = run_tasks(cfg, spec, client, run_dir)
    print("\n" + render_report(report, retrieval=cfg.retrieval))
    print(f"\nartifacts         {run_dir}")
