"""The tasks command: generate the task set through the Hydra boundary.

Thin, like world_cmd: composition and validation at the boundary, the work
in generators.base. The printed hash is the number a reader compares against
the committed file.
"""

from __future__ import annotations

from backoffice.config_layer import config_command
from backoffice.config_models import TasksConfig
from backoffice.db.snapshot import file_sha256
from backoffice.generators.base import build_tasks


@config_command(TasksConfig, config_path="configs", config_name="tasks")
def main(cfg: TasksConfig) -> None:
    out_path = build_tasks(cfg)
    lines = out_path.read_text().count("\n")
    print(f"tasks written     {out_path} ({lines} instances)")
    print(f"config snapshot   {out_path.with_name(out_path.name + '.config.yaml')}")
    print(f"file sha256       {file_sha256(out_path)}")
