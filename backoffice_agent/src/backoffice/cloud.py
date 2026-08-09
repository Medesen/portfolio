"""Run artifacts up to Blob Storage, so the Azure job's results survive it.

A Container Apps job's filesystem vanishes when the job ends. The runner
writes its artifacts to outputs/runs/<name>/ exactly as it does on a laptop;
this module copies that directory into a blob container, one blob per file,
each name prefixed with the run directory's name. The results are then
pulled down and committed under the same allow-list pattern every published
number already follows, so nothing about how evidence is read changes.

Authentication is an Entra ID token (DefaultAzureCredential: the job's
managed identity, or a laptop's az login identity), because Stage 8's rule
is that no key exists anywhere in the cloud path. azure-storage-blob and
azure-identity arrive with the [azure] extra and are imported lazily; the
rest of the project must keep working without them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def upload_run(run_dir: Path, container_url: str, container_client: Any = None) -> list[str]:
    """Upload every file under run_dir. Returns the blob names written.

    Overwrite is on because a retried upload must be idempotent: a job that
    dies between blobs is re-run, and the second pass replaces rather than
    collides. The injectable client is the test seam.
    """
    if container_client is None:  # pragma: no cover - the live path needs Azure
        try:
            from azure.identity import DefaultAzureCredential  # noqa: PLC0415
            from azure.storage.blob import ContainerClient  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "uploading needs the azure extra: pip install -e '.[azure]'"
            ) from exc
        container_client = ContainerClient.from_container_url(
            container_url, credential=DefaultAzureCredential()
        )

    uploaded: list[str] = []
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
        name = f"{run_dir.name}/{path.relative_to(run_dir).as_posix()}"
        with path.open("rb") as handle:
            container_client.upload_blob(name=name, data=handle, overwrite=True)
        uploaded.append(name)
    return uploaded
