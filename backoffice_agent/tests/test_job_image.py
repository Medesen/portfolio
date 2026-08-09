"""The Stage 8 job image, pinned where an offline test can reach it.

Docker itself is not run here: the suite stays fast and free of a daemon
dependency, and `make docker-doctor` is the live check. What a test CAN
hold still is the decisions later work leans on: the two load-bearing
.dockerignore entries, the Python version matching the lock, and the
editable install that keeps config.py's path resolution working.
"""

from __future__ import annotations

from backoffice import config

DOCKERFILE = (config.PROJECT_ROOT / "Dockerfile").read_text()
DOCKERIGNORE = (config.PROJECT_ROOT / ".dockerignore").read_text()
MAKEFILE = (config.PROJECT_ROOT / "Makefile").read_text()


def test_credentials_can_never_enter_the_build_context() -> None:
    """An image layer travels with the image forever, so .env must be
    excluded from the context even though no COPY asks for it."""
    lines = DOCKERIGNORE.splitlines()
    assert ".env" in lines
    assert ".env.*" in lines


def test_host_bytecode_stays_out_of_the_image() -> None:
    """config.py resolves paths from its own file's location; host
    __pycache__ copied into the image bakes in absolute host paths and
    breaks exactly that (the PROJECT_ROOT note promises this entry)."""
    assert "**/__pycache__" in DOCKERIGNORE.splitlines()


def test_the_image_runs_the_locked_python() -> None:
    """requirements.lock is compiled under 3.12; the image must not drift
    from the interpreter the pins were resolved for."""
    assert "FROM python:3.12-slim" in DOCKERFILE


def test_the_package_is_installed_editable_for_path_resolution() -> None:
    """A site-packages install would silently point DATA_DIR and
    OUTPUTS_DIR into site-packages; editable keeps the package under
    /app/src so config.py's parents[2] lands on /app."""
    assert "pip install --no-cache-dir --no-deps -e ." in DOCKERFILE


def test_every_containerised_target_rebuilds_the_image_first() -> None:
    """A make target that runs the container without depending on
    docker-build silently exercises whatever the tree looked like at the
    last build and reports green regardless. That was portfolio defect
    6432866 and it hit all four Docker projects at once; this test keeps
    any future containerised target honest too."""
    current_target: str | None = None
    prerequisites: dict[str, list[str]] = {}
    runs_container: set[str] = set()
    for line in MAKEFILE.splitlines():
        if line.startswith("\t"):
            if current_target is not None and "docker run" in line:
                runs_container.add(current_target)
        elif ":" in line and not line.startswith((".", "#", " ")):
            head, _, rest = line.partition(":")
            if rest.startswith("="):  # a := variable assignment, not a rule
                current_target = None
                continue
            current_target = head.strip()
            prerequisites[current_target] = rest.split("##")[0].split()
        elif line.strip() == "":
            current_target = None
    assert runs_container, "expected at least one containerised make target"
    for target in sorted(runs_container):
        assert "docker-build" in prerequisites[target], (
            f"make target {target!r} runs the container but does not depend on docker-build"
        )


def test_house_style_reaches_the_image_files() -> None:
    assert "—" not in DOCKERFILE + DOCKERIGNORE  # no em-dashes anywhere
