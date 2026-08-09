"""The Stage 8 infrastructure files, pinned where an offline test can reach.

Azure is not contacted here, matching test_job_image.py's stance on Docker:
the suite stays fast and free of a cloud dependency, and the live checks are
`az bicep build` (run at write time and by every deploy) plus the deploy
itself. What a test CAN hold still is the decisions the no-secret story and
the spend story lean on.
"""

from __future__ import annotations

from backoffice import config

BICEP = (config.PROJECT_ROOT / "infra" / "main.bicep").read_text()
DEPLOY = (config.PROJECT_ROOT / "infra" / "deploy.sh").read_text()


def test_a_failed_sweep_never_reruns_itself() -> None:
    """replicaRetryLimit zero is the double-spend guard: rerunning a paid
    sweep is an owner decision, made looking at the failure, never the
    platform's."""
    assert "replicaRetryLimit: 0" in BICEP


def test_the_registry_has_no_password() -> None:
    """The admin user is the password this design exists not to have; pulls
    authenticate through the job identity's AcrPull grant instead."""
    assert "adminUserEnabled: false" in BICEP


def test_the_one_listkeys_exception_stays_singular() -> None:
    """The environment's Log Analytics wiring is the design's only listKeys
    call, stated as such in the template header. A second occurrence means
    a key crept into the story somewhere new. Comments explaining the
    exception do not count; code does."""
    code = [line for line in BICEP.splitlines() if not line.strip().startswith("//")]
    assert sum(line.count("listKeys") for line in code) == 1


def test_the_job_authenticates_with_tokens_and_no_key_exists() -> None:
    assert "AZURE_FOUNDRY_AUTH" in BICEP
    assert "'token'" in BICEP
    assert "AZURE_FOUNDRY_API_KEY" not in BICEP
    assert "AZURE_FOUNDRY_API_KEY" not in DEPLOY


def test_the_job_selects_its_user_assigned_identity() -> None:
    """DefaultAzureCredential inside the job picks its identity from
    AZURE_CLIENT_ID when the identity is user-assigned; without it the
    credential chain probes for a system-assigned identity that does not
    exist and the keyless story dies at runtime."""
    assert "AZURE_CLIENT_ID" in BICEP


def test_results_storage_is_private() -> None:
    assert "allowBlobPublicAccess: false" in BICEP


def test_the_sweep_uploads_in_the_same_execution_that_ran() -> None:
    """Each job execution is a fresh replica with an ephemeral filesystem,
    so run and upload must share one shell line; a separate upload
    execution would find nothing."""
    assert any(
        "backoffice run" in line and "backoffice upload" in line for line in DEPLOY.splitlines()
    )


def test_the_deploy_script_stops_on_first_failure() -> None:
    assert "set -euo pipefail" in DEPLOY


def test_the_failure_grid_is_the_seven_pinned_rates() -> None:
    """Stage 9's x-axis, stated once in the script that starts it. Rate 0
    is in the loop deliberately: the baseline arm belongs to the same
    image and the same day as the six arms it anchors."""
    assert "for rate in 0 0.05 0.1 0.15 0.2 0.25 0.3; do" in DEPLOY


def test_the_parallel_grid_is_for_the_workhorse_alone() -> None:
    """Seven parallel arms sit far under gpt-5-mini's 500 requests per
    minute but would throttle the 20-per-minute models, contaminating
    the one timing metric that is otherwise clean, so the script refuses
    rather than trusting a future operator to remember."""
    assert 'if [ "$model" != "gpt-5-mini" ]; then' in DEPLOY


def test_the_idempotency_arms_are_the_pinned_two() -> None:
    """Stage 11's two arms, stated once in the script that starts them:
    the repeat guardrail effectively off (999) and strict (1), both under
    the phantom condition (review finding H2). The workhorse-only guard
    covers this parallel start too, so it appears once per parallel
    subcommand."""
    assert "for limit in 999 1; do" in DEPLOY
    assert "phantom_failure=true s2_repeat_limit=$limit" in DEPLOY
    assert DEPLOY.count('if [ "$model" != "gpt-5-mini" ]; then') == 2


def test_ladder_models_deploys_the_two_rungs_pinned() -> None:
    """Stage 12's deployments, stated once in the script that creates
    them: gpt-5 and gpt-5-nano at the same 2025-08-07 version as the
    workhorse, GlobalStandard at the workhorse's 500 units, and
    NoAutoUpgrade because Azure's default upgrade policy would corrupt
    published numbers silently (the risk table has carried that since
    Stage 0). Via az rest with the option in the ARM body, because the
    installed CLI's `deployment create` has no upgrade-option flag
    (found live 2026-08-07) and creating without it would take the
    auto-upgrade default. Idempotent by an existence check, so a
    partial failure reruns safely."""
    body = DEPLOY.split("ladder_models() {")[1].split("\n}")[0]
    assert '"gpt-5:2025-08-07" "gpt-5-nano:2025-08-07"' in body
    assert '\\"versionUpgradeOption\\": \\"NoAutoUpgrade\\"' in body
    assert '\\"name\\": \\"GlobalStandard\\", \\"capacity\\": 500' in body
    assert "az rest --method put" in body
    assert "api-version=2024-10-01" in body
    assert "deployment show" in body  # the existence check
    assert "ladder-models) ladder_models ;;" in DEPLOY


def test_ladder_models_touches_models_and_nothing_wider() -> None:
    """The subcommand adds deployments to the existing AI resource and
    must never wake the registry (teardown's clean sheet stays clean)
    or delete anything at all: Stage 12 is local, and this is its one
    Azure state change. The one az rest call is a put on a deployments
    resource path, never a broader scope."""
    body = DEPLOY.split("ladder_models() {")[1].split("\n}")[0]
    assert "az acr" not in body
    assert "delete" not in body
    assert body.count("az rest --method") == 1  # invocations, not the comment
    assert "/deployments/$model?" in body


def test_teardown_deletes_the_registry_and_nothing_wider() -> None:
    """teardown is the mid-project cost stop: exactly the registry, never
    the group, because the AI resource and its deployments live there and
    the estate must stay ready for the next sweep. The one group-wide
    deletion is decommission, pinned separately below."""
    body = DEPLOY.split("teardown() {")[1].split("\n}")[0]
    assert "az acr delete" in body
    assert "az group delete" not in body


def test_decommission_is_the_only_group_delete_and_demands_the_name() -> None:
    """The end-of-project clean sheet (owner's request, 2026-08-06): the
    script's single `az group delete` lives in decommission alone, behind
    a typed-resource-group-name confirmation on top of az's own prompt,
    and it purges the soft-deleted AI account afterwards so nothing of
    the project lingers in any recycle bin."""
    assert DEPLOY.count("az group delete") == 1
    body = DEPLOY.split("decommission() {")[1].split("\n}")[0]
    assert "az group delete" in body
    assert "Type the resource group name" in body
    assert '[ "$answer" != "$RG" ]' in body
    assert "cognitiveservices account purge" in body


def test_house_style_reaches_the_infra_files() -> None:
    assert "—" not in BICEP + DEPLOY  # no em-dashes anywhere
    assert "\u2013" not in BICEP + DEPLOY  # no en-dashes either
