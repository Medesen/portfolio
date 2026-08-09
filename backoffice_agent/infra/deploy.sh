#!/usr/bin/env bash
#
# The Stage 8 estate, created and driven in one place. Owner-run: every
# subcommand here changes Azure state or spends money, which is why the
# session assistant writes this file and never executes it.
#
#   ./infra/deploy.sh            deploy everything (idempotent, safe to re-run)
#   ./infra/deploy.sh doctor     start a job execution that runs doctor only:
#                                proves pull, identity and environment,
#                                contacts no model, spends nothing on tokens
#   ./infra/deploy.sh sweep      start the real thing: a full S2 sweep on the
#                                workhorse, results uploaded to blob storage.
#                                Extra arguments after system and model pass
#                                straight to `backoffice run` as overrides,
#                                e.g.: ./infra/deploy.sh sweep s2 gpt-5-mini failure_rate=0.1
#   ./infra/deploy.sh failure-sweep
#                                Stage 9's grid: seven executions, one per
#                                failure rate from 0 to 0.3, all started at
#                                once and left to Azure. Walk away; download
#                                when the execution list shows all Succeeded
#   ./infra/deploy.sh idempotency-sweep
#                                Stage 11's two arms: the phantom-failure
#                                condition with the repeat guardrail off
#                                (limit 999) and strict (limit 1), started
#                                in parallel. Same walk-away rhythm
#   ./infra/deploy.sh download   pull the results container down to
#                                outputs/cloud-results/
#   ./infra/deploy.sh ladder-models
#                                Stage 12: add the gpt-5 and gpt-5-nano
#                                deployments to the existing AI resource.
#                                Free to create, no standing cost, no
#                                registry involved; tokens bill per use
#
# Subcommands exist so nothing long is ever pasted into a terminal: a pasted
# resource id once picked up a line break from terminal wrapping and Azure
# answered with a plain-text Bad Request (2026-08-03). Scripts do not wrap.
#
# Cost, so it is never a surprise: ACR Basic is about $5 a month billed
# daily (the sole always-on cost; roughly 17 cents a day while it exists),
# Log Analytics and storage are pennies at this volume, and the job's
# compute sits inside the Container Apps monthly free grant (a four-hour
# sweep at 0.5 vCPU is 7,200 vCPU-seconds against the 180,000 granted).
# The resource group is the cost boundary: portal cost analysis filtered to
# rg-backoffice-agent answers "what has Stage 8 cost" in one view.

set -euo pipefail

RG="rg-backoffice-agent"
DEPLOYMENT="backoffice-stage8"
JOB="job-backoffice-agent"
BASE="backoffice-agent"

# Work from the project root so the image build context is the same one
# `make docker-build` uses, .dockerignore included. That matters: the
# .dockerignore exclusions (.env above all) protect the context that
# `az acr build` uploads to the cloud builder, not just a local build.
cd "$(dirname "$0")/.."

# Fetch a deployment output into a shell variable, never a paste.
output() {
  az deployment group show -g "$RG" -n "$DEPLOYMENT" \
    --query "properties.outputs.$1.value" -o tsv
}

deploy() {
  echo "== phase 1 of 3: everything except the job (so the registry exists)"
  az deployment group create -g "$RG" -n "$DEPLOYMENT" \
    -f infra/main.bicep -p deployJob=false

  # The image tag is the commit the image was built from, so a result in
  # blob storage names the exact code that produced it.
  TAG="$(git rev-parse --short HEAD)"
  if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "WARNING: the working tree is dirty; the image will be tagged $TAG"
    echo "but will not exactly match that commit. Commit first for a clean story."
  fi

  REGISTRY="$(output registryName)"
  echo "== phase 2 of 3: build and push the image (cloud build, ~2 minutes)"
  az acr build --registry "$REGISTRY" -t "$BASE:$TAG" .

  echo "== phase 3 of 3: the job itself"
  az deployment group create -g "$RG" -n "$DEPLOYMENT" \
    -f infra/main.bicep -p deployJob=true -p "imageTag=$TAG"

  echo
  echo "Deployed. Next: ./infra/deploy.sh doctor   (the free cloud smoke)"
  echo "Then:          ./infra/deploy.sh sweep    (the real, paid sweep)"
}

doctor() {
  # No command override: the image's entrypoint runs doctor and exits.
  az containerapp job start -g "$RG" -n "$JOB"
  echo
  echo "Started. Logs: portal -> Container Apps job -> execution history,"
  echo "or query the Log Analytics workspace log-${BASE}."
}

start_execution() {
  # Start one job execution running `backoffice run` with the overrides in
  # $1, chained with the upload. Run and upload share ONE execution,
  # deliberately: each execution is a fresh replica with an ephemeral
  # filesystem, so a separate upload execution would find nothing to
  # upload. out_dir is fixed so the glob matches exactly the directory
  # this run wrote.
  #
  # The override travels as a file, not as --command: the CLI's own parser
  # reads the container shell's "-c" as a CLI flag and refuses (found live
  # 2026-08-06). So: fetch the job's deployed template, which already
  # carries the right image and every environment variable, inject only the
  # command, and hand the file to --yaml. JSON is valid YAML, so the
  # fetched template passes through otherwise untouched.
  local overrides="$1"
  local override
  override="$(mktemp)"
  az containerapp job show -g "$RG" -n "$JOB" --query properties.template -o json \
    | python3 -c "
import json
import sys

template = json.load(sys.stdin)
template['containers'][0]['command'] = [
    '/bin/sh',
    '-c',
    'backoffice run $overrides dry_run=false out_dir=outputs/cloud && backoffice upload outputs/cloud/*',
]
json.dump(template, sys.stdout)
" > "$override"
  az containerapp job start -g "$RG" -n "$JOB" --yaml "$override"
  rm -f "$override"
}

sweep() {
  local system="${1:-s2}"
  local model="${2:-gpt-5-mini}"
  local extra="${*:3}"
  start_execution "system=$system model_label=$model${extra:+ $extra}"
  echo
  echo "Started: $system on $model${extra:+ ($extra)}, results to the blob container when done."
  echo "Watch:  az containerapp job execution list -g $RG -n $JOB -o table"
  echo "Fetch them with: ./infra/deploy.sh download"
}

failure_sweep() {
  # Stage 9's grid, started in parallel and left to Azure: seven
  # executions, one per rate, each measuring its own episodes strictly
  # sequentially. Per-episode wall-clock therefore stays a property of
  # the model; only the grid's total duration reflects our concurrency,
  # and that number is never published as a model property (PLAN.md
  # 3.0.1 has the rule). The parallelism is safe for the workhorse
  # alone: seven arms of sequential episodes stay far under gpt-5-mini's
  # 500 requests per minute, but would throttle a 20-per-minute model
  # (DeepSeek, Kimi), so those must be swept one arm at a time with
  # ./infra/deploy.sh sweep instead.
  #
  # Rate 0 is started explicitly rather than assumed from Stage 8: the
  # baseline arm belongs to the same image, the same day and the same
  # config snapshot discipline as the six arms it anchors.
  local system="${1:-s2}"
  local model="${2:-gpt-5-mini}"
  if [ "$model" != "gpt-5-mini" ]; then
    echo "WARNING: parallel arms will throttle $model (20 requests/minute cap)."
    echo "Use ./infra/deploy.sh sweep $system $model failure_rate=<r> one arm at a time."
    exit 1
  fi
  for rate in 0 0.05 0.1 0.15 0.2 0.25 0.3; do
    start_execution "system=$system model_label=$model failure_rate=$rate"
    echo "started: failure_rate=$rate"
  done
  echo
  echo "Seven executions running. Nothing more to do here; close the laptop."
  echo "Watch:  az containerapp job execution list -g $RG -n $JOB -o table"
  echo "When all show Succeeded: ./infra/deploy.sh download"
}

idempotency_sweep() {
  # Stage 11's two arms, started in parallel and left to Azure. Both run
  # the phantom-failure condition (the first state-changing success in
  # each episode reports a timeout it did not have; tools/phantom.py) on
  # S2; what separates them is the repeat-execution guardrail. Limit 999
  # is the guardrail effectively off, so the model's own retry executes
  # and its propensity to refund twice is measured; limit 1 is the strict
  # mitigation, so an identical retry is refused by the harness and what
  # is measured is whether the mitigation works, including the nastier
  # follow-up it cannot catch (a non-identical second attempt). Review
  # finding H2 pinned the two arms; the plan's Stage 11 section has the
  # reasoning. The system is fixed at s2 because the config layer refuses
  # phantom_failure on the single-call arms (they never see a result, so
  # a lie cannot reach them); accepting a system argument here would only
  # offer a slower way to hit that refusal in the cloud.
  #
  # Workhorse only, the failure-sweep reasoning restated: two parallel
  # arms sit far under gpt-5-mini's 500 requests per minute but would
  # throttle a 20-per-minute model (DeepSeek, Kimi), which must go one
  # arm at a time through ./infra/deploy.sh sweep instead.
  local model="${1:-gpt-5-mini}"
  if [ "$model" != "gpt-5-mini" ]; then
    echo "WARNING: parallel arms will throttle $model (20 requests/minute cap)."
    echo "Use ./infra/deploy.sh sweep s2 $model phantom_failure=true s2_repeat_limit=<n>"
    echo "one arm at a time instead."
    exit 1
  fi
  for limit in 999 1; do
    start_execution "system=s2 model_label=$model phantom_failure=true s2_repeat_limit=$limit"
    echo "started: phantom_failure=true s2_repeat_limit=$limit"
  done
  echo
  echo "Two executions running. Nothing more to do here; close the laptop."
  echo "Watch:  az containerapp job execution list -g $RG -n $JOB -o table"
  echo "When both show Succeeded: ./infra/deploy.sh download"
}

download() {
  ACCOUNT="$(output storageAccountName)"
  mkdir -p outputs/cloud-results
  # --overwrite because the container accumulates runs: a second download
  # re-fetches earlier sweeps' blobs onto their existing local copies, and
  # refusing on those would abort the batch halfway (same bytes, no loss).
  az storage blob download-batch --auth-mode login --overwrite \
    --account-name "$ACCOUNT" --source results \
    --destination outputs/cloud-results
  echo
  echo "Results are in outputs/cloud-results/."
}

grant_read() {
  # One-time: give the signed-in user read access to the results container.
  # The job's identity writes; the operator reads; subscription Owner alone
  # is control-plane and can do neither. Lives here as a subcommand because
  # even a three-line block wraps when pasted into a terminal (2026-08-06,
  # the second wrapped-paste failure; the first was 2026-08-03).
  local me scope
  me="$(az ad signed-in-user show --query id -o tsv)"
  scope="$(az storage account show -g "$RG" -n "$(output storageAccountName)" \
    --query id -o tsv)/blobServices/default/containers/results"
  az role assignment create --assignee-object-id "$me" \
    --assignee-principal-type User --role "Storage Blob Data Reader" \
    --scope "$scope"
  echo
  echo "Granted: read-only on the results container, for your identity."
  echo "Allow a few minutes to propagate, then: ./infra/deploy.sh download"
}

ladder_models() {
  # Stage 12's two new model deployments on the EXISTING AI resource:
  # gpt-5 (the ladder's ceiling; one deployment serves both the default
  # and the reasoning-minimal arm, which differ only per request) and
  # gpt-5-nano (the bottom rung: the model the plan wanted at Stage 0,
  # when its quota was zero in every region; the 2026-08-07 recon found
  # quota available). Deployments are free to create and hold no
  # standing cost; only tokens used bill. The registry is not involved:
  # Stage 12 runs locally, and teardown's clean sheet stays clean.
  #
  # NoAutoUpgrade, like every deployment here: Azure's default policy
  # upgrades models in place when a new default version ships, which
  # would corrupt published numbers with nothing to signal it (the
  # PLAN.md risk table has carried this since Stage 0). Version and
  # capacity are pinned below; 500 GlobalStandard units matches the
  # workhorse's allocation and leaves half the gpt-5 quota free.
  #
  # Idempotent: a deployment that already exists is reported and left
  # alone, so re-running after a partial failure is safe.
  #
  # az rest rather than `deployment create`, found live 2026-08-07: the
  # installed CLI (2.89.0) has no --version-upgrade-option flag, and
  # creating without it would take Azure's auto-upgrade default, the
  # exact silent-corruption the risk table forbids. The ARM body below
  # carries the option explicitly and works on any CLI version; its
  # shape and the api-version were read back from the live gpt-5-mini
  # deployment (which carries NoAutoUpgrade from Stage 0) before this
  # was written.
  SUB="$(az account show --query id -o tsv)"
  for entry in "gpt-5:2025-08-07" "gpt-5-nano:2025-08-07"; do
    model="${entry%%:*}"
    version="${entry##*:}"
    if az cognitiveservices account deployment show \
        -g "$RG" -n "$BASE" --deployment-name "$model" -o none 2>/dev/null; then
      echo "$model: already deployed, left alone."
      continue
    fi
    echo "$model: deploying version $version at 500 GlobalStandard units..."
    az rest --method put \
      --url "https://management.azure.com/subscriptions/$SUB/resourceGroups/$RG/providers/Microsoft.CognitiveServices/accounts/$BASE/deployments/$model?api-version=2024-10-01" \
      --body "{
        \"sku\": {\"name\": \"GlobalStandard\", \"capacity\": 500},
        \"properties\": {
          \"model\": {\"format\": \"OpenAI\", \"name\": \"$model\", \"version\": \"$version\"},
          \"versionUpgradeOption\": \"NoAutoUpgrade\"
        }
      }" -o none
    echo "$model: deployed."
  done
  echo
  echo "Before any paid arm, verify the switches on the wire:"
  echo "  .venv/bin/python scripts/probe_models.py gpt-5 gpt-5-minimal gpt-5-nano"
}

teardown() {
  # Deletes ONLY the registry, deliberately. ACR Basic is the estate's one
  # standing cost (about 17 cents a day); the Consumption environment, the
  # per-GB workspace and the storage account all idle at effectively zero.
  # The registry's name derives deterministically from the resource group,
  # so a later ./infra/deploy.sh recreates it under the same name and
  # repushes the image, and the untouched job works again. Never widen THIS
  # command to the resource group: the AI resource and its model deployments
  # live there too, and mid-project the estate must stay ready. The one
  # group-wide deletion is `decommission` below, for the end of the project
  # and nothing earlier.
  REGISTRY="$(output registryName)"
  read -r -p "Delete registry $REGISTRY (the estate's only standing cost)? [y/N] " answer
  if [ "$answer" != "y" ]; then
    echo "Left alone."
    exit 0
  fi
  az acr delete -g "$RG" -n "$REGISTRY"
  echo
  echo "Registry deleted. The estate now costs effectively nothing while idle."
  echo "To run cloud sweeps again: ./infra/deploy.sh   (recreates it, repushes the image)"
}

decommission() {
  # END OF PROJECT ONLY: the clean sheet, and the widest thing this script
  # can do. Deletes the ENTIRE resource group and everything in it (the AI
  # resource and its model deployments with their quota reservations, the
  # storage account and its blobs, the workspace, the environment, the job,
  # the identity, and the registry if one exists), then purges the
  # soft-deleted AI account: AI accounts linger, recoverable and free of
  # charge, in a subscription-level bin until their retention window ends,
  # and the purge empties that bin now so the clean sheet is immediate
  # rather than eventual. Afterwards nothing of this project remains on
  # Azure and nothing can bill, however small.
  #
  # Run this once, after the project is finished and pushed to GitHub.
  # Until that day, `teardown` (registry only) is the command you want.
  # Recreating the estate after decommission needs `az group create -g
  # rg-backoffice-agent -l swedencentral` first, then ./infra/deploy.sh;
  # every published number is committed in git either way.
  echo "END OF PROJECT ONLY. This deletes the ENTIRE resource group $RG:"
  az resource list -g "$RG" --query "[].name" -o tsv | sed 's/^/  - /'
  echo
  if [ -n "$(git log --oneline '@{u}..HEAD' 2>/dev/null)" ]; then
    echo "WARNING: this branch has commits its remote does not. The plan says"
    echo "decommission only after everything is pushed to GitHub."
    echo
  fi
  read -r -p "Type the resource group name ($RG) to confirm: " answer
  if [ "$answer" != "$RG" ]; then
    echo "Left alone."
    exit 0
  fi
  az group delete --name "$RG"
  az cognitiveservices account purge -l swedencentral -g "$RG" -n "$BASE" \
    || echo "(purge reported an error; the soft-deleted account may already be gone)"
  echo
  echo "Decommissioned. Nothing of this project remains on Azure, and nothing bills."
  echo "The subscription and its budget alerts remain; both are free."
}

case "${1:-deploy}" in
  deploy) deploy ;;
  doctor) doctor ;;
  sweep) shift; sweep "$@" ;;
  failure-sweep) shift; failure_sweep "$@" ;;
  idempotency-sweep) shift; idempotency_sweep "$@" ;;
  download) download ;;
  grant-read) grant_read ;;
  ladder-models) ladder_models ;;
  teardown) teardown ;;
  decommission) decommission ;;
  *)
    echo "usage: $0 [deploy|doctor|sweep [system] [model] [overrides...]|failure-sweep|idempotency-sweep|download|grant-read|teardown|decommission]" >&2
    exit 1
    ;;
esac
