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
#                                workhorse, results uploaded to blob storage
#   ./infra/deploy.sh download   pull the results container down to
#                                outputs/cloud-results/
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

sweep() {
  local system="${1:-s2}"
  local model="${2:-gpt-5-mini}"
  # Run and upload chained in ONE execution, deliberately: each execution is
  # a fresh replica with an ephemeral filesystem, so a separate upload
  # execution would find nothing to upload. out_dir is fixed so the glob
  # matches exactly the directory this sweep wrote.
  #
  # The override travels as a file, not as --command: the CLI's own parser
  # reads the container shell's "-c" as a CLI flag and refuses (found live
  # 2026-08-06). So: fetch the job's deployed template, which already
  # carries the right image and every environment variable, inject only the
  # command, and hand the file to --yaml. JSON is valid YAML, so the
  # fetched template passes through otherwise untouched.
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
    'backoffice run system=$system model_label=$model dry_run=false out_dir=outputs/cloud && backoffice upload outputs/cloud/*',
]
json.dump(template, sys.stdout)
" > "$override"
  az containerapp job start -g "$RG" -n "$JOB" --yaml "$override"
  rm -f "$override"
  echo
  echo "Started: $system on $model, results to the blob container when done."
  echo "Watch:  az containerapp job execution list -g $RG -n $JOB -o table"
  echo "Fetch them with: ./infra/deploy.sh download"
}

download() {
  ACCOUNT="$(output storageAccountName)"
  mkdir -p outputs/cloud-results
  az storage blob download-batch --auth-mode login \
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

teardown() {
  # Deletes ONLY the registry, deliberately. ACR Basic is the estate's one
  # standing cost (about 17 cents a day); the Consumption environment, the
  # per-GB workspace and the storage account all idle at effectively zero.
  # The registry's name derives deterministically from the resource group,
  # so a later ./infra/deploy.sh recreates it under the same name and
  # repushes the image, and the untouched job works again. Never widen this
  # to the resource group: the AI resource and its model deployments live
  # there too.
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

case "${1:-deploy}" in
  deploy) deploy ;;
  doctor) doctor ;;
  sweep) shift; sweep "$@" ;;
  download) download ;;
  grant-read) grant_read ;;
  teardown) teardown ;;
  *)
    echo "usage: $0 [deploy|doctor|sweep [system] [model]|download|grant-read|teardown]" >&2
    exit 1
    ;;
esac
