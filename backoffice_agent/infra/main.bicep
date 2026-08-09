// The Stage 8 estate: everything the cloud sweep needs, declared as one file.
//
// The authentication story this template encodes was measured, not assumed:
// the 2026-08-03 probe proved all three model deployments accept Entra ID
// tokens, and the 2026-08-06 smoke proved our adapter's token path live. So
// there is no Key Vault here, no registry admin user, no storage key and no
// model API key. The job's user-assigned identity carries three narrow role
// grants and that is the whole credential story.
//
// One stated exception to "no secret anywhere": the Container Apps
// environment's Log Analytics wiring below calls listKeys() at deploy time.
// That is ARM fetching the workspace's ingestion key during the deployment,
// under the deployer's identity; no key appears in this file and none reaches
// the job's environment. The platform offers no keyless form of this wiring.
//
// Deployed twice by infra/deploy.sh: first with deployJob=false (everything
// but the job, so the registry exists), then, after the image is pushed, with
// deployJob=true. Both passes are idempotent.

@description('Region for everything; defaults to the resource group\'s own.')
param location string = resourceGroup().location

@description('Short name stem for the resources that allow hyphens.')
param baseName string = 'backoffice-agent'

@description('The existing AIServices resource serving the model deployments.')
param aiAccountName string = 'backoffice-agent'

@description('Deploy the job itself. False on the first pass, before the image exists.')
param deployJob bool = false

@description('Image tag for the job, the git commit the image was built from.')
param imageTag string = 'none'

@description('Seconds before a job execution is stopped. A full sweep is hours, not minutes.')
param replicaTimeoutSeconds int = 14400

// The resource group is the cost boundary (everything Stage 8 creates lives
// in it), and the tags make each resource's purpose legible in cost analysis.
// Tracking ACR's roughly 17 cents a day is a standing obligation.
var tags = {
  project: 'backoffice-agent'
  purpose: 'stage-8-cloud-sweep'
}

// Built-in role ids, verified by read-only lookup 2026-08-06.
// "Cognitive Services User" is the blanket data-plane role; the narrower
// "Cognitive Services OpenAI User" covers only accounts/OpenAI/* and whether
// partner-model inference authorises under that namespace is untested. The
// blanket role also carries a control-plane listkeys action this identity
// will never use; the caution is recorded in PLAN.md's Stage 8 build record.
var cognitiveServicesUserRole = 'a97b65f3-24c7-4388-baec-2e87135dc908'
var storageBlobDataContributorRole = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
var acrPullRole = '7f951dda-4ed3-4680-a7ca-43fe172d538d'

resource ai 'Microsoft.CognitiveServices/accounts@2024-10-01' existing = {
  name: aiAccountName
}

// The job's identity. User-assigned rather than system-assigned, and that is
// a deliberate reversal of the plan's original wording: a system-assigned
// identity does not exist until the job does, but the job's registry section
// must name an identity that can already pull, and the role grants want a
// principal before the job's first execution. User-assigned unties the knot
// and the whole estate deploys in one template.
resource jobIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'id-${baseName}-job'
  location: location
  tags: tags
}

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'log-${baseName}'
  location: location
  tags: tags
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

// Basic tier, decided with the owner 2026-08-06: keeps the pull keyless via
// AcrPull on the job's identity. The admin user stays off; turning it on
// would create exactly the password this design exists to not have.
resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: 'acr${uniqueString(resourceGroup().id)}'
  location: location
  tags: tags
  sku: { name: 'Basic' }
  properties: {
    adminUserEnabled: false
  }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'st${uniqueString(resourceGroup().id)}'
  location: location
  tags: tags
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    supportsHttpsTrafficOnly: true
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource resultsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: 'results'
}

// The three grants. principalType is stated on each so ARM does not race the
// brand-new identity's directory replication and fail the first deploy.
resource inferenceGrant 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(ai.id, jobIdentity.id, cognitiveServicesUserRole)
  scope: ai
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', cognitiveServicesUserRole)
    principalId: jobIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource uploadGrant 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(resultsContainer.id, jobIdentity.id, storageBlobDataContributorRole)
  scope: resultsContainer
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', storageBlobDataContributorRole)
    principalId: jobIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource pullGrant 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(registry.id, jobIdentity.id, acrPullRole)
  scope: registry
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPullRole)
    principalId: jobIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: 'cae-${baseName}'
  location: location
  tags: tags
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        // The one listKeys in the design; see the header for why it does not
        // break the no-secret story.
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

// The job. Manual trigger: nothing runs until the owner starts an execution.
// replicaRetryLimit is zero on purpose: a failed sweep must never rerun
// itself and silently double-spend; rerunning is an owner decision, made
// looking at the failure. Free-grant arithmetic, to verify by measurement:
// 0.5 vCPU for a four-hour ceiling is 7,200 vCPU-seconds against the
// monthly Consumption grant of 180,000, so a sweep should cost nothing in
// compute unless the grant is already spent elsewhere.
resource job 'Microsoft.App/jobs@2024-03-01' = if (deployJob) {
  name: 'job-${baseName}'
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${jobIdentity.id}': {}
    }
  }
  properties: {
    environmentId: environment.id
    configuration: {
      triggerType: 'Manual'
      replicaTimeout: replicaTimeoutSeconds
      replicaRetryLimit: 0
      manualTriggerConfig: {
        parallelism: 1
        replicaCompletionCount: 1
      }
      registries: [
        {
          server: registry.properties.loginServer
          identity: jobIdentity.id
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'backoffice'
          image: '${registry.properties.loginServer}/${baseName}:${imageTag}'
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
          // The image's entrypoint is the backoffice CLI with doctor as the
          // default command, so a plain execution is the cloud smoke: it
          // proves the pull, the identity and the environment, and contacts
          // no model. The sweep overrides the command at start time; see
          // infra/deploy.sh.
          env: [
            {
              // The Stage 8 story: the adapter presents Entra ID tokens and
              // no key exists anywhere in the job.
              name: 'AZURE_FOUNDRY_AUTH'
              value: 'token'
            }
            {
              name: 'AZURE_FOUNDRY_RESOURCE'
              value: aiAccountName
            }
            {
              name: 'AZURE_RESULTS_CONTAINER_URL'
              value: '${storage.properties.primaryEndpoints.blob}results'
            }
            {
              // DefaultAzureCredential picks the managed identity to use
              // from this variable when the identity is user-assigned. A
              // laptop never sets it, so laptop behaviour is unchanged.
              name: 'AZURE_CLIENT_ID'
              value: jobIdentity.properties.clientId
            }
          ]
        }
      ]
    }
  }
}

output registryName string = registry.name
output registryLoginServer string = registry.properties.loginServer
output storageAccountName string = storage.name
output resultsContainerUrl string = '${storage.properties.primaryEndpoints.blob}results'
output jobName string = deployJob ? job.name : '(not deployed yet)'
output jobIdentityClientId string = jobIdentity.properties.clientId
