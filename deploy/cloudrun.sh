#!/usr/bin/env bash
# Deploy the agent server to Google Cloud Run.
#
#   deploy/cloudrun.sh secrets            # once: store API keys in Secret Manager
#   deploy/cloudrun.sh deploy [ORIGIN]    # build and deploy; ORIGIN = the web UI's URL
#   deploy/cloudrun.sh url                # print the service URL
#
# Needs the gcloud CLI, signed in (`gcloud auth login`), with a project selected
# (`gcloud config set project PROJECT_ID`) that has a billing account attached.
# Settings can be overridden: REGION, SERVICE.
set -euo pipefail

PROJECT="$(gcloud config get-value project 2>/dev/null)"
REGION="${REGION:-us-central1}"   # a Tier 1 region, where the free allowance goes furthest
SERVICE="${SERVICE:-research-assistant}"
cd "$(dirname "$0")/.."

[ -n "$PROJECT" ] || { echo "No project selected. Run: gcloud config set project PROJECT_ID" >&2; exit 1; }

secret_exists() { gcloud secrets describe "$1" --project "$PROJECT" >/dev/null 2>&1; }

store_secret() {  # name, required(yes/no)
  local name="$1" required="$2" value
  if secret_exists "$name"; then
    read -rp "$name is already stored. Replace it? [y/N] " answer
    [ "$answer" = "y" ] || return 0
  fi
  read -rsp "Paste $name$([ "$required" = no ] && echo " (Enter to skip)"): " value; echo
  if [ -z "$value" ]; then
    [ "$required" = yes ] && { echo "$name is required." >&2; exit 1; }
    return 0
  fi
  if secret_exists "$name"; then
    printf %s "$value" | gcloud secrets versions add "$name" --project "$PROJECT" --data-file=- >/dev/null
  else
    printf %s "$value" | gcloud secrets create "$name" --project "$PROJECT" --replication-policy automatic --data-file=- >/dev/null
  fi
  gcloud secrets add-iam-policy-binding "$name" --project "$PROJECT" \
    --member "serviceAccount:$RUNTIME_SA" --role roles/secretmanager.secretAccessor >/dev/null
  echo "Stored $name."
}

case "${1:-}" in
  secrets)
    gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
      artifactregistry.googleapis.com secretmanager.googleapis.com --project "$PROJECT"
    NUMBER="$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')"
    RUNTIME_SA="$NUMBER-compute@developer.gserviceaccount.com"
    store_secret GROQ_API_KEY yes
    store_secret LANGSMITH_API_KEY no
    store_secret S2_API_KEY no
    ;;

  deploy)
    ORIGIN="${2:-*}"
    secrets="GROQ_API_KEY=GROQ_API_KEY:latest"
    tracing=false
    if secret_exists LANGSMITH_API_KEY; then
      secrets+=",LANGSMITH_API_KEY=LANGSMITH_API_KEY:latest"; tracing=true
    fi
    secret_exists S2_API_KEY && secrets+=",S2_API_KEY=S2_API_KEY:latest"

    # "^@^" makes @ the separator, so values may contain commas.
    env_vars="^@^MODEL_PROVIDER=groq@CORS_ALLOW_ORIGINS=$ORIGIN@LANGSMITH_TRACING=$tracing"
    env_vars+="@LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com"
    env_vars+="@LANGSMITH_AGENT_ID=research-assistant@LANGSMITH_AGENT_ENVIRONMENT=production"

    # One instance: reviews live in that instance's memory, so every request must reach it.
    # Billed per request (the default), so an idle service costs nothing.
    gcloud run deploy "$SERVICE" --project "$PROJECT" --region "$REGION" --source . \
      --allow-unauthenticated \
      --min-instances 0 --max-instances 1 --concurrency 40 \
      --cpu 1 --memory 1Gi --cpu-boost --timeout 3600 \
      --set-env-vars "$env_vars@LIVE_REVIEWS_PER_DAY=5" --set-secrets "$secrets"
    echo
    echo "Agent server: $(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')"
    ;;

  url)
    gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)'
    ;;

  *)
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
