#!/usr/bin/env bash

set -eou pipefail

local_repo=${LOCAL_REPO?Variable LOCAL_REPO is required}
colpali_model_name=${COLPALI_MODEL_NAME:-"vidore/colqwen2-v1.0"}
trust_remote_code=${TRUST_REMOTE_CODE:-"false"}

docker build \
  --build-arg "COLPALI_MODEL_NAME=$colpali_model_name" \
  --build-arg "TRUST_REMOTE_CODE=$trust_remote_code" \
  -t "$local_repo" .
