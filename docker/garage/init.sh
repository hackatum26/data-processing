#!/usr/bin/env bash
# One-time Garage setup: assign the node layout, import the S3 key from .env, create the raw bucket.
# Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; source .env; set +a

g() { docker compose exec -T garage /garage "$@"; }

node_id=$(g node id -q | cut -d@ -f1)
if g layout show | grep -q "No nodes currently have a role"; then
  g layout assign -z dc1 -c 10G "$node_id"
  g layout apply --version 1
fi

g key info "$S3_ACCESS_KEY" >/dev/null 2>&1 || g key import --yes -n pipeline "$S3_ACCESS_KEY" "$S3_SECRET_KEY"
S3_BUCKET=${S3_BUCKET:-raw}
g bucket info "$S3_BUCKET" >/dev/null 2>&1 || g bucket create "$S3_BUCKET"
g bucket allow --read --write --owner "$S3_BUCKET" --key "$S3_ACCESS_KEY"

echo "Garage ready: bucket '$S3_BUCKET'"
