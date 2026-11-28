#!/usr/bin/env bash
# One-time Garage setup: assign the node layout, import the S3 key from .env, create the buckets
# queue (user uploads), raw (done mirror), reports (lecture statistics).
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
for bucket in "${QUEUE_BUCKET:-queue}" "${S3_BUCKET:-raw}" "${REPORTS_BUCKET:-reports}"; do
  g bucket info "$bucket" >/dev/null 2>&1 || g bucket create "$bucket"
  g bucket allow --read --write --owner "$bucket" --key "$S3_ACCESS_KEY"
done

echo "Garage ready: buckets ${QUEUE_BUCKET:-queue}, ${S3_BUCKET:-raw}, ${REPORTS_BUCKET:-reports}"
