---
name: deploy-gke
description: Use when building an image, changing Terraform or Kubernetes manifests for GKE, deploying to cloud, or rolling back a release. Triggers on deploy, terraform, GKE, image tag, or rollback.
disable-model-invocation: true
---

# Deploy to GKE

## Overview

The app runs on GKE with Terraform (`infra/terraform/`), Artifact Registry, and Vertex AI. Images are tagged with the commit SHA; never deploy `latest`. Roll back by deploying the previous tag. Never edit the cluster by hand.

## Steps

1. Keep app changes and infra changes in separate commits.
2. CI builds the image and tags it with the full commit SHA, then pushes to Artifact Registry.
3. Set that tag in the release config. No `latest` anywhere.
4. CI uses Workload Identity Federation. No static cloud keys in the repo or in secrets.
5. Before any production-changing command (`terraform apply`, `kubectl apply`, a rollout), stop and ask the owner. Show the plan or diff first.
6. After deploying, check `/health` and confirm the new tag is running.
7. To roll back, deploy the previous tag. Don't edit deployments in the cluster directly.

## Rules

- Secrets come from Secret Manager, never from values files or the image.
- Never commit `.env` or key files.
