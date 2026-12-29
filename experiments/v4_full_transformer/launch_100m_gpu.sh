#!/usr/bin/env bash
# Ready-to-run 1-command launcher for 100M+ Full-Layer CPRN-Transformer on GCP 1x NVIDIA L4 Spot
# Cost guard: ~EUR 0.25/h Spot, hard auto-delete at 90 minutes (< EUR 0.40 total from free credit).
# Usage (once Google approves GPUS_ALL_REGIONS >= 1):
#   PROJECT=<your-gcp-project-id> bash experiments/v4_full_transformer/launch_100m_gpu.sh
set -euo pipefail
: "${PROJECT:?Set PROJECT=<your-gcp-project-id>}"
ZONE=${ZONE:-europe-west4-a}
VM=${VM:-cprn-v4-l4-spot}
KEY=${KEY:-$HOME/.ssh/google_compute_engine}

echo "Checking GPUS_ALL_REGIONS quota on $PROJECT..."
gcloud compute project-info describe --project="$PROJECT" --format="value(quotas)" | grep -i "GPUS_ALL_REGIONS" || true

echo "Provisioning 1x NVIDIA L4 Spot VM ($VM) in $ZONE with 90m hard auto-delete..."
gcloud compute instances create "$VM" \
  --project="$PROJECT" \
  --zone="$ZONE" \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --provisioning-model=SPOT \
  --instance-termination-action=DELETE \
  --max-run-duration=90m \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --boot-disk-type=pd-ssd \
  --quiet

trap 'gcloud compute instances delete "$VM" --project="$PROJECT" --zone="$ZONE" --quiet || true' EXIT
IP=$(gcloud compute instances describe "$VM" --project="$PROJECT" --zone="$ZONE" --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
echo "L4 GPU VM ready at $IP -> launching v4 full-layer Transformer + KV-SDPA benchmark on CUDA..."
tar -czf /tmp/cprn_v4_gpu.tar.gz architecture experiments/v4_full_transformer
scp -i "$KEY" -o StrictHostKeyChecking=no /tmp/cprn_v4_gpu.tar.gz "$USER@$IP:~/cprn_v4_gpu.tar.gz"
ssh -i "$KEY" -o StrictHostKeyChecking=no "$USER@$IP" "mkdir -p ~/cprn && tar -xzf ~/cprn_v4_gpu.tar.gz -C ~/cprn && cd ~/cprn && pip install -q transformers datasets && python3 experiments/v4_full_transformer/v4_full_layer_cprn_and_kv_engine.py"
scp -i "$KEY" -o StrictHostKeyChecking=no "$USER@$IP:~/cprn/experiments/v4_full_transformer/v4_full_layer_and_kv_results.json" experiments/v4_full_transformer/
echo "Done! Results saved and L4 Spot VM will now be deleted cleanly."
