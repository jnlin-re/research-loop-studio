#!/usr/bin/env bash
echo "--- GPUS"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- 2ND-CARD AUDIT"
cat ~/.gpu_temp_2nd_card_audit.jsonl 2>/dev/null || echo "no 2nd-card audit entries"
echo "--- LOCK OWNER"
cat ~/.gpu0_owner.json 2>/dev/null || echo "lock free"
echo "--- NET"
for u in https://hf-mirror.com https://huggingface.co https://modelscope.cn https://github.com; do
  curl -s -o /dev/null -m 8 -w "$u => %{http_code} %{time_total}s\n" "$u" || echo "$u => FAIL"
done
echo "--- OUTPUTS"
ls -la ~/autoresearch-wam/outputs/
