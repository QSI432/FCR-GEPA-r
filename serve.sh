#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  tutor)
    model=${FCR_TUTOR_MODEL:-Qwen/Qwen3-8B}
    revision=${FCR_TUTOR_REVISION:-}
    if [[ -z "$revision" && "$model" == "Qwen/Qwen3-8B" ]]; then
      revision=b968826d9c46dd6066d109eabc6255188de91218
    elif [[ -z "$revision" && "$model" == "meta-llama/Llama-3.1-8B-Instruct" ]]; then
      revision=0e9e39f249a16976918f6564b8830bc894c89659
    fi
    devices=${FCR_TUTOR_GPUS:-0}
    port=${FCR_TUTOR_PORT:-8000}
    ;;
  student)
    model=${FCR_STUDENT_MODEL:-Qwen/Qwen3-32B}
    revision=${FCR_STUDENT_REVISION:-}
    if [[ -z "$revision" && "$model" == "Qwen/Qwen3-32B" ]]; then
      revision=9216db5781bf21249d130ec9da846c4624c16137
    fi
    devices=${FCR_STUDENT_GPUS:-1}
    port=${FCR_STUDENT_PORT:-8001}
    ;;
  audit)
    model=${FCR_AUDIT_MODEL:-meta-llama/Llama-3.3-70B-Instruct}
    revision=${FCR_AUDIT_REVISION:-}
    if [[ -z "$revision" && "$model" == "meta-llama/Llama-3.3-70B-Instruct" ]]; then
      revision=6f6073b423013f6a7d4d9f39144961bfbfbc386b
    fi
    devices=${FCR_AUDIT_GPUS:-2,3}
    port=${FCR_AUDIT_PORT:-8002}
    ;;
  *) echo "Usage: bash serve.sh {tutor|student|audit}" >&2; exit 2 ;;
esac
IFS=, read -r -a ids <<< "$devices"
args=(--model "$model" --dtype bfloat16 --tensor-parallel-size "${#ids[@]}"
      --max-model-len 16384 --gpu-memory-utilization 0.93 --generation-config vllm)
if [[ -n "$revision" ]]; then args+=(--revision "$revision"); fi
mkdir -p "${HF_HOME:-$HOME/.cache/huggingface}"
exec docker run --rm --ipc=host --gpus "\"device=$devices\"" -p "127.0.0.1:$port:8000" \
  -e HF_TOKEN -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
  vllm/vllm-openai:v0.8.5 "${args[@]}"
