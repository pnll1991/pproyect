#!/usr/bin/env bash
# Dedicated sm_86 build. Never writes the installed qwen4_fast_iq.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
mkdir -p build
case "${1:-}" in
    --test)
        for name in qwen4_request_test qwen4_prefill_test qwen4_draft_bridge_test; do
            g++ -std=c++17 -O2 -Wall -Wextra -Werror "tests/$name.cpp" -o "build/$name"
            "build/$name"
        done
        ;;
    "")
        binary=build/qwen4_fast_iq_bridge
        stage=$(mktemp -d build/.draft-bridge.XXXXXXXX)
        trap 'rm -f -- "$stage/engine"; rmdir -- "$stage"' EXIT
        nvcc -O3 -std=c++17 --use_fast_math -gencode arch=compute_86,code=sm_86 \
            third_party/qwen4_fast/csrc/engine_iq.cu -lcublas -lpthread -o "$stage/engine"
        mv -fT -- "$stage/engine" "$binary"
        sha256sum "$binary"
        ;;
    *) echo "Usage: $0 [--test]" >&2; exit 2 ;;
esac
