#!/usr/bin/env bash
# Use a fresh cgroup so descendants, including the sampler, share the zero-swap policy.
set -euo pipefail
if (( $# == 0 )); then
    echo "Usage: $0 COMMAND [ARG...]" >&2
    exit 2
fi
exec systemd-run --user --quiet --scope -p MemorySwapMax=0 -- bash -ec '
    cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
    if [[ $(cat "$cg/memory.swap.max") != 0 ]]; then
        echo "Cannot enforce memory.swap.max=0" >&2
        exit 1
    fi
    exec "$@"
' qwen4-noswap "$@"
