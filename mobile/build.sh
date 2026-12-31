#!/bin/sh
# Rebuilds the network code after a change to net/quoridor_net.c. Needs clang and lld.
cd "$(dirname "$0")" || exit 1
clang --target=wasm32 -O3 -msimd128 -ffast-math -fno-builtin -nostdlib -Wl,--no-entry -Wl,--strip-all \
  -o net/quoridor_net.wasm net/quoridor_net.c
