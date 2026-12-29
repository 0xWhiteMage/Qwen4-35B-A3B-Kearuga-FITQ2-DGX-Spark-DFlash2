#!/usr/bin/env bash
set -u
cd /opt/bench/recipe || exit 2
git fetch origin main || exit 3
git checkout main >/dev/null 2>&1 || true
git pull --ff-only origin main || exit 4
export ORDER_SPEC='fp8 base fp8_suffix suffix suffix fp8_suffix base fp8'
export OUT=/opt/bench/results/lever-abba-fp8pruned
export TF_BIN=/opt/bench/tf-src/zig-out/native/bin/tensorfold-native
bash scripts/tf_lever_abba.sh
