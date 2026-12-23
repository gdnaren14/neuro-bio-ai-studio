#!/usr/bin/env bash
set -euo pipefail
cd "${1:?Usage: run_host.sh EXTRACTED_BUNDLE_DIRECTORY}"
g++ -std=c++11 -O2 host.cpp -o nst_host
./nst_host
