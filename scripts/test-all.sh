#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
OS="$(uname -s)"

# Portable, platform-independent causal-context verification (runs everywhere).
sh scripts/build-native.sh
./native/build/test-sequence
python3 scripts/test-sequence-service.py
CXX="${CXX:-c++}"
$CXX -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -ffp-contract=off \
  native/test-sequence.cpp -o native/build/test-sequence-san
./native/build/test-sequence-san
$CXX -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -ffp-contract=off \
  native/portable/service.cpp -o native/build/service-portable-san
SEQ_SERVICE="$(pwd)/native/build/service-portable-san" python3 scripts/test-sequence-service.py

if [ "$OS" = "Darwin" ]; then
 # Original GEMM/Metal baseline suite (macOS only; Metal device required).
 npm run test:native
 python3 scripts/test-service.py
 ./native/test-cpu
fi

npm run typecheck
npm test
npm run build
