#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p native/build
OS="$(uname -s)"

# Platform-independent C++17 sequence semantics and the portable CPU service.
# -ffp-contract=off keeps the scalar fp32 accumulation order identical to the
# Metal kernel, so whole-vs-segmented parity is exact (bit-identical).
CXX="${CXX:-c++}"
$CXX -std=c++17 -O3 -fno-fast-math -ffp-contract=off native/test-sequence.cpp -o native/build/test-sequence
$CXX -std=c++17 -O3 -fno-fast-math -ffp-contract=off native/portable/service.cpp -o native/build/service-portable

if [ "$OS" = "Darwin" ]; then
 clang++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off -fobjc-arc -framework Foundation -framework Metal native/bench.mm -o native/bench
 clang++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off -fobjc-arc -framework Foundation -framework Metal native/service.mm -o native/service
 clang++ -std=c++17 -O1 -g -fsanitize=address,undefined native/test-cpu.cpp -o native/test-cpu
else
 echo "non-Darwin host ($OS): built portable CPU artifacts only; Metal .mm targets skipped"
fi
