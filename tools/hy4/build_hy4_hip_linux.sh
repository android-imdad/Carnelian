#!/usr/bin/env bash
# Build strata-hy4 (HIP, GGUF + legacy .strata) from source on Linux (GLIBC <= 2.35 compatible).
# Env:
#   ROCM_PATH (default /opt/rocm)
#   HY4_ARCH  (default "gfx1030;gfx1100;gfx1151;gfx1201" — RDNA2 + RDNA3 + RDNA3.5 UMA + RDNA4;
#              set to a single arch like gfx1201 or gfx1151 for fast local builds)
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
ROCM=${ROCM_PATH:-/opt/rocm}
ARCH=${HY4_ARCH:-"gfx1030;gfx1100;gfx1151;gfx1201"}
OUT="$R/build-hy4"
mkdir -p "$OUT/obj"
E="$R/engine"
RUN="$E/src/hy4flash/run"
Z="$E/third_party/zstd-dec"
INC="-I$E/include -I$RUN -I$Z -I$Z/common -I$E/third_party/stb"
OFFLOAD=""
for a in ${ARCH//;/ }; do OFFLOAD="$OFFLOAD --offload-arch=$a"; done
CXX="$ROCM/lib/llvm/bin/clang++"
CC="$ROCM/lib/llvm/bin/clang"
[ -x "$CXX" ] || CXX="$ROCM/llvm/bin/clang++"
[ -x "$CC" ] || CC="$ROCM/llvm/bin/clang"
HY4_VER=$(sed -n 's/.*project(strata VERSION \([0-9][0-9.]*\).*/\1/p' "$E/CMakeLists.txt" | head -n1)
VER_DEFS=""
[ -n "$HY4_VER" ] && VER_DEFS="$VER_DEFS -DHY4_VERSION=\"$HY4_VER\""
if [ -f "$R/CARNELIAN_VERSION" ]; then
  CARN_VER=$(tr -d ' \t\r\n' < "$R/CARNELIAN_VERSION")
  [ -n "$CARN_VER" ] && VER_DEFS="$VER_DEFS -DCARNELIAN_VERSION=\"$CARN_VER\""
fi
objs=()
pids=()
for c in "$Z"/common/*.c "$Z"/decompress/*.c; do
  o="$OUT/obj/zstd_$(basename "$c" .c).o"
  if [ ! "$o" -nt "$c" ]; then
    rm -f "$o"
    "$CC" -O3 -DZSTD_DISABLE_ASM=1 -DXXH_NAMESPACE=ZSTD_ $INC -c "$c" -o "$o" &
    pids+=("$!")
  fi
  objs+=("$o")
done
for c in "$E/src/artifact/strata_reader.cpp" "$E/src/quant/sk_codecs.cpp" "$RUN/hy4_engram.cpp" "$RUN/hy4_cpu_k512.cpp"; do
  o="$OUT/obj/$(basename "$c" .cpp).o"
  if [ ! "$o" -nt "$c" ]; then
    rm -f "$o"
    "$CXX" -std=c++20 -O3 -pthread $INC -c "$c" -o "$o" &
    pids+=("$!")
  fi
  objs+=("$o")
done
# hy4_cpu_experts.cpp gets AVX2/FMA/F16C on x86_64; hy4_cpu_k512.cpp uses its own AVX-512 target attributes.
AVX2_FLAGS=""
case "$(uname -m)" in x86_64|amd64) AVX2_FLAGS="-mavx2 -mfma -mf16c" ;; esac
o="$OUT/obj/hy4_cpu_experts.o"
if [ ! "$o" -nt "$RUN/hy4_cpu_experts.cpp" ]; then
  rm -f "$o"
  "$CXX" -std=c++20 -O3 $AVX2_FLAGS -pthread $INC -c "$RUN/hy4_cpu_experts.cpp" -o "$o" &
  pids+=("$!")
fi
objs+=("$o")
rc=0; for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=$?; done; [ "$rc" -eq 0 ] || exit "$rc"
pids=()
for c in "$RUN/mla_attn.hip.cpp" "$RUN/hy4_main.hip.cpp"; do
  o="$OUT/obj/$(basename "$c" .cpp).o"
  rm -f "$o"
  "$CXX" -x hip $OFFLOAD --rocm-path="$ROCM" -std=c++20 -O3 -Wno-unused-result -Wno-unused-value -Wno-deprecated-declarations $VER_DEFS $INC -c "$c" -o "$o" &
  pids+=("$!")
  objs+=("$o")
done
rc=0; for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=$?; done; [ "$rc" -eq 0 ] || exit "$rc"
"$CXX" $OFFLOAD --rocm-path="$ROCM" "${objs[@]}" -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" -lamdhip64 -lpthread -lm -o "$OUT/strata-hy4"
echo "built $OUT/strata-hy4 (arch=$ARCH)"
