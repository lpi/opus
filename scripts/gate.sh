#!/usr/bin/env bash
# Copyright (c) 2026 Li Pi
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# - Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
#
# - Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
#
# - Neither the name of Internet Society, IETF or IETF Trust, nor the
# names of specific contributors, may be used to endorse or promote
# products derived from this software without specific prior written
# permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# The rule of this fork is: the same output as upstream's C code at the same
# commit, built by the same compiler with the same options. This script builds
# both and compares them.
#
#   scripts/gate.sh [--full] [--fuzz SECONDS] [--jobs N] [--upstream REF]
#                   [--work DIR] [--no-suite]
#
#   --full        every feature for every job and longer signals (default: a cut)
#   --fuzz        length of the differential fuzz for each build and level (60)
#   --jobs        processes at a time (default: the number of cores)
#   --upstream    upstream's branch (upstream/main); the merge base with HEAD is
#                 what the fork is compared with
#   --work        where to build (build-gate in the source tree, ignored by git)
#   --no-suite    leave out upstream's own tests
#
# Environment: CC, GATE_CMAKE (more CMake arguments), GATE_RUN (a command to
# start the programs with), OPUS_MODEL_DIR (a directory that already has
# upstream's model archive).
#
# What is compared: "upstream" is the merge base built with its intrinsics,
# assembly and run-time detection off. Its SIMD code is allowed to differ from
# its C code in floating point, so that is not the reference here. Two builds:
# -O2 with the float approximations (the default of upstream's configure) and
# -O3 without them (the default of its CMake files). Both have custom modes,
# deep PLC, DRED and OSCE.
#
# GCC on arm64 is a special case: it fuses products and sums where its optimiser
# finds them, and upstream's C at -O2 and at -O3 differs in the last bits. The
# fork always gives the output of -O3 there, so upstream is built with -O3 for
# both comparisons. Clang and x86-64 do not have this problem.
#
# Exit code: 0 the same everywhere, 1 a difference or a failed test, 2 the gate
# could not run.
set -u
cd "$(dirname "$0")/.." || exit 2
top=$PWD
size= fuzz=60 jobs= ref=upstream/main work=$top/build-gate suite=1
while [ $# -gt 0 ]; do
  case $1 in
    --full) size=full ;;
    --fuzz) fuzz=$2; shift ;;
    --jobs) jobs=$2; shift ;;
    --upstream) ref=$2; shift ;;
    --work) work=$2; shift ;;
    --no-suite) suite= ;;
    *) sed -n '/^# The rule/,/^set -u/p' "$0" | sed '$d;s/^# \{0,1\}//'; exit 2 ;;
  esac
  shift
done
stop() { echo "gate: cannot run: $*" >&2; exit 2; }
[ -n "$jobs" ] || jobs=$(getconf _NPROCESSORS_ONLN)
CC=${CC:-cc}
base=$(git merge-base HEAD "$ref") || stop "no merge base with $ref (git fetch upstream?)"
mkdir -p "$work/log" || stop "no directory $work"
work=$(cd "$work" && pwd)
start=$SECONDS
failed=0

echo "fork      $(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo ' with local changes')"
echo "upstream  $(git log -1 --format='%h %cs %s' "$base")"
echo "compiler  $($CC --version | head -1)"

# 1. Without the fork's macros every upstream file must still be upstream's text.
if python3 scripts/check-upstream-files.py "$base" > "$work/log/files" 2>&1; then
  echo "ok        $(tail -1 "$work/log/files")"
else
  echo "FAILED    upstream files:"; cat "$work/log/files"; failed=1
fi

# 2. The two trees, with upstream's model data.
rm -rf "$work/upstream" && mkdir -p "$work/upstream" "$work/fork" || stop "no directory"
git archive "$base" | tar -x -C "$work/upstream" || stop "git archive"
git ls-files -z | while IFS= read -r -d '' f; do [ -f "$f" ] && printf '%s\0' "$f"; done > "$work/files"
tar -c --null -T "$work/files" -f - | tar -x -C "$work/fork" || stop "copy of the source"
for t in upstream fork; do
  model=$(sed -n 's/^dnn\/download_model.sh "\(.*\)"$/\1/p' "$work/$t/autogen.sh")
  archive=opus_data-$model.tar.gz
  [ -f "$work/$archive" ] || { [ -n "${OPUS_MODEL_DIR:-}" ] && cp "$OPUS_MODEL_DIR/$archive" "$work/"; }
  [ -f "$work/$archive" ] && ln -f "$work/$archive" "$work/$t/$archive"
  (cd "$work/$t" && sh dnn/download_model.sh "$model") > "$work/log/model-$t" 2>&1 || stop "model data, see $work/log/model-$t"
  [ -f "$work/$archive" ] || ln "$work/$t/$archive" "$work/$archive"
  echo 'PACKAGE_VERSION="0"' > "$work/$t/package_version"
done

# 3. The builds.
build() { # name tree arguments
  local dir=$work/build-$1 src=$work/$2; shift 2
  cmake -S "$src" -B "$dir" -DCMAKE_C_COMPILER="$CC" -DBUILD_SHARED_LIBS=ON -DOPUS_CUSTOM_MODES=ON \
    -DOPUS_DEEP_PLC=ON -DOPUS_DRED=ON -DOPUS_OSCE=ON ${GATE_CMAKE:-} "$@" > "$dir.log" 2>&1 &&
    cmake --build "$dir" -j "$jobs" >> "$dir.log" 2>&1 || stop "build failed, see $dir.log"
}
o2="-DCMAKE_BUILD_TYPE=None -DCMAKE_C_FLAGS=-O2 -DOPUS_FLOAT_APPROX=ON"
o3="-DCMAKE_BUILD_TYPE=Release"
build fork-o2 fork $o2
build fork-o3 fork $o3
if $CC -dM -E - < /dev/null | grep -q __aarch64__ && ! $CC -dM -E - < /dev/null | grep -q __clang__; then
  echo "reference -O3 for both builds (GCC on arm64)"
  o2=$(echo "$o2" | sed 's/=-O2/=-O3/')
fi
build upstream-o2 upstream $o2 -DOPUS_DISABLE_INTRINSICS=ON
build upstream-o3 upstream $o3 -DOPUS_DISABLE_INTRINSICS=ON
target=$(sed -n 's/^-- Fast kernels: //p' "$work/build-fork-o3.log" | tail -1)
[ -n "$target" ] || stop "the kernels do not cover this target, compiler or configuration"
$CC -O2 -I include scripts/gate/compare.c -o "$work/compare" -ldl -lm || stop "scripts/gate/compare.c"
library() { ls "$work/build-$1"/libopus.so "$work/build-$1"/libopus.dylib 2>/dev/null | head -1; }

# 4. Every level the CPU offers, the lower ones forced.
case $target in
  arm64)
    if [ "$(uname -s)" = Darwin ]; then
      has() { [ "$(sysctl -n "hw.optional.arm.FEAT_$1" 2>/dev/null)" = 1 ]; }
    else
      has() { case $1 in DotProd) grep -qw asimddp /proc/cpuinfo ;; *) grep -qw i8mm /proc/cpuinfo ;; esac; }
    fi
    levels="neon:OPUS_FORCE_NO_DOTPROD=1,OPUS_FORCE_NO_I8MM=1"
    has DotProd && levels="dotprod:OPUS_FORCE_NO_I8MM=1 $levels"
    has DotProd && has I8MM && levels="i8mm:OPUS_X=0 $levels" ;;
  *)
    levels="c:OPUS_X86_LEVEL=c"
    if [ -n "${GATE_X86_CPU:-}" ]; then cpu=$GATE_X86_CPU; else cpu=$(grep -m1 '^flags' /proc/cpuinfo); fi
    case " $cpu " in *" avx2 "*) levels="avx2:OPUS_X86_LEVEL=avx2 $levels" ;; esac
    case " $cpu " in *" avx512_vnni "*) levels="avx512:OPUS_X=0 $levels" ;; esac ;;
esac
echo "kernels   $target, levels: $(for l in $levels; do printf '%s ' "${l%%:*}"; done)"

total() { # adds up the "same:" lines of the files
  cat "$@" | awk '/^same:/ { for (i = 2; i <= NF; i++) { split($i, a, "="); if (!(a[1] in n)) order[++k] = a[1]; n[a[1]] += a[2] } }
    END { for (i = 1; i <= k; i++) printf "%s %.0f%s", order[i], n[order[i]], (i < k ? ", " : "") }'
}
compare() { # label environment build mode: runs one process for each job
  local label=$1 vars=$2 b=$3 mode=$4 i pids= bad=0 out=$work/log/$1
  local fork up; fork=$(library "fork-$b"); up=$(library "upstream-$b")
  rm -f "$out".*
  for i in $(seq 0 $((jobs - 1))); do
    if [ "$mode" = matrix ]; then set -- matrix "$i" "$jobs" $size; else set -- fuzz "$((seed + i * 1000000))" "$fuzz"; fi
    env $(echo "$vars" | tr , ' ') ${GATE_RUN:-} "$work/compare" "$fork" "$up" "$@" > "$out.$i" 2>&1 &
    pids="$pids $!"
  done
  for i in $pids; do wait "$i" || bad=$((bad + 1)); done
  if [ $bad = 0 ]; then echo "same      $label: $(total "$out".*)"
  else echo "FAILED    $label, $bad of $jobs processes:"; grep -hv '^same:' "$out".* | head -8; failed=1; fi
}
seed=$(date +%s)
for b in o2 o3; do
  for l in $levels; do
    compare "matrix-$b-${l%%:*}" "${l#*:}" $b matrix
    [ "$fuzz" = 0 ] || compare "fuzz-$b-${l%%:*}" "${l#*:}" $b fuzz
    seed=$((seed + 1000))
  done
done

# 5. Upstream's tests on the fork at every level. The three build systems run
# different sets of them, the one of CMake is the smallest.
if [ -n "$suite" ]; then
  if [ -n "${GATE_CMAKE:-}${GATE_RUN:-}" ]; then kind=cmake
  elif command -v meson > /dev/null && command -v ninja > /dev/null; then kind=meson
  else kind=cmake; fi
  dir=$work/suite-$kind
  if [ $kind = meson ]; then
    rm -rf "$dir"
    CC=$CC meson setup "$dir" "$work/fork" -Dcustom-modes=true -Ddeep-plc=enabled -Ddred=enabled -Dosce=enabled -Ddocs=disabled > "$dir.log" 2>&1 &&
      ninja -C "$dir" >> "$dir.log" 2>&1 || stop "build failed, see $dir.log"
  else
    build suite fork $o3 -DBUILD_SHARED_LIBS=OFF -DOPUS_BUILD_TESTING=ON; dir=$work/build-suite
  fi
  for l in $levels; do
    if [ $kind = meson ]; then env $(echo "${l#*:}" | tr , ' ') meson test -C "$dir" --num-processes "$jobs" -t 5 > "$work/log/suite-${l%%:*}" 2>&1
    else (cd "$dir" && env $(echo "${l#*:}" | tr , ' ') ctest -j "$jobs") > "$work/log/suite-${l%%:*}" 2>&1; fi
    if [ $? = 0 ]; then echo "ok        upstream's tests ($kind) at ${l%%:*}: $(sed -n 's/^Ok: *//p;s/.*tests passed.* out of //p' "$work/log/suite-${l%%:*}") passed"
    else echo "FAILED    upstream's tests at ${l%%:*}, see $work/log/suite-${l%%:*}"; failed=1; fi
  done
fi

if [ $failed = 0 ]; then echo "PASSED    in $((SECONDS - start)) s"; else echo "NOT THE SAME, logs in $work/log"; fi
exit $failed
