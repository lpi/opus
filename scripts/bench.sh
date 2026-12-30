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

# Compares the speed of this fork with unmodified xiph/opus, built the way
# people get it: with its SIMD code and its run-time CPU detection.
#
#   scripts/bench.sh [--stage fetch|build|run|table|all] [--recipe NAME]
#                    [--work DIR] [--cc CC] [--rounds N] [--paced FRAMES]
#                    [--jobs "NAME ..."] [--upstream REF]
#
# Baselines: "1.6.1" is xiph's release of that name, "main" is the commit of
# xiph's main branch that this fork was last merged with. Both and the fork are
# built with the same recipe:
#   debian    configure and flags of the package libopus 1.6.1-1 in Debian
#   cmake     CMake's release build (-O3), plus deep PLC and OSCE
#   homebrew  plain ./configure and -Os, as Homebrew builds its package on macOS
#             (no neural features)
#   default   plain ./configure, so -g -O2 (no neural features)
# The jobs with DRED use a second set of builds with DRED added to all sides.
#
# --stage   fetch the sources, the model data and the audio (needs git, curl,
#           ffmpeg and autotools), build, run, or print the tables of what has
#           run. The stages can be on different machines: copy --work over.
# --paced   one frame every 20 ms, that many frames in a round, instead of
#           back to back
# BENCH_PREFIX in the environment is put before the command that times, for
# example "taskset -c 2".
#
# The fork's x86-64 build is also timed without AVX-512 ("fork-avx2").
set -eu
cd "$(dirname "$0")/.."
top=$PWD
stage=all recipe=debian work=$top/build-bench cc=${CC:-gcc} rounds=21 paced= jobs= ref=upstream/main
while [ $# -gt 0 ]; do
  case $1 in
    --stage) stage=$2 ;; --recipe) recipe=$2 ;; --work) work=$2 ;; --cc) cc=$2 ;; --rounds) rounds=$2 ;;
    --paced) paced=$2 ;; --jobs) jobs=$2 ;; --upstream) ref=$2 ;;
    *) sed -n '/^# Compares/,/^set -eu/p' "$0" | sed '$d;s/^# \{0,1\}//'; exit 2 ;;
  esac
  shift 2
done
mkdir -p "$work"; work=$(cd "$work" && pwd)
is() { [ "$stage" = "$1" ] || [ "$stage" = all ]; }
sum() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
get() { # file sha256 url
  [ -f "$1" ] || curl -sSfL -A "opus-benchmark" -o "$1" "$3"
  [ "$(sum "$1")" = "$2" ] || { echo "bench: wrong checksum: $1" >&2; exit 1; }
}

if is fetch; then
  mkdir -p "$work/src" "$work/audio" "$work/get"
  base=$(git merge-base HEAD "$ref")
  get "$work/get/opus-1.6.1.tar.gz" 6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1 \
    https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz
  # Speech: "Spinning Around" read by Walkeraj for Spoken Wikipedia, CC BY-SA 3.0
  get "$work/get/speech.flac" 2ddfa0611fef225be452b30b025fb2a403169599ce0a8d35c605a5ae92bfd20f \
    https://upload.wikimedia.org/wikipedia/commons/e/e4/En-Spinning_Around-article.flac
  # Music: "Asari Love Song" by Kitty, CC BY-SA 3.0
  get "$work/get/music.flac" f0b7a602db879e3f732855d534dca6cb033408e05b08cbc4dce86269070ed316 \
    https://upload.wikimedia.org/wikipedia/commons/0/09/12_Asari_Love_Song.flac
  pcm() { ffmpeg -v error -nostdin -y -ss "$2" -t "$3" -i "$work/get/$1.flac" -ac "$4" -ar "$5" -f s16le "$work/audio/$6.s16"; }
  pcm speech 20 60 1 48000 speech48
  pcm speech 20 60 1 16000 speech16
  pcm music 40 30 2 48000 music48
  rm -rf "${work:?}/src"; mkdir -p "$work/src/1.6.1" "$work/src/main" "$work/src/fork"
  tar -xzf "$work/get/opus-1.6.1.tar.gz" -C "$work/src/1.6.1" --strip-components 1
  git archive "$base" | tar -x -C "$work/src/main"
  git ls-files -z | tar -c --null -T - -f - | tar -x -C "$work/src/fork"
  mkdir -p "$work/src/fork/scripts/bench"
  { echo "1.6.1: release v1.6.1, opus-1.6.1.tar.gz"
    echo "main: xiph/opus $(git log -1 --format='%H, %cs' "$base")"
    echo "fork: $(git rev-parse HEAD)$(git diff --quiet HEAD || echo ' with local changes')"; } > "$work/versions"
  for t in main fork; do
    model=$(sed -n 's/^dnn\/download_model.sh "\(.*\)"$/\1/p' "$work/src/$t/autogen.sh")
    archive=opus_data-$model.tar.gz
    get "$work/get/$archive" "$model" "https://media.xiph.org/opus/models/$archive"
    tar -xzof "$work/get/$archive" -C "$work/src/$t"
    echo 'PACKAGE_VERSION="0"' > "$work/src/$t/package_version"
  done
  for t in 1.6.1 main fork; do (cd "$work/src/$t" && autoreconf -if) > "$work/get/autoreconf-$t.log" 2>&1; done
fi

if is build; then
  n=$(getconf _NPROCESSORS_ONLN); n=${BENCH_BUILD_JOBS:-$n}
  mkdir -p "$work/lib"
  # dpkg-buildflags of Debian's vendor profile
  cflags="-g -O2 -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security"
  case $("$cc" -dumpmachine) in
    x86_64*) cflags="$cflags -fcf-protection" ;;
    aarch64*) cflags="$cflags -mbranch-protection=standard" ;;
  esac
  for set in plain dred; do
    case $recipe-$set in default-dred | homebrew-dred) continue ;; esac
    for t in 1.6.1 main fork; do
      dir=$work/build/$recipe-$set/$t; rm -rf "${work:?}/build/$recipe-$set/$t"; mkdir -p "$dir" "$work/lib/$recipe-$set"
      echo "building $recipe-$set $t"
      (
        cd "$dir"
        dred=; [ $set = dred ] && dred=--enable-dred
        case $recipe in
          debian) "$work/src/$t/configure" --enable-custom-modes --enable-deep-plc --enable-osce $dred --disable-doc --disable-extra-programs \
                    CC="$cc" CFLAGS="$cflags" CPPFLAGS="-Wdate-time -D_FORTIFY_SOURCE=2" LDFLAGS="-Wl,-z,relro" && make -j"$n" libopus.la ;;
          default) "$work/src/$t/configure" --disable-doc --disable-extra-programs CC="$cc" && make -j"$n" libopus.la ;;
          homebrew) "$work/src/$t/configure" --disable-doc --disable-extra-programs CC="$cc" CFLAGS=-Os && make -j"$n" libopus.la ;;
          cmake) [ $set = dred ] && dred=-DOPUS_DRED=ON
                 cmake "$work/src/$t" -DCMAKE_C_COMPILER="$cc" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DOPUS_DEEP_PLC=ON -DOPUS_OSCE=ON $dred &&
                   cmake --build . -j "$n" ;;
          *) echo "unknown recipe"; exit 1 ;;
        esac
      ) > "$dir.log" 2>&1 || { tail -20 "$dir.log" >&2; exit 1; }
      so=$(ls "$dir"/.libs/libopus.so "$dir"/.libs/libopus.dylib "$dir"/libopus.so "$dir"/libopus.dylib 2> /dev/null | head -1)
      cp -L "$so" "$work/lib/$recipe-$set/$t"
      { echo "== $t"; "$cc" --version | head -1
        sed -n '/^configure: *$/,/^ Type/p' "$dir.log" | sed -n '/Compiler support/,/Check ASM/p'
        sed -n '/^-- The following features/,/^-- Configuring/p;/^-- Fast kernels/p' "$dir.log"; } > "$work/lib/$recipe-$set/$t.txt"
    done
    # the same library a second time shows the noise
    cp "$work/lib/$recipe-$set/1.6.1" "$work/lib/$recipe-$set/1.6.1-again"
  done
  "$cc" -O2 -I include scripts/bench/bench.c -o "$work/bench" -ldl
fi

if is run; then
  out=$work/result/$recipe${paced:+-paced}; mkdir -p "$out"
  [ -n "$jobs" ] || jobs=$("$work/bench" | cut -f1)
  for j in $jobs; do
    case $j in *-dred-*) set=dred ;; *) set=plain ;; esac
    l=$work/lib/$recipe-$set
    [ -d "$l" ] || continue
    case $recipe-$j in default-*deepplc | default-*lace | homebrew-*deepplc | homebrew-*lace) continue ;; esac
    more=; case $(uname -m) in x86_64) grep -q avx512_vnni /proc/cpuinfo && more="fork-avx2=$l/fork-avx2,OPUS_X86_LEVEL=avx2"; [ -f "$l/fork-avx2" ] || cp "$l/fork" "$l/fork-avx2" ;; esac
    rm -f "${out:?}/${j:?}.csv"
    ${BENCH_PREFIX:-} "$work/bench" -r "$rounds" ${paced:+-p "$paced"} -c "$out/$j.csv" "$work/audio" "$j" \
      "1.6.1=$l/1.6.1" "1.6.1-again=$l/1.6.1-again" "main=$l/main" "fork=$l/fork" $more > "$out/$j.tsv.new"
    mv "$out/$j.tsv.new" "$out/$j.tsv"
    echo "$j: $(awk -F'\t' '$3 == "fork" { printf "%.2f", $7 }' "$out/$j.tsv") times as fast as 1.6.1"
  done
fi

if is table || is run; then
  scripts/bench/table.py "$work"
fi
