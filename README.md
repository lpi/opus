# FastOpus

FastOpus is a faster version of [libopus](https://github.com/xiph/opus), the
reference encoder and decoder for the Opus audio codec. It replaces the
functions that take most of the CPU time with NEON, AVX2 and AVX-512 versions.
The API, the bitstream and the features are upstream's, so it is a drop-in
replacement: the library is still called `libopus`.

Compared with Opus 1.6.1 on an AWS Graviton 4 and an Intel Xeon with AVX-512, at
the default complexity:

- **Voice:** encoding is 2.1 to 3.6 times as fast, and decoding 1.8 to 3.1 times
  (wideband 4.5 to 5.5, for a special reason given below).
- **Music:** little changes. Encoding is 1.13 times as fast on the Graviton 4 and
  **slower on the Xeon (0.89)**; decoding is 1.07 times as fast on both.
- **Output:** the same as from upstream's C code, bit for bit. A normal build of
  upstream uses SIMD code that can round differently in the last bits;
  [details below](#the-same-output-as-upstreams-c-code).

FastOpus is a fork that follows xiph/opus main. It is not an official release of
Xiph.Org.

## Benchmarks

Speed against **unmodified Opus 1.6.1 with its own SIMD code and run-time CPU
detection in use**, both built with the options of the Debian package and GCC
13.3. One 20 ms frame after the other on one core; 2.00 means that 1.6.1 takes
twice as long, and below 1 FastOpus is slower.

| Job | Graviton 4 | Xeon 8488C, AVX-512 | Xeon 8488C, AVX2 only |
|---|--:|--:|--:|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 3.06 | 3.05 | 2.32 |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 2.56 | 2.48 | 2.01 |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC, complexity 5 | 1.34 | 1.13 | 1.11 |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC, complexity 10 | 2.56 | 2.49 | 2.02 |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 3.58 | 3.04 | 2.49 |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 3.59 | 3.07 | 2.55 |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 2.29 | 2.09 | 1.81 |
| encode, music, 48 kHz stereo, 128 kb/s | 1.13 | 0.89 | 0.89 |
| encode, music, 48 kHz stereo, 128 kb/s, complexity 10 | 1.13 | 0.89 | 0.89 |
| decode, voice call, 24 kb/s | 3.11 | 3.03 | 2.96 |
| decode, voice call, 32 kb/s | 2.05 | 1.99 | 1.97 |
| decode, wideband voice, 20 kb/s | 5.53 | 4.51 | 4.21 |
| decode, group voice chat, 64 kb/s | 1.86 | 1.82 | 1.80 |
| decode, music, 48 kHz stereo, 128 kb/s | 1.07 | 1.07 | 1.08 |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 2.01 | 1.97 | 1.94 |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 2.04 | 2.00 | 1.97 |

Graviton 4 is an Arm Neoverse-V2, the Xeon a Sapphire Rapids (AWS c7i.2xlarge).
Complexity is 9, the library's default, where nothing else is said.

What to know about these figures:

- **Live calls:** with one frame every 20 ms the gain is about the same on the
  Graviton 4 and smaller on the Xeon. Encoding a 32 kb/s voice call is then 2.50
  and 1.76 times as fast.
- **Wideband decoding** stands out because a build with OSCE calculates the
  input of the neural speech enhancement also when the decoder complexity is too
  low to use it, and FastOpus leaves that out. Without OSCE in the build (the
  Homebrew recipe on an Apple M4 Pro) that job is 2.7 times as fast.
- **Music encoding on x86-64** is slower mainly because upstream's SSE2 search
  for the CELT pulses rounds differently from its C code, so it cannot be used
  here.
- **Music decoding on arm64** is slower than with upstream's current main in some
  builds (0.88 in the CMake build on the Graviton 4). Main has got a NEON inverse
  MDCT since 1.6.1, whose rounding is not that of the C code.

[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the times, the comparison with
upstream's main branch, other build options, an Apple M4 Pro, the neural
features and DRED, the method and all exact versions. `scripts/bench.sh`
repeats the measurement.

## The same output as upstream's C code

The rule of this fork: every packet, every decoded sample and every return
value is the same as from **upstream's C code at the same commit, built by the
same compiler with the same options**. Every kernel has the order of operations
and the rounding of the C code that it replaces.

What exactly is compared:

- "Upstream's C code" is the upstream commit that this branch was last merged
  with, built with its intrinsics, its assembly and its run-time CPU detection
  switched off. In such a build the neural code (deep PLC, DRED, OSCE) is still
  not all plain C: `dnn/vec.h` uses the vector instructions of the compiler's
  baseline, NEON or SSE2.
- A normal build of upstream uses its own SIMD code, which may round
  differently from its C code in floating point. So the samples of this fork can
  differ in the last bits from those of a normal upstream build, and an encoder
  can then also choose different packets. That is the same kind of difference as
  between two CPUs or two compilers with upstream's library. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) says for every job there
  whether the output was equal.
- **GCC on arm64** fuses multiplications and additions wherever its optimiser
  finds them, so there the output of upstream's own C code changes in the last
  bits with the options (`-O2`, `-O3`, link-time optimisation). This fork always
  gives the output of `-O3` without link-time optimisation there, and its build
  files add those two options for the library.

`scripts/gate.sh` checks the rule. It builds both and compares SILK, hybrid and
CELT from 8 to 48 kHz, mono, stereo, multistream and custom modes, complexity 0
to 10, FEC, DTX, DRED, deep PLC, OSCE and packet loss, then random settings
with random losses and damaged packets for a given time. It does so for every
dispatch level of the machine, and runs upstream's own tests at each level.

    git remote add upstream https://github.com/xiph/opus.git
    git fetch upstream
    scripts/gate.sh                 # needs CMake; Meson for all of upstream's tests

## What is covered

| Target | Kernels | Chosen at run time |
|---|---|---|
| arm64: Linux, Android, macOS, iOS | NEON | dot product, I8MM |
| x86-64: Linux | AVX2, AVX-512 | AVX2, AVX-512 (Ice Lake, Zen 4 and later) |

The comparison was run on Linux (both architectures) and on macOS arm64. For
Android and iOS the library was only built. The compiler must be GCC or Clang.
A library built for the baseline of the architecture runs on every CPU of it: a
CPU without the extensions gets the baseline code.

Everything else builds as upstream does, with upstream's own SIMD code: fixed
point, builds without the float API, QEXT, `-ffast-math`, builds with
intrinsics or run-time detection disabled, x86-64 compiled for more than the
baseline (`-march=x86-64-v3`, `-march=native`), 32 bit, Windows, and x86-64 on
macOS and Android. `configure`, CMake and Meson print whether the kernels are
in (look for "fast kernels").

The library gets larger, on x86-64 most of all, because the codec is in it
three times. With the options of the Debian package its code and tables grow
from 4.2 to 4.8 MB on arm64 and from 4.3 to 5.6 MB on x86-64.

## Build

As upstream; the kernels are on by default. See [README](README),
[cmake/README.md](cmake/README.md) and [meson/README.md](meson/README.md).

    ./autogen.sh && ./configure && make
    cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
    meson setup build && meson compile -C build

To build upstream's code without the kernels: `./configure --disable-fast`,
`-DOPUS_FAST=OFF` with CMake, `-Dfast=false` with Meson.

## Choose a dispatch level

For tests and measurements, in the environment of the process:

| Variable | Effect |
|---|---|
| `OPUS_FORCE_NO_I8MM=1` | arm64: do not use I8MM |
| `OPUS_FORCE_NO_DOTPROD=1` | arm64: do not use the dot product; with the one above, only NEON is left |
| `OPUS_X86_LEVEL=avx2` | x86-64: at most AVX2 |
| `OPUS_X86_LEVEL=c` | x86-64: the baseline code |

They can only switch something off. The output is the same at every level.

## How upstream is followed

`scripts/sync-upstream.sh` fetches upstream's main branch, merges it into a new
branch `sync/<commit>` and runs the gate there. It never pushes. Its exit code
is 0 if there was nothing new, 10 if the merge passed, 20 for a conflict and 30
if the gate failed. It lists the new upstream commits and marks those that
touch a file this fork changes too.

New code is in files of its own. The edits in upstream's files are behind
macros, and `scripts/check-upstream-files.py` checks that without them every
file is upstream's text.

## Licence

That of upstream, see [COPYING](COPYING). The new files are
Copyright (c) 2026 Li Pi, and those that contain code of an upstream file keep
the copyright lines of that file.
