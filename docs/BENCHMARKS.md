# Benchmarks

Measured on 2026-12-29 and 2026-12-30 with `scripts/bench.sh`. Every
comparison is with unmodified code of xiph/opus that has its own SIMD code and
its own run-time CPU detection, both sides built with the same recipe.

- **1.6.1**: the release, `opus-1.6.1.tar.gz`, which is what distributions ship
- **main**: xiph/opus `02ba31e11009478dfde4a0604f2e56a8cefd7548` (2026-12-18),
  the upstream commit in this fork
- **fork**: `5af815fc2ab9419fa01d31fec60b225062405123`; the commits
  after it change no library code

Over the ordinary voice and music jobs the fork is 1.07 to 5.53 times as fast
as 1.6.1 on an AWS Graviton 4 (Neoverse-V2), and 0.89 to 4.51 times on an Intel
Xeon Platinum 8488C (Sapphire Rapids, AWS c7i.2xlarge), or 0.89 to 4.21 times
there without AVX-512. Music gains least. Encoding music on the Xeon is slower
than with 1.6.1, mainly because upstream's SSE2 search for the CELT pulses
rounds differently from its C code, so it cannot be used here. The largest
figure, decoding wideband voice, has a special reason: a build with OSCE
calculates the input of the neural speech enhancement for 16 kHz SILK frames
also when the decoder complexity is too low to use it, and the fork leaves that
out. Without OSCE in the build (the Homebrew recipe on an Apple M4 Pro) that
job is 2.7 times as fast. With one frame every 20 ms, as in a live call, the
gain is about the same on the Graviton 4 and smaller on the Xeon (encoding a 32
kb/s voice call: 2.50 and 1.76).

Against main the same jobs give 1.00 to 5.53 on the Graviton 4 and 0.86 to 4.54
on the Xeon. With one frame every 20 ms instead of back to back, 9 of these
jobs were measured: 1.07 to 4.97 on the Graviton 4 and 0.90 to 2.08 on the
Xeon, against 1.6.1. There the Xeon gains less, in cycles too; the cause was
not examined. Decoding music is slower than with main in some builds on arm64
(0.88 in the CMake build on the Graviton 4), because main has got a NEON
version of the inverse MDCT since 1.6.1, whose rounding is not that of the C
code.

## How to read the tables

A speed of 1.50 means that the baseline takes 1.5 times as long as the fork,
and one below 1 that the fork is slower. The number in bold is the median over
the rounds, with the 10th and 90th percentiles behind it. "In cycles" is the
same comparison in CPU cycles: the clock of the Xeon is not fixed, and it is
lower while code with wide vectors runs. "Noise" is 1.6.1 timed against a copy
of itself.

The last column says whether the output of the fork, packets or samples, was the
same as that of the two baselines. This fork gives the output of upstream's C
code (see [README.fast.md](../README.fast.md)), and the baselines are not built
from the C code alone, so it need not be. Where it differs from main, upstream's
SIMD code (or, with GCC on arm64, the optimisation level) rounds differently
from the C code. The output of main itself differs from that of 1.6.1 in these
jobs, because the encoder and the decoder have changed since the release:

- Graviton 4, Debian recipe: different in 22 of 24 jobs; equal in: decode,
  voice call, 24 kb/s; decode, wideband voice, 20 kb/s
- Xeon, Debian recipe: different in 17 of 24 jobs; equal in: decode, voice
  call, 24 kb/s; decode, voice call, 32 kb/s; decode, wideband voice, 20 kb/s;
  decode, group voice chat, 64 kb/s; decode, music, 48 kHz stereo, 128 kb/s;
  decode, voice call, 32 kb/s, 5 % loss, classic concealment; decode, voice call,
  32 kb/s, 5 % loss, FEC

## Jobs

Frames of 20 ms, 16 bit input and output, complexity 9 (the default of the
library) where nothing else is said, DTX off, one thread. "FEC" for an encoder
means in-band FEC with 10 % expected loss. The 5 % loss is at random with the
same frames missing for every library. All decoders get the packets that 1.6.1
made.

- Speech: ["Spinning Around"](https://commons.wikimedia.org/wiki/File:En-Spinning_Around-article.flac),
  read by Walkeraj for Spoken Wikipedia, CC BY-SA 3.0, seconds 20 to 80
- Music: ["Asari Love Song"](https://commons.wikimedia.org/wiki/File:12_Asari_Love_Song.flac)
  by Kitty, CC BY-SA 3.0, seconds 40 to 70

The files are not in this repository. The script downloads them and checks
their SHA-256.

## Method

All libraries are loaded into one process and take turns. A round is the whole
input once for each library, from a new encoder or decoder, in an order that
changes from round to round. "Back to back" is one frame after the other, and
the clock is read at the start and the end of a round. "One frame every 20 ms" is
a live call: the thread sleeps between frames, so caches and clock are colder,
and the clock is read around each frame. A round is then the first 200 frames, 4
seconds. The process has a core of its own on
the two Linux machines.

## Builds

| Recipe | Options | Flags |
|---|---|---|
| Debian | autotools, `--enable-custom-modes --enable-deep-plc --enable-osce`, as in the package 1.6.1-1 | arm64: `-g -O2 -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -mbranch-protection=standard`; x86-64: `-g -O2 -fstack-protector-strong -fstack-clash-protection -Wformat -Werror=format-security -fcf-protection`; both: `-Wdate-time -D_FORTIFY_SOURCE=2`, `-Wl,-z,relro` |
| CMake release | CMake, `-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DOPUS_DEEP_PLC=ON -DOPUS_OSCE=ON` | `-O3 -DNDEBUG` |
| Homebrew | autotools, no options | `-Os`, which Homebrew's compiler wrapper sets on macOS |
| plain configure | autotools, no options | `-g -O2`, the default of configure |

`--disable-doc --disable-extra-programs` were added; they do not change the
library. No `-march`, no fast-math. The float approximations
(`FLOAT_APPROX`) are on with autotools, which is upstream's default, and off
with CMake. DRED is off in the packages, so the jobs with DRED use a second set
of builds with `--enable-dred` (`-DOPUS_DRED=ON`) on all sides.

With GCC on arm64 the build files of the fork add `-O3 -fno-lto` for the library
([README.fast.md](../README.fast.md) says why), so in the Debian recipe the fork
is compiled with `-O3` there and the baselines with Debian's `-O2`. In the CMake
recipe all are `-O3`.

### That upstream's SIMD code runs

`configure` and CMake report intrinsics and run-time detection as on for all
baselines, and `perf` shows the functions in use. Among the ones that take the
most time in 1.6.1 and main:

| Machine | Recipe | Functions |
|---|---|---|
| Graviton 4 | Debian | `silk_NSQ_del_dec_neon`, `celt_pitch_xcorr_float_neon`, `silk_LPC_inverse_pred_gain_neon`, `dual_inner_prod_neon`, `compute_linear_dotprod`, `compute_activation_dotprod`, `compute_conv2d_dotprod`; in main also `celt_tx_mdct_inv_float_neon` |
| Graviton 4 | CMake | the same for SILK and CELT, `compute_linear_neon`, `compute_activation_neon`, `compute_conv2d_neon` |
| Xeon 8488C | Debian and CMake | `silk_NSQ_del_dec_avx2`, `celt_pitch_xcorr_avx2`, `silk_inner_product_FLP_avx2`, `op_pvq_search_sse2`, `dual_inner_prod_sse`, `compute_linear_avx2`, `compute_activation_avx2`, `compute_conv2d_avx2` |


## AWS Graviton 4

Neoverse-V2, on an AWS instance, Ubuntu 24.04, GCC 13.3.0, Clang 18.1.3. The
fork uses its I8MM level here. The CMake files of upstream do not build its dot
product code for the neural networks on arm64, so in that recipe the baselines
use plain NEON there; with autotools they use the dot product.

### Debian recipe, GCC, back to back: voice and music

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 214.8 | 70.2 | **3.06** (3.06 to 3.06) | 3.06 | 3.05 | 1.000 (0.999 to 1.000) | no / yes |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 236.8 | 92.6 | **2.56** (2.56 to 2.56) | 2.56 | 2.55 | 1.000 (0.999 to 1.001) | no / yes |
| the same at complexity 5 | 151.7 | 113.4 | **1.34** (1.34 to 1.34) | 1.34 | 1.34 | 1.000 (0.999 to 1.000) | no / yes |
| the same at complexity 10 | 237.1 | 92.7 | **2.56** (2.56 to 2.56) | 2.56 | 2.56 | 1.000 (0.999 to 1.001) | no / yes |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 149.1 | 41.6 | **3.58** (3.58 to 3.59) | 3.58 | 3.57 | 1.000 (1.000 to 1.001) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 150.3 | 41.9 | **3.59** (3.59 to 3.59) | 3.59 | 3.59 | 1.000 (1.000 to 1.000) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 193.8 | 84.5 | **2.29** (2.29 to 2.30) | 2.29 | 2.29 | 1.000 (1.000 to 1.000) | no / no |
| encode, music, 48 kHz stereo, 128 kb/s | 173.6 | 154.0 | **1.13** (1.13 to 1.13) | 1.13 | 1.12 | 1.001 (0.999 to 1.003) | no / no |
| the same at complexity 10 | 173.8 | 154.0 | **1.13** (1.13 to 1.13) | 1.13 | 1.12 | 1.002 (1.000 to 1.002) | no / no |
| decode, voice call, 24 kb/s | 26.3 | 8.5 | **3.11** (3.10 to 3.12) | 3.11 | 3.11 | 1.000 (0.999 to 1.000) | yes / yes |
| decode, voice call, 32 kb/s | 36.6 | 17.9 | **2.05** (2.05 to 2.05) | 2.05 | 1.95 | 1.000 (1.000 to 1.001) | no / no |
| decode, wideband voice, 20 kb/s | 20.8 | 3.8 | **5.53** (5.52 to 5.62) | 5.53 | 5.53 | 1.000 (0.998 to 1.001) | yes / yes |
| decode, group voice chat, 64 kb/s | 41.2 | 22.1 | **1.86** (1.86 to 1.86) | 1.86 | 1.79 | 1.000 (0.999 to 1.000) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 41.5 | 38.7 | **1.07** (1.07 to 1.07) | 1.07 | 1.00 | 1.000 (0.999 to 1.001) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 35.9 | 17.8 | **2.01** (2.01 to 2.02) | 2.01 | 1.91 | 1.000 (1.000 to 1.001) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 36.2 | 17.7 | **2.04** (2.04 to 2.05) | 2.04 | 1.95 | 1.000 (0.999 to 1.000) | no / no |

### Debian recipe, GCC, back to back: neural decoder features

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| decode, 32 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 71.0 | 32.0 | **2.22** (2.21 to 2.22) | 2.22 | 2.15 | 1.004 (1.003 to 1.004) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 55.0 | 17.8 | **3.10** (3.09 to 3.11) | 3.10 | 3.09 | 1.001 (1.000 to 1.002) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE LACE (6) | 80.9 | 31.3 | **2.58** (2.58 to 2.59) | 2.58 | 2.58 | 1.000 (0.999 to 1.001) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE NoLACE (7) | 158.4 | 57.0 | **2.78** (2.78 to 2.79) | 2.78 | 2.78 | 1.000 (1.000 to 1.002) | no / no |

### Debian recipe, GCC, back to back: with DRED

21 rounds. Builds with DRED on all sides.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kb/s, FEC, 1 s of DRED | 287.3 | 114.3 | **2.51** (2.51 to 2.52) | 2.51 | 2.50 | 1.000 (1.000 to 1.001) | no / no |
| encode, wideband voice, 40 kb/s, 1 s of DRED | 193.4 | 60.3 | **3.21** (3.21 to 3.21) | 3.21 | 3.21 | 1.000 (1.000 to 1.001) | no / no |
| decode, voice call, 48 kb/s, 5 % loss, gaps filled from DRED | 73.5 | 34.1 | **2.16** (2.15 to 2.16) | 2.16 | 2.11 | 1.000 (0.999 to 1.001) | no / no |
| decode, wideband voice, 40 kb/s, 5 % loss, gaps filled from DRED | 60.0 | 21.4 | **2.81** (2.80 to 2.82) | 2.81 | 2.81 | 1.001 (1.000 to 1.002) | no / no |

### CMake release build, GCC, back to back: voice and music

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 212.3 | 70.2 | **3.03** (3.02 to 3.03) | 3.03 | 3.01 | 1.000 (1.000 to 1.000) | no / yes |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 234.6 | 92.5 | **2.54** (2.54 to 2.54) | 2.54 | 2.54 | 1.000 (1.000 to 1.000) | no / yes |
| the same at complexity 5 | 156.4 | 113.5 | **1.38** (1.38 to 1.38) | 1.38 | 1.38 | 1.000 (1.000 to 1.001) | no / yes |
| the same at complexity 10 | 234.8 | 92.5 | **2.54** (2.54 to 2.54) | 2.54 | 2.53 | 1.000 (1.000 to 1.000) | no / yes |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 145.1 | 41.6 | **3.48** (3.48 to 3.49) | 3.48 | 3.47 | 1.000 (1.000 to 1.000) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 146.0 | 41.8 | **3.50** (3.49 to 3.50) | 3.50 | 3.49 | 1.000 (1.000 to 1.000) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 189.3 | 84.5 | **2.24** (2.24 to 2.24) | 2.24 | 2.24 | 1.000 (1.000 to 1.000) | no / yes |
| encode, music, 48 kHz stereo, 128 kb/s | 164.3 | 154.0 | **1.07** (1.07 to 1.07) | 1.07 | 1.06 | 0.999 (0.999 to 1.000) | no / no |
| the same at complexity 10 | 164.4 | 153.9 | **1.07** (1.07 to 1.07) | 1.07 | 1.06 | 1.000 (1.000 to 1.001) | no / no |
| decode, voice call, 24 kb/s | 24.8 | 8.4 | **2.94** (2.94 to 2.95) | 2.94 | 2.94 | 1.000 (0.999 to 1.001) | yes / yes |
| decode, voice call, 32 kb/s | 34.5 | 17.9 | **1.93** (1.93 to 1.93) | 1.93 | 1.82 | 1.000 (0.999 to 1.001) | no / no |
| decode, wideband voice, 20 kb/s | 19.5 | 3.7 | **5.21** (5.19 to 5.34) | 5.21 | 5.20 | 1.000 (0.999 to 1.001) | yes / yes |
| decode, group voice chat, 64 kb/s | 38.8 | 22.1 | **1.76** (1.76 to 1.76) | 1.76 | 1.68 | 1.000 (0.999 to 1.001) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 35.9 | 36.6 | **0.98** (0.98 to 0.98) | 0.98 | 0.88 | 1.002 (1.000 to 1.003) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 33.8 | 17.8 | **1.90** (1.90 to 1.90) | 1.90 | 1.79 | 1.000 (0.999 to 1.001) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 34.1 | 17.7 | **1.93** (1.93 to 1.94) | 1.93 | 1.83 | 1.000 (0.998 to 1.000) | no / no |

### CMake release build, GCC, back to back: neural decoder features

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| decode, 32 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 83.6 | 32.0 | **2.61** (2.61 to 2.62) | 2.61 | 2.59 | 1.001 (1.000 to 1.002) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 68.7 | 17.8 | **3.86** (3.85 to 3.88) | 3.86 | 3.94 | 1.000 (1.000 to 1.001) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE LACE (6) | 104.1 | 31.4 | **3.32** (3.32 to 3.33) | 3.32 | 3.39 | 1.000 (0.999 to 1.001) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE NoLACE (7) | 214.0 | 58.7 | **3.65** (3.64 to 3.66) | 3.65 | 3.74 | 1.000 (0.999 to 1.001) | no / no |

### CMake release build, GCC, back to back: with DRED

21 rounds. Builds with DRED on all sides.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kb/s, FEC, 1 s of DRED | 285.2 | 114.9 | **2.48** (2.48 to 2.48) | 2.48 | 2.48 | 1.000 (1.000 to 1.000) | no / no |
| encode, wideband voice, 40 kb/s, 1 s of DRED | 194.3 | 60.3 | **3.22** (3.22 to 3.22) | 3.22 | 3.22 | 1.000 (1.000 to 1.000) | no / no |
| decode, voice call, 48 kb/s, 5 % loss, gaps filled from DRED | 87.6 | 34.3 | **2.56** (2.55 to 2.56) | 2.56 | 2.50 | 1.000 (0.998 to 1.001) | no / no |
| decode, wideband voice, 40 kb/s, 5 % loss, gaps filled from DRED | 75.8 | 21.5 | **3.53** (3.52 to 3.55) | 3.53 | 3.54 | 1.000 (0.998 to 1.001) | no / no |

### Debian recipe, Clang, back to back: voice and music

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 202.4 | 74.1 | **2.73** (2.73 to 2.73) | 2.73 | 2.72 | 1.000 (0.999 to 1.001) | no / yes |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 224.8 | 97.2 | **2.31** (2.31 to 2.32) | 2.31 | 2.31 | 1.000 (0.999 to 1.001) | no / yes |
| the same at complexity 5 | 148.0 | 117.3 | **1.26** (1.26 to 1.26) | 1.26 | 1.26 | 1.000 (0.999 to 1.000) | no / yes |
| the same at complexity 10 | 224.9 | 97.2 | **2.31** (2.31 to 2.32) | 2.32 | 2.31 | 1.000 (0.999 to 1.001) | no / yes |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 137.9 | 45.3 | **3.05** (3.04 to 3.05) | 3.05 | 3.03 | 1.000 (1.000 to 1.001) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 138.9 | 45.5 | **3.05** (3.05 to 3.06) | 3.05 | 3.05 | 1.000 (0.999 to 1.000) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 182.5 | 88.3 | **2.07** (2.07 to 2.07) | 2.07 | 2.06 | 1.000 (1.000 to 1.001) | no / yes |
| encode, music, 48 kHz stereo, 128 kb/s | 150.8 | 142.1 | **1.06** (1.06 to 1.06) | 1.06 | 1.05 | 1.000 (1.000 to 1.000) | no / no |
| the same at complexity 10 | 151.9 | 142.3 | **1.07** (1.07 to 1.07) | 1.07 | 1.05 | 1.008 (1.007 to 1.008) | no / no |
| decode, voice call, 24 kb/s | 23.6 | 7.0 | **3.37** (3.37 to 3.39) | 3.37 | 3.38 | 1.000 (0.999 to 1.001) | yes / yes |
| decode, voice call, 32 kb/s | 32.9 | 16.0 | **2.06** (2.06 to 2.07) | 2.06 | 1.95 | 0.998 (0.998 to 0.999) | no / no |
| decode, wideband voice, 20 kb/s | 19.4 | 3.8 | **5.06** (5.02 to 5.27) | 5.06 | 5.09 | 1.000 (0.999 to 1.001) | yes / yes |
| decode, group voice chat, 64 kb/s | 37.9 | 21.2 | **1.79** (1.79 to 1.79) | 1.79 | 1.71 | 1.000 (0.999 to 1.000) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 39.7 | 40.0 | **0.99** (0.99 to 0.99) | 0.99 | 0.90 | 1.011 (1.010 to 1.012) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 32.3 | 15.9 | **2.03** (2.02 to 2.03) | 2.03 | 1.92 | 1.000 (0.999 to 1.000) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 32.6 | 15.8 | **2.07** (2.07 to 2.08) | 2.07 | 1.96 | 1.002 (1.000 to 1.002) | no / no |

### Debian recipe, Clang, back to back: neural decoder features

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| decode, 32 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 66.6 | 34.6 | **1.92** (1.92 to 1.93) | 1.92 | 1.93 | 1.001 (1.000 to 1.002) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 53.1 | 22.4 | **2.37** (2.37 to 2.38) | 2.37 | 2.47 | 1.000 (0.999 to 1.001) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE LACE (6) | 81.0 | 39.4 | **2.05** (2.05 to 2.06) | 2.05 | 2.03 | 1.000 (0.999 to 1.000) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE NoLACE (7) | 158.1 | 88.4 | **1.79** (1.79 to 1.79) | 1.79 | 1.85 | 0.997 (0.996 to 0.998) | no / no |

### Debian recipe, Clang, back to back: with DRED

21 rounds. Builds with DRED on all sides.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kb/s, FEC, 1 s of DRED | 273.5 | 126.3 | **2.17** (2.17 to 2.17) | 2.17 | 2.16 | 1.000 (1.000 to 1.001) | no / no |
| encode, wideband voice, 40 kb/s, 1 s of DRED | 182.0 | 68.0 | **2.68** (2.67 to 2.68) | 2.68 | 2.67 | 1.000 (1.000 to 1.001) | no / no |
| decode, voice call, 48 kb/s, 5 % loss, gaps filled from DRED | 69.5 | 36.7 | **1.89** (1.89 to 1.90) | 1.89 | 1.90 | 1.000 (0.999 to 1.000) | no / no |
| decode, wideband voice, 40 kb/s, 5 % loss, gaps filled from DRED | 58.4 | 26.2 | **2.23** (2.23 to 2.24) | 2.23 | 2.32 | 1.000 (0.999 to 1.001) | no / yes |

### Debian recipe, GCC, one frame every 20 ms: voice and music

15 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 229.1 | 91.6 | **2.50** (2.43 to 2.52) | 2.50 | 2.49 | 0.999 (0.997 to 1.002) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 150.6 | 43.5 | **3.47** (3.38 to 3.49) | 3.46 | 3.46 | 1.000 (0.997 to 1.001) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 193.6 | 86.2 | **2.25** (2.21 to 2.27) | 2.25 | 2.24 | 1.000 (0.998 to 1.016) | no / no |
| encode, music, 48 kHz stereo, 128 kb/s | 166.3 | 148.4 | **1.12** (1.12 to 1.12) | 1.12 | 1.11 | 1.000 (0.995 to 1.003) | no / no |
| decode, voice call, 32 kb/s | 37.5 | 18.7 | **2.00** (1.99 to 2.04) | 1.99 | 1.91 | 1.001 (0.991 to 1.005) | no / no |
| decode, wideband voice, 20 kb/s | 21.7 | 4.3 | **4.97** (4.92 to 5.10) | 4.85 | 5.00 | 1.000 (0.995 to 1.004) | yes / yes |
| decode, group voice chat, 64 kb/s | 42.2 | 23.0 | **1.84** (1.83 to 1.86) | 1.83 | 1.77 | 1.000 (0.993 to 1.005) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 42.6 | 39.8 | **1.07** (1.06 to 1.08) | 1.07 | 1.00 | 1.000 (0.992 to 1.005) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 37.3 | 18.8 | **1.98** (1.91 to 2.00) | 1.97 | 1.89 | 1.002 (0.992 to 1.006) | no / no |

### Debian recipe, GCC, one frame every 20 ms: neural decoder features

15 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|---|
| decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 55.8 | 20.9 | **2.66** (2.63 to 2.69) | 2.65 | 2.67 | 0.996 (0.958 to 1.001) | no / no |

## Intel Xeon Platinum 8488C

Sapphire Rapids, AWS c7i.2xlarge, hyper-threading off, Ubuntu 24.04, GCC
13.3.0, Clang 18.1.3. "AVX2 level" is the same library of the fork, held to
AVX2 with `OPUS_X86_LEVEL=avx2`; its output was the same as that of the AVX-512
level in every job. AMD processors were not measured.

### Debian recipe, GCC, back to back: voice and music

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 215.7 | 70.4 | **3.05** (2.91 to 3.10) | 3.42 | 3.06 | 2.32 | 0.998 (0.992 to 1.012) | no / yes |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 236.4 | 95.3 | **2.48** (2.40 to 2.53) | 2.83 | 2.47 | 2.01 | 1.002 (0.991 to 1.007) | no / no |
| the same at complexity 5 | 182.1 | 161.6 | **1.13** (1.11 to 1.14) | 1.17 | 1.12 | 1.11 | 1.001 (0.989 to 1.009) | no / no |
| the same at complexity 10 | 237.3 | 95.7 | **2.49** (2.42 to 2.57) | 2.82 | 2.46 | 2.02 | 1.002 (0.996 to 1.008) | no / no |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 150.7 | 49.5 | **3.04** (2.99 to 3.12) | 3.17 | 3.03 | 2.49 | 1.001 (0.988 to 1.008) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 151.1 | 49.1 | **3.07** (3.01 to 3.12) | 3.18 | 3.07 | 2.55 | 1.002 (0.992 to 1.011) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 190.2 | 90.9 | **2.09** (2.04 to 2.12) | 2.15 | 2.08 | 1.81 | 1.001 (0.995 to 1.008) | no / no |
| encode, music, 48 kHz stereo, 128 kb/s | 148.8 | 165.8 | **0.89** (0.89 to 0.91) | 0.89 | 0.86 | 0.89 | 1.001 (0.994 to 1.020) | no / no |
| the same at complexity 10 | 147.7 | 165.4 | **0.89** (0.88 to 0.91) | 0.89 | 0.86 | 0.89 | 1.003 (0.996 to 1.018) | no / no |
| decode, voice call, 24 kb/s | 30.2 | 9.9 | **3.03** (2.98 to 3.08) | 3.04 | 3.03 | 2.96 | 0.998 (0.986 to 1.012) | yes / yes |
| decode, voice call, 32 kb/s | 41.5 | 20.9 | **1.99** (1.97 to 2.02) | 2.00 | 1.99 | 1.97 | 0.995 (0.981 to 1.008) | no / no |
| decode, wideband voice, 20 kb/s | 22.9 | 5.1 | **4.51** (4.44 to 4.55) | 4.49 | 4.54 | 4.21 | 1.006 (0.995 to 1.016) | yes / yes |
| decode, group voice chat, 64 kb/s | 47.1 | 25.9 | **1.82** (1.79 to 1.85) | 1.82 | 1.81 | 1.80 | 1.001 (0.994 to 1.013) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 47.9 | 44.9 | **1.07** (1.05 to 1.09) | 1.07 | 1.07 | 1.08 | 1.000 (0.981 to 1.015) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 41.0 | 20.8 | **1.97** (1.94 to 2.00) | 1.97 | 1.94 | 1.94 | 1.004 (0.992 to 1.012) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 41.4 | 20.7 | **2.00** (1.98 to 2.04) | 2.00 | 1.97 | 1.97 | 1.003 (0.986 to 1.015) | no / no |

### Debian recipe, GCC, back to back: neural decoder features

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| decode, 32 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 66.9 | 38.2 | **1.74** (1.66 to 1.80) | 1.88 | 1.74 | 1.57 | 1.009 (0.991 to 1.023) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 47.5 | 20.3 | **2.36** (2.26 to 2.43) | 2.58 | 2.38 | 1.87 | 1.008 (0.981 to 1.018) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE LACE (6) | 67.1 | 30.4 | **2.22** (2.14 to 2.26) | 2.38 | 2.21 | 1.67 | 1.004 (0.986 to 1.025) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE NoLACE (7) | 122.0 | 76.3 | **1.60** (1.54 to 1.66) | 1.75 | 1.61 | 1.31 | 1.004 (0.984 to 1.011) | no / no |

### Debian recipe, GCC, back to back: with DRED

21 rounds. Builds with DRED on all sides.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kb/s, FEC, 1 s of DRED | 273.7 | 121.9 | **2.23** (2.17 to 2.28) | 2.45 | 2.26 | 1.87 | 0.996 (0.990 to 1.008) | no / no |
| encode, wideband voice, 40 kb/s, 1 s of DRED | 183.6 | 72.8 | **2.52** (2.43 to 2.58) | 2.71 | 2.53 | 2.22 | 0.996 (0.985 to 1.020) | no / no |
| decode, voice call, 48 kb/s, 5 % loss, gaps filled from DRED | 68.5 | 39.1 | **1.73** (1.66 to 1.78) | 1.86 | 1.74 | 1.51 | 0.998 (0.975 to 1.018) | no / no |
| decode, wideband voice, 40 kb/s, 5 % loss, gaps filled from DRED | 51.1 | 22.8 | **2.23** (2.16 to 2.30) | 2.38 | 2.20 | 1.72 | 0.995 (0.976 to 1.021) | no / no |

### CMake release build, GCC, back to back: voice and music

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 208.5 | 60.3 | **3.45** (3.40 to 3.53) | 3.86 | 3.43 | 2.52 | 1.002 (0.997 to 1.008) | no / yes |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 229.3 | 84.5 | **2.70** (2.62 to 2.78) | 3.03 | 2.69 | 2.15 | 1.002 (0.994 to 1.007) | no / no |
| the same at complexity 5 | 183.3 | 147.0 | **1.24** (1.22 to 1.26) | 1.27 | 1.25 | 1.22 | 1.000 (0.989 to 1.009) | no / no |
| the same at complexity 10 | 226.2 | 82.2 | **2.76** (2.71 to 2.78) | 3.03 | 2.72 | 2.17 | 0.999 (0.994 to 1.006) | no / no |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 142.7 | 39.5 | **3.61** (3.55 to 3.65) | 3.67 | 3.58 | 2.99 | 1.002 (0.993 to 1.011) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 143.6 | 39.5 | **3.63** (3.54 to 3.68) | 3.68 | 3.61 | 2.96 | 0.996 (0.992 to 1.005) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 182.6 | 82.2 | **2.23** (2.19 to 2.25) | 2.26 | 2.21 | 1.94 | 0.999 (0.991 to 1.006) | no / no |
| encode, music, 48 kHz stereo, 128 kb/s | 142.3 | 159.3 | **0.89** (0.88 to 0.90) | 0.89 | 0.88 | 0.88 | 1.005 (0.992 to 1.010) | no / no |
| the same at complexity 10 | 142.2 | 159.7 | **0.89** (0.88 to 0.90) | 0.89 | 0.88 | 0.88 | 1.002 (0.989 to 1.012) | no / no |
| decode, voice call, 24 kb/s | 28.1 | 9.9 | **2.84** (2.81 to 2.87) | 2.85 | 2.82 | 2.78 | 1.000 (0.997 to 1.013) | yes / yes |
| decode, voice call, 32 kb/s | 38.5 | 19.1 | **2.02** (1.98 to 2.04) | 2.01 | 1.97 | 1.96 | 1.003 (0.992 to 1.012) | no / no |
| decode, wideband voice, 20 kb/s | 21.5 | 4.9 | **4.36** (4.30 to 4.41) | 4.34 | 4.34 | 4.11 | 1.001 (0.992 to 1.010) | yes / yes |
| decode, group voice chat, 64 kb/s | 43.9 | 24.3 | **1.80** (1.78 to 1.86) | 1.82 | 1.78 | 1.77 | 1.002 (0.988 to 1.007) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 41.9 | 38.4 | **1.09** (1.07 to 1.10) | 1.09 | 1.09 | 1.08 | 1.003 (0.991 to 1.004) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 37.6 | 19.1 | **1.97** (1.95 to 1.99) | 1.98 | 1.94 | 1.92 | 1.001 (0.984 to 1.010) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 38.2 | 18.9 | **2.02** (2.00 to 2.03) | 2.01 | 1.97 | 1.96 | 1.005 (0.994 to 1.012) | no / no |

### CMake release build, GCC, back to back: neural decoder features

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| decode, 32 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 60.9 | 34.1 | **1.79** (1.76 to 1.82) | 1.93 | 1.76 | 1.57 | 0.998 (0.985 to 1.016) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 44.3 | 18.7 | **2.36** (2.27 to 2.45) | 2.57 | 2.37 | 1.91 | 0.994 (0.982 to 1.016) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE LACE (6) | 61.9 | 29.3 | **2.12** (2.07 to 2.16) | 2.28 | 2.11 | 1.70 | 1.000 (0.985 to 1.024) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE NoLACE (7) | 113.5 | 68.9 | **1.65** (1.63 to 1.67) | 1.78 | 1.67 | 1.35 | 1.000 (0.989 to 1.011) | no / no |

### CMake release build, GCC, back to back: with DRED

21 rounds. Builds with DRED on all sides.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kb/s, FEC, 1 s of DRED | 256.5 | 103.3 | **2.49** (2.46 to 2.50) | 2.71 | 2.48 | 2.01 | 1.001 (0.993 to 1.004) | no / no |
| encode, wideband voice, 40 kb/s, 1 s of DRED | 173.5 | 61.0 | **2.84** (2.80 to 2.88) | 3.07 | 2.84 | 2.49 | 0.999 (0.993 to 1.013) | no / no |
| decode, voice call, 48 kb/s, 5 % loss, gaps filled from DRED | 62.3 | 35.7 | **1.75** (1.72 to 1.76) | 1.89 | 1.73 | 1.54 | 1.003 (0.996 to 1.011) | no / no |
| decode, wideband voice, 40 kb/s, 5 % loss, gaps filled from DRED | 47.1 | 21.4 | **2.20** (2.19 to 2.23) | 2.39 | 2.22 | 1.79 | 1.002 (0.990 to 1.014) | no / no |

### Debian recipe, Clang, back to back: voice and music

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 207.8 | 58.7 | **3.53** (3.33 to 3.55) | 3.88 | 3.53 | 2.62 | 1.001 (0.994 to 1.009) | no / yes |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 229.7 | 81.8 | **2.80** (2.73 to 2.84) | 3.15 | 2.81 | 2.26 | 1.001 (0.989 to 1.007) | no / no |
| the same at complexity 5 | 161.8 | 131.0 | **1.23** (1.22 to 1.25) | 1.28 | 1.24 | 1.23 | 1.000 (0.990 to 1.007) | no / no |
| the same at complexity 10 | 229.8 | 82.5 | **2.77** (2.69 to 2.88) | 3.15 | 2.79 | 2.25 | 1.000 (0.995 to 1.006) | no / no |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 143.4 | 43.5 | **3.30** (3.24 to 3.42) | 3.76 | 3.30 | 2.87 | 0.998 (0.992 to 1.011) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 143.4 | 43.1 | **3.34** (3.25 to 3.42) | 3.76 | 3.34 | 2.87 | 1.002 (0.992 to 1.009) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 182.7 | 82.5 | **2.22** (2.16 to 2.29) | 2.38 | 2.21 | 1.98 | 1.001 (0.995 to 1.011) | no / no |
| encode, music, 48 kHz stereo, 128 kb/s | 129.1 | 138.5 | **0.94** (0.91 to 0.95) | 0.96 | 0.89 | 0.96 | 1.002 (0.994 to 1.015) | no / no |
| the same at complexity 10 | 128.0 | 137.9 | **0.93** (0.91 to 0.94) | 0.95 | 0.90 | 0.95 | 1.002 (0.986 to 1.014) | no / no |
| decode, voice call, 24 kb/s | 26.0 | 8.6 | **3.04** (2.97 to 3.07) | 3.02 | 3.04 | 3.05 | 0.999 (0.987 to 1.015) | yes / yes |
| decode, voice call, 32 kb/s | 37.1 | 18.0 | **2.07** (2.02 to 2.09) | 2.07 | 2.02 | 2.03 | 0.996 (0.976 to 1.006) | no / no |
| decode, wideband voice, 20 kb/s | 22.7 | 4.7 | **4.86** (4.80 to 4.95) | 4.91 | 4.34 | 4.62 | 0.999 (0.989 to 1.008) | yes / yes |
| decode, group voice chat, 64 kb/s | 41.4 | 23.5 | **1.77** (1.75 to 1.80) | 1.77 | 1.75 | 1.78 | 1.002 (0.992 to 1.009) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 43.1 | 41.9 | **1.03** (1.02 to 1.05) | 1.03 | 1.03 | 1.03 | 0.998 (0.985 to 1.011) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 35.8 | 18.1 | **1.98** (1.95 to 2.02) | 1.99 | 1.96 | 1.94 | 0.999 (0.989 to 1.007) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 36.4 | 18.0 | **2.03** (2.00 to 2.08) | 2.03 | 2.00 | 2.00 | 1.002 (0.995 to 1.020) | no / no |

### Debian recipe, Clang, back to back: neural decoder features

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| decode, 32 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 61.8 | 36.5 | **1.69** (1.66 to 1.75) | 1.86 | 1.66 | 1.54 | 1.003 (0.976 to 1.018) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 44.8 | 21.6 | **2.08** (2.00 to 2.17) | 2.28 | 2.07 | 1.79 | 0.996 (0.981 to 1.019) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE LACE (6) | 63.3 | 35.5 | **1.77** (1.73 to 1.81) | 1.92 | 1.83 | 1.58 | 0.996 (0.981 to 1.017) | no / no |
| decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE NoLACE (7) | 120.0 | 79.6 | **1.50** (1.48 to 1.52) | 1.62 | 1.53 | 1.39 | 0.993 (0.985 to 1.018) | no / no |

### Debian recipe, Clang, back to back: with DRED

21 rounds. Builds with DRED on all sides.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kb/s, FEC, 1 s of DRED | 257.7 | 103.2 | **2.50** (2.47 to 2.51) | 2.74 | 2.50 | 2.05 | 1.002 (0.990 to 1.008) | no / no |
| encode, wideband voice, 40 kb/s, 1 s of DRED | 168.7 | 63.1 | **2.67** (2.65 to 2.70) | 2.92 | 2.69 | 2.38 | 0.999 (0.994 to 1.004) | no / no |
| decode, voice call, 48 kb/s, 5 % loss, gaps filled from DRED | 61.3 | 38.1 | **1.61** (1.58 to 1.65) | 1.74 | 1.59 | 1.53 | 0.999 (0.983 to 1.010) | no / no |
| decode, wideband voice, 40 kb/s, 5 % loss, gaps filled from DRED | 46.9 | 24.8 | **1.89** (1.87 to 1.91) | 2.04 | 1.86 | 1.71 | 1.002 (0.992 to 1.022) | no / no |

### Debian recipe, GCC, one frame every 20 ms: voice and music

15 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 286.2 | 161.5 | **1.76** (1.67 to 1.81) | 1.94 | 1.77 | 1.66 | 1.002 (0.987 to 1.028) | no / no |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 196.9 | 102.0 | **1.90** (1.84 to 2.07) | 1.96 | 1.91 | 1.82 | 1.001 (0.965 to 1.020) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 246.9 | 156.3 | **1.58** (1.52 to 1.62) | 1.60 | 1.58 | 1.49 | 1.005 (0.993 to 1.052) | no / no |
| encode, music, 48 kHz stereo, 128 kb/s | 183.9 | 206.2 | **0.90** (0.86 to 0.92) | 0.90 | 0.87 | 0.90 | 1.006 (0.988 to 1.020) | no / no |
| decode, voice call, 32 kb/s | 72.1 | 50.0 | **1.45** (1.36 to 1.53) | 1.44 | 1.43 | 1.39 | 1.016 (0.940 to 1.057) | no / no |
| decode, wideband voice, 20 kb/s | 44.3 | 21.3 | **2.08** (1.98 to 2.15) | 2.03 | 2.09 | 1.97 | 1.001 (0.957 to 1.043) | yes / yes |
| decode, group voice chat, 64 kb/s | 80.4 | 56.7 | **1.41** (1.34 to 1.44) | 1.39 | 1.42 | 1.34 | 1.019 (0.964 to 1.050) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 69.5 | 67.3 | **1.03** (0.99 to 1.06) | 1.03 | 1.05 | 1.01 | 0.996 (0.936 to 1.009) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 70.6 | 48.0 | **1.48** (1.30 to 1.57) | 1.46 | 1.50 | 1.41 | 1.000 (0.958 to 1.079) | no / no |

### Debian recipe, GCC, one frame every 20 ms: neural decoder features

15 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | in cycles | against main | AVX2 level, against 1.6.1 | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5) | 72.1 | 41.7 | **1.72** (1.65 to 1.78) | 1.78 | 1.76 | 1.56 | 0.998 (0.970 to 1.016) | no / no |

## Apple M4 Pro

macOS 26.7.1, Apple clang 17.0.0. This is a desktop computer in use and not an
isolated core, so the spread is larger. macOS gives no cycle counts. The
library built with the Homebrew recipe was checked against the installed
package opus 1.6.1: same output and same speed.

### Homebrew recipe, back to back: voice and music

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 179.2 | 60.0 | **2.99** (2.97 to 3.00) | 3.00 | 1.000 (0.987 to 1.005) | no / yes |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 190.1 | 73.3 | **2.59** (2.58 to 2.61) | 2.60 | 0.999 (0.992 to 1.010) | no / yes |
| the same at complexity 5 | 100.0 | 81.9 | **1.22** (1.20 to 1.26) | 1.22 | 1.000 (0.992 to 1.016) | no / yes |
| the same at complexity 10 | 187.6 | 72.2 | **2.60** (2.59 to 2.61) | 2.60 | 1.000 (0.979 to 1.002) | no / yes |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 119.7 | 37.3 | **3.19** (3.15 to 3.27) | 3.23 | 1.006 (0.986 to 1.029) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 122.2 | 38.0 | **3.21** (3.05 to 3.44) | 3.28 | 0.989 (0.933 to 1.047) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 168.0 | 74.7 | **2.22** (2.02 to 2.43) | 2.21 | 1.001 (0.933 to 1.096) | no / yes |
| encode, music, 48 kHz stereo, 128 kb/s | 109.8 | 106.0 | **1.03** (1.01 to 1.04) | 1.01 | 1.000 (0.985 to 1.014) | no / no |
| the same at complexity 10 | 110.4 | 107.9 | **1.02** (1.00 to 1.03) | 1.01 | 1.002 (0.970 to 1.010) | no / no |
| decode, voice call, 24 kb/s | 8.9 | 4.3 | **2.08** (2.05 to 2.10) | 2.11 | 1.001 (0.988 to 1.008) | yes / yes |
| decode, voice call, 32 kb/s | 16.0 | 11.1 | **1.43** (1.40 to 1.49) | 1.35 | 1.006 (0.984 to 1.025) | no / no |
| decode, wideband voice, 20 kb/s | 6.5 | 2.4 | **2.72** (2.66 to 2.81) | 2.77 | 0.991 (0.957 to 1.014) | yes / yes |
| decode, group voice chat, 64 kb/s | 20.1 | 14.9 | **1.34** (1.31 to 1.39) | 1.31 | 0.999 (0.982 to 1.016) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 28.7 | 29.3 | **0.98** (0.95 to 1.01) | 0.89 | 0.997 (0.973 to 1.037) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 15.6 | 10.9 | **1.43** (1.39 to 1.47) | 1.34 | 1.002 (0.986 to 1.035) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 16.5 | 11.2 | **1.44** (1.40 to 1.50) | 1.34 | 1.000 (0.956 to 1.029) | no / no |

### Plain configure, back to back: voice and music

21 rounds.

| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 | against main | noise | same output as 1.6.1 / main |
|---|--:|--:|--:|--:|--:|---|
| encode, voice call, 48 kHz mono, 24 kb/s, FEC | 169.3 | 50.1 | **3.39** (3.36 to 3.43) | 3.39 | 0.998 (0.978 to 1.009) | no / yes |
| encode, voice call, 48 kHz mono, 32 kb/s, FEC | 185.2 | 63.4 | **2.90** (2.87 to 2.96) | 2.90 | 1.003 (0.986 to 1.027) | no / yes |
| the same at complexity 5 | 93.7 | 73.8 | **1.26** (1.24 to 1.29) | 1.27 | 1.003 (0.996 to 1.025) | no / yes |
| the same at complexity 10 | 177.6 | 61.8 | **2.88** (2.87 to 2.91) | 2.90 | 0.994 (0.984 to 0.999) | no / yes |
| encode, wideband voice, 16 kHz mono, 16 kb/s | 116.2 | 31.0 | **3.68** (3.60 to 3.76) | 3.70 | 0.998 (0.984 to 1.028) | no / yes |
| encode, wideband voice, 16 kHz mono, 20 kb/s | 111.1 | 30.5 | **3.66** (3.61 to 3.69) | 3.69 | 0.993 (0.976 to 1.010) | no / yes |
| encode, group voice chat, 48 kHz mono, 64 kb/s | 137.9 | 54.5 | **2.54** (2.50 to 2.61) | 2.55 | 0.997 (0.984 to 1.016) | no / yes |
| encode, music, 48 kHz stereo, 128 kb/s | 98.9 | 89.5 | **1.10** (1.07 to 1.14) | 1.07 | 0.990 (0.973 to 1.043) | no / no |
| the same at complexity 10 | 93.8 | 85.4 | **1.11** (1.08 to 1.13) | 1.07 | 1.007 (0.989 to 1.041) | no / no |
| decode, voice call, 24 kb/s | 8.1 | 4.1 | **1.96** (1.89 to 2.00) | 1.96 | 1.005 (0.988 to 1.029) | yes / yes |
| decode, voice call, 32 kb/s | 14.2 | 9.7 | **1.46** (1.44 to 1.55) | 1.36 | 0.997 (0.967 to 1.042) | no / no |
| decode, wideband voice, 20 kb/s | 5.9 | 2.3 | **2.55** (2.47 to 2.65) | 2.60 | 1.001 (0.974 to 1.030) | yes / yes |
| decode, group voice chat, 64 kb/s | 16.8 | 12.5 | **1.35** (1.32 to 1.38) | 1.27 | 0.996 (0.981 to 1.004) | no / no |
| decode, music, 48 kHz stereo, 128 kb/s | 23.5 | 23.7 | **0.99** (0.98 to 1.01) | 0.87 | 1.003 (0.986 to 1.020) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, classic concealment | 14.2 | 9.7 | **1.48** (1.44 to 1.51) | 1.36 | 1.006 (0.991 to 1.043) | no / no |
| decode, voice call, 32 kb/s, 5 % loss, FEC | 13.9 | 9.5 | **1.47** (1.45 to 1.48) | 1.35 | 1.005 (0.979 to 1.017) | no / no |

## Library size

Code and constant tables (`size`, the column `text`), in MB:

| | 1.6.1 | main | fork |
|---|--:|--:|--:|
| arm64, Debian recipe | 4.18 | 4.21 | 4.84 |
| arm64, CMake release | 4.30 | 4.32 | 4.82 |
| x86-64, Debian recipe | 4.25 | 4.25 | 5.62 |
| x86-64, CMake release | 4.43 | 4.44 | 6.52 |

## Not measured

AMD processors, other Arm cores, Android, iOS, 32 bit and fixed point. On an
x86-64 CPU without AVX-512 the fork uses the AVX2 level, which was measured here
on the Xeon with AVX-512 switched off (`OPUS_X86_LEVEL=avx2`).

## Repeat it

    git remote add upstream https://github.com/xiph/opus.git && git fetch upstream
    BENCH_PREFIX="taskset -c 2" scripts/bench.sh --recipe debian --cc gcc
    scripts/bench.sh --recipe cmake --cc gcc
    scripts/bench.sh --recipe debian --paced 200 --rounds 15 --cc gcc

It needs git, curl, ffmpeg, autotools, CMake and a C compiler, and `perf` events
for the cycles. The workflow "Benchmark" runs it on the hosted runners of
GitHub, which are shared machines with more noise.
