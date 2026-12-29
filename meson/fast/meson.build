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

# The fast kernels of this fork: see README.fast.md and celt/fast_target.h.
# Sets fast_target to 'arm64', 'x86_64' or, if they do not cover the target,
# the compiler or the options, to 'none'.
fast_target = 'none'
fast_lib_args = []
fast_name_args = ['-DOPUS_EXPORT=', '-include', top_srcdir / 'celt/x86/opus_x86_names.h']
fast_dotprod_args = ['-march=armv8.2-a+dotprod']
fast_avx2_args = ['-mavx2', '-mbmi', '-mbmi2', '-mlzcnt', '-mpopcnt', '-ffp-contract=off',
  '-fno-trapping-math', '-fno-math-errno', '-falign-functions=64', '-falign-loops=32',
  '-DOPUS_X86_COPY_AVX2']
fast_avx512_args = fast_avx2_args + ['-mavx512f', '-mavx512bw', '-mavx512dq', '-mavx512vl',
  '-mavx512ifma', '-mavx512vnni', '-mprefer-vector-width=256', '-mtune=sapphirerapids',
  '-DOPUS_X86_COPY_AVX512']

if (get_option('fast') and not opt_intrinsics.disabled() and not opt_rtcd.disabled()
    and not opt_fixed_point and not opt_pfa.enabled() and not opt_fuzzing and not opt_check_asm
    and not disable_float_api and not get_option('dnn-debug-float').enabled()
    and cc.get_argument_syntax() != 'msvc')
  fast_check = '#define OPUS_FAST_WANT_@0@\n#include "fast_target.h"\n'
  fast_includes = include_directories('../../celt')
  if cc.compiles(fast_check.format('ARM64'), include_directories: fast_includes,
                 name: 'fast kernels for arm64')
    fast_target = 'arm64'
  elif (cc.compiles(fast_check.format('X86'), include_directories: fast_includes,
                    name: 'fast kernels for x86-64') and
        cc.compiles('#define OPUS_FAST_WANT_AVX512\n' + fast_check.format('X86'),
                    include_directories: fast_includes, args: fast_avx512_args,
                    name: 'fast kernels for x86-64 with AVX-512'))
    fast_target = 'x86_64'
  endif
endif

if fast_target != 'none'
  # They take the place of upstream's intrinsics and run-time detection.
  add_project_arguments('-DOPUS_FAST', language: 'c')
endif
if fast_target == 'arm64'
  add_project_arguments('-DOPUS_ARM_NEON_EXACT', '-DOPUS_ARM_DOTPROD_DISPATCH',
    '-DOPUS_ARM_MAY_HAVE_NEON', '-DOPUS_ARM_MAY_HAVE_NEON_INTR', '-DOPUS_ARM_PRESUME_NEON',
    '-DOPUS_ARM_PRESUME_NEON_INTR', '-DOPUS_ARM_PRESUME_AARCH64_NEON_INTR', language: 'c')
  # GCC fuses products and sums where its optimiser finds them, so on arm64
  # the last bits of upstream's C depend on the options. The kernels have those
  # of -O3 without link-time optimisation, and the C around them must too.
  if cc.get_id() == 'gcc'
    fast_lib_args = ['-O3', '-fno-lto']
    fast_dotprod_args += fast_lib_args
  endif
elif fast_target == 'x86_64'
  fast_lib_args = ['-DOPUS_X86_BASE'] + fast_name_args + cc.get_supported_arguments('-malign-data=cacheline')
endif
