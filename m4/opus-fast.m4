dnl Copyright (c) 2026 Li Pi
dnl
dnl Redistribution and use in source and binary forms, with or without
dnl modification, are permitted provided that the following conditions
dnl are met:
dnl
dnl - Redistributions of source code must retain the above copyright
dnl notice, this list of conditions and the following disclaimer.
dnl
dnl - Redistributions in binary form must reproduce the above copyright
dnl notice, this list of conditions and the following disclaimer in the
dnl documentation and/or other materials provided with the distribution.
dnl
dnl - Neither the name of Internet Society, IETF or IETF Trust, nor the
dnl names of specific contributors, may be used to endorse or promote
dnl products derived from this software without specific prior written
dnl permission.
dnl
dnl THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
dnl ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
dnl LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
dnl A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
dnl OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
dnl EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
dnl PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
dnl PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
dnl LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
dnl NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
dnl SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

dnl OPUS_FAST_KERNELS: --disable-fast, and whether the kernels of this fork
dnl cover the build (celt/fast_target.h).  If they do, they take the place of
dnl upstream's assembly, intrinsics and run-time detection.
AC_DEFUN([OPUS_FAST_KERNELS], [
AC_ARG_ENABLE([fast],
    [AS_HELP_STRING([--disable-fast], [build upstream's code without the fast kernels of this fork])],,
    [enable_fast=yes])

m4_define([FAST_AVX2_CFLAGS], [-mavx2 -mbmi -mbmi2 -mlzcnt -mpopcnt -ffp-contract=off -fno-trapping-math -fno-math-errno -falign-functions=64 -falign-loops=32])
m4_define([FAST_AVX512_CFLAGS], [-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512ifma -mavx512vnni -mprefer-vector-width=256 -mtune=sapphirerapids])

opus_fast=no
AC_MSG_CHECKING([for the fast kernels])
AS_IF([test "$enable_fast" = "no"], [opus_fast_result="no (disabled)"],
  [test "$enable_intrinsics" = "no" || test "$enable_rtcd" = "no"], [opus_fast_result="no (intrinsics or run-time detection disabled)"],
  [test "$enable_fixed_point" = "yes" || test "$enable_float_api" = "no" || test "$enable_qext" = "yes" || test "$enable_pfa" = "yes" ||
   test "$enable_fuzzing" = "yes" || test "$enable_check_asm" = "yes" || test "$enable_dnn_debug_float" = "yes" ||
   test "$enable_osce_training_data" = "yes"], [opus_fast_result="no (not with this configuration)"],
  [
    opus_fast_result="no (target or compiler not covered)"
    opus_fast_saved_CFLAGS="$CFLAGS"
    CFLAGS="$opus_fast_saved_CFLAGS -I$srcdir/celt"
    AC_COMPILE_IFELSE([AC_LANG_SOURCE([[
#define OPUS_FAST_WANT_ARM64
#include "fast_target.h"
]])], [opus_fast=arm64], [
      AC_COMPILE_IFELSE([AC_LANG_SOURCE([[
#define OPUS_FAST_WANT_X86
#include "fast_target.h"
]])], [
        CFLAGS="$opus_fast_saved_CFLAGS -I$srcdir/celt FAST_AVX2_CFLAGS FAST_AVX512_CFLAGS"
        AC_COMPILE_IFELSE([AC_LANG_SOURCE([[
#define OPUS_FAST_WANT_X86
#define OPUS_FAST_WANT_AVX512
#include "fast_target.h"
]])], [opus_fast=x86_64])
        CFLAGS="$opus_fast_saved_CFLAGS -malign-data=cacheline"
        AC_COMPILE_IFELSE([AC_LANG_SOURCE([[int aligned;]])], [FAST_X86_DATA_CFLAGS="-malign-data=cacheline"])
      ])
    ])
    CFLAGS="$opus_fast_saved_CFLAGS"
    AS_IF([test "$opus_fast" != "no"], [
      opus_fast_result="yes ($opus_fast)"
      enable_asm=no
      enable_intrinsics=no
      enable_rtcd=no
    ])
  ])
AC_MSG_RESULT([$opus_fast_result])

FAST_CPPFLAGS=""
AS_CASE([$opus_fast],
  [arm64], [FAST_CPPFLAGS="-DOPUS_FAST -DOPUS_ARM_NEON_EXACT -DOPUS_ARM_DOTPROD_DISPATCH -DOPUS_ARM_MAY_HAVE_NEON -DOPUS_ARM_MAY_HAVE_NEON_INTR -DOPUS_ARM_PRESUME_NEON -DOPUS_ARM_PRESUME_NEON_INTR -DOPUS_ARM_PRESUME_AARCH64_NEON_INTR"],
  [x86_64], [FAST_CPPFLAGS="-DOPUS_FAST"])
dnl GCC fuses products and sums where its optimiser finds them, so on arm64 the
dnl last bits of upstream's C depend on the options.  The kernels have those of
dnl -O3 without link-time optimisation, and the C around them must have them too.
AS_IF([test "$opus_fast" = "arm64"], [
  AC_COMPILE_IFELSE([AC_LANG_SOURCE([[
#ifdef __clang__
#error "clang fuses within an expression only"
#endif
int gcc;]])], [FAST_ARM64_CFLAGS="-O3 -fno-lto"])
])
FAST_X86_AVX2_CFLAGS="FAST_AVX2_CFLAGS"
FAST_X86_AVX512_CFLAGS="FAST_AVX512_CFLAGS"
AC_SUBST([FAST_CPPFLAGS])
AC_SUBST([FAST_ARM64_CFLAGS])
AC_SUBST([FAST_X86_AVX2_CFLAGS])
dnl Automake would rewrite this list if it saw it; see fast.mk.
FAST_X86_LIBADD='celt/x86/opus_x86_dispatch.lo $(FAST_X86_AVX2_OBJ) $(FAST_X86_AVX512_OBJ)'
AC_SUBST([FAST_X86_LIBADD])
AC_SUBST([FAST_X86_AVX512_CFLAGS])
AC_SUBST([FAST_X86_DATA_CFLAGS])
AM_CONDITIONAL([FAST_ARM64], [test "$opus_fast" = "arm64"])
AM_CONDITIONAL([FAST_X86], [test "$opus_fast" = "x86_64"])
])
