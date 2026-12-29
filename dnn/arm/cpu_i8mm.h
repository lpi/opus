/* Copyright (c) 2026 Li Pi */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   - Neither the name of Internet Society, IETF or IETF Trust, nor the
   names of specific contributors, may be used to endorse or promote
   products derived from this software without specific prior written
   permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/* does this CPU have the int8 matrix product (FEAT_I8MM)? As celt/arm/select_arch.c does for the dot product: worked out on the
 * first call and kept, anything unknown means no. OPUS_FORCE_NO_I8MM=1 in the environment forces "no" (tests). */
#ifndef CPU_I8MM_H
#define CPU_I8MM_H

#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#define OSCE_I8MM_MAX_COLS 320
#if defined(__clang__)
#define OSCE_I8MM_TARGET "dotprod,i8mm"
#else
#define OSCE_I8MM_TARGET "arch=armv8.2-a+dotprod+i8mm"
#endif

static int osce_cpu_i8mm(void)
{
#if defined(__linux__)
   return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#elif defined(__APPLE__)
   int has = 0;
   size_t size = sizeof(has);
   return sysctlbyname("hw.optional.arm.FEAT_I8MM", &has, &size, NULL, 0) == 0 && has != 0;
#else
   return 0;
#endif
}

static OPUS_INLINE int osce_has_i8mm(void)
{
   /* Threads that race on the first call all store the same value. */
   static int selected = -1;
   int has = __atomic_load_n(&selected, __ATOMIC_RELAXED);
   if (has < 0)
   {
      const char *off = getenv("OPUS_FORCE_NO_I8MM");
      has = !(off != NULL && off[0] != '\0' && strcmp(off, "0") != 0) && osce_cpu_i8mm();
      __atomic_store_n(&selected, has, __ATOMIC_RELAXED);
   }
   return has;
}

#endif
