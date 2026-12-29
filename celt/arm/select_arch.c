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

/* does this CPU have the int8 dot product (FEAT_DotProd)?
 *
 * Every encoder and decoder init calls opus_select_arch(); the answer is worked
 * out on the first call and kept. Upstream's celt/arm/armcpu.c reads
 * /proc/cpuinfo through stdio; this asks the C library instead: no file, no
 * allocation. Anything unknown means no, which picks the plain NEON kernels.
 *
 * OPUS_FORCE_NO_DOTPROD=1 in the environment forces "no" (tests).
 */
#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdlib.h>
#include <string.h>
#include "cpu_support.h"

#if defined(__linux__)
#include <sys/auxv.h>
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif

static int cpu_has_dotprod(void)
{
#if defined(__ANDROID__)
   /* Its big and little cores differ and its kernel reports features only some
      of them have. compiler-rt distrusts it in the same way. */
   char soc[PROP_VALUE_MAX];
   if (__system_property_get("ro.arch", soc) > 0 && strncmp(soc, "exynos9810", 10) == 0) return 0;
#endif
   return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>

static int cpu_has_dotprod(void)
{
   int has = 0;
   size_t size = sizeof(has);
   return sysctlbyname("hw.optional.arm.FEAT_DotProd", &has, &size, NULL, 0) == 0 && has != 0;
}

#else

static int cpu_has_dotprod(void)
{
   return 0;
}
#endif

int opus_select_arch(void)
{
   /* Threads that race on the first call all store the same value. */
   static int selected = -1;
   int arch = __atomic_load_n(&selected, __ATOMIC_RELAXED);
   if (arch < 0)
   {
      const char *off = getenv("OPUS_FORCE_NO_DOTPROD");
      arch = !(off != NULL && off[0] != '\0' && strcmp(off, "0") != 0) && cpu_has_dotprod();
      __atomic_store_n(&selected, arch, __ATOMIC_RELAXED);
   }
   return arch;
}
