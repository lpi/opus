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

/* x86_64 run-time dispatch for the whole codec.
 *
 * One binary has to run on every x86-64 CPU, so the compiler may use SSE2 only. The build systems compile the codec's sources
 * three times: once for the baseline (OPUS_X86_BASE), once for AVX2 and BMI2 (OPUS_X86_COPY_AVX2), and once for the AVX-512 of
 * Ice Lake and Zen 4 and later (OPUS_X86_COPY_AVX512, and OPUS_X86_COPY_AVX2 too: it has all of the AVX2 copy's kernels, except
 * where it has better ones). opus_x86_names.h gives every global symbol of a copy its own name. The public functions keep their plain names here: each looks at the level and jumps to one
 * copy, with its arguments untouched (some are variadic). Inside a copy all calls are direct, so nothing else needs dispatching.
 * The weights and tables are shared.
 *
 * All copies give the same bits: none may fuse multiply-adds (no FMA flag, -ffp-contract=off; NSQ_del_dec_avx2.h asks for FMA for one
 * function, which does integer arithmetic with it), and gcc and clang do not reorder floating point without -ffast-math. State made by one
 * copy is valid in the others: same structs, no function pointers.
 *
 * OPUS_X86_LEVEL=c or avx2 in the environment keeps to that copy (tests).
 */
#include <cpuid.h>
#include <stdlib.h>
#include <string.h>

/* 0: the baseline copy, 1: AVX2, 2: AVX-512. A plain read of it before the constructor ran picks the baseline, which is right, only slower. */
__attribute__((visibility("hidden"))) unsigned char opus_x86_level;

static unsigned char detect(void)
{
   unsigned a, b, c, d, lo, hi;
   const unsigned c1 = bit_SSSE3 | bit_SSE4_1 | bit_SSE4_2 | bit_POPCNT | bit_OSXSAVE | bit_AVX | bit_FMA;
   const unsigned b7 = bit_AVX512F | bit_AVX512DQ | bit_AVX512IFMA | bit_AVX512BW | bit_AVX512VL;
   const char *force = getenv("OPUS_X86_LEVEL");
   if (force != NULL && strcmp(force, "c") == 0) return 0;
   if (!__get_cpuid(1, &a, &b, &c, &d) || (c & c1) != c1) return 0;
   __asm__ ("xgetbv" : "=a" (lo), "=d" (hi) : "c" (0));
   if ((lo & 6) != 6) return 0;                               /* the system saves the SSE and AVX registers */
   if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (b & (bit_AVX2 | bit_BMI | bit_BMI2)) != (bit_AVX2 | bit_BMI | bit_BMI2)) return 0;
   if (!__get_cpuid(0x80000001, &a, &b, &c, &d) || !(c & (1u << 5))) return 0;   /* LZCNT */
   if (force != NULL && strcmp(force, "avx2") == 0) return 1;
   if ((lo & 0xe6) != 0xe6) return 1;                         /* and the AVX-512 ones */
   if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (b & b7) != b7 || !(c & bit_AVX512VNNI)) return 1;
   return 2;
}

__attribute__((constructor)) static void opus_x86_init(void)
{
   opus_x86_level = detect();
}

/* a section each, so that the linker can still drop what nobody calls */
#define OPUS_X86_THUNK(f) __asm__ ( \
   ".pushsection .text." #f ",\"ax\",@progbits\n" \
   ".p2align 4\n" \
   ".globl " #f "\n" \
   ".type " #f ",@function\n" \
   #f ":\n" \
   ".cfi_startproc\n" \
   "endbr64\n" \
   "cmpb $1, opus_x86_level(%rip)\n" \
   "jb " #f "_x86base@PLT\n" \
   "je " #f "_avx2@PLT\n" \
   "jmp " #f "_avx512@PLT\n" \
   ".cfi_endproc\n" \
   ".size " #f ", .-" #f "\n" \
   ".popsection\n");
#include "opus_x86_names.h"
