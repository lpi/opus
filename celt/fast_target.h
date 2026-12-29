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

/* Whether the fork's kernels cover the target and the compiler: the build systems compile this file and read the result.
   A build that is not covered is upstream's build. */
#ifndef FAST_TARGET_H
#define FAST_TARGET_H

#if !defined(__GNUC__) || defined(__FAST_MATH__) || defined(_WIN32)
#error "not covered: compiler"
#endif

#if defined(OPUS_FAST_WANT_ARM64)
/* The dot product and the matrix product are found at run time on these systems. */
# if !defined(__aarch64__) || !defined(__ARM_NEON) || !defined(__LP64__) || defined(__ARM_BIG_ENDIAN) || \
     !(defined(__linux__) || defined(__APPLE__))
#  error "not covered: target"
# endif
# include <arm_neon.h>

#elif defined(OPUS_FAST_WANT_X86)
/* The code around the kernels must be SSE2 code, which is what they reproduce: with SSE4.1 upstream's floor() differs,
   with FMA the compiler fuses. The dispatcher is ELF assembly. */
# if !defined(__x86_64__) || !defined(__LP64__) || !defined(__linux__) || !defined(__ELF__) || defined(__ANDROID__) || \
     (!defined(OPUS_FAST_WANT_AVX512) && (defined(__SSE4_1__) || defined(__AVX__) || defined(__FMA__)))
#  error "not covered: target"
# endif
# ifdef OPUS_FAST_WANT_AVX512
#  include <immintrin.h>
__m256i opus_fast_target(__m256i a, __m256i b)
{
   return _mm256_dpbusd_epi32(_mm256_madd52lo_epu64(a, a, b), a, b);
}
# endif

#else
# error "which target?"
#endif

int opus_fast_covered;

#endif
