/* Copyright (c) 2022 Amazon
   Copyright (c) 2026 Li Pi */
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

/* AVX2 for dred_encoder.c and pitchdnn.c with the C's exact bits. Included by those files only. */
#ifndef DRED_ENCODER_AVX2_H
#define DRED_ENCODER_AVX2_H

#include <immintrin.h>
#include "celt/x86/entcode_avx2.h"

/* (float)FLOAT2INT16(in[i]) + VERY_SMALL. The maximum and minimum give their second operand for a NaN, as the macros do */
static OPUS_INLINE int dred_float2int16_avx2(float *out, const float *in, int n)
{
   int i;
   for (i=0;i+8<=n;i+=8)
   {
      __m256 x = _mm256_mul_ps(_mm256_loadu_ps(in+i), _mm256_set1_ps(CELT_SIG_SCALE));
      x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-32768)), _mm256_set1_ps(32767));
      x = _mm256_cvtepi32_ps(_mm256_cvtps_epi32(x));
      _mm256_storeu_ps(out+i, _mm256_add_ps(x, _mm256_set1_ps(VERY_SMALL)));
   }
   return i;
}

/* The first of the largest values, if it is above floor; else 0. There are n, a multiple of 4 and 8 at least, and no NaN */
static OPUS_INLINE int first_max_avx2(const float *x, int n, float floor)
{
   __m256 m = _mm256_set1_ps(floor);
   __m128 h;
   int i;
   for (i=0;i<n;i+=8)
   {
      if (i > n-8) i = n-8;
      m = _mm256_max_ps(m, _mm256_loadu_ps(x+i));
   }
   h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
   h = _mm_max_ps(h, _mm_movehl_ps(h, h));
   h = _mm_max_ss(h, _mm_movehdup_ps(h));
   if (!(_mm_cvtss_f32(h) > floor)) return 0;
   m = _mm256_broadcastss_ps(h);
   for (i=0;;i+=8)
   {
      int k;
      if (i > n-8) i = n-8;
      k = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x+i), m, _CMP_EQ_OQ));
      if (k) return i + __builtin_ctz(k);
   }
}

#endif
