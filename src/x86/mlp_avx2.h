/* Copyright (c) 2008-2011 Octasic Inc.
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

/* gemm_accum() of src/mlp.c in AVX2. Every output adds its products one by one in the order of the inputs, as in the C, so the
 * bits are the C's; all outputs of the layer (32 or 24) go side by side instead of one after the other.
 *
 * Included by src/mlp.c only.
 */
#ifndef MLP_AVX2_H
#define MLP_AVX2_H

#include <immintrin.h>

static inline __attribute__((always_inline)) void gemm_strip_avx2(float *out, const opus_int8 *w, int cols, int col_stride, const float *x, const int m)
{
   __m256 s[4];
   int j, k;
   for (k=0;k<m;k++) s[k] = _mm256_loadu_ps(&out[8*k]);
   for (j=0;j<cols;j++, w += col_stride)
   {
      const __m256 v = _mm256_broadcast_ss(&x[j]);
      for (k=0;k<m;k++) s[k] = _mm256_add_ps(s[k], _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)&w[8*k]))), v));
   }
   for (k=0;k<m;k++) _mm256_storeu_ps(&out[8*k], s[k]);
}

/* returns the number of rows done, a multiple of 8 */
static int gemm_accum_avx2(float *out, const opus_int8 *weights, int rows, int cols, int col_stride, const float *x)
{
   int i = 0;
   for (;i<=rows-32;i+=32) gemm_strip_avx2(&out[i], &weights[i], cols, col_stride, x, 4);
   for (;i<=rows-24;i+=24) gemm_strip_avx2(&out[i], &weights[i], cols, col_stride, x, 3);
   for (;i<=rows-8;i+=8) gemm_strip_avx2(&out[i], &weights[i], cols, col_stride, x, 1);
   return i;
}

#endif
