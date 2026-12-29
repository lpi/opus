/* Copyright (c) 2002-2008 Jean-Marc Valin
   Copyright (c) 2007-2008 CSIRO
   Copyright (c) 2007-2009 Xiph.Org Foundation
   Copyright (c) 2024 Arm Limited
   Copyright (c) 2006-2011, Skype Limited. All rights reserved.
   Copyright (c) 2010-2011 Xiph.Org Foundation, Skype Limited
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

/* the plain passes over PCM, eight or sixteen samples at a time: conversion to 16 bits and range checks. */
#ifndef PCM_AVX2_H
#define PCM_AVX2_H

#include <immintrin.h>

/* FLOAT2INT16() of eight samples. The operands' order makes a NaN the C's -32768 */
static OPUS_INLINE __m256i pcm_int32_avx2(const __m256 v)
{
   const __m256 x = _mm256_mul_ps(v, _mm256_set1_ps(CELT_SIG_SCALE));
   return _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-32768.f)), _mm256_set1_ps(32767.f)));
}

/* out[k] = FLOAT2INT16(in[stride*k]), stride 1 or 2. Returns the first k not done */
static OPUS_INLINE int pcm_float2int16_avx2(opus_int16 *out, const float *in, int n, int stride)
{
   int k = 0;
   if (stride == 1)
   {
      for (; k < n - 15; k += 16)
      {
         const __m256i a = pcm_int32_avx2(_mm256_loadu_ps(&in[k])), b = pcm_int32_avx2(_mm256_loadu_ps(&in[k + 8]));
         _mm256_storeu_si256((__m256i *)&out[k], _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8));
      }
      for (; k < n - 7; k += 8)
      {
         const __m256i a = pcm_int32_avx2(_mm256_loadu_ps(&in[k]));
         _mm_storeu_si128((__m128i *)&out[k], _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
      }
   } else {
      /* reads one sample past the last one it needs */
      for (; k < n - 8; k += 8)
      {
         const __m256 v = _mm256_shuffle_ps(_mm256_loadu_ps(&in[2*k]), _mm256_loadu_ps(&in[2*k + 8]), 0x88);
         const __m256i a = _mm256_permute4x64_epi64(pcm_int32_avx2(v), 0xD8);
         _mm_storeu_si128((__m128i *)&out[k], _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
      }
   }
   return k;
}

/* Bit 0: a sample's magnitude is above limit, bit 1: there is a NaN */
static OPUS_INLINE int pcm_above_avx2(const float *x, int len, float limit)
{
   const __m256 lim = _mm256_set1_ps(limit), sign = _mm256_set1_ps(-0.f);
   __m256 above = _mm256_setzero_ps(), nan = above;
   int i = 0, r;
#define PCM_ABOVE(v) do { const __m256 v_ = v; \
      above = _mm256_or_ps(above, _mm256_cmp_ps(_mm256_andnot_ps(sign, v_), lim, _CMP_GT_OQ)); \
      nan = _mm256_or_ps(nan, _mm256_cmp_ps(v_, v_, _CMP_UNORD_Q)); } while (0)
   for (; i < len - 7; i += 8) PCM_ABOVE(_mm256_loadu_ps(&x[i]));
   for (; i < len; i++) PCM_ABOVE(_mm256_broadcast_ss(&x[i]));
#undef PCM_ABOVE
   r = !_mm256_testz_si256(_mm256_castps_si256(above), _mm256_castps_si256(above));
   return r | !_mm256_testz_si256(_mm256_castps_si256(nan), _mm256_castps_si256(nan)) << 1;
}

#endif
