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

/* dred_decode_latents() with the range decoder's state in registers and the scaling eight values at a time.
 *
 * Included by dnn/dred_decoder.c only.
 */
#ifndef DRED_LATENTS_AVX2_H
#define DRED_LATENTS_AVX2_H

#include <immintrin.h>
#include "celt/x86/entcode_avx2.h"

static OPUS_INLINE void dred_latents_avx2(ec_dec *dec, float *x, const opus_uint8 *scale, const opus_uint8 *r, const opus_uint8 *p0, int dim)
{
   opus_int32 q[64], sc[64];
   ec_dec_regs s = ec_dec_load(dec);
   for (;dim>0;dim-=64,x+=64,scale+=64,r+=64,p0+=64)
   {
      const int n = IMIN(64, dim);
      int i;
      for (i=0;i<n;i++)
      {
         q[i] = r[i] == 0 || p0[i] == 255 ? 0 : ec_dec_laplace_p0(dec, &s, p0[i]<<7, r[i]<<7);
         sc[i] = IMAX(1, scale[i]);
      }
      for (i=0;i<n;i+=8)
      {
         const __m256i m = _mm256_cmpgt_epi32(_mm256_set1_epi32(n-i), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
         const __m256i v = _mm256_max_epi32(_mm256_set1_epi32(-1024), _mm256_min_epi32(_mm256_set1_epi32(1024), _mm256_maskload_epi32(&q[i], m)));
         /* a product with 256 is exact, and each division rounds for itself */
         const __m256 d = _mm256_cvtepi32_ps(_mm256_blendv_epi8(_mm256_set1_epi32(1), _mm256_maskload_epi32(&sc[i], m), m));
         _mm256_maskstore_ps(&x[i], m, _mm256_div_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(256.f)), d));
      }
   }
   ec_dec_store(dec, s);
}

#endif
