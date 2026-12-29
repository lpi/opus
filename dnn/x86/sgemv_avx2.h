/* Copyright (c) 2018 Mozilla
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

/* strips of 96, 64 and 32 rows of a dense float layer. Every output sums its columns in order, each product rounded before it is
 * added, as in the 16-row strips of sgemv(). There one column's additions wait for the last one's; twelve and eight registers of sums
 * fill that time. */
#ifndef SGEMV_AVX2_H
#define SGEMV_AVX2_H

static inline __attribute__((always_inline)) void sgemv_strip_avx2(float *y, const float *w, int cols, int col_stride, const float *x, const int m)
{
   __m256 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11;
   int j;
   s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = s8 = s9 = s10 = s11 = _mm256_setzero_ps();
#define SG_ADD(k) if (k < m) s##k = _mm256_add_ps(s##k, _mm256_mul_ps(v, _mm256_loadu_ps(&w[8*k])))
#define SG_ST(k) if (k < m) _mm256_storeu_ps(&y[8*k], s##k)
   for (j=0;j<cols;j++, w += col_stride)
   {
      const __m256 v = _mm256_broadcast_ss(&x[j]);
      SG_ADD(0); SG_ADD(1); SG_ADD(2); SG_ADD(3); SG_ADD(4); SG_ADD(5); SG_ADD(6); SG_ADD(7); SG_ADD(8); SG_ADD(9); SG_ADD(10); SG_ADD(11);
   }
   SG_ST(0); SG_ST(1); SG_ST(2); SG_ST(3); SG_ST(4); SG_ST(5); SG_ST(6); SG_ST(7); SG_ST(8); SG_ST(9); SG_ST(10); SG_ST(11);
#undef SG_ADD
#undef SG_ST
}

/* returns the number of rows done; fewer than 32 are left */
static inline int sgemv_strips_avx2(float *out, const float *weights, int rows, int cols, int col_stride, const float *x)
{
   int i = 0;
   /* 96 where 64s would leave 32 */
   if (rows >= 96 && (rows & 32)) { sgemv_strip_avx2(&out[i], &weights[i], cols, col_stride, x, 12); i += 96; }
   for (;i<=rows-64;i+=64) sgemv_strip_avx2(&out[i], &weights[i], cols, col_stride, x, 8);
   if (i <= rows-32) { sgemv_strip_avx2(&out[i], &weights[i], cols, col_stride, x, 4); i += 32; }
   return i;
}

#endif
