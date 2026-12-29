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

/* the int8 matrix kernels with VNNI, for vec_avx2_exact.h, which includes this in the AVX-512 copy.
 *
 * vpdpbusd adds four products of an unsigned and a signed byte to 32 bits without saturating anywhere, so any input byte is right. Two
 * of them a cycle read 64 bytes of weights a cycle, more than the second-level cache delivers. What counts then is to touch each cache
 * line once: 512 bits for weights that start on one (the build asks gcc for that), 256 for the rest, which wide loads would slow down.
 * Each takes 4 or 5 cycles, so eight to sixteen sums are under way at a time.
 */
#ifndef VEC_AVX512_EXACT_H
#define VEC_AVX512_EXACT_H

/* The sums are variables of their own: gcc keeps an array of them in memory as well, and stores all of it at every step */
/* Two blocks of 8x4 weights at a time, which are one line of the cache if w is where a line starts: from the second-level cache a line costs one load then */
static inline void sparse_cgemv8x4(float *_out, const opus_int8 *w, const int *idx, const float *scale, const float *bias, int rows, int cols, const float *_x)
{
   int i, j;
   unsigned char x[MAX_INPUTS];
   vector_ps_to_epi8(x, _x, cols);
#define PAIR(k) s##k = _mm512_dpbusd_epi32(s##k, _mm512_mask_broadcastd_epi32(_mm512_castps_si512(_mm512_broadcastss_ps(_mm_load_ss((const float *)(const void*)&x[idx[2*(k)]]))), \
      0xff00, _mm_loadu_si32(&x[idx[2*(k)+1]])), _mm512_loadu_si512(w + 64*(k)))
   for (i=0;i<rows;i+=8)
   {
      int colblocks = *idx++;
      __m512i s0, s1, s2, s3;
      __m256i one = _mm256_setzero_si256();
      s0 = s1 = s2 = s3 = _mm512_setzero_si512();
      j = 0;
      if (((size_t)w & 32) && colblocks > 0)
      {
         one = _mm256_dpbusd_epi32(one, OPUS_X86_X4(&x[*idx++]), OPUS_X86_W(w));
         j = 1; w += 32;
      }
      for (;j<colblocks-7;j+=8, w+=256, idx+=8)
      {
         PAIR(0); PAIR(1); PAIR(2); PAIR(3);
      }
      if (j<colblocks-3)
      {
         PAIR(0); PAIR(1);
         j += 4; w += 128; idx += 4;
      }
      if (j<colblocks-1)
      {
         PAIR(0);
         j += 2; w += 64; idx += 2;
      }
      if (j<colblocks)
      {
         one = _mm256_dpbusd_epi32(one, OPUS_X86_X4(&x[*idx++]), OPUS_X86_W(w));
         w += 32;
      }
      s0 = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
      one = _mm256_add_epi32(one, _mm256_add_epi32(_mm512_castsi512_si256(s0), _mm512_extracti64x4_epi64(s0, 1)));
      opus_x86_out8(_out, one, scale, bias, i);
   }
#undef PAIR
}

/* Four groups of eight rows, four blocks of four columns at a time, a sum for each; or two groups and eight blocks */
#define CGEMV_GROUP(k, a, b, c, d, o) \
   a = _mm256_dpbusd_epi32(a, v0, OPUS_X86_W(w + (k)*stride + (o))); \
   b = _mm256_dpbusd_epi32(b, v1, OPUS_X86_W(w + (k)*stride + (o) + 32)); \
   c = _mm256_dpbusd_epi32(c, v2, OPUS_X86_W(w + (k)*stride + (o) + 64)); \
   d = _mm256_dpbusd_epi32(d, v3, OPUS_X86_W(w + (k)*stride + (o) + 96))
#define CGEMV_IN(o) \
   const __m256i v0 = OPUS_X86_X4(&x[j+(o)]), v1 = OPUS_X86_X4(&x[j+(o)+4]), v2 = OPUS_X86_X4(&x[j+(o)+8]), v3 = OPUS_X86_X4(&x[j+(o)+12])
#define CGEMV_SUM(a, b, c, d) _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d))

static inline void opus_x86_cgemv32(float *out, const opus_int8 *w, const float *scale, const float *bias, int i, int cols, const unsigned char *x)
{
   const int stride = 8*cols;
   __m256i a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
   int j;
   a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = c0 = c1 = c2 = c3 = d0 = d1 = d2 = d3 = _mm256_setzero_si256();
   for (j=0;j<cols-15;j+=16, w+=128)
   {
      CGEMV_IN(0);
      CGEMV_GROUP(0, a0, a1, a2, a3, 0); CGEMV_GROUP(1, b0, b1, b2, b3, 0);
      CGEMV_GROUP(2, c0, c1, c2, c3, 0); CGEMV_GROUP(3, d0, d1, d2, d3, 0);
   }
   for (;j<cols;j+=4, w+=32)
   {
      const __m256i v = OPUS_X86_X4(&x[j]);
      a0 = _mm256_dpbusd_epi32(a0, v, OPUS_X86_W(w));            b0 = _mm256_dpbusd_epi32(b0, v, OPUS_X86_W(w + stride));
      c0 = _mm256_dpbusd_epi32(c0, v, OPUS_X86_W(w + 2*stride)); d0 = _mm256_dpbusd_epi32(d0, v, OPUS_X86_W(w + 3*stride));
   }
   opus_x86_out8(out, CGEMV_SUM(a0, a1, a2, a3), scale, bias, i);
   opus_x86_out8(out, CGEMV_SUM(b0, b1, b2, b3), scale, bias, i+8);
   opus_x86_out8(out, CGEMV_SUM(c0, c1, c2, c3), scale, bias, i+16);
   opus_x86_out8(out, CGEMV_SUM(d0, d1, d2, d3), scale, bias, i+24);
}

/* one group of eight rows, or two */
static inline __attribute__((always_inline)) void opus_x86_cgemv_few(float *out, const opus_int8 *w, const float *scale, const float *bias, int i, int cols, const unsigned char *x, const int two)
{
   const int stride = 8*cols;
   __m256i a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
   int j;
   a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = b0 = b1 = b2 = b3 = b4 = b5 = b6 = b7 = _mm256_setzero_si256();
   for (j=0;j<cols-31;j+=32, w+=256)
   {
      { CGEMV_IN(0);  CGEMV_GROUP(0, a0, a1, a2, a3, 0);   if (two) { CGEMV_GROUP(1, b0, b1, b2, b3, 0); } }
      { CGEMV_IN(16); CGEMV_GROUP(0, a4, a5, a6, a7, 128); if (two) { CGEMV_GROUP(1, b4, b5, b6, b7, 128); } }
   }
   for (;j<cols;j+=4, w+=32)
   {
      const __m256i v = OPUS_X86_X4(&x[j]);
      a0 = _mm256_dpbusd_epi32(a0, v, OPUS_X86_W(w));
      if (two) b0 = _mm256_dpbusd_epi32(b0, v, OPUS_X86_W(w + stride));
   }
   opus_x86_out8(out, _mm256_add_epi32(CGEMV_SUM(a0, a1, a2, a3), CGEMV_SUM(a4, a5, a6, a7)), scale, bias, i);
   if (two) opus_x86_out8(out, _mm256_add_epi32(CGEMV_SUM(b0, b1, b2, b3), CGEMV_SUM(b4, b5, b6, b7)), scale, bias, i+8);
}
#undef CGEMV_GROUP
#undef CGEMV_IN
#undef CGEMV_SUM

/* n groups of eight rows, 4, 2 or 1, for weights on a cache line and columns by eight: a register has two blocks of four columns */
static inline __attribute__((always_inline)) void opus_x86_cgemv_lines(float *out, const opus_int8 *w, const float *scale, const float *bias, int i, int cols, const unsigned char *x, const int n)
{
   const __m512i each = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
   const int stride = 8*cols;
   __m512i a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, d0, d1;
   int j = 0;
   a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = c0 = c1 = d0 = d1 = _mm512_setzero_si512();
#define IN(o) _mm512_permutexvar_epi32(each, _mm512_castsi128_si512(_mm_loadl_epi64((const __m128i *)(const void*)&x[j+(o)])))
#define ADD(s, v, k, o) s = _mm512_dpbusd_epi32(s, v, _mm512_load_si512((const void*)(w + (k)*stride + (o))))
   if (n < 4) for (;j<cols-31;j+=32, w+=256)
   {
      const __m512i v0 = IN(0), v1 = IN(8), v2 = IN(16), v3 = IN(24);
      ADD(a0, v0, 0, 0); ADD(a1, v1, 0, 64); ADD(a2, v2, 0, 128); ADD(a3, v3, 0, 192);
      if (n > 1) { ADD(b0, v0, 1, 0); ADD(b1, v1, 1, 64); ADD(b2, v2, 1, 128); ADD(b3, v3, 1, 192); }
   }
   for (;j<cols-15;j+=16, w+=128)
   {
      const __m512i v0 = IN(0), v1 = IN(8);
      ADD(a0, v0, 0, 0); ADD(a1, v1, 0, 64);
      if (n > 1) { ADD(b0, v0, 1, 0); ADD(b1, v1, 1, 64); }
      if (n > 2) { ADD(c0, v0, 2, 0); ADD(c1, v1, 2, 64); ADD(d0, v0, 3, 0); ADD(d1, v1, 3, 64); }
   }
   if (j<cols)
   {
      const __m512i v0 = IN(0);
      ADD(a0, v0, 0, 0);
      if (n > 1) ADD(b0, v0, 1, 0);
      if (n > 2) { ADD(c0, v0, 2, 0); ADD(d0, v0, 3, 0); }
   }
#undef IN
#undef ADD
#define OUT(k, s) do { const __m512i s_ = s; \
      opus_x86_out8(out, _mm256_add_epi32(_mm512_castsi512_si256(s_), _mm512_extracti64x4_epi64(s_, 1)), scale, bias, i+8*(k)); } while (0)
   if (n < 4) { a0 = _mm512_add_epi32(a0, a2); a1 = _mm512_add_epi32(a1, a3); }
   OUT(0, _mm512_add_epi32(a0, a1));
   if (n == 2) { b0 = _mm512_add_epi32(b0, b2); b1 = _mm512_add_epi32(b1, b3); }
   if (n > 1) OUT(1, _mm512_add_epi32(b0, b1));
   if (n > 2) { OUT(2, _mm512_add_epi32(c0, c1)); OUT(3, _mm512_add_epi32(d0, d1)); }
#undef OUT
}

static inline void cgemv8x4(float *_out, const opus_int8 *w, const float *scale, const float *bias, int rows, int cols, const float *_x)
{
   int i = 0;
   unsigned char x[MAX_INPUTS];
   vector_ps_to_epi8(x, _x, cols);
   if (((size_t)w & 63) == 0 && (cols & 7) == 0)
   {
      for (;i<rows-24;i+=32) opus_x86_cgemv_lines(_out, &w[i*cols], scale, bias, i, cols, x, 4);
      if (i<rows-8) { opus_x86_cgemv_lines(_out, &w[i*cols], scale, bias, i, cols, x, 2); i += 16; }
      if (i<rows) opus_x86_cgemv_lines(_out, &w[i*cols], scale, bias, i, cols, x, 1);
      return;
   }
   for (;i<rows-24;i+=32) opus_x86_cgemv32(_out, &w[i*cols], scale, bias, i, cols, x);
   if (i<rows-8) { opus_x86_cgemv_few(_out, &w[i*cols], scale, bias, i, cols, x, 1); i += 16; }
   if (i<rows) opus_x86_cgemv_few(_out, &w[i*cols], scale, bias, i, cols, x, 0);
}

/* tanh8_approx() (scale 1, offset 0) and sigmoid8_approx() on sixteen values: the C's operations, two of them a cycle on 16 values where 256 bits have
 * two multiplications on 8. The estimate of the reciprocal stays rcpps: the one with 512 bits gives other values. Returns how many of the n are done. */
static inline __attribute__((always_inline)) int opus_x86_rational16(float *y, const float *x, int n, const float N[3], const float D[3], const int sigmoid)
{
   const __m512 N0 = _mm512_set1_ps(N[0]), N1 = _mm512_set1_ps(N[1]), N2 = _mm512_set1_ps(N[2]);
   const __m512 D0 = _mm512_set1_ps(D[0]), D1 = _mm512_set1_ps(D[1]), D2 = _mm512_set1_ps(D[2]);
   const __m512 max_out = _mm512_set1_ps(1.f), min_out = _mm512_set1_ps(sigmoid ? 0.f : -1.f), half = _mm512_set1_ps(.5f);
   int i;
   for (i=0;i<n-15;i+=16)
   {
      const __m512 X = _mm512_loadu_ps(&x[i]), X2 = _mm512_mul_ps(X, X);
      __m512 num = _mm512_add_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(N2, X2), N1), X2), N0);
      __m512 den = _mm512_add_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(D2, X2), D1), X2), D0);
      num = _mm512_mul_ps(num, X);
      den = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_rcp_ps(_mm512_castps512_ps256(den))), _mm256_rcp_ps(_mm512_extractf32x8_ps(den, 1)), 1);
      num = _mm512_mul_ps(num, den);
      if (sigmoid) num = _mm512_add_ps(num, half);
      _mm512_storeu_ps(&y[i], _mm512_max_ps(min_out, _mm512_min_ps(max_out, num)));
   }
   return i;
}
static inline int opus_x86_tanh16(float *y, const float *x, int n)
{
   static const float N[3] = {952.52801514f, 96.39235687f, 0.60863042f}, D[3] = {952.72399902f, 413.36801147f, 11.88600922f};
   return opus_x86_rational16(y, x, n, N, D, 0);
}
static inline int opus_x86_sigmoid16(float *y, const float *x, int n)
{
   static const float N[3] = {238.13200378f, 6.02452230f, 0.00950985f}, D[3] = {952.72399902f, 103.34200287f, 0.74287558f};
   return opus_x86_rational16(y, x, n, N, D, 1);
}

#endif
