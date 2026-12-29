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

/* the int8 matrix kernels of dnn/vec_avx.h in AVX2, with the bits of its SSE2 code (what x86_64 ran before).
 *
 * Upstream's AVX2 kernels differ from its SSE2 ones in two ways: the input is rounded by the FPU (ties to even, with a fused
 * multiply-add) instead of floor(.5 + 127*x), and maddubs saturates its 16-bit pair sums where the SSE2 code does not.
 * No pair can saturate as long as no input byte is 255: every shipped matrix has |w[2k] + w[2k+1]| <= 129 when the signs agree
 * (tests/x86_dispatch.rs), and 254*129 = 32766. A byte is 255 only when an input is above 1.0039; the
 * matrix product then takes the slow way.
 */
#ifndef VEC_AVX2_EXACT_H
#define VEC_AVX2_EXACT_H

#ifdef OPUS_X86_COPY_AVX512
/* x[i] = 127 + (int)floor(.5 + 127*_x[i]), as unsigned char, with 127*_x rounded to float as in the C. The sum is rounded down: every whole number it
 * could pass on the way is a float itself, so its floor is that of the exact sum. Out of range of int and for NaN the conversion gives 0x80000000 as
 * the C's does; the low byte is what is kept. */
static inline void vector_ps_to_epi8(unsigned char *x, const float *_x, int len)
{
   int i;
#define OPUS_X86_DOWN (_MM_FROUND_TO_NEG_INF|_MM_FROUND_NO_EXC)
   for (i=0;i<len;i+=16)
   {
      const __mmask16 k = len-i >= 16 ? 0xFFFF : (__mmask16)((1 << (len-i)) - 1);
      const __m512 p = _mm512_mul_ps(_mm512_set1_ps(127.f), _mm512_maskz_loadu_ps(k, _x+i));
      const __m512i r = _mm512_cvt_roundps_epi32(_mm512_add_round_ps(p, _mm512_set1_ps(.5f), OPUS_X86_DOWN), OPUS_X86_DOWN);
      _mm512_mask_cvtepi32_storeu_epi8(x+i, k, _mm512_add_epi32(r, _mm512_set1_epi32(127)));
   }
#undef OPUS_X86_DOWN
}
#else
/* x[i] = 127 + (int)floor(.5 + 127*_x[i]), as unsigned char, for one vector: 127*_x is rounded to float in both. p - floor(p) is
   exact when it is below .5, and rounding cannot take it from .5 or more to below, so the comparison is that of the exact sum. Out of
   range of int, both conversions give 0x80000000; the low byte is what is kept. */
static inline __m256i opus_x86_su8(const float *_x)
{
   const __m256 p = _mm256_mul_ps(_mm256_set1_ps(127.f), _mm256_loadu_ps(_x));
   const __m256 f = _mm256_floor_ps(p);
   const __m256i up = _mm256_castps_si256(_mm256_cmp_ps(_mm256_sub_ps(p, f), _mm256_set1_ps(.5f), _CMP_GE_OQ));
   const __m256i r = _mm256_add_epi32(_mm256_sub_epi32(_mm256_cvttps_epi32(f), up), _mm256_set1_epi32(127));
   return _mm256_and_si256(r, _mm256_set1_epi32(255));
}

/* Returns whether some byte is 255. */
static inline int vector_ps_to_epi8(unsigned char *x, const float *_x, int len)
{
   int i = 0;
   __m128i any = _mm_setzero_si128();
   const __m128i top = _mm_set1_epi8((char)255);
   while (len >= 16)
   {
      __m256i v = _mm256_packs_epi32(opus_x86_su8(&_x[i]), opus_x86_su8(&_x[i+8]));
      __m128i b = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));   /* 0-3 8-11 4-7 12-15 */
      b = _mm_shuffle_epi32(b, _MM_SHUFFLE(3, 1, 2, 0));
      any = _mm_or_si128(any, _mm_cmpeq_epi8(b, top));
      _mm_storeu_si128((__m128i *)(void*)&x[i], b);
      if (i == len-16) break;
      i = i+16 < len-16 ? i+16 : len-16;   /* at the end some come out a second time */
   }
   if (len < 16)
   {
      int n = len - i, k;
      float in[16] = {0};
      unsigned char o[16];
      __m256i v;
      __m128i b;
      for (k=0;k<n;k++) in[k] = _x[i+k];
      v = _mm256_packs_epi32(opus_x86_su8(&in[0]), opus_x86_su8(&in[8]));
      b = _mm_shuffle_epi32(_mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)), _MM_SHUFFLE(3, 1, 2, 0));
      any = _mm_or_si128(any, _mm_cmpeq_epi8(b, top));
      _mm_storeu_si128((__m128i *)(void*)o, b);
      for (k=0;k<n;k++) x[i+k] = o[k];
   }
   return _mm_movemask_epi8(any) != 0;
}

#endif

/* x as unsigned, w as signed bytes: the sums of four products in 32 bits, 16-bit pair sums that cannot saturate (see above) */
static inline __m256i opus_x86_dot4(__m256i x, __m256i w)
{
   return _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), _mm256_set1_epi16(1));
}
/* ... and for any bytes */
static inline __m256i opus_x86_dot4_any(__m256i x, __m256i w)
{
   __m256i xh = _mm256_srli_epi16(x, 8), wh = _mm256_srai_epi16(w, 8);
   __m256i xl = _mm256_and_si256(x, _mm256_set1_epi16(255)), wl = _mm256_srai_epi16(_mm256_slli_epi16(w, 8), 8);
   return _mm256_add_epi32(_mm256_madd_epi16(xh, wh), _mm256_madd_epi16(xl, wl));
}
#define OPUS_X86_X4(p) _mm256_castps_si256(_mm256_broadcast_ss((const float *)(const void*)(p)))
#define OPUS_X86_W(p) _mm256_loadu_si256((const __m256i *)(const void*)(p))

/* Eight sums become outputs, with compute_linear()'s bias, if there is one, added here: a pass over the outputs less, and a bias that
 * is not in the first-level cache arrives while the next weights do. i: the first of the eight */
static inline __attribute__((always_inline)) void opus_x86_out8(float *out, __m256i sum, const float *scale, const float *bias, int i)
{
   __m256 y = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), _mm256_loadu_ps(scale+i));
   if (bias != NULL) y = _mm256_add_ps(y, _mm256_loadu_ps(bias+i));
   _mm256_storeu_ps(out+i, y);
}

#ifdef OPUS_X86_COPY_AVX512
#include "x86/vec_avx512_exact.h"
#else

static inline void sparse_cgemv8x4(float *_out, const opus_int8 *w, const int *idx, const float *scale, const float *bias, int rows, int cols, const float *_x)
{
   int i, j;
   unsigned char x[MAX_INPUTS];
   int any = vector_ps_to_epi8(x, _x, cols);
   for (i=0;i<rows;i+=8)
   {
      int colblocks = *idx++;
      __m256i sum = _mm256_setzero_si256();
      if (any) for (j=0;j<colblocks;j++, w+=32) sum = _mm256_add_epi32(sum, opus_x86_dot4_any(OPUS_X86_X4(&x[*idx++]), OPUS_X86_W(w)));
      else
      {
         for (j=0;j<colblocks-3;j+=4, w+=128, idx+=4)
         {
            __m256i a = _mm256_add_epi32(opus_x86_dot4(OPUS_X86_X4(&x[idx[0]]), OPUS_X86_W(w)), opus_x86_dot4(OPUS_X86_X4(&x[idx[1]]), OPUS_X86_W(w+32)));
            __m256i b = _mm256_add_epi32(opus_x86_dot4(OPUS_X86_X4(&x[idx[2]]), OPUS_X86_W(w+64)), opus_x86_dot4(OPUS_X86_X4(&x[idx[3]]), OPUS_X86_W(w+96)));
            sum = _mm256_add_epi32(sum, _mm256_add_epi32(a, b));
         }
         for (;j<colblocks;j++, w+=32) sum = _mm256_add_epi32(sum, opus_x86_dot4(OPUS_X86_X4(&x[*idx++]), OPUS_X86_W(w)));
      }
      opus_x86_out8(_out, sum, scale, bias, i);
   }
}

/* n groups of eight rows at a time: they share the loads of the input, which take as long as the products. No byte of x is 255. */
static inline __attribute__((always_inline)) void opus_x86_cgemv_groups(float *out, const opus_int8 *w, const float *scale, const float *bias, int i, int cols, const unsigned char *x, const int n)
{
   const int stride = 8*cols;
   __m256i s0, s1, s2, s3;
   int j;
   s0 = s1 = s2 = s3 = _mm256_setzero_si256();
#define ROWS(k, v, o) if (n > k) s##k = _mm256_add_epi32(s##k, opus_x86_dot4(v, OPUS_X86_W(w + k*stride + (o))))
   for (j=0;j<cols-4;j+=8, w+=64)
   {
      const __m256i a = OPUS_X86_X4(&x[j]), b = OPUS_X86_X4(&x[j+4]);
      ROWS(0, a, 0); ROWS(1, a, 0); ROWS(2, a, 0); ROWS(3, a, 0);
      ROWS(0, b, 32); ROWS(1, b, 32); ROWS(2, b, 32); ROWS(3, b, 32);
   }
   if (j<cols)
   {
      const __m256i a = OPUS_X86_X4(&x[j]);
      ROWS(0, a, 0); ROWS(1, a, 0); ROWS(2, a, 0); ROWS(3, a, 0);
   }
#undef ROWS
   opus_x86_out8(out, s0, scale, bias, i);
   if (n > 1) opus_x86_out8(out, s1, scale, bias, i+8);
   if (n > 2) opus_x86_out8(out, s2, scale, bias, i+16);
   if (n > 3) opus_x86_out8(out, s3, scale, bias, i+24);
}

static inline void cgemv8x4(float *_out, const opus_int8 *w, const float *scale, const float *bias, int rows, int cols, const float *_x)
{
   int i = 0, j;
   unsigned char x[MAX_INPUTS];
   if (vector_ps_to_epi8(x, _x, cols))
   {
      for (;i<rows;i+=8)
      {
         __m256i sum = _mm256_setzero_si256();
         for (j=0;j<cols;j+=4, w+=32) sum = _mm256_add_epi32(sum, opus_x86_dot4_any(OPUS_X86_X4(&x[j]), OPUS_X86_W(w)));
         opus_x86_out8(_out, sum, scale, bias, i);
      }
      return;
   }
   for (;i<rows-24;i+=32) opus_x86_cgemv_groups(_out, &w[i*cols], scale, bias, i, cols, x, 4);
   if (i<rows-8) { opus_x86_cgemv_groups(_out, &w[i*cols], scale, bias, i, cols, x, 2); i += 16; }
   if (i<rows) opus_x86_cgemv_groups(_out, &w[i*cols], scale, bias, i, cols, x, 1);
}

#endif /* OPUS_X86_COPY_AVX512 */
/* conv2d_3x3_float() and the bias after it, the additions of each output in the C's order. in[t]: the input of three times, channel after channel,
 * height+2 values each. 16 outputs at a time in the AVX-512 copy, 8 in the other, single ones at the end. */
#ifdef OPUS_X86_COPY_AVX512
#define CONV_STEP 16
#define CONV_V    __m512
#define CONV_(op) _mm512_##op##_ps
#else
#define CONV_STEP 8
#define CONV_V    __m256
#define CONV_(op) _mm256_##op##_ps
#endif
static inline void conv2d_3x3_rows(float *out, const float *weights, const float *bias, int in_channels, int out_channels, const float *const in[3], int height, int hstride)
{
   int i, m, j;
   for (i=0;i<out_channels;i++,out+=hstride)
   {
      const float b = bias != NULL ? bias[i] : 0;
      for (m=0;m<in_channels;m++,weights+=9)
      {
         const float *x = in[0] + m*(height+2), *y = in[1] + m*(height+2), *z = in[2] + m*(height+2);
         const CONV_V w0 = CONV_(set1)(weights[0]), w1 = CONV_(set1)(weights[1]), w2 = CONV_(set1)(weights[2]);
         const CONV_V w3 = CONV_(set1)(weights[3]), w4 = CONV_(set1)(weights[4]), w5 = CONV_(set1)(weights[5]);
         const CONV_V w6 = CONV_(set1)(weights[6]), w7 = CONV_(set1)(weights[7]), w8 = CONV_(set1)(weights[8]);
         const int last = bias != NULL && m == in_channels-1;
         for (j=0;j+CONV_STEP<=height;j+=CONV_STEP)
         {
            CONV_V s = CONV_(mul)(w0, CONV_(loadu)(x+j));
            s = CONV_(add)(s, CONV_(mul)(w1, CONV_(loadu)(x+j+1)));
            s = CONV_(add)(s, CONV_(mul)(w2, CONV_(loadu)(x+j+2)));
            s = CONV_(add)(s, CONV_(mul)(w3, CONV_(loadu)(y+j)));
            s = CONV_(add)(s, CONV_(mul)(w4, CONV_(loadu)(y+j+1)));
            s = CONV_(add)(s, CONV_(mul)(w5, CONV_(loadu)(y+j+2)));
            s = CONV_(add)(s, CONV_(mul)(w6, CONV_(loadu)(z+j)));
            s = CONV_(add)(s, CONV_(mul)(w7, CONV_(loadu)(z+j+1)));
            s = CONV_(add)(s, CONV_(mul)(w8, CONV_(loadu)(z+j+2)));
            s = CONV_(add)(m == 0 ? CONV_(set1)(0.f) : CONV_(loadu)(out+j), s);
            if (last) s = CONV_(add)(s, CONV_(set1)(b));
            CONV_(storeu)(out+j, s);
         }
         for (;j<height;j++)
         {
            const float s = weights[0]*x[j] + weights[1]*x[j+1] + weights[2]*x[j+2] + weights[3]*y[j] + weights[4]*y[j+1] + weights[5]*y[j+2]
                          + weights[6]*z[j] + weights[7]*z[j+1] + weights[8]*z[j+2];
            out[j] = (m == 0 ? 0 : out[j]) + s;
            if (last) out[j] += b;
         }
      }
   }
}
#undef CONV_
#undef CONV_V
#undef CONV_STEP

#endif
