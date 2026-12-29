/* Copyright (c) 2003-2004, Mark Borgerding
   Copyright (c) 2005-2007, Xiph.Org Foundation
   Copyright (c) 2008,      Xiph.Org Foundation, CSIRO
   Copyright (c) 2023 Amazon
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

/* AVX2 FFTs of 320 and 480 points that round exactly as kiss_fft.c.
 *
 * Every output goes through the C's own products and additions in the C's order; only which butterflies run side by side differs. The
 * first two stages take neighbouring inputs, two groups of four per vector, so the bit reversal needs no index table; the later stages
 * work on blocks of eight real and eight imaginary parts and read their twiddles in sequence. After the arm64 kernel.
 *
 * Included by celt/kiss_fft.c only.
 */
#ifndef KISS_FFT_AVX2_H
#define KISS_FFT_AVX2_H

#include <immintrin.h>
#include "kiss_fft_avx2_tables.h"

typedef struct { __m256 r, i; } fft_v;

#define FFT_ADD _mm256_add_ps
#define FFT_SUB _mm256_sub_ps
#define FFT_MUL _mm256_mul_ps
#define FFT_SET _mm256_set1_ps
static OPUS_INLINE fft_v fft_add(fft_v a, fft_v b) { fft_v c; c.r = FFT_ADD(a.r, b.r); c.i = FFT_ADD(a.i, b.i); return c; }
static OPUS_INLINE fft_v fft_sub(fft_v a, fft_v b) { fft_v c; c.r = FFT_SUB(a.r, b.r); c.i = FFT_SUB(a.i, b.i); return c; }
static OPUS_INLINE fft_v fft_ld(const float *p) { fft_v c; c.r = _mm256_loadu_ps(p); c.i = _mm256_loadu_ps(p + 8); return c; }
static OPUS_INLINE void fft_st(float *p, fft_v a) { _mm256_storeu_ps(p, a.r); _mm256_storeu_ps(p + 8, a.i); }
/* as complex numbers */
static OPUS_INLINE void fft_st2(float *p, fft_v a)
{
   const __m256 l = _mm256_unpacklo_ps(a.r, a.i), h = _mm256_unpackhi_ps(a.r, a.i);
   _mm256_storeu_ps(p, _mm256_permute2f128_ps(l, h, 0x20));
   _mm256_storeu_ps(p + 8, _mm256_permute2f128_ps(l, h, 0x31));
}

/* C_MUL */
static OPUS_INLINE fft_v fft_cmul(fft_v a, __m256 br, __m256 bi)
{
   fft_v c;
   c.r = FFT_SUB(FFT_MUL(a.r, br), FFT_MUL(a.i, bi));
   c.i = FFT_ADD(FFT_MUL(a.r, bi), FFT_MUL(a.i, br));
   return c;
}
static OPUS_INLINE fft_v fft_mul(fft_v a, const float *tw) { return fft_cmul(a, _mm256_load_ps(tw), _mm256_load_ps(tw + 8)); }

/* The butterfly of kf_bfly4 after its twiddles, outputs in place of the inputs. */
#define FFT_BFLY4(a, b, c, d) do { \
   const fft_v s5_ = fft_sub(a, c), s_ = fft_add(a, c), s3_ = fft_add(b, d), s4_ = fft_sub(b, d); \
   c = fft_sub(s_, s3_); \
   a = fft_add(s_, s3_); \
   b.r = FFT_ADD(s5_.r, s4_.i); b.i = FFT_SUB(s5_.i, s4_.r); \
   d.r = FFT_SUB(s5_.r, s4_.i); d.i = FFT_ADD(s5_.i, s4_.r); } while (0)

/* Inputs p .. p+3 in the low half and q .. q+3 in the high half, scaled. */
static OPUS_INLINE fft_v fft_in(const kiss_fft_cpx *x, int p, int q, __m256 scale)
{
   const __m256 a = _mm256_loadu_ps((const float *)&x[p]), b = _mm256_loadu_ps((const float *)&x[q]);
   const __m256 l = _mm256_permute2f128_ps(a, b, 0x20), h = _mm256_permute2f128_ps(a, b, 0x31);
   fft_v c;
   c.r = FFT_MUL(_mm256_shuffle_ps(l, h, 0x88), scale);
   c.i = FFT_MUL(_mm256_shuffle_ps(l, h, 0xDD), scale);
   return c;
}

/* 4x4 in each half */
static OPUS_INLINE void fft_transpose(__m256 *a, __m256 *b, __m256 *c, __m256 *d)
{
   const __m256 p = _mm256_unpacklo_ps(*a, *c), q = _mm256_unpackhi_ps(*a, *c), r = _mm256_unpacklo_ps(*b, *d), s = _mm256_unpackhi_ps(*b, *d);
   *a = _mm256_unpacklo_ps(p, r);
   *b = _mm256_unpackhi_ps(p, r);
   *c = _mm256_unpacklo_ps(q, s);
   *d = _mm256_unpackhi_ps(q, s);
}
/* Columns 0-3 (a) and 4-7 (b) of two blocks, one per half: to p and q */
static OPUS_INLINE void fft_st_halves(float *p, float *q, fft_v a, fft_v b)
{
   _mm256_storeu_ps(p,     _mm256_permute2f128_ps(a.r, b.r, 0x20));
   _mm256_storeu_ps(p + 8, _mm256_permute2f128_ps(a.i, b.i, 0x20));
   _mm256_storeu_ps(q,     _mm256_permute2f128_ps(a.r, b.r, 0x31));
   _mm256_storeu_ps(q + 8, _mm256_permute2f128_ps(a.i, b.i, 0x31));
}

/* kf_bfly4 with m columns, N times, on blocks of eight real and eight imaginary parts. */
static OPUS_INLINE void fft_stage4(float *z, const float *tw, int m, int N)
{
   int i, j;
   for (i = 0; i < N; i++)
   {
      const float *t = tw;
      for (j = 0; j < m; j += 8)
      {
         fft_v a = fft_ld(z), b = fft_mul(fft_ld(z + 2*m), t), c = fft_mul(fft_ld(z + 4*m), t + 16), d = fft_mul(fft_ld(z + 6*m), t + 32);
         FFT_BFLY4(a, b, c, d);
         fft_st(z, a); fft_st(z + 2*m, b); fft_st(z + 4*m, c); fft_st(z + 6*m, d);
         t += 48;
         z += 16;
      }
      z += 6*m;
   }
}

/* kf_bfly5 with m columns, once: the last stage. Leaves complex numbers. y: ya.r, ya.i, yb.r, yb.i. */
static OPUS_INLINE void fft_last5(float *z, const float *t, const float *y, int m)
{
   const __m256 yar = FFT_SET(y[0]), yai = FFT_SET(y[1]), ybr = FFT_SET(y[2]), ybi = FFT_SET(y[3]);
   int j;
   for (j = 0; j < m; j += 8)
   {
      const fft_v s0 = fft_ld(z), s1 = fft_mul(fft_ld(z + 2*m), t), s2 = fft_mul(fft_ld(z + 4*m), t + 16);
      const fft_v s3 = fft_mul(fft_ld(z + 6*m), t + 32), s4 = fft_mul(fft_ld(z + 8*m), t + 48);
      const fft_v s7 = fft_add(s1, s4), s10 = fft_sub(s1, s4), s8 = fft_add(s2, s3), s9 = fft_sub(s2, s3);
      fft_v s5, s6, s11, s12, o;
      fft_st2(z, fft_add(s0, fft_add(s7, s8)));
      s5.r = FFT_ADD(s0.r, FFT_ADD(FFT_MUL(s7.r, yar), FFT_MUL(s8.r, ybr)));
      s5.i = FFT_ADD(s0.i, FFT_ADD(FFT_MUL(s7.i, yar), FFT_MUL(s8.i, ybr)));
      /* s6.i without the C's outer minus: it is subtracted where the C adds */
      s6.r = FFT_ADD(FFT_MUL(s10.i, yai), FFT_MUL(s9.i, ybi));
      s6.i = FFT_ADD(FFT_MUL(s10.r, yai), FFT_MUL(s9.r, ybi));
      o.r = FFT_SUB(s5.r, s6.r); o.i = FFT_ADD(s5.i, s6.i); fft_st2(z + 2*m, o);
      o.r = FFT_ADD(s5.r, s6.r); o.i = FFT_SUB(s5.i, s6.i); fft_st2(z + 8*m, o);
      s11.r = FFT_ADD(s0.r, FFT_ADD(FFT_MUL(s7.r, ybr), FFT_MUL(s8.r, yar)));
      s11.i = FFT_ADD(s0.i, FFT_ADD(FFT_MUL(s7.i, ybr), FFT_MUL(s8.i, yar)));
      s12.r = FFT_SUB(FFT_MUL(s9.i, yai), FFT_MUL(s10.i, ybi));
      s12.i = FFT_SUB(FFT_MUL(s10.r, ybi), FFT_MUL(s9.r, yai));
      fft_st2(z + 4*m, fft_add(s11, s12));
      fft_st2(z + 6*m, fft_sub(s11, s12));
      t += 64;
      z += 16;
   }
}

/* Factors 4 4 | 4 5. Input n = a + 5c + 20q + 80k belongs at 64a + 16c + 4q + k. */
static void opus_fft320_avx2(const kiss_fft_cpx *fin, float scale, float *z)
{
   const __m256 sc = FFT_SET(scale);
   int n, q, j, l;
   for (n = 0; n < 20; n += 8)
   {
      const int n1 = n < 16 ? n + 4 : n;     /* the last four twice */
      fft_v x[16];
      for (q = 0; q < 4; q++)
      {
         const int p0 = n + 20*q, p1 = n1 + 20*q;
         fft_v a = fft_in(fin, p0, p1, sc), b = fft_in(fin, p0 + 80, p1 + 80, sc), c = fft_in(fin, p0 + 160, p1 + 160, sc), d = fft_in(fin, p0 + 240, p1 + 240, sc);
         FFT_BFLY4(a, b, c, d);
         x[4*q] = a; x[4*q + 1] = b; x[4*q + 2] = c; x[4*q + 3] = d;
      }
      for (j = 0; j < 4; j++)
      {
         const float *t = &fft320_tw4[6*j];
         fft_v a = x[j], b, c, d;
         b = fft_cmul(x[4 + j],  FFT_SET(t[0]), FFT_SET(t[1]));
         c = fft_cmul(x[8 + j],  FFT_SET(t[2]), FFT_SET(t[3]));
         d = fft_cmul(x[12 + j], FFT_SET(t[4]), FFT_SET(t[5]));
         FFT_BFLY4(a, b, c, d);
         x[j] = a; x[4 + j] = b; x[8 + j] = c; x[12 + j] = d;
      }
      for (j = 0; j < 16; j += 4)
      {
         fft_transpose(&x[j].r, &x[j + 1].r, &x[j + 2].r, &x[j + 3].r);
         fft_transpose(&x[j].i, &x[j + 1].i, &x[j + 2].i, &x[j + 3].i);
      }
      for (l = 0; l < 4; l++)
      {
         float *p = z + 2*(64*((n + l)%5) + 16*((n + l)/5)), *r = z + 2*(64*((n1 + l)%5) + 16*((n1 + l)/5));
         fft_st_halves(p, r, x[l], x[4 + l]);
         fft_st_halves(p + 16, r + 16, x[8 + l], x[12 + l]);
      }
   }
   fft_stage4(z, fft320_tw16, 16, 5);
   fft_last5(z, fft320_tw64, fft320_y, 64);
}

/* Factors 4 2 | 4 3 5. Input n = a + 5c + 15q + 60h + 120k belongs at 96a + 32c + 8q + 4h + k. */
static void opus_fft480_avx2(const kiss_fft_cpx *fin, float scale, float *out)
{
   const __m256 sc = FFT_SET(scale), half = FFT_SET(.5f);
   const __m256 tw = FFT_SET(0.7071067812f), epi3 = FFT_SET(FFT480_EPI3), sign = FFT_SET(-0.f);
   float *z = out;
   int n, h, i, j, l;
   for (n = 0; n < 60; n += 8)
   {
      const int n1 = n < 56 ? n + 4 : n;     /* the last four twice */
      fft_v x[8], t;
      for (h = 0; h < 2; h++)
      {
         const int p0 = n + 60*h, p1 = n1 + 60*h;
         fft_v a = fft_in(fin, p0, p1, sc), b = fft_in(fin, p0 + 120, p1 + 120, sc), c = fft_in(fin, p0 + 240, p1 + 240, sc), d = fft_in(fin, p0 + 360, p1 + 360, sc);
         FFT_BFLY4(a, b, c, d);
         x[4*h] = a; x[4*h + 1] = b; x[4*h + 2] = c; x[4*h + 3] = d;
      }
      /* kf_bfly2 */
      t = x[4];
      x[4] = fft_sub(x[0], t); x[0] = fft_add(x[0], t);
      t.r = FFT_MUL(FFT_ADD(x[5].r, x[5].i), tw);
      t.i = FFT_MUL(FFT_SUB(x[5].i, x[5].r), tw);
      x[5] = fft_sub(x[1], t); x[1] = fft_add(x[1], t);
      t.r = x[6].i;
      t.i = _mm256_xor_ps(x[6].r, sign);
      x[6] = fft_sub(x[2], t); x[2] = fft_add(x[2], t);
      t.r = FFT_MUL(FFT_SUB(x[7].i, x[7].r), tw);
      t.i = FFT_MUL(_mm256_xor_ps(FFT_ADD(x[7].i, x[7].r), sign), tw);
      x[7] = fft_sub(x[3], t); x[3] = fft_add(x[3], t);
      for (j = 0; j < 8; j += 4)
      {
         fft_transpose(&x[j].r, &x[j + 1].r, &x[j + 2].r, &x[j + 3].r);
         fft_transpose(&x[j].i, &x[j + 1].i, &x[j + 2].i, &x[j + 3].i);
      }
      for (l = 0; l < 4; l++)
      {
         const int p = n + l, q = n1 + l;
         fft_st_halves(z + 2*(96*(p%5) + 32*(p/5%3) + 8*(p/15)), z + 2*(96*(q%5) + 32*(q/5%3) + 8*(q/15)), x[l], x[4 + l]);
      }
   }
   fft_stage4(z, fft480_tw8, 8, 15);
   /* kf_bfly3, m = 32 */
   for (i = 0; i < 5; i++)
   {
      const float *w = fft480_tw32;
      for (j = 0; j < 32; j += 8)
      {
         const fft_v a = fft_ld(z), s1 = fft_mul(fft_ld(z + 64), w), s2 = fft_mul(fft_ld(z + 128), w + 16), s3 = fft_add(s1, s2);
         fft_v s0 = fft_sub(s1, s2), b, c;
         b.r = FFT_SUB(a.r, FFT_MUL(s3.r, half));
         b.i = FFT_SUB(a.i, FFT_MUL(s3.i, half));
         s0.r = FFT_MUL(s0.r, epi3);
         s0.i = FFT_MUL(s0.i, epi3);
         fft_st(z, fft_add(a, s3));
         c.r = FFT_ADD(b.r, s0.i); c.i = FFT_SUB(b.i, s0.r); fft_st(z + 128, c);
         c.r = FFT_SUB(b.r, s0.i); c.i = FFT_ADD(b.i, s0.r); fft_st(z + 64, c);
         w += 32;
         z += 16;
      }
      z += 128;
   }
   fft_last5(out, fft480_tw96, fft480_y, 96);
}

#endif
