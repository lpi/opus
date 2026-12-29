/* Copyright (c) 2023 Amazon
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

/* AVX2 for osce_features.c, with exactly the C's output. After dnn/arm/osce_features_neon.h.
 *
 * Both spectra need the magnitude of bins 0 .. 160 of a real 320 point signal. These are the C's FFT, filterbank and logs without the
 * work whose result is known or not used: sums and products with an imaginary part of 0, and bins above 167. That can only change the
 * sign of a zero, which the magnitude does not see.
 */
#ifndef OSCE_FEATURES_AVX2_H
#define OSCE_FEATURES_AVX2_H

#include <math.h>
#include "osce_math_avx2.h"
#include "x86/kiss_fft_avx2.h"
#include "osce_features_avx2_tables.h"

static OPUS_INLINE __m256 osce_join_ps(__m128 a, __m128 b) { return _mm256_insertf128_ps(_mm256_castps128_ps256(a), b, 1); }

/* 320 * |a|, or 1 / (320 * |a| + 1e-9) if inv */
static OPUS_INLINE __m256 osce_mag_ps(fft_v a, int inv)
{
   const __m256 p = FFT_ADD(FFT_MUL(a.r, a.r), FFT_MUL(a.i, a.i));
   const __m256d n = _mm256_set1_pd(320);
   const __m256 m = osce_join_ps(_mm256_cvtpd_ps(_mm256_mul_pd(n, _mm256_sqrt_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(p))))),
                                 _mm256_cvtpd_ps(_mm256_mul_pd(n, _mm256_sqrt_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(p, 1))))));
   return inv ? _mm256_div_ps(FFT_SET(1.f), FFT_ADD(m, FFT_SET(1e-9f))) : m;
}

/* The last stage (see fft_last5) for bins 0 .. 167, and their magnitudes */
static OPUS_INLINE void osce_fft320_mag(float *mag, const float *z, int inv)
{
   const __m256 yar = FFT_SET(fft320_y[0]), yai = FFT_SET(fft320_y[1]), ybr = FFT_SET(fft320_y[2]), ybi = FFT_SET(fft320_y[3]);
   const float *t = fft320_tw64;
   int j;
   for (j = 0; j < 64; j += 8)
   {
      const fft_v s0 = fft_ld(z), s1 = fft_mul(fft_ld(z + 128), t), s2 = fft_mul(fft_ld(z + 256), t + 16);
      const fft_v s3 = fft_mul(fft_ld(z + 384), t + 32), s4 = fft_mul(fft_ld(z + 512), t + 48);
      const fft_v s7 = fft_add(s1, s4), s10 = fft_sub(s1, s4), s8 = fft_add(s2, s3), s9 = fft_sub(s2, s3);
      fft_v s5, s11, s12;
      _mm256_storeu_ps(mag + j, osce_mag_ps(fft_add(s0, fft_add(s7, s8)), inv));
      s5.r = FFT_ADD(s0.r, FFT_ADD(FFT_MUL(s7.r, yar), FFT_MUL(s8.r, ybr)));
      s5.i = FFT_ADD(s0.i, FFT_ADD(FFT_MUL(s7.i, yar), FFT_MUL(s8.i, ybr)));
      s5.r = FFT_SUB(s5.r, FFT_ADD(FFT_MUL(s10.i, yai), FFT_MUL(s9.i, ybi)));
      s5.i = FFT_ADD(s5.i, FFT_ADD(FFT_MUL(s10.r, yai), FFT_MUL(s9.r, ybi)));
      _mm256_storeu_ps(mag + 64 + j, osce_mag_ps(s5, inv));
      if (j < 40)
      {
         s11.r = FFT_ADD(s0.r, FFT_ADD(FFT_MUL(s7.r, ybr), FFT_MUL(s8.r, yar)));
         s11.i = FFT_ADD(s0.i, FFT_ADD(FFT_MUL(s7.i, ybr), FFT_MUL(s8.i, yar)));
         s12.r = FFT_SUB(FFT_MUL(s9.i, yai), FFT_MUL(s10.i, ybi));
         s12.i = FFT_SUB(FFT_MUL(s10.r, ybi), FFT_MUL(s9.r, yai));
         _mm256_storeu_ps(mag + 128 + j, osce_mag_ps(fft_add(s11, s12), inv));
      }
      t += 64;
      z += 16;
   }
   for (j = 168; j < OSCE_MAG_SIZE; j += 8) _mm256_storeu_ps(mag + j, _mm256_setzero_ps());
}

/* 320 * |X| of the windowed signal w * x. The first two stages as in opus_fft320_avx2, for real inputs. */
static void osce_mag_spec_avx2(float *mag, const float *x, const float *w)
{
   const __m256 sc = FFT_SET(kfft.scale), h = FFT_SET(0.707106769f), e = FFT_SET(6.12323426e-17f), sign = FFT_SET(-0.f);
   float z[640];
   int n, q, j, l;
   for (n = 0; n < 20; n += 8)
   {
      const int n1 = n < 16 ? n + 4 : n;     /* the last four twice */
      fft_v X[16];
      __m256 A0[4], A2[4];
      fft_v A1[4], A3[4];
      for (q = 0; q < 4; q++)
      {
#define IN2(p, o) osce_join_ps(_mm_loadu_ps(p + n + 20*q + o), _mm_loadu_ps(p + n1 + 20*q + o))
#define IN(o) FFT_MUL(FFT_MUL(IN2(w, o), IN2(x, o)), sc)
         const __m256 a = IN(0), b = IN(80), c = IN(160), d = IN(240);
#undef IN
#undef IN2
         const __m256 s = FFT_ADD(a, c), s3 = FFT_ADD(b, d), s4 = FFT_SUB(b, d);
         A0[q] = FFT_ADD(s, s3);
         A2[q] = FFT_SUB(s, s3);
         A1[q].r = A3[q].r = FFT_SUB(a, c);
         A1[q].i = _mm256_xor_ps(s4, sign);
         A3[q].i = s4;
      }
      {
         /* column 0: twiddles 1 */
         const __m256 s5 = FFT_SUB(A0[0], A0[2]), s = FFT_ADD(A0[0], A0[2]), s3 = FFT_ADD(A0[1], A0[3]), s4 = FFT_SUB(A0[1], A0[3]);
         X[0].r = FFT_ADD(s, s3); X[8].r = FFT_SUB(s, s3); X[4].r = X[12].r = s5;
         X[0].i = X[8].i = _mm256_setzero_ps(); X[4].i = _mm256_xor_ps(s4, sign); X[12].i = s4;
      }
      {
         /* column 2: b * (h, -h), c * (e, -1), d * (-h, -h) */
         const __m256 b = FFT_MUL(A2[1], h), d = FFT_MUL(A2[3], h), u = FFT_SUB(b, d), v = FFT_ADD(b, d);
         const __m256 c = FFT_MUL(A2[2], e), s = FFT_ADD(A2[0], c), s5 = FFT_SUB(A2[0], c), i = A2[2];
         X[2].r = FFT_ADD(s, u); X[2].i = _mm256_xor_ps(FFT_ADD(i, v), sign);
         X[10].r = FFT_SUB(s, u); X[10].i = FFT_SUB(v, i);
         X[6].r = FFT_SUB(s5, u); X[6].i = FFT_SUB(i, v);
         X[14].r = FFT_ADD(s5, u); X[14].i = FFT_ADD(i, v);
      }
#define COL(A, j) do { \
         const float *t = &fft320_tw4[6*(j)]; \
         fft_v a = A[0], b, c, d; \
         b = fft_cmul(A[1], FFT_SET(t[0]), FFT_SET(t[1])); \
         c = fft_cmul(A[2], FFT_SET(t[2]), FFT_SET(t[3])); \
         d = fft_cmul(A[3], FFT_SET(t[4]), FFT_SET(t[5])); \
         FFT_BFLY4(a, b, c, d); \
         X[j] = a; X[4 + (j)] = b; X[8 + (j)] = c; X[12 + (j)] = d; } while (0)
      COL(A1, 1); COL(A3, 3);
#undef COL
      for (j = 0; j < 16; j += 4)
      {
         fft_transpose(&X[j].r, &X[j + 1].r, &X[j + 2].r, &X[j + 3].r);
         fft_transpose(&X[j].i, &X[j + 1].i, &X[j + 2].i, &X[j + 3].i);
      }
      for (l = 0; l < 4; l++)
      {
         float *p = z + 2*(64*((n + l)%5) + 16*((n + l)/5)), *r = z + 2*(64*((n1 + l)%5) + 16*((n1 + l)/5));
         fft_st_halves(p, r, X[l], X[4 + l]);
         fft_st_halves(p + 16, r + 16, X[8 + l], X[12 + l]);
      }
   }
   fft_stage4(z, fft320_tw16, 16, 5);
   osce_fft320_mag(mag, z, 0);
}

/* 1 / (320 * |A| + 1e-9) for the filter a[0 .. 16], the other 303 inputs being 0. The first two stages copy each input to its 16
 * columns, so the FFT starts at the third, with real inputs a[n], a[n+5], a[n+10], a[n+15]. */
static void osce_inv_mag_lpc_avx2(float *mag, const float *a)
{
   float z[640], x[20] = {0};
   int n, j;
   for (n = 0; n < 17; n++) x[n] = a[n]*kfft.scale;
   for (n = 0; n < 5; n++)
   {
      const __m256 x0 = FFT_SET(x[n]), x1 = FFT_SET(x[n + 5]), x2 = FFT_SET(x[n + 10]), x3 = FFT_SET(x[n + 15]);
      for (j = 0; j < 16; j += 8)
      {
         const float *t = fft320_tw16 + 6*j;
         float *o = z + 128*n + 2*j;
         fft_v A, b, c, d;
         A.r = x0; A.i = _mm256_setzero_ps();
         b.r = FFT_MUL(x1, _mm256_load_ps(t));      b.i = FFT_MUL(x1, _mm256_load_ps(t + 8));
         c.r = FFT_MUL(x2, _mm256_load_ps(t + 16)); c.i = FFT_MUL(x2, _mm256_load_ps(t + 24));
         d.r = FFT_MUL(x3, _mm256_load_ps(t + 32)); d.i = FFT_MUL(x3, _mm256_load_ps(t + 40));
         FFT_BFLY4(A, b, c, d);
         fft_st(o, A); fft_st(o + 32, b); fft_st(o + 64, c); fft_st(o + 96, d);
      }
   }
   osce_fft320_mag(mag, z, 1);
}

/* spec = k * log(spec + 1e-9f). Rounds n up to a multiple of 8. */
static void osce_log_spec_avx2(float *spec, int n, float k)
{
   int i;
   for (i = 0; i < n; i += 8) _mm256_storeu_ps(spec + i, osce_log_ps(FFT_ADD(_mm256_loadu_ps(spec + i), FFT_SET(1e-9f)), k));
}

/* apply_filterbank() for eight bands: n (a multiple of 4) bins from bin st[l] for band l, each band's sum in the order of its bins */
static OPUS_INLINE __m256 osce_bands8_avx2(const float *x, const unsigned char *st, const float *w, int n)
{
   __m256 s = _mm256_setzero_ps();
   int i;
   for (i = 0; i < n; i += 4)
   {
#define ROW(l) osce_join_ps(_mm_loadu_ps(x + st[l] + i), _mm_loadu_ps(x + st[l + 4] + i))
      __m256 a = ROW(0), b = ROW(1), c = ROW(2), d = ROW(3);
#undef ROW
      fft_transpose(&a, &b, &c, &d);
      s = FFT_ADD(s, FFT_MUL(_mm256_load_ps(w), a));
      s = FFT_ADD(s, FFT_MUL(_mm256_load_ps(w + 8), b));
      s = FFT_ADD(s, FFT_MUL(_mm256_load_ps(w + 16), c));
      s = FFT_ADD(s, FFT_MUL(_mm256_load_ps(w + 24), d));
      w += 32;
   }
   return s;
}
static void osce_clean_bands_avx2(float *spec, const float *x)
{
   int b;
   for (b = 0; b < 64; b += 8) _mm256_storeu_ps(spec + b, osce_bands8_avx2(x, osce_clean_start + b, osce_clean_w + 8*b, 8));
}
/* 18 bands; spec[18 .. 22] is overwritten too */
static void osce_noisy_bands_avx2(float *spec, const float *x)
{
   const float *w = osce_noisy_w;
   _mm256_storeu_ps(spec, osce_bands8_avx2(x, osce_noisy_start, w, osce_noisy_rows[0])); w += 8*osce_noisy_rows[0];
   _mm256_storeu_ps(spec + 8, osce_bands8_avx2(x, osce_noisy_start + 8, w, osce_noisy_rows[1])); w += 8*osce_noisy_rows[1];
   _mm256_storeu_ps(spec + 15, osce_bands8_avx2(x, osce_noisy_start + 16, w, osce_noisy_rows[2]));
}

/* calculate_acorr() for two subframes. x reaches back to x[-lag - 2], and lag >= 7. Lanes 0-4 are the lags -2 .. 2; lane 7 of the energy
 * is that of x. All sums run in the order of n. */
static void osce_acorr2_avx2(float *ca, const float *xa, int la, float *cb, const float *xb, int lb)
{
   const float *ya = xa - la - 2, *yb = xb - lb - 2;
   __m256 aa = _mm256_setzero_ps(), ab = aa, ba = aa, bb = aa;
   int n;
   celt_assert(la >= 5 && lb >= 5);
   for (n = 0; n < 80; n++)
   {
      const __m256 p = _mm256_broadcast_ss(xa + n), q = _mm256_broadcast_ss(xb + n);
      const __m256 u = _mm256_blend_ps(_mm256_loadu_ps(ya + n), p, 0x80), v = _mm256_blend_ps(_mm256_loadu_ps(yb + n), q, 0x80);
      aa = FFT_ADD(aa, FFT_MUL(u, u));
      ab = FFT_ADD(ab, FFT_MUL(u, p));
      ba = FFT_ADD(ba, FFT_MUL(v, v));
      bb = FFT_ADD(bb, FFT_MUL(v, q));
   }
#define QUOT(c, yy, xy) do { \
      float t_[8]; \
      const __m256 d_ = FFT_ADD(FFT_MUL(yy, _mm256_permutevar8x32_ps(yy, _mm256_set1_epi32(7))), FFT_SET(1e-9f)); \
      _mm256_storeu_ps(t_, osce_join_ps( \
         _mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(xy)), _mm256_sqrt_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(d_))))), \
         _mm_cvtsd_ss(_mm_setzero_ps(), _mm_div_sd(_mm_cvtps_pd(_mm256_extractf128_ps(xy, 1)), _mm_sqrt_pd(_mm_cvtps_pd(_mm256_extractf128_ps(d_, 1))))))); \
      for (n = 0; n < 5; n++) (c)[n] = t_[n]; } while (0)
   QUOT(ca, aa, ab);
   QUOT(cb, ba, bb);
#undef QUOT
}

#endif
