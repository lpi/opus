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

/* AArch64 NEON for osce_features.c, with exactly the C's output.
 *
 * Both spectra need the magnitude of bins 0 .. 160 of a real 320 point signal. These are the C's FFT, filterbank and logs
 * without the work whose result is known or not used: sums and products with an imaginary part of 0, and bins above 163. That
 * can only change the sign of a zero, which the magnitude does not see. See celt/arm/kiss_fft_neon.h for the rounding.
 */
#ifndef OSCE_FEATURES_NEON_H
#define OSCE_FEATURES_NEON_H

#include <math.h>
#include "osce_math_neon.h"
#include "arm/kiss_fft_neon.h"
#include "osce_features_tables.h"

/* Bins read past 160 have weight 0. */
#define OSCE_MAG_SIZE 172

/* 320 * |a|, or 1 / (320 * |a| + 1e-9) if inv. */
static OPUS_INLINE float32x4_t osce_mag_ps(fft_v a, int inv)
{
   const float32x4_t p = FFT_MLA(vmulq_f32(a.i, a.i), a.r, a.r);
   const float64x2_t n = vdupq_n_f64(320);
   const float32x4_t m = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(n, vsqrtq_f64(vcvt_f64_f32(vget_low_f32(p))))), vmulq_f64(n, vsqrtq_f64(vcvt_high_f64_f32(p))));
   return inv ? vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(m, vdupq_n_f32(1e-9f))) : m;
}

/* The last stage for bins 0 .. 163, and their magnitudes. The square roots run while the other units do the next butterflies. */
static OPUS_INLINE void osce_fft320_mag(float *mag, const float *z, int inv)
{
   const float32x4_t y = vld1q_f32(fft320_y);
   const float *t = fft320_tw64;
   int j;
   for (j = 0; j < 64; j += 4)
   {
      const fft_v s0 = fft_ld(z), s1 = fft_mul(fft_ld(z + 128), t), s2 = fft_mul(fft_ld(z + 256), t + 8);
      const fft_v s3 = fft_mul(fft_ld(z + 384), t + 16), s4 = fft_mul(fft_ld(z + 512), t + 24);
      const fft_v s7 = fft_add(s1, s4), s10 = fft_sub(s1, s4), s8 = fft_add(s2, s3), s9 = fft_sub(s2, s3);
      fft_v s5, s11, s12;
      vst1q_f32(mag + j, osce_mag_ps(fft_add(s0, fft_add(s7, s8)), inv));
      s5.r = vaddq_f32(s0.r, FFT_MLA_L(vmulq_laneq_f32(s8.r, y, 2), s7.r, y, 0));
      s5.i = vaddq_f32(s0.i, FFT_MLA_L(vmulq_laneq_f32(s8.i, y, 2), s7.i, y, 0));
      s5.r = vsubq_f32(s5.r, FFT_MLA_L(vmulq_laneq_f32(s9.i, y, 3), s10.i, y, 1));
      s5.i = vaddq_f32(s5.i, FFT_MLA_L(vmulq_laneq_f32(s9.r, y, 3), s10.r, y, 1));
      vst1q_f32(mag + 64 + j, osce_mag_ps(s5, inv));
      if (j < 36)
      {
         s11.r = vaddq_f32(s0.r, FFT_MLA_L(vmulq_laneq_f32(s8.r, y, 0), s7.r, y, 2));
         s11.i = vaddq_f32(s0.i, FFT_MLA_L(vmulq_laneq_f32(s8.i, y, 0), s7.i, y, 2));
         s12.r = FFT_MLA_L(vnegq_f32(vmulq_laneq_f32(s10.i, y, 3)), s9.i, y, 1);
         s12.i = FFT_MLA_L(vnegq_f32(vmulq_laneq_f32(s9.r, y, 1)), s10.r, y, 3);
         vst1q_f32(mag + 128 + j, osce_mag_ps(fft_add(s11, s12), inv));
      }
      t += 32;
      z += 8;
   }
   for (j = 164; j < OSCE_MAG_SIZE; j += 4) vst1q_f32(mag + j, vdupq_n_f32(0));
}

/* 320 * |X| of the windowed signal w * x. */
static void osce_mag_spec_neon(float *mag, const float *x, const float *w)
{
   const float32x4_t sc = vdupq_n_f32(kfft.scale), h = vdupq_n_f32(0.707106769f), e = vdupq_n_f32(6.12323426e-17f);
   float z[640];
   int n, q, j, l;
   for (n = 0; n < 20; n += 4)
   {
      fft_v X[16];
      float32x4_t A0[4], A2[4];
      fft_v A1[4];
      for (q = 0; q < 4; q++)
      {
#define IN(o) fft_rmul(fft_rmul(vld1q_f32(w + n + 20*q + o), vld1q_f32(x + n + 20*q + o)), sc)
         const float32x4_t a = IN(0), b = IN(80), c = IN(160), d = IN(240);
#undef IN
         const float32x4_t s = vaddq_f32(a, c), s3 = vaddq_f32(b, d), s4 = vsubq_f32(b, d);
         A0[q] = vaddq_f32(s, s3);
         A2[q] = vsubq_f32(s, s3);
         A1[q].r = vsubq_f32(a, c);
         A1[q].i = vnegq_f32(s4);
      }
      {
         /* column 0: twiddles 1 */
         const float32x4_t s5 = vsubq_f32(A0[0], A0[2]), s = vaddq_f32(A0[0], A0[2]), s3 = vaddq_f32(A0[1], A0[3]), s4 = vsubq_f32(A0[1], A0[3]);
         X[0].r = vaddq_f32(s, s3); X[8].r = vsubq_f32(s, s3); X[4].r = X[12].r = s5;
         X[0].i = X[8].i = vdupq_n_f32(0); X[4].i = vnegq_f32(s4); X[12].i = s4;
      }
      {
         /* column 2: b * (h, -h), c * (e, -1), d * (-h, -h) */
         const float32x4_t b = fft_rmul(A2[1], h), d = fft_rmul(A2[3], h), u = vsubq_f32(b, d), v = vaddq_f32(b, d);
         const float32x4_t c = fft_rmul(A2[2], e), s = vaddq_f32(A2[0], c), s5 = vsubq_f32(A2[0], c), i = A2[2];
         X[2].r = vaddq_f32(s, u); X[2].i = vnegq_f32(vaddq_f32(i, v));
         X[10].r = vsubq_f32(s, u); X[10].i = vsubq_f32(v, i);
         X[6].r = vsubq_f32(s5, u); X[6].i = vsubq_f32(i, v);
         X[14].r = vaddq_f32(s5, u); X[14].i = vaddq_f32(i, v);
      }
      {
         fft_v a = A1[0], b, c, d;
         FFT_MUL_L(b, A1[1], vld1q_f32(fft320_tw4), vld1q_f32(fft320_tw4 + 4), 1);
         FFT_MUL_L(c, A1[2], vld1q_f32(fft320_tw4 + 8), vld1q_f32(fft320_tw4 + 12), 1);
         FFT_MUL_L(d, A1[3], vld1q_f32(fft320_tw4 + 16), vld1q_f32(fft320_tw4 + 20), 1);
         FFT_BFLY4(a, b, c, d);
         X[1] = a; X[5] = b; X[9] = c; X[13] = d;
         /* Column 3 is column 1 mirrored, to the last bit but the sign of zeros, which the magnitudes do not see: its inputs are the conjugates and its
          * twiddles -i, -1 and i times the conjugates, so each product and each sum has the same operands up to their signs. */
         X[15].r = a.r; X[15].i = vnegq_f32(a.i);
         X[11].r = b.r; X[11].i = vnegq_f32(b.i);
         X[7].r = c.r; X[7].i = vnegq_f32(c.i);
         X[3].r = d.r; X[3].i = vnegq_f32(d.i);
      }
      for (j = 0; j < 16; j += 4)
      {
         fft_transpose(&X[j].r, &X[j + 1].r, &X[j + 2].r, &X[j + 3].r);
         fft_transpose(&X[j].i, &X[j + 1].i, &X[j + 2].i, &X[j + 3].i);
         for (l = 0; l < 4; l++) fft_st(z + 2*(64*((n + l)%5) + 16*((n + l)/5) + j), X[j + l]);
      }
   }
   fft_stage4(z, fft320_tw16, 16, 5);
   osce_fft320_mag(mag, z, 0);
}

/* 1 / (320 * |A| + 1e-9) for the filter a[0 .. 16], the other 303 inputs being 0. The first two stages copy each input to its 16
 * columns, so the FFT starts at the third, with real inputs a[n], a[n+5], a[n+10], a[n+15]. */
static void osce_inv_mag_lpc_neon(float *mag, const float *a)
{
   float z[640], *o = z, x[20] = {0};
   int n, j;
   for (n = 0; n < 17; n++) x[n] = a[n]*kfft.scale;
   for (n = 0; n < 5; n++)
   {
      const float *t = fft320_tw16;
      const float32x4_t x0 = vdupq_n_f32(x[n]), x1 = vdupq_n_f32(x[n + 5]), x2 = vdupq_n_f32(x[n + 10]), x3 = vdupq_n_f32(x[n + 15]);
      for (j = 0; j < 16; j += 4)
      {
         /* imaginary parts negated: the twiddles are, and the butterfly with them */
         fft_v b, c, d, s, s5, s3, s4, y;
         b.r = fft_rmul(x1, vld1q_f32(t)); b.i = fft_rmul(x1, vld1q_f32(t + 4));
         c.r = fft_rmul(x2, vld1q_f32(t + 8)); c.i = fft_rmul(x2, vld1q_f32(t + 12));
         s.r = vaddq_f32(x0, c.r); s5.r = vsubq_f32(x0, c.r);
         if (n < 2)
         {
            d.r = fft_rmul(x3, vld1q_f32(t + 16)); d.i = fft_rmul(x3, vld1q_f32(t + 20));
            s3 = fft_add(b, d); s4 = fft_sub(b, d);
         } else s3 = s4 = b;
         y.r = vaddq_f32(s.r, s3.r); y.i = vnegq_f32(vaddq_f32(c.i, s3.i)); fft_st(o, y);
         y.r = vsubq_f32(s5.r, s4.i); y.i = vsubq_f32(c.i, s4.r); fft_st(o + 32, y);
         y.r = vsubq_f32(s.r, s3.r); y.i = vsubq_f32(s3.i, c.i); fft_st(o + 64, y);
         y.r = vaddq_f32(s5.r, s4.i); y.i = vaddq_f32(c.i, s4.r); fft_st(o + 96, y);
         t += 24;
         o += 8;
      }
      o += 96;
   }
   osce_fft320_mag(mag, z, 1);
}

#if defined(__clang__)
/* spec = k * log(spec + 1e-9f). Rounds n up to a multiple of 4. */
static void osce_log_spec_neon(float *spec, int n, float k)
{
   const float32x4_t e = vdupq_n_f32(1e-9f);
   int i;
   for (i = 0; i < n - 4; i += 8)
   {
      float32x4_t x = vaddq_f32(vld1q_f32(spec + i), e), y = vaddq_f32(vld1q_f32(spec + i + 4), e);
      osce_log8_ps(&x, &y, k);
      vst1q_f32(spec + i, x);
      vst1q_f32(spec + i + 4, y);
   }
   for (; i < n; i += 4) vst1q_f32(spec + i, osce_log_ps(vaddq_f32(vld1q_f32(spec + i), e), k));
}

#else
/* apply_filterbank. gcc fuses all of its multiply-adds. Clang vectorises some of the loops, and there it rounds the products
 * first, so its builds keep the C. */
#define OSCE_BANDS_NEON

/* Four bands: n (a multiple of 4) bins from bin st[l] for band l, each band's sum in the order of its bins. */
static OPUS_INLINE float32x4_t osce_bands4_neon(const float *x, const unsigned char *st, const float *w, int n)
{
   float32x4_t s = vdupq_n_f32(0);
   int i;
   for (i = 0; i < n; i += 4)
   {
      float32x4_t a = vld1q_f32(x + st[0] + i), b = vld1q_f32(x + st[1] + i), c = vld1q_f32(x + st[2] + i), d = vld1q_f32(x + st[3] + i);
      fft_transpose(&a, &b, &c, &d);
      s = FFT_MLA(s, vld1q_f32(w + 4*i), a);
      s = FFT_MLA(s, vld1q_f32(w + 4*i + 4), b);
      s = FFT_MLA(s, vld1q_f32(w + 4*i + 8), c);
      s = FFT_MLA(s, vld1q_f32(w + 4*i + 12), d);
   }
   return s;
}

/* v = k*log(v + 1e-9f), as osce_log_spec_neon, with k = ka for the first na values and 1 for the rest; na and n are multiples of 4, n <= OSCE_LOGS_MAX. One value takes about 75
 * cycles from start to end, more than a core looks ahead over a loop of this size. So first all reductions, then all sums: osce_log_pd in two halves. */
#define OSCE_LOGS_MAX 172
static OPUS_INLINE uint32x4_t osce_logs_sums(float *r, const double *s, const double *e, int n, double k)
{
   static const double c[5] = {0.66666666667375452, 0.39999998796848674, 0.2857175463573276, 0.22191394493175057, 0.19362776836747533};
   const float64x2_t lo = vdupq_n_f64(k*(1 - OSCE_MATH_RANGE)), hi = vdupq_n_f64(k*(1 + OSCE_MATH_RANGE));
   uint32x4_t ok = vdupq_n_u32(~0u);
   int i, j;
   for (i = 0; i < n; i += 4)
   {
      float64x2_t v[2];
      float32x4_t a, b;
      for (j = 0; j < 2; j++)
      {
         const float64x2_t x = vld1q_f64(s + i + 2*j), z = vmulq_f64(x, x);
         float64x2_t p = vfmaq_f64(vdupq_n_f64(c[3]), z, vdupq_n_f64(c[4]));
         p = vfmaq_f64(vdupq_n_f64(c[2]), p, z);
         p = vfmaq_f64(vdupq_n_f64(c[1]), p, z);
         p = vfmaq_f64(vdupq_n_f64(c[0]), p, z);
         p = vfmaq_f64(vaddq_f64(x, x), p, vmulq_f64(x, z));
         v[j] = vfmaq_f64(p, vld1q_f64(e + i + 2*j), vdupq_n_f64(0.69314718055994529));
      }
      a = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(v[0], lo)), vmulq_f64(v[1], lo));
      b = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(v[0], hi)), vmulq_f64(v[1], hi));
      ok = vandq_u32(ok, vceqq_f32(a, b));
      vst1q_f32(r + i, a);
   }
   return ok;
}

static void osce_logs(float *v, int na, float ka, int n)
{
   const float32x4_t eps = vdupq_n_f32(1e-9f);
   const float64x2_t one = vdupq_n_f64(1);
   double s[OSCE_LOGS_MAX], e[OSCE_LOGS_MAX];
   float r[OSCE_LOGS_MAX];
   uint32x4_t ok = vdupq_n_u32(~0u);
   int i, j;
   celt_assert(n <= OSCE_LOGS_MAX);
   for (i = 0; i < n; i += 4)
   {
      const float32x4_t x = vaddq_f32(vld1q_f32(v + i), eps);
      float64x2_t d[2];
      d[0] = vcvt_f64_f32(vget_low_f32(x));
      d[1] = vcvt_high_f64_f32(x);
      ok = vandq_u32(ok, OSCE_LOG_OK(x));
      for (j = 0; j < 2; j++)
      {
         const int64x2_t u = vreinterpretq_s64_f64(d[j]), k = vshrq_n_s64(vsubq_s64(u, vdupq_n_s64(0x3fe6a09e667f3bcdLL)), 52);
         const float64x2_t m = vreinterpretq_f64_s64(vsubq_s64(u, vshlq_n_s64(k, 52)));
         vst1q_f64(s + i + 2*j, vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one)));
         vst1q_f64(e + i + 2*j, vcvtq_f64_s64(k));
      }
   }
   ok = vandq_u32(ok, vandq_u32(osce_logs_sums(r, s, e, na, ka), osce_logs_sums(r + na, s + na, e + na, n - na, 1)));
   if (vminvq_u32(ok) != 0) OPUS_COPY(v, r, n);
   else for (i = 0; i < n; i += 4) vst1q_f32(v + i, osce_log_ps(vaddq_f32(vld1q_f32(v + i), eps), i < na ? ka : 1));
}

static void osce_clean_bands_neon(float *spec, const float *x)
{
   const float *w = osce_clean_w;
   int b;
   for (b = 0; b < 60; b += 4)
   {
      const unsigned char *st = osce_clean_start + b;
      const float32x4_t s = osce_bands4_neon(x, st, w, 4);
      vst1q_f32(spec + b, FFT_MLA(s, vld1q_f32(w + 16), vld1q_lane_f32(x + st[2] + 4, vdupq_n_f32(0), 2)));
      w += 20;
   }
   vst1q_f32(spec + 60, osce_bands4_neon(x, osce_clean_start + 60, w, 8));
}

static void osce_noisy_bands_neon(float *spec, const float *x)
{
   float t[4];
   vst1q_f32(spec, osce_bands4_neon(x, osce_noisy_start, osce_noisy_w, 8));
   vst1q_f32(spec + 4, osce_bands4_neon(x, osce_noisy_start + 4, osce_noisy_w + 32, 8));
   vst1q_f32(spec + 8, osce_bands4_neon(x, osce_noisy_start + 8, osce_noisy_w + 64, 16));
   vst1q_f32(spec + 12, osce_bands4_neon(x, osce_noisy_start + 12, osce_noisy_w + 128, 32));
   spec[17] = spec[15];
   vst1q_f32(t, osce_bands4_neon(x, osce_noisy_start + 16, osce_noisy_w + 256, 48));
   spec[15] = t[0];
   spec[16] = t[1];
}
#endif

/* calculate_acorr for two subframes. x reaches back to x[-lag - 2]. All sums run in the order of n; the energy of x is the same for
 * the five lags. */
static void osce_acorr2_neon(float *ca, const float *xa, int la, float *cb, const float *xb, int lb)
{
   const float *ya = xa - la - 2, *yb = xb - lb - 2;
   float32x4_t aa = vdupq_n_f32(0), ab = aa, ba = aa, bb = aa;   /* energy and correlation, lags -2 .. 1 */
   float32x4_t e = aa, c = aa;   /* energy of y at lag 2 and of x, for both subframes; correlation at lag 2 in lanes 0 and 2 */
   float ea, eb, aa2, ab2, ba2, bb2;
   int n;
   for (n = 0; n < 80; n += 4)
   {
      const float32x4_t p = vld1q_f32(xa + n), q = vld1q_f32(xb + n);
      float32x4_t t0 = vld1q_f32(ya + n + 4), t1 = p, t2 = vld1q_f32(yb + n + 4), t3 = q;
      fft_transpose(&t0, &t1, &t2, &t3);
#define STEP(l) do { \
         const float32x4_t u = vld1q_f32(ya + n + l), v = vld1q_f32(yb + n + l); \
         aa = FFT_MLA(aa, u, u); \
         ab = FFT_MLA_L(ab, u, p, l); \
         ba = FFT_MLA(ba, v, v); \
         bb = FFT_MLA_L(bb, v, q, l); \
         e = FFT_MLA(e, t##l, t##l); \
         c = FFT_MLA(c, t##l, vrev64q_f32(t##l)); } while (0)
      STEP(0); STEP(1); STEP(2); STEP(3);
#undef STEP
   }
   aa2 = vgetq_lane_f32(e, 0); ea = vgetq_lane_f32(e, 1); ba2 = vgetq_lane_f32(e, 2); eb = vgetq_lane_f32(e, 3);
   ab2 = vgetq_lane_f32(c, 0); bb2 = vgetq_lane_f32(c, 2);
#define QUOT(c, yy, xy, yy2, xy2, xx) do { \
      const float32x4_t d_ = FFT_MLA(vdupq_n_f32(1e-9f), yy, vdupq_n_f32(xx)); \
      vst1q_f32(c, vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(vcvt_f64_f32(vget_low_f32(xy)), vsqrtq_f64(vcvt_f64_f32(vget_low_f32(d_))))), \
         vdivq_f64(vcvt_high_f64_f32(xy), vsqrtq_f64(vcvt_high_f64_f32(d_))))); \
      (c)[4] = xy2/sqrt(xx*yy2 + 1e-9f); } while (0)
   QUOT(ca, aa, ab, aa2, ab2, ea);
   QUOT(cb, ba, bb, ba2, bb2, eb);
#undef QUOT
}

#endif
