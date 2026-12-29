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

/* AArch64 NEON FFTs of 320 and 480 points that round exactly as kiss_fft.c.
 *
 * Every output goes through the C's own additions and multiply-adds in the C's order; only which butterflies run side by
 * side differs. The first two stages take four neighbouring inputs per vector, so the bit reversal needs no index table and
 * no gather; the later stages work on blocks of four real and four imaginary parts and read their twiddles in sequence.
 * Where the C has a*b - c*d or a*b + c*d in one expression, the compilers fuse a*b and round c*d; across statements
 * (the radix 2 and radix 3 constants) they round twice. For kiss_fft.c and dnn/arm/osce_features_neon.h.
 */
#ifndef KISS_FFT_NEON_H
#define KISS_FFT_NEON_H

#if defined(FIXED_POINT) || !defined(__aarch64__)
#error "kiss_fft_neon.h is for the AArch64 float build"
#endif

#include <arm_neon.h>
#include "kiss_fft_neon_tables.h"

/* a + b * c, a - b * c: fused as the C is. Unoptimised gcc builds do not fuse (see pitch_neon_exact.h). */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define FFT_MLA(a, b, c) vfmaq_f32(a, b, c)
#define FFT_MLS(a, b, c) vfmsq_f32(a, b, c)
#define FFT_MLA_L(a, b, c, l) vfmaq_laneq_f32(a, b, c, l)
#define FFT_MLS_L(a, b, c, l) vfmsq_laneq_f32(a, b, c, l)
#else
#define FFT_MLA(a, b, c) vaddq_f32(a, vmulq_f32(b, c))
#define FFT_MLS(a, b, c) vsubq_f32(a, vmulq_f32(b, c))
#define FFT_MLA_L(a, b, c, l) vaddq_f32(a, vmulq_laneq_f32(b, c, l))
#define FFT_MLS_L(a, b, c, l) vsubq_f32(a, vmulq_laneq_f32(b, c, l))
#endif

/* a * b, rounded, where the C rounds it before adding. gcc fuses vmulq + vaddq like any other a*b + c; the empty asm keeps it from
 * seeing the product. Clang does not fuse across statements. */
static OPUS_INLINE float32x4_t fft_rmul(float32x4_t a, float32x4_t b)
{
   float32x4_t p = vmulq_f32(a, b);
#if defined(__GNUC__) && !defined(__clang__)
   __asm__("" : "+w" (p));
#endif
   return p;
}

typedef struct { float32x4_t r, i; } fft_v;

static OPUS_INLINE fft_v fft_add(fft_v a, fft_v b) { fft_v c; c.r = vaddq_f32(a.r, b.r); c.i = vaddq_f32(a.i, b.i); return c; }
static OPUS_INLINE fft_v fft_sub(fft_v a, fft_v b) { fft_v c; c.r = vsubq_f32(a.r, b.r); c.i = vsubq_f32(a.i, b.i); return c; }
static OPUS_INLINE fft_v fft_ld(const float *p) { fft_v c; c.r = vld1q_f32(p); c.i = vld1q_f32(p + 4); return c; }
static OPUS_INLINE void fft_st(float *p, fft_v a) { vst1q_f32(p, a.r); vst1q_f32(p + 4, a.i); }
static OPUS_INLINE void fft_st2(float *p, fft_v a) { float32x4x2_t c; c.val[0] = a.r; c.val[1] = a.i; vst2q_f32(p, c); }

/* C_MUL. tw: four real parts, then four negated imaginary parts. */
static OPUS_INLINE fft_v fft_mul(fft_v a, const float *tw)
{
   const float32x4_t br = vld1q_f32(tw), bn = vld1q_f32(tw + 4);
   fft_v c;
   c.r = FFT_MLA(vmulq_f32(a.i, bn), a.r, br);
   c.i = FFT_MLS(vmulq_f32(a.i, br), a.r, bn);
   return c;
}
/* The same with one twiddle, lane l, for all four columns. */
#define FFT_MUL_L(c, a, br, bn, l) do { \
   (c).r = FFT_MLA_L(vmulq_laneq_f32((a).i, bn, l), (a).r, br, l); \
   (c).i = FFT_MLS_L(vmulq_laneq_f32((a).i, br, l), (a).r, bn, l); } while (0)

/* The butterfly of kf_bfly4 after its twiddles, outputs in place of the inputs. */
#define FFT_BFLY4(a, b, c, d) do { \
   const fft_v s5_ = fft_sub(a, c), s_ = fft_add(a, c), s3_ = fft_add(b, d), s4_ = fft_sub(b, d); \
   c = fft_sub(s_, s3_); \
   a = fft_add(s_, s3_); \
   b.r = vaddq_f32(s5_.r, s4_.i); b.i = vsubq_f32(s5_.i, s4_.r); \
   d.r = vsubq_f32(s5_.r, s4_.i); d.i = vaddq_f32(s5_.i, s4_.r); } while (0)

/* Four neighbouring inputs, scaled. */
static OPUS_INLINE fft_v fft_in(const kiss_fft_cpx *x, float32x4_t scale)
{
   const float32x4x2_t v = vld2q_f32((const float *)x);
   fft_v c;
   c.r = fft_rmul(v.val[0], scale);
   c.i = fft_rmul(v.val[1], scale);
   return c;
}

static OPUS_INLINE void fft_transpose(float32x4_t *a, float32x4_t *b, float32x4_t *c, float32x4_t *d)
{
   const float32x4_t p = vzip1q_f32(*a, *c), q = vzip2q_f32(*a, *c), r = vzip1q_f32(*b, *d), s = vzip2q_f32(*b, *d);
   *a = vzip1q_f32(p, r);
   *b = vzip2q_f32(p, r);
   *c = vzip1q_f32(q, s);
   *d = vzip2q_f32(q, s);
}

/* kf_bfly4 with m columns, N times, on blocks of four real and four imaginary parts. */
static OPUS_INLINE void fft_stage4(float *z, const float *tw, int m, int N)
{
   int i, j;
   for (i = 0; i < N; i++)
   {
      const float *t = tw;
      for (j = 0; j < m; j += 4)
      {
         fft_v a = fft_ld(z), b = fft_mul(fft_ld(z + 2*m), t), c = fft_mul(fft_ld(z + 4*m), t + 8), d = fft_mul(fft_ld(z + 6*m), t + 16);
         FFT_BFLY4(a, b, c, d);
         fft_st(z, a); fft_st(z + 2*m, b); fft_st(z + 4*m, c); fft_st(z + 6*m, d);
         t += 24;
         z += 8;
      }
      z += 6*m;
   }
}

/* kf_bfly5 with m columns, once: the last stage. Leaves complex numbers. y: ya.r, ya.i, yb.r, yb.i. */
static OPUS_INLINE void fft_last5(float *z, const float *t, const float *yy, int m)
{
   const float32x4_t y = vld1q_f32(yy);
   int j;
   for (j = 0; j < m; j += 4)
   {
      const fft_v s0 = fft_ld(z), s1 = fft_mul(fft_ld(z + 2*m), t), s2 = fft_mul(fft_ld(z + 4*m), t + 8);
      const fft_v s3 = fft_mul(fft_ld(z + 6*m), t + 16), s4 = fft_mul(fft_ld(z + 8*m), t + 24);
      const fft_v s7 = fft_add(s1, s4), s10 = fft_sub(s1, s4), s8 = fft_add(s2, s3), s9 = fft_sub(s2, s3);
      fft_v s5, s6, s11, s12, o;
      fft_st2(z, fft_add(s0, fft_add(s7, s8)));
      s5.r = vaddq_f32(s0.r, FFT_MLA_L(vmulq_laneq_f32(s8.r, y, 2), s7.r, y, 0));
      s5.i = vaddq_f32(s0.i, FFT_MLA_L(vmulq_laneq_f32(s8.i, y, 2), s7.i, y, 0));
      /* s6.i without the C's outer minus: it is subtracted where the C adds */
      s6.r = FFT_MLA_L(vmulq_laneq_f32(s9.i, y, 3), s10.i, y, 1);
      s6.i = FFT_MLA_L(vmulq_laneq_f32(s9.r, y, 3), s10.r, y, 1);
      o.r = vsubq_f32(s5.r, s6.r); o.i = vaddq_f32(s5.i, s6.i); fft_st2(z + 2*m, o);
      o.r = vaddq_f32(s5.r, s6.r); o.i = vsubq_f32(s5.i, s6.i); fft_st2(z + 8*m, o);
      s11.r = vaddq_f32(s0.r, FFT_MLA_L(vmulq_laneq_f32(s8.r, y, 0), s7.r, y, 2));
      s11.i = vaddq_f32(s0.i, FFT_MLA_L(vmulq_laneq_f32(s8.i, y, 0), s7.i, y, 2));
      s12.r = FFT_MLA_L(vnegq_f32(vmulq_laneq_f32(s10.i, y, 3)), s9.i, y, 1);
      s12.i = FFT_MLA_L(vnegq_f32(vmulq_laneq_f32(s9.r, y, 1)), s10.r, y, 3);
      fft_st2(z + 4*m, fft_add(s11, s12));
      fft_st2(z + 6*m, fft_sub(s11, s12));
      t += 32;
      z += 8;
   }
}

/* Factors 4 4 | 4 5. Input n = a + 5c + 20q + 80k belongs at 64a + 16c + 4q + k. */
static void opus_fft320_neon(const kiss_fft_cpx *fin, float scale, float *z)
{
   const float32x4_t sc = vdupq_n_f32(scale);
   int n, q, j, l;
   for (n = 0; n < 20; n += 4)
   {
      fft_v x[16];
      for (q = 0; q < 4; q++)
      {
         fft_v a = fft_in(fin + n + 20*q, sc), b = fft_in(fin + n + 20*q + 80, sc), c = fft_in(fin + n + 20*q + 160, sc), d = fft_in(fin + n + 20*q + 240, sc);
         FFT_BFLY4(a, b, c, d);
         x[4*q] = a; x[4*q + 1] = b; x[4*q + 2] = c; x[4*q + 3] = d;
      }
#define COL(j) do { \
         fft_v a = x[j], b, c, d; \
         FFT_MUL_L(b, x[4 + j], vld1q_f32(fft320_tw4), vld1q_f32(fft320_tw4 + 4), j); \
         FFT_MUL_L(c, x[8 + j], vld1q_f32(fft320_tw4 + 8), vld1q_f32(fft320_tw4 + 12), j); \
         FFT_MUL_L(d, x[12 + j], vld1q_f32(fft320_tw4 + 16), vld1q_f32(fft320_tw4 + 20), j); \
         FFT_BFLY4(a, b, c, d); \
         x[j] = a; x[4 + j] = b; x[8 + j] = c; x[12 + j] = d; } while (0)
      COL(0); COL(1); COL(2); COL(3);
#undef COL
      for (j = 0; j < 16; j += 4)
      {
         fft_transpose(&x[j].r, &x[j + 1].r, &x[j + 2].r, &x[j + 3].r);
         fft_transpose(&x[j].i, &x[j + 1].i, &x[j + 2].i, &x[j + 3].i);
         for (l = 0; l < 4; l++) fft_st(z + 2*(64*((n + l)%5) + 16*((n + l)/5) + j), x[j + l]);
      }
   }
   fft_stage4(z, fft320_tw16, 16, 5);
   fft_last5(z, fft320_tw64, fft320_y, 64);
}

/* Factors 4 2 | 4 3 5. Input n = a + 5c + 15q + 60h + 120k belongs at 96a + 32c + 8q + 4h + k. */
static void opus_fft480_neon(const kiss_fft_cpx *fin, float scale, float *out)
{
   const float32x4_t sc = vdupq_n_f32(scale), half = vdupq_n_f32(.5f);
   const float32x4_t tw = vdupq_n_f32(0.7071067812f), epi3 = vdupq_n_f32(FFT480_EPI3);
   float *z = out;
   int n, h, i, j, l;
   for (n = 0; n < 60; n += 4)
   {
      fft_v x[8], t;
      for (h = 0; h < 2; h++)
      {
         fft_v a = fft_in(fin + n + 60*h, sc), b = fft_in(fin + n + 60*h + 120, sc), c = fft_in(fin + n + 60*h + 240, sc), d = fft_in(fin + n + 60*h + 360, sc);
         FFT_BFLY4(a, b, c, d);
         x[4*h] = a; x[4*h + 1] = b; x[4*h + 2] = c; x[4*h + 3] = d;
      }
      /* kf_bfly2 */
      t = x[4];
      x[4] = fft_sub(x[0], t); x[0] = fft_add(x[0], t);
      t.r = fft_rmul(vaddq_f32(x[5].r, x[5].i), tw);
      t.i = fft_rmul(vsubq_f32(x[5].i, x[5].r), tw);
      x[5] = fft_sub(x[1], t); x[1] = fft_add(x[1], t);
      t.r = x[6].i;
      t.i = vnegq_f32(x[6].r);
      x[6] = fft_sub(x[2], t); x[2] = fft_add(x[2], t);
      t.r = fft_rmul(vsubq_f32(x[7].i, x[7].r), tw);
      t.i = fft_rmul(vnegq_f32(vaddq_f32(x[7].i, x[7].r)), tw);
      x[7] = fft_sub(x[3], t); x[3] = fft_add(x[3], t);
      for (j = 0; j < 8; j += 4)
      {
         fft_transpose(&x[j].r, &x[j + 1].r, &x[j + 2].r, &x[j + 3].r);
         fft_transpose(&x[j].i, &x[j + 1].i, &x[j + 2].i, &x[j + 3].i);
         for (l = 0; l < 4; l++)
         {
            const int p = n + l;
            fft_st(z + 2*(96*(p%5) + 32*(p/5%3) + 8*(p/15) + j), x[j + l]);
         }
      }
   }
   fft_stage4(z, fft480_tw8, 8, 15);
   /* kf_bfly3, m = 32 */
   for (i = 0; i < 5; i++)
   {
      const float *w = fft480_tw32;
      for (j = 0; j < 32; j += 4)
      {
         const fft_v a = fft_ld(z), s1 = fft_mul(fft_ld(z + 64), w), s2 = fft_mul(fft_ld(z + 128), w + 8), s3 = fft_add(s1, s2);
         fft_v s0 = fft_sub(s1, s2), b, c;
         b.r = FFT_MLS(a.r, s3.r, half);
         b.i = FFT_MLS(a.i, s3.i, half);
         s0.r = fft_rmul(s0.r, epi3);
         s0.i = fft_rmul(s0.i, epi3);
         fft_st(z, fft_add(a, s3));
         c.r = vaddq_f32(b.r, s0.i); c.i = vsubq_f32(b.i, s0.r); fft_st(z + 128, c);
         c.r = vsubq_f32(b.r, s0.i); c.i = vaddq_f32(b.i, s0.r); fft_st(z + 64, c);
         w += 16;
         z += 8;
      }
      z += 128;
   }
   fft_last5(out, fft480_tw96, fft480_y, 96);
}

#endif
