/* Copyright (c) 2017-2018 Mozilla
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

/* NEON for freq.c with the C's exact bits. Included by that file only.
 *
 * The two transforms are the 320 point FFT of kiss_fft.c (radix 4, 4, 4, 5) for real input, without the outputs nobody
 * reads: forward_transform() needs 161 of them, the autocorrelation 17. Every value that is computed goes through the
 * C's own operations. Where the C has a*b - c*d or a*b + c*d in one expression, gcc and clang fuse a*b and round c*d. */
#ifndef FREQ_NEON_H
#define FREQ_NEON_H

#include "celt/arm/enc_math_neon.h"

#ifdef ENC_NEON
#include "arm/freq_neon_tables.h"

typedef struct { float32x4_t r, i; } fq_v;

static OPUS_INLINE fq_v fq_add(fq_v a, fq_v b) { fq_v c; c.r = vaddq_f32(a.r, b.r); c.i = vaddq_f32(a.i, b.i); return c; }
static OPUS_INLINE fq_v fq_sub(fq_v a, fq_v b) { fq_v c; c.r = vsubq_f32(a.r, b.r); c.i = vsubq_f32(a.i, b.i); return c; }
/* blocks of four real and four imaginary parts */
static OPUS_INLINE fq_v fq_ld(const float *p) { fq_v c; c.r = vld1q_f32(p); c.i = vld1q_f32(p+4); return c; }
static OPUS_INLINE void fq_st(float *p, fq_v a) { vst1q_f32(p, a.r); vst1q_f32(p+4, a.i); }

/* C_MUL(); tw: see the tables */
static OPUS_INLINE fq_v fq_mul(fq_v a, const float *tw)
{
   const float32x4_t br = vld1q_f32(tw), bn = vld1q_f32(tw+4);
   fq_v c;
   c.r = vfmaq_f32(vmulq_f32(a.i, bn), a.r, br);
   c.i = vfmsq_f32(vmulq_f32(a.i, br), a.r, bn);
   return c;
}

/* The butterfly of kf_bfly4() after its twiddles */
#define FQ_BFLY4(a, b, c, d) do { \
   const fq_v s5_ = fq_sub(a, c), s_ = fq_add(a, c), s3_ = fq_add(b, d), s4_ = fq_sub(b, d); \
   c = fq_sub(s_, s3_); \
   a = fq_add(s_, s3_); \
   b.r = vaddq_f32(s5_.r, s4_.i); b.i = vsubq_f32(s5_.i, s4_.r); \
   d.r = vsubq_f32(s5_.r, s4_.i); d.i = vaddq_f32(s5_.i, s4_.r); } while (0)

#define FQ_TRANSPOSE(a, b, c, d) do { \
   const float32x4_t p_ = vzip1q_f32(a, c), q_ = vzip2q_f32(a, c), r_ = vzip1q_f32(b, d), t_ = vzip2q_f32(b, d); \
   a = vzip1q_f32(p_, r_); b = vzip2q_f32(p_, r_); c = vzip1q_f32(q_, t_); d = vzip2q_f32(q_, t_); } while (0)

/* The first two stages for 320 real inputs. Input n = a + 5c + 20q + 80k belongs at 64a + 16c + 4q + k. */
static void fq_stages12(float *z, const float *in)
{
   const float32x4_t sc = vdupq_n_f32(kfft.scale), zero = vdupq_n_f32(0);
   int n, q, j, l;
   for (n=0;n<20;n+=4)
   {
      fq_v x[16];
      for (q=0;q<4;q++)
      {
         const float32x4_t a = enc_mulq(vld1q_f32(in+n+20*q), sc), b = enc_mulq(vld1q_f32(in+n+20*q+80), sc);
         const float32x4_t c = enc_mulq(vld1q_f32(in+n+20*q+160), sc), d = enc_mulq(vld1q_f32(in+n+20*q+240), sc);
         const float32x4_t s = vaddq_f32(a, c), s0 = vsubq_f32(a, c), s1 = vaddq_f32(b, d), s2 = vsubq_f32(b, d);
         /* the additions of zero keep the C's sign of a zero */
         x[4*q].r = vaddq_f32(s, s1);    x[4*q].i = zero;
         x[4*q+1].r = vaddq_f32(s0, zero); x[4*q+1].i = vsubq_f32(zero, s2);
         x[4*q+2].r = vsubq_f32(s, s1);  x[4*q+2].i = zero;
         x[4*q+3].r = s0;                x[4*q+3].i = vaddq_f32(zero, s2);
      }
#define FQ_MUL_L(c, a, tw, l) do { \
         (c).r = vfmaq_laneq_f32(vmulq_laneq_f32((a).i, vld1q_f32((tw)+4), l), (a).r, vld1q_f32(tw), l); \
         (c).i = vfmsq_laneq_f32(vmulq_laneq_f32((a).i, vld1q_f32(tw), l), (a).r, vld1q_f32((tw)+4), l); } while (0)
#define FQ_COL(j) do { \
         fq_v a = x[j], b, c, d; \
         FQ_MUL_L(b, x[4+j], freq_tw4, j); \
         FQ_MUL_L(c, x[8+j], freq_tw4+8, j); \
         FQ_MUL_L(d, x[12+j], freq_tw4+16, j); \
         FQ_BFLY4(a, b, c, d); \
         x[j] = a; x[4+j] = b; x[8+j] = c; x[12+j] = d; } while (0)
      FQ_COL(0); FQ_COL(1); FQ_COL(2); FQ_COL(3);
#undef FQ_COL
#undef FQ_MUL_L
      for (j=0;j<16;j+=4)
      {
         FQ_TRANSPOSE(x[j].r, x[j+1].r, x[j+2].r, x[j+3].r);
         FQ_TRANSPOSE(x[j].i, x[j+1].i, x[j+2].i, x[j+3].i);
         for (l=0;l<4;l++) fq_st(z+2*(64*((n+l)%5)+16*((n+l)/5)+j), x[j+l]);
      }
   }
}

static const float fq_y[4] = {0.309017003f, -0.951056540f, -0.809017003f, -0.587785244f}; /* ya.r, ya.i, yb.r, yb.i */

/* kf_bfly5(): bins j, 64+j, and 128+j up to 160. With power, out gets r*r + i*i of the bins before 160 instead; gcc rounds
 * i*i and fuses r*r. */
static OPUS_INLINE void fq_last_half(float *o, const float *p, const int power)
{
#define FQ_OUT(bin, re, im) do { \
      if (power) vst1q_f32(o+(bin), vfmaq_f32(vmulq_f32(im, im), re, re)); \
      else { float32x4x2_t v_; v_.val[0] = re; v_.val[1] = im; vst2q_f32(o+2*(bin), v_); } } while (0)
   const float32x4_t y = vld1q_f32(fq_y);
   const float *t = freq_tw64;
   int j;
   for (j=0;j<64;j+=4)
   {
      const fq_v s0 = fq_ld(p), s1 = fq_mul(fq_ld(p+128), t), s2 = fq_mul(fq_ld(p+256), t+8);
      const fq_v s3 = fq_mul(fq_ld(p+384), t+16), s4 = fq_mul(fq_ld(p+512), t+24);
      const fq_v s7 = fq_add(s1, s4), s10 = fq_sub(s1, s4), s8 = fq_add(s2, s3), s9 = fq_sub(s2, s3);
      fq_v s5, s6, s11, s12;
      s5 = fq_add(s0, fq_add(s7, s8));
      FQ_OUT(j, s5.r, s5.i);
      s5.r = vaddq_f32(s0.r, vfmaq_laneq_f32(vmulq_laneq_f32(s8.r, y, 2), s7.r, y, 0));
      s5.i = vaddq_f32(s0.i, vfmaq_laneq_f32(vmulq_laneq_f32(s8.i, y, 2), s7.i, y, 0));
      /* s6.i without the C's outer minus: it is added where the C subtracts */
      s6.r = vfmaq_laneq_f32(vmulq_laneq_f32(s9.i, y, 3), s10.i, y, 1);
      s6.i = vfmaq_laneq_f32(vmulq_laneq_f32(s9.r, y, 3), s10.r, y, 1);
      s5.r = vsubq_f32(s5.r, s6.r); s5.i = vaddq_f32(s5.i, s6.i);
      FQ_OUT(64+j, s5.r, s5.i);
      if (j <= 32)
      {
         s11.r = vaddq_f32(s0.r, vfmaq_laneq_f32(vmulq_laneq_f32(s8.r, y, 0), s7.r, y, 2));
         s11.i = vaddq_f32(s0.i, vfmaq_laneq_f32(vmulq_laneq_f32(s8.i, y, 0), s7.i, y, 2));
         s12.r = vfmaq_laneq_f32(vnegq_f32(vmulq_laneq_f32(s10.i, y, 3)), s9.i, y, 1);
         s12.i = vfmaq_laneq_f32(vnegq_f32(vmulq_laneq_f32(s9.r, y, 1)), s10.r, y, 3);
         s11 = fq_add(s11, s12);
         if (j < 32) FQ_OUT(128+j, s11.r, s11.i);
         else if (!power) vst1_f32(o+320, vget_low_f32(vzip1q_f32(s11.r, s11.i)));
      }
      t += 32;
      p += 8;
   }
#undef FQ_OUT
}

static void forward_transform_neon(kiss_fft_cpx *out, const float *in)
{
   float z[640], *p = z;
   int i, j;
   fq_stages12(z, in);
   for (i=0;i<5;i++)
   {
      const float *t = freq_tw16;
      for (j=0;j<16;j+=4)
      {
         fq_v a = fq_ld(p), b = fq_mul(fq_ld(p+32), t), c = fq_mul(fq_ld(p+64), t+8), d = fq_mul(fq_ld(p+96), t+16);
         FQ_BFLY4(a, b, c, d);
         fq_st(p, a); fq_st(p+32, b); fq_st(p+64, c); fq_st(p+96, d);
         t += 24;
         p += 8;
      }
      p += 96;
   }
   fq_last_half((float*)out, z, 0);
}

/* interp_band_gain() and inverse_transform(): ac[0 .. LPC_ORDER] for a power spectrum given by its bands. The spectrum has no
 * imaginary part and only the real part of the output counts. ac can only differ from the C in the sign of a zero, and
 * lpc_from_bands() adds something to each ac[i] first: ac[0] a positive constant, the others a sum that starts at 0. */
static void lpc_autocorr_neon(float *ac, const float *Ex)
{
   static const unsigned char size[NB_BANDS-1] = {4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 16, 16, 16, 24, 24};
   static const float ramp[4] = {0, 1, 2, 3};
   const float32x4_t y = vld1q_f32(fq_y), one = vdupq_n_f32(1.f);
   float X[WINDOW_SIZE+4], z[640], q[5][8*4], r0[5], *p = X, v[LPC_ORDER];
   const float *t = freq_tw64 + 48/4*32;
   int i, j;
   for (i=0;i<NB_BANDS-1;i++)
   {
      const float32x4_t n = vdupq_n_f32(size[i]);
      for (j=0;j<size[i];j+=4, p+=4)
      {
         const float32x4_t frac = vdivq_f32(vaddq_f32(vld1q_f32(ramp), vdupq_n_f32(j)), n);
         vst1q_f32(p, vfmaq_n_f32(vmulq_n_f32(frac, Ex[i+1]), vsubq_f32(one, frac), Ex[i]));
      }
   }
   X[WINDOW_SIZE/2] = 0;
   for (i=1;i<WINDOW_SIZE/2;i+=4)
   {
      const float32x4_t a = vrev64q_f32(vld1q_f32(X+i));
      vst1q_f32(X+WINDOW_SIZE-3-i, vextq_f32(a, a, 2));
   }
   fq_stages12(z, X);
   /* the third stage: columns 48 to 63 of each block, and column 0 */
   for (i=0;i<5;i++)
   {
      const float *w = freq_tw16;
      p = z + 128*i;
      r0[i] = (p[0]+p[64]) + (p[32]+p[96]);
      for (j=0;j<16;j+=4)
      {
         const fq_v a = fq_ld(p), b = fq_mul(fq_ld(p+32), w), c = fq_mul(fq_ld(p+64), w+8), d = fq_mul(fq_ld(p+96), w+16);
         const fq_v s5 = fq_sub(a, c), s4 = fq_sub(b, d);
         fq_v o;
         o.r = vsubq_f32(s5.r, s4.i); o.i = vaddq_f32(s5.i, s4.r);
         fq_st(&q[i][2*j], o);
         w += 24;
         p += 8;
      }
   }
   /* the last stage: outputs 0 and 304 to 319 */
   ac[0] = WINDOW_SIZE*(r0[0] + ((r0[1]+r0[4]) + (r0[2]+r0[3])));
   for (j=0;j<16;j+=4)
   {
      const fq_v s1 = fq_mul(fq_ld(&q[1][2*j]), t), s2 = fq_mul(fq_ld(&q[2][2*j]), t+8);
      const fq_v s3 = fq_mul(fq_ld(&q[3][2*j]), t+16), s4 = fq_mul(fq_ld(&q[4][2*j]), t+24);
      const float32x4_t s7 = vaddq_f32(s1.r, s4.r), s8 = vaddq_f32(s2.r, s3.r), s10 = vsubq_f32(s1.i, s4.i), s9 = vsubq_f32(s2.i, s3.i);
      const float32x4_t s5 = vaddq_f32(vld1q_f32(&q[0][2*j]), vfmaq_laneq_f32(vmulq_laneq_f32(s8, y, 2), s7, y, 0));
      const float32x4_t s6 = vfmaq_laneq_f32(vmulq_laneq_f32(s9, y, 3), s10, y, 1);
      vst1q_f32(v+j, vmulq_n_f32(vaddq_f32(s5, s6), WINDOW_SIZE));
      t += 32;
   }
   for (i=1;i<LPC_ORDER+1;i++) ac[i] = v[LPC_ORDER-i];
}

#ifdef ENC_NEON_SUMS
/* The triangular bands of lpcn_compute_band_energy(): the end of band k takes the rising half of the bins between
 * k-1 and k, then the falling half of those between k and k+1. So all the rising halves can run side by side, and
 * after them all the falling halves, each sum in its order. tmp: one value per bin. gcc rounds the products. For nf spectra
 * side by side. */
static OPUS_INLINE void tri_bands_neon(float *const *sum, const float *const *tmp, const int nf)
{
   static const float fall[4][24] = {
#define F4(n, j) 1.f-(j)/(n), 1.f-(j+1)/(n), 1.f-(j+2)/(n), 1.f-(j+3)/(n)
      {F4(4.f, 0)}, {F4(8.f, 0), F4(8.f, 4)}, {F4(16.f, 0), F4(16.f, 4), F4(16.f, 8), F4(16.f, 12)},
      {F4(24.f, 0), F4(24.f, 4), F4(24.f, 8), F4(24.f, 12), F4(24.f, 16), F4(24.f, 20)}};
#undef F4
   static const float rise[4][24] = {
#define R4(n, j) (j)/(n), (j+1)/(n), (j+2)/(n), (j+3)/(n)
      {R4(4.f, 0)}, {R4(8.f, 0), R4(8.f, 4)}, {R4(16.f, 0), R4(16.f, 4), R4(16.f, 8), R4(16.f, 12)},
      {R4(24.f, 0), R4(24.f, 4), R4(24.f, 8), R4(24.f, 12), R4(24.f, 16), R4(24.f, 20)}};
#undef R4
   /* groups of up to four bands of one width: width, first bin, first band; a missing band repeats the last one */
   static const unsigned char g[5][4] = {{4, 0, 0, 0}, {4, 16, 4, 0}, {8, 32, 8, 1}, {16, 64, 12, 2}, {24, 112, 15, 3}};
   float s[2][NB_BANDS+3], f[2][NB_BANDS+3];
   float32x4_t t[2][5][24], r[2][5];
   int i, j, h;
   for (i=0;i<5;i++)
   {
      const int n = g[i][0], k1 = n, k2 = i == 4 ? n : 2*n, k3 = i >= 3 ? k2 : 3*n;
      const float *w = rise[g[i][3]];
      float32x4_t acc[2];
      acc[0] = acc[1] = vdupq_n_f32(0);
      for (j=0;j<n;j+=4) for (h=0;h<nf;h++)
      {
         const float *x = tmp[h] + g[i][1];
         float32x4_t a = vld1q_f32(x+j), b = vld1q_f32(x+k1+j), c = vld1q_f32(x+k2+j), d = vld1q_f32(x+k3+j);
         FQ_TRANSPOSE(a, b, c, d);
         t[h][i][j] = a; t[h][i][j+1] = b; t[h][i][j+2] = c; t[h][i][j+3] = d;
         acc[h] = vaddq_f32(acc[h], enc_mulq(a, vdupq_n_f32(w[j])));
         acc[h] = vaddq_f32(acc[h], enc_mulq(b, vdupq_n_f32(w[j+1])));
         acc[h] = vaddq_f32(acc[h], enc_mulq(c, vdupq_n_f32(w[j+2])));
         acc[h] = vaddq_f32(acc[h], enc_mulq(d, vdupq_n_f32(w[j+3])));
      }
      for (h=0;h<nf;h++) r[h][i] = acc[h];
   }
   /* in this order the repeated bands are overwritten */
   for (h=0;h<nf;h++)
   {
      s[h][0] = 0;
      for (i=0;i<5;i++) vst1q_f32(s[h]+1+g[i][2], r[h][i]);
   }
   for (i=0;i<5;i++)
   {
      const float *w = fall[g[i][3]];
      float32x4_t acc[2];
      for (h=0;h<nf;h++) acc[h] = vld1q_f32(s[h]+g[i][2]);
      for (j=0;j<g[i][0];j++) for (h=0;h<nf;h++) acc[h] = vaddq_f32(acc[h], enc_mulq(t[h][i][j], vdupq_n_f32(w[j])));
      for (h=0;h<nf;h++) r[h][i] = acc[h];
   }
   for (h=0;h<nf;h++)
   {
      for (i=0;i<5;i++) vst1q_f32(f[h]+g[i][2], r[h][i]);
      f[h][NB_BANDS-1] = s[h][NB_BANDS-1];
      f[h][0] *= 2;
      f[h][NB_BANDS-1] *= 2;
      OPUS_COPY(sum[h], f[h], NB_BANDS);
   }
}

/* gcc rounds i*i and fuses r*r. */
static void band_energy_neon(float *bandE, const kiss_fft_cpx *X)
{
   float tmp[WINDOW_SIZE/2];
   int i;
   for (i=0;i<WINDOW_SIZE/2;i+=4)
   {
      const float32x4x2_t x = vld2q_f32((const float*)&X[i]);
      vst1q_f32(tmp+i, vfmaq_f32(vmulq_f32(x.val[1], x.val[1]), x.val[0], x.val[0]));
   }
   {
      const float *in = tmp;
      tri_bands_neon(&bandE, &in, 1);
   }
}

/* The values that compute_band_energy_inverse() sums, for the spectrum of a[0 .. LPC_ORDER] and zeros. The first two stages of the FFT only copy
 * each input to its 16 columns, so it starts at the third, with real inputs. That can change the sign of a zero, which the
 * squares do not see. */
static void lpc_inverse_power_neon(float *tmp, const float *a)
{
   const float64x2_t oned = vdupq_n_f64(1.), tiny = vdupq_n_f64(1e-9);
   float z[640], x[20] = {0}, *p = z;
   int i, j;
   for (i=0;i<LPC_ORDER+1;i++) x[i] = a[i]*kfft.scale;
   for (i=0;i<5;i++)
   {
      const float *t = freq_tw16;
      const float32x4_t zero = vdupq_n_f32(0);
      for (j=0;j<16;j+=4)
      {
         fq_v x0, b, c, d;
         x0.r = vdupq_n_f32(x[i]); x0.i = zero;
         b.r = enc_mulq(vdupq_n_f32(x[i+5]), vld1q_f32(t)); b.i = vnegq_f32(enc_mulq(vdupq_n_f32(x[i+5]), vld1q_f32(t+4)));
         c.r = enc_mulq(vdupq_n_f32(x[i+10]), vld1q_f32(t+8)); c.i = vnegq_f32(enc_mulq(vdupq_n_f32(x[i+10]), vld1q_f32(t+12)));
         d.r = enc_mulq(vdupq_n_f32(x[i+15]), vld1q_f32(t+16)); d.i = vnegq_f32(enc_mulq(vdupq_n_f32(x[i+15]), vld1q_f32(t+20)));
         FQ_BFLY4(x0, b, c, d);
         fq_st(p, x0); fq_st(p+32, b); fq_st(p+64, c); fq_st(p+96, d);
         t += 24;
         p += 8;
      }
      p += 96;
   }
   fq_last_half(tmp, z, 1);
   for (i=0;i<WINDOW_SIZE/2;i+=4)
   {
      const float32x4_t e = vld1q_f32(tmp+i);
      vst1q_f32(tmp+i, vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(oned, vaddq_f64(vcvt_f64_f32(vget_low_f32(e)), tiny))),
            vdivq_f64(oned, vaddq_f64(vcvt_high_f64_f32(e), tiny))));
   }
}

/* log10(1e-2+E[i]) for the bands of two frames */
static void burg_log10_neon(float *Ly, const float *E)
{
   int i;
   for (i=0;i<2*NB_BANDS;i+=4) vst1q_f32(Ly+i, enc_log10_f32(vld1q_f32(E+i), 1e-2));
}

/* lpcn_lpc() for two frames with ac[0] > 0, one per lane. It is one long chain, so the second frame is almost free. A frame
 * that has reached 30 dB of gain keeps its values. */
static void lpc_two_neon(float *lpc0, float *lpc1, const float *ac0, const float *ac1)
{
   float32x2_t a[LPC_ORDER+1], l[LPC_ORDER], error, stop;
   uint32x2_t on = vdup_n_u32(~0u);
   int i, j;
   for (i=0;i<LPC_ORDER+1;i++) a[i] = vld1_lane_f32(ac1+i, vld1_dup_f32(ac0+i), 1);
   for (i=0;i<LPC_ORDER;i++) l[i] = vdup_n_f32(0);
   error = a[0];
   stop = vmul_n_f32(a[0], .001f);
   for (i=0;i<LPC_ORDER;i++)
   {
      float32x2_t rr = vdup_n_f32(0), r, r2;
      for (j=0;j<i;j++) rr = vfma_f32(rr, l[j], a[i-j]);
      r = vdiv_f32(vneg_f32(vadd_f32(rr, a[i+1])), error);
      l[i] = vbsl_f32(on, r, l[i]);
      for (j=0;j<(i+1)>>1;j++)
      {
         const float32x2_t x = l[j], y = l[i-1-j];
         l[j] = vbsl_f32(on, vfma_f32(x, r, y), x);
         l[i-1-j] = vbsl_f32(on, vfma_f32(y, r, x), y);
      }
      r2 = vmul_f32(r, r);
      __asm__("" : "+w"(r2)); /* the C rounds r*r */
      error = vfms_f32(error, r2, error);
      on = vbic_u32(on, vclt_f32(error, stop));
      if (vget_lane_u64(vreinterpret_u64_u32(on), 0) == 0) break;
   }
   for (i=0;i<LPC_ORDER;i++)
   {
      vst1_lane_f32(lpc0+i, l[i], 0);
      vst1_lane_f32(lpc1+i, l[i], 1);
   }
}

/* The limits on the bands' log energies of two frames: at most 8 below the maximum so far and 2.5 below the band before. The band before
 * never exceeds the maximum of the inputs so far, so that maximum does not have to wait for the limited values, and follow
 * is the last output. The C has the 2.5 in double, but a float minus 2.5 rounds to the same float either way. The logs are
 * finite and never -0, where fmax and the C's comparison agree. */
static void burg_limit_neon(float *Ly0, float *Ly1)
{
   float32x2_t max = vdup_n_f32(-2.f), follow = max;
   int i;
   for (i=0;i<NB_BANDS;i++)
   {
      const float32x2_t y = vld1_lane_f32(Ly1+i, vld1_dup_f32(Ly0+i), 1);
      follow = vmax_f32(vsub_f32(follow, vdup_n_f32(2.5f)), vmax_f32(y, vsub_f32(max, vdup_n_f32(8.f))));
      max = vmax_f32(max, y);
      vst1_lane_f32(Ly0+i, follow, 0);
      vst1_lane_f32(Ly1+i, follow, 1);
   }
}

/* sum*sqrt(2./NB_BANDS), in double as in the C */
static OPUS_INLINE float32x4_t dct_scale(float32x4_t s)
{
   const float64x2_t k = vdupq_n_f64(sqrt(2./NB_BANDS));
   return vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(s)), k)), vmulq_f64(vcvt_high_f64_f32(s), k));
}

/* All outputs side by side, one input after the other, for nf inputs. gcc fuses these sums. */
static OPUS_INLINE void dct_neon(float *const *out, const float *const *in, const int nf)
{
   float32x4_t s[2][5];
   int j, k, h;
   for (h=0;h<nf;h++) for (k=0;k<5;k++) s[h][k] = vdupq_n_f32(0);
   for (j=0;j<NB_BANDS;j++)
   {
      const float *t = &dct_table[j*NB_BANDS];
      const float32x4_t t0 = vld1q_f32(t), t1 = vld1q_f32(t+4), t2 = vld1q_f32(t+8), t3 = vld1q_f32(t+12);
      const float32x4_t t4 = vcombine_f32(vld1_f32(t+16), vdup_n_f32(0));
      for (h=0;h<nf;h++)
      {
         const float32x4_t x = vdupq_n_f32(in[h][j]);
         s[h][0] = vfmaq_f32(s[h][0], t0, x);
         s[h][1] = vfmaq_f32(s[h][1], t1, x);
         s[h][2] = vfmaq_f32(s[h][2], t2, x);
         s[h][3] = vfmaq_f32(s[h][3], t3, x);
         s[h][4] = vfmaq_f32(s[h][4], t4, x);
      }
   }
   for (h=0;h<nf;h++)
   {
      for (k=0;k<4;k++) vst1q_f32(out[h]+4*k, dct_scale(s[h][k]));
      vst1_f32(out[h]+16, vget_low_f32(dct_scale(s[h][4])));
   }
}

/* idct() and then pow(10.f, x)*comp, for nf spectra. The table is read four rows at a time and turned, once for all of them; gcc
 * rounds the first 16 products of a sum and fuses the last two. The powers are apart: they do not depend on each other. */
static OPUS_INLINE void idct_exp10_neon(float *const *out, const float *const *in, const float *comp, const int nf)
{
   float32x4_t v[2][5];
   int i, j, f;
   for (i=0;i<NB_BANDS;i+=4)
   {
      const float *t = &dct_table[i*NB_BANDS];
      const int last = i == NB_BANDS-2;
      const int r1 = NB_BANDS, r2 = last ? 0 : 2*NB_BANDS, r3 = last ? r1 : 3*NB_BANDS;
      float32x4_t s0 = vdupq_n_f32(0), s1 = s0, a, b, c, d;
#define IDCT4(s, x) \
         s = vaddq_f32(s, enc_mulq(a, vdupq_n_f32((x)[j]))); \
         s = vaddq_f32(s, enc_mulq(b, vdupq_n_f32((x)[j+1]))); \
         s = vaddq_f32(s, enc_mulq(c, vdupq_n_f32((x)[j+2]))); \
         s = vaddq_f32(s, enc_mulq(d, vdupq_n_f32((x)[j+3])));
      for (j=0;j<16;j+=4)
      {
         a = vld1q_f32(t+j); b = vld1q_f32(t+r1+j); c = vld1q_f32(t+r2+j); d = vld1q_f32(t+r3+j);
         FQ_TRANSPOSE(a, b, c, d);
         IDCT4(s0, in[0])
         if (nf == 2) { IDCT4(s1, in[1]) }
      }
#undef IDCT4
      a = vcombine_f32(vld1_f32(t+16), vld1_f32(t+r1+16));
      b = vcombine_f32(vld1_f32(t+r2+16), vld1_f32(t+r3+16));
      c = vuzp1q_f32(a, b); d = vuzp2q_f32(a, b);
      v[0][i>>2] = dct_scale(vfmaq_n_f32(vfmaq_n_f32(s0, c, in[0][16]), d, in[0][17]));
      if (nf == 2) v[1][i>>2] = dct_scale(vfmaq_n_f32(vfmaq_n_f32(s1, c, in[1][16]), d, in[1][17]));
   }
   for (f=0;f<nf;f++)
   {
      const float32x2_t k = vld1_f32(comp+16);
      for (i=0;i<16;i+=4) vst1q_f32(out[f]+i, enc_exp10_f32(v[f][i>>2], vld1q_f32(comp+i)));
      vst1_f32(out[f]+16, vget_low_f32(enc_exp10_f32(v[f][4], vcombine_f32(k, k))));
   }
}
#endif
#endif

#endif
