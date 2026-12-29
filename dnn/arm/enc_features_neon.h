/* Copyright (c) 2017-2019 Mozilla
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

/* NEON for the DNN features (lpcnet_enc.c, freq.c) with the C's exact bits.
 * Included by those files only. */
#ifndef ENC_FEATURES_NEON_H
#define ENC_FEATURES_NEON_H

#include "mathops.h"
#include "celt/arm/enc_math_neon.h"
#ifdef ENC_NEON_SUMS
#include "celt/arm/xcorr_quads_neon.h"
#endif

#ifdef ENC_NEON
#include "log2_approx_neon.h"

/* preemphasis() for the multiple of four in N; y may be x. The product is a value of its own in the C, so it is rounded. */
static int preemphasis_neon(float *y, float *mem, const float *x, float coef, int N)
{
   const float32x4_t c = vdupq_n_f32(-coef);
   float32x4_t last = vdupq_n_f32(*mem);
   int i;
   for (i=0;i<N-3;i+=4)
   {
      const float32x4_t v = vld1q_f32(x+i), p = enc_mulq(v, c);
      vst1q_f32(y+i, vaddq_f32(v, vextq_f32(last, p, 3)));
      last = p;
   }
   *mem = vgetq_lane_f32(last, 3);
   return i;
}

/* celt_log2(x) */
static OPUS_INLINE float32x4_t log2_neon(float32x4_t x)
{
#ifdef FLOAT_APPROX
   return log2_approx_neon(x);
#else
   return enc_klog_f32(x, 1.442695040888963387);
#endif
}

/* celt_log10(x) = 0.3010299957f*celt_log2(x) */
static OPUS_INLINE float32x4_t log10_neon(float32x4_t x)
{
   return vmulq_n_f32(log2_neon(x), 0.3010299957f);
}

/* The instantaneous-frequency features: X[i]*conj(prev[i]) scaled to length one, and the log energy of
   X[i], for 0 < i < PITCH_IF_MAX_FREQ. The C's macros evaluated each logarithm up to four times. */
static void if_features_neon(float *f, const kiss_fft_cpx *X, const kiss_fft_cpx *prev)
{
   const float32x4_t one = vdupq_n_f32(1.f), tiny = vdupq_n_f32(1e-15f);
   int i;
   /* The last block overlaps the one before it; its bins come out the same twice. */
   for (i=1;i<PITCH_IF_MAX_FREQ;i+=4)
   {
      float32x4x2_t x, p;
      float32x4x3_t o;
      float32x4_t e, l;
      float64x2_t n0, n1;
      if (i > PITCH_IF_MAX_FREQ-4) i = PITCH_IF_MAX_FREQ-4;
      x = vld2q_f32((const float*)&X[i]);
      p = vld2q_f32((const float*)&prev[i]);
      o.val[0] = vfmaq_f32(enc_mulq(x.val[1], p.val[1]), x.val[0], p.val[0]);
      o.val[1] = vfmaq_f32(vnegq_f32(enc_mulq(x.val[0], p.val[1])), x.val[1], p.val[0]);
      e = vfmaq_f32(vfmaq_f32(tiny, o.val[0], o.val[0]), o.val[1], o.val[1]);
      n0 = vdivq_f64(vdupq_n_f64(1.), vsqrtq_f64(vcvt_f64_f32(vget_low_f32(e))));
      n1 = vdivq_f64(vdupq_n_f64(1.), vsqrtq_f64(vcvt_high_f64_f32(e)));
      l = vcvt_high_f32_f64(vcvt_f32_f64(n0), n1);
      o.val[0] = vmulq_f32(o.val[0], l);
      o.val[1] = vmulq_f32(o.val[1], l);
      e = vfmaq_f32(vfmaq_f32(tiny, x.val[0], x.val[0]), x.val[1], x.val[1]);
      l = vmulq_n_f32(vfmaq_n_f32(vdupq_n_f32(-6.f), log10_neon(e), 10.f), 1.f/64);
      l = vbslq_f32(vcltq_f32(one, l), one, l);
      o.val[2] = vbslq_f32(vcgtq_f32(vnegq_f32(one), l), vnegq_f32(one), l);
      vst3q_f32(&f[3*i-2], o);
   }
}

/* celt_log10(1e-2f+Ex[i]) */
static void band_log10_neon(float *Ly, const float *Ex)
{
   int i;
   for (i=0;i<NB_BANDS;i+=4)
   {
      if (i > NB_BANDS-4) i = NB_BANDS-4;
      vst1q_f32(Ly+i, log10_neon(vaddq_f32(vdupq_n_f32(1e-2f), vld1q_f32(Ex+i))));
   }
}
#endif

#ifdef ENC_NEON_SUMS

/* a*b rounded, not to be fused with what follows. */
static OPUS_INLINE float rounded_mul(float a, float b)
{
   float p = a*b;
   __asm__("" : "+w"(p));
   return p;
}

/* celt_fir() of order 16: 80 outputs are the correlation of the reversed coefficients with 80 shifts of the input, each sum
   starting with its own input sample. */
#define FIR_START(Q, L) float32x4_t a##Q = vld1q_f32(y + 16 + 16*Q), b##Q = vld1q_f32(y + 20 + 16*Q), \
   c##Q = vld1q_f32(y + 24 + 16*Q), d##Q = vld1q_f32(y + 28 + 16*Q);
XCORR_QUADS(fir16_80, QUADS5, XCORR_ARGS, FIR_START, , , )

/* lp = celt_fir() of x with lpc, and exc[i] = lp[i] + .7f*lp[i-1], where *last is lp[-1], then lp[N-1] */
static void lpc_residual(float *lp, float *exc, const float *x, const float *lpc, float *last)
{
   float num[LPC_ORDER];
   int i;
   for (i=0;i<LPC_ORDER;i++) num[i] = lpc[LPC_ORDER-1-i];
   for (i=0;i<FRAME_SIZE;i+=80) fir16_80(num, x+i-LPC_ORDER, lp+i, LPC_ORDER);
   exc[0] = __builtin_fmaf(.7f, *last, lp[0]);
   for (i=1;i<4;i++) exc[i] = __builtin_fmaf(.7f, lp[i-1], lp[i]);
   for (;i<FRAME_SIZE;i+=4) vst1q_f32(exc+i, vfmaq_n_f32(vld1q_f32(lp+i), vld1q_f32(lp+i-1), .7f));
   *last = lp[FRAME_SIZE-1];
}

/* The normalised correlation of a frame, and the serial work before and after it. The filter, the energies and the energy that
   goes along with the lag are chains in which each step waits for the one before. On their own they leave most of the core
   idle, so a few of their steps go beside each step of the correlation: the filter and two energies beside its first 80 lags,
   the output's energy and the energies of the lags beside the others. */
#define EN_N FRAME_SIZE
#define EN_P PITCH_MAX_PERIOD
#define EN_L (PITCH_MAX_PERIOD-PITCH_MIN_PERIOD)
#define EN_FIRST 12  /* samples before the first full step; each of the (EN_N-EN_FIRST)/4 steps takes four */

/* biquad() over lp[0..N-1], in place, *ex = energy of x, *ey = energy of y */
#define FILTER_STEP { \
   const float xi = *lp, m = mem0, yi = xi + m; \
   mem0 = __builtin_fmaf(-fa0, m, __builtin_fmaf(fb0, xi, mem1)); \
   mem1 = __builtin_fmaf(-fa1, m, __builtin_fmaf(fb1, xi, 1e-30f)); \
   *lp++ = yi; \
   ex0 = __builtin_fmaf(*xp, *xp, ex0); xp++; \
   ey0 = __builtin_fmaf(*yp, *yp, ey0); yp++; }
XCORR_QUADS(xcorr_filter, QUADS5,
   XCORR_ARGS COMMA float *lp COMMA float mem[2] COMMA const float *b COMMA const float *a COMMA float *ex COMMA float *ey, QZERO,
   const float fb0 = b[0]-a[0]; const float fb1 = b[1]-a[1]; const float fa0 = a[0]; const float fa1 = a[1];
   float mem0 = mem[0]; float mem1 = mem[1]; float ex0 = 0; float ey0 = 0;
   const float *xp = x; const float *yp = y;
   for (j=0;j<EN_FIRST;j++) FILTER_STEP,
   FILTER_STEP FILTER_STEP FILTER_STEP FILTER_STEP,
   mem[0] = mem0; mem[1] = mem1; *ex = ex0; *ey = ey0;)

/* ener[0..3] = *e and the sums after each of the first three steps; *e = the sum after four */
#define LAG_STEP { \
   const double t0 = e, t1 = t0 + step[0], t2 = t1 + step[1], t3 = t2 + step[2]; \
   e = t3 + step[3]; \
   ener[0] = t0; ener[1] = t1; ener[2] = t2; ener[3] = t3; \
   step += 4; ener += 4; }
#define OUT_STEP out0 = __builtin_fmaf(*lp, *lp, out0); lp++;
#define EN_LAGS1 (EN_N-EN_FIRST) /* lags beside the second part, the others go beside the third */
XCORR_QUADS(xcorr_energies, QUADS5,
   XCORR_ARGS COMMA const float *lp COMMA float *out COMMA double *e_ COMMA const double *step COMMA double *ener, QZERO,
   float out0 = 0; double e = *e_;
   for (j=0;j<EN_FIRST;j++) { OUT_STEP },
   OUT_STEP OUT_STEP OUT_STEP OUT_STEP LAG_STEP,
   *out = out0; *e_ = e;)
XCORR_QUADS(xcorr_lag_energies, QUADS4,
   XCORR_ARGS COMMA double e COMMA const double *step COMMA double *ener, QZERO,
   int left = (EN_L-EN_LAGS1)/4;,
   if (left > 0) { left--; LAG_STEP }, )

/* biquad() over lp[0..N-1], in place, and features[i] = 2*c/(1 + e0 + e1) for the lag P-i, with the correlation c of
   exc[P..P+N-1] and exc[i..i+N-1] and their energies e0 and e1. Returns the energy of the filter's output. A float's square is
   exact as a double, so new*new - old*old rounds once, fused or not. */
static float filter_and_xcorr(float *lp, float mem[2], const float *b, const float *a, const float *exc, float *features)
{
   const float *x = &exc[EN_P];
   double step[EN_L], ener1[EN_L], e;
   float xcorr[EN_L], ener_norm[EN_L], xx, e0, e1, ener;
   int i;
   for (i=0;i<EN_L;i+=4)
   {
      const float32x4_t o = vld1q_f32(exc+i), n = vld1q_f32(exc+EN_N+i);
      const float64x2_t o0 = vcvt_f64_f32(vget_low_f32(o)), o1 = vcvt_high_f64_f32(o);
      const float64x2_t n0 = vcvt_f64_f32(vget_low_f32(n)), n1 = vcvt_high_f64_f32(n);
      vst1q_f64(step+i, vfmsq_f64(vmulq_f64(n0, n0), o0, o0));
      vst1q_f64(step+i+2, vfmsq_f64(vmulq_f64(n1, n1), o1, o1));
   }
   xcorr_filter(x, exc, xcorr, EN_N, lp, mem, b, a, &e0, &e1);
   e = e1;
   xcorr_energies(x, exc+80, xcorr+80, EN_N, lp, &xx, &e, step, ener1);
   xcorr_lag_energies(x, exc+160, xcorr+160, EN_N, e, step+EN_LAGS1, ener1+EN_LAGS1);
   ener = 1 + e0;
   for (i=0;i<EN_L;i++) ener_norm[i] = ener + ener1[i];
   for (i=0;i<EN_L;i++) features[i] = 2*xcorr[i]/ener_norm[i];
   return xx;
}

/* The inner products <y,y> and <x,y> in one pass. gcc vectorises the C's sum over two different
   vectors, which rounds each product; in <y,y> it fuses. */
static float energy_and_corr(const float *x, const float *y, float *yy)
{
   float s = 0, e = 0;
   int i;
   for (i=0;i<EN_N;i++)
   {
      e = __builtin_fmaf(y[i], y[i], e);
      s += rounded_mul(y[i], x[i]);
   }
   *yy = e;
   return s;
}

/* The same for two frames: each sum waits for its last addition, so the second frame's go beside the first one's. */
static void energies_and_corrs(const float *x0, const float *y0, const float *x1, const float *y1, float *yy, float *xy)
{
   float s0 = 0, s1 = 0, e0 = 0, e1 = 0;
   int i;
   for (i=0;i<EN_N;i++)
   {
      e0 = __builtin_fmaf(y0[i], y0[i], e0);
      e1 = __builtin_fmaf(y1[i], y1[i], e1);
      s0 += rounded_mul(y0[i], x0[i]);
      s1 += rounded_mul(y1[i], x1[i]);
   }
   yy[0] = e0; yy[1] = e1;
   xy[0] = s0; xy[1] = s1;
}
#endif

#endif
