/* Copyright (c) 2011 Xiph.Org Foundation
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

/* the analysis' per-bin work four bins at a time, with the C's exact bits. */
#ifndef ANALYSIS_NEON_H
#define ANALYSIS_NEON_H

#include "arm/enc_math_neon.h"

#ifdef ENC_NEON

/* t = m*m; ... a + t, two statements in the C: fused by gcc, not by clang. */
#ifdef __clang__
#define ACROSS_MADD(a, b, c) vaddq_f32(a, enc_mulq(b, c))
#else
#define ACROSS_MADD(a, b, c) vfmaq_f32(a, b, c)
#endif

/* fast_atan2f(). With check, x and y may be anything; without, max(x*x, y*y) must not be below 1e-18: *least gets the
   minimum of these so far, or a NaN. */
static OPUS_INLINE float32x4_t fast_atan2f_neon(float32x4_t y, float32x4_t x, float32x4_t *least, const int check)
{
   const float32x4_t zero = vdupq_n_f32(0), half_pi = vdupq_n_f32((float)PI/2);
   const uint32x4_t sign = vdupq_n_u32(0x80000000);
   const float32x4_t x2 = enc_mulq(x, x), y2 = enc_mulq(y, y), xy = vmulq_f32(x, y);
   const uint32x4_t steep = vcltq_f32(x2, y2);
   const float32x4_t big = vmaxq_f32(x2, y2), small = vminq_f32(x2, y2);
   const float32x4_t den = vmulq_f32(vfmaq_n_f32(big, small, 0.67848403f), vfmaq_n_f32(big, small, 0.08595542f));
   /* -x*y when steep: the product rounds the same with either sign. */
   const float32x4_t p = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(xy), vandq_u32(steep, sign)));
   const float32x4_t q = vdivq_f32(vmulq_f32(p, vfmaq_n_f32(big, small, 0.43157974f)), den);
   /* + (y<0 ? -cE : cE), and - (x*y<0 ? -cE : cE) unless steep */
   const float32x4_t r = vaddq_f32(q, vbslq_f32(vcltq_f32(y, zero), vnegq_f32(half_pi), half_pi));
   const float32x4_t s = vsubq_f32(r, vbslq_f32(vcltq_f32(xy, zero), vnegq_f32(half_pi), half_pi));
   const float32x4_t a = vbslq_f32(steep, r, s);
   if (check) return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(a), vcltq_f32(vaddq_f32(x2, y2), vdupq_n_f32(1e-18f))));
   *least = vminq_f32(*least, big);
   return a;
}

/* The window for the real and the imaginary part of the 480 FFT inputs */
static void analysis_window_neon(kiss_fft_cpx *in, const float *inmem)
{
   int i;
   for (i=0;i<240;i+=4)
   {
      const float32x4_t w = vld1q_f32(analysis_window+i);
      float32x4_t v = vrev64q_f32(w);
      float32x4x2_t a, b;
      v = vextq_f32(v, v, 2);
      a.val[0] = vmulq_f32(w, vld1q_f32(inmem+i));
      a.val[1] = vmulq_f32(w, vld1q_f32(inmem+240+i));
      b.val[0] = vmulq_f32(v, vld1q_f32(inmem+480-4-i));
      b.val[1] = vmulq_f32(v, vld1q_f32(inmem+720-4-i));
      vst2q_f32((float*)&in[i], a);
      vst2q_f32((float*)&in[480-4-i], b);
   }
}

/* The phases in turns of the two real signals in out[], bins 0 to 239, and the bins' energies */
static OPUS_INLINE float32x4_t analysis_phases_neon(float *phase, float *phase2, float *raw, const kiss_fft_cpx *out, const int check)
{
   static const unsigned char back_tab[16] = {12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3};
   const uint8x16_t back = vld1q_u8(back_tab);
   const float32x4_t turn = vdupq_n_f32((float)(.5f/M_PI));
   float32x4_t least = vdupq_n_f32(1.f);
   int i;
#ifndef ENC_NEON_SUMS
   (void)raw;
#endif
   for (i=0;i<240;i+=4)
   {
      const float32x4x2_t f = vld2q_f32((const float*)&out[i]);
      float32x4x2_t g = vld2q_f32((const float*)&out[480-i-3]);
      g.val[0] = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(g.val[0]), back));
      g.val[1] = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(g.val[1]), back));
#ifdef ENC_NEON_SUMS
      vst1q_f32(raw+i, vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(g.val[0], g.val[0]), f.val[0], f.val[0]), f.val[1], f.val[1]), g.val[1], g.val[1]));
#endif
      vst1q_f32(phase+i, enc_mulq(fast_atan2f_neon(vsubq_f32(f.val[1], g.val[1]), vaddq_f32(f.val[0], g.val[0]), &least, check), turn));
      vst1q_f32(phase2+i, enc_mulq(fast_atan2f_neon(vsubq_f32(g.val[0], f.val[0]), vaddq_f32(f.val[1], g.val[1]), &least, check), turn));
   }
   return least;
}
static __attribute__((noinline)) void analysis_phases_checked(float *phase, float *phase2, float *raw, const kiss_fft_cpx *out)
{
   analysis_phases_neon(phase, phase2, raw, out, 1);
}

/* Bins 1 to 239: phase and its first two differences, tonality and noisiness. Works on whole vectors
   from bin 0 on, so tonality[0], tonality2[0] and noisiness[0] are written (nobody reads them) and
   out[480] is read (set by the caller; it only reaches bin 0). raw gets the bins' energies for band_sums_neon(). */
static void analysis_bins_neon(float *A, float *dA, float *d2A, const kiss_fft_cpx *out, float *tonality, float *tonality2, float *noisiness, float *raw)
{
   const float c = 40.f*16.f*(float)(M_PI*M_PI*M_PI*M_PI);
   const float32x4_t one = vdupq_n_f32(1.f), bias = vdupq_n_f32(.015f);
   const float a0 = A[0], dA0 = dA[0], d2A0 = d2A[0];
   float phase[240], phase2[240];
   int i;
   /* Two loops, as one iteration of both waits for two divisions in a row and the core cannot look
      far enough ahead to fill that time. */
   if (!(vminvq_f32(analysis_phases_neon(phase, phase2, raw, out, 0)) >= 1e-18f)) analysis_phases_checked(phase, phase2, raw, out);
   for (i=0;i<240;i+=4)
   {
      const float32x4_t angle = vld1q_f32(phase+i), angle2 = vld1q_f32(phase2+i);
      float32x4_t d_angle, d2_angle, d_angle2, d2_angle2, mod1, mod2, avg_mod;
      d_angle = vsubq_f32(angle, vld1q_f32(A+i));
      d2_angle = vsubq_f32(d_angle, vld1q_f32(dA+i));
      d_angle2 = vsubq_f32(angle2, angle);
      d2_angle2 = vsubq_f32(d_angle2, d_angle);
      /* |d2_angle - (float)float2int(d2_angle)|: the sign is not needed, as only |mod| and mod*mod are used */
      mod1 = vabdq_f32(d2_angle, vrndnq_f32(d2_angle));
      mod2 = vabdq_f32(d2_angle2, vrndnq_f32(d2_angle2));
      vst1q_f32(noisiness+i, vaddq_f32(mod1, mod2));
      mod1 = vmulq_f32(mod1, mod1);
      mod2 = vmulq_f32(mod2, mod2);
      mod2 = vmulq_f32(mod2, mod2);
      avg_mod = vmulq_n_f32(vfmaq_n_f32(ACROSS_MADD(vld1q_f32(d2A+i), mod1, mod1), mod2, 2.f), .25f);
      vst1q_f32(tonality+i, vsubq_f32(vdivq_f32(one, vfmaq_n_f32(one, avg_mod, c)), bias));
      vst1q_f32(tonality2+i, vsubq_f32(vdivq_f32(one, vfmaq_n_f32(one, mod2, c)), bias));
      vst1q_f32(A+i, angle2);
      vst1q_f32(dA+i, d_angle2);
      vst1q_f32(d2A+i, mod2);
   }
   A[0] = a0; dA[0] = dA0; d2A[0] = d2A0;
}

/* The 16 kHz path of downmix_and_resample(): silk_resampler_down2_hp() of the input with every sample
   repeated three times, without its high-pass (S[2] and the returned energy), which only the 48 kHz
   path uses. Two inputs t0 t1 are the even samples t0 t0 t1 and the odd samples t0 t1 t1, and three
   outputs. */
#define DOWN2_C0 0.6074371f
#define DOWN2_C1 0.15063f

/* X = c*Y; ... a + X, two statements in the C. */
static OPUS_INLINE float down2_madd(float a, float y, float c)
{
#ifdef __clang__
   const float X = c*y;
   return a + X;
#else
   return __builtin_fmaf(c, y, a);
#endif
}

static void down2_3x_scalar(float S[2], float *out, const float *in, int len)
{
   float s0 = S[0], s1 = S[1];
   int k;
   for (k=0;k<len/2;k++)
   {
      int j;
      for (j=0;j<3;j++)
      {
         const float a = in[2*k + (j==2)], b = in[2*k + (j>0)];
         const float y0 = a - s0, y1 = b - s1;
         const float o = down2_madd(s0, y0, DOWN2_C0) + s1;
         out[3*k+j] = .5f*down2_madd(o, y1, DOWN2_C1);
         s0 = down2_madd(a, y0, DOWN2_C0);
         s1 = down2_madd(b, y1, DOWN2_C1);
      }
   }
   S[0] = s0; S[1] = s1;
}

#define TRANSPOSE4(a, b, c, d) do { \
   const float32x4_t p_ = vzip1q_f32(a, c), q_ = vzip2q_f32(a, c), r_ = vzip1q_f32(b, d), s_ = vzip2q_f32(b, d); \
   a = vzip1q_f32(p_, r_); b = vzip2q_f32(p_, r_); c = vzip1q_f32(q_, s_); d = vzip2q_f32(q_, s_); } while (0)

/* The two filters are recursive, so one sample waits for the previous one. But they forget: 4*nv
   segments of 40 inputs run side by side, each started from a guess 32 inputs early. A segment is
   right if its state at its first sample is, to the bit, the state the segment before it ended with;
   if not (rare: a sudden silence), it is filtered again from that state. */
#define DOWN2_SEG 40
#define DOWN2_WARM 32
static OPUS_INLINE void down2_3x_lanes(float S[2], float *out, const float *in, const int nv)
{
   const float32x4_t c0 = vdupq_n_f32(DOWN2_C0), c1 = vdupq_n_f32(DOWN2_C1), half = vdupq_n_f32(.5f);
   float32x4_t t[DOWN2_SEG][2], o[DOWN2_SEG/2*3][2], s0[2], s1[2];
   float b0[8], b1[8], e0[8], e1[8];
   int i, j, l, v;
   for (v=0;v<nv;v++) for (i=0;i<DOWN2_SEG;i+=4)
   {
      const float *x = in + 4*v*DOWN2_SEG + i;
      float32x4_t a = vld1q_f32(x), b = vld1q_f32(x + DOWN2_SEG), c = vld1q_f32(x + 2*DOWN2_SEG), d = vld1q_f32(x + 3*DOWN2_SEG);
      TRANSPOSE4(a, b, c, d);
      t[i][v] = a; t[i+1][v] = b; t[i+2][v] = c; t[i+3][v] = d;
   }
/* the lanes' previous segments */
#define PREV(T, v) vextq_f32((v) ? (T)[0] : vdupq_n_f32(0), (T)[v], 3)
#define STEP(s, x, c) s = ACROSS_MADD(x, vsubq_f32(x, s), c)
   for (v=0;v<nv;v++) s0[v] = PREV(t[DOWN2_SEG-DOWN2_WARM-1], v);
   for (v=0;v<nv;v++) s1[v] = PREV(t[DOWN2_SEG-12-1], v);
   for (i=DOWN2_SEG-DOWN2_WARM;i<DOWN2_SEG;i+=2) for (v=0;v<nv;v++)
   {
      const float32x4_t x0 = PREV(t[i], v), x1 = PREV(t[i+1], v);
      STEP(s0[v], x0, c0); STEP(s0[v], x0, c0); STEP(s0[v], x1, c0);
      if (i >= DOWN2_SEG-12) { STEP(s1[v], x0, c1); STEP(s1[v], x1, c1); STEP(s1[v], x1, c1); }
   }
#undef STEP
#undef PREV
   s0[0] = vsetq_lane_f32(S[0], s0[0], 0);
   s1[0] = vsetq_lane_f32(S[1], s1[0], 0);
   for (v=0;v<nv;v++) { vst1q_f32(b0 + 4*v, s0[v]); vst1q_f32(b1 + 4*v, s1[v]); }
   for (i=0;i<DOWN2_SEG/2;i++) for (j=0;j<3;j++) for (v=0;v<nv;v++)
   {
      const float32x4_t a = t[2*i + (j==2)][v], b = t[2*i + (j>0)][v];
      const float32x4_t y0 = vsubq_f32(a, s0[v]), y1 = vsubq_f32(b, s1[v]);
      const float32x4_t r = vaddq_f32(ACROSS_MADD(s0[v], y0, c0), s1[v]);
      o[3*i+j][v] = vmulq_f32(ACROSS_MADD(r, y1, c1), half);
      s0[v] = ACROSS_MADD(a, y0, c0);
      s1[v] = ACROSS_MADD(b, y1, c1);
   }
   for (v=0;v<nv;v++) { vst1q_f32(e0 + 4*v, s0[v]); vst1q_f32(e1 + 4*v, s1[v]); }
   for (v=0;v<nv;v++) for (i=0;i<DOWN2_SEG/2*3;i+=4)
   {
      float *y = out + 4*v*(DOWN2_SEG/2*3) + i;
      float32x4_t a = o[i][v], b = o[i+1][v], c = o[i+2][v], d = o[i+3][v];
      TRANSPOSE4(a, b, c, d);
      vst1q_f32(y, a); vst1q_f32(y + DOWN2_SEG/2*3, b); vst1q_f32(y + 2*(DOWN2_SEG/2*3), c); vst1q_f32(y + 3*(DOWN2_SEG/2*3), d);
   }
   S[0] = e0[0]; S[1] = e1[0];
   for (l=1;l<4*nv;l++)
   {
      if (memcmp(&S[0], &b0[l], sizeof(float)) == 0 && memcmp(&S[1], &b1[l], sizeof(float)) == 0)
      {
         S[0] = e0[l]; S[1] = e1[l];
      } else {
         down2_3x_scalar(S, out + l*(DOWN2_SEG/2*3), in + l*DOWN2_SEG, DOWN2_SEG);
      }
   }
}

static void down2_3x(float S[2], float *out, const float *in, int len)
{
   for (;len>=8*DOWN2_SEG;len-=8*DOWN2_SEG, in+=8*DOWN2_SEG, out+=12*DOWN2_SEG) down2_3x_lanes(S, out, in, 2);
   for (;len>=4*DOWN2_SEG;len-=4*DOWN2_SEG, in+=4*DOWN2_SEG, out+=6*DOWN2_SEG) down2_3x_lanes(S, out, in, 1);
   down2_3x_scalar(S, out, in, len);
}

#ifdef ENC_NEON_SUMS
#define BANDS4 ((NB_TBANDS+3)&~3)

/* One pass over the bins 4 to 239 for the sums of every band: energy, energy times tonality, energy times
   noisiness, and the energy before SCALE_ENER(). The four sums of a band share a vector. All band
   edges are multiples of 4. The tonality is first compared with that of its neighbours, as the C does in a loop
   before: tonality2[240] is read, and bin 239 left as it is. */
static void band_sums_neon(const float *bin_raw, const float *tonality, const float *tonality2, const float *noisiness, float (*sums)[BANDS4])
{
   int b, i = tbands[0];
   for (b=0;b<NB_TBANDS;b++)
   {
      float32x4_t acc = vdupq_n_f32(0);
      for (;i<tbands[b+1];i+=4)
      {
         const float32x4_t one = vdupq_n_f32(1.f);
         const float32x4_t raw = vld1q_f32(bin_raw+i), t0 = vld1q_f32(tonality+i), here = vld1q_f32(tonality2+i);
         const float32x4_t left = vld1q_f32(tonality2+i-1), right = vld1q_f32(tonality2+i+1);
         float32x4_t e, e2, t, n, w0, w1, w2, w3, p, q;
         /* .9f*MAX32(tonality[i], MIN32(tonality2[i], MAX32(tonality2[i-1], tonality2[i+1]))-.1f) */
         t = vbslq_f32(vcgtq_f32(left, right), left, right);
         t = vsubq_f32(vbslq_f32(vcltq_f32(here, t), here, t), vdupq_n_f32(.1f));
         t = enc_mulq(vbslq_f32(vcgtq_f32(t0, t), t0, t), vdupq_n_f32(.9f));
         if (i == 236) t = vcopyq_laneq_f32(t, 3, t0, 3);
         e = enc_mulq(raw, vdupq_n_f32(1.f/32768/32768));
         e2 = vaddq_f32(e, e);
         t = vmaxq_f32(t, vdupq_n_f32(0));
         n = vsubq_f32(vdupq_n_f32(.5f), vld1q_f32(noisiness+i));
         /* (e, e, e2, raw) and (1, t, n, 1) of each bin: a*1 + s is a + s */
         p = vzip1q_f32(e, e2); q = vzip1q_f32(e, raw); w0 = vzip1q_f32(p, q); w1 = vzip2q_f32(p, q);
         p = vzip2q_f32(e, e2); q = vzip2q_f32(e, raw); w2 = vzip1q_f32(p, q); w3 = vzip2q_f32(p, q);
         p = vzip1q_f32(one, n); q = vzip1q_f32(t, one);
         acc = vfmaq_f32(acc, w0, vzip1q_f32(p, q));
         acc = vfmaq_f32(acc, w1, vzip2q_f32(p, q));
         p = vzip2q_f32(one, n); q = vzip2q_f32(t, one);
         acc = vfmaq_f32(acc, w2, vzip1q_f32(p, q));
         acc = vfmaq_f32(acc, w3, vzip2q_f32(p, q));
      }
      sums[0][b] = vgetq_lane_f32(acc, 0);
      sums[1][b] = vgetq_lane_f32(acc, 1);
      sums[2][b] = vgetq_lane_f32(acc, 2);
      sums[3][b] = vgetq_lane_f32(acc, 3);
   }
}

typedef struct {
   float noisiness, loudness, relativeE, stationarity, tonality, max_tonality, slope;
} BandTotals;

/* The loop over the bands: what depends on one band only four at a time, then the sums over the bands
   in their order. Returns 0 if a band has an extreme energy, with the state as the C leaves it. */
static int bands_neon(TonalityAnalysisState *tonal, float (*sums)[BANDS4], float *logE, float *band_log2, BandTotals *tot)
{
   float noisy[BANDS4], loud[BANDS4], rel[BANDS4], stat[BANDS4], bt[BANDS4], lg[BANDS4], low[BANDS4], high[BANDS4], prev[BANDS4] = {0};
   float rows[NB_FRAMES][BANDS4];
   const float *E = sums[0];
   int b, i, n;
   for (n=0;n<NB_TBANDS;n++) if (!(E[n]<1e9f) || celt_isnan(E[n])) break;
   for (b=n;b<BANDS4;b++) sums[0][b] = sums[1][b] = sums[2][b] = 0;
   OPUS_COPY(tonal->E[tonal->E_count], E, n);
   for (i=0;i<NB_FRAMES;i++) for (b=0;b<BANDS4;b+=4)
   {
      /* the last block has two bands; its upper half is never used */
      vst1q_f32(&rows[i][b], b+4 <= NB_TBANDS ? vld1q_f32(&tonal->E[i][b]) : vcombine_f32(vld1_f32(&tonal->E[i][b]), vdup_n_f32(0)));
   }
   OPUS_COPY(low, tonal->lowE, NB_TBANDS); low[NB_TBANDS] = low[NB_TBANDS+1] = 0;
   OPUS_COPY(high, tonal->highE, NB_TBANDS); high[NB_TBANDS] = high[NB_TBANDS+1] = 0;
   OPUS_COPY(prev, tonal->prev_band_tonality, NB_TBANDS);
   for (b=0;b<BANDS4;b+=4)
   {
      const float32x4_t e = vld1q_f32(E+b), d = vaddq_f32(vdupq_n_f32(1e-15f), e), e10 = vaddq_f32(e, vdupq_n_f32(1e-10f));
      const float32x4_t l = enc_klog_f32(e10, 1.);
      float32x4_t lo = vld1q_f32(low+b), hi = vld1q_f32(high+b);
      float32x4_t L1 = vdupq_n_f32(0), L2 = L1, st, x;
      uint32x4_t wide, up, above, below;
      vst1q_f32(noisy+b, vdivq_f32(vld1q_f32(&sums[2][b]), d));
      vst1q_f32(loud+b, vsqrtq_f32(e10));
      vst1q_f32(lg+b, l);
      if (tonal->count==0) hi = lo = l;
      /* highE > lowE + 7.5, in double as in the C */
      wide = vcombine_u32(vmovn_u64(vcgtq_f64(vcvt_f64_f32(vget_low_f32(hi)), vaddq_f64(vcvt_f64_f32(vget_low_f32(lo)), vdupq_n_f64(7.5)))),
            vmovn_u64(vcgtq_f64(vcvt_high_f64_f32(hi), vaddq_f64(vcvt_high_f64_f32(lo), vdupq_n_f64(7.5)))));
      up = vcgtq_f32(vsubq_f32(hi, l), vsubq_f32(l, lo));
      hi = vbslq_f32(vandq_u32(wide, up), vsubq_f32(hi, vdupq_n_f32(.01f)), hi);
      lo = vbslq_f32(vbicq_u32(wide, up), vaddq_f32(lo, vdupq_n_f32(.01f)), lo);
      above = vcgtq_f32(l, hi);
      below = vbicq_u32(vcltq_f32(l, lo), above);
      x = vsubq_f32(l, vdupq_n_f32(15.f));
      x = vbslq_f32(vcgtq_f32(x, lo), x, lo);
      st = vaddq_f32(l, vdupq_n_f32(15.f));
      st = vbslq_f32(vcltq_f32(st, hi), st, hi);
      hi = vbslq_f32(above, l, vbslq_f32(below, st, hi));
      lo = vbslq_f32(above, x, vbslq_f32(below, l, lo));
      vst1q_f32(low+b, lo);
      vst1q_f32(high+b, hi);
      vst1q_f32(rel+b, vdivq_f32(vsubq_f32(l, lo), vaddq_f32(vdupq_n_f32(1e-5f), vsubq_f32(hi, lo))));
      for (i=0;i<NB_FRAMES;i++)
      {
         const float32x4_t r = vld1q_f32(&rows[i][b]);
         L1 = vaddq_f32(L1, vsqrtq_f32(r));
         L2 = vaddq_f32(L2, r);
      }
      L2 = vmulq_n_f32(L2, NB_FRAMES);
      st = vcvt_high_f32_f64(vcvt_f32_f64(vsqrtq_f64(vaddq_f64(vdupq_n_f64(1e-15), vcvt_f64_f32(vget_low_f32(L2))))),
            vsqrtq_f64(vaddq_f64(vdupq_n_f64(1e-15), vcvt_high_f64_f32(L2))));
      st = vdivq_f32(L1, st);
      st = vbslq_f32(vcltq_f32(vdupq_n_f32(.99f), st), vdupq_n_f32(.99f), st);
      st = vmulq_f32(st, st);
      st = vmulq_f32(st, st);
      vst1q_f32(stat+b, st);
      x = vdivq_f32(vld1q_f32(&sums[1][b]), d);
      st = vmulq_f32(st, vld1q_f32(prev+b));
      vst1q_f32(bt+b, vbslq_f32(vcgtq_f32(x, st), x, st));
   }
   for (b=0;b<n;b++)
   {
      logE[b] = lg[b];
      band_log2[b+1] = .5f*1.442695f*lg[b];
      tot->noisiness += noisy[b];
      tot->loudness += loud[b];
      tot->relativeE += rel[b];
      tot->stationarity += stat[b];
      tot->tonality += bt[b];
      if (b>=NB_TBANDS-NB_TONAL_SKIP_BANDS) tot->tonality -= bt[b-NB_TBANDS+NB_TONAL_SKIP_BANDS];
      tot->max_tonality = MAX16(tot->max_tonality, __builtin_fmaf(.03f, b-NB_TBANDS, 1.f)*tot->tonality);
      tot->slope = __builtin_fmaf(bt[b], b-8, tot->slope);
   }
   OPUS_COPY(tonal->logE[tonal->E_count], lg, n);
   OPUS_COPY(tonal->lowE, low, n);
   OPUS_COPY(tonal->highE, high, n);
   OPUS_COPY(tonal->prev_band_tonality, bt, n);
   return n == NB_TBANDS;
}

/* The sum over the last 8 frames of the distance to the nearest other frame in log energy. A distance
   is the same in both directions, so 28 of them do: d[k] holds those between frames i and i+k+1 (mod 8).
   gcc rounds the squares of the first 16 bands and fuses the last two. */
static float spec_variability_neon(float logE[NB_FRAMES][NB_TBANDS])
{
   float32x4_t t[NB_TBANDS][2], m[2];
   float32x4_t a1 = vdupq_n_f32(0), b1 = a1, a2 = a1, b2 = a1, a3 = a1, b3 = a1, a4 = a1;
   float min[8], sum = 0;
   int i, j, k;
   for (j=0;j<2;j++)
   {
      const float (*r)[NB_TBANDS] = (const float (*)[NB_TBANDS])&logE[4*j];
      float32x4_t p, q;
      for (k=0;k<16;k+=4)
      {
         float32x4_t a = vld1q_f32(&r[0][k]), b = vld1q_f32(&r[1][k]), c = vld1q_f32(&r[2][k]), d = vld1q_f32(&r[3][k]);
         TRANSPOSE4(a, b, c, d);
         t[k][j] = a; t[k+1][j] = b; t[k+2][j] = c; t[k+3][j] = d;
      }
      p = vcombine_f32(vld1_f32(&r[0][16]), vld1_f32(&r[1][16]));
      q = vcombine_f32(vld1_f32(&r[2][16]), vld1_f32(&r[3][16]));
      t[16][j] = vuzp1q_f32(p, q); t[17][j] = vuzp2q_f32(p, q);
   }
#define DIST(S, X, Y) { const float32x4_t v = vsubq_f32(X, Y); S = k < 16 ? vaddq_f32(S, enc_mulq(v, v)) : vfmaq_f32(S, v, v); }
   for (k=0;k<NB_TBANDS;k++)
   {
      const float32x4_t lo = t[k][0], hi = t[k][1];
      DIST(a1, lo, vextq_f32(lo, hi, 1)) DIST(b1, hi, vextq_f32(hi, lo, 1))
      DIST(a2, lo, vextq_f32(lo, hi, 2)) DIST(b2, hi, vextq_f32(hi, lo, 2))
      DIST(a3, lo, vextq_f32(lo, hi, 3)) DIST(b3, hi, vextq_f32(hi, lo, 3))
      DIST(a4, lo, hi)
   }
#undef DIST
   /* frame i: d[k][i] and d[k][i-k-1] */
#define MIN4(A, B) vbslq_f32(vcltq_f32(A, B), A, B)
   m[0] = MIN4(MIN4(MIN4(a1, vextq_f32(b1, a1, 3)), MIN4(a2, vextq_f32(b2, a2, 2))), MIN4(MIN4(a3, vextq_f32(b3, a3, 1)), a4));
   m[1] = MIN4(MIN4(MIN4(b1, vextq_f32(a1, b1, 3)), MIN4(b2, vextq_f32(a2, b2, 2))), MIN4(MIN4(b3, vextq_f32(a3, b3, 1)), a4));
#undef MIN4
   vst1q_f32(min, m[0]);
   vst1q_f32(min+4, m[1]);
   for (i=0;i<NB_FRAMES;i++) sum += MIN32(1e15f, min[i]);
   return sum;
}
#endif
#endif

#endif
