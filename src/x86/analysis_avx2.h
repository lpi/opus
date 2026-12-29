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

/* the analysis' per-bin work eight bins at a time, with the C's exact bits. After the arm64 kernels.
 *
 * Included by src/analysis.c only.
 */
#ifndef ANALYSIS_AVX2_H
#define ANALYSIS_AVX2_H

#include <immintrin.h>
#include <string.h>
#include "dnn/x86/osce_math_avx2.h"

/* a + b*c, rounded twice as the C is here */
#define AN_MADD(a, b, c) _mm256_add_ps(a, _mm256_mul_ps(b, c))

/* fast_atan2f() */
static OPUS_INLINE __m256 fast_atan2f_avx2(__m256 y, __m256 x)
{
   const __m256 zero = _mm256_setzero_ps(), sign = _mm256_set1_ps(-0.f), half_pi = _mm256_set1_ps((float)PI/2);
   const __m256 x2 = _mm256_mul_ps(x, x), y2 = _mm256_mul_ps(y, y), xy = _mm256_mul_ps(x, y);
   const __m256 tiny = _mm256_cmp_ps(_mm256_add_ps(x2, y2), _mm256_set1_ps(1e-18f), _CMP_LT_OQ);
   const __m256 steep = _mm256_cmp_ps(x2, y2, _CMP_LT_OQ);
   const __m256 big = _mm256_blendv_ps(x2, y2, steep), small = _mm256_blendv_ps(y2, x2, steep);
   const __m256 den = _mm256_mul_ps(AN_MADD(big, _mm256_set1_ps(0.67848403f), small), AN_MADD(big, _mm256_set1_ps(0.08595542f), small));
   /* -x*y when steep: the product rounds the same with either sign. */
   const __m256 p = _mm256_xor_ps(xy, _mm256_and_ps(steep, sign));
   const __m256 q = _mm256_div_ps(_mm256_mul_ps(p, AN_MADD(big, _mm256_set1_ps(0.43157974f), small)), den);
   /* + (y<0 ? -cE : cE), and - (x*y<0 ? -cE : cE) unless steep */
   const __m256 r = _mm256_add_ps(q, _mm256_xor_ps(half_pi, _mm256_and_ps(_mm256_cmp_ps(y, zero, _CMP_LT_OQ), sign)));
   const __m256 s = _mm256_sub_ps(r, _mm256_xor_ps(half_pi, _mm256_and_ps(_mm256_cmp_ps(xy, zero, _CMP_LT_OQ), sign)));
   return _mm256_andnot_ps(tiny, _mm256_blendv_ps(s, r, steep));
}

/* Real and imaginary parts of bins i .. i+7 (f) and N-i .. N-i-7 (g); reads out[480] for i = 0 */
#define AN_BINS(out, i, fr, fi, gr, gi) \
   __m256 fr, fi, gr, gi; do { \
   const __m256i back_ = _mm256_setr_epi32(7, 6, 3, 2, 5, 4, 1, 0); \
   const __m256 a_ = _mm256_loadu_ps((const float *)&(out)[i]), b_ = _mm256_loadu_ps((const float *)&(out)[(i) + 4]); \
   const __m256 c_ = _mm256_loadu_ps((const float *)&(out)[480 - 7 - (i)]), d_ = _mm256_loadu_ps((const float *)&(out)[480 - 3 - (i)]); \
   fr = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a_, b_, 0x88)), 0xD8)); \
   fi = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a_, b_, 0xDD)), 0xD8)); \
   gr = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(c_, d_, 0x88), back_); \
   gi = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(c_, d_, 0xDD), back_); } while (0)

/* The window on two overlapping blocks of 480 samples, x and x + 240, side by side as real and imaginary parts */
static OPUS_INLINE void analysis_window_avx2(kiss_fft_cpx *in, const float *x, const float *window)
{
   const __m256i back = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
   int i;
   for (i=0;i<240;i+=8)
   {
      const __m256 w = _mm256_loadu_ps(window+i), v = _mm256_permutevar8x32_ps(w, back);
#define AN_PAIR(to, w_, from) do { \
      const __m256 r_ = _mm256_mul_ps(w_, _mm256_loadu_ps(from)), i_ = _mm256_mul_ps(w_, _mm256_loadu_ps((from) + 240)); \
      const __m256 l_ = _mm256_unpacklo_ps(r_, i_), h_ = _mm256_unpackhi_ps(r_, i_); \
      _mm256_storeu_ps((float *)(to), _mm256_permute2f128_ps(l_, h_, 0x20)); \
      _mm256_storeu_ps((float *)(to) + 8, _mm256_permute2f128_ps(l_, h_, 0x31)); } while (0)
      AN_PAIR(&in[i], w, x + i);
      AN_PAIR(&in[472-i], v, x + 472 - i);
#undef AN_PAIR
   }
}

/* Bins 1 to 239: phase and its first two differences, tonality and noisiness. Works on whole vectors from bin 0 on, so tonality[0],
   tonality2[0] and noisiness[0] are written (nobody reads them) and out[480] is read (set by the caller; it only reaches bin 0). */
static void analysis_bins_avx2(float *A, float *dA, float *d2A, const kiss_fft_cpx *out, float *tonality, float *tonality2, float *noisiness)
{
   const float pi4 = (float)(M_PI*M_PI*M_PI*M_PI);
   const __m256 turn = _mm256_set1_ps((float)(.5f/M_PI)), c = _mm256_set1_ps(40.f*16.f*pi4), one = _mm256_set1_ps(1.f), bias = _mm256_set1_ps(.015f);
   const __m256 sign = _mm256_set1_ps(-0.f);
   const float a0 = A[0], dA0 = dA[0], d2A0 = d2A[0];
   int i;
   for (i=0;i<240;i+=8)
   {
      AN_BINS(out, i, fr, fi, gr, gi);
      const __m256 angle = _mm256_mul_ps(turn, fast_atan2f_avx2(_mm256_sub_ps(fi, gi), _mm256_add_ps(fr, gr)));
      const __m256 d_angle = _mm256_sub_ps(angle, _mm256_loadu_ps(A+i));
      const __m256 d2_angle = _mm256_sub_ps(d_angle, _mm256_loadu_ps(dA+i));
      const __m256 angle2 = _mm256_mul_ps(turn, fast_atan2f_avx2(_mm256_sub_ps(gr, fr), _mm256_add_ps(fi, gi)));
      const __m256 d_angle2 = _mm256_sub_ps(angle2, angle);
      const __m256 d2_angle2 = _mm256_sub_ps(d_angle2, d_angle);
      __m256 mod1 = _mm256_sub_ps(d2_angle, _mm256_cvtepi32_ps(_mm256_cvtps_epi32(d2_angle)));
      __m256 mod2 = _mm256_sub_ps(d2_angle2, _mm256_cvtepi32_ps(_mm256_cvtps_epi32(d2_angle2)));
      __m256 avg_mod;
      _mm256_storeu_ps(noisiness+i, _mm256_add_ps(_mm256_andnot_ps(sign, mod1), _mm256_andnot_ps(sign, mod2)));
      mod1 = _mm256_mul_ps(mod1, mod1);
      mod1 = _mm256_mul_ps(mod1, mod1);
      mod2 = _mm256_mul_ps(mod2, mod2);
      mod2 = _mm256_mul_ps(mod2, mod2);
      avg_mod = _mm256_mul_ps(_mm256_set1_ps(.25f), _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(d2A+i), mod1), _mm256_add_ps(mod2, mod2)));
      _mm256_storeu_ps(tonality+i, _mm256_sub_ps(_mm256_div_ps(one, AN_MADD(one, c, avg_mod)), bias));
      _mm256_storeu_ps(tonality2+i, _mm256_sub_ps(_mm256_div_ps(one, AN_MADD(one, c, mod2)), bias));
      _mm256_storeu_ps(A+i, angle2);
      _mm256_storeu_ps(dA+i, d_angle2);
      _mm256_storeu_ps(d2A+i, mod2);
   }
   A[0] = a0; dA[0] = dA0; d2A[0] = d2A0;
}

/* The sums over each band's bins of the energy, energy times tonality, energy times noisiness, and the energy before SCALE_ENER(), each in
   the order of the bins. The four sums of a band share a vector. */
static void band_sums_avx2(const kiss_fft_cpx *out, const float *tonality, const float *noisiness, float sums[NB_TBANDS][4])
{
   __m128 v[240];
   int b, i;
   for (i=0;i<240;i+=8)
   {
      AN_BINS(out, i, fr, fi, gr, gi);
      const __m256 raw = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(fr, fr), _mm256_mul_ps(gr, gr)), _mm256_mul_ps(fi, fi)), _mm256_mul_ps(gi, gi));
      const __m256 e = _mm256_mul_ps(_mm256_set1_ps(1.f/32768/32768), raw);
      const __m256 t = _mm256_mul_ps(e, _mm256_max_ps(_mm256_setzero_ps(), _mm256_loadu_ps(tonality+i)));
      const __m256 n = _mm256_mul_ps(_mm256_add_ps(e, e), _mm256_sub_ps(_mm256_set1_ps(.5f), _mm256_loadu_ps(noisiness+i)));
      const __m256 p = _mm256_unpacklo_ps(e, t), q = _mm256_unpackhi_ps(e, t), r = _mm256_unpacklo_ps(n, raw), s = _mm256_unpackhi_ps(n, raw);
      const __m256 w0 = _mm256_shuffle_ps(p, r, 0x44), w1 = _mm256_shuffle_ps(p, r, 0xEE), w2 = _mm256_shuffle_ps(q, s, 0x44), w3 = _mm256_shuffle_ps(q, s, 0xEE);
      v[i]   = _mm256_castps256_ps128(w0); v[i+4] = _mm256_extractf128_ps(w0, 1);
      v[i+1] = _mm256_castps256_ps128(w1); v[i+5] = _mm256_extractf128_ps(w1, 1);
      v[i+2] = _mm256_castps256_ps128(w2); v[i+6] = _mm256_extractf128_ps(w2, 1);
      v[i+3] = _mm256_castps256_ps128(w3); v[i+7] = _mm256_extractf128_ps(w3, 1);
   }
   for (b=0;b<NB_TBANDS;b++)
   {
      __m128 acc = _mm_setzero_ps();
      for (i=tbands[b];i<tbands[b+1];i++) acc = _mm_add_ps(acc, v[i]);
      _mm_storeu_ps(sums[b], acc);
   }
}

/* The square root and the logarithm of each band's energy, rounded to float: 24 values, of which the last six are not used */
static void band_logs_avx2(float *roots, float *logs, float sums[NB_TBANDS][4])
{
   float e[24] = {0};
   int b;
   for (b=0;b<NB_TBANDS;b++) e[b] = sums[b][0];
   for (b=0;b<24;b+=8)
   {
      const __m256 x = _mm256_add_ps(_mm256_loadu_ps(e+b), _mm256_set1_ps(1e-10f));
      _mm256_storeu_ps(roots+b, _mm256_sqrt_ps(x));   /* rounding the double's root to float gives the same */
      _mm256_storeu_ps(logs+b, osce_log_ps(x, 1));
   }
}

/* Rows and columns of eight vectors */
static OPUS_INLINE void an_transpose8(__m256 v[8])
{
   __m256 a[8], b[8];
   int i;
   for (i=0;i<4;i++)
   {
      a[2*i] = _mm256_unpacklo_ps(v[2*i], v[2*i+1]);
      a[2*i+1] = _mm256_unpackhi_ps(v[2*i], v[2*i+1]);
   }
   for (i=0;i<8;i+=4)
   {
      b[i]   = _mm256_shuffle_ps(a[i], a[i+2], 0x44);
      b[i+1] = _mm256_shuffle_ps(a[i], a[i+2], 0xEE);
      b[i+2] = _mm256_shuffle_ps(a[i+1], a[i+3], 0x44);
      b[i+3] = _mm256_shuffle_ps(a[i+1], a[i+3], 0xEE);
   }
   for (i=0;i<4;i++)
   {
      v[i]   = _mm256_permute2f128_ps(b[i], b[i+4], 0x20);
      v[i+4] = _mm256_permute2f128_ps(b[i], b[i+4], 0x31);
   }
}

/* The sum over the last 8 frames of the distance to the nearest other frame in log energy. A distance is the same in both directions, so
   28 of the C's 64 do: d[k] holds those between frames i and i+k+1 (mod 8). */
static float spec_variability_avx2(float logE[NB_FRAMES][NB_TBANDS])
{
   __m256 t[24], d[4], m;
   float min[8], sum = 0;
   int i, k;
   for (k=0;k<16;k+=8)
   {
      for (i=0;i<8;i++) t[k+i] = _mm256_loadu_ps(&logE[i][k]);
      an_transpose8(&t[k]);
   }
   for (i=0;i<8;i++) t[16+i] = _mm256_castps128_ps256(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(const void *)&logE[i][16])));
   an_transpose8(&t[16]);
#define AN_ROT(v, s) _mm256_permutevar8x32_ps(v, _mm256_and_si256(_mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(s)), _mm256_set1_epi32(7)))
#define AN_DIST(k_, s) { const __m256 v_ = _mm256_sub_ps(t[k], AN_ROT(t[k], s)); d[k_] = AN_MADD(d[k_], v_, v_); }
   d[0] = d[1] = d[2] = d[3] = _mm256_setzero_ps();
   for (k=0;k<NB_TBANDS;k++) { AN_DIST(0, 1) AN_DIST(1, 2) AN_DIST(2, 3) AN_DIST(3, 4) }
   m = _mm256_min_ps(_mm256_min_ps(d[0], AN_ROT(d[0], 7)), _mm256_min_ps(d[1], AN_ROT(d[1], 6)));
   m = _mm256_min_ps(m, _mm256_min_ps(_mm256_min_ps(d[2], AN_ROT(d[2], 5)), d[3]));
#undef AN_DIST
#undef AN_ROT
   _mm256_storeu_ps(min, m);
   for (i=0;i<NB_FRAMES;i++) sum += MIN32(1e15f, min[i]);
   return sum;
}

/* The 16 kHz path of downmix_and_resample(): silk_resampler_down2_hp() of the input with every sample repeated three times, without its
   high-pass (S[2] and the returned energy), which only the 48 kHz path uses. Two inputs t0 t1 are the even samples t0 t0 t1 and the odd
   samples t0 t1 t1, and three outputs. */
#define DOWN2_C0 0.6074371f
#define DOWN2_C1 0.15063f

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
         const float x0 = DOWN2_C0*(a - s0), x1 = DOWN2_C1*(b - s1);
         out[3*k+j] = .5f*(s0 + x0 + s1 + x1);
         s0 = a + x0;
         s1 = b + x1;
      }
   }
   S[0] = s0; S[1] = s1;
}

/* The two filters are recursive, so one sample waits for the previous one. But they forget: eight segments of 40 inputs run side by side,
   each started from a guess 32 inputs early. A segment is right if its state at its first sample is, to the bit, the state the segment
   before it ended with; if not (rare: a sudden silence), it is filtered again from that state. */
#define DOWN2_SEG 40
#define DOWN2_WARM 32
static void down2_3x_lanes(float S[2], float *out, const float *in)
{
   const __m256 c0 = _mm256_set1_ps(DOWN2_C0), c1 = _mm256_set1_ps(DOWN2_C1), half = _mm256_set1_ps(.5f);
   const __m256i up = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
   __m256 t[DOWN2_SEG], o[DOWN2_SEG/2*3 + 4], s0, s1;
   float b0[8], b1[8], e0[8], e1[8];
   int i, j, l;
   for (i=0;i<DOWN2_SEG;i+=8)
   {
      for (l=0;l<8;l++) t[i+l] = _mm256_loadu_ps(in + l*DOWN2_SEG + i);
      an_transpose8(&t[i]);
   }
/* the lanes' previous segments */
#define PREV(v) _mm256_blend_ps(_mm256_permutevar8x32_ps(v, up), _mm256_setzero_ps(), 1)
#define STEP(s, x, c) s = AN_MADD(x, c, _mm256_sub_ps(x, s))
   s0 = PREV(t[DOWN2_SEG-DOWN2_WARM-1]);
   s1 = PREV(t[DOWN2_SEG-12-1]);
   for (i=DOWN2_SEG-DOWN2_WARM;i<DOWN2_SEG;i+=2)
   {
      const __m256 x0 = PREV(t[i]), x1 = PREV(t[i+1]);
      STEP(s0, x0, c0); STEP(s0, x0, c0); STEP(s0, x1, c0);
      if (i >= DOWN2_SEG-12) { STEP(s1, x0, c1); STEP(s1, x1, c1); STEP(s1, x1, c1); }
   }
#undef STEP
#undef PREV
   s0 = _mm256_blend_ps(s0, _mm256_castps128_ps256(_mm_load_ss(&S[0])), 1);
   s1 = _mm256_blend_ps(s1, _mm256_castps128_ps256(_mm_load_ss(&S[1])), 1);
   _mm256_storeu_ps(b0, s0); _mm256_storeu_ps(b1, s1);
   for (i=0;i<DOWN2_SEG/2;i++) for (j=0;j<3;j++)
   {
      const __m256 a = t[2*i + (j==2)], b = t[2*i + (j>0)];
      const __m256 x0 = _mm256_mul_ps(c0, _mm256_sub_ps(a, s0)), x1 = _mm256_mul_ps(c1, _mm256_sub_ps(b, s1));
      o[3*i+j] = _mm256_mul_ps(half, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(s0, x0), s1), x1));
      s0 = _mm256_add_ps(a, x0);
      s1 = _mm256_add_ps(b, x1);
   }
   _mm256_storeu_ps(e0, s0); _mm256_storeu_ps(e1, s1);
   for (i=0;i<4;i++) o[DOWN2_SEG/2*3 + i] = _mm256_setzero_ps();
   for (i=0;i<DOWN2_SEG/2*3;i+=8)
   {
      an_transpose8(&o[i]);
      for (l=0;l<8;l++)
      {
         float *y = out + l*(DOWN2_SEG/2*3) + i;
         if (i+8 <= DOWN2_SEG/2*3) _mm256_storeu_ps(y, o[i+l]); else _mm_storeu_ps(y, _mm256_castps256_ps128(o[i+l]));
      }
   }
   S[0] = e0[0]; S[1] = e1[0];
   for (l=1;l<8;l++)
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
   for (;len>=8*DOWN2_SEG;len-=8*DOWN2_SEG, in+=8*DOWN2_SEG, out+=12*DOWN2_SEG) down2_3x_lanes(S, out, in);
   down2_3x_scalar(S, out, in, len);
}

#endif
