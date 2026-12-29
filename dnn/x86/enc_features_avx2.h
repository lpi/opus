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

/* AVX2 for the DNN features (lpcnet_enc.c) with the C's exact bits. Included by that file only. */
#ifndef ENC_FEATURES_AVX2_H
#define ENC_FEATURES_AVX2_H

#include <immintrin.h>
#include "mathops.h"
#include "x86/osce_math_avx2.h"

/* celt_log2() of eight floats */
#ifdef FLOAT_APPROX
static OPUS_INLINE __m256 log2_avx2(__m256 x)
{
   const __m256i integer = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(x), 23), _mm256_set1_epi32(127));
   const __m256i m = _mm256_sub_epi32(_mm256_castps_si256(x), _mm256_slli_epi32(integer, 23));
   const __m256i range = _mm256_srli_epi32(m, 20);   /* the permutation reads the low three bits */
   __m256 f = _mm256_castsi256_ps(m), y;
   f = _mm256_sub_ps(_mm256_mul_ps(f, _mm256_permutevar8x32_ps(_mm256_loadu_ps(log2_x_norm_coeff), range)), _mm256_set1_ps(1.0625f));
   y = _mm256_add_ps(_mm256_set1_ps(LOG2_COEFF_A3), _mm256_mul_ps(f, _mm256_set1_ps(LOG2_COEFF_A4)));
   y = _mm256_add_ps(_mm256_set1_ps(LOG2_COEFF_A2), _mm256_mul_ps(f, y));
   y = _mm256_add_ps(_mm256_set1_ps(LOG2_COEFF_A1), _mm256_mul_ps(f, y));
   y = _mm256_add_ps(_mm256_set1_ps(LOG2_COEFF_A0), _mm256_mul_ps(f, y));
   return _mm256_add_ps(_mm256_add_ps(_mm256_cvtepi32_ps(integer), y), _mm256_permutevar8x32_ps(_mm256_loadu_ps(log2_y_norm_coeff), range));
}
#else
static OPUS_INLINE __m256 log2_avx2(__m256 x)
{
   return osce_log_ps(x, 1.442695040888963387);
}
#endif

/* celt_log10() of eight floats */
static OPUS_INLINE __m256 log10_avx2(__m256 x)
{
   return _mm256_mul_ps(_mm256_set1_ps(0.3010299957f), log2_avx2(x));
}

/* 1.f/sqrt() of eight floats, in double as in the C */
static OPUS_INLINE __m256 rsqrt_avx2(__m256 x)
{
   const __m256d one = _mm256_set1_pd(1.);
   const __m128 a = _mm256_cvtpd_ps(_mm256_div_pd(one, _mm256_sqrt_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(x)))));
   const __m128 b = _mm256_cvtpd_ps(_mm256_div_pd(one, _mm256_sqrt_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)))));
   return _mm256_insertf128_ps(_mm256_castps128_ps256(a), b, 1);
}

/* The instantaneous-frequency features: X[i]*conj(prev[i]) scaled to length one, and the log energy of X[i], for 0 < i < PITCH_IF_MAX_FREQ.
   The C's macros evaluated each logarithm up to four times. */
static void if_features_avx2(float *f, const kiss_fft_cpx *X, const kiss_fft_cpx *prev)
{
   const __m256 one = _mm256_set1_ps(1.f), tiny = _mm256_set1_ps(1e-15f);
   int i, j;
   /* The last block overlaps the one before it; its bins come out the same twice. */
   for (i=1;i<PITCH_IF_MAX_FREQ;i+=8)
   {
      __m256 a, b, xr, xi, pr, pi, r, m, n, l;
      float o[3][8];
      if (i > PITCH_IF_MAX_FREQ-8) i = PITCH_IF_MAX_FREQ-8;
      /* bins 0 1 4 5 2 3 6 7 */
      a = _mm256_loadu_ps((const float*)&X[i]); b = _mm256_loadu_ps((const float*)&X[i+4]);
      xr = _mm256_shuffle_ps(a, b, 0x88); xi = _mm256_shuffle_ps(a, b, 0xDD);
      a = _mm256_loadu_ps((const float*)&prev[i]); b = _mm256_loadu_ps((const float*)&prev[i+4]);
      pr = _mm256_shuffle_ps(a, b, 0x88); pi = _mm256_shuffle_ps(a, b, 0xDD);
      r = _mm256_add_ps(_mm256_mul_ps(xr, pr), _mm256_mul_ps(xi, pi));
      m = _mm256_sub_ps(_mm256_mul_ps(xi, pr), _mm256_mul_ps(xr, pi));
      n = rsqrt_avx2(_mm256_add_ps(_mm256_add_ps(tiny, _mm256_mul_ps(r, r)), _mm256_mul_ps(m, m)));
      l = log10_avx2(_mm256_add_ps(_mm256_add_ps(tiny, _mm256_mul_ps(xr, xr)), _mm256_mul_ps(xi, xi)));
      l = _mm256_mul_ps(_mm256_set1_ps(1.f/64), _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(10.f), l), _mm256_set1_ps(6.f)));
      _mm256_storeu_ps(o[0], _mm256_mul_ps(r, n));
      _mm256_storeu_ps(o[1], _mm256_mul_ps(m, n));
      _mm256_storeu_ps(o[2], _mm256_max_ps(_mm256_set1_ps(-1.f), _mm256_min_ps(one, l)));
      for (j=0;j<8;j++)
      {
         const int k = i + (j&1) + ((j&2)<<1) + ((j&4)>>1);
         f[3*k-2] = o[0][j];
         f[3*k-1] = o[1][j];
         f[3*k] = o[2][j];
      }
   }
}

/* celt_log10(1e-2f+Ex[i]) */
static void band_log10_avx2(float *Ly, const float *Ex)
{
   int i;
   for (i=0;i<NB_BANDS;i+=8)
   {
      if (i > NB_BANDS-8) i = NB_BANDS-8;
      _mm256_storeu_ps(Ly+i, log10_avx2(_mm256_add_ps(_mm256_set1_ps(1e-2f), _mm256_loadu_ps(Ex+i))));
   }
}

/* preemphasis(): y may be x */
static void preemphasis8(float *y, float *mem, const float *x, float coef, int N)
{
   const __m256i rotate = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
   const __m256 c = _mm256_set1_ps(-coef);
   __m256 last = _mm256_castps128_ps256(_mm_load_ss(mem));   /* what the sample before adds, in lane 0 */
   int i;
   for (i=0;i<N-7;i+=8)
   {
      const __m256 v = _mm256_loadu_ps(x+i);
      const __m256 m = _mm256_permutevar8x32_ps(_mm256_mul_ps(c, v), rotate);
      _mm256_storeu_ps(y+i, _mm256_add_ps(v, _mm256_blend_ps(m, last, 1)));
      last = m;
   }
   _mm_store_ss(mem, _mm256_castps256_ps128(last));
   for (;i<N;i++)
   {
      const float yi = x[i] + *mem;
      *mem = -coef*x[i];
      y[i] = yi;
   }
}

/* The excitation: exc[i] = lp[i] + .7f*lp[i-1], with *filt for lp[-1] */
static void excitation_avx2(float *exc, const float *lp, float *filt)
{
   const __m256 c = _mm256_set1_ps(.7f);
   int i;
   exc[0] = lp[0] + .7f**filt;
   for (i=1;i<FRAME_SIZE;i+=8)
   {
      if (i > FRAME_SIZE-8) i = FRAME_SIZE-8;
      _mm256_storeu_ps(exc+i, _mm256_add_ps(_mm256_loadu_ps(lp+i), _mm256_mul_ps(c, _mm256_loadu_ps(lp+i-1))));
   }
   *filt = lp[FRAME_SIZE-1];
}

/* What the C does one after the other, each a chain of additions in which every one waits for the last: biquad() on the new samples y, their
   energy, the energies of the first and of the last frame in exc, and the moving energy from the first on for ener_norm. Here they wait together. */
static float lowpass_energies(float *y, float mem[2], const float *b, const float *a, const float *exc, float *ener_norm)
{
   enum { LAGS = PITCH_MAX_PERIOD-PITCH_MIN_PERIOD };
   double step[LAGS], ener1[LAGS], e;
   const float b0 = b[0]-a[0], b1 = b[1]-a[1], a0 = a[0], a1 = a[1];
   const float *last = exc + PITCH_MAX_PERIOD;
   float mem0 = mem[0], mem1 = mem[1], first = 0, ener0 = 0, energy = 0;
   int i, j = 0;
   for (i=0;i<LAGS;i+=4)
   {
      const __m256d in = _mm256_cvtps_pd(_mm_loadu_ps(exc+i+FRAME_SIZE)), out = _mm256_cvtps_pd(_mm_loadu_ps(exc+i));
      _mm256_storeu_pd(step+i, _mm256_sub_pd(_mm256_mul_pd(in, in), _mm256_mul_pd(out, out)));
   }
#define LOWPASS_STEP() do { \
      const float xi = y[i], yi = xi + mem0, mem00 = mem0; \
      mem0 = b0*xi + mem1 - a0*mem0; \
      mem1 = b1*xi + 1e-30f - a1*mem00; \
      y[i] = yi; \
      energy = energy + yi*yi; \
      ener0 = ener0 + last[i]*last[i]; } while (0)
#define ENERGY_STEP() do { ener1[j] = e; e += step[j]; j++; } while (0)
   for (i=0;i<FRAME_SIZE/2;i++)
   {
      LOWPASS_STEP();
      first = first + exc[2*i]*exc[2*i];
      first = first + exc[2*i+1]*exc[2*i+1];
   }
   e = first;
   for (;i<FRAME_SIZE-16;i++)
   {
      LOWPASS_STEP();
      ENERGY_STEP(); ENERGY_STEP(); ENERGY_STEP();
   }
   for (;i<FRAME_SIZE;i++)
   {
      LOWPASS_STEP();
      ENERGY_STEP(); ENERGY_STEP();
   }
#undef ENERGY_STEP
#undef LOWPASS_STEP
   celt_assert(j == LAGS);
   mem[0] = mem0;
   mem[1] = mem1;
   ener0 = 1 + ener0;
   for (i=0;i<LAGS;i+=4) _mm_storeu_ps(ener_norm+i, _mm256_cvtpd_ps(_mm256_add_pd(_mm256_set1_pd(ener0), _mm256_loadu_pd(ener1+i))));
   return energy;
}

/* celt_inner_prod(y, y) and (x, y) */
static void pitch_energies(const float *x, const float *y, float *yy, float *xy)
{
   float a = 0, b = 0;
   int i;
   for (i=0;i<FRAME_SIZE;i++)
   {
      a = a + y[i]*y[i];
      b = b + x[i]*y[i];
   }
   *yy = a;
   *xy = b;
}

#endif
