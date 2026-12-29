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

/* AVX2 for freq.c with the C's exact bits. Included by that file only. */
#ifndef FREQ_AVX2_H
#define FREQ_AVX2_H

#include <immintrin.h>
#include "x86/osce_math_avx2.h"
#include "x86/freq_avx2_tables.h"

/* v*sqrt(2./NB_BANDS) in double, as in the C */
static OPUS_INLINE __m128 dct_scale4(__m128 v)
{
   return _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(v), _mm256_set1_pd(sqrt(2./NB_BANDS))));
}

/* dct(), and with the other table idct(): all outputs side by side, one input after the other. out may be in */
static OPUS_INLINE void dct_bands(float *out, const float *in, const float *table)
{
   __m256 s0 = _mm256_setzero_ps(), s1 = s0;
   __m128 s2 = _mm_setzero_ps();
   int j;
   for (j=0;j<NB_BANDS;j++)
   {
      const float *t = &table[j*NB_BANDS];
      const __m256 x = _mm256_broadcast_ss(&in[j]);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(x, _mm256_loadu_ps(t)));
      s1 = _mm256_add_ps(s1, _mm256_mul_ps(x, _mm256_loadu_ps(t+8)));
      s2 = _mm_add_ps(s2, _mm_mul_ps(_mm256_castps256_ps128(x), _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(const void *)(t+16)))));
   }
   _mm_storeu_ps(out, dct_scale4(_mm256_castps256_ps128(s0)));
   _mm_storeu_ps(out+4, dct_scale4(_mm256_extractf128_ps(s0, 1)));
   _mm_storeu_ps(out+8, dct_scale4(_mm256_castps256_ps128(s1)));
   _mm_storeu_ps(out+12, dct_scale4(_mm256_extractf128_ps(s1, 1)));
   _mm_storel_epi64((__m128i *)(void *)(out+16), _mm_castps_si128(dct_scale4(s2)));
}

/* Whether four doubles within 2^-42 of the library's results settle its floats, which go to r. See osce_math_avx2.h. */
static OPUS_INLINE int freq_round4(__m128 *r, __m256d v)
{
   const __m128 hi = _mm256_cvtpd_ps(_mm256_mul_pd(v, _mm256_set1_pd(1 + OSCE_MATH_RANGE)));
   *r = _mm256_cvtpd_ps(_mm256_mul_pd(v, _mm256_set1_pd(1 - OSCE_MATH_RANGE)));
   return _mm_movemask_ps(_mm_cmpeq_ps(*r, hi)) == 15;
}

/* pow(10.f, x[i])*c[i]; the last block overlaps the one before, so out must not be x */
static void exp10_bands_avx2(float *out, const float *x, const float *c)
{
   int i, j;
   for (i=0;i<NB_BANDS;i+=4)
   {
      __m256d v;
      __m128 y, r;
      if (i > NB_BANDS-4) i = NB_BANDS-4;
      y = _mm_loadu_ps(x+i);
      v = _mm256_mul_pd(osce_exp_pd(_mm256_mul_pd(_mm256_cvtps_pd(y), _mm256_set1_pd(2.302585092994045684))), _mm256_cvtps_pd(_mm_loadu_ps(c+i)));
      if (freq_round4(&r, v) && _mm_movemask_ps(_mm_cmplt_ps(_mm_andnot_ps(_mm_set1_ps(-0.f), y), _mm_set1_ps(30.f))) == 15) _mm_storeu_ps(out+i, r);
      else for (j=i;j<i+4;j++) out[j] = pow(10.f, x[j])*c[j];
   }
}

/* log10(1e-2+E[i]) */
static void log10_bands_avx2(float *Ly, const float *E)
{
   int i, j;
   for (i=0;i<NB_BANDS;i+=4)
   {
      __m256d v;
      __m128 y, r;
      if (i > NB_BANDS-4) i = NB_BANDS-4;
      y = _mm_loadu_ps(E+i);
      v = _mm256_mul_pd(osce_log_pd(_mm256_add_pd(_mm256_set1_pd(1e-2), _mm256_cvtps_pd(y))), _mm256_set1_pd(0.43429448190325182765));
      if (freq_round4(&r, v) && _mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(y, _mm_setzero_ps()), _mm_cmplt_ps(y, _mm_set1_ps(1e30f)))) == 15) _mm_storeu_ps(Ly+i, r);
      else for (j=i;j<i+4;j++) Ly[j] = log10(1e-2+E[j]);
   }
}

/* pow(.995, i+1), as the C library gives it */

/* The sums of eight bands over n bins (a multiple of 4) from bin st[l] on for band l, each in the order of its bins */
static OPUS_INLINE __m256 band_sums8(const float *p, const unsigned char *st, const float *w, int n)
{
   __m256 s = _mm256_setzero_ps();
   int i;
   for (i=0;i<n;i+=4,w+=32)
   {
#define BAND_ROW(l) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p+st[l]+i)), _mm_loadu_ps(p+st[(l)+4]+i), 1)
      const __m256 a = BAND_ROW(0), b = BAND_ROW(1), c = BAND_ROW(2), d = BAND_ROW(3);
#undef BAND_ROW
      const __m256 e = _mm256_unpacklo_ps(a, b), f = _mm256_unpackhi_ps(a, b), g = _mm256_unpacklo_ps(c, d), h = _mm256_unpackhi_ps(c, d);
      s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_load_ps(w),    _mm256_shuffle_ps(e, g, 0x44)));
      s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_load_ps(w+8),  _mm256_shuffle_ps(e, g, 0xEE)));
      s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_load_ps(w+16), _mm256_shuffle_ps(f, h, 0x44)));
      s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_load_ps(w+24), _mm256_shuffle_ps(f, h, 0xEE)));
   }
   return s;
}

/* lpcn_compute_band_energy(), and with inverse compute_band_energy_inverse(): a band is a lane, for the C's order of additions */
static OPUS_INLINE void band_energy_avx2(float *bandE, const kiss_fft_cpx *X, const int inverse)
{
   float p[DNN_BAND_BINS];
   const float *w = dnn_band_w;
   int i;
   for (i=0;i<FREQ_SIZE-1;i+=8)
   {
      const __m256 a = _mm256_loadu_ps(&X[i].r), b = _mm256_loadu_ps(&X[i+4].r);
      const __m256 r = _mm256_shuffle_ps(a, b, 0x88), m = _mm256_shuffle_ps(a, b, 0xDD);
      const __m256 e = _mm256_add_ps(_mm256_mul_ps(r, r), _mm256_mul_ps(m, m));       /* bins 0 1 4 5 2 3 6 7 */
      _mm256_storeu_ps(p+i, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(e), 0xD8)));
   }
   for (;i<DNN_BAND_BINS;i+=8) _mm256_storeu_ps(p+i, _mm256_setzero_ps());
   if (inverse)
   {
      const __m256d one = _mm256_set1_pd(1.), tiny = _mm256_set1_pd(1e-9);
      for (i=0;i<FREQ_SIZE-1;i+=4)
         _mm_storeu_ps(p+i, _mm256_cvtpd_ps(_mm256_div_pd(one, _mm256_add_pd(_mm256_cvtps_pd(_mm_loadu_ps(p+i)), tiny))));
   }
   _mm256_storeu_ps(bandE, band_sums8(p, dnn_band_start, w, dnn_band_rows[0]));
   w += 8*dnn_band_rows[0];
   _mm256_storeu_ps(bandE+8, band_sums8(p, dnn_band_start+8, w, dnn_band_rows[1]));
   w += 8*dnn_band_rows[1];
   _mm_storel_epi64((__m128i *)(void *)(bandE+16), _mm_castps_si128(_mm256_castps256_ps128(band_sums8(p, dnn_band_start+16, w, dnn_band_rows[2]))));
   bandE[0] *= 2;
   bandE[NB_BANDS-1] *= 2;
}

/* The first values that inverse_transform() makes of the real spectrum Xr */
static void autocorr_from_spectrum(float *ac, int n, const float *Xr)
{
   kiss_fft_cpx x[WINDOW_SIZE], y[WINDOW_SIZE];
   int i;
   for (i=0;i<FREQ_SIZE;i++)
   {
      x[i].r = Xr[i];
      x[i].i = 0;
   }
   for (;i<WINDOW_SIZE;i++)
   {
      x[i].r = Xr[WINDOW_SIZE-i];
      x[i].i = -0.f;
   }
   opus_fft(&kfft, x, y, 0);
   ac[0] = WINDOW_SIZE*y[0].r;
   for (i=1;i<n;i++) ac[i] = WINDOW_SIZE*y[WINDOW_SIZE-i].r;
}

#endif
