/* Copyright (c) 2017-2018 Mozilla */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "kiss_fft.h"
#include <math.h>
#include "freq.h"
#include "pitch.h"
#include "arch.h"
#include "burg.h"
#include "os_support.h"
#ifdef OPUS_FAST
#include "arm/freq_neon.h"
#endif
#ifdef ENC_NEON_SUMS
#include "arm/burg_pair_neon.h"
#endif

#define SQUARE(x) ((x)*(x))

static const opus_int16 eband5ms[] = {
/*0  200 400 600 800  1k 1.2 1.4 1.6  2k 2.4 2.8 3.2  4k 4.8 5.6 6.8  8k*/
  0,  1,  2,  3,  4,  5,  6,  7,  8, 10, 12, 14, 16, 20, 24, 28, 34, 40
};

static const float compensation[] = {
    0.8f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 0.666667f, 0.5f, 0.5f, 0.5f, 0.333333f, 0.25f, 0.25f, 0.2f, 0.166667f, 0.173913f
};


#ifdef OPUS_X86_COPY_AVX2
#include "x86/freq_avx2.h"
#endif

#ifndef ENC_NEON_SUMS
static void compute_band_energy_inverse(float *bandE, const kiss_fft_cpx *X) {
#ifdef OPUS_X86_COPY_AVX2
  band_energy_avx2(bandE, X, 1);
#else
  int i;
  float sum[NB_BANDS] = {0};
  for (i=0;i<NB_BANDS-1;i++)
  {
    int j;
    int band_size;
    band_size = (eband5ms[i+1]-eband5ms[i])*WINDOW_SIZE_5MS;
    for (j=0;j<band_size;j++) {
      float tmp;
      float frac = (float)j/band_size;
      tmp = SQUARE(X[(eband5ms[i]*WINDOW_SIZE_5MS) + j].r);
      tmp += SQUARE(X[(eband5ms[i]*WINDOW_SIZE_5MS) + j].i);
      tmp = 1.f/(tmp + 1e-9);
      sum[i] += (1-frac)*tmp;
      sum[i+1] += frac*tmp;
    }
  }
  sum[0] *= 2;
  sum[NB_BANDS-1] *= 2;
  for (i=0;i<NB_BANDS;i++)
  {
    bandE[i] = sum[i];
  }
#endif
}
#endif

static float lpcn_lpc(
      opus_val16 *lpc, /* out: [0...p-1] LPC coefficients      */
      opus_val16 *rc,
const opus_val32 *ac,  /* in:  [0...p] autocorrelation values  */
int          p
)
{
   int i, j;
   opus_val32 r;
   opus_val32 error = ac[0];

   OPUS_CLEAR(lpc, p);
   OPUS_CLEAR(rc, p);
   if (ac[0] != 0)
   {
      for (i = 0; i < p; i++) {
         /* Sum up this iteration's reflection coefficient */
         opus_val32 rr = 0;
         for (j = 0; j < i; j++)
            rr += MULT32_32_Q31(lpc[j],ac[i - j]);
         rr += SHR32(ac[i + 1],3);
         r = -SHL32(rr,3)/error;
         rc[i] = r;
         /*  Update LPC coefficients and total error */
         lpc[i] = SHR32(r,3);
         for (j = 0; j < (i+1)>>1; j++)
         {
            opus_val32 tmp1, tmp2;
            tmp1 = lpc[j];
            tmp2 = lpc[i-1-j];
            lpc[j]     = tmp1 + MULT32_32_Q31(r,tmp2);
            lpc[i-1-j] = tmp2 + MULT32_32_Q31(r,tmp1);
         }

         error = error - MULT32_32_Q31(MULT32_32_Q31(r,r),error);
         /* Bail out once we get 30 dB gain */
         if (error<.001f*ac[0])
            break;
      }
   }
   return error;
}



void lpcn_compute_band_energy(float *bandE, const kiss_fft_cpx *X) {
#ifdef ENC_NEON_SUMS
  band_energy_neon(bandE, X);
#elif defined(OPUS_X86_COPY_AVX2)
  band_energy_avx2(bandE, X, 0);
#else
  int i;
  float sum[NB_BANDS] = {0};
  for (i=0;i<NB_BANDS-1;i++)
  {
    int j;
    int band_size;
    band_size = (eband5ms[i+1]-eband5ms[i])*WINDOW_SIZE_5MS;
    for (j=0;j<band_size;j++) {
      float tmp;
      float frac = (float)j/band_size;
      tmp = SQUARE(X[(eband5ms[i]*WINDOW_SIZE_5MS) + j].r);
      tmp += SQUARE(X[(eband5ms[i]*WINDOW_SIZE_5MS) + j].i);
      sum[i] += (1-frac)*tmp;
      sum[i+1] += frac*tmp;
    }
  }
  sum[0] *= 2;
  sum[NB_BANDS-1] *= 2;
  for (i=0;i<NB_BANDS;i++)
  {
    bandE[i] = sum[i];
  }
#endif
}

#ifdef OPUS_FAST
/* pow(.995, i+1): correctly rounded, which is what the C libraries' pow() gives for these 16 */
static const double burg_window[LPC_ORDER] = {
  0.995, 0.990025, 0.985074875, 0.980149500625,
  0.975248753121875, 0.9703725093562656, 0.9655206468094842, 0.9606930435754368,
  0.9558895783575596, 0.9511101304657719, 0.946354579813443, 0.9416228069143757,
  0.9369146928798039, 0.9322301194154049, 0.9275689688183278, 0.9229311239742362
};
#endif

#ifdef OPUS_X86_COPY_AVX2
#include "x86/burg_cepstrum_avx2.h"
#else
#ifndef ENC_NEON_SUMS
static void compute_burg_cepstrum(const float *pcm, float *burg_cepstrum, int len, int order) {
  int i;
  float burg_in[FRAME_SIZE];
  float burg_lpc[LPC_ORDER];
  float x[WINDOW_SIZE];
  float Eburg[NB_BANDS];
  float g;
  kiss_fft_cpx LPC[FREQ_SIZE];
  float Ly[NB_BANDS];
  float logMax = -2;
  float follow = -2;
  celt_assert(order <= LPC_ORDER);
  celt_assert(len <= FRAME_SIZE);
  for (i=0;i<len-1;i++) burg_in[i] = pcm[i+1] - PREEMPHASIS*pcm[i];
  g = silk_burg_analysis(burg_lpc, burg_in, 1e-3, len-1, 1, order);
  g /= len - 2*(order-1);
  OPUS_CLEAR(x, WINDOW_SIZE);
  x[0] = 1;
#ifdef OPUS_FAST
  for (i=0;i<order;i++) x[i+1] = -burg_lpc[i]*burg_window[i];
#else
  for (i=0;i<order;i++) x[i+1] = -burg_lpc[i]*pow(.995, i+1);
#endif
  forward_transform(LPC, x);
  compute_band_energy_inverse(Eburg, LPC);
  for (i=0;i<NB_BANDS;i++) Eburg[i] *= .45*g*(1.f/((float)WINDOW_SIZE*WINDOW_SIZE*WINDOW_SIZE));
  for (i=0;i<NB_BANDS;i++) {
    Ly[i] = log10(1e-2+Eburg[i]);
    Ly[i] = MAX16(logMax-8, MAX16(follow-2.5, Ly[i]));
    logMax = MAX16(logMax, Ly[i]);
    follow = MAX16(follow-2.5, Ly[i]);
  }
  dct(burg_cepstrum, Ly);
  burg_cepstrum[0] += - 4;
}

#endif

void burg_cepstral_analysis(float *ceps, const float *x) {
  int i;
#ifdef ENC_NEON_SUMS
  /* compute_burg_cepstrum() of both halves at once */
  int h;
  float burg_in[2][FRAME_SIZE/2], burg_lpc[2][LPC_ORDER], g[2];
  float power[2][WINDOW_SIZE/2], E[2*NB_BANDS], Ly[2*NB_BANDS];
  float *const pE[2] = {E, E+NB_BANDS}, *const pceps[2] = {ceps, ceps+NB_BANDS};
  const float *const ppower[2] = {power[0], power[1]}, *const pLy[2] = {Ly, Ly+NB_BANDS};
  for (h=0;h<2;h++) {
    const float *pcm = &x[h*(FRAME_SIZE/2)];
    for (i=0;i<FRAME_SIZE/2-1;i++) burg_in[h][i] = pcm[i+1] - PREEMPHASIS*pcm[i];
  }
  burg_analysis_pair_neon(burg_lpc[0], burg_lpc[1], g, burg_in[0], burg_in[1], 1e-3);
  for (h=0;h<2;h++) {
    float a[LPC_ORDER+1];
    a[0] = 1;
    for (i=0;i<LPC_ORDER;i++) a[i+1] = -burg_lpc[h][i]*burg_window[i];
    lpc_inverse_power_neon(power[h], a);
  }
  tri_bands_neon(pE, ppower, 2);
  for (h=0;h<2;h++) {
    g[h] /= FRAME_SIZE/2 - 2*(LPC_ORDER-1);
    for (i=0;i<NB_BANDS;i++) pE[h][i] *= .45*g[h]*(1.f/((float)WINDOW_SIZE*WINDOW_SIZE*WINDOW_SIZE));
  }
  burg_log10_neon(Ly, E);
  burg_limit_neon(Ly, Ly+NB_BANDS);
  dct_neon(pceps, pLy, 2);
  for (h=0;h<2;h++) ceps[h*NB_BANDS] += - 4;
#else
  compute_burg_cepstrum(x,                &ceps[0       ], FRAME_SIZE/2, LPC_ORDER);
  compute_burg_cepstrum(&x[FRAME_SIZE/2], &ceps[NB_BANDS], FRAME_SIZE/2, LPC_ORDER);
#endif
  for (i=0;i<NB_BANDS;i++) {
    float c0, c1;
    c0 = ceps[i];
    c1 = ceps[NB_BANDS+i];
    ceps[i         ] = .5*(c0+c1);
    ceps[NB_BANDS+i] = (c0-c1);
  }
}
#endif


#ifndef ENC_NEON
static void interp_band_gain(float *g, const float *bandE) {
  int i;
  memset(g, 0, FREQ_SIZE);
  for (i=0;i<NB_BANDS-1;i++)
  {
    int j;
    int band_size;
    band_size = (eband5ms[i+1]-eband5ms[i])*WINDOW_SIZE_5MS;
    for (j=0;j<band_size;j++) {
      float frac = (float)j/band_size;
      g[(eband5ms[i]*WINDOW_SIZE_5MS) + j] = (1-frac)*bandE[i] + frac*bandE[i+1];
    }
  }
}
#endif


void dct(float *out, const float *in) {
#ifdef ENC_NEON_SUMS
  dct_neon(&out, &in, 1);
#elif defined(OPUS_X86_COPY_AVX2)
  dct_bands(out, in, dct_table);
#else
  int i;
  for (i=0;i<NB_BANDS;i++) {
    int j;
    float sum = 0;
    for (j=0;j<NB_BANDS;j++) {
      sum += in[j] * dct_table[j*NB_BANDS + i];
    }
    out[i] = sum*sqrt(2./NB_BANDS);
  }
#endif
}

#ifndef ENC_NEON_SUMS
static void idct(float *out, const float *in) {
#ifdef OPUS_X86_COPY_AVX2
  dct_bands(out, in, idct_table);
#else
  int i;
  for (i=0;i<NB_BANDS;i++) {
    int j;
    float sum = 0;
    for (j=0;j<NB_BANDS;j++) {
      sum += in[j] * dct_table[i*NB_BANDS + j];
    }
    out[i] = sum*sqrt(2./NB_BANDS);
  }
#endif
}
#endif

void forward_transform(kiss_fft_cpx *out, const float *in) {
#ifdef ENC_NEON
  forward_transform_neon(out, in);
#else
  int i;
  kiss_fft_cpx x[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  for (i=0;i<WINDOW_SIZE;i++) {
    x[i].r = in[i];
    x[i].i = 0;
  }
  opus_fft(&kfft, x, y, 0);
  for (i=0;i<FREQ_SIZE;i++) {
    out[i] = y[i];
  }
#endif
}

#if !defined(ENC_NEON) && !defined(OPUS_X86_COPY_AVX2) /* see autocorr_from_spectrum() */
static void inverse_transform(float *out, const kiss_fft_cpx *in) {
  int i;
  kiss_fft_cpx x[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  for (i=0;i<FREQ_SIZE;i++) {
    x[i] = in[i];
  }
  for (;i<WINDOW_SIZE;i++) {
    x[i].r = x[WINDOW_SIZE - i].r;
    x[i].i = -x[WINDOW_SIZE - i].i;
  }
  opus_fft(&kfft, x, y, 0);
  /* output in reverse order for IFFT. */
  out[0] = WINDOW_SIZE*y[0].r;
  for (i=1;i<WINDOW_SIZE;i++) {
    out[i] = WINDOW_SIZE*y[WINDOW_SIZE - i].r;
  }
}
#endif

#ifdef OPUS_FAST
static void autocorr_from_bands(float *ac, const float *Ex)
{
   int i;
#else
static float lpc_from_bands(float *lpc, const float *Ex)
{
   int i;
   float e;
   float ac[LPC_ORDER+1];
   float rc[LPC_ORDER];
#endif
#ifdef ENC_NEON
   lpc_autocorr_neon(ac, Ex);
#else
   float Xr[FREQ_SIZE];
#ifndef OPUS_X86_COPY_AVX2
   kiss_fft_cpx X_auto[FREQ_SIZE];
   float x_auto[WINDOW_SIZE];
#endif
   interp_band_gain(Xr, Ex);
   Xr[FREQ_SIZE-1] = 0;
#ifdef OPUS_X86_COPY_AVX2
   autocorr_from_spectrum(ac, LPC_ORDER+1, Xr);
#else
   OPUS_CLEAR(X_auto, FREQ_SIZE);
   for (i=0;i<FREQ_SIZE;i++) X_auto[i].r = Xr[i];
   inverse_transform(x_auto, X_auto);
   for (i=0;i<LPC_ORDER+1;i++) ac[i] = x_auto[i];
#endif
#endif

   /* -40 dB noise floor. */
   ac[0] += ac[0]*1e-4 + 320/12/38.;
   /* Lag windowing. */
   for (i=1;i<LPC_ORDER+1;i++) ac[i] *= (1 - 6e-5*i*i);
#ifdef OPUS_FAST
}

static float lpc_from_bands(float *lpc, const float *Ex)
{
   float e;
   float ac[LPC_ORDER+1];
   float rc[LPC_ORDER];
   autocorr_from_bands(ac, Ex);
#endif
   e = lpcn_lpc(lpc, rc, ac, LPC_ORDER);
   return e;
}

void lpc_weighting(float *lpc, float gamma)
{
  int i;
  float gamma_i = gamma;
  for (i = 0; i < LPC_ORDER; i++)
  {
    lpc[i] *= gamma_i;
    gamma_i *= gamma;
  }
}

float lpc_from_cepstrum(float *lpc, const float *cepstrum)
{
#ifdef OPUS_FAST
   float Ex[NB_BANDS];
   float tmp[NB_BANDS];
#ifndef ENC_NEON_SUMS
   int i;
#endif
   OPUS_COPY(tmp, cepstrum, NB_BANDS);
#else
   int i;
   float Ex[NB_BANDS];
   float tmp[NB_BANDS];
   OPUS_COPY(tmp, cepstrum, NB_BANDS);
#endif
   tmp[0] += 4;
#ifdef ENC_NEON_SUMS
   {
      float *out = Ex;
      const float *in = tmp;
      idct_exp10_neon(&out, &in, compensation, 1);
   }
#elif defined(OPUS_X86_COPY_AVX2)
   idct(tmp, tmp);
   exp10_bands_avx2(Ex, tmp, compensation);
#else
   idct(Ex, tmp);
   for (i=0;i<NB_BANDS;i++) Ex[i] = pow(10.f, Ex[i])*compensation[i];
#endif
   return lpc_from_bands(lpc, Ex);
#ifdef OPUS_FAST
}

#ifdef OPUS_X86_COPY_AVX2
/* lpc_from_cepstrum() for two. lpcn_lpc() waits for each of its additions and divisions, so here it does two at once: every lane has the
   C's operations in the C's order. A lane that is done is put away, and what the rest of the loop makes of it is not used. */
void lpc_from_two_cepstra(float *lpc0, float *lpc1, const float *cepstrum0, const float *cepstrum1)
{
   float *const lpc[2] = {lpc0, lpc1};
   const float *const cepstrum[2] = {cepstrum0, cepstrum1};
   float ac[2][LPC_ORDER+1];
   __m128 a[LPC_ORDER+1], l[LPC_ORDER], error, least;
   int i, j, k, left = 0;
   for (k=0;k<2;k++) {
      float Ex[NB_BANDS];
      float tmp[NB_BANDS];
      float Xr[FREQ_SIZE];
      OPUS_COPY(tmp, cepstrum[k], NB_BANDS);
      tmp[0] += 4;
      idct(tmp, tmp);
      exp10_bands_avx2(Ex, tmp, compensation);
      interp_band_gain(Xr, Ex);
      Xr[FREQ_SIZE-1] = 0;
      autocorr_from_spectrum(ac[k], LPC_ORDER+1, Xr);
      ac[k][0] += ac[k][0]*1e-4 + 320/12/38.;
      for (i=1;i<LPC_ORDER+1;i++) ac[k][i] *= (1 - 6e-5*i*i);
      OPUS_CLEAR(lpc[k], LPC_ORDER);
      if (ac[k][0] != 0) left |= 1<<k;
   }
   for (i=0;i<LPC_ORDER+1;i++) a[i] = _mm_setr_ps(ac[0][i], ac[1][i], ac[0][i], ac[1][i]);
   for (i=0;i<LPC_ORDER;i++) l[i] = _mm_setzero_ps();
   error = a[0];
   least = _mm_mul_ps(_mm_set1_ps(.001f), a[0]);
   for (i=0;i<LPC_ORDER && left;i++) {
      __m128 r, rr = _mm_setzero_ps();
      int done;
      for (j=0;j<i;j++) rr = _mm_add_ps(rr, _mm_mul_ps(l[j], a[i-j]));
      rr = _mm_add_ps(rr, a[i+1]);
      r = _mm_div_ps(_mm_xor_ps(rr, _mm_set1_ps(-0.f)), error);
      l[i] = r;
      for (j=0;j<(i+1)>>1;j++) {
         const __m128 t1 = l[j], t2 = l[i-1-j];
         l[j]     = _mm_add_ps(t1, _mm_mul_ps(r, t2));
         l[i-1-j] = _mm_add_ps(t2, _mm_mul_ps(r, t1));
      }
      error = _mm_sub_ps(error, _mm_mul_ps(_mm_mul_ps(r, r), error));
      done = left & (i==LPC_ORDER-1 ? 3 : _mm_movemask_ps(_mm_cmplt_ps(error, least)));
      for (k=0;k<2;k++) if (done>>k&1) for (j=0;j<=i;j++) lpc[k][j] = ((const float *)&l[j])[k];
      left &= ~done;
   }
}
#else
/* lpc_from_cepstrum() for two frames */
void lpc_from_two_cepstra(float *lpc0, float *lpc1, const float *cepstrum0, const float *cepstrum1)
{
#ifdef ENC_NEON_SUMS
   float Ex[2][NB_BANDS], tmp[2][NB_BANDS], ac[2][LPC_ORDER+1];
   float *const out[2] = {Ex[0], Ex[1]};
   const float *const in[2] = {tmp[0], tmp[1]};
   OPUS_COPY(tmp[0], cepstrum0, NB_BANDS);
   OPUS_COPY(tmp[1], cepstrum1, NB_BANDS);
   tmp[0][0] += 4;
   tmp[1][0] += 4;
   idct_exp10_neon(out, in, compensation, 2);
   autocorr_from_bands(ac[0], Ex[0]);
   autocorr_from_bands(ac[1], Ex[1]);
   lpc_two_neon(lpc0, lpc1, ac[0], ac[1]);
#else
   lpc_from_cepstrum(lpc0, cepstrum0);
   lpc_from_cepstrum(lpc1, cepstrum1);
#endif
}
#endif

/* y = the windowed x, which stays as it is */
void apply_window(float *y, const float *x) {
  int i;
  for (i=0;i<OVERLAP_SIZE;i++) {
    y[i] = x[i]*half_window[i];
    y[WINDOW_SIZE - 1 - i] = x[WINDOW_SIZE - 1 - i]*half_window[i];
#else
}

void apply_window(float *x) {
  int i;
  for (i=0;i<OVERLAP_SIZE;i++) {
    x[i] *= half_window[i];
    x[WINDOW_SIZE - 1 - i] *= half_window[i];
#endif
  }
}
