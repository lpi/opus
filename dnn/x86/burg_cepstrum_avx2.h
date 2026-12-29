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

/* burg_cepstral_analysis() for many frames at once, included by dnn/freq.c.
 *
 * At the start of a gap lpcnet_plc_conceal() analyses about fourteen frames, two halves each, and none waits for another. The recursion of
 * silk_burg_analysis() is a chain of long sums, slow for one half alone; here a register has the same value of 4 halves, or 8 in the AVX-512
 * copy, and the code is the C's, operation by operation: float products where the C has them, doubles elsewhere.
 */
#ifndef BURG_CEPSTRUM_AVX2_H
#define BURG_CEPSTRUM_AVX2_H

#define BURG_LEN   (FRAME_SIZE/2 - 1)       /* samples of a half, after the preemphasis */
#define BURG_COND  1e-5f                    /* FIND_LPC_COND_FAC */

#ifdef OPUS_X86_COPY_AVX512
#define BURG_LANES 8
typedef __m512d burg_pd;
typedef __m256  burg_ps;
#define BURG_SET(a) _mm512_set1_pd(a)
#else
#define BURG_LANES 4
typedef __m256d burg_pd;
typedef __m128  burg_ps;
#define BURG_SET(a) _mm256_set1_pd(a)
#endif
typedef union { burg_pd v; __m256d q[BURG_LANES/4]; double d[BURG_LANES]; } burg_lanes;
#define BURG_CVT(a) __builtin_convertvector(a, burg_pd)

/* sum of x[i]*y[i], four products added up at a time as in the C */
static OPUS_INLINE burg_pd burg_sum(const burg_pd *x, const burg_pd *y, int n)
{
   burg_pd r = BURG_SET(0);
   int i;
   for (i=0;i<n-3;i+=4) r += x[i]*y[i] + x[i+1]*y[i+1] + x[i+2]*y[i+2] + x[i+3]*y[i+3];
   for (;i<n;i++) r += x[i]*y[i];
   return r;
}

/* silk_burg_analysis(lpc[l], x[l], 1e-3, BURG_LEN, 1, LPC_ORDER) for each lane; x[l] has one value more, of any kind. Returns the energies in g. */
static void burg_analysis_lanes(float lpc[BURG_LANES][LPC_ORDER], float g[BURG_LANES], const float x[BURG_LANES][BURG_LEN+1])
{
   const double min_gain = (float)1e-3;
   const burg_pd one = BURG_SET(1.0);
   burg_ps s[BURG_LEN+1];                   /* the signal as floats and as doubles */
   burg_pd d[BURG_LEN+1];
   burg_pd first[LPC_ORDER], last[LPC_ORDER], CAf[LPC_ORDER+1], CAb[LPC_ORDER+1], Af[LPC_ORDER];
   burg_pd C0, inv = one, nrg_f, tmp;
   burg_lanes e;
   int i, k, l, n, done = 0;

   for (i=0;i<BURG_LEN+1;i+=4) for (l=0;l<BURG_LANES;l+=4)
   {
      __m128 a0 = _mm_loadu_ps(&x[l][i]), a1 = _mm_loadu_ps(&x[l+1][i]), a2 = _mm_loadu_ps(&x[l+2][i]), a3 = _mm_loadu_ps(&x[l+3][i]);
      _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
      _mm_storeu_ps((float *)&s[i] + l, a0);
      _mm_storeu_ps((float *)&s[i+1] + l, a1);
      _mm_storeu_ps((float *)&s[i+2] + l, a2);
      _mm_storeu_ps((float *)&s[i+3] + l, a3);
   }
   for (i=0;i<BURG_LEN+1;i++) d[i] = BURG_CVT(s[i]);

   C0 = burg_sum(d, d, BURG_LEN);
   for (n=1;n<LPC_ORDER+1;n++) first[n-1] = last[n-1] = BURG_SET(0) + burg_sum(d, d+n, BURG_LEN-n);
   CAb[0] = CAf[0] = C0 + BURG_SET(BURG_COND)*C0 + BURG_SET(1e-9f);
   for (n=0;n<LPC_ORDER;n++)
   {
      const burg_ps *const sb = &s[BURG_LEN-n], *const sf = &s[n];
      const burg_pd *const db = &d[BURG_LEN-n], *const df = &d[n];
      burg_pd t1 = df[0], t2 = db[-1], num, nrg_b, rc;
      int hit = 0;
      for (k=0;k<n;k++)
      {
         first[k] -= BURG_CVT(sf[0]*sf[-k-1]);
         last[k]  -= BURG_CVT(sb[-1]*sb[k]);
         t1 += df[-k-1]*Af[k];
         t2 += db[k]*Af[k];
      }
      for (k=0;k<=n;k++)
      {
         CAf[k] -= t1*df[-k];
         CAb[k] -= t2*db[k-1];
      }
      t1 = first[n];
      t2 = last[n];
      for (k=0;k<n;k++)
      {
         t1 += last[n-k-1]*Af[k];
         t2 += first[n-k-1]*Af[k];
      }
      CAf[n+1] = t1;
      CAb[n+1] = t2;
      num = t2;
      nrg_b = CAb[0];
      nrg_f = CAf[0];
      for (k=0;k<n;k++)
      {
         num   += CAb[n-k]*Af[k];
         nrg_b += CAb[k+1]*Af[k];
         nrg_f += CAf[k+1]*Af[k];
      }
      rc = BURG_SET(-2.0)*num/(nrg_f + nrg_b);
      tmp = inv*(one - rc*rc);
      e.v = tmp;
      for (l=0;l<BURG_LANES;l+=4) hit |= _mm256_movemask_pd(_mm256_cmp_pd(e.q[l/4], _mm256_set1_pd(min_gain), _CMP_LE_OQ)) << l;
      hit &= ~done;
      if (hit)
      {
         /* maximum prediction gain: these lanes end here, with a coefficient that hits it exactly */
         burg_lanes r, v, u;
         r.v = rc; v.v = inv; u.v = num;
         for (l=0;l<BURG_LANES;l++) if (hit >> l & 1)
         {
            r.d[l] = sqrt(1.0 - min_gain/v.d[l]);
            if (u.d[l] > 0) r.d[l] = -r.d[l];
         }
         rc = r.v;
      }
      inv = tmp;
      for (k=0;k<(n+1)>>1;k++)
      {
         t1 = Af[k];
         t2 = Af[n-k-1];
         Af[k]     = t1 + rc*t2;
         Af[n-k-1] = t2 + rc*t1;
      }
      Af[n] = rc;
      if (hit)
      {
         burg_lanes c;
         c.v = C0 - burg_sum(d, d, LPC_ORDER);
         for (k=0;k<LPC_ORDER;k++)
         {
            if (k <= n) e.v = Af[k];
            else e.v = BURG_SET(0);
            for (l=0;l<BURG_LANES;l++) if (hit >> l & 1) lpc[l][k] = (float)-e.d[l];
         }
         for (l=0;l<BURG_LANES;l++) if (hit >> l & 1) g[l] = MAX32(0, (float)(c.d[l]*min_gain));
         done |= hit;
         if (done == (1 << BURG_LANES) - 1) return;
      }
      for (k=0;k<=n+1;k++)
      {
         t1 = CAf[k];
         CAf[k]     += rc*CAb[n-k+1];
         CAb[n-k+1] += rc*t1;
      }
   }
   nrg_f = CAf[0];
   tmp = one;
   for (k=0;k<LPC_ORDER;k++)
   {
      nrg_f += CAf[k+1]*Af[k];
      tmp   += Af[k]*Af[k];
      e.v = Af[k];
      for (l=0;l<BURG_LANES;l++) if (!(done >> l & 1)) lpc[l][k] = (float)-e.d[l];
   }
   e.v = nrg_f - BURG_SET(BURG_COND)*C0*tmp;
   for (l=0;l<BURG_LANES;l++) if (!(done >> l & 1)) g[l] = MAX32(0, (float)e.d[l]);
}

/* compute_burg_cepstrum() after its call of silk_burg_analysis() */
static void burg_cepstrum(float *ceps, const float *lpc, float g)
{
   float x[WINDOW_SIZE], E[NB_BANDS], Ly[NB_BANDS], logMax = -2, follow = -2;
   kiss_fft_cpx X[FREQ_SIZE];
   int i;
   g /= FRAME_SIZE/2 - 2*(LPC_ORDER-1);
   OPUS_CLEAR(x, WINDOW_SIZE);
   x[0] = 1;
   for (i=0;i<LPC_ORDER;i++) x[i+1] = -lpc[i]*burg_window[i];
   forward_transform(X, x);
   compute_band_energy_inverse(E, X);
   for (i=0;i<NB_BANDS;i++) E[i] *= .45*g*(1.f/((float)WINDOW_SIZE*WINDOW_SIZE*WINDOW_SIZE));
   log10_bands_avx2(Ly, E);
   for (i=0;i<NB_BANDS;i++)
   {
      Ly[i] = MAX16(logMax-8, MAX16(follow-2.5, Ly[i]));
      logMax = MAX16(logMax, Ly[i]);
      follow = MAX16(follow-2.5, Ly[i]);
   }
   dct(ceps, Ly);
   ceps[0] += - 4;
}

/* burg_cepstral_analysis() of n frames of x to ceps, ceps + stride .. */
void burg_cepstral_frames(float *ceps, int stride, const float *x, int n)
{
   int i, k, l;
   for (k=0;k<2*n;k+=BURG_LANES)
   {
      float in[BURG_LANES][BURG_LEN+1], lpc[BURG_LANES][LPC_ORDER], g[BURG_LANES];
      for (l=0;l<BURG_LANES;l++)
      {
         /* past the last one: that again */
         const float *p = x + IMIN(k+l, 2*n-1)*(FRAME_SIZE/2);
         for (i=0;i<BURG_LEN;i++) in[l][i] = p[i+1] - PREEMPHASIS*p[i];
         in[l][BURG_LEN] = 0;
      }
      burg_analysis_lanes(lpc, g, (const float (*)[BURG_LEN+1])in);
      for (l=0;l<BURG_LANES && k+l<2*n;l++) burg_cepstrum(&ceps[(k+l)/2*stride + (k+l)%2*NB_BANDS], lpc[l], g[l]);
   }
   for (k=0;k<n;k++,ceps+=stride)
   {
      for (i=0;i<NB_BANDS;i++)
      {
         const float c0 = ceps[i], c1 = ceps[NB_BANDS+i];
         ceps[i         ] = .5*(c0+c1);
         ceps[NB_BANDS+i] = (c0-c1);
      }
   }
}

void burg_cepstral_analysis(float *ceps, const float *x)
{
   burg_cepstral_frames(ceps, 0, x, 1);
}

#endif
