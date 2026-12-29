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

/* silk_burg_analysis() of burg.c for the two half frames of burg_cepstral_analysis() at once, with the C's exact
 * bits. Included by freq.c only, which uses it where ENC_NEON_SUMS is defined.
 *
 * Every vector holds the same value of both halves. The recursion is a chain of ordered sums that leaves most of the vector
 * units idle, so the second half costs next to nothing. The products of two samples are exact in double, so in the
 * correlations only the order of the additions counts, and it is the C's. In the recursion each vfmaq/vfmsq is a multiply-add
 * that gcc fuses in the C, and each bp_round() a product that it does not. */
#ifndef BURG_PAIR_NEON_H
#define BURG_PAIR_NEON_H

#define BP_LEN 79       /* samples of a half */
#define BP_ORDER 16
#define BP_COND_FAC 1e-5f

static OPUS_INLINE float64x2_t bp_round(float64x2_t a) { __asm__("" : "+w"(a)); return a; }
/* a - b*c; vfmsq_f64() turns into a negation outside the loop, which the recursion would have to wait for */
static OPUS_INLINE float64x2_t bp_fmls(float64x2_t a, float64x2_t b, float64x2_t c)
{
   __asm__("fmls %0.2d, %1.2d, %2.2d" : "+w"(a) : "w"(b), "w"(c));
   return a;
}

/* r + the products of p0..p3 with a..d, four at a time like silk_inner_product_FLP() */
#define BP_GROUP(r, a, b, c, d) \
   r = vaddq_f64(r, vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(p1, b), p0, a), p2, c), p3, d))

/* x = samples as double, c[n] = correlation at lag n. The four lags l..l+3 have the same number of whole groups. */
static void bp_correlation(float64x2_t *c, float64x2_t *x, const float *x0, const float *x1)
{
   int i, l;
   for (i=0;i<BP_LEN-3;i+=4)
   {
      const float32x4x2_t z = vzipq_f32(vld1q_f32(&x0[i]), vld1q_f32(&x1[i]));
      x[i] = vcvt_f64_f32(vget_low_f32(z.val[0]));
      x[i+1] = vcvt_high_f64_f32(z.val[0]);
      x[i+2] = vcvt_f64_f32(vget_low_f32(z.val[1]));
      x[i+3] = vcvt_high_f64_f32(z.val[1]);
   }
   for (;i<BP_LEN;i++) x[i] = vcombine_f64(vdup_n_f64(x0[i]), vdup_n_f64(x1[i]));
   for (l=0;l<BP_ORDER;l+=4)
   {
      const float64x2_t *y = &x[l];
      float64x2_t r0 = vdupq_n_f64(0), r1 = r0, r2 = r0, r3 = r0, y0 = y[0], y1 = y[1], y2 = y[2];
      for (i=0;i<BP_LEN-l-3;i+=4)
      {
         const float64x2_t p0 = x[i], p1 = x[i+1], p2 = x[i+2], p3 = x[i+3];
         const float64x2_t y3 = y[i+3], y4 = y[i+4], y5 = y[i+5], y6 = y[i+6];
         BP_GROUP(r0, y0, y1, y2, y3);
         BP_GROUP(r1, y1, y2, y3, y4);
         BP_GROUP(r2, y2, y3, y4, y5);
         BP_GROUP(r3, y3, y4, y5, y6);
         y0 = y4; y1 = y5; y2 = y6;
      }
      /* three samples are left for lag l, two for l+1, one for l+2 */
      c[l] = vfmaq_f64(vfmaq_f64(vfmaq_f64(r0, x[i], y0), x[i+1], y1), x[i+2], y2);
      c[l+1] = vfmaq_f64(vfmaq_f64(r1, x[i], y1), x[i+1], y2);
      c[l+2] = vfmaq_f64(r2, x[i], y2);
      c[l+3] = r3;
   }
   {
      const float64x2_t *y = &x[BP_ORDER];
      float64x2_t r = vdupq_n_f64(0);
      for (i=0;i<BP_LEN-BP_ORDER-3;i+=4)
      {
         const float64x2_t p0 = x[i], p1 = x[i+1], p2 = x[i+2], p3 = x[i+3];
         BP_GROUP(r, y[i], y[i+1], y[i+2], y[i+3]);
      }
      for (;i<BP_LEN-BP_ORDER;i++) r = vfmaq_f64(r, x[i], y[i]);
      c[BP_ORDER] = r;
   }
}

/* The halves in the mask "now" have reached the maximum gain at order n: corrects their reflection coefficient and stores their
 * final coefficients. Apart, so that the recursion keeps its values in registers. */
static __attribute__((noinline)) float64x2_t bp_max_gain(float64x2_t *Af_out, const float64x2_t *Af, float64x2_t rc, float64x2_t num,
      float64x2_t invGain, float64x2_t minInvGain, uint64x2_t now, int n)
{
   int k;
   float64x2_t r = vsqrtq_f64(vsubq_f64(vdupq_n_f64(1), vdivq_f64(minInvGain, invGain)));
   r = vbslq_f64(vcgtzq_f64(num), vnegq_f64(r), r);
   rc = vbslq_f64(now, r, rc);
   for (k=0;k<BP_ORDER;k++)
   {
      const float64x2_t a = k < n ? vfmaq_f64(Af[k], rc, Af[n-1-k]) : k == n ? rc : vdupq_n_f64(0);
      Af_out[k] = vbslq_f64(now, a, Af_out[k]);
   }
   return rc;
}

/* The recursion. x = samples as double, c = their correlations, CA0 = CAf[0] and CAb[0]. Returns the mask of the halves that
 * reached the maximum gain; CAf_out is only meant for the others. A half that is done goes along until the other one is, and
 * nobody looks at its values. */
static uint64x2_t bp_recursion(float64x2_t *Af_out, float64x2_t *CAf_out, const float *x0, const float *x1, const float64x2_t *x,
      const float64x2_t *c, float64x2_t CA0, float64x2_t minInvGain)
{
   float64x2_t Af_buf[2][BP_ORDER], CA_buf[2][2*(BP_ORDER+1)];
   float64x2_t C_row[2*BP_ORDER];      /* C_first_row[15-k], C_last_row[15-k] */
   float64x2_t xe[2*(BP_ORDER+1)];     /* x[16-k], x[BP_LEN-17+k] */
   float ends[4*(BP_ORDER+1)];         /* x[k], x[BP_LEN-1-k] */
   float64x2_t *Af = Af_buf[0], *Af_new = Af_buf[1], *CA = CA_buf[0] /* CAf[k], CAb[k] */, *CA_new = CA_buf[1], *tmp;
   float64x2_t invGain = vdupq_n_f64(1), rc = vdupq_n_f64(0);
   uint64x2_t done = vdupq_n_u64(0);
   int k, n;

   for (k=0;k<=BP_ORDER;k++)
   {
      ends[4*k] = x0[k]; ends[4*k+1] = x1[k];
      ends[4*k+2] = x0[BP_LEN-1-k]; ends[4*k+3] = x1[BP_LEN-1-k];
      xe[2*(BP_ORDER-k)] = x[k]; xe[2*(BP_ORDER-k)+1] = x[BP_LEN-1-k];
   }
   for (k=0;k<BP_ORDER;k++) C_row[2*(BP_ORDER-1-k)] = C_row[2*(BP_ORDER-1-k)+1] = c[k+1];
   CA[0] = CA[1] = CA0;
   for (n=0;n<BP_ORDER;n++)
   {
      const float64x2_t *xn = &xe[2*(BP_ORDER-n)];
      float64x2_t *C = &C_row[2*(BP_ORDER-n)];
      const float32x4_t e = vld1q_f32(&ends[4*n]);
      float64x2_t tf = xn[0], tb = xn[1], next_f = C[-2], next_b = C[-1], f, b, nrg_f, nrg_b, num, gain;
      uint64x2_t now;

      /* The AR coefficients with the last reflection coefficient, tmp1 and tmp2, the update of the first and the last row of the
         correlation matrix, and with it CAf[n+1] and CAb[n+1] */
      for (k=0;k<n;k++)
      {
         const float32x4_t p = vmulq_f32(e, vld1q_f32(&ends[4*k]));
         const float64x2_t first = vsubq_f64(C[2*k], vcvt_f64_f32(vget_low_f32(p)));
         const float64x2_t last = vsubq_f64(C[2*k+1], vcvt_high_f64_f32(p));
         const float64x2_t a = k < n-1 ? vfmaq_f64(Af[k], rc, Af[n-2-k]) : rc;
         Af_new[k] = a;
         C[2*k] = first;
         C[2*k+1] = last;
         tf = vfmaq_f64(tf, xn[2*k+2], a);
         tb = vfmaq_f64(tb, xn[2*k+3], a);
         next_f = vfmaq_f64(next_f, last, a);
         next_b = vfmaq_f64(next_b, first, a);
      }
      tmp = Af; Af = Af_new; Af_new = tmp;

      /* C * Af and C * flipud(Af), first with the last reflection coefficient, then with the samples of this order */
      f = CA[0];
      b = CA[1];
      if (n > 0) { f = vfmaq_f64(f, rc, CA[2*n+1]); b = vfmaq_f64(b, rc, CA[2*n]); }
      CA_new[0] = nrg_f = bp_fmls(f, tf, xn[0]);
      CA_new[1] = nrg_b = bp_fmls(b, tb, xn[1]);
      for (k=1;k<=n;k++)
      {
         f = bp_fmls(vfmaq_f64(CA[2*k], rc, CA[2*(n-k)+1]), tf, xn[2*k]);
         b = bp_fmls(vfmaq_f64(CA[2*k+1], rc, CA[2*(n-k)]), tb, xn[2*k+1]);
         CA_new[2*k] = f;
         CA_new[2*k+1] = b;
         nrg_f = vfmaq_f64(nrg_f, f, Af[k-1]);
         nrg_b = vfmaq_f64(nrg_b, b, Af[k-1]);
      }
      num = next_b;
      for (k=0;k<n;k++) num = vfmaq_f64(num, CA_new[2*(n-k)+1], Af[k]);
      CA_new[2*n+2] = next_f;
      CA_new[2*n+3] = next_b;
      tmp = CA; CA = CA_new; CA_new = tmp;

      /* The next reflection coefficient and the inverse prediction gain */
      rc = vdivq_f64(vmulq_n_f64(num, -2.0), vaddq_f64(nrg_f, nrg_b));
      gain = vmulq_f64(invGain, vfmsq_f64(vdupq_n_f64(1), rc, rc));
      now = vbicq_u64(vcleq_f64(gain, minInvGain), done);
      if (vmaxvq_u32(vreinterpretq_u32_u64(now)))
      {
         rc = bp_max_gain(Af_out, Af, rc, num, invGain, minInvGain, now, n);
         done = vorrq_u64(done, now);
         if (vminvq_u32(vreinterpretq_u32_u64(done))) return done;
      }
      invGain = gain;
   }
   for (k=0;k<BP_ORDER;k++)
   {
      const float64x2_t a = k < BP_ORDER-1 ? vfmaq_f64(Af[k], rc, Af[BP_ORDER-2-k]) : rc;
      Af_out[k] = vbslq_f64(done, Af_out[k], a);
   }
   for (k=0;k<=BP_ORDER;k++) CAf_out[k] = vfmaq_f64(CA[2*k], rc, CA[2*(BP_ORDER-k)+1]);
   return done;
}

/* A0, A1 = prediction coefficients of the halves x0 and x1, g = their residual energies */
static void burg_analysis_pair_neon(float *A0, float *A1, float *g, const float *x0, const float *x1, float minInvGain)
{
   float64x2_t x[BP_LEN], c[BP_ORDER+1], Af[BP_ORDER], CAf[BP_ORDER+1];
   float64x2_t cond, nrg, nrg_max, sum = vdupq_n_f64(1), head = vdupq_n_f64(0);
   float32x2_t nrg32;
   uint64x2_t max_gain;
   int k;
   bp_correlation(c, x, x0, x1);
   cond = bp_round(vmulq_n_f64(c[0], BP_COND_FAC));
   for (k=0;k<BP_ORDER;k++) Af[k] = vdupq_n_f64(0);
   for (k=0;k<=BP_ORDER;k++) CAf[k] = vdupq_n_f64(0);
   max_gain = bp_recursion(Af, CAf, x0, x1, x, c, vaddq_f64(vaddq_f64(c[0], cond), vdupq_n_f64(1e-9f)), vdupq_n_f64(minInvGain));
   nrg = CAf[0];
   for (k=0;k<BP_ORDER;k++)
   {
      const float32x2_t a = vneg_f32(vcvt_f32_f64(Af[k]));
      nrg = vfmaq_f64(nrg, CAf[k+1], Af[k]);
      sum = vfmaq_f64(sum, Af[k], Af[k]);
      vst1_lane_f32(&A0[k], a, 0);
      vst1_lane_f32(&A1[k], a, 1);
   }
   nrg = vsubq_f64(nrg, bp_round(vmulq_f64(cond, sum)));
   /* at the maximum gain: the energy without the preceding samples, times the gain */
   for (k=0;k<BP_ORDER;k+=4)
   {
      const float64x2_t p0 = x[k], p1 = x[k+1], p2 = x[k+2], p3 = x[k+3];
      BP_GROUP(head, p0, p1, p2, p3);
   }
   nrg_max = vmulq_n_f64(vsubq_f64(c[0], head), minInvGain);
   nrg32 = vcvt_f32_f64(vbslq_f64(max_gain, nrg_max, nrg));
   vst1_f32(g, vbsl_f32(vcltz_f32(nrg32), vdup_n_f32(0), nrg32));
}

#endif
