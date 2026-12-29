/* Copyright (c) 2026 Li Pi */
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

/* four of (float)(k * f(x)) for f = log, exp, sin and float x: the C library's result without its call.
 *
 * The sums here are within 2^-42 of the true value (polynomials fitted to better than 2^-43), and any library's double is within
 * 2^-52. So if both ends of a range of 2^-42 round to the same float, the library's value rounds to it too. If not, about once in
 * 50000, or if x is out of range, the library is called. All floats were compared with musl's and macOS's functions.
 */
#ifndef OSCE_MATH_NEON_H
#define OSCE_MATH_NEON_H

#include <math.h>
#include <arm_neon.h>
#include "opus_defines.h"

/* x > 0, normal */
static OPUS_INLINE float64x2_t osce_log_pd(float64x2_t x)
{
   static const double c[5] = {0.66666666667375452, 0.39999998796848674, 0.2857175463573276, 0.22191394493175057, 0.19362776836747533};
   /* x = 2^k m, sqrt(1/2) <= m < sqrt(2); log m = 2s + s^3 P(s^2), s = (m-1)/(m+1) */
   const int64x2_t u = vreinterpretq_s64_f64(x), k = vshrq_n_s64(vsubq_s64(u, vdupq_n_s64(0x3fe6a09e667f3bcdLL)), 52);
   const float64x2_t m = vreinterpretq_f64_s64(vsubq_s64(u, vshlq_n_s64(k, 52))), one = vdupq_n_f64(1);
   const float64x2_t s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one)), z = vmulq_f64(s, s);
   float64x2_t p = vfmaq_f64(vdupq_n_f64(c[3]), z, vdupq_n_f64(c[4]));
   p = vfmaq_f64(vdupq_n_f64(c[2]), p, z);
   p = vfmaq_f64(vdupq_n_f64(c[1]), p, z);
   p = vfmaq_f64(vdupq_n_f64(c[0]), p, z);
   p = vfmaq_f64(vaddq_f64(s, s), p, vmulq_f64(s, z));
   return vfmaq_f64(p, vcvtq_f64_s64(k), vdupq_n_f64(0.69314718055994529));
}

/* |x| < 80 */
static OPUS_INLINE float64x2_t osce_exp_pd(float64x2_t x)
{
   static const double c[8] = {0.49999999999955069, 0.16666666666662583, 0.041666666786337556, 0.0083333333442095064, 0.001388883909064138, 0.00019841224581544105, 2.4867883453521802e-05, 2.7617576848354131e-06};
   /* x = k ln2 + r; exp r = 1 + r + r^2 P(r) */
   const float64x2_t k = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(1.4426950408889634)));
   const float64x2_t r = vfmsq_f64(vfmsq_f64(x, k, vdupq_n_f64(0.69314718055994529)), k, vdupq_n_f64(2.3190468138462996e-17));
   float64x2_t p = vfmaq_f64(vdupq_n_f64(c[6]), r, vdupq_n_f64(c[7]));
   p = vfmaq_f64(vdupq_n_f64(c[5]), p, r);
   p = vfmaq_f64(vdupq_n_f64(c[4]), p, r);
   p = vfmaq_f64(vdupq_n_f64(c[3]), p, r);
   p = vfmaq_f64(vdupq_n_f64(c[2]), p, r);
   p = vfmaq_f64(vdupq_n_f64(c[1]), p, r);
   p = vfmaq_f64(vdupq_n_f64(c[0]), p, r);
   p = vfmaq_f64(vdupq_n_f64(1), vfmaq_f64(r, vmulq_f64(r, r), p), vdupq_n_f64(1));
   return vreinterpretq_f64_s64(vaddq_s64(vreinterpretq_s64_f64(p), vshlq_n_s64(vcvtq_s64_f64(k), 52)));
}

/* |x| < 80 */
static OPUS_INLINE float64x2_t osce_sin_pd(float64x2_t x)
{
   static const double c[7] = {-0.16666666666666649, 0.0083333333333259242, -0.00019841269836464245, 2.7557318054756439e-06, -2.5051972840862589e-08, 1.60509690477946e-10, -7.4080077955160674e-13};
   /* x = k pi + r; sin r = r + r^3 P(r^2) */
   const float64x2_t k = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(0.31830988618379069)));
   const float64x2_t r = vfmsq_f64(vfmsq_f64(x, k, vdupq_n_f64(3.1415926535897931)), k, vdupq_n_f64(1.2246467991473532e-16)), z = vmulq_f64(r, r);
   float64x2_t p = vfmaq_f64(vdupq_n_f64(c[5]), z, vdupq_n_f64(c[6]));
   p = vfmaq_f64(vdupq_n_f64(c[4]), p, z);
   p = vfmaq_f64(vdupq_n_f64(c[3]), p, z);
   p = vfmaq_f64(vdupq_n_f64(c[2]), p, z);
   p = vfmaq_f64(vdupq_n_f64(c[1]), p, z);
   p = vfmaq_f64(vdupq_n_f64(c[0]), p, z);
   p = vfmaq_f64(r, p, vmulq_f64(r, z));
   return vreinterpretq_f64_s64(veorq_s64(vreinterpretq_s64_f64(p), vshlq_n_s64(vcvtq_s64_f64(k), 63)));
}

/* Calls f where the range below does not settle the float. ok: which x the sums are good for. */
#define OSCE_MATH_RANGE (1./4398046511104)
#define OSCE_MATH_PS(name, pd, f, ok) \
static OPUS_INLINE float32x4_t name(float32x4_t x, double k) \
{ \
   const float64x2_t lo = vdupq_n_f64(k*(1 - OSCE_MATH_RANGE)), hi = vdupq_n_f64(k*(1 + OSCE_MATH_RANGE)); \
   const float64x2_t a = pd(vcvt_f64_f32(vget_low_f32(x))), b = pd(vcvt_high_f64_f32(x)); \
   float32x4_t r = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a, lo)), vmulq_f64(b, lo)); \
   const float32x4_t q = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a, hi)), vmulq_f64(b, hi)); \
   if (vminvq_u32(vandq_u32(vceqq_f32(r, q), ok)) == 0) \
   { \
      float v[4]; \
      int i; \
      vst1q_f32(v, x); \
      for (i = 0; i < 4; i++) v[i] = k*f(v[i]); \
      r = vld1q_f32(v); \
   } \
   return r; \
}
#define OSCE_LOG_OK(x) vandq_u32(vcgeq_f32(x, vdupq_n_f32(1e-30f)), vcleq_f32(x, vdupq_n_f32(1e30f)))
OSCE_MATH_PS(osce_log_ps, osce_log_pd, log, OSCE_LOG_OK(x))
OSCE_MATH_PS(osce_exp_ps, osce_exp_pd, exp, vcltq_f32(vabsq_f32(x), vdupq_n_f32(80)))
OSCE_MATH_PS(osce_sin_ps, osce_sin_pd, sin, vandq_u32(vcltq_f32(vabsq_f32(x), vdupq_n_f32(80)), vcgtq_f32(vabsq_f32(x), vdupq_n_f32(0))))   /* sin(-0) = -0 */
#undef OSCE_MATH_PS

/* osce_log_ps of x and y in place, with one check for both: four chains of operations overlap better than two. */
static OPUS_INLINE void osce_log8_ps(float32x4_t *x, float32x4_t *y, double k)
{
   const float64x2_t lo = vdupq_n_f64(k*(1 - OSCE_MATH_RANGE)), hi = vdupq_n_f64(k*(1 + OSCE_MATH_RANGE));
   const float64x2_t a = osce_log_pd(vcvt_f64_f32(vget_low_f32(*x))), b = osce_log_pd(vcvt_high_f64_f32(*x));
   const float64x2_t c = osce_log_pd(vcvt_f64_f32(vget_low_f32(*y))), d = osce_log_pd(vcvt_high_f64_f32(*y));
   const float32x4_t r = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a, lo)), vmulq_f64(b, lo));
   const float32x4_t s = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(c, lo)), vmulq_f64(d, lo));
   const float32x4_t t = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a, hi)), vmulq_f64(b, hi));
   const float32x4_t u = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(c, hi)), vmulq_f64(d, hi));
   const uint32x4_t ok = vandq_u32(vandq_u32(vceqq_f32(r, t), vceqq_f32(s, u)), vandq_u32(OSCE_LOG_OK(*x), OSCE_LOG_OK(*y)));
   if (vminvq_u32(ok) != 0)
   {
      *x = r;
      *y = s;
   } else {
      *x = osce_log_ps(*x, k);
      *y = osce_log_ps(*y, k);
   }
}

#endif
