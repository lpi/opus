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

/* eight of (float)(k * f(x)) for f = log, exp, sin and float x: the C library's result without its call.
 *
 * The sums here are within 2^-42 of the true value (polynomials fitted to better than 2^-43, as in dnn/arm/osce_math_neon.h; the plain
 * multiply-adds here add less than 2^-49), and any library's double is within 2^-52. So if both ends of a range of 2^-42 round to the
 * same float, the library's value rounds to it too. If not, about once in 50000, or if x is out of range, the library is called.
 */
#ifndef OSCE_MATH_AVX2_H
#define OSCE_MATH_AVX2_H

#include <math.h>
#include <immintrin.h>
#include "opus_defines.h"

#define OSCE_PD(x) _mm256_set1_pd(x)
#define OSCE_MA(a, b, c) _mm256_add_pd(a, _mm256_mul_pd(b, c))
#define OSCE_MS(a, b, c) _mm256_sub_pd(a, _mm256_mul_pd(b, c))

/* x > 0, normal */
static OPUS_INLINE __m256d osce_log_pd(__m256d x)
{
   /* x = 2^k m, sqrt(1/2) <= m < sqrt(2); log m = 2s + s^3 P(s^2), s = (m-1)/(m+1) */
   const __m256i u = _mm256_castpd_si256(x), t = _mm256_sub_epi64(u, _mm256_set1_epi64x(0x3fe6a09e667f3bcdLL));
   const __m256i kk = _mm256_and_si256(t, _mm256_set1_epi64x((long long)0xfff0000000000000ULL));
   const __m256d m = _mm256_castsi256_pd(_mm256_sub_epi64(u, kk)), one = OSCE_PD(1);
   /* k + 2048 in the low bits of 2^52 */
   const __m256i kb = _mm256_srli_epi64(_mm256_xor_si256(t, _mm256_set1_epi64x((long long)0x8000000000000000ULL)), 52);
   const __m256d k = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(kb, _mm256_set1_epi64x(0x4330000000000000LL))), OSCE_PD(4503599627370496. + 2048));
   const __m256d s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one)), z = _mm256_mul_pd(s, s);
   __m256d p = OSCE_MA(OSCE_PD(0.22191394493175057), z, OSCE_PD(0.19362776836747533));
   p = OSCE_MA(OSCE_PD(0.2857175463573276), p, z);
   p = OSCE_MA(OSCE_PD(0.39999998796848674), p, z);
   p = OSCE_MA(OSCE_PD(0.66666666667375452), p, z);
   p = OSCE_MA(_mm256_add_pd(s, s), p, _mm256_mul_pd(s, z));
   return OSCE_MA(p, k, OSCE_PD(0.69314718055994529));
}

/* the integer k (held as a double, |k| < 2^50) in the low bits */
static OPUS_INLINE __m256i osce_pd_epi64(__m256d k) { return _mm256_castpd_si256(_mm256_add_pd(k, OSCE_PD(6755399441055744.))); }

/* |x| < 80 */
static OPUS_INLINE __m256d osce_exp_pd(__m256d x)
{
   /* x = k ln2 + r; exp r = 1 + r + r^2 P(r). The upper part of ln2 has 32 bits, so its product with k is exact. */
   const __m256d k = _mm256_round_pd(_mm256_mul_pd(x, OSCE_PD(1.4426950408889634)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
   const __m256d r = OSCE_MS(OSCE_MS(x, k, OSCE_PD(6.93147180369123816490e-01)), k, OSCE_PD(1.90821492927058770002e-10));
   __m256d p = OSCE_MA(OSCE_PD(2.4867883453521802e-05), r, OSCE_PD(2.7617576848354131e-06));
   p = OSCE_MA(OSCE_PD(0.00019841224581544105), p, r);
   p = OSCE_MA(OSCE_PD(0.001388883909064138), p, r);
   p = OSCE_MA(OSCE_PD(0.0083333333442095064), p, r);
   p = OSCE_MA(OSCE_PD(0.041666666786337556), p, r);
   p = OSCE_MA(OSCE_PD(0.16666666666662583), p, r);
   p = OSCE_MA(OSCE_PD(0.49999999999955069), p, r);
   p = _mm256_add_pd(OSCE_PD(1), OSCE_MA(r, _mm256_mul_pd(r, r), p));
   return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(p), _mm256_slli_epi64(osce_pd_epi64(k), 52)));
}

/* |x| < 80 */
static OPUS_INLINE __m256d osce_sin_pd(__m256d x)
{
   /* x = k pi + r; sin r = r + r^3 P(r^2). The upper part of pi has 33 bits. */
   const __m256d k = _mm256_round_pd(_mm256_mul_pd(x, OSCE_PD(0.31830988618379069)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
   const __m256d r = OSCE_MS(OSCE_MS(x, k, OSCE_PD(3.14159265346825122833)), k, OSCE_PD(1.21542010130123852020e-10)), z = _mm256_mul_pd(r, r);
   __m256d p = OSCE_MA(OSCE_PD(1.60509690477946e-10), z, OSCE_PD(-7.4080077955160674e-13));
   p = OSCE_MA(OSCE_PD(-2.5051972840862589e-08), p, z);
   p = OSCE_MA(OSCE_PD(2.7557318054756439e-06), p, z);
   p = OSCE_MA(OSCE_PD(-0.00019841269836464245), p, z);
   p = OSCE_MA(OSCE_PD(0.0083333333333259242), p, z);
   p = OSCE_MA(OSCE_PD(-0.16666666666666649), p, z);
   p = OSCE_MA(r, p, _mm256_mul_pd(r, z));
   return _mm256_xor_pd(p, _mm256_castsi256_pd(_mm256_slli_epi64(osce_pd_epi64(k), 63)));
}

/* Calls f where the range below does not settle the float. ok: which x the sums are good for. */
#define OSCE_MATH_RANGE (1./4398046511104)
#define OSCE_MATH_PS(name, pd, f, ok) \
static OPUS_INLINE __m256 name(__m256 x, double k) \
{ \
   const __m256d lo = OSCE_PD(k*(1 - OSCE_MATH_RANGE)), hi = OSCE_PD(k*(1 + OSCE_MATH_RANGE)); \
   const __m256d a = pd(_mm256_cvtps_pd(_mm256_castps256_ps128(x))), b = pd(_mm256_cvtps_pd(_mm256_extractf128_ps(x, 1))); \
   __m256 r = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_mul_pd(a, lo))), _mm256_cvtpd_ps(_mm256_mul_pd(b, lo)), 1); \
   const __m256 q = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_mul_pd(a, hi))), _mm256_cvtpd_ps(_mm256_mul_pd(b, hi)), 1); \
   const int bad = 255 ^ _mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(r, q, _CMP_EQ_OQ), ok)); \
   if (bad != 0) \
   { \
      float v[8], w[8]; \
      int i; \
      _mm256_storeu_ps(v, x); \
      _mm256_storeu_ps(w, r); \
      for (i = 0; i < 8; i++) if (bad >> i & 1) w[i] = k*f(v[i]); \
      r = _mm256_loadu_ps(w); \
   } \
   return r; \
}
#define OSCE_ABS(x) _mm256_andnot_ps(_mm256_set1_ps(-0.f), x)
OSCE_MATH_PS(osce_log_ps, osce_log_pd, log, _mm256_and_ps(_mm256_cmp_ps(x, _mm256_set1_ps(1e-30f), _CMP_GE_OQ), _mm256_cmp_ps(x, _mm256_set1_ps(1e30f), _CMP_LE_OQ)))
OSCE_MATH_PS(osce_exp_ps, osce_exp_pd, exp, _mm256_cmp_ps(OSCE_ABS(x), _mm256_set1_ps(80), _CMP_LT_OQ))
OSCE_MATH_PS(osce_sin_ps, osce_sin_pd, sin, _mm256_and_ps(_mm256_cmp_ps(OSCE_ABS(x), _mm256_set1_ps(80), _CMP_LT_OQ), _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_NEQ_OQ)))   /* sin(-0) = -0 */
#undef OSCE_MATH_PS

#endif
