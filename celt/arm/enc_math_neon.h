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

/* the C library's log, log10 and pow(10, x), rounded to float, for whole vectors.
 *
 * (float)(k*log(x)) needs far less than the library's double. These compute it with a relative error
 * below 2^-49 and round both ends of a wider interval: if they give the same float, that is also what
 * any library with an error of a few units in the last place gives. If they do not (about once in a
 * million), or if x is outside the range handled here, the lane calls the library. Checked against
 * musl and Apple's libm for every float x.
 *
 * enc_klog_f32() first tries an error of 2^-35 in the same way, with half the work. A vector is
 * undecided about once in a thousand and then goes the way above. Checked against that way, with gcc and clang,
 * for every float x and both k in use.
 */
#ifndef ENC_MATH_NEON_H
#define ENC_MATH_NEON_H

#include "enc_neon_exact.h"

#ifdef ENC_NEON
#include <math.h>

/* 1/c and log(c) for the middle c of 32 intervals of the mantissa; from 1.40625 up, of its half */
static const double enc_log_tab[32][2] = {
   {0x1.f81f8p-1, 0x1.fc0b0b0fc07e4p-7}, {0x1.e9132p-1, 0x1.774537632e48cp-5},
   {0x1.dae6p-1, 0x1.341db961bd9d1p-4}, {0x1.cd856p-1, 0x1.a9271fa4ae0abp-4},
   {0x1.c0e08p-1, 0x1.0d779fcd0a299p-3}, {0x1.b4e82p-1, 0x1.44d2a0ccb7f02p-3},
   {0x1.a98fp-1, 0x1.7ab860210e209p-3}, {0x1.9ec8ep-1, 0x1.af3cc2e80c837p-3},
   {0x1.948bp-1, 0x1.e270c6e2b0be6p-3}, {0x1.8acbap-1, 0x1.0a32272739cc5p-2},
   {0x1.81818p-1, 0x1.229423bcf7986p-2}, {0x1.78a4cp-1, 0x1.3a64db56949b2p-2},
   {0x1.702ep-1, 0x1.51aae872dfa2dp-2}, {0x1.68168p+0, -0x1.5d5bd9f595f1p-2},
   {0x1.60581p+0, -0x1.4718caa71c1b7p-2}, {0x1.58ed2p+0, -0x1.314f151d35c42p-2},
   {0x1.51d08p+0, -0x1.1bf99a35a6b75p-2}, {0x1.4afd7p+0, -0x1.07139884d55b6p-2},
   {0x1.446f8p+0, -0x1.e530c7fe709d2p-3}, {0x1.3e22dp+0, -0x1.bd088e83bd5d4p-3},
   {0x1.38138p+0, -0x1.95a5a5cf7013fp-3}, {0x1.323e3p+0, -0x1.6f0109b7566fbp-3},
   {0x1.2c9fbp+0, -0x1.4913b7333b12p-3}, {0x1.27351p+0, -0x1.23d731a49be41p-3},
   {0x1.21fb8p+0, -0x1.fe89839dbbce6p-4}, {0x1.1cf07p+0, -0x1.b6acd2dad506ap-4},
   {0x1.18118p+0, -0x1.700d20aeac061p-4}, {0x1.135c8p+0, -0x1.2aa03a4471725p-4},
   {0x1.0ecf5p+0, -0x1.ccb670ddd8a28p-5}, {0x1.0a681p+0, -0x1.466ad942de386p-5},
   {0x1.0624ep+0, -0x1.8493028c8bb9fp-6}, {0x1.02041p+0, -0x1.010547587e661p-7},
};

/* log(x) for normal, positive, finite x */
static OPUS_INLINE float64x2_t enc_log_f64(float64x2_t x)
{
   static const double p[7] = {-0x1p-1, 0x1.55555555560adp-2, -0x1.0000000000976p-2, 0x1.999998de6676ap-3,
      -0x1.555554afef209p-3, 0x1.24aa6bb38a853p-3, -0x1.00159baaa65a4p-3};
   const uint64x2_t ix = vreinterpretq_u64_f64(x);
   const uint64x2_t i = vandq_u64(vshrq_n_u64(ix, 47), vdupq_n_u64(31));
   /* x = 2^k * z, 0.703125 <= z < 1.40625 */
   const uint64x2_t tmp = vsubq_u64(ix, vdupq_n_u64(0x3FE6800000000000));
   const float64x2_t k = vcvtq_f64_s64(vshrq_n_s64(vreinterpretq_s64_u64(tmp), 52));
   const float64x2_t z = vreinterpretq_f64_u64(vsubq_u64(ix, vandq_u64(tmp, vdupq_n_u64(0xFFF0000000000000))));
   const float64x2_t t0 = vld1q_f64(enc_log_tab[vgetq_lane_u64(i, 0)]), t1 = vld1q_f64(enc_log_tab[vgetq_lane_u64(i, 1)]);
   const float64x2_t invc = vzip1q_f64(t0, t1), logc = vzip2q_f64(t0, t1);
   const float64x2_t r = vfmaq_f64(vdupq_n_f64(-1.), z, invc), r2 = vmulq_f64(r, r);
   const float64x2_t p01 = vfmaq_n_f64(vdupq_n_f64(p[0]), r, p[1]), p23 = vfmaq_n_f64(vdupq_n_f64(p[2]), r, p[3]);
   const float64x2_t p45 = vfmaq_n_f64(vdupq_n_f64(p[4]), r, p[5]);
   const float64x2_t q = vfmaq_f64(p01, r2, vfmaq_f64(p23, r2, vfmaq_n_f64(p45, r2, p[6])));
   return vaddq_f64(vfmaq_n_f64(logc, k, 0x1.62e42fefa39efp-1), vfmaq_f64(r, r2, q));
}

/* (float)v if the whole interval v +- (2^-48*|v| + 2^-52) rounds to it, else NaN */
static OPUS_INLINE float32x4_t enc_round_sure(float64x2_t v0, float64x2_t v1)
{
   const float64x2_t rel = vdupq_n_f64(0x1p-48), abs = vdupq_n_f64(0x1p-52);
   const float64x2_t e0 = vfmaq_f64(abs, vabsq_f64(v0), rel), e1 = vfmaq_f64(abs, vabsq_f64(v1), rel);
   const float32x4_t lo = vcvt_high_f32_f64(vcvt_f32_f64(vsubq_f64(v0, e0)), vsubq_f64(v1, e1));
   const float32x4_t hi = vcvt_high_f32_f64(vcvt_f32_f64(vaddq_f64(v0, e0)), vaddq_f64(v1, e1));
   return vreinterpretq_f32_u32(vornq_u32(vreinterpretq_u32_f32(lo), vceqq_f32(lo, hi)));
}
#define ENC_ALL_SURE(v) (vminvq_u32(vceqq_f32(v, v)) != 0)
#define ENC_IN_RANGE(x, lo, hi) (vminvq_u32(vandq_u32(vcgtq_f32(x, vdupq_n_f32(lo)), vcltq_f32(x, vdupq_n_f32(hi)))) != 0)

/* (float)(k*log((double)x[i])), for the vectors that enc_klog_f32() cannot decide */
static __attribute__((noinline, unused)) float32x4_t enc_klog_f32_full(float32x4_t x, double k)
{
   if (ENC_IN_RANGE(x, 0.f, INFINITY))
   {
      const float32x4_t y = enc_round_sure(vmulq_n_f64(enc_log_f64(vcvt_f64_f32(vget_low_f32(x))), k), vmulq_n_f64(enc_log_f64(vcvt_high_f64_f32(x)), k));
      if (ENC_ALL_SURE(y)) return y;
   }
   {
      float v[4];
      int i;
      vst1q_f32(v, x);
      for (i=0;i<4;i++) v[i] = (float)(k*log(v[i]));
      return vld1q_f32(v);
   }
}

/* k*log(2) + log(z) for 0.703125 <= z < 1.40625, with an error below 2^-35.3. i: the bits of the two floats that z came from */
static OPUS_INLINE float64x2_t enc_log_quick(float64x2_t z, float64x2_t k, opus_uint64 i)
{
   const float64x2_t t0 = vld1q_f64(enc_log_tab[(i>>18)&31]), t1 = vld1q_f64(enc_log_tab[(i>>50)&31]);
   const float64x2_t invc = vzip1q_f64(t0, t1), logc = vzip2q_f64(t0, t1);
   const float64x2_t r = vfmaq_f64(vdupq_n_f64(-1.), z, invc), r2 = vmulq_f64(r, r);
   const float64x2_t q = vfmaq_n_f64(vfmaq_n_f64(vdupq_n_f64(-0x1.ffffffac2fd22p-2), r, 0x1.55601ea899eb2p-2), r2, -0x1.000fc0ec1ddddp-2);
   return vaddq_f64(vfmaq_n_f64(logc, k, 0x1.62e42fefa39efp-1), vfmaq_f64(r, r2, q));
}

/* (float)(k*log((double)x[i])), 0 < k < 2. The exponents and mantissas are split as floats, all four at once. */
static OPUS_INLINE float32x4_t enc_klog_f32(float32x4_t x, double k)
{
   const uint32x4_t ix = vreinterpretq_u32_f32(x);
   /* x = 2^e * z */
   const uint32x4_t tmp = vsubq_u32(ix, vdupq_n_u32(0x3F340000));
   const float32x4_t e = vcvtq_f32_s32(vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23));
   const float32x4_t z = vreinterpretq_f32_u32(vsubq_u32(ix, vandq_u32(tmp, vdupq_n_u32(0xFF800000))));
   const uint64x2_t i = vreinterpretq_u64_u32(ix);
   const float64x2_t err = vdupq_n_f64(0x1.9p-36*k + 0x1p-46);
   const uint32x4_t normal = vcltq_u32(vsubq_u32(ix, vdupq_n_u32(0x00800000)), vdupq_n_u32(0x7F000000)); /* and positive, finite */
   float64x2_t v0 = enc_log_quick(vcvt_f64_f32(vget_low_f32(z)), vcvt_f64_f32(vget_low_f32(e)), vgetq_lane_u64(i, 0));
   float64x2_t v1 = enc_log_quick(vcvt_high_f64_f32(z), vcvt_high_f64_f32(e), vgetq_lane_u64(i, 1));
   float32x4_t lo, hi;
   if (k != 1.)
   {
      v0 = vmulq_n_f64(v0, k);
      v1 = vmulq_n_f64(v1, k);
   }
   lo = vcvt_high_f32_f64(vcvt_f32_f64(vsubq_f64(v0, err)), vsubq_f64(v1, err));
   hi = vcvt_high_f32_f64(vcvt_f32_f64(vaddq_f64(v0, err)), vaddq_f64(v1, err));
   if (vminvq_u32(vandq_u32(vceqq_f32(lo, hi), normal)) != 0) return lo;
   return enc_klog_f32_full(x, k);
}

/* (float)log10(b + (double)x[i]) */
static OPUS_INLINE float32x4_t enc_log10_f32(float32x4_t x, double b)
{
   if (ENC_IN_RANGE(x, -(float)(b/2), INFINITY))
   {
      const float64x2_t bb = vdupq_n_f64(b);
      const float32x4_t y = enc_round_sure(vmulq_n_f64(enc_log_f64(vaddq_f64(bb, vcvt_f64_f32(vget_low_f32(x)))), 0x1.bcb7b1526e50ep-2),
            vmulq_n_f64(enc_log_f64(vaddq_f64(bb, vcvt_high_f64_f32(x))), 0x1.bcb7b1526e50ep-2));
      if (ENC_ALL_SURE(y)) return y;
   }
   {
      float v[4];
      int i;
      vst1q_f32(v, x);
      for (i=0;i<4;i++) v[i] = (float)log10(b+v[i]);
      return vld1q_f32(v);
   }
}

/* 2^(i/32) */
static const double enc_exp_tab[32] = {
   0x1p+0, 0x1.059b0d3158574p+0, 0x1.0b5586cf9890fp+0, 0x1.11301d0125b51p+0,
   0x1.172b83c7d517bp+0, 0x1.1d4873168b9aap+0, 0x1.2387a6e756238p+0, 0x1.29e9df51fdee1p+0,
   0x1.306fe0a31b715p+0, 0x1.371a7373aa9cbp+0, 0x1.3dea64c123422p+0, 0x1.44e086061892dp+0,
   0x1.4bfdad5362a27p+0, 0x1.5342b569d4f82p+0, 0x1.5ab07dd485429p+0, 0x1.6247eb03a5585p+0,
   0x1.6a09e667f3bcdp+0, 0x1.71f75e8ec5f74p+0, 0x1.7a11473eb0187p+0, 0x1.82589994cce13p+0,
   0x1.8ace5422aa0dbp+0, 0x1.93737b0cdc5e5p+0, 0x1.9c49182a3f09p+0, 0x1.a5503b23e255dp+0,
   0x1.ae89f995ad3adp+0, 0x1.b7f76f2fb5e47p+0, 0x1.c199bdd85529cp+0, 0x1.cb720dcef9069p+0,
   0x1.d5818dcfba487p+0, 0x1.dfc97337b9b5fp+0, 0x1.ea4afa2a490dap+0, 0x1.f50765b6e454p+0,
};

/* 10^x for |x| < 30 */
static OPUS_INLINE float64x2_t enc_exp10_f64(float64x2_t x)
{
   static const double p[6] = {0x1.62e42fefa39efp-1, 0x1.ebfbdff82c58fp-3, 0x1.c6b08d70380ddp-5,
      0x1.3b2ab6fb9eab1p-7, 0x1.5d885e6ef14a6p-10, 0x1.4309557c7947ap-13};
   const float64x2_t kd = vrndnq_f64(vmulq_n_f64(x, 32*0x1.a934f0979a371p+1));
   const int64x2_t ki = vcvtq_s64_f64(kd);
   const float64x2_t r = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(kd, -1./32), x, 0x1.a934f0979a371p+1), x, 0x1.7f2495fb7fa6dp-53);
   const float64x2_t t = vcombine_f64(vld1_f64(&enc_exp_tab[vgetq_lane_s64(ki, 0)&31]), vld1_f64(&enc_exp_tab[vgetq_lane_s64(ki, 1)&31]));
   const float64x2_t s = vreinterpretq_f64_s64(vaddq_s64(vreinterpretq_s64_f64(t), vshlq_n_s64(vshrq_n_s64(ki, 5), 52)));
   const float64x2_t r2 = vmulq_f64(r, r);
   const float64x2_t p01 = vfmaq_n_f64(vdupq_n_f64(p[0]), r, p[1]), p23 = vfmaq_n_f64(vdupq_n_f64(p[2]), r, p[3]), p45 = vfmaq_n_f64(vdupq_n_f64(p[4]), r, p[5]);
   const float64x2_t q = vfmaq_f64(p01, r2, vfmaq_f64(p23, r2, p45));
   return vfmaq_f64(s, s, vmulq_f64(q, r));
}

/* (float)(pow(10, x[i])*c[i]), c[i] > 0 */
static OPUS_INLINE float32x4_t enc_exp10_f32(float32x4_t x, float32x4_t c)
{
   if (ENC_IN_RANGE(x, -12.f, 30.f))
   {
      const float64x2_t v0 = vmulq_f64(enc_exp10_f64(vcvt_f64_f32(vget_low_f32(x))), vcvt_f64_f32(vget_low_f32(c)));
      const float64x2_t v1 = vmulq_f64(enc_exp10_f64(vcvt_high_f64_f32(x)), vcvt_high_f64_f32(c));
      const float64x2_t lo = vdupq_n_f64(1-0x1p-48), hi = vdupq_n_f64(1+0x1p-48);
      const float32x4_t a = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(v0, lo)), vmulq_f64(v1, lo));
      const float32x4_t b = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(v0, hi)), vmulq_f64(v1, hi));
      if (vminvq_u32(vceqq_f32(a, b)) != 0) return a;
   }
   {
      float v[4], w[4];
      int i;
      vst1q_f32(v, x);
      vst1q_f32(w, c);
      for (i=0;i<4;i++) v[i] = (float)(pow(10.f, v[i])*w[i]);
      return vld1q_f32(v);
   }
}
#endif

#endif
