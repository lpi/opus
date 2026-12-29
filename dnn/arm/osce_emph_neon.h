/* Copyright (c) 2023 Amazon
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

/* pre-emphasis and de-emphasis of the enhancer's 320 samples, with exactly the C's output. */
#ifndef OSCE_EMPH_NEON_H
#define OSCE_EMPH_NEON_H

#include <string.h>
#include "opus_types.h"
#include "arm/pitch_neon_exact.h"

#define OSCE_EMPH 0.85f

/* y[n] = x[n] - 0.85 * x[n-1]; *mem is x[-1] and becomes x[319] */
static OPUS_INLINE void osce_preemph_neon(float *y, const float *x, float *mem)
{
   float32x4_t last = vdupq_n_f32(*mem);
   int n;
   for (n = 0; n < 320; n += 4)
   {
      const float32x4_t a = vld1q_f32(x + n), b = vextq_f32(last, a, 3);
      vst1q_f32(y + n, XCORR_MADD(a, b, vdupq_n_f32(-OSCE_EMPH), 0));
      last = a;
   }
   *mem = x[319];
}

/* The same for x[n] / 32768, with 16 bit samples: the conversion is exact. */
static OPUS_INLINE void osce_preemph_s16_neon(float *y, const opus_int16 *x, float *mem)
{
   float32x4_t last = vdupq_n_f32(*mem);
   int n;
   for (n = 0; n < 320; n += 8)
   {
      const int16x8_t v = vld1q_s16(x + n);
      const float32x4_t a = vcvtq_n_f32_s32(vmovl_s16(vget_low_s16(v)), 15), b = vcvtq_n_f32_s32(vmovl_high_s16(v), 15);
      vst1q_f32(y + n, XCORR_MADD(a, vextq_f32(last, a, 3), vdupq_n_f32(-OSCE_EMPH), 0));
      vst1q_f32(y + n + 4, XCORR_MADD(b, vextq_f32(a, b, 3), vdupq_n_f32(-OSCE_EMPH), 0));
      last = b;
   }
   *mem = vgetq_lane_f32(last, 3);
}

static OPUS_INLINE void osce_transpose4(float32x4_t *a)
{
   const float32x4_t p = vzip1q_f32(a[0], a[2]), q = vzip2q_f32(a[0], a[2]), r = vzip1q_f32(a[1], a[3]), s = vzip2q_f32(a[1], a[3]);
   a[0] = vzip1q_f32(p, r); a[1] = vzip2q_f32(p, r); a[2] = vzip1q_f32(q, s); a[3] = vzip2q_f32(q, s);
}

/* y[n] = x[n] + 0.85 * y[n-1]; *mem is y[-1] and becomes y[319]. y and x must not overlap.
 *
 * One sample waits for the one before, so 8 pieces of 40 samples run side by side. A piece starts 24 samples early from an estimate of
 * y there. The filter forgets: after those 24 samples the value is nearly always the true one, to the bit. Each piece is compared
 * with the end of the piece before it, and if the bits differ it is done again from there. So by induction every piece starts from
 * the C's value and has the C's output. */
static OPUS_INLINE void osce_deemph_neon(float *y, const float *x, float *mem)
{
   const float32x4_t c = vdupq_n_f32(OSCE_EMPH), c4 = vdupq_n_f32(0.52200625f);   /* 0.85^4 */
   const float32x4_t w = {0.614125f, 0.7225f, 0.85f, 1.f};
   float32x4_t d[7], a[4], b[4], u, v;
   float start[8], t = *mem;
   int n, q;
   /* estimates of y[40q - 25]. These sums need not be exact. */
   _Pragma("GCC unroll 7")
   for (q = 0; q < 7; q++) d[q] = vdupq_n_f32(0);
   for (n = -24; n < 16; n += 4)
   {
      if (n >= 0) d[0] = vfmaq_f32(vld1q_f32(x + n), d[0], c4);
      _Pragma("GCC unroll 6")
      for (q = 1; q < 7; q++) d[q] = vfmaq_f32(vld1q_f32(x + 40*q + n), d[q], c4);
   }
   start[0] = 0;
   start[1] = t = vaddvq_f32(vmulq_f32(d[0], w)) + t*0.07425108f;                 /* 0.85^16 */
   for (q = 1; q < 7; q++) start[q + 1] = t = vaddvq_f32(vmulq_f32(d[q], w)) + t*0.0015023f;   /* 0.85^40 */
   u = vld1q_f32(start);
   v = vld1q_f32(start + 4);
#define LOAD8 \
      _Pragma("GCC unroll 4") \
      for (q = 0; q < 4; q++) { a[q] = q == 0 && n < 0 ? vdupq_n_f32(0) : vld1q_f32(x + 40*q + n); b[q] = vld1q_f32(x + 160 + 40*q + n); } \
      osce_transpose4(a); osce_transpose4(b); \
      _Pragma("GCC unroll 4") \
      for (q = 0; q < 4; q++) { a[q] = u = XCORR_MADD(a[q], u, c, 0); b[q] = v = XCORR_MADD(b[q], v, c, 0); }
   for (n = -24; n < 0; n += 4) { LOAD8 }
   u = vsetq_lane_f32(*mem, u, 0);
   vst1q_f32(start, u);
   vst1q_f32(start + 4, v);
   for (n = 0; n < 40; n += 4)
   {
      LOAD8
      osce_transpose4(a); osce_transpose4(b);
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) { vst1q_f32(y + 40*q + n, a[q]); vst1q_f32(y + 160 + 40*q + n, b[q]); }
   }
#undef LOAD8
   for (q = 1; q < 8; q++)
   {
      if (memcmp(&start[q], &y[40*q - 1], sizeof(float)) != 0)
         for (n = 40*q; n < 40*q + 40; n++) y[n] = x[n] + OSCE_EMPH * y[n - 1];
   }
   *mem = y[319];
}

#endif
