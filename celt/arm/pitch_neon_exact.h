/* Copyright (c) 2007-2008 CSIRO
   Copyright (c) 2007-2009 Xiph.Org Foundation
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

/* AArch64 NEON correlation that rounds exactly as the portable C.
 *
 * Upstream's float kernels (pitch_neon_intr.c, celt_neon_intr.c) sum in a
 * different order (celt_inner_prod_neon) or start from zero instead of sum[]
 * (xcorr_kernel_neon_float). These keep one multiply-add per lag and tap, in tap
 * order, fused where the compiler fuses the C, and gain by running many lags
 * side by side. Inner products stay in C.
 */
#ifndef PITCH_NEON_EXACT_H
#define PITCH_NEON_EXACT_H

#if defined(FIXED_POINT) || !defined(__aarch64__)
#error "pitch_neon_exact.h is for the AArch64 float build"
#endif

#include <arm_neon.h>

/* s + v * x[L]. Clang always fuses the C's multiply-adds, gcc only when it
 * optimises; an unoptimised gcc build rounds twice, and so does this. */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define XCORR_MADD(s, v, x, L) vfmaq_laneq_f32(s, v, x, L)
#else
#define XCORR_MADD(s, v, x, L) vaddq_f32(s, vmulq_laneq_f32(v, x, L))
#endif

/* Reads y[0 .. len + 2], as xcorr_kernel_c does. */
static OPUS_INLINE void xcorr_kernel_neon_exact(const float *x, const float *y, float sum[4], int len)
{
   int j;
   float32x4_t s = vld1q_f32(sum);
   for (j = 0; j < len - 3; j += 4)
   {
      const float32x4_t xx = vld1q_f32(x + j);
      s = XCORR_MADD(s, vld1q_f32(y + j), xx, 0);
      s = XCORR_MADD(s, vld1q_f32(y + j + 1), xx, 1);
      s = XCORR_MADD(s, vld1q_f32(y + j + 2), xx, 2);
      s = XCORR_MADD(s, vld1q_f32(y + j + 3), xx, 3);
   }
   for (; j < len; j++)
      s = XCORR_MADD(s, vld1q_f32(y + j), vld1q_dup_f32(x + j), 0);
   vst1q_f32(sum, s);
}
#define OVERRIDE_XCORR_KERNEL (1)
#define xcorr_kernel(x, y, sum, len, arch) ((void)(arch), xcorr_kernel_neon_exact(x, y, sum, len))

void celt_pitch_xcorr_neon_exact(const float *x, const float *y, float *xcorr, int len, int max_pitch);
#define OVERRIDE_PITCH_XCORR (1)
#define celt_pitch_xcorr(x, y, xcorr, len, max_pitch, arch) \
   ((void)(arch), celt_pitch_xcorr_neon_exact(x, y, xcorr, len, max_pitch))

#endif
