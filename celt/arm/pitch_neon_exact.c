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

/* see pitch_neon_exact.h. */
#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "pitch.h"
#include "xcorr_quads_neon.h"

/* 8*NP lags at a time, in NP pairs of vectors. The core starts four multiply-adds per cycle but only
   two unaligned loads, and a sum waits two cycles or more for its last multiply-add. So the second
   vector of a pair runs one group of four taps behind the first: it then needs the same samples of y,
   and a load serves two multiply-adds. Every lag still sums its taps in order. */
#define ZERO(K, L) float32x4_t a##K = vdupq_n_f32(0), b##K = a##K;
#define BOTH(K, L) { const float32x4_t yy = vld1q_f32(yj + 8*K + L); a##K = XCORR_MADD(a##K, yy, xa, L); b##K = XCORR_MADD(b##K, yy, xb, L); }
#define HEAD(K, L) a##K = XCORR_MADD(a##K, vld1q_f32(yj + 8*K + L), xa, L);
#define LAST(K, L) b##K = XCORR_MADD(b##K, vld1q_f32(yj + 8*K + L), xb, L);
#define TAIL(K, L) a##K = XCORR_MADD(a##K, vld1q_f32(yj + 8*K), xa, 0); b##K = XCORR_MADD(b##K, vld1q_f32(yj + 8*K + 4), xa, 0);
#define SAVE(K, L) vst1q_f32(xcorr + 8*K, a##K); vst1q_f32(xcorr + 8*K + 4, b##K);
#define TAPS(EACH, M) EACH(M, 0) EACH(M, 1) EACH(M, 2) EACH(M, 3)
#define XCORR_PAIRS(NAME, EACH) \
static void NAME(const float *x, const float *y, float *xcorr, int len) \
{ \
   const float *yj = y; \
   float32x4_t xa = vld1q_f32(x), xb; \
   int j; \
   EACH(ZERO, 0) \
   celt_assert(len >= 4); \
   TAPS(EACH, HEAD) \
   for (j = 4; j < len - 3; j += 4) \
   { \
      xb = xa; \
      xa = vld1q_f32(x + j); \
      yj += 4; \
      TAPS(EACH, BOTH) \
   } \
   yj += 4; \
   xb = vld1q_f32(x + j - 4); \
   TAPS(EACH, LAST) \
   for (; j < len; j++) \
   { \
      xa = vld1q_dup_f32(x + j); \
      TAILS(EACH) \
      yj++; \
   } \
   EACH(SAVE, 0) \
}
#define TAILS(EACH) EACH(TAIL, 0)
#define PAIRS1(M, L) M(0, L)
#define PAIRS2(M, L) M(0, L) M(1, L)
#define PAIRS4(M, L) PAIRS2(M, L) M(2, L) M(3, L)
#define PAIRS5(M, L) PAIRS4(M, L) M(4, L)
XCORR_PAIRS(xcorr_8lags, PAIRS1)
XCORR_PAIRS(xcorr_16lags, PAIRS2)
XCORR_PAIRS(xcorr_32lags, PAIRS4)
XCORR_PAIRS(xcorr_40lags, PAIRS5)

XCORR_QUADS(xcorr_64lags, QUADS4, XCORR_ARGS, QZERO, , , )
XCORR_QUADS(xcorr_80lags, QUADS5, XCORR_ARGS, QZERO, , , )

void celt_pitch_xcorr_neon_exact(const float *x, const float *y, float *xcorr, int len, int max_pitch)
{
   int i = 0;
   celt_assert(max_pitch > 0);
   if (len >= 4)
   {
      while (len >= 16 && i < max_pitch - 63)
      {
         /* 224 = 80 + 80 + 64: fewer than 64 lags would take as long as 64 */
         const int left = max_pitch - i;
         if (left >= 160 || (left >= 80 && left < 128)) { xcorr_80lags(x, y + i, xcorr + i, len); i += 80; }
         else { xcorr_64lags(x, y + i, xcorr + i, len); i += 64; }
      }
      if (i < max_pitch - 39) { xcorr_40lags(x, y + i, xcorr + i, len); i += 40; }
      if (i < max_pitch - 31) { xcorr_32lags(x, y + i, xcorr + i, len); i += 32; }
      if (i < max_pitch - 15) { xcorr_16lags(x, y + i, xcorr + i, len); i += 16; }
      if (i < max_pitch - 7) { xcorr_8lags(x, y + i, xcorr + i, len); i += 8; }
   }
   for (; i < max_pitch - 3; i += 4)
   {
      float sum[4] = {0, 0, 0, 0};
      xcorr_kernel_neon_exact(x, y + i, sum, len);
      vst1q_f32(xcorr + i, vld1q_f32(sum));
   }
   for (; i < max_pitch; i++)
      xcorr[i] = celt_inner_prod_c(x, y + i, len);
}
