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

/* the correlation kernel for many lags; for pitch_neon_exact.c and the DRED features. */
#ifndef XCORR_QUADS_NEON_H
#define XCORR_QUADS_NEON_H

#include "pitch_neon_exact.h"

/* 16*NQ lags at a time, in NQ groups of four vectors, each one group of four taps behind the one
   before: a load serves four multiply-adds. A sum waits four cycles for its last multiply-add, so it
   takes 16 sums or more to start four per cycle. len >= 16.

   The function NAME takes ARGS, which include XCORR_ARGS; START gives the sums their first values; INIT, STEP and DONE are work
   that runs before the first group of taps, beside each full one ((len - 12)/4 times) and at the end, for the DRED features. */
#if defined(__GNUC__) && !defined(__clang__) && defined(__OPTIMIZE__)
/* gcc would load all of y first and keep it on the stack, put the multiply-adds of one sum next to each
   other and copy x between registers. */
#define QFULL(Q, L) { \
   float32x4_t yy; \
   __asm__ __volatile__("ldr %q4, %5\n\tfmla %0.4s, %4.4s, %6.s[" #L "]\n\tfmla %1.4s, %4.4s, %7.s[" #L "]\n\t" \
      "fmla %2.4s, %4.4s, %8.s[" #L "]\n\tfmla %3.4s, %4.4s, %9.s[" #L "]" \
      : "+w"(a##Q), "+w"(b##Q), "+w"(c##Q), "+w"(d##Q), "=&w"(yy) \
      : "m"(*(const float (*)[4])(yj + 16*Q + L)), "w"(x0), "w"(x1), "w"(x2), "w"(x3)); }
#define QRELOAD(P) __asm__("" : "+r"(P))
#else
#define QFULL(Q, L) QTAP(Q, L)
#define QRELOAD(P)
#endif
#define QZERO(Q, L) float32x4_t a##Q = vdupq_n_f32(0), b##Q = a##Q, c##Q = a##Q, d##Q = a##Q;
#define QTAP(Q, L) { \
   const float32x4_t yy = vld1q_f32(yj + 16*Q + L); \
   if (first <= 0 && last >= 0) a##Q = XCORR_MADD(a##Q, yy, x0, L); \
   if (first <= 1 && last >= 1) b##Q = XCORR_MADD(b##Q, yy, x1, L); \
   if (first <= 2 && last >= 2) c##Q = XCORR_MADD(c##Q, yy, x2, L); \
   if (first <= 3 && last >= 3) d##Q = XCORR_MADD(d##Q, yy, x3, L); }
/* One group of taps for the vectors first to last of each group; both are constants. */
#define QSTEP(EACH, TAP, FIRST, LAST) { \
   enum { first = FIRST, last = LAST }; \
   if (first <= 0) x0 = vld1q_f32(xj); \
   if (first <= 1 && last >= 1) x1 = vld1q_f32(xj - 4); \
   if (first <= 2 && last >= 2) x2 = vld1q_f32(xj - 8); \
   if (last >= 3) x3 = vld1q_f32(xj - 12); \
   EACH(TAP, 0) EACH(TAP, 1) EACH(TAP, 2) EACH(TAP, 3) \
   xj += 4; yj += 4; }
#define QTAIL(Q, L) { \
   a##Q = XCORR_MADD(a##Q, vld1q_f32(yj + 16*Q), x0, 0); b##Q = XCORR_MADD(b##Q, vld1q_f32(yj + 16*Q + 4), x0, 0); \
   c##Q = XCORR_MADD(c##Q, vld1q_f32(yj + 16*Q + 8), x0, 0); d##Q = XCORR_MADD(d##Q, vld1q_f32(yj + 16*Q + 12), x0, 0); }
#define QSAVE(Q, L) \
   vst1q_f32(xcorr + 16*Q, a##Q); vst1q_f32(xcorr + 16*Q + 4, b##Q); \
   vst1q_f32(xcorr + 16*Q + 8, c##Q); vst1q_f32(xcorr + 16*Q + 12, d##Q);
#define XCORR_ARGS const float *x, const float *y, float *xcorr, int len
#define COMMA ,
#define XCORR_QUADS(NAME, EACH, ARGS, START, INIT, STEP, DONE) \
static void NAME(ARGS) \
{ \
   const float *xj = x, *yj = y; \
   float32x4_t x0, x1, x2, x3; \
   int j; \
   INIT \
   EACH(START, 0) \
   celt_assert(len >= 16); \
   QSTEP(EACH, QTAP, 0, 0) \
   QSTEP(EACH, QTAP, 0, 1) \
   QSTEP(EACH, QTAP, 0, 2) \
   for (j = 12; j < len - 3; j += 4) { QRELOAD(xj); STEP QSTEP(EACH, QFULL, 0, 3) } \
   QSTEP(EACH, QTAP, 1, 3) \
   QSTEP(EACH, QTAP, 2, 3) \
   QSTEP(EACH, QTAP, 3, 3) \
   yj = y + j; \
   for (; j < len; j++) \
   { \
      x0 = vld1q_dup_f32(x + j); \
      EACH(QTAIL, 0) \
      yj++; \
   } \
   EACH(QSAVE, 0) \
   DONE \
}
#define QUADS4(M, L) M(0, L) M(1, L) M(2, L) M(3, L)
#define QUADS5(M, L) QUADS4(M, L) M(4, L)

#endif
