/* Copyright (c) 2018 David Rowe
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

/* strips of 96 and 64 rows of a dense float layer.
 *
 * Every output sums its columns in order with one fused multiply-add each, as
 * in sgemv16x1(). In assembly because the 24 sums, the input and the weights
 * need every register: gcc spills some of the sums in the loop. */
#ifndef SGEMV_NEON_H
#define SGEMV_NEON_H

#include <arm_neon.h>

/* 16 rows of a column, x in lane l of v31 */
#define SGEMV_G(o, o2, a, b, c, d, l) \
   "ldp q24, q25, [%[w], #" #o "]\n\t" \
   "ldp q26, q27, [%[w], #" #o2 "]\n\t" \
   "fmla v" #a ".4s, v24.4s, v31.s[" #l "]\n\t" \
   "fmla v" #b ".4s, v25.4s, v31.s[" #l "]\n\t" \
   "fmla v" #c ".4s, v26.4s, v31.s[" #l "]\n\t" \
   "fmla v" #d ".4s, v27.4s, v31.s[" #l "]\n\t"
#define SGEMV_COL64(l) \
   SGEMV_G(0, 32, 0, 1, 2, 3, l) SGEMV_G(64, 96, 4, 5, 6, 7, l) \
   SGEMV_G(128, 160, 8, 9, 10, 11, l) SGEMV_G(192, 224, 12, 13, 14, 15, l)
#define SGEMV_COL96(l) \
   SGEMV_COL64(l) SGEMV_G(256, 288, 16, 17, 18, 19, l) SGEMV_G(320, 352, 20, 21, 22, 23, l)
#define SGEMV_NEXT "add %[w], %[w], %[stride]\n\t"
#define SGEMV_ZERO4(a, b, c, d) \
   "movi v" #a ".4s, #0\n\tmovi v" #b ".4s, #0\n\tmovi v" #c ".4s, #0\n\tmovi v" #d ".4s, #0\n\t"
#define SGEMV_ST4(o, o2, a, b, c, d) \
   "stp q" #a ", q" #b ", [%[y], #" #o "]\n\tstp q" #c ", q" #d ", [%[y], #" #o2 "]\n\t"
#define SGEMV_ZERO64 SGEMV_ZERO4(0, 1, 2, 3) SGEMV_ZERO4(4, 5, 6, 7) SGEMV_ZERO4(8, 9, 10, 11) SGEMV_ZERO4(12, 13, 14, 15)
#define SGEMV_ST64 SGEMV_ST4(0, 32, 0, 1, 2, 3) SGEMV_ST4(64, 96, 4, 5, 6, 7) SGEMV_ST4(128, 160, 8, 9, 10, 11) SGEMV_ST4(192, 224, 12, 13, 14, 15)

#define SGEMV_ASM(zero, col, store) \
   __asm__ volatile( \
      zero \
      "subs %w[n], %w[n], #4\n\t" \
      "b.lt 2f\n" \
      "1:\n\t" \
      "ldr q31, [%[x]], #16\n\t" \
      col(0) SGEMV_NEXT col(1) SGEMV_NEXT col(2) SGEMV_NEXT col(3) SGEMV_NEXT \
      "subs %w[n], %w[n], #4\n\t" \
      "b.ge 1b\n" \
      "2:\n\t" \
      "adds %w[n], %w[n], #4\n\t" \
      "b.le 4f\n" \
      "3:\n\t" \
      "ldr s31, [%[x]], #4\n\t" \
      col(0) SGEMV_NEXT \
      "subs %w[n], %w[n], #1\n\t" \
      "b.gt 3b\n" \
      "4:\n\t" \
      store \
      : [w] "+r" (w), [x] "+r" (x), [n] "+r" (cols) \
      : [y] "r" (y), [stride] "r" (stride) \
      : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", \
        "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", \
        "v25", "v26", "v27", "v31")

static inline void sgemv_strip96(float *y, const float *w, int cols, int col_stride, const float *x)
{
   const long stride = 4*(long)col_stride;
   SGEMV_ASM(SGEMV_ZERO64 SGEMV_ZERO4(16, 17, 18, 19) SGEMV_ZERO4(20, 21, 22, 23), SGEMV_COL96,
             SGEMV_ST64 SGEMV_ST4(256, 288, 16, 17, 18, 19) SGEMV_ST4(320, 352, 20, 21, 22, 23));
}

static inline void sgemv_strip64(float *y, const float *w, int cols, int col_stride, const float *x)
{
   const long stride = 4*(long)col_stride;
   SGEMV_ASM(SGEMV_ZERO64, SGEMV_COL64, SGEMV_ST64);
}

#endif
