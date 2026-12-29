/* Copyright (c) 2018-2019 Mozilla
   Copyright (c) 2018 David Rowe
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

/* tanh4_approx() in assembly, for vec_tanh() and the convolutions.
 *
 * The same operations as the intrinsics in vec_neon.h. A multiply-add overwrites the
 * constant it adds to; a compiler copies the constant for it each time, but on current
 * cores loading it again is faster. */
#ifndef TANH_NEON_H
#define TANH_NEON_H

#if defined(__GNUC__) && defined(__aarch64__)

/* N1, D1, N0 and D0 of tanh4_approx(), then N2 and D2, and its limits */
static const float tanh_table[28] __attribute__((aligned(16))) = {
   96.39235687f, 96.39235687f, 96.39235687f, 96.39235687f,
   413.36801147f, 413.36801147f, 413.36801147f, 413.36801147f,
   952.52801514f, 952.52801514f, 952.52801514f, 952.52801514f,
   952.72399902f, 952.72399902f, 952.72399902f, 952.72399902f,
   0.60863042f, 11.88600922f, 0.f, 0.f,
   1.f, 1.f, 1.f, 1.f,
   -1.f, -1.f, -1.f, -1.f
};

/* tanh4_approx() of register v, step by step. x: its square, n and d: the two sums, r: one
   register more, all by number; [k] is tanh_table, v25 its N2 and D2, v26 and v27 the limits. */
#define TANH1(v, x) "fmul v" #x ".4s, v" #v ".4s, v" #v ".4s\n\t"
#define TANH2(n, d) "ldr q" #n ", [%[k]]\n\tldr q" #d ", [%[k], #16]\n\t"
#define TANH3(x, n, d) "fmla v" #n ".4s, v" #x ".4s, v25.s[0]\n\tfmla v" #d ".4s, v" #x ".4s, v25.s[1]\n\t"
#define TANH4(x, n, d, r) "ldr q" #r ", [%[k], #32]\n\tfmla v" #r ".4s, v" #x ".4s, v" #n ".4s\n\t" \
   "ldr q" #n ", [%[k], #48]\n\tfmla v" #n ".4s, v" #x ".4s, v" #d ".4s\n\t"
#define TANH5(v, n, r) "fmul v" #r ".4s, v" #r ".4s, v" #v ".4s\n\tfrecpe v" #n ".4s, v" #n ".4s\n\t"
#define TANH6(v, n, r) "fmul v" #v ".4s, v" #r ".4s, v" #n ".4s\n\t"
#define TANH7(v) "fmin v" #v ".4s, v" #v ".4s, v26.4s\n\t"
#define TANH8(v) "fmax v" #v ".4s, v" #v ".4s, v27.4s\n\t"

/* tanh4_approx() of 16*n values, n at least 1; y may be x */
static inline void tanh16_neon(float *y, const float *x, int n)
{
   __asm__ volatile(
      "ldp q25, q26, [%[k], #64]\n\tldr q27, [%[k], #96]\n"
      "1:\n\t"
      "ldp q0, q1, [%[x]], #32\n\tldp q2, q3, [%[x]], #32\n\t"
      TANH1(0, 4) TANH1(1, 5) TANH1(2, 6) TANH1(3, 7)
      TANH2(16, 20) TANH2(17, 21) TANH2(18, 22) TANH2(19, 23)
      TANH3(4, 16, 20) TANH3(5, 17, 21) TANH3(6, 18, 22) TANH3(7, 19, 23)
      TANH4(4, 16, 20, 29) TANH4(5, 17, 21, 30) TANH4(6, 18, 22, 31) TANH4(7, 19, 23, 20)
      TANH5(0, 16, 29) TANH5(1, 17, 30) TANH5(2, 18, 31) TANH5(3, 19, 20)
      TANH6(0, 16, 29) TANH6(1, 17, 30) TANH6(2, 18, 31) TANH6(3, 19, 20)
      TANH7(0) TANH7(1) TANH7(2) TANH7(3)
      TANH8(0) TANH8(1) TANH8(2) TANH8(3)
      "stp q0, q1, [%[y]], #32\n\tstp q2, q3, [%[y]], #32\n\t"
      "subs %w[n], %w[n], #1\n\t"
      "b.ne 1b\n\t"
      : [y] "+r" (y), [x] "+r" (x), [n] "+r" (n)
      : [k] "r" (tanh_table)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
        "v25", "v26", "v27", "v29", "v30", "v31", "cc", "memory");
}

#define TANH16_NEON
#endif

#endif
