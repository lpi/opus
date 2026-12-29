/* Copyright (c) 2018-2019 Mozilla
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

/* compute_conv2d_c() for the 3x3 kernels of the pitch estimator.
 *
 * The same operations as conv2d_3x3_float() in the same order: for every input
 * channel nine products are summed, the second one first, then the first and
 * the third to ninth each fused into it (what gcc and clang make of that
 * expression), and the sum is added to the output on its own. But four vectors
 * of one output channel go through all input channels, the bias and tanh before
 * the next four, and the rows are read where they are instead of being copied
 * together. The two layers there are have assembly of their own. */
#ifndef CONV2D_NEON_H
#define CONV2D_NEON_H

#include <arm_neon.h>
#include <stddef.h>
#include "nnet.h"
#include "os_support.h"
#include "arm/tanh_neon.h"

#if defined(__GNUC__)
#define CONV2D_INLINE static inline __attribute__((always_inline))
#else
#define CONV2D_INLINE static inline
#endif

/* n (at most 4) vectors of one output channel from column j on */
CONV2D_INLINE void conv2d_3x3_block(float *out, const float *w, const float *bias, int in_channels, const float *x0, const float *x1, const float *x2, int in_stride, const int n, const int tanh)
{
   float32x4_t y[4];
   int m, k;
#define EACH _Pragma("GCC unroll 4") for (k=0;k<n;k++)
#define TAP(x, h, w, lane) EACH s[k] = vfmaq_laneq_f32(s[k], vld1q_f32(&(x)[4*k+(h)]), w, lane)
   EACH y[k] = vdupq_n_f32(0);
   for (m=0;m<in_channels;m++) {
      float32x4_t s[4];
      const float32x4_t w0 = vld1q_f32(w), w4 = vld1q_f32(&w[4]), w8 = vld1q_dup_f32(&w[8]);
      EACH s[k] = vmulq_laneq_f32(vld1q_f32(&x0[4*k+1]), w0, 1);
      TAP(x0, 0, w0, 0);
      TAP(x0, 2, w0, 2);
      TAP(x1, 0, w0, 3);
      TAP(x1, 1, w4, 0);
      TAP(x1, 2, w4, 1);
      TAP(x2, 0, w4, 2);
      TAP(x2, 1, w4, 3);
      TAP(x2, 2, w8, 0);
      EACH y[k] = vaddq_f32(y[k], s[k]);
      w += 9;
      x0 += in_stride;
      x1 += in_stride;
      x2 += in_stride;
   }
   if (bias != NULL) EACH y[k] = vaddq_f32(y[k], vld1q_dup_f32(bias));
   if (tanh) EACH y[k] = tanh4_approx(y[k]);
   EACH vst1q_f32(&out[4*k], y[k]);
#undef TAP
#undef EACH
}

#if defined(__GNUC__) && defined(__aarch64__)
/* The two layers of the pitch estimator, 16 columns a round, in assembly. The core
   does four fused multiply-adds a cycle only with 16 sums in flight, and a compiler
   copies every constant of tanh4_approx() that a multiply-add overwrites. The rows
   go up one place in the state while they are in registers anyway. */

/* One input channel, four output channels, n rounds; w: weight t of the four channels
   in w[4*t], then their biases, four times each. */
static void conv2d_3x3_1to4(float *out, float *x0, float *x1, const float *x2, const float *w, ptrdiff_t hstride, ptrdiff_t n)
{
   float *y1 = out+hstride, *y2 = y1+hstride, *y3 = y2+hstride;
/* one input vector times one weight of each output channel */
#define FOUR(op, a, b, c, d, x, w) \
   op " v" #a ".4s, v" #x ".4s, v" #w ".s[0]\n\t" op " v" #b ".4s, v" #x ".4s, v" #w ".s[1]\n\t" \
   op " v" #c ".4s, v" #x ".4s, v" #w ".s[2]\n\t" op " v" #d ".4s, v" #x ".4s, v" #w ".s[3]\n\t"
#define TAP(op, row, o0, o1, o2, o3, w, store) \
   "ldur q28, [%[" row "], #" #o0 "]\n\tldur q29, [%[" row "], #" #o1 "]\n\t" \
   "ldur q30, [%[" row "], #" #o2 "]\n\tldur q31, [%[" row "], #" #o3 "]\n\t" \
   FOUR(op, 0, 4, 8, 12, 28, w) FOUR(op, 1, 5, 9, 13, 29, w) \
   FOUR(op, 2, 6, 10, 14, 30, w) FOUR(op, 3, 7, 11, 15, 31, w) store
#define KEEP(row) "stp q28, q29, [%[" row "]]\n\tstp q30, q31, [%[" row "], #32]\n\t"
#define BIAS(o, a, b, c, d) "ldr q28, [%[w], #" #o "]\n\t" \
   "fadd v" #a ".4s, v" #a ".4s, v28.4s\n\tfadd v" #b ".4s, v" #b ".4s, v28.4s\n\t" \
   "fadd v" #c ".4s, v" #c ".4s, v28.4s\n\tfadd v" #d ".4s, v" #d ".4s, v28.4s\n\t"
/* four vectors side by side: 10 % faster than one after the other on a Neoverse-V2. They need the
   registers of the weights, which every round loads again. */
#define TANH(a, b, c, d) \
   TANH1(a, 28) TANH1(b, 29) TANH1(c, 30) TANH1(d, 31) \
   TANH2(16, 20) TANH2(17, 21) TANH2(18, 22) TANH2(19, 23) \
   TANH3(28, 16, 20) TANH3(29, 17, 21) TANH3(30, 18, 22) TANH3(31, 19, 23) \
   TANH4(28, 16, 20, 24) TANH4(29, 17, 21, 20) TANH4(30, 18, 22, 21) TANH4(31, 19, 23, 22) \
   TANH5(a, 16, 24) TANH5(b, 17, 20) TANH5(c, 18, 21) TANH5(d, 19, 22) \
   TANH6(a, 16, 24) TANH6(b, 17, 20) TANH6(c, 18, 21) TANH6(d, 19, 22) \
   TANH7(a) TANH7(b) TANH7(c) TANH7(d) TANH8(a) TANH8(b) TANH8(c) TANH8(d)
#define SAVE(y, a, b, c, d) "stp q" #a ", q" #b ", [%[" y "]], #32\n\tstp q" #c ", q" #d ", [%[" y "]], #32\n\t"
   __asm__ volatile(
      "ldp q25, q26, [%[k], #64]\n\tldr q27, [%[k], #96]\n"
      "1:\n\t"
      "ldp q16, q17, [%[w]]\n\tldp q18, q19, [%[w], #32]\n\tldp q20, q21, [%[w], #64]\n\t"
      "ldp q22, q23, [%[w], #96]\n\tldr q24, [%[w], #128]\n\t"
      TAP("fmul", "x0", 4, 20, 36, 52, 17, "")
      TAP("fmla", "x0", 0, 16, 32, 48, 16, "")
      TAP("fmla", "x0", 8, 24, 40, 56, 18, "")
      TAP("fmla", "x1", 0, 16, 32, 48, 19, KEEP("x0"))
      TAP("fmla", "x1", 4, 20, 36, 52, 20, "")
      TAP("fmla", "x1", 8, 24, 40, 56, 21, "")
      TAP("fmla", "x2", 0, 16, 32, 48, 22, KEEP("x1"))
      TAP("fmla", "x2", 4, 20, 36, 52, 23, "")
      TAP("fmla", "x2", 8, 24, 40, 56, 24, "")
      "add %[x0], %[x0], #64\n\tadd %[x1], %[x1], #64\n\tadd %[x2], %[x2], #64\n\t"
      BIAS(144, 0, 1, 2, 3) BIAS(160, 4, 5, 6, 7) BIAS(176, 8, 9, 10, 11) BIAS(192, 12, 13, 14, 15)
      TANH(0, 1, 2, 3) TANH(4, 5, 6, 7) TANH(8, 9, 10, 11) TANH(12, 13, 14, 15)
      SAVE("y0", 0, 1, 2, 3) SAVE("y1", 4, 5, 6, 7) SAVE("y2", 8, 9, 10, 11) SAVE("y3", 12, 13, 14, 15)
      "subs %[n], %[n], #1\n\t"
      "b.ne 1b\n\t"
      : [y0] "+r" (out), [y1] "+r" (y1), [y2] "+r" (y2), [y3] "+r" (y3), [x0] "+r" (x0), [x1] "+r" (x1), [x2] "+r" (x2), [n] "+r" (n)
      : [w] "r" (w), [k] "r" (tanh_table)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
        "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory");
#undef FOUR
#undef TAP
#undef KEEP
#undef BIAS
#undef TANH
#undef SAVE
}

/* Four input channels, `stride` floats from one to the next, one output channel. Without tanh:
   a pass of its own over the 224 outputs is faster here. */
static void conv2d_3x3_4to1(float *out, float *x0, float *x1, const float *x2, const float *w, const float *bias, ptrdiff_t stride, ptrdiff_t n)
{
   const ptrdiff_t next = 4*stride, back = 64-4*next;
/* four vectors times weight l of register w, into registers a to a+3 */
#define TAP(op, a, b, c, d, row, o0, o1, o2, o3, w, l, store) \
   "ldur q8, [%[" row "], #" #o0 "]\n\tldur q9, [%[" row "], #" #o1 "]\n\t" \
   "ldur q10, [%[" row "], #" #o2 "]\n\tldur q11, [%[" row "], #" #o3 "]\n\t" store \
   op " v" #a ".4s, v8.4s, v" #w ".s[" #l "]\n\t" op " v" #b ".4s, v9.4s, v" #w ".s[" #l "]\n\t" \
   op " v" #c ".4s, v10.4s, v" #w ".s[" #l "]\n\t" op " v" #d ".4s, v11.4s, v" #w ".s[" #l "]\n\t"
#define KEEP(row) "stp q8, q9, [%[" row "]]\n\tstp q10, q11, [%[" row "], #32]\n\t"
/* one input channel, its nine weights, and the way to the next one */
#define CHANNEL(a, b, c, d, w0, l0, w1, l1, w2, l2, w3, l3, w4, l4, w5, l5, w6, l6, w7, l7, w8, l8, step) \
   TAP("fmul", a, b, c, d, "x0", 4, 20, 36, 52, w1, l1, "") \
   TAP("fmla", a, b, c, d, "x0", 0, 16, 32, 48, w0, l0, "") \
   TAP("fmla", a, b, c, d, "x0", 8, 24, 40, 56, w2, l2, "") \
   TAP("fmla", a, b, c, d, "x1", 0, 16, 32, 48, w3, l3, KEEP("x0")) \
   TAP("fmla", a, b, c, d, "x1", 4, 20, 36, 52, w4, l4, "") \
   TAP("fmla", a, b, c, d, "x1", 8, 24, 40, 56, w5, l5, "") \
   TAP("fmla", a, b, c, d, "x2", 0, 16, 32, 48, w6, l6, KEEP("x1")) \
   TAP("fmla", a, b, c, d, "x2", 4, 20, 36, 52, w7, l7, "") \
   TAP("fmla", a, b, c, d, "x2", 8, 24, 40, 56, w8, l8, "") \
   "add %[x0], %[x0], %[" step "]\n\tadd %[x1], %[x1], %[" step "]\n\tadd %[x2], %[x2], %[" step "]\n\t"
#define ADD(x0, x1, x2, x3) "fadd v0.4s, v0.4s, v" #x0 ".4s\n\tfadd v1.4s, v1.4s, v" #x1 ".4s\n\t" \
   "fadd v2.4s, v2.4s, v" #x2 ".4s\n\tfadd v3.4s, v3.4s, v" #x3 ".4s\n\t"
   __asm__ volatile(
      "ldp q16, q17, [%[w]]\n\tldp q18, q19, [%[w], #32]\n\tldp q20, q21, [%[w], #64]\n\t"
      "ldp q22, q23, [%[w], #96]\n\tldr q24, [%[w], #128]\n\tld1r {v28.4s}, [%[b]]\n"
      "1:\n\t"
      CHANNEL(0, 1, 2, 3, 16,0, 16,1, 16,2, 16,3, 17,0, 17,1, 17,2, 17,3, 18,0, "next")
      CHANNEL(4, 5, 6, 7, 18,1, 18,2, 18,3, 19,0, 19,1, 19,2, 19,3, 20,0, 20,1, "next") ADD(4, 5, 6, 7)
      CHANNEL(4, 5, 6, 7, 20,2, 20,3, 21,0, 21,1, 21,2, 21,3, 22,0, 22,1, 22,2, "next") ADD(4, 5, 6, 7)
      CHANNEL(4, 5, 6, 7, 22,3, 23,0, 23,1, 23,2, 23,3, 24,0, 24,1, 24,2, 24,3, "next") ADD(4, 5, 6, 7)
      ADD(28, 28, 28, 28)
      "add %[x0], %[x0], %[back]\n\tadd %[x1], %[x1], %[back]\n\tadd %[x2], %[x2], %[back]\n\t"
      "stp q0, q1, [%[y]], #32\n\tstp q2, q3, [%[y]], #32\n\t"
      "subs %[n], %[n], #1\n\t"
      "b.ne 1b\n\t"
      : [y] "+r" (out), [x0] "+r" (x0), [x1] "+r" (x1), [x2] "+r" (x2), [n] "+r" (n)
      : [w] "r" (w), [b] "r" (bias), [next] "r" (next), [back] "r" (back)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v28", "cc", "memory");
#undef TAP
#undef KEEP
#undef CHANNEL
#undef ADD
}

#ifndef __clang__
/* The same for two frames in a row, whose rows are x0, x1, x2 and x1, x2, x3: a load for
   every product is what limits one frame, and here two rows serve both. x2 and x3 become
   the state. No tanh. */
static void conv2d_3x3_4to1_pair(float *y, float *z, float *x0, float *x1, const float *x2, const float *x3, const float *w, const float *bias, ptrdiff_t stride, ptrdiff_t n)
{
   const ptrdiff_t next = 4*stride, back = 64-4*next;
#define LOAD(row, o0, o1, o2, o3) \
   "ldur q24, [%[" row "], #" #o0 "]\n\tldur q25, [%[" row "], #" #o1 "]\n\t" \
   "ldur q26, [%[" row "], #" #o2 "]\n\tldur q27, [%[" row "], #" #o3 "]\n\t"
#define L0(row) LOAD(row, 0, 16, 32, 48)
#define L1(row) LOAD(row, 4, 20, 36, 52)
#define L2(row) LOAD(row, 8, 24, 40, 56)
#define KEEP(row) "stp q24, q25, [%[" row "]]\n\tstp q26, q27, [%[" row "], #32]\n\t"
#define MUL(op, a, b, c, d, w, l) \
   op " v" #a ".4s, v24.4s, v" #w ".s[" #l "]\n\t" op " v" #b ".4s, v25.4s, v" #w ".s[" #l "]\n\t" \
   op " v" #c ".4s, v26.4s, v" #w ".s[" #l "]\n\t" op " v" #d ".4s, v27.4s, v" #w ".s[" #l "]\n\t"
#define CHANNEL(a, b, c, d, e, f, g, h, w0, l0, w1, l1, w2, l2, w3, l3, w4, l4, w5, l5, w6, l6, w7, l7, w8, l8) \
   L1("x0") MUL("fmul", a, b, c, d, w1, l1) \
   L0("x0") MUL("fmla", a, b, c, d, w0, l0) \
   L2("x0") MUL("fmla", a, b, c, d, w2, l2) \
   L0("x1") MUL("fmla", a, b, c, d, w3, l3) \
   L1("x1") MUL("fmla", a, b, c, d, w4, l4) MUL("fmul", e, f, g, h, w1, l1) \
   L0("x1") MUL("fmla", e, f, g, h, w0, l0) \
   L2("x1") MUL("fmla", a, b, c, d, w5, l5) MUL("fmla", e, f, g, h, w2, l2) \
   L0("x2") KEEP("x0") MUL("fmla", a, b, c, d, w6, l6) MUL("fmla", e, f, g, h, w3, l3) \
   L1("x2") MUL("fmla", a, b, c, d, w7, l7) MUL("fmla", e, f, g, h, w4, l4) \
   L2("x2") MUL("fmla", a, b, c, d, w8, l8) MUL("fmla", e, f, g, h, w5, l5) \
   L0("x3") KEEP("x1") MUL("fmla", e, f, g, h, w6, l6) \
   L1("x3") MUL("fmla", e, f, g, h, w7, l7) \
   L2("x3") MUL("fmla", e, f, g, h, w8, l8) \
   "add %[x0], %[x0], %[next]\n\tadd %[x1], %[x1], %[next]\n\tadd %[x2], %[x2], %[next]\n\tadd %[x3], %[x3], %[next]\n\t"
#define ADD1(a, b) "fadd v" #a ".4s, v" #a ".4s, v" #b ".4s\n\t"
#define ADD ADD1(0, 8) ADD1(1, 9) ADD1(2, 10) ADD1(3, 11) ADD1(4, 12) ADD1(5, 13) ADD1(6, 14) ADD1(7, 15)
   __asm__ volatile(
      "ldp q16, q17, [%[w]]\n\tldp q18, q19, [%[w], #32]\n\tldp q20, q21, [%[w], #64]\n\t"
      "ldp q22, q23, [%[w], #96]\n\tldr q28, [%[w], #128]\n\tld1r {v29.4s}, [%[b]]\n"
      "1:\n\t"
      CHANNEL(0, 1, 2, 3, 4, 5, 6, 7, 16,0, 16,1, 16,2, 16,3, 17,0, 17,1, 17,2, 17,3, 18,0)
      CHANNEL(8, 9, 10, 11, 12, 13, 14, 15, 18,1, 18,2, 18,3, 19,0, 19,1, 19,2, 19,3, 20,0, 20,1) ADD
      CHANNEL(8, 9, 10, 11, 12, 13, 14, 15, 20,2, 20,3, 21,0, 21,1, 21,2, 21,3, 22,0, 22,1, 22,2) ADD
      CHANNEL(8, 9, 10, 11, 12, 13, 14, 15, 22,3, 23,0, 23,1, 23,2, 23,3, 28,0, 28,1, 28,2, 28,3) ADD
      ADD1(0, 29) ADD1(1, 29) ADD1(2, 29) ADD1(3, 29) ADD1(4, 29) ADD1(5, 29) ADD1(6, 29) ADD1(7, 29)
      "add %[x0], %[x0], %[back]\n\tadd %[x1], %[x1], %[back]\n\tadd %[x2], %[x2], %[back]\n\tadd %[x3], %[x3], %[back]\n\t"
      "stp q0, q1, [%[y]], #32\n\tstp q2, q3, [%[y]], #32\n\t"
      "stp q4, q5, [%[z]], #32\n\tstp q6, q7, [%[z]], #32\n\t"
      "subs %[n], %[n], #1\n\t"
      "b.ne 1b\n\t"
      : [y] "+r" (y), [z] "+r" (z), [x0] "+r" (x0), [x1] "+r" (x1), [x2] "+r" (x2), [x3] "+r" (x3), [n] "+r" (n)
      : [w] "r" (w), [b] "r" (bias), [next] "r" (next), [back] "r" (back)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "cc", "memory");
#undef LOAD
#undef L0
#undef L1
#undef L2
#undef KEEP
#undef MUL
#undef CHANNEL
#undef ADD1
#undef ADD
}
#endif

/* The columns done with these two, 0 for other layers; their place in the state is up to date then. */
static int conv2d_3x3_asm(const Conv2dLayer *conv, float *out, float *mem, const float *in, int height, int hstride, int activation)
{
   int i, j;
   const int n = height/16;
   float *x1 = &mem[conv->in_channels*(height+2)];
   if (n == 0 || (height&3) || activation != ACTIVATION_TANH || conv->bias == NULL) return 0;
   /* C adds the first channel's sum to 0, which only makes a difference for -0, and then only
      if all the others and the bias are -0 too: a bias of 0 instead of -0 has the same effect. */
   if (conv->in_channels == 1 && conv->out_channels == 4) {
      float w[52];
      for (j=0;j<4;j++) {
         for (i=0;i<9;i++) w[4*i+j] = conv->float_weights[9*j+i];
         for (i=0;i<4;i++) w[36+4*j+i] = conv->bias[j] + 0.f;
      }
      conv2d_3x3_1to4(out, mem, x1, in, w, hstride, n);
   } else if (conv->in_channels == 4 && conv->out_channels == 1) {
      const float bias = conv->bias[0] + 0.f;
      conv2d_3x3_4to1(out, mem, x1, in, conv->float_weights, &bias, height+2, n);
      tanh16_neon(out, out, n);
   } else return 0;
   return 16*n;
}
#else
#define conv2d_3x3_asm(conv, out, mem, in, height, hstride, activation) 0
#endif

/* height at least 4, a 3x3 kernel */
static void conv2d_3x3_neon(const Conv2dLayer *conv, float *out, float *mem, const float *in, int height, int hstride, int activation)
{
   int i, j;
   const int in_channels = conv->in_channels;
   const int in_stride = height+2;
   const int time_stride = in_channels*in_stride;
   float *x1 = &mem[time_stride];
   const int done = conv2d_3x3_asm(conv, out, mem, in, height, hstride, activation);
   for (i=0;i<conv->out_channels;i++) {
      const float *w = &conv->float_weights[i*in_channels*9];
      const float *bias = conv->bias != NULL ? &conv->bias[i] : NULL;
      float *y = &out[i*hstride];
      j = done;
      if (activation == ACTIVATION_TANH) {
         for (;j<height-15;j+=16) conv2d_3x3_block(&y[j], w, bias, in_channels, &mem[j], &x1[j], &in[j], in_stride, 4, 1);
         for (;j<height-3;j+=4) conv2d_3x3_block(&y[j], w, bias, in_channels, &mem[j], &x1[j], &in[j], in_stride, 1, 1);
      } else {
         for (;j<height-15;j+=16) conv2d_3x3_block(&y[j], w, bias, in_channels, &mem[j], &x1[j], &in[j], in_stride, 4, 0);
         for (;j<height-3;j+=4) conv2d_3x3_block(&y[j], w, bias, in_channels, &mem[j], &x1[j], &in[j], in_stride, 1, 0);
      }
      if (j < height) {
         /* the last vector again for the columns that are left */
         float last[4];
         const int k = height-4;
         conv2d_3x3_block(last, w, bias, in_channels, &mem[k], &x1[k], &in[k], in_stride, 1, 0);
         OPUS_COPY(&y[j], &last[j-k], height-j);
      }
      /* vec_tanh() has another formula for the last height%4 */
      if (activation != ACTIVATION_TANH) compute_activation_c(y, y, height, activation);
      else if (j < height) compute_activation_c(&y[j], &y[j], height-j, activation);
   }
   if (done == 0) {
      OPUS_COPY(mem, x1, time_stride);
      OPUS_COPY(x1, in, time_stride);
   } else for (i=0;i<in_channels;i++) {
      OPUS_COPY(&mem[i*in_stride+done], &x1[i*in_stride+done], in_stride-done);
      OPUS_COPY(&x1[i*in_stride+done], &in[i*in_stride+done], in_stride-done);
   }
}

#if defined(CONV2D_PAIR)
/* compute_conv2d() for in and then in2, if there is a faster way for this layer; 0 if not. */
static int conv2d_3x3_pair(const Conv2dLayer *conv, float *out, float *out2, float *mem, const float *in, const float *in2, int height, int activation)
{
   int i;
   const int in_stride = height+2;
   float *x1 = &mem[4*in_stride];
   float bias;
   if (conv->ktime != 3 || conv->kheight != 3 || conv->in_channels != 4 || conv->out_channels != 1 || conv->bias == NULL
      || height < 16 || (height&15) || activation != ACTIVATION_TANH) return 0;
   /* see conv2d_3x3_asm() */
   bias = conv->bias[0] + 0.f;
   conv2d_3x3_4to1_pair(out, out2, mem, x1, in, in2, conv->float_weights, &bias, in_stride, height/16);
   tanh16_neon(out, out, height/16);
   tanh16_neon(out2, out2, height/16);
   for (i=0;i<4;i++) {
      OPUS_COPY(&mem[i*in_stride+height], &in[i*in_stride+height], 2);
      OPUS_COPY(&x1[i*in_stride+height], &in2[i*in_stride+height], 2);
   }
   return 1;
}
#endif

#endif
