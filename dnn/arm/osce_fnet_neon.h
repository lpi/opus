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

/* AArch64 NEON for the layers of the LACE and NoLACE feature nets that run on each of the four subframes: one pass over the weights.
 *
 * The first layer's weights are 66 KB, more than the L1 cache, so four calls read them from L2 four times. Here each vector of weights
 * is loaded once for the four inputs. Same output: each of the 4 x 96 sums adds its columns in order, with one fused multiply-add each, as
 * sgemv() does. A sum that stops at the end of a block of columns goes on from the same value in the next one.
 */
#ifndef OSCE_FNET_NEON_H
#define OSCE_FNET_NEON_H

#include <arm_neon.h>
#include "nnet.h"
#include "cpu_support.h"
#include "arm/osce_int8.h"
#include "arm/vec_neon_dotprod.h"

#define OSCE_INT8_MAX_INPUTS 320

/* a + b * c. An unoptimised gcc build rounds twice, as the C there does (see pitch_neon_exact.h). */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define OSCE_MLA(a, b, c) vfmaq_f32(a, b, c)
#else
#define OSCE_MLA(a, b, c) vaddq_f32(a, vmulq_f32(b, c))
#endif

/* o[4*i + q] = x[q*stride + i] */
static OPUS_INLINE void osce_interleave4(float *o, const float *x, int stride, int n)
{
   int i;
   for (i = 0; i < n - 3; i += 4)
   {
      float32x4x4_t v;
      v.val[0] = vld1q_f32(x + i);
      v.val[1] = vld1q_f32(x + stride + i);
      v.val[2] = vld1q_f32(x + 2*stride + i);
      v.val[3] = vld1q_f32(x + 3*stride + i);
      vst4q_f32(o + 4*i, v);
   }
   for (; i < n; i++)
   {
      o[4*i] = x[i];
      o[4*i + 1] = x[stride + i];
      o[4*i + 2] = x[2*stride + i];
      o[4*i + 3] = x[3*stride + i];
   }
}

/* memcmp(a, b, n * sizeof(float)) == 0 for n >= 4. musl's goes byte by byte. */
static OPUS_INLINE int osce_same_bits(const float *a, const float *b, int n)
{
   uint32x4_t d = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a + n - 4)), vreinterpretq_u32_f32(vld1q_f32(b + n - 4)));
   int i;
   for (i = 0; i < n - 4; i += 4) d = vorrq_u32(d, veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a + i)), vreinterpretq_u32_f32(vld1q_f32(b + i))));
   return vmaxvq_u32(d) == 0;
}

/* The three inner loops of osce_linear4_neon. They are assembly because gcc loads the weights early and then has no register left for some
 * of the 24 sums; from the stack, each of those waits for its own store. Which ones
 * changes with every change around the call. */
#define FNET_CLOBBERS "v0", "v1", "v2", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
   "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory", "cc"

/* 96 rows, n columns, input 0; the sums start at 0 and go to y[0 .. 95]. */
static OPUS_INLINE void osce_fnet_one(float *y, const float *w, const float *x, int n)
{
   long left = n, step = 16;
#define ZERO(a, b, c, d) "movi v" #a ".4s, #0\n movi v" #b ".4s, #0\n movi v" #c ".4s, #0\n movi v" #d ".4s, #0\n"
#define W2(o, a, b) "ldp q1, q2, [%[w]" o "\n fmla v" #a ".4s, v1.4s, v0.4s\n fmla v" #b ".4s, v2.4s, v0.4s\n"
#define OUT(o, a, b, c, d) "stp q" #a ", q" #b ", [%[y], #" #o "]\n stp q" #c ", q" #d ", [%[y], #" #o "+32]\n"
   __asm__ volatile(
      ZERO(8, 9, 10, 11) ZERO(12, 13, 14, 15) ZERO(16, 17, 18, 19) ZERO(20, 21, 22, 23) ZERO(24, 25, 26, 27) ZERO(28, 29, 30, 31)
      "1:\n"
      "ld1r {v0.4s}, [%[x]], %[step]\n"
      "subs %[left], %[left], #1\n"
      W2("]", 8, 9) W2(", #32]", 10, 11) W2(", #64]", 12, 13) W2(", #96]", 14, 15) W2(", #128]", 16, 17) W2(", #160]", 18, 19)
      W2(", #192]", 20, 21) W2(", #224]", 22, 23) W2(", #256]", 24, 25) W2(", #288]", 26, 27) W2(", #320]", 28, 29) W2(", #352]", 30, 31)
      "add %[w], %[w], #384\n"
      "b.ne 1b\n"
      OUT(0, 8, 9, 10, 11) OUT(64, 12, 13, 14, 15) OUT(128, 16, 17, 18, 19) OUT(192, 20, 21, 22, 23) OUT(256, 24, 25, 26, 27) OUT(320, 28, 29, 30, 31)
      : [w] "+r" (w), [x] "+r" (x), [left] "+r" (left)
      : [step] "r" (step), [y] "r" (y)
      : FNET_CLOBBERS);
#undef ZERO
#undef W2
#undef OUT
}

/* 48 rows, n columns, inputs 0 and 2; the sums of both go on from y[0 .. 47] and go to y[0 .. 47] and y[N ..] for input 0, z[0 .. 47] and
 * z[N ..] for input 2. */
static OPUS_INLINE void osce_fnet_pair(float *y, float *z, const float *w, const float *x, int N, int n)
{
   const float *y1 = y + N, *z1 = z + N;
   long left = n, step = N*4 - 160;
#define IN(p, a, b, c, d, e, f, g, h, i, j, k, l) \
   "ldp q" #a ", q" #b ", [%[" p "]]\n ldp q" #c ", q" #d ", [%[" p "], #32]\n ldp q" #e ", q" #f ", [%[" p "], #64]\n" \
   "ldp q" #g ", q" #h ", [%[" p "], #96]\n ldp q" #i ", q" #j ", [%[" p "], #128]\n ldp q" #k ", q" #l ", [%[" p "], #160]\n"
#define W2(o, a, b, c, d) \
   "ldp q1, q2, [%[w]" o "\n" \
   "fmla v" #a ".4s, v1.4s, v0.s[0]\n fmla v" #b ".4s, v2.4s, v0.s[0]\n" \
   "fmla v" #c ".4s, v1.4s, v0.s[2]\n fmla v" #d ".4s, v2.4s, v0.s[2]\n"
#define OUT(p, a, b, c, d, e, f, g, h, i, j, k, l) \
   "stp q" #a ", q" #b ", [%[" p "]]\n stp q" #c ", q" #d ", [%[" p "], #32]\n stp q" #e ", q" #f ", [%[" p "], #64]\n" \
   "stp q" #g ", q" #h ", [%[" p "], #96]\n stp q" #i ", q" #j ", [%[" p "], #128]\n stp q" #k ", q" #l ", [%[" p "], #160]\n"
   __asm__ volatile(
      IN("y", 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19) IN("y", 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)
      "1:\n"
      "ldr q0, [%[x]], #16\n"
      "subs %[left], %[left], #1\n"
      W2("]", 8, 9, 20, 21) W2(", #32]", 10, 11, 22, 23) W2(", #64]", 12, 13, 24, 25)
      W2(", #96]", 14, 15, 26, 27) W2(", #128]", 16, 17, 28, 29) W2(", #160]!", 18, 19, 30, 31)
      "add %[w], %[w], %[step]\n"
      "b.ne 1b\n"
      OUT("y", 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19) OUT("y1", 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
      OUT("z", 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31) OUT("z1", 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)
      : [w] "+r" (w), [x] "+r" (x), [left] "+r" (left)
      : [step] "r" (step), [y] "r" (y), [y1] "r" (y1), [z] "r" (z), [z1] "r" (z1)
      : FNET_CLOBBERS);
#undef IN
#undef W2
#undef OUT
}

/* 24 rows, n columns, four inputs; the sums go on from y[q*N .. q*N + 23]. */
static OPUS_INLINE void osce_fnet_quad(float *y, const float *w, const float *x, int N, int n)
{
   float *y1 = y + N, *y2 = y + 2*N, *y3 = y + 3*N;
   long left = n, step = N*4 - 64;
#define SUMS(op, p, a, b, c, d, e, f) \
   op " q" #a ", q" #b ", [%[" p "]]\n " op " q" #c ", q" #d ", [%[" p "], #32]\n " op " q" #e ", q" #f ", [%[" p "], #64]\n"
#define ALL(op) SUMS(op, "y", 8, 9, 10, 11, 12, 13) SUMS(op, "y1", 14, 15, 16, 17, 18, 19) \
   SUMS(op, "y2", 20, 21, 22, 23, 24, 25) SUMS(op, "y3", 26, 27, 28, 29, 30, 31)
#define W2(o, a, b, c, d, e, f, g, h) \
   "ldp q1, q2, [%[w]" o "\n" \
   "fmla v" #a ".4s, v1.4s, v0.s[0]\n fmla v" #b ".4s, v2.4s, v0.s[0]\n fmla v" #c ".4s, v1.4s, v0.s[1]\n fmla v" #d ".4s, v2.4s, v0.s[1]\n" \
   "fmla v" #e ".4s, v1.4s, v0.s[2]\n fmla v" #f ".4s, v2.4s, v0.s[2]\n fmla v" #g ".4s, v1.4s, v0.s[3]\n fmla v" #h ".4s, v2.4s, v0.s[3]\n"
   __asm__ volatile(
      ALL("ldp")
      "1:\n"
      "ldr q0, [%[x]], #16\n"
      "subs %[left], %[left], #1\n"
      W2("]", 8, 9, 14, 15, 20, 21, 26, 27) W2(", #32]", 10, 11, 16, 17, 22, 23, 28, 29) W2(", #64]!", 12, 13, 18, 19, 24, 25, 30, 31)
      "add %[w], %[w], %[step]\n"
      "b.ne 1b\n"
      ALL("stp")
      : [w] "+r" (w), [x] "+r" (x), [left] "+r" (left)
      : [step] "r" (step), [y] "r" (y), [y1] "r" (y1), [y2] "r" (y2), [y3] "r" (y3)
      : FNET_CLOBBERS);
#undef SUMS
#undef ALL
#undef W2
}

/* compute_linear for a float layer whose number of outputs N is a multiple of 48, on four interleaved inputs: input q gives
 * out[q*N .. q*N + N - 1]. In the first `same` columns inputs 0 and 1 are equal, and 2 and 3: their sums start with the same terms,
 * so those are added up once for each pair. In the first `all` (at most `same`) columns the four are equal: once for all. */
static void osce_linear4_neon(const LinearLayer *layer, float *out, const float *x, int all, int same)
{
   const int M = layer->nb_inputs, N = layer->nb_outputs;
   int b, i, q;
   celt_assert((N == 96 || (N % 48 == 0 && all == 0)) && layer->float_weights != NULL && layer->weights_idx == NULL && layer->bias != NULL && layer->diag == NULL);
   if (all) osce_fnet_one(out, layer->float_weights, x, all);
   else OPUS_CLEAR(out, same ? N : 4*N);
   if (same) for (i = 0; i < N; i += 48) osce_fnet_pair(out + i, out + 2*N + i, layer->float_weights + all*N + i, x + 4*all, N, same - all);
   for (b = same; b < M; b += 48)
      for (i = 0; i < N; i += 24) osce_fnet_quad(out + i, layer->float_weights + b*N + i, x + 4*b, N, IMIN(48, M - b));
   for (q = 0; q < 4; q++)
      for (i = 0; i < N; i += 4) vst1q_f32(out + q*N + i, vaddq_f32(vld1q_f32(out + q*N + i), vld1q_f32(layer->bias + i)));
}

/* The input of an int8 layer: 16 floats */
static OPUS_INLINE int8x16_t osce_quantize16(const float *in)
{
   int32x4_t a[4];
   int k;
   _Pragma("GCC unroll 4")
   for (k = 0; k < 4; k++) a[k] = vcvtnq_s32_f32(vmulq_f32(vdupq_n_f32(127.f), vld1q_f32(in + 4*k)));
   return vuzp1q_s8(vreinterpretq_s8_s16(vuzp1q_s16(vreinterpretq_s16_s32(a[0]), vreinterpretq_s16_s32(a[1]))),
      vreinterpretq_s8_s16(vuzp1q_s16(vreinterpretq_s16_s32(a[2]), vreinterpretq_s16_s32(a[3]))));
}

/* compute_linear, and tanh if asked for, on four inputs: input q is in[q*stride ..], or x if the layer is int8; its output out[q*N ..]. */
static void osce_linear4_quantized(const LinearLayer *layer, float *out, const opus_int8 *x, const float *in, int stride, int tanh, int arch)
{
   const int M = layer->nb_inputs, N = layer->nb_outputs;
   int q;
   if (layer->float_weights != NULL || layer->weights == NULL || layer->weights_idx != NULL || layer->bias == NULL || layer->diag != NULL || (N & 7) != 0)
   {
      for (q = 0; q < 4; q++) compute_linear(layer, out + q*N, in + q*stride, arch);
      if (tanh) compute_activation(out, out, 4*N, ACTIVATION_TANH, arch);
   }
#if defined(OPUS_ARM_DOTPROD_DISPATCH)
   else if (arch & OPUS_ARCHMASK) opus_osce_int8x4_dotprod(out, layer->weights, layer->scale, layer->bias, N, M, x, tanh);
#endif
   else osce_int8x4_neon(out, layer->weights, layer->scale, layer->bias, N, M, x, tanh);
}

/* compute_linear of n layers on the same four inputs: input q is in[q*M ..], its output for layer l out[l][q*N ..]. */
static void osce_linear4_int8(const LinearLayer *const *layers, float *const *out, int n, const float *in, int arch)
{
   const int M = layers[0]->nb_inputs;
   opus_int8 x[4 * OSCE_INT8_MAX_INPUTS];
   int j, l, q;
   celt_assert((M & 15) == 0 && M <= OSCE_INT8_MAX_INPUTS);
   for (j = 0; j < M; j += 16)
   {
      int32x4x4_t v;
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) v.val[q] = vreinterpretq_s32_s8(osce_quantize16(in + q*M + j));
      vst4q_s32((int32_t *)(void *)(x + 4*j), v);
   }
   for (l = 0; l < n; l++)
   {
      celt_assert(layers[l]->nb_inputs == M);
      osce_linear4_quantized(layers[l], out[l], x, in, M, 0, arch);
   }
}

/* compute_generic_gru after its input layer, whose output is zrh. */
static void osce_gru_step(const LinearLayer *recurrent, float *state, float *zrh, int arch)
{
   const int N = recurrent->nb_inputs;
   float recur[3 * OSCE_INT8_MAX_INPUTS], *h = zrh + 2*N;
   int i;
   celt_assert(N <= OSCE_INT8_MAX_INPUTS && (N & 3) == 0 && recurrent->nb_outputs == 3*N);
#if defined(INT8_GRU)
   /* with the one-pass int8 layers of arm/linear_int8.h: all of the below while the weights are read */
   if (recurrent->float_weights == NULL && recurrent->weights != NULL && (N & 7) == 0)
   {
      opus_int8_layer(recurrent, state, state, INT8_GRU, zrh, arch);
      return;
   }
#endif
   compute_linear(recurrent, recur, state, arch);
   for (i = 0; i < 2*N; i += 4) vst1q_f32(zrh + i, vaddq_f32(vld1q_f32(zrh + i), vld1q_f32(recur + i)));
   compute_activation(zrh, zrh, 2*N, ACTIVATION_SIGMOID, arch);
   for (i = 0; i < N; i += 4) vst1q_f32(h + i, OSCE_MLA(vld1q_f32(h + i), vld1q_f32(recur + 2*N + i), vld1q_f32(zrh + N + i)));
   compute_activation(h, h, N, ACTIVATION_TANH, arch);
   for (i = 0; i < N; i += 4)
   {
      const float32x4_t z = vld1q_f32(zrh + i);
      float32x4_t b = vmulq_f32(vsubq_f32(vdupq_n_f32(1.f), z), vld1q_f32(h + i));
      __asm__("" : "+w" (b));
      vst1q_f32(state + i, OSCE_MLA(b, z, vld1q_f32(state + i)));
   }
}

/* The first layer (tanh) on the four subframes. Its inputs: a subframe's features, its pitch embedding, the embedding of the bit counts. */
static void osce_fnet_conv1(const LinearLayer *layer, const LinearLayer *pitch_embedding, float *out, const float *features, const int *periods,
   const float *numbits, int numbits_dim, int arch)
{
   const int P = pitch_embedding->nb_outputs, N = layer->nb_outputs;
   float x[4 * OSCE_INT8_MAX_INPUTS], pitch[4 * 64];
   /* the spectra, first in the features, are updated every other subframe; the first often stays the same for all four */
   int q, all, same = OSCE_CLEAN_SPEC_LENGTH + OSCE_NOISY_CEPSTRUM_LENGTH;
   celt_assert(P <= 64 && layer->nb_inputs == OSCE_FEATURE_DIM + P + numbits_dim && layer->nb_inputs <= OSCE_INT8_MAX_INPUTS);
   for (q = 0; q < 4; q++) OPUS_COPY(pitch + q*P, pitch_embedding->float_weights + periods[q]*P, P);
   osce_interleave4(x, features, OSCE_FEATURE_DIM, OSCE_FEATURE_DIM);
   osce_interleave4(x + 4*OSCE_FEATURE_DIM, pitch, P, P);
   osce_interleave4(x + 4*(OSCE_FEATURE_DIM + P), numbits, 0, numbits_dim);
   if (!osce_same_bits(features, features + OSCE_FEATURE_DIM, same)
      || !osce_same_bits(features + 2*OSCE_FEATURE_DIM, features + 3*OSCE_FEATURE_DIM, same)) same = 0;
   all = same && N == 96 && osce_same_bits(features, features + 2*OSCE_FEATURE_DIM, OSCE_CLEAN_SPEC_LENGTH) ? OSCE_CLEAN_SPEC_LENGTH : 0;
   osce_linear4_neon(layer, out, x, all, same);
   compute_activation(out, out, 4*N, ACTIVATION_TANH, arch);
}

/* compute_generic_gru for four steps, the state after each to out: the input layer for the four in one pass, then the recurrent layer,
 * whose weights stay in the L1 cache (NoLACE's 77 KB do not all). */
static void osce_fnet_gru(const LinearLayer *input_layer, const LinearLayer *recurrent, float *state, float *out, const float *in, int arch)
{
   const int N = recurrent->nb_inputs;
   float zrh[4 * 3 * 160], *const input_out = zrh;
   int q;
   celt_assert(N <= 160 && input_layer->nb_inputs == N && input_layer->nb_outputs == 3*N);
   osce_linear4_int8(&input_layer, &input_out, 1, in, arch);
   for (q = 0; q < 4; q++)
   {
      osce_gru_step(recurrent, state, zrh + q*3*N, arch);
      OPUS_COPY(out + q*N, state, N);
   }
}

/* The steps an int8 layer sees that looks at a step and the one before it: in is mem and four steps, which the caller has put there; mem gets the
 * last of them. v: in for osce_linear4_quantized(). A layer that looks at the steps alone takes v + 4*dim and in + dim. */
static void osce_fnet_steps(opus_int8 *v, float *in, float *mem, int dim)
{
   opus_int8 a[5 * OSCE_INT8_MAX_INPUTS / 2];
   int j, q;
   celt_assert((dim & 15) == 0 && dim <= OSCE_INT8_MAX_INPUTS / 2);
   OPUS_COPY(in, mem, dim);
   OPUS_COPY(mem, in + 4*dim, dim);
   for (j = 0; j < 5*dim; j += 16) vst1q_s8(a + j, osce_quantize16(in + j));
   for (j = 0; j < 2*dim; j += 16)
   {
      int32x4x4_t t;
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) t.val[q] = vreinterpretq_s32_s8(vld1q_s8(a + q*dim + j));
      vst4q_s32((int32_t *)(void *)(v + 4*j), t);
   }
}

/* compute_generic_conv1d (tanh) for four steps, from osce_fnet_steps() */
static void osce_fnet_conv4(const LinearLayer *layer, float *out, const opus_int8 *v, const float *in, int dim, int arch)
{
   celt_assert(layer->nb_inputs == 2*dim && layer->nb_outputs == dim);
   osce_linear4_quantized(layer, out, v, in, dim, 1, arch);
}

#endif
