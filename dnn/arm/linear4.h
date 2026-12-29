/* Copyright (c) 2018 David Rowe
   Copyright (c) 2018-2019 Mozilla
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

/* dense int8 layers on four inputs at once, for steps whose inputs are all known.
 *
 * The weights of these layers come from the L2 cache, slower than the core can multiply them, so four inputs in one pass over
 * them take less than half the time of four passes. The two GRU steps differ only in their input layer: the recurrent one runs step by step.
 * Same output: the sums are integers, and everything else is done for each input as in nnet.c.
 * Only for the dot product (linear4_can()): in plain NEON the products take longer than the weights. */
#ifndef LINEAR4_H
#define LINEAR4_H

#include <arm_neon.h>
#include "nnet.h"
#include "cpu_support.h"
#include "arm/osce_int8.h"
#include "arm/vec_neon_dotprod.h"

#define LINEAR4_MAX_IN 336
#define LINEAR4_MAX_OUT 576

static int linear4_can(const LinearLayer *l, int arch)
{
   return (arch & OPUS_ARCHMASK) && l->float_weights == NULL && l->weights != NULL && l->weights_idx == NULL && l->diag == NULL && (l->nb_inputs&7) == 0 && (l->nb_outputs&7) == 0
      && l->nb_inputs <= LINEAR4_MAX_IN && l->nb_outputs <= LINEAR4_MAX_OUT;
}

static int32x2_t linear4_quantize8(const float *in)
{
   const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vdupq_n_f32(127.f), vld1q_f32(in))), b = vcvtnq_s32_f32(vmulq_f32(vdupq_n_f32(127.f), vld1q_f32(in + 4)));
   return vreinterpret_s32_s8(vmovn_s16(vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b))));
}

/* compute_linear() and tanh if asked for; input q is in[q*stride ..], its output out[q*nb_outputs ..] */
static void linear4_linear(const LinearLayer *l, float *out, const float *in, int stride, int tanh, int arch)
{
   opus_int8 x[4*LINEAR4_MAX_IN];
   float none[LINEAR4_MAX_OUT];
   const float *bias = l->bias;
   int i, q;
   for (i = 0; i < l->nb_inputs; i += 8)
   {
      int32x2x4_t v;
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) v.val[q] = linear4_quantize8(in + q*stride + i);
      vst4_s32((int32_t *)(void *)(x + 4*i), v);
   }
   if (bias == NULL)
   {
      /* x + -0 is x for every x */
      for (i = 0; i < l->nb_outputs; i += 4) vst1q_f32(none + i, vdupq_n_f32(-0.f));
      bias = none;
   }
   (void)arch;
   opus_osce_int8x4_dotprod(out, l->weights, l->scale, bias, l->nb_outputs, l->nb_inputs, x, tanh);
}

/* compute_glu(); input q is in[q*nb_inputs ..], its output out[q*stride ..] */
static void linear4_glu(const LinearLayer *l, float *out, int stride, const float *in, int arch)
{
   const int N = l->nb_outputs;
   float act[4*LINEAR4_MAX_IN];
   int i, q;
   linear4_linear(l, act, in, N, 0, arch);
   compute_activation(act, act, 4*N, ACTIVATION_SIGMOID, arch);
   for (q = 0; q < 4; q++)
      for (i = 0; i < N; i += 4) vst1q_f32(out + q*stride + i, vmulq_f32(vld1q_f32(in + q*N + i), vld1q_f32(act + q*N + i)));
}

/* compute_generic_gru() for four steps, input q at in[q*nb_inputs ..], the state after it to states[q*N ..] */
static void linear4_gru(const LinearLayer *input, const LinearLayer *recurrent, float *state, float *states, const float *in, int arch)
{
   const int N = recurrent->nb_inputs;
   float zrh[4*LINEAR4_MAX_OUT];
   int q;
   linear4_linear(input, zrh, in, input->nb_inputs, 0, arch);
   for (q = 0; q < 4; q++)
   {
      compute_generic_gru_sum(recurrent, state, zrh + q*3*N, arch);
      OPUS_COPY(states + q*N, state, N);
   }
}

#endif
