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

/* the four subframes of fargan_cont() side by side, for the AVX-512 copy.
 *
 * Their signal is known beforehand, so every layer but the recurrent ones has its four inputs at once and reads its weights once. This is
 * run_fargan_subframe() layer by layer, up to the last one that has a state: the samples of the warm-up are not used.
 */
#ifndef FARGAN_WARMUP_AVX512_H
#define FARGAN_WARMUP_AVX512_H

#include "x86/linear4_avx512.h"

/* compute_glu() on four inputs */
static OPUS_INLINE void fargan_glu4(const LinearLayer *layer, float *x, int arch)
{
   const int n = 4*layer->nb_outputs;
   float gate[4*SIG_NET_FWC0_GLU_GATE_OUT_SIZE];
   int i;
   celt_assert(n <= 4*SIG_NET_FWC0_GLU_GATE_OUT_SIZE && (n & 15) == 0);
   opus_x86_linear4(layer, gate, x);
   compute_activation(gate, gate, n, ACTIVATION_SIGMOID, arch);
   for (i = 0; i < n; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(gate + i)));
}

/* Returns 0, with nothing done, if the weights are not what it needs. x: the 160 samples after those in pitch_buf */
static int fargan_warmup4(FARGANState *st, const float *cond, const float *x)
{
#define SUB FARGAN_SUBFRAME_SIZE
#define FWC0_IN (2*SIG_NET_INPUT_SIZE)
   const FARGAN *model = &st->model;
   const LinearLayer *const input[3] = { &model->sig_net_gru1_input, &model->sig_net_gru2_input, &model->sig_net_gru3_input };
   const LinearLayer *const recurrent[3] = { &model->sig_net_gru1_recurrent, &model->sig_net_gru2_recurrent, &model->sig_net_gru3_recurrent };
   const LinearLayer *const glu[2] = { &model->sig_net_gru1_glu_gate, &model->sig_net_gru2_glu_gate };
   float *const state[3] = { st->gru1_state, st->gru2_state, st->gru3_state };
   const int period = st->last_period;
   float in[4*FWC0_IN], y[4*SIG_NET_FWC0_CONV_OUT_SIZE], pred[4][SUB+4], prev[4][SUB], pitch_gate[4][4];
   int i, g, q;

   celt_assert(st->cont_initialized);
   if (model->sig_net_fwc0_conv.nb_inputs != FWC0_IN || !opus_x86_linear4_fits(&model->sig_net_fwc0_conv)
      || !opus_x86_linear4_fits(&model->sig_net_fwc0_glu_gate) || !opus_x86_linear4_fits(glu[0]) || !opus_x86_linear4_fits(glu[1])) return 0;
   for (g = 0; g < 3; g++) if (!opus_x86_linear4_fits(input[g])) return 0;

   for (q = 0; q < 4; q++)
   {
      float *fwc0_in = &in[q*FWC0_IN + SIG_NET_INPUT_SIZE];
      float gain, gain_1;
      int pos = PITCH_MAX_PERIOD-period-2;
      compute_generic_dense(&model->sig_net_cond_gain_dense, &gain, &cond[q*FARGAN_COND_SIZE], ACTIVATION_LINEAR, st->arch);
      gain = exp(gain);
      gain_1 = 1.f/(1e-5f + gain);
      for (i = 0; i < SUB+4; i++)
      {
         pred[q][i] = MIN32(1.f, MAX32(-1.f, gain_1*st->pitch_buf[IMAX(0, pos)]));
         pos++;
         if (pos == PITCH_MAX_PERIOD) pos -= period;
      }
      for (i = 0; i < SUB; i++) prev[q][i] = MAX32(-1.f, MIN16(1.f, gain_1*st->pitch_buf[PITCH_MAX_PERIOD-SUB+i]));
      /* the convolution's input: that of the last subframe, and this one's */
      OPUS_COPY(fwc0_in - SIG_NET_INPUT_SIZE, q == 0 ? st->fwc0_mem : &in[(q-1)*FWC0_IN + SIG_NET_INPUT_SIZE], SIG_NET_INPUT_SIZE);
      OPUS_COPY(fwc0_in, &cond[q*FARGAN_COND_SIZE], FARGAN_COND_SIZE);
      OPUS_COPY(&fwc0_in[FARGAN_COND_SIZE], pred[q], SUB+4);
      OPUS_COPY(&fwc0_in[FARGAN_COND_SIZE+SUB+4], prev[q], SUB);
      OPUS_MOVE(st->pitch_buf, &st->pitch_buf[SUB], PITCH_MAX_PERIOD-SUB);
      OPUS_COPY(&st->pitch_buf[PITCH_MAX_PERIOD-SUB], &x[q*SUB], SUB);
   }
   OPUS_COPY(st->fwc0_mem, &in[3*FWC0_IN + SIG_NET_INPUT_SIZE], SIG_NET_INPUT_SIZE);

   opus_x86_linear4(&model->sig_net_fwc0_conv, y, in);
   compute_activation(y, y, 4*SIG_NET_FWC0_CONV_OUT_SIZE, ACTIVATION_TANH, st->arch);
   fargan_glu4(&model->sig_net_fwc0_glu_gate, y, st->arch);
   for (q = 0; q < 4; q++)
      compute_generic_dense(&model->sig_net_gain_dense_out, pitch_gate[q], &y[q*SIG_NET_FWC0_GLU_GATE_OUT_SIZE], ACTIVATION_SIGMOID, st->arch);

   for (g = 0; g < 3; g++)
   {
      /* y: the output of the layer before, n values each */
      const int M = input[g]->nb_inputs, N = recurrent[g]->nb_inputs, n = M - 2*SUB;
      float zrh[4*3*SIG_NET_GRU1_OUT_SIZE];
      celt_assert(M <= FWC0_IN && N <= SIG_NET_GRU1_OUT_SIZE && (N & 15) == 0 && 3*N == input[g]->nb_outputs && 3*N == recurrent[g]->nb_outputs);
      for (q = 0; q < 4; q++)
      {
         OPUS_COPY(&in[q*M], &y[q*n], n);
         for (i = 0; i < SUB; i++) in[q*M + n + i] = pitch_gate[q][g]*pred[q][i+2];
         OPUS_COPY(&in[q*M + n + SUB], prev[q], SUB);
      }
      opus_x86_linear4(input[g], zrh, in);
      for (q = 0; q < 4; q++)
      {
         opus_x86_gru_step(recurrent[g], state[g], zrh + q*3*N, st->arch);
         OPUS_COPY(&y[q*N], state[g], N);
      }
      if (g < 2) fargan_glu4(glu[g], y, st->arch);
   }
   return 1;
#undef SUB
#undef FWC0_IN
}

#endif
