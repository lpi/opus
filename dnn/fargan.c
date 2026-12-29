/* Copyright (c) 2023 Amazon */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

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

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "fargan.h"
#include "os_support.h"
#include "freq.h"
#include "fargan_data.h"
#include "lpcnet.h"
#include "pitch.h"
#include "nnet.h"
#include "lpcnet_private.h"
#include "cpu_support.h"
#ifdef OPUS_ARM_NEON_EXACT
#include <arm_neon.h>
#endif
#ifdef OPUS_ARM_DOTPROD_DISPATCH
#include "arm/linear4.h"
#endif

#define FARGAN_FEATURES (NB_FEATURES)

static int fargan_period(const float *features)
{
  int period;
  period = (int)floor(.5+256./pow(2.f,((1./60.)*((features[NB_BANDS]+1.5)*60))));
  /* Keep the period within the range the pitch buffer supports. */
  return IMAX(PITCH_MIN_PERIOD, IMIN(PITCH_MAX_PERIOD, period));
}

#ifdef OPUS_FAST
/* cond may be NULL: only the state moves on, that is the last inputs of the convolution */
#endif
static void compute_fargan_cond(FARGANState *st, float *cond, const float *features, int period)
{
  FARGAN *model;
  float dense_in[NB_FEATURES+COND_NET_PEMBED_OUT_SIZE];
  float conv1_in[COND_NET_FCONV1_IN_SIZE];
  float fdense2_in[COND_NET_FCONV1_OUT_SIZE];
  model = &st->model;
  celt_assert(FARGAN_FEATURES+COND_NET_PEMBED_OUT_SIZE == model->cond_net_fdense1.nb_inputs);
  celt_assert(COND_NET_FCONV1_IN_SIZE == model->cond_net_fdense1.nb_outputs);
  celt_assert(COND_NET_FCONV1_OUT_SIZE == model->cond_net_fconv1.nb_outputs);
  OPUS_COPY(&dense_in[NB_FEATURES], &model->cond_net_pembed.float_weights[IMAX(0,IMIN(period-32, 223))*COND_NET_PEMBED_OUT_SIZE], COND_NET_PEMBED_OUT_SIZE);
  OPUS_COPY(dense_in, features, NB_FEATURES);

  compute_generic_dense(&model->cond_net_fdense1, conv1_in, dense_in, ACTIVATION_TANH, st->arch);
#ifdef OPUS_FAST
  if (cond == NULL) {
    OPUS_MOVE(st->cond_conv1_state, &st->cond_conv1_state[COND_NET_FCONV1_IN_SIZE], COND_NET_FCONV1_STATE_SIZE-COND_NET_FCONV1_IN_SIZE);
    OPUS_COPY(&st->cond_conv1_state[COND_NET_FCONV1_STATE_SIZE-COND_NET_FCONV1_IN_SIZE], conv1_in, COND_NET_FCONV1_IN_SIZE);
    return;
  }
#endif
  compute_generic_conv1d(&model->cond_net_fconv1, fdense2_in, st->cond_conv1_state, conv1_in, COND_NET_FCONV1_IN_SIZE, ACTIVATION_TANH, st->arch);
  compute_generic_dense(&model->cond_net_fdense2, cond, fdense2_in, ACTIVATION_TANH, st->arch);
}

static void fargan_deemphasis(float *pcm, float *deemph_mem) {
  int i;
  for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) {
    pcm[i] += FARGAN_DEEMPHASIS * *deemph_mem;
    *deemph_mem = pcm[i];
  }
}

#ifdef OPUS_FAST
/* The input of the first layer, and the pitch prediction and last subframe in it, for one subframe; returns the gain. */
static float fargan_subframe_input(const FARGANState *st, float *fwc0_in, float *pred, float *prev, const float *cond, int period)
{
  int i, n, pos;
  float gain;
  float gain_1;

  compute_generic_dense(&st->model.sig_net_cond_gain_dense, &gain, cond, ACTIVATION_LINEAR, st->arch);
  gain = exp(gain);
  gain_1 = 1.f/(1e-5f + gain);

  /* the last period+2 samples of the buffer, then the same again from two samples later on. Copied first, so that the rest
     is a loop without conditions. */
  pos = PITCH_MAX_PERIOD-period-2;
  n = IMIN(FARGAN_SUBFRAME_SIZE+4, period+2);
  for (i=0;i<-pos;i++) pred[i] = st->pitch_buf[0];
  OPUS_COPY(&pred[i], &st->pitch_buf[pos+i], n-i);
  for (i=n;i<FARGAN_SUBFRAME_SIZE+4;i++) pred[i] = pred[i-period];
  for (i=0;i<FARGAN_SUBFRAME_SIZE+4;i++) pred[i] = MIN32(1.f, MAX32(-1.f, gain_1*pred[i]));
  for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) prev[i] = MAX32(-1.f, MIN16(1.f, gain_1*st->pitch_buf[PITCH_MAX_PERIOD-FARGAN_SUBFRAME_SIZE+i]));

  OPUS_COPY(&fwc0_in[0], &cond[0], FARGAN_COND_SIZE);
  OPUS_COPY(&fwc0_in[FARGAN_COND_SIZE], pred, FARGAN_SUBFRAME_SIZE+4);
  OPUS_COPY(&fwc0_in[FARGAN_COND_SIZE+FARGAN_SUBFRAME_SIZE+4], prev, FARGAN_SUBFRAME_SIZE);
  return gain;
}

/* pcm may be NULL: only the state moves on, and the caller fills in the end of pitch_buf and deemph_mem */
static void run_fargan_subframe(FARGANState *st, float *pcm, const float *cond, int period)
{
  int i;
#else
static void run_fargan_subframe(FARGANState *st, float *pcm, const float *cond, int period)
{
  int i, pos;
#endif
  float fwc0_in[SIG_NET_INPUT_SIZE];
  float gru1_in[SIG_NET_FWC0_CONV_OUT_SIZE+2*FARGAN_SUBFRAME_SIZE];
  float gru2_in[SIG_NET_GRU1_OUT_SIZE+2*FARGAN_SUBFRAME_SIZE];
  float gru3_in[SIG_NET_GRU2_OUT_SIZE+2*FARGAN_SUBFRAME_SIZE];
  float pred[FARGAN_SUBFRAME_SIZE+4];
  float prev[FARGAN_SUBFRAME_SIZE];
  float pitch_gate[4];
  float gain;
#ifndef OPUS_FAST
  float gain_1;
#endif
  float skip_cat[10000];
  float skip_out[SIG_NET_SKIP_DENSE_OUT_SIZE];
  FARGAN *model;

  celt_assert(st->cont_initialized);
  model = &st->model;

#ifdef OPUS_FAST
  gain = fargan_subframe_input(st, fwc0_in, pred, prev, cond, period);
#else
  compute_generic_dense(&model->sig_net_cond_gain_dense, &gain, cond, ACTIVATION_LINEAR, st->arch);
  gain = exp(gain);
  gain_1 = 1.f/(1e-5f + gain);

  pos = PITCH_MAX_PERIOD-period-2;
  for (i=0;i<FARGAN_SUBFRAME_SIZE+4;i++) {
    pred[i] = MIN32(1.f, MAX32(-1.f, gain_1*st->pitch_buf[IMAX(0, pos)]));
    pos++;
    if (pos == PITCH_MAX_PERIOD) pos -= period;
  }
  for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) prev[i] = MAX32(-1.f, MIN16(1.f, gain_1*st->pitch_buf[PITCH_MAX_PERIOD-FARGAN_SUBFRAME_SIZE+i]));

  OPUS_COPY(&fwc0_in[0], &cond[0], FARGAN_COND_SIZE);
  OPUS_COPY(&fwc0_in[FARGAN_COND_SIZE], pred, FARGAN_SUBFRAME_SIZE+4);
  OPUS_COPY(&fwc0_in[FARGAN_COND_SIZE+FARGAN_SUBFRAME_SIZE+4], prev, FARGAN_SUBFRAME_SIZE);
#endif

  compute_generic_conv1d(&model->sig_net_fwc0_conv, gru1_in, st->fwc0_mem, fwc0_in, SIG_NET_INPUT_SIZE, ACTIVATION_TANH, st->arch);
  celt_assert(SIG_NET_FWC0_GLU_GATE_OUT_SIZE == model->sig_net_fwc0_glu_gate.nb_outputs);
  compute_glu(&model->sig_net_fwc0_glu_gate, gru1_in, gru1_in, st->arch);

  compute_generic_dense(&model->sig_net_gain_dense_out, pitch_gate, gru1_in, ACTIVATION_SIGMOID, st->arch);

  for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) gru1_in[SIG_NET_FWC0_GLU_GATE_OUT_SIZE+i] = pitch_gate[0]*pred[i+2];
  OPUS_COPY(&gru1_in[SIG_NET_FWC0_GLU_GATE_OUT_SIZE+FARGAN_SUBFRAME_SIZE], prev, FARGAN_SUBFRAME_SIZE);
  compute_generic_gru(&model->sig_net_gru1_input, &model->sig_net_gru1_recurrent, st->gru1_state, gru1_in, st->arch);
  compute_glu(&model->sig_net_gru1_glu_gate, gru2_in, st->gru1_state, st->arch);

  for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) gru2_in[SIG_NET_GRU1_OUT_SIZE+i] = pitch_gate[1]*pred[i+2];
  OPUS_COPY(&gru2_in[SIG_NET_GRU1_OUT_SIZE+FARGAN_SUBFRAME_SIZE], prev, FARGAN_SUBFRAME_SIZE);
  compute_generic_gru(&model->sig_net_gru2_input, &model->sig_net_gru2_recurrent, st->gru2_state, gru2_in, st->arch);
  compute_glu(&model->sig_net_gru2_glu_gate, gru3_in, st->gru2_state, st->arch);

  for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) gru3_in[SIG_NET_GRU2_OUT_SIZE+i] = pitch_gate[2]*pred[i+2];
  OPUS_COPY(&gru3_in[SIG_NET_GRU2_OUT_SIZE+FARGAN_SUBFRAME_SIZE], prev, FARGAN_SUBFRAME_SIZE);
  compute_generic_gru(&model->sig_net_gru3_input, &model->sig_net_gru3_recurrent, st->gru3_state, gru3_in, st->arch);
#ifdef OPUS_FAST
  if (pcm == NULL) {
    OPUS_MOVE(st->pitch_buf, &st->pitch_buf[FARGAN_SUBFRAME_SIZE], PITCH_MAX_PERIOD-FARGAN_SUBFRAME_SIZE);
    return;
  }
#endif
  compute_glu(&model->sig_net_gru3_glu_gate, &skip_cat[SIG_NET_GRU1_OUT_SIZE+SIG_NET_GRU2_OUT_SIZE], st->gru3_state, st->arch);

  OPUS_COPY(skip_cat, gru2_in, SIG_NET_GRU1_OUT_SIZE);
  OPUS_COPY(&skip_cat[SIG_NET_GRU1_OUT_SIZE], gru3_in, SIG_NET_GRU2_OUT_SIZE);
  OPUS_COPY(&skip_cat[SIG_NET_GRU1_OUT_SIZE+SIG_NET_GRU2_OUT_SIZE+SIG_NET_GRU3_OUT_SIZE], gru1_in, SIG_NET_FWC0_CONV_OUT_SIZE);
  for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) skip_cat[SIG_NET_GRU1_OUT_SIZE+SIG_NET_GRU2_OUT_SIZE+SIG_NET_GRU3_OUT_SIZE+SIG_NET_FWC0_CONV_OUT_SIZE+i] = pitch_gate[3]*pred[i+2];
  OPUS_COPY(&skip_cat[SIG_NET_GRU1_OUT_SIZE+SIG_NET_GRU2_OUT_SIZE+SIG_NET_GRU3_OUT_SIZE+SIG_NET_FWC0_CONV_OUT_SIZE+FARGAN_SUBFRAME_SIZE], prev, FARGAN_SUBFRAME_SIZE);

  compute_generic_dense(&model->sig_net_skip_dense, skip_out, skip_cat, ACTIVATION_TANH, st->arch);
  compute_glu(&model->sig_net_skip_glu_gate, skip_out, skip_out, st->arch);

  compute_generic_dense(&model->sig_net_sig_dense_out, pcm, skip_out, ACTIVATION_TANH, st->arch);
  for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) pcm[i] *= gain;

  OPUS_MOVE(st->pitch_buf, &st->pitch_buf[FARGAN_SUBFRAME_SIZE], PITCH_MAX_PERIOD-FARGAN_SUBFRAME_SIZE);
  OPUS_COPY(&st->pitch_buf[PITCH_MAX_PERIOD-FARGAN_SUBFRAME_SIZE], pcm, FARGAN_SUBFRAME_SIZE);
  fargan_deemphasis(pcm, &st->deemph_mem);
}

#ifdef OPUS_ARM_DOTPROD_DISPATCH
/* run_fargan_subframe(st, NULL, ...) on four subframes, layer by layer. x: the samples that go into pitch_buf after each.
   Not inlined: its stack would lie under that of run_fargan_subframe() on cores without the dot product. */
__attribute__((noinline)) static int fargan_cont4(FARGANState *st, const float *x, const float *cond, int period)
{
  const FARGAN *model = &st->model;
  float fwc0_in[(FARGAN_NB_SUBFRAMES+1)*SIG_NET_INPUT_SIZE];
  float in[FARGAN_NB_SUBFRAMES*2*SIG_NET_INPUT_SIZE];
  float pred[FARGAN_NB_SUBFRAMES][FARGAN_SUBFRAME_SIZE+4];
  float prev[FARGAN_NB_SUBFRAMES][FARGAN_SUBFRAME_SIZE];
  float gate[FARGAN_NB_SUBFRAMES][4];
  float out[FARGAN_NB_SUBFRAMES*SIG_NET_FWC0_CONV_OUT_SIZE];
  int i, k, l;
  const LinearLayer *const glu[3] = {&model->sig_net_fwc0_glu_gate, &model->sig_net_gru1_glu_gate, &model->sig_net_gru2_glu_gate};
  const LinearLayer *const gru[3] = {&model->sig_net_gru1_input, &model->sig_net_gru2_input, &model->sig_net_gru3_input};
  const LinearLayer *const rec[3] = {&model->sig_net_gru1_recurrent, &model->sig_net_gru2_recurrent, &model->sig_net_gru3_recurrent};
  float *const state[3] = {st->gru1_state, st->gru2_state, st->gru3_state};
  if (FARGAN_NB_SUBFRAMES != 4 || !linear4_can(&model->sig_net_fwc0_conv, st->arch)) return 0;
  for (l=0;l<3;l++) if (!linear4_can(glu[l], st->arch) || !linear4_can(gru[l], st->arch)) return 0;

  OPUS_COPY(fwc0_in, st->fwc0_mem, SIG_NET_INPUT_SIZE);
  for (k=0;k<4;k++) {
    fargan_subframe_input(st, &fwc0_in[(k+1)*SIG_NET_INPUT_SIZE], pred[k], prev[k], &cond[k*FARGAN_COND_SIZE], period);
    OPUS_MOVE(st->pitch_buf, &st->pitch_buf[FARGAN_SUBFRAME_SIZE], PITCH_MAX_PERIOD-FARGAN_SUBFRAME_SIZE);
    OPUS_COPY(&st->pitch_buf[PITCH_MAX_PERIOD-FARGAN_SUBFRAME_SIZE], &x[k*FARGAN_SUBFRAME_SIZE], FARGAN_SUBFRAME_SIZE);
  }
  OPUS_COPY(st->fwc0_mem, &fwc0_in[4*SIG_NET_INPUT_SIZE], SIG_NET_INPUT_SIZE);
  linear4_linear(&model->sig_net_fwc0_conv, out, fwc0_in, SIG_NET_INPUT_SIZE, 1, st->arch);
  for (l=0;l<3;l++) {
    const int N = glu[l]->nb_outputs, M = gru[l]->nb_inputs;
    celt_assert(M == N+2*FARGAN_SUBFRAME_SIZE);
    linear4_glu(glu[l], in, M, out, st->arch);
    for (k=0;k<4;k++) {
      if (l == 0) compute_generic_dense(&model->sig_net_gain_dense_out, gate[k], &in[k*M], ACTIVATION_SIGMOID, st->arch);
      for (i=0;i<FARGAN_SUBFRAME_SIZE;i++) in[k*M+N+i] = gate[k][l]*pred[k][i+2];
      OPUS_COPY(&in[k*M+N+FARGAN_SUBFRAME_SIZE], prev[k], FARGAN_SUBFRAME_SIZE);
    }
    linear4_gru(gru[l], rec[l], state[l], out, in, st->arch);
  }
  return 1;
}
#elif defined(OPUS_X86_COPY_AVX512)
#include "x86/fargan_warmup_avx512.h"
#endif

void fargan_reset(FARGANState *st)
{
  OPUS_CLEAR((char*)&st->FARGAN_RESET_START,
          sizeof(FARGANState)-
          ((char*)&st->FARGAN_RESET_START - (char*)st));
}

void fargan_cont(FARGANState *st, const float *pcm0, const float *features0)
{
  int i;
  float cond[COND_NET_FDENSE2_OUT_SIZE];
  float x0[FARGAN_CONT_SAMPLES];
#ifndef OPUS_FAST
  float dummy[FARGAN_SUBFRAME_SIZE];
#endif
  int period=0;

  fargan_reset(st);

  /* Pre-load features. */
  for (i=0;i<5;i++) {
    const float *features = &features0[i*NB_FEATURES];
    st->last_period = period;
    period = fargan_period(features);
#ifdef OPUS_FAST
    /* only the last result is used, and it depends only on as many frames as the convolution remembers */
    if (i >= 4-COND_NET_FCONV1_STATE_SIZE/COND_NET_FCONV1_IN_SIZE) compute_fargan_cond(st, i == 4 ? cond : NULL, features, period);
#else
    compute_fargan_cond(st, cond, features, period);
#endif
  }

  x0[0] = 0;
  for (i=1;i<FARGAN_CONT_SAMPLES;i++) {
    x0[i] = pcm0[i] - FARGAN_DEEMPHASIS*pcm0[i-1];
  }

  OPUS_COPY(&st->pitch_buf[PITCH_MAX_PERIOD-FARGAN_FRAME_SIZE], x0, FARGAN_FRAME_SIZE);
  st->cont_initialized = 1;

#ifdef OPUS_ARM_DOTPROD_DISPATCH
  if (!fargan_cont4(st, &x0[FARGAN_FRAME_SIZE], cond, st->last_period))
#elif defined(OPUS_X86_COPY_AVX512)
  if (!fargan_warmup4(st, cond, &x0[FARGAN_FRAME_SIZE]))
#endif
  for (i=0;i<FARGAN_NB_SUBFRAMES;i++) {
#ifdef OPUS_FAST
    run_fargan_subframe(st, NULL, &cond[i*FARGAN_COND_SIZE], st->last_period);
#else
    run_fargan_subframe(st, dummy, &cond[i*FARGAN_COND_SIZE], st->last_period);
#endif
    OPUS_COPY(&st->pitch_buf[PITCH_MAX_PERIOD-FARGAN_SUBFRAME_SIZE], &x0[FARGAN_FRAME_SIZE+i*FARGAN_SUBFRAME_SIZE], FARGAN_SUBFRAME_SIZE);
  }
  st->deemph_mem = pcm0[FARGAN_CONT_SAMPLES-1];
}


void fargan_init(FARGANState *st)
{
  int ret;
  OPUS_CLEAR(st, 1);
  st->arch = opus_select_arch();
#ifndef USE_WEIGHTS_FILE
  ret = init_fargan(&st->model, fargan_arrays);
#else
  ret = 0;
#endif
  celt_assert(ret == 0);
}

int fargan_load_model(FARGANState *st, const void *data, int len) {
  WeightArray *list;
  int ret;
  if (parse_weights(&list, data, len) < 0) return -1;
  ret = init_fargan(&st->model, list);
  opus_free(list);
  if (ret == 0) return 0;
  else return -1;
}

static void fargan_synthesize_impl(FARGANState *st, float *pcm, const float *features)
{
  int subframe;
  float cond[COND_NET_FDENSE2_OUT_SIZE];
  int period;
  celt_assert(st->cont_initialized);

  period = fargan_period(features);
  compute_fargan_cond(st, cond, features, period);
  for (subframe=0;subframe<FARGAN_NB_SUBFRAMES;subframe++) {
    float *sub_cond;
    sub_cond = &cond[subframe*FARGAN_COND_SIZE];
    run_fargan_subframe(st, &pcm[subframe*FARGAN_SUBFRAME_SIZE], sub_cond, st->last_period);
  }
  st->last_period = period;
}

void fargan_synthesize(FARGANState *st, float *pcm, const float *features)
{
  fargan_synthesize_impl(st, pcm, features);
}

void fargan_synthesize_int(FARGANState *st, opus_int16 *pcm, const float *features)
{
  int i;
  float fpcm[FARGAN_FRAME_SIZE];
  fargan_synthesize(st, fpcm, features);
#ifdef OPUS_ARM_NEON_EXACT
  /* floor(x+.5) is (floor(2*x)+1)>>1, and 2*x is exact. A NaN gives 0, as in the conversion of the C code. */
  for (i=0;i<LPCNET_FRAME_SIZE;i+=8) {
    const float32x4_t lim = vdupq_n_f32(65534.f), scale = vdupq_n_f32(65536.f);
    float32x4_t a = vmaxq_f32(vnegq_f32(lim), vminq_f32(lim, vmulq_f32(scale, vld1q_f32(&fpcm[i]))));
    float32x4_t b = vmaxq_f32(vnegq_f32(lim), vminq_f32(lim, vmulq_f32(scale, vld1q_f32(&fpcm[i+4]))));
    vst1q_s16(&pcm[i], vcombine_s16(vrshrn_n_s32(vcvtmq_s32_f32(a), 1), vrshrn_n_s32(vcvtmq_s32_f32(b), 1)));
  }
#else
  for (i=0;i<LPCNET_FRAME_SIZE;i++) pcm[i] = (int)floor(.5 + MIN32(32767, MAX32(-32767, 32768.f*fpcm[i])));
#endif
}
