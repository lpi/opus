/* Copyright (c) 2021 Amazon */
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
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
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

#include "lpcnet_private.h"
#include "lpcnet.h"
#include "plc_data.h"
#include "os_support.h"
#include "common.h"
#include "cpu_support.h"
#ifdef OPUS_ARM_DOTPROD_DISPATCH
#include "arm/linear4.h"
#endif

#ifndef M_PI
#define M_PI 3.141592653
#endif

void lpcnet_plc_reset_state(LPCNetPLCState *st) {
  OPUS_CLEAR((char*)&st->LPCNET_PLC_RESET_STATE_START,
          sizeof(LPCNetPLCState)-
          ((char*)&st->LPCNET_PLC_RESET_STATE_START - (char*)st));
  lpcnet_encoder_reset(&st->enc);
  fargan_reset(&st->fargan);
  st->blend = 0;
  st->loss_count = 0;
  st->analysis_gap = 1;
  st->analysis_pos = PLC_BUF_SIZE;
  st->predict_pos = PLC_BUF_SIZE;
}

void lpcnet_plc_reset(LPCNetPLCState *st) {
  OPUS_CLEAR((char*)&st->LPCNET_PLC_RESET_START,
          (char*)&st->LPCNET_PLC_RESET_STATE_START -
          (char*)&st->LPCNET_PLC_RESET_START);
  lpcnet_plc_reset_state(st);
}

#ifdef OPUS_FAST
/* see zero_zrh */
static void plc_zero_input(LPCNetPLCState *st) {
  float tmp[PLC_DENSE_IN_OUT_SIZE];
  float zeros[2*NB_BANDS+NB_FEATURES+1] = {0};
  compute_generic_dense(&st->model.plc_dense_in, tmp, zeros, ACTIVATION_TANH, st->arch);
  compute_linear(&st->model.plc_gru1_input, st->zero_zrh, tmp, st->arch);
}
#endif

int lpcnet_plc_init(LPCNetPLCState *st) {
  int ret;
  st->arch = opus_select_arch();
  fargan_init(&st->fargan);
  lpcnet_encoder_init(&st->enc);
  st->loaded = 0;
#ifndef USE_WEIGHTS_FILE
  ret = init_plcmodel(&st->model, plcmodel_arrays);
#ifdef OPUS_FAST
  if (ret == 0) plc_zero_input(st);
#endif
  if (ret == 0) st->loaded = 1;
#else
  ret = 0;
#endif
  celt_assert(ret == 0);
  lpcnet_plc_reset(st);
  return ret;
}

int lpcnet_plc_load_model(LPCNetPLCState *st, const void *data, int len) {
  WeightArray *list;
  int ret;
  if (parse_weights(&list, data, len) < 0) return OPUS_BAD_ARG;
  ret = init_plcmodel(&st->model, list);
  opus_free(list);
#ifdef OPUS_FAST
  if (ret == 0) plc_zero_input(st);
#endif
  if (ret == 0) {
    ret = lpcnet_encoder_load_model(&st->enc, data, len);
  }
  if (ret == 0) {
    ret = fargan_load_model(&st->fargan, data, len);
  }
  if (ret == 0) st->loaded = 1;
  return ret;
}

void lpcnet_plc_fec_add(LPCNetPLCState *st, const float *features) {
  if (features == NULL) {
    st->fec_skip++;
    return;
  }
  celt_assert(st->fec_fill_pos < PLC_MAX_FEC);
  OPUS_COPY(&st->fec[st->fec_fill_pos][0], features, NB_FEATURES);
  st->fec_fill_pos++;
}

void lpcnet_plc_fec_clear(LPCNetPLCState *st) {
  st->fec_read_pos = st->fec_fill_pos = st->fec_skip = 0;
}


#ifdef OPUS_FAST
/* out may be NULL: only the state moves on. in may be NULL: an input of zeros */
static void compute_plc_pred(LPCNetPLCState *st, float *out, const float *in) {
#else
static void compute_plc_pred(LPCNetPLCState *st, float *out, const float *in) {
  float tmp[PLC_DENSE_IN_OUT_SIZE];
#endif
  PLCModel *model = &st->model;
  PLCNetState *net = &st->plc_net;
  celt_assert(st->loaded);
#ifdef OPUS_FAST
  if (in == NULL) {
    float zrh[3*PLC_GRU1_STATE_SIZE];
    OPUS_COPY(zrh, st->zero_zrh, 3*PLC_GRU1_STATE_SIZE);
    compute_generic_gru_sum(&model->plc_gru1_recurrent, net->gru1_state, zrh, st->arch);
  } else {
    float tmp[PLC_DENSE_IN_OUT_SIZE];
    compute_generic_dense(&model->plc_dense_in, tmp, in, ACTIVATION_TANH, st->arch);
    compute_generic_gru(&model->plc_gru1_input, &model->plc_gru1_recurrent, net->gru1_state, tmp, st->arch);
  }
  compute_generic_gru(&model->plc_gru2_input, &model->plc_gru2_recurrent, net->gru2_state, net->gru1_state, st->arch);
  if (out != NULL) compute_generic_dense(&model->plc_dense_out, out, net->gru2_state, ACTIVATION_LINEAR, st->arch);
}

/* the states before the last two predictions. The new one replaces the older one, instead of moving the other. */
static void plc_backup(LPCNetPLCState *st) {
  st->plc_bak[st->plc_older] = st->plc_net;
  st->plc_older ^= 1;
}

#ifdef OPUS_ARM_DOTPROD_DISPATCH
/* compute_plc_pred(st, out[k], in[k]) for four inputs known beforehand, each after a plc_backup().
   Not inlined, for the stack of the caller. */
__attribute__((noinline)) static int plc_pred4(LPCNetPLCState *st, float *const *out, const float *const *in) {
  const float zero[2*NB_BANDS+NB_FEATURES+1] = {0};
  const PLCModel *model = &st->model;
  float tmp[4*PLC_DENSE_IN_OUT_SIZE];
  float s1[4*PLC_GRU1_STATE_SIZE], s2[4*PLC_GRU2_STATE_SIZE];
  PLCNetState last = st->plc_net;
  int k;
  if (!linear4_can(&model->plc_gru1_input, st->arch) || !linear4_can(&model->plc_gru2_input, st->arch)) return 0;
  for (k=0;k<4;k++) compute_generic_dense(&model->plc_dense_in, &tmp[k*PLC_DENSE_IN_OUT_SIZE], in[k] != NULL ? in[k] : zero, ACTIVATION_TANH, st->arch);
  linear4_gru(&model->plc_gru1_input, &model->plc_gru1_recurrent, last.gru1_state, s1, tmp, st->arch);
  linear4_gru(&model->plc_gru2_input, &model->plc_gru2_recurrent, last.gru2_state, s2, s1, st->arch);
  for (k=0;k<4;k++) {
    plc_backup(st);
    OPUS_COPY(st->plc_net.gru1_state, &s1[k*PLC_GRU1_STATE_SIZE], PLC_GRU1_STATE_SIZE);
    OPUS_COPY(st->plc_net.gru2_state, &s2[k*PLC_GRU2_STATE_SIZE], PLC_GRU2_STATE_SIZE);
    if (out[k] != NULL) compute_generic_dense(&model->plc_dense_out, out[k], st->plc_net.gru2_state, ACTIVATION_LINEAR, st->arch);
  }
  return 1;
}
#endif

#ifdef OPUS_X86_COPY_AVX2
#define PLC_NET_IN (2*NB_BANDS+NB_FEATURES+1)
#ifdef OPUS_X86_COPY_AVX512
#include "x86/linear4_avx512.h"

/* Two to four steps of the network whose inputs are known, side by side: all but the recurrent layers read their weights once. n: how many;
   returns how many it did. */
static int plc_warmup4(LPCNetPLCState *st, const float *in, int n) {
  PLCModel *model = &st->model;
  PLCNetState *net = &st->plc_net;
  float dense[4*PLC_DENSE_IN_OUT_SIZE], gru1[4*PLC_GRU1_OUT_SIZE], zrh[4*3*PLC_MAX_RNN_UNITS];
  int q;
  if (n < 2 || !opus_x86_linear4_fits(&model->plc_gru1_input) || !opus_x86_linear4_fits(&model->plc_gru2_input)) return 0;
  n = IMIN(n, 4);
  for (q=0;q<4;q++) {
    if (q < n) compute_generic_dense(&model->plc_dense_in, &dense[q*PLC_DENSE_IN_OUT_SIZE], &in[q*PLC_NET_IN], ACTIVATION_TANH, st->arch);
    else OPUS_COPY(&dense[q*PLC_DENSE_IN_OUT_SIZE], dense, PLC_DENSE_IN_OUT_SIZE);
  }
  opus_x86_linear4(&model->plc_gru1_input, zrh, dense);
  for (q=0;q<4;q++) {
    if (q < n) opus_x86_gru_step(&model->plc_gru1_recurrent, net->gru1_state, &zrh[q*3*PLC_GRU1_OUT_SIZE], st->arch);
    OPUS_COPY(&gru1[q*PLC_GRU1_OUT_SIZE], net->gru1_state, PLC_GRU1_OUT_SIZE);
  }
  opus_x86_linear4(&model->plc_gru2_input, zrh, gru1);
  for (q=0;q<n;q++) opus_x86_gru_step(&model->plc_gru2_recurrent, net->gru2_state, &zrh[q*3*PLC_GRU2_OUT_SIZE], st->arch);
  return n;
}
#endif

/* Steps of the network of which only the states are used. The caller makes three more, so what these would leave in plc_bak does not last. */
static void plc_warmup(LPCNetPLCState *st, const float *in, int n) {
  int i;
#ifdef OPUS_X86_COPY_AVX512
  int done;
  for (i=0;(done = plc_warmup4(st, &in[i*PLC_NET_IN], n-i)) > 0;i+=done);
#else
  i = 0;
#endif
  for (;i<n;i++) compute_plc_pred(st, NULL, &in[i*PLC_NET_IN]);
}
#endif

/* what get_fec_or_pred() does before the prediction: the features of the next frame from FEC, and the input that takes them into the
   state, or NULL for a prediction from zeros. */
static const float *next_fec(LPCNetPLCState *st, float *out, float *plc_features) {
  if (st->fec_read_pos != st->fec_fill_pos && st->fec_skip==0) {
#else
  compute_generic_dense(&model->plc_dense_in, tmp, in, ACTIVATION_TANH, st->arch);
  compute_generic_gru(&model->plc_gru1_input, &model->plc_gru1_recurrent, net->gru1_state, tmp, st->arch);
  compute_generic_gru(&model->plc_gru2_input, &model->plc_gru2_recurrent, net->gru2_state, net->gru1_state, st->arch);
  compute_generic_dense(&model->plc_dense_out, out, net->gru2_state, ACTIVATION_LINEAR, st->arch);
}

static int get_fec_or_pred(LPCNetPLCState *st, float *out) {
  if (st->fec_read_pos != st->fec_fill_pos && st->fec_skip==0) {
    float plc_features[2*NB_BANDS+NB_FEATURES+1] = {0};
    float discard[NB_FEATURES];
#endif
    OPUS_COPY(out, &st->fec[st->fec_read_pos][0], NB_FEATURES);
    st->fec_read_pos++;
    /* Update PLC state using FEC, so without Burg features. */
#ifdef OPUS_FAST
    OPUS_CLEAR(plc_features, 2*NB_BANDS);
    OPUS_COPY(&plc_features[2*NB_BANDS], out, NB_FEATURES);
    plc_features[2*NB_BANDS+NB_FEATURES] = -1;
    return plc_features;
  }
  if (st->fec_skip > 0) st->fec_skip--;
  return NULL;
}

static int get_fec_or_pred(LPCNetPLCState *st, float *out) {
  float plc_features[2*NB_BANDS+NB_FEATURES+1];
  const float *in = next_fec(st, out, plc_features);
  compute_plc_pred(st, in == NULL ? out : NULL, in);
  return in != NULL;
#else
    OPUS_COPY(&plc_features[2*NB_BANDS], out, NB_FEATURES);
    plc_features[2*NB_BANDS+NB_FEATURES] = -1;
    compute_plc_pred(st, discard, plc_features);
    return 1;
  } else {
    float zeros[2*NB_BANDS+NB_FEATURES+1] = {0};
    compute_plc_pred(st, out, zeros);
    if (st->fec_skip > 0) st->fec_skip--;
    return 0;
  }
#endif
}

static void queue_features(LPCNetPLCState *st, const float *features) {
  OPUS_MOVE(&st->cont_features[0], &st->cont_features[NB_FEATURES], (CONT_VECTORS-1)*NB_FEATURES);
  OPUS_COPY(&st->cont_features[(CONT_VECTORS-1)*NB_FEATURES], features, NB_FEATURES);
}

/* In this causal version of the code, the DNN model implemented by compute_plc_pred()
   needs to generate two feature vectors to conceal the first lost packet.*/

#ifdef OPUS_FAST
/* every 10 ms frame was converted to float and moved the 9600 bytes of st->pcm, which only the start of a concealment reads.
   Now it is a ring of PLC_BUF_SIZE/FRAME_SIZE frames of 16-bit samples, and a new frame replaces the oldest. */
static void plc_store(LPCNetPLCState *st, const opus_int16 *pcm) {
  OPUS_COPY(&st->pcm[st->pcm_start], pcm, FRAME_SIZE);
  st->pcm_start += FRAME_SIZE;
  if (st->pcm_start == PLC_BUF_SIZE) st->pcm_start = 0;
}

/* The frame that starts pos samples after the oldest one, pos a multiple of FRAME_SIZE below PLC_BUF_SIZE */
static const opus_int16 *plc_frame(const LPCNetPLCState *st, int pos) {
  pos += st->pcm_start;
  return &st->pcm[pos < PLC_BUF_SIZE ? pos : pos-PLC_BUF_SIZE];
}

int lpcnet_plc_update(LPCNetPLCState *st, opus_int16 *pcm) {
#else
int lpcnet_plc_update(LPCNetPLCState *st, opus_int16 *pcm) {
  int i;
#endif
  if (st->analysis_pos - FRAME_SIZE >= 0) st->analysis_pos -= FRAME_SIZE;
  else st->analysis_gap = 1;
  if (st->predict_pos - FRAME_SIZE >= 0) st->predict_pos -= FRAME_SIZE;
#ifdef OPUS_FAST
  plc_store(st, pcm);
#else
  OPUS_MOVE(st->pcm, &st->pcm[FRAME_SIZE], PLC_BUF_SIZE-FRAME_SIZE);
  for (i=0;i<FRAME_SIZE;i++) st->pcm[PLC_BUF_SIZE-FRAME_SIZE+i] = (1.f/32768.f)*pcm[i];
#endif
  st->loss_count = 0;
  st->blend = 0;
  return 0;
}

static const float att_table[10] = {0, 0,  -.2, -.2,  -.4, -.4,  -.8, -.8, -1.6, -1.6};
int lpcnet_plc_conceal(LPCNetPLCState *st, opus_int16 *pcm) {
  int i;
  celt_assert(st->loaded);
  if (st->blend == 0) {
#ifdef OPUS_FAST
    if (st->analysis_gap) lpcnet_encoder_reset(&st->enc);
    if (st->predict_pos == 0) OPUS_CLEAR(&st->plc_net, 1);
    else st->plc_net = st->plc_bak[st->plc_older];
#ifdef OPUS_X86_COPY_AVX2
    float pcm0[FARGAN_CONT_SAMPLES];
    /* the features two frames at a time, then burg_cepstral_analysis() of all frames and the network, whose predictions for these
       frames nobody reads */
    float x[PLC_BUF_SIZE], warmup[PLC_BUF_SIZE/FRAME_SIZE][PLC_NET_IN];
    int count = 0, nb_warmup = 0, k;
    celt_assert(st->analysis_pos >= 0);
    for (k=0;st->analysis_pos + (k+1)*FRAME_SIZE <= PLC_BUF_SIZE;k++) {
      const opus_int16 *frame = plc_frame(st, st->analysis_pos + k*FRAME_SIZE);
      for (i=0;i<FRAME_SIZE;i++) x[k*FRAME_SIZE+i] = frame[i];
    }
    while (st->analysis_pos + FRAME_SIZE <= PLC_BUF_SIZE) {
      float features[2][NB_TOTAL_FEATURES];
      const int n = st->analysis_pos + 2*FRAME_SIZE <= PLC_BUF_SIZE ? 2 : 1;
      if (n == 2) lpcnet_compute_two_frames_features_float(&st->enc, &x[count*FRAME_SIZE], features[0], st->arch);
      else lpcnet_compute_single_frame_features_float(&st->enc, &x[count*FRAME_SIZE], features[0], st->arch);
      for (k=0;k<n;k++) {
        if ((!st->analysis_gap || count>0) && st->analysis_pos >= st->predict_pos) {
          queue_features(st, features[k]);
          OPUS_COPY(&warmup[nb_warmup][2*NB_BANDS], features[k], NB_FEATURES);
          warmup[nb_warmup][2*NB_BANDS+NB_FEATURES] = 1;
          nb_warmup++;
        }
        st->analysis_pos += FRAME_SIZE;
        count++;
      }
      OPUS_COPY(st->features, features[n-1], NB_TOTAL_FEATURES);
    }
    if (nb_warmup > 0) {
      /* the last frames, without a hole */
      burg_cepstral_frames(warmup[0], PLC_NET_IN, &x[(count-nb_warmup)*FRAME_SIZE], nb_warmup);
      plc_warmup(st, warmup[0], nb_warmup);
    }
    for (k=0;k<2;k++) {
      plc_backup(st);
      get_fec_or_pred(st, st->features);
      queue_features(st, st->features);
    }
#else
    int count = 0, n = 0;
    float plc_features[PLC_BUF_SIZE/FRAME_SIZE+2][2*NB_BANDS+NB_FEATURES+1];
    float next[2][NB_FEATURES];
    const float *in[PLC_BUF_SIZE/FRAME_SIZE+2];
    float *out[PLC_BUF_SIZE/FRAME_SIZE+2];
    float pcm0[FARGAN_CONT_SAMPLES];
    while (st->analysis_pos + FRAME_SIZE <= PLC_BUF_SIZE) {
      float x[PITCHDNN_MAX_FRAMES*FRAME_SIZE];
      float features[PITCHDNN_MAX_FRAMES*NB_TOTAL_FEATURES];
      int k, group = IMIN(PITCHDNN_MAX_FRAMES, (PLC_BUF_SIZE-st->analysis_pos)/FRAME_SIZE);
      celt_assert(st->analysis_pos >= 0);
      for (k=0;k<group;k++) {
        const opus_int16 *frame = plc_frame(st, st->analysis_pos + k*FRAME_SIZE);
        for (i=0;i<FRAME_SIZE;i++) x[k*FRAME_SIZE+i] = frame[i];
      }
      lpcnet_compute_frames_features_float(&st->enc, x, features, group, st->arch);
      for (k=0;k<group;k++) {
        if ((!st->analysis_gap || count>0) && st->analysis_pos >= st->predict_pos) {
          burg_cepstral_analysis(plc_features[n], &x[k*FRAME_SIZE]);
          queue_features(st, &features[k*NB_TOTAL_FEATURES]);
          OPUS_COPY(&plc_features[n][2*NB_BANDS], &features[k*NB_TOTAL_FEATURES], NB_FEATURES);
          plc_features[n][2*NB_BANDS+NB_FEATURES] = 1;
          in[n] = plc_features[n];
          out[n++] = NULL;
        }
        st->analysis_pos += FRAME_SIZE;
        count++;
      }
      OPUS_COPY(st->features, &features[(group-1)*NB_TOTAL_FEATURES], NB_TOTAL_FEATURES);
    }
    /* all predictions after the analysis, which does not need them, together with those for the next two frames */
    for (i=0;i<2;i++) {
      in[n] = next_fec(st, next[i], plc_features[n]);
      out[n] = in[n] == NULL ? next[i] : NULL;
      n++;
    }
    for (i=0;i<n;) {
#ifdef OPUS_ARM_DOTPROD_DISPATCH
      if (n-i >= 4 && plc_pred4(st, &out[i], &in[i])) { i += 4; continue; }
#endif
      plc_backup(st);
      compute_plc_pred(st, out[i], in[i]);
      i++;
    }
    for (i=0;i<2;i++) queue_features(st, next[i]);
#endif
    celt_assert(FARGAN_CONT_SAMPLES == 2*FRAME_SIZE);
    {
      const opus_int16 *old = plc_frame(st, PLC_BUF_SIZE-2*FRAME_SIZE), *last = plc_frame(st, PLC_BUF_SIZE-FRAME_SIZE);
      for (i=0;i<FRAME_SIZE;i++) pcm0[i] = (1.f/32768.f)*old[i];
      for (i=0;i<FRAME_SIZE;i++) pcm0[FRAME_SIZE+i] = (1.f/32768.f)*last[i];
    }
    fargan_cont(&st->fargan, pcm0, st->cont_features);
    st->analysis_gap = 0;
  }
  plc_backup(st);
#else
    int count = 0;
    if (st->analysis_gap) lpcnet_encoder_reset(&st->enc);
    if (st->predict_pos == 0) OPUS_CLEAR(&st->plc_net, 1);
    else st->plc_net = st->plc_bak[0];
    while (st->analysis_pos + FRAME_SIZE <= PLC_BUF_SIZE) {
      float x[FRAME_SIZE];
      float plc_features[2*NB_BANDS+NB_FEATURES+1];
      celt_assert(st->analysis_pos >= 0);
      for (i=0;i<FRAME_SIZE;i++) x[i] = 32768.f*st->pcm[st->analysis_pos+i];
      burg_cepstral_analysis(plc_features, x);
      lpcnet_compute_single_frame_features_float(&st->enc, x, st->features, st->arch);
      if ((!st->analysis_gap || count>0) && st->analysis_pos >= st->predict_pos) {
        queue_features(st, st->features);
        OPUS_COPY(&plc_features[2*NB_BANDS], st->features, NB_FEATURES);
        plc_features[2*NB_BANDS+NB_FEATURES] = 1;
        st->plc_bak[0] = st->plc_bak[1];
        st->plc_bak[1] = st->plc_net;
        compute_plc_pred(st, st->features, plc_features);
      }
      st->analysis_pos += FRAME_SIZE;
      count++;
    }
    st->plc_bak[0] = st->plc_bak[1];
    st->plc_bak[1] = st->plc_net;
    get_fec_or_pred(st, st->features);
    queue_features(st, st->features);
    st->plc_bak[0] = st->plc_bak[1];
    st->plc_bak[1] = st->plc_net;
    get_fec_or_pred(st, st->features);
    queue_features(st, st->features);
    fargan_cont(&st->fargan, &st->pcm[PLC_BUF_SIZE-FARGAN_CONT_SAMPLES], st->cont_features);
    st->analysis_gap = 0;
  }
  st->plc_bak[0] = st->plc_bak[1];
  st->plc_bak[1] = st->plc_net;
#endif
  if (get_fec_or_pred(st, st->features)) st->loss_count = 0;
  else st->loss_count++;
  if (st->loss_count >= 10) st->features[0] = MAX16(-15, st->features[0]+att_table[9] - 2*(st->loss_count-9));
  else st->features[0] = MAX16(-15, st->features[0]+att_table[st->loss_count]);
  fargan_synthesize_int(&st->fargan, pcm, &st->features[0]);
  queue_features(st, st->features);
  if (st->analysis_pos - FRAME_SIZE >= 0) st->analysis_pos -= FRAME_SIZE;
  else st->analysis_gap = 1;
  st->predict_pos = PLC_BUF_SIZE;
#ifdef OPUS_FAST
  plc_store(st, pcm);
#else
  OPUS_MOVE(st->pcm, &st->pcm[FRAME_SIZE], PLC_BUF_SIZE-FRAME_SIZE);
  for (i=0;i<FRAME_SIZE;i++) st->pcm[PLC_BUF_SIZE-FRAME_SIZE+i] = (1.f/32768.f)*pcm[i];
#endif
  st->blend = 1;
  return 0;
}
