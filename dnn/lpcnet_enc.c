/* Copyright (c) 2017-2019 Mozilla */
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

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "kiss_fft.h"
#include "common.h"
#include <math.h>
#include "freq.h"
#include "pitch.h"
#include "arch.h"
#include <assert.h>
#include "lpcnet_private.h"
#include "lpcnet.h"
#include "os_support.h"
#include "_kiss_fft_guts.h"
#include "celt_lpc.h"
#include "mathops.h"
#ifdef OPUS_FAST
#include "arm/enc_features_neon.h"
#endif
#ifdef OPUS_X86_COPY_AVX2
#include "x86/enc_features_avx2.h"
#endif


int lpcnet_encoder_get_size(void) {
  return sizeof(LPCNetEncState);
}

void lpcnet_encoder_reset(LPCNetEncState *st) {
  OPUS_CLEAR((char*)&st->LPCNET_ENC_RESET_START,
          sizeof(LPCNetEncState)-
          ((char*)&st->LPCNET_ENC_RESET_START - (char*)st));
  pitchdnn_reset(&st->pitchdnn);
}

int lpcnet_encoder_init(LPCNetEncState *st) {
  memset(st, 0, sizeof(*st));
  pitchdnn_init(&st->pitchdnn);
  return 0;
}

int lpcnet_encoder_load_model(LPCNetEncState *st, const void *data, int len) {
  return pitchdnn_load_model(&st->pitchdnn, data, len);
}

LPCNetEncState *lpcnet_encoder_create(void) {
  LPCNetEncState *st;
  st = (LPCNetEncState*)opus_alloc(lpcnet_encoder_get_size());
  lpcnet_encoder_init(st);
  return st;
}

void lpcnet_encoder_destroy(LPCNetEncState *st) {
  opus_free(st);
}

#ifdef OPUS_FAST
/* in: the OVERLAP_SIZE samples before the frame (st->analysis_mem) and the frame, one behind the other */
static void frame_analysis(kiss_fft_cpx *X, float *Ex, const float *in) {
  float x[WINDOW_SIZE];
  apply_window(x, in);
#else
static void frame_analysis(LPCNetEncState *st, kiss_fft_cpx *X, float *Ex, const float *in) {
  float x[WINDOW_SIZE];
  OPUS_COPY(x, st->analysis_mem, OVERLAP_SIZE);
  OPUS_COPY(&x[OVERLAP_SIZE], in, FRAME_SIZE);
  OPUS_COPY(st->analysis_mem, &in[FRAME_SIZE-OVERLAP_SIZE], OVERLAP_SIZE);
  apply_window(x);
#endif
  forward_transform(X, x);
  lpcn_compute_band_energy(Ex, X);
#ifdef OPUS_FAST
}

#ifdef OPUS_X86_COPY_AVX2
#define celt_log10(x) (0.3010299957f*celt_log2(x))

/* compute_frame_features() of one frame or of two at once. With two, lpc_from_cepstrum(), which mostly waits for its own last result, does both side by
   side, and the pitch network reads its weights once: nothing that one frame leaves behind goes into these for the next, but the network's state. */
typedef struct {
  float aligned_in[FRAME_SIZE];
  float ceps[NB_BANDS];
  float lpc[LPC_ORDER];
} frame_front;

static void features_front(LPCNetEncState *st, frame_front *f, float *if_features, const float *in) {
  int i;
  float Ly[NB_BANDS];
  float follow, logMax;
  kiss_fft_cpx X[FREQ_SIZE];
  float Ex[NB_BANDS];
  float x[WINDOW_SIZE];
  OPUS_COPY(f->aligned_in, &st->analysis_mem[OVERLAP_SIZE-TRAINING_OFFSET], TRAINING_OFFSET);
  OPUS_COPY(x, st->analysis_mem, OVERLAP_SIZE);
  OPUS_COPY(&x[OVERLAP_SIZE], in, FRAME_SIZE);
  OPUS_COPY(st->analysis_mem, &x[FRAME_SIZE], OVERLAP_SIZE);
  frame_analysis(X, Ex, x);
  if_features[0] = MAX16(-1.f, MIN16(1.f, (1.f/64)*(10.f*celt_log10(1e-15f + X[0].r*X[0].r)-6.f)));
  if_features_avx2(if_features, X, st->prev_if);
  OPUS_COPY(st->prev_if, X, PITCH_IF_MAX_FREQ);
  logMax = -2;
  follow = -2;
  band_log10_avx2(Ly, Ex);
  for (i=0;i<NB_BANDS;i++) {
    Ly[i] = MAX16(logMax-8, MAX16(follow-2.5f, Ly[i]));
    logMax = MAX16(logMax, Ly[i]);
    follow = MAX16(follow-2.5f, Ly[i]);
  }
  dct(f->ceps, Ly);
  f->ceps[0] -= 4;
  OPUS_COPY(&f->aligned_in[TRAINING_OFFSET], in, FRAME_SIZE-TRAINING_OFFSET);
}

/* What the pitch network needs. exc: the excitation of the past and this frame, lp: this frame's place in the residual. Returns the energy. */
static float features_pitch_in(LPCNetEncState *st, const frame_front *f, float *exc, float *lp, float *xcorr_features, int arch) {
  int i;
  float xx;
  float x[FRAME_SIZE+LPC_ORDER];
  float xcorr[PITCH_MAX_PERIOD];
  float ener_norm[PITCH_MAX_PERIOD - PITCH_MIN_PERIOD];
  /* [b,a]=ellip(2, 2, 20, 1200/8000); */
  static const float lp_b[2] = {-0.84946f, 1.f};
  static const float lp_a[2] = {-1.54220f, 0.70781f};
  OPUS_COPY(&x[0], st->pitch_mem, LPC_ORDER);
  OPUS_COPY(&x[LPC_ORDER], f->aligned_in, FRAME_SIZE);
  OPUS_COPY(st->pitch_mem, &f->aligned_in[FRAME_SIZE-LPC_ORDER], LPC_ORDER);
  celt_fir(&x[LPC_ORDER], f->lpc, lp, FRAME_SIZE, LPC_ORDER, arch);
  excitation_avx2(&exc[PITCH_MAX_PERIOD], lp, &st->pitch_filt);
  xx = lowpass_energies(lp, st->lp_mem, lp_b, lp_a, exc, ener_norm);
  celt_pitch_xcorr(&exc[PITCH_MAX_PERIOD], exc, xcorr, FRAME_SIZE, PITCH_MAX_PERIOD-PITCH_MIN_PERIOD, arch);
  for (i=0;i<PITCH_MAX_PERIOD-PITCH_MIN_PERIOD;i++) xcorr_features[i] = 2*xcorr[i] / ener_norm[i];
  return xx;
}

static void features_end(LPCNetEncState *st, const frame_front *f, const float *lp, float xx, float dnn_pitch) {
  float xy, yy, frame_corr;
  const int pitch = (int)floor(.5+256./pow(2.f,((1./60.)*((dnn_pitch+1.5)*60))));
  pitch_energies(lp, lp - pitch, &yy, &xy);
  frame_corr = xy/sqrt(1+xx*yy);
  frame_corr = log(1.f+exp(5.f*frame_corr))/log(1+exp(5.f));
  st->dnn_pitch = dnn_pitch;
  OPUS_COPY(st->lpc, f->lpc, LPC_ORDER);
  OPUS_COPY(st->features, f->ceps, NB_BANDS);
  st->features[NB_BANDS] = dnn_pitch;
  st->features[NB_BANDS + 1] = frame_corr-.5f;
  OPUS_COPY(&st->features[NB_BANDS+2], f->lpc, LPC_ORDER);
}

static void features_back(LPCNetEncState *st, const frame_front *f, const float *if_features, int arch) {
  float *const lp = &st->lp_buf[PITCH_MAX_PERIOD];
  float xx;
  OPUS_MOVE(st->exc_buf, &st->exc_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
  OPUS_MOVE(st->lp_buf, &st->lp_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
  xx = features_pitch_in(st, f, st->exc_buf, lp, st->xcorr_features, arch);
  features_end(st, f, lp, xx, compute_pitchdnn(&st->pitchdnn, if_features, st->xcorr_features, arch));
}

void compute_frame_features(LPCNetEncState *st, const float *in, int arch) {
  frame_front f;
  features_front(st, &f, st->if_features, in);
  lpc_from_cepstrum(f.lpc, f.ceps);
  features_back(st, &f, st->if_features, arch);
}

/* lpcnet_compute_single_frame_features_float() of two frames */
void lpcnet_compute_two_frames_features_float(LPCNetEncState *st, const float *pcm, float *features, int arch) {
  frame_front f[2];
  float x[2*FRAME_SIZE], if_features[PITCH_IF_FEATURES];
  preemphasis(x, &st->mem_preemph, pcm, PREEMPHASIS, 2*FRAME_SIZE);
  features_front(st, &f[0], if_features, x);
  features_front(st, &f[1], st->if_features, x + FRAME_SIZE);
  lpc_from_two_cepstra(f[0].lpc, f[1].lpc, f[0].ceps, f[1].ceps);
#ifdef OPUS_X86_COPY_AVX512
  {
    float exc[PITCH_MAX_PERIOD+2*FRAME_SIZE], lp[PITCH_MAX_PERIOD+2*FRAME_SIZE], xcorr_features[PITCH_MAX_PERIOD - PITCH_MIN_PERIOD];
    float xx[2], pitch[2];
    const float *const ifs[2] = {if_features, st->if_features}, *const xcorrs[2] = {xcorr_features, st->xcorr_features};
    OPUS_COPY(exc, &st->exc_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
    OPUS_COPY(lp, &st->lp_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
    xx[0] = features_pitch_in(st, &f[0], exc, &lp[PITCH_MAX_PERIOD], xcorr_features, arch);
    xx[1] = features_pitch_in(st, &f[1], &exc[FRAME_SIZE], &lp[PITCH_MAX_PERIOD+FRAME_SIZE], st->xcorr_features, arch);
    compute_pitchdnn_two(&st->pitchdnn, pitch, ifs, xcorrs, arch);
    features_end(st, &f[0], &lp[PITCH_MAX_PERIOD], xx[0], pitch[0]);
    OPUS_COPY(features, st->features, NB_TOTAL_FEATURES);
    features_end(st, &f[1], &lp[PITCH_MAX_PERIOD+FRAME_SIZE], xx[1], pitch[1]);
    OPUS_COPY(st->exc_buf, &exc[FRAME_SIZE], PITCH_MAX_PERIOD+FRAME_SIZE);
    OPUS_COPY(st->lp_buf, &lp[FRAME_SIZE], PITCH_MAX_PERIOD+FRAME_SIZE);
  }
#else
  features_back(st, &f[0], if_features, arch);
  OPUS_COPY(features, st->features, NB_TOTAL_FEATURES);
  features_back(st, &f[1], st->if_features, arch);
#endif
  OPUS_COPY(features + NB_TOTAL_FEATURES, st->features, NB_TOTAL_FEATURES);
}
#else
static void biquad(float *y, float mem[2], const float *x, const float *b, const float *a, int N) {
  int i;
  float mem0, mem1;
  mem0 = mem[0];
  mem1 = mem[1];
  for (i=0;i<N;i++) {
    float xi, yi, mem00;
    xi = x[i];
    yi = x[i] + mem0;
    mem00 = mem0;
    /* Original code:
    mem0 = mem1 + (b[0]*xi - a[0]*yi);
    mem1 = (b[1]*xi - a[1]*yi);
    Modified to reduce dependency chains: (the +1e-30f forces the ordering and has no effect on the output)
    */
    mem0 = (b[0]-a[0])*xi + mem1 - a[0]*mem0;
    mem1 = (b[1]-a[1])*xi + 1e-30f - a[1]*mem00;
    y[i] = yi;
  }
  mem[0] = mem0;
  mem[1] = mem1;
}

#define celt_log10(x) (0.3010299957f*celt_log2(x))

/* compute_frame_features() up to the cepstrum, and from the LPC coefficients on, so that two frames can share the
   time in between and go side by side there. in: as for frame_analysis(). */
static void features_front(LPCNetEncState *st, const float *in, float *if_features, float *cepstrum) {
  int i;
  float Ly[NB_BANDS];
  float follow, logMax;
  kiss_fft_cpx X[FREQ_SIZE];
  float Ex[NB_BANDS];
  frame_analysis(X, Ex, in);
#ifdef ENC_NEON
  {
    float t = 10.f*vgetq_lane_f32(log10_neon(vdupq_n_f32(1e-15f + X[0].r*X[0].r)), 0)-6.f;
    t *= 1.f/64;
    if_features[0] = MAX16(-1.f, MIN16(1.f, t));
  }
  if_features_neon(if_features, X, st->prev_if);
#else
  if_features[0] = MAX16(-1.f, MIN16(1.f, (1.f/64)*(10.f*celt_log10(1e-15f + X[0].r*X[0].r)-6.f)));
  for (i=1;i<PITCH_IF_MAX_FREQ;i++) {
    kiss_fft_cpx prod;
    float norm_1;
    C_MULC(prod, X[i], st->prev_if[i]);
    norm_1 = 1.f/sqrt(1e-15f + prod.r*prod.r + prod.i*prod.i);
    C_MULBYSCALAR(prod, norm_1);
    if_features[3*i-2] = prod.r;
    if_features[3*i-1] = prod.i;
    if_features[3*i] = MAX16(-1.f, MIN16(1.f, (1.f/64)*(10.f*celt_log10(1e-15f + X[i].r*X[i].r + X[i].i*X[i].i)-6.f)));
  }
#endif
  OPUS_COPY(st->prev_if, X, PITCH_IF_MAX_FREQ);
  /*for (i=0;i<88;i++) printf("%f ", if_features[i]);printf("\n");*/
  logMax = -2;
  follow = -2;
#ifdef ENC_NEON
  band_log10_neon(Ly, Ex);
#endif
  for (i=0;i<NB_BANDS;i++) {
#ifndef ENC_NEON
    Ly[i] = celt_log10(1e-2f+Ex[i]);
#endif
    Ly[i] = MAX16(logMax-8, MAX16(follow-2.5f, Ly[i]));
    logMax = MAX16(logMax, Ly[i]);
    follow = MAX16(follow-2.5f, Ly[i]);
  }
  dct(cepstrum, Ly);
  cepstrum[0] -= 4;
}

/* Where features_back1() starts in the input of features_front(): at the frame that is TRAINING_OFFSET samples late, and the LPC_ORDER
   samples before it. */
#define BACK_OFFSET (OVERLAP_SIZE-TRAINING_OFFSET-LPC_ORDER)

/* features_back() before and after the pitch network. x: the frame, with the LPC_ORDER samples before it in front.
   exc, lp: the last PITCH_MAX_PERIOD samples of the residual and of its low-pass, behind them room for the frame's.
   Returns the energy of the frame. */
static float features_back1(LPCNetEncState *st, const float *x, const float *lpc, float *exc, float *lp, float *xcorr_features, float *features, int arch) {
  int i;
  float xx;
#ifndef ENC_NEON_SUMS
  float xcorr[PITCH_MAX_PERIOD];
  float ener0;
  float ener;
  float ener_norm[PITCH_MAX_PERIOD - PITCH_MIN_PERIOD];
#endif
  /* [b,a]=ellip(2, 2, 20, 1200/8000); */
  static const float lp_b[2] = {-0.84946f, 1.f};
  static const float lp_a[2] = {-1.54220f, 0.70781f};
  for (i=0;i<LPC_ORDER;i++) features[NB_BANDS+2+i] = lpc[i];
#ifdef ENC_NEON_SUMS
  lpc_residual(&lp[PITCH_MAX_PERIOD], &exc[PITCH_MAX_PERIOD], &x[LPC_ORDER], lpc, &st->pitch_filt);
#else
  celt_fir(&x[LPC_ORDER], lpc, &lp[PITCH_MAX_PERIOD], FRAME_SIZE, LPC_ORDER, arch);
  for (i=0;i<FRAME_SIZE;i++) {
    exc[PITCH_MAX_PERIOD+i] = lp[PITCH_MAX_PERIOD+i] + .7f*st->pitch_filt;
    st->pitch_filt = lp[PITCH_MAX_PERIOD+i];
    /*printf("%f\n", exc[PITCH_MAX_PERIOD+i]);*/
  }
#endif
#ifdef ENC_NEON_SUMS
  xx = filter_and_xcorr(&lp[PITCH_MAX_PERIOD], st->lp_mem, lp_b, lp_a, exc, xcorr_features);
#else
  biquad(&lp[PITCH_MAX_PERIOD], st->lp_mem, &lp[PITCH_MAX_PERIOD], lp_b, lp_a, FRAME_SIZE);
  {
    double ener1;
    const float *buf = exc;
    celt_pitch_xcorr(&buf[PITCH_MAX_PERIOD], buf, xcorr, FRAME_SIZE, PITCH_MAX_PERIOD-PITCH_MIN_PERIOD, arch);
    ener0 = celt_inner_prod(&buf[PITCH_MAX_PERIOD], &buf[PITCH_MAX_PERIOD], FRAME_SIZE, arch);
    ener1 = celt_inner_prod(&buf[0], &buf[0], FRAME_SIZE, arch);
    /*printf("%f\n", st->frame_weight[sub]);*/
    for (i=0;i<PITCH_MAX_PERIOD-PITCH_MIN_PERIOD;i++) {
      ener = 1 + ener0 + ener1;
      xcorr_features[i] = 2*xcorr[i];
      ener_norm[i] = ener;
      ener1 += buf[i+FRAME_SIZE]*(double)buf[i+FRAME_SIZE] - buf[i]*(double)buf[i];
      /*printf("%f ", xcorr_features[i]);*/
    }
    /* Split in a separate loop so the compiler can vectorize it */
    for (i=0;i<PITCH_MAX_PERIOD-PITCH_MIN_PERIOD;i++) {
      xcorr_features[i] /= ener_norm[i];
    }
    /*printf("\n");*/
  }
#endif
#ifndef ENC_NEON_SUMS
  xx = celt_inner_prod(&lp[PITCH_MAX_PERIOD], &lp[PITCH_MAX_PERIOD], FRAME_SIZE, arch);
#endif
  return xx;
}

static int pitch_lag(float dnn_pitch) {
  return (int)floor(.5+256./pow(2.f,((1./60.)*((dnn_pitch+1.5)*60))));
}

/* The pitch and the correlation at its lag: xx, yy = energies of the frame and of the samples before it, xy = their product */
static void pitch_features(float *features, float dnn_pitch, float xx, float xy, float yy) {
  float frame_corr;
  /*printf("%f %f\n", frame_corr, xy/sqrt(1e-15+xx*yy));*/
  frame_corr = xy/sqrt(1+xx*yy);
  frame_corr = log(1.f+exp(5.f*frame_corr))/log(1+exp(5.f));
  features[NB_BANDS] = dnn_pitch;
  features[NB_BANDS + 1] = frame_corr-.5f;
}

/* lp: the last PITCH_MAX_PERIOD samples before the frame in lp_buf, and the frame */
static void features_back2(const float *lp, float dnn_pitch, float xx, float *features, int arch) {
  float xy, yy;
  const int pitch = pitch_lag(dnn_pitch);
  (void)arch;
#ifdef ENC_NEON_SUMS
  xy = energy_and_corr(&lp[PITCH_MAX_PERIOD], &lp[PITCH_MAX_PERIOD-pitch], &yy);
#else
  yy = celt_inner_prod(&lp[PITCH_MAX_PERIOD-pitch], &lp[PITCH_MAX_PERIOD-pitch], FRAME_SIZE, arch);
  xy = celt_inner_prod(&lp[PITCH_MAX_PERIOD], &lp[PITCH_MAX_PERIOD-pitch], FRAME_SIZE, arch);
#endif
  pitch_features(features, dnn_pitch, xx, xy, yy);
}

static void features_back(LPCNetEncState *st, const float *x, const float *if_features, const float *lpc, float *features, int arch) {
  float xx;
  OPUS_MOVE(st->exc_buf, &st->exc_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
  OPUS_MOVE(st->lp_buf, &st->lp_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
  xx = features_back1(st, x, lpc, st->exc_buf, st->lp_buf, st->xcorr_features, features, arch);
  st->dnn_pitch = compute_pitchdnn(&st->pitchdnn, if_features, st->xcorr_features, arch);
  features_back2(st->lp_buf, st->dnn_pitch, xx, features, arch);
}

void compute_frame_features(LPCNetEncState *st, const float *in, int arch) {
  float x[WINDOW_SIZE];
  OPUS_COPY(x, st->analysis_mem, OVERLAP_SIZE);
  OPUS_COPY(&x[OVERLAP_SIZE], in, FRAME_SIZE);
  OPUS_COPY(st->analysis_mem, &x[FRAME_SIZE], OVERLAP_SIZE);
  features_front(st, x, st->if_features, st->features);
  lpc_from_cepstrum(st->lpc, st->features);
  features_back(st, &x[BACK_OFFSET], st->if_features, st->lpc, st->features, arch);
}
#endif

void preemphasis(float *y, float *mem, const float *x, float coef, int N) {
#ifdef OPUS_X86_COPY_AVX2
  preemphasis8(y, mem, x, coef, N);
#else
  int i=0;
#ifdef ENC_NEON
  if (N >= 4) i = preemphasis_neon(y, mem, x, coef, N);
#endif
  for (;i<N;i++) {
    float yi;
    yi = x[i] + *mem;
    *mem = -coef*x[i];
    y[i] = yi;
  }
#endif
}
#else
}

static void biquad(float *y, float mem[2], const float *x, const float *b, const float *a, int N) {
  int i;
  float mem0, mem1;
  mem0 = mem[0];
  mem1 = mem[1];
  for (i=0;i<N;i++) {
    float xi, yi, mem00;
    xi = x[i];
    yi = x[i] + mem0;
    mem00 = mem0;
    /* Original code:
    mem0 = mem1 + (b[0]*xi - a[0]*yi);
    mem1 = (b[1]*xi - a[1]*yi);
    Modified to reduce dependency chains: (the +1e-30f forces the ordering and has no effect on the output)
    */
    mem0 = (b[0]-a[0])*xi + mem1 - a[0]*mem0;
    mem1 = (b[1]-a[1])*xi + 1e-30f - a[1]*mem00;
    y[i] = yi;
  }
  mem[0] = mem0;
  mem[1] = mem1;
}

#define celt_log10(x) (0.3010299957f*celt_log2(x))

void compute_frame_features(LPCNetEncState *st, const float *in, int arch) {
  float aligned_in[FRAME_SIZE];
  int i;
  float Ly[NB_BANDS];
  float follow, logMax;
  kiss_fft_cpx X[FREQ_SIZE];
  float Ex[NB_BANDS];
  float xcorr[PITCH_MAX_PERIOD];
  float ener0;
  float ener;
  float x[FRAME_SIZE+LPC_ORDER];
  float frame_corr;
  float xy, xx, yy;
  int pitch;
  float ener_norm[PITCH_MAX_PERIOD - PITCH_MIN_PERIOD];
  /* [b,a]=ellip(2, 2, 20, 1200/8000); */
  static const float lp_b[2] = {-0.84946f, 1.f};
  static const float lp_a[2] = {-1.54220f, 0.70781f};
  OPUS_COPY(aligned_in, &st->analysis_mem[OVERLAP_SIZE-TRAINING_OFFSET], TRAINING_OFFSET);
  frame_analysis(st, X, Ex, in);
  st->if_features[0] = MAX16(-1.f, MIN16(1.f, (1.f/64)*(10.f*celt_log10(1e-15f + X[0].r*X[0].r)-6.f)));
  for (i=1;i<PITCH_IF_MAX_FREQ;i++) {
    kiss_fft_cpx prod;
    float norm_1;
    C_MULC(prod, X[i], st->prev_if[i]);
    norm_1 = 1.f/sqrt(1e-15f + prod.r*prod.r + prod.i*prod.i);
    C_MULBYSCALAR(prod, norm_1);
    st->if_features[3*i-2] = prod.r;
    st->if_features[3*i-1] = prod.i;
    st->if_features[3*i] = MAX16(-1.f, MIN16(1.f, (1.f/64)*(10.f*celt_log10(1e-15f + X[i].r*X[i].r + X[i].i*X[i].i)-6.f)));
  }
  OPUS_COPY(st->prev_if, X, PITCH_IF_MAX_FREQ);
  /*for (i=0;i<88;i++) printf("%f ", st->if_features[i]);printf("\n");*/
  logMax = -2;
  follow = -2;
  for (i=0;i<NB_BANDS;i++) {
    Ly[i] = celt_log10(1e-2f+Ex[i]);
    Ly[i] = MAX16(logMax-8, MAX16(follow-2.5f, Ly[i]));
    logMax = MAX16(logMax, Ly[i]);
    follow = MAX16(follow-2.5f, Ly[i]);
  }
  dct(st->features, Ly);
  st->features[0] -= 4;
  lpc_from_cepstrum(st->lpc, st->features);
  for (i=0;i<LPC_ORDER;i++) st->features[NB_BANDS+2+i] = st->lpc[i];
  OPUS_MOVE(st->exc_buf, &st->exc_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
  OPUS_MOVE(st->lp_buf, &st->lp_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
  OPUS_COPY(&aligned_in[TRAINING_OFFSET], in, FRAME_SIZE-TRAINING_OFFSET);
  OPUS_COPY(&x[0], st->pitch_mem, LPC_ORDER);
  OPUS_COPY(&x[LPC_ORDER], aligned_in, FRAME_SIZE);
  OPUS_COPY(st->pitch_mem, &aligned_in[FRAME_SIZE-LPC_ORDER], LPC_ORDER);
  celt_fir(&x[LPC_ORDER], st->lpc, &st->lp_buf[PITCH_MAX_PERIOD], FRAME_SIZE, LPC_ORDER, arch);
  for (i=0;i<FRAME_SIZE;i++) {
    st->exc_buf[PITCH_MAX_PERIOD+i] = st->lp_buf[PITCH_MAX_PERIOD+i] + .7f*st->pitch_filt;
    st->pitch_filt = st->lp_buf[PITCH_MAX_PERIOD+i];
    /*printf("%f\n", st->exc_buf[PITCH_MAX_PERIOD+i]);*/
  }
  biquad(&st->lp_buf[PITCH_MAX_PERIOD], st->lp_mem, &st->lp_buf[PITCH_MAX_PERIOD], lp_b, lp_a, FRAME_SIZE);
  {
    double ener1;
    float *buf = st->exc_buf;
    celt_pitch_xcorr(&buf[PITCH_MAX_PERIOD], buf, xcorr, FRAME_SIZE, PITCH_MAX_PERIOD-PITCH_MIN_PERIOD, arch);
    ener0 = celt_inner_prod(&buf[PITCH_MAX_PERIOD], &buf[PITCH_MAX_PERIOD], FRAME_SIZE, arch);
    ener1 = celt_inner_prod(&buf[0], &buf[0], FRAME_SIZE, arch);
    /*printf("%f\n", st->frame_weight[sub]);*/
    for (i=0;i<PITCH_MAX_PERIOD-PITCH_MIN_PERIOD;i++) {
      ener = 1 + ener0 + ener1;
      st->xcorr_features[i] = 2*xcorr[i];
      ener_norm[i] = ener;
      ener1 += buf[i+FRAME_SIZE]*(double)buf[i+FRAME_SIZE] - buf[i]*(double)buf[i];
      /*printf("%f ", st->xcorr_features[i]);*/
    }
    /* Split in a separate loop so the compiler can vectorize it */
    for (i=0;i<PITCH_MAX_PERIOD-PITCH_MIN_PERIOD;i++) {
      st->xcorr_features[i] /= ener_norm[i];
    }
    /*printf("\n");*/
  }
  st->dnn_pitch = compute_pitchdnn(&st->pitchdnn, st->if_features, st->xcorr_features, arch);
  pitch = (int)floor(.5+256./pow(2.f,((1./60.)*((st->dnn_pitch+1.5)*60))));
  xx = celt_inner_prod(&st->lp_buf[PITCH_MAX_PERIOD], &st->lp_buf[PITCH_MAX_PERIOD], FRAME_SIZE, arch);
  yy = celt_inner_prod(&st->lp_buf[PITCH_MAX_PERIOD-pitch], &st->lp_buf[PITCH_MAX_PERIOD-pitch], FRAME_SIZE, arch);
  xy = celt_inner_prod(&st->lp_buf[PITCH_MAX_PERIOD], &st->lp_buf[PITCH_MAX_PERIOD-pitch], FRAME_SIZE, arch);
  /*printf("%f %f\n", frame_corr, xy/sqrt(1e-15+xx*yy));*/
  frame_corr = xy/sqrt(1+xx*yy);
  frame_corr = log(1.f+exp(5.f*frame_corr))/log(1+exp(5.f));
  st->features[NB_BANDS] = st->dnn_pitch;
  st->features[NB_BANDS + 1] = frame_corr-.5f;
}

void preemphasis(float *y, float *mem, const float *x, float coef, int N) {
  int i;
  for (i=0;i<N;i++) {
    float yi;
    yi = x[i] + *mem;
    *mem = -coef*x[i];
    y[i] = yi;
  }
}
#endif

static int lpcnet_compute_single_frame_features_impl(LPCNetEncState *st, float *x, float features[NB_TOTAL_FEATURES], int arch) {
  preemphasis(x, &st->mem_preemph, x, PREEMPHASIS, FRAME_SIZE);
  compute_frame_features(st, x, arch);
  OPUS_COPY(features, &st->features[0], NB_TOTAL_FEATURES);
  return 0;
}

int lpcnet_compute_single_frame_features(LPCNetEncState *st, const opus_int16 *pcm, float features[NB_TOTAL_FEATURES], int arch) {
  int i;
  float x[FRAME_SIZE];
  for (i=0;i<FRAME_SIZE;i++) x[i] = pcm[i];
  lpcnet_compute_single_frame_features_impl(st, x, features, arch);
  return 0;
}

int lpcnet_compute_single_frame_features_float(LPCNetEncState *st, const float *pcm, float features[NB_TOTAL_FEATURES], int arch) {
  int i;
  float x[FRAME_SIZE];
  for (i=0;i<FRAME_SIZE;i++) x[i] = pcm[i];
  lpcnet_compute_single_frame_features_impl(st, x, features, arch);
  return 0;
}

#ifndef OPUS_X86_COPY_AVX2
#ifdef OPUS_FAST
void lpcnet_compute_two_frames_features_float(LPCNetEncState *st, const float *pcm, float *features, int arch) {
  lpcnet_compute_frames_features_float(st, pcm, features, 2, arch);
}

/* every stage for all frames before the next stage: see compute_pitchdnn_frames() */
void lpcnet_compute_frames_features_float(LPCNetEncState *st, const float *pcm, float *features, int n, int arch) {
  float x[OVERLAP_SIZE+PITCHDNN_MAX_FRAMES*FRAME_SIZE];
  float if_features[PITCHDNN_MAX_FRAMES][PITCH_IF_FEATURES];
  float lpc[PITCHDNN_MAX_FRAMES][LPC_ORDER];
#ifdef PITCHDNN_FRAMES
  float xcorr_features[PITCHDNN_MAX_FRAMES][PITCH_MAX_PERIOD - PITCH_MIN_PERIOD];
  float exc[PITCH_MAX_PERIOD+PITCHDNN_MAX_FRAMES*FRAME_SIZE];
  float lp[PITCH_MAX_PERIOD+PITCHDNN_MAX_FRAMES*FRAME_SIZE];
  float xx[PITCHDNN_MAX_FRAMES];
  float pitch[PITCHDNN_MAX_FRAMES];
#endif
  int k;
  celt_assert(n > 0 && n <= PITCHDNN_MAX_FRAMES);
  OPUS_COPY(x, st->analysis_mem, OVERLAP_SIZE);
  preemphasis(&x[OVERLAP_SIZE], &st->mem_preemph, pcm, PREEMPHASIS, n*FRAME_SIZE);
  OPUS_COPY(st->analysis_mem, &x[n*FRAME_SIZE], OVERLAP_SIZE);
  for (k=0;k<n;k++) features_front(st, &x[k*FRAME_SIZE], if_features[k], features+k*NB_TOTAL_FEATURES);
  for (k=0;k+1<n;k+=2) lpc_from_two_cepstra(lpc[k], lpc[k+1], features+k*NB_TOTAL_FEATURES, features+(k+1)*NB_TOTAL_FEATURES);
  if (k < n) lpc_from_cepstrum(lpc[k], features+k*NB_TOTAL_FEATURES);
#ifdef PITCHDNN_FRAMES
  OPUS_COPY(exc, &st->exc_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
  OPUS_COPY(lp, &st->lp_buf[FRAME_SIZE], PITCH_MAX_PERIOD);
  for (k=0;k<n;k++) {
    xx[k] = features_back1(st, &x[BACK_OFFSET+k*FRAME_SIZE], lpc[k], &exc[k*FRAME_SIZE], &lp[k*FRAME_SIZE], xcorr_features[k],
        features+k*NB_TOTAL_FEATURES, arch);
  }
  /* The next frame reads no more of the buffers than this. */
  OPUS_COPY(&st->exc_buf[FRAME_SIZE], &exc[n*FRAME_SIZE], PITCH_MAX_PERIOD);
  OPUS_COPY(&st->lp_buf[FRAME_SIZE], &lp[n*FRAME_SIZE], PITCH_MAX_PERIOD);
  compute_pitchdnn_frames(&st->pitchdnn, pitch, (const float (*)[PITCH_IF_FEATURES])if_features, (const float (*)[NB_XCORR_FEATURES])xcorr_features, n, arch);
  k = 0;
#ifdef ENC_NEON_SUMS
  for (;k+1<n;k+=2) {
    float xy[2], yy[2];
    const float *x0 = &lp[PITCH_MAX_PERIOD+k*FRAME_SIZE], *x1 = x0+FRAME_SIZE;
    energies_and_corrs(x0, x0-pitch_lag(pitch[k]), x1, x1-pitch_lag(pitch[k+1]), yy, xy);
    pitch_features(features+k*NB_TOTAL_FEATURES, pitch[k], xx[k], xy[0], yy[0]);
    pitch_features(features+(k+1)*NB_TOTAL_FEATURES, pitch[k+1], xx[k+1], xy[1], yy[1]);
  }
#endif
  for (;k<n;k++) features_back2(&lp[k*FRAME_SIZE], pitch[k], xx[k], features+k*NB_TOTAL_FEATURES, arch);
  st->dnn_pitch = pitch[n-1];
#else
  for (k=0;k<n;k++) features_back(st, &x[BACK_OFFSET+k*FRAME_SIZE], if_features[k], lpc[k], features+k*NB_TOTAL_FEATURES, arch);
#endif
  OPUS_COPY(st->if_features, if_features[n-1], PITCH_IF_FEATURES);
  OPUS_COPY(st->lpc, lpc[n-1], LPC_ORDER);
  OPUS_COPY(st->features, features+(n-1)*NB_TOTAL_FEATURES, NB_TOTAL_FEATURES);
}
#endif
#endif
