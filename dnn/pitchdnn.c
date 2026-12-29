#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <math.h>
#include "pitchdnn.h"
#include "os_support.h"
#include "nnet.h"
#ifdef OPUS_FAST
#include "arch.h"
#include "lpcnet_private.h"
#include "celt/arm/enc_neon_exact.h"
#include "cpu_support.h"
#else
#include "lpcnet_private.h"
#endif
#ifdef OPUS_ARM_DOTPROD_DISPATCH
#include "arm/linear4.h"
#endif

#ifdef ENC_NEON
/* The index of the first of the largest of x[0 .. 179], 0 if none is above -1. As in the C loop, a NaN never wins. */
static int argmax180_neon(const float *x)
{
   float32x4_t m0 = vdupq_n_f32(-1.f), m1 = m0, m2 = m0, m;
   int i;
   for (i=0;i<180;i+=12)
   {
      m0 = vmaxnmq_f32(m0, vld1q_f32(x+i));
      m1 = vmaxnmq_f32(m1, vld1q_f32(x+i+4));
      m2 = vmaxnmq_f32(m2, vld1q_f32(x+i+8));
   }
   m = vdupq_n_f32(vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m0, m1), m2)));
   if (vgetq_lane_f32(m, 0) == -1.f) return 0;
   for (i=0;;i+=4)
   {
      const uint64_t eq = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(vceqq_f32(vld1q_f32(x+i), m))), 0);
      if (eq) return i + (__builtin_ctzll(eq)>>4);
   }
}
#elif defined(OPUS_X86_COPY_AVX2)
#include "x86/dred_encoder_avx2.h"
#endif


float compute_pitchdnn(
    PitchDNNState *st,
    const float *if_features,
    const float *xcorr_features,
    int arch
    )
{
  float if1_out[DENSE_IF_UPSAMPLER_1_OUT_SIZE];
  float downsampler_in[NB_XCORR_FEATURES + DENSE_IF_UPSAMPLER_2_OUT_SIZE];
  float downsampler_out[DENSE_DOWNSAMPLER_OUT_SIZE];
#ifdef OPUS_FAST
  float conv1_tmp1[(NB_XCORR_FEATURES + 2)*8];
  float conv1_tmp2[(NB_XCORR_FEATURES + 2)*8];
#else
  float conv1_tmp1[(NB_XCORR_FEATURES + 2)*8] = {0};
  float conv1_tmp2[(NB_XCORR_FEATURES + 2)*8] = {0};
#endif
  float output[DENSE_FINAL_UPSAMPLER_OUT_SIZE];
  int i;
  int pos=0;
#ifndef ENC_NEON
  float maxval=-1;
#endif
  float sum=0;
  float count=0;
  PitchDNN *model = &st->model;
  /* IF */
  compute_generic_dense(&model->dense_if_upsampler_1, if1_out, if_features, ACTIVATION_TANH, arch);
  compute_generic_dense(&model->dense_if_upsampler_2, &downsampler_in[NB_XCORR_FEATURES], if1_out, ACTIVATION_TANH, arch);
  /* xcorr*/
#ifdef OPUS_FAST
  /* The convolutions read one column on each side of their input, which is 0; the output of the first has 4 channels. */
  conv1_tmp1[0] = conv1_tmp1[NB_XCORR_FEATURES+1] = 0;
  for (i=0;i<4;i++) conv1_tmp2[i*(NB_XCORR_FEATURES+2)] = conv1_tmp2[i*(NB_XCORR_FEATURES+2) + NB_XCORR_FEATURES+1] = 0;
#endif
  OPUS_COPY(&conv1_tmp1[1], xcorr_features, NB_XCORR_FEATURES);
  compute_conv2d(&model->conv2d_1, &conv1_tmp2[1], st->xcorr_mem1, conv1_tmp1, NB_XCORR_FEATURES, NB_XCORR_FEATURES+2, ACTIVATION_TANH, arch);
  compute_conv2d(&model->conv2d_2, downsampler_in, st->xcorr_mem2, conv1_tmp2, NB_XCORR_FEATURES, NB_XCORR_FEATURES, ACTIVATION_TANH, arch);

  compute_generic_dense(&model->dense_downsampler, downsampler_out, downsampler_in, ACTIVATION_TANH, arch);
  compute_generic_gru(&model->gru_1_input, &model->gru_1_recurrent, st->gru_state, downsampler_out, arch);
  compute_generic_dense(&model->dense_final_upsampler, output, st->gru_state, ACTIVATION_LINEAR, arch);
#ifdef ENC_NEON
  pos = argmax180_neon(output);
#elif defined(OPUS_X86_COPY_AVX2)
  (void)maxval;
  pos = first_max_avx2(output, 180, maxval);
#else
  for (i=0;i<180;i++) {
    if (output[i] > maxval) {
      pos = i;
      maxval = output[i];
    }
  }
#endif
  for (i=IMAX(0, pos-2); i<=IMIN(179, pos+2); i++) {
    float p = exp(output[i]);
    sum += p*i;
    count += p;
  }
  /*printf("%d %f\n", pos, sum/count);*/
  return (1.f/60.f)*(sum/count) - 1.5;
  /*return 256.f/pow(2.f, (1.f/60.f)*i);*/
}

#ifdef OPUS_X86_COPY_AVX2
#ifdef OPUS_X86_COPY_AVX512
#include "x86/linear4_avx512.h"

/* The end of compute_pitchdnn() */
static float pitch_from_output(const float *output)
{
  const int pos = first_max_avx2(output, 180, -1);
  float sum = 0, count = 0;
  int i;
  for (i=IMAX(0, pos-2); i<=IMIN(179, pos+2); i++) {
    float p = exp(output[i]);
    sum += p*i;
    count += p;
  }
  return (1.f/60.f)*(sum/count) - 1.5;
}

/* compute_conv2d() of two frames, with tanh: the first is a row of the second's window where it is, so only what the next call needs is copied */
static void conv2d_two(const Conv2dLayer *conv, float *const out[2], float *mem, const float *const in[2], int hstride, int arch)
{
  const int row = conv->in_channels*(NB_XCORR_FEATURES + 2);
  const float *const rows[4] = {mem, mem + row, in[0], in[1]};
  int i, q;
  celt_assert(conv->ktime == 3 && conv->kheight == 3);
  for (q=0;q<2;q++) {
    conv2d_3x3_rows(out[q], conv->float_weights, conv->bias, conv->in_channels, conv->out_channels, rows + q, NB_XCORR_FEATURES, hstride);
    for (i=0;i<conv->out_channels;i++) compute_activation(&out[q][i*hstride], &out[q][i*hstride], NB_XCORR_FEATURES, ACTIVATION_TANH, arch);
  }
  OPUS_COPY(mem, in[0], row);
  OPUS_COPY(mem + row, in[1], row);
}
#endif

/* compute_pitchdnn() of two frames, the second after the first. The int8 layers do both with one pass over their weights. */
void compute_pitchdnn_two(PitchDNNState *st, float pitch[2], const float *const if_features[2], const float *const xcorr_features[2], int arch)
{
#ifdef OPUS_X86_COPY_AVX512
  const PitchDNN *model = &st->model;
  if (opus_x86_linear4_fits(&model->dense_if_upsampler_1) && opus_x86_linear4_fits(&model->dense_if_upsampler_2) && opus_x86_linear4_fits(&model->dense_downsampler)
      && opus_x86_linear4_fits(&model->gru_1_input) && opus_x86_linear4_fits(&model->dense_final_upsampler))
  {
    enum { IF_IN = 88, DOWN_IN = NB_XCORR_FEATURES + DENSE_IF_UPSAMPLER_2_OUT_SIZE, ROW = NB_XCORR_FEATURES + 2 };
    float if_in[2*IF_IN], up1[2*DENSE_IF_UPSAMPLER_1_OUT_SIZE], up2[2*DENSE_IF_UPSAMPLER_2_OUT_SIZE], down_in[2*DOWN_IN], down[2*DENSE_DOWNSAMPLER_OUT_SIZE];
    float tmp1[2][ROW], tmp2[2][ROW*4];
    float zrh[2*3*GRU_1_STATE_SIZE], state[2*GRU_1_STATE_SIZE], output[2*DENSE_FINAL_UPSAMPLER_OUT_SIZE];
    int i, q;
    celt_assert(model->dense_if_upsampler_1.nb_inputs == IF_IN && model->dense_downsampler.nb_inputs == DOWN_IN);
    for (q=0;q<2;q++) OPUS_COPY(if_in + q*IF_IN, if_features[q], IF_IN);
    opus_x86_linear_q(&model->dense_if_upsampler_1, up1, if_in, 2);
    compute_activation(up1, up1, 2*DENSE_IF_UPSAMPLER_1_OUT_SIZE, ACTIVATION_TANH, arch);
    opus_x86_linear_q(&model->dense_if_upsampler_2, up2, up1, 2);
    compute_activation(up2, up2, 2*DENSE_IF_UPSAMPLER_2_OUT_SIZE, ACTIVATION_TANH, arch);
    for (q=0;q<2;q++) {
      tmp1[q][0] = tmp1[q][ROW-1] = 0;
      for (i=0;i<4;i++) tmp2[q][i*ROW] = tmp2[q][i*ROW + ROW-1] = 0;
      OPUS_COPY(&tmp1[q][1], xcorr_features[q], NB_XCORR_FEATURES);
      OPUS_COPY(down_in + q*DOWN_IN + NB_XCORR_FEATURES, up2 + q*DENSE_IF_UPSAMPLER_2_OUT_SIZE, DENSE_IF_UPSAMPLER_2_OUT_SIZE);
    }
    {
      const float *const in1[2] = {tmp1[0], tmp1[1]}, *const in2[2] = {tmp2[0], tmp2[1]};
      float *const out1[2] = {&tmp2[0][1], &tmp2[1][1]}, *const out2[2] = {down_in, down_in + DOWN_IN};
      conv2d_two(&model->conv2d_1, out1, st->xcorr_mem1, in1, ROW, arch);
      conv2d_two(&model->conv2d_2, out2, st->xcorr_mem2, in2, NB_XCORR_FEATURES, arch);
    }
    opus_x86_linear_q(&model->dense_downsampler, down, down_in, 2);
    compute_activation(down, down, 2*DENSE_DOWNSAMPLER_OUT_SIZE, ACTIVATION_TANH, arch);
    opus_x86_linear_q(&model->gru_1_input, zrh, down, 2);
    for (q=0;q<2;q++) {
      opus_x86_gru_step(&model->gru_1_recurrent, st->gru_state, zrh + q*3*GRU_1_STATE_SIZE, arch);
      OPUS_COPY(state + q*GRU_1_STATE_SIZE, st->gru_state, GRU_1_STATE_SIZE);
    }
    opus_x86_linear_q(&model->dense_final_upsampler, output, state, 2);
    for (q=0;q<2;q++) pitch[q] = pitch_from_output(output + q*DENSE_FINAL_UPSAMPLER_OUT_SIZE);
    return;
  }
#endif
  pitch[0] = compute_pitchdnn(st, if_features[0], xcorr_features[0], arch);
  pitch[1] = compute_pitchdnn(st, if_features[1], xcorr_features[1], arch);
}
#elif defined(PITCHDNN_FRAMES)
/* The pitch from the network's output, as at the end of compute_pitchdnn() */
static float pitch_of(const float *output)
{
  int i;
  int pos=0;
#ifndef ENC_NEON
  float maxval=-1;
#endif
  float sum=0;
  float count=0;
#ifdef ENC_NEON
  pos = argmax180_neon(output);
#else
  for (i=0;i<180;i++) {
    if (output[i] > maxval) {
      pos = i;
      maxval = output[i];
    }
  }
#endif
  for (i=IMAX(0, pos-2); i<=IMIN(179, pos+2); i++) {
    float p = exp(output[i]);
    sum += p*i;
    count += p;
  }
  /*printf("%d %f\n", pos, sum/count);*/
  return (1.f/60.f)*(sum/count) - 1.5;
  /*return 256.f/pow(2.f, (1.f/60.f)*i);*/
}

#ifdef OPUS_ARM_DOTPROD_DISPATCH
#define LAYER(layer, out, os, in, is, act) \
  if (n == 4 && linear4_can(&model->layer, arch)) { \
    float all[4*DENSE_FINAL_UPSAMPLER_OUT_SIZE]; \
    linear4_linear(&model->layer, all, in, is, ACTIVATION_##act == ACTIVATION_TANH, arch); \
    for (k=0;k<4;k++) OPUS_COPY((out)+k*(os), &all[k*model->layer.nb_outputs], model->layer.nb_outputs); \
  } else for (k=0;k<n;k++) compute_generic_dense(&model->layer, (out)+k*(os), (in)+k*(is), ACTIVATION_##act, arch);
#else
#define LAYER(layer, out, os, in, is, act) for (k=0;k<n;k++) compute_generic_dense(&model->layer, (out)+k*(os), (in)+k*(is), ACTIVATION_##act, arch);
#endif
/* n frames that are all known, layer by layer: only the first of them reads a layer's weights from the L2 cache. The layers do not
   depend on each other in any other way, so the output is the same. */
void compute_pitchdnn_frames(PitchDNNState *st, float *pitch, const float (*if_features)[PITCH_IF_FEATURES], const float (*xcorr_features)[NB_XCORR_FEATURES], int n, int arch)
{
  float tmp[PITCHDNN_MAX_FRAMES][3*GRU_1_STATE_SIZE];
  float downsampler_in[PITCHDNN_MAX_FRAMES][NB_XCORR_FEATURES + DENSE_IF_UPSAMPLER_2_OUT_SIZE];
  float downsampler_out[PITCHDNN_MAX_FRAMES][DENSE_DOWNSAMPLER_OUT_SIZE];
  float conv_in[NB_XCORR_FEATURES + 2];
  float conv_tmp[PITCHDNN_MAX_FRAMES][(NB_XCORR_FEATURES + 2)*4];
  float state[PITCHDNN_MAX_FRAMES][GRU_1_STATE_SIZE];
  float output[PITCHDNN_MAX_FRAMES][DENSE_FINAL_UPSAMPLER_OUT_SIZE];
  int i, k;
  PitchDNN *model = &st->model;
  celt_assert(n <= PITCHDNN_MAX_FRAMES);
  /* IF */
  LAYER(dense_if_upsampler_1, tmp[0], 3*GRU_1_STATE_SIZE, if_features[0], PITCH_IF_FEATURES, TANH)
  LAYER(dense_if_upsampler_2, &downsampler_in[0][NB_XCORR_FEATURES], NB_XCORR_FEATURES + DENSE_IF_UPSAMPLER_2_OUT_SIZE, tmp[0], 3*GRU_1_STATE_SIZE, TANH)
  /* xcorr*/
  /* The convolutions read one column on each side of their input, which is 0; the output of the first has 4 channels. */
  conv_in[0] = conv_in[NB_XCORR_FEATURES+1] = 0;
  for (k=0;k<n;k++) {
    for (i=0;i<4;i++) conv_tmp[k][i*(NB_XCORR_FEATURES+2)] = conv_tmp[k][i*(NB_XCORR_FEATURES+2) + NB_XCORR_FEATURES+1] = 0;
    OPUS_COPY(&conv_in[1], xcorr_features[k], NB_XCORR_FEATURES);
    compute_conv2d(&model->conv2d_1, &conv_tmp[k][1], st->xcorr_mem1, conv_in, NB_XCORR_FEATURES, NB_XCORR_FEATURES+2, ACTIVATION_TANH, arch);
  }
  k = 0;
#ifdef CONV2D_PAIR
  for (;k<n-1;k+=2) if (!compute_conv2d_pair(&model->conv2d_2, downsampler_in[k], downsampler_in[k+1], st->xcorr_mem2, conv_tmp[k], conv_tmp[k+1], NB_XCORR_FEATURES, ACTIVATION_TANH)) break;
#endif
  for (;k<n;k++) compute_conv2d(&model->conv2d_2, downsampler_in[k], st->xcorr_mem2, conv_tmp[k], NB_XCORR_FEATURES, NB_XCORR_FEATURES, ACTIVATION_TANH, arch);

  LAYER(dense_downsampler, downsampler_out[0], DENSE_DOWNSAMPLER_OUT_SIZE, downsampler_in[0], NB_XCORR_FEATURES + DENSE_IF_UPSAMPLER_2_OUT_SIZE, TANH)
  LAYER(gru_1_input, tmp[0], 3*GRU_1_STATE_SIZE, downsampler_out[0], DENSE_DOWNSAMPLER_OUT_SIZE, LINEAR)
  for (k=0;k<n;k++) {
    compute_generic_gru_sum(&model->gru_1_recurrent, st->gru_state, tmp[k], arch);
    OPUS_COPY(state[k], st->gru_state, GRU_1_STATE_SIZE);
  }
  LAYER(dense_final_upsampler, output[0], DENSE_FINAL_UPSAMPLER_OUT_SIZE, state[0], GRU_1_STATE_SIZE, LINEAR)
  for (k=0;k<n;k++) pitch[k] = pitch_of(output[k]);
}
#endif

void pitchdnn_reset(PitchDNNState *st)
{
  OPUS_CLEAR((char*)&st->PITCHDNN_RESET_START,
          sizeof(PitchDNNState)-
          ((char*)&st->PITCHDNN_RESET_START - (char*)st));
}

void pitchdnn_init(PitchDNNState *st)
{
  int ret;
  OPUS_CLEAR(st, 1);
#ifndef USE_WEIGHTS_FILE
  ret = init_pitchdnn(&st->model, pitchdnn_arrays);
#else
  ret = 0;
#endif
  celt_assert(ret == 0);
}

int pitchdnn_load_model(PitchDNNState *st, const void *data, int len) {
  WeightArray *list;
  int ret;
  if (parse_weights(&list, data, len) < 0) return OPUS_BAD_ARG;
  ret = init_pitchdnn(&st->model, list);
  opus_free(list);
  if (ret == 0) return 0;
  else return -1;
}
