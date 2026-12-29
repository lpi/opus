/* Copyright (c) 2018 Mozilla
                 2008-2011 Octasic Inc.
                 2012-2017 Jean-Marc Valin */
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
#include <math.h>
#include "opus_types.h"
#include "arch.h"
#include "nnet.h"
#ifdef ENABLE_DRED
#include "dred_rdovae_constants.h"
#else
#define DRED_MAX_RNN_NEURONS 0
#define DRED_MAX_CONV_INPUTS 0
#endif
#ifdef ENABLE_DEEP_PLC
#include "plc_data.h"
#include "fargan.h"
#else
#define PLC_MAX_RNN_UNITS 0
#define FARGAN_MAX_RNN_NEURONS 0
#endif
#include "os_support.h"
#include "vec.h"
#ifdef OPUS_ARM_DOTPROD_DISPATCH
#include "cpu_support.h"
#include "arm/vec_neon_dotprod.h"
/* an int8 layer, for which arm/linear_int8.h does in one pass what the functions below do in several */
#define IS_INT8(l) ((l)->float_weights == NULL && (l)->weights != NULL)
#endif

#ifdef ENABLE_OSCE
#include "osce.h"
#endif

#ifdef NO_OPTIMIZATIONS
#if defined(_MSC_VER)
#pragma message ("Compiling without any vectorization. This code will be very slow")
#else
#warning Compiling without any vectorization. This code will be very slow
#endif
#endif


#define SOFTMAX_HACK


void compute_generic_dense(const LinearLayer *layer, float *output, const float *input, int activation, int arch)
{
#ifdef OPUS_ARM_DOTPROD_DISPATCH
   if (IS_INT8(layer) && layer->diag == NULL && (activation == ACTIVATION_LINEAR || activation == ACTIVATION_SIGMOID || activation == ACTIVATION_TANH)) {
      celt_assert(input != output);
      opus_int8_layer(layer, output, input, activation == ACTIVATION_TANH ? INT8_TANH : activation == ACTIVATION_SIGMOID ? INT8_SIGMOID : INT8_LINEAR, NULL, arch);
      return;
   }
#endif
   compute_linear(layer, output, input, arch);
   compute_activation(output, output, layer->nb_outputs, activation, arch);
}

#ifdef ENABLE_OSCE
#ifdef ENABLE_OSCE_BWE
#define MAX_RNN_NEURONS_ALL IMAX(IMAX(IMAX(IMAX(FARGAN_MAX_RNN_NEURONS, PLC_MAX_RNN_UNITS), DRED_MAX_RNN_NEURONS), OSCE_MAX_RNN_NEURONS), OSCE_BWE_MAX_RNN_NEURONS)
#else
#define MAX_RNN_NEURONS_ALL IMAX(IMAX(IMAX(FARGAN_MAX_RNN_NEURONS, PLC_MAX_RNN_UNITS), DRED_MAX_RNN_NEURONS), OSCE_MAX_RNN_NEURONS)
#endif
#else
#define MAX_RNN_NEURONS_ALL IMAX(IMAX(FARGAN_MAX_RNN_NEURONS, PLC_MAX_RNN_UNITS), DRED_MAX_RNN_NEURONS)
#endif

#ifdef OPUS_FAST
/* compute_generic_gru() after its input layer, whose outputs are in zrh and get overwritten */
void compute_generic_gru_sum(const LinearLayer *recurrent_weights, float *state, float *zrh, int arch)
#else
void compute_generic_gru(const LinearLayer *input_weights, const LinearLayer *recurrent_weights, float *state, const float *in, int arch)
#endif
{
  int i;
  int N;
#ifndef OPUS_FAST
  float zrh[3*MAX_RNN_NEURONS_ALL];
#endif
  float recur[3*MAX_RNN_NEURONS_ALL];
  float *z;
  float *r;
  float *h;
  celt_assert(3*recurrent_weights->nb_inputs == recurrent_weights->nb_outputs);
#ifndef OPUS_FAST
  celt_assert(input_weights->nb_outputs == recurrent_weights->nb_outputs);
#endif
  N = recurrent_weights->nb_inputs;
  z = zrh;
  r = &zrh[N];
  h = &zrh[2*N];
  celt_assert(recurrent_weights->nb_outputs <= 3*MAX_RNN_NEURONS_ALL);
#ifndef OPUS_FAST
  celt_assert(in != state);
  compute_linear(input_weights, zrh, in, arch);
#endif
#ifdef OPUS_ARM_DOTPROD_DISPATCH
  if (IS_INT8(recurrent_weights) && (N&7) == 0) {
     opus_int8_layer(recurrent_weights, state, state, INT8_GRU, zrh, arch);
     return;
  }
#endif
  compute_linear(recurrent_weights, recur, state, arch);
  for (i=0;i<2*N;i++)
     zrh[i] += recur[i];
  compute_activation(zrh, zrh, 2*N, ACTIVATION_SIGMOID, arch);
  for (i=0;i<N;i++)
     h[i] += recur[2*N+i]*r[i];
  compute_activation(h, h, N, ACTIVATION_TANH, arch);
#ifdef OPUS_X86_COPY_AVX2 /* gcc makes a call of memcpy() from the second loop below */
  for (i=0;i<N;i++)
     state[i] = z[i]*state[i] + (1-z[i])*h[i];
#else
  for (i=0;i<N;i++)
     h[i] = z[i]*state[i] + (1-z[i])*h[i];
  for (i=0;i<N;i++)
     state[i] = h[i];
#endif
#ifdef OPUS_FAST
}

void compute_generic_gru(const LinearLayer *input_weights, const LinearLayer *recurrent_weights, float *state, const float *in, int arch)
{
  float zrh[3*MAX_RNN_NEURONS_ALL];
  celt_assert(input_weights->nb_outputs == recurrent_weights->nb_outputs);
  celt_assert(recurrent_weights->nb_outputs <= 3*MAX_RNN_NEURONS_ALL);
  celt_assert(in != state);
  compute_linear(input_weights, zrh, in, arch);
  compute_generic_gru_sum(recurrent_weights, state, zrh, arch);
#endif
}

void compute_glu(const LinearLayer *layer, float *output, const float *input, int arch)
{
   int i;
   float act2[MAX_INPUTS];
   celt_assert(layer->nb_inputs == layer->nb_outputs);
#ifdef OPUS_ARM_DOTPROD_DISPATCH
   if (IS_INT8(layer) && layer->diag == NULL) {
      opus_int8_layer(layer, output, input, INT8_GLU, (float*)input, arch);
      return;
   }
#endif
   compute_linear(layer, act2, input, arch);
   compute_activation(act2, act2, layer->nb_outputs, ACTIVATION_SIGMOID, arch);
   if (input == output) {
     /* Give a vectorization hint to the compiler for the in-place case. */
     for (i=0;i<layer->nb_outputs;i++) output[i] = output[i]*act2[i];
   } else {
     for (i=0;i<layer->nb_outputs;i++) output[i] = input[i]*act2[i];
   }
}

#define MAX_CONV_INPUTS_ALL IMAX(DRED_MAX_CONV_INPUTS, 1024)

void compute_generic_conv1d(const LinearLayer *layer, float *output, float *mem, const float *input, int input_size, int activation, int arch)
{
   float tmp[MAX_CONV_INPUTS_ALL];
   celt_assert(input != output);
   celt_assert(layer->nb_inputs <= MAX_CONV_INPUTS_ALL);
   if (layer->nb_inputs!=input_size) OPUS_COPY(tmp, mem, layer->nb_inputs-input_size);
   OPUS_COPY(&tmp[layer->nb_inputs-input_size], input, input_size);
#ifdef OPUS_FAST
   compute_generic_dense(layer, output, tmp, activation, arch);
#else
   compute_linear(layer, output, tmp, arch);
   compute_activation(output, output, layer->nb_outputs, activation, arch);
#endif
   if (layer->nb_inputs!=input_size) OPUS_COPY(mem, &tmp[input_size], layer->nb_inputs-input_size);
}

void compute_generic_conv1d_dilation(const LinearLayer *layer, float *output, float *mem, const float *input, int input_size, int dilation, int activation, int arch)
{
   float tmp[MAX_CONV_INPUTS_ALL];
   int ksize = layer->nb_inputs/input_size;
   int i;
   celt_assert(input != output);
   celt_assert(layer->nb_inputs <= MAX_CONV_INPUTS_ALL);
   if (dilation==1) OPUS_COPY(tmp, mem, layer->nb_inputs-input_size);
   else for (i=0;i<ksize-1;i++) OPUS_COPY(&tmp[i*input_size], &mem[i*input_size*dilation], input_size);
   OPUS_COPY(&tmp[layer->nb_inputs-input_size], input, input_size);
#ifdef OPUS_FAST
   compute_generic_dense(layer, output, tmp, activation, arch);
#else
   compute_linear(layer, output, tmp, arch);
   compute_activation(output, output, layer->nb_outputs, activation, arch);
#endif
   if (dilation==1) OPUS_COPY(mem, &tmp[input_size], layer->nb_inputs-input_size);
   else {
     OPUS_COPY(mem, &mem[input_size], input_size*dilation*(ksize-1)-input_size);
     OPUS_COPY(&mem[input_size*dilation*(ksize-1)-input_size], input, input_size);
   }
}
