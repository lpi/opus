/* Copyright (c) 2018 David Rowe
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

/* the int8 layers (arm/linear_int8.h) in plain NEON and, only for a
 * CPU that has it (opus_select_arch() returned 1), on the int8 dot product. */
#ifndef VEC_NEON_DOTPROD_H
#define VEC_NEON_DOTPROD_H

#include "nnet.h"

/* what to do with the outputs of the layer: INT8_GLU multiplies aux by their
   sigmoid; INT8_GRU, for a recurrent layer, takes z, r and h of the input
   layer in aux and updates the state in place (out == in) */
#define INT8_LINEAR 0
#define INT8_SIGMOID 1
#define INT8_TANH 2
#define INT8_GLU 3
#define INT8_GRU 4

void opus_int8_layer_neon(const LinearLayer *l, float *out, const float *in, int mode, float *aux);
void opus_int8_layer_dotprod(const LinearLayer *l, float *out, const float *in, int mode, float *aux);

static OPUS_INLINE void opus_int8_layer(const LinearLayer *l, float *out, const float *in, int mode, float *aux, int arch)
{
   if (arch & OPUS_ARCHMASK) opus_int8_layer_dotprod(l, out, in, mode, aux);
   else opus_int8_layer_neon(l, out, in, mode, aux);
}

#endif
