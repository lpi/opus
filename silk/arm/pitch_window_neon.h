/* Copyright (c) 2006-2011, Skype Limited. All rights reserved.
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

/* silk_apply_sine_window_FLP() for the slopes of 32 samples that the
 * pitch analysis has at 16 kHz, with the window from a table: what the C makes
 * with fused multiply-adds for an input of 1. There, two of four samples are
 * halved before the product; here that is in the table. The same, unless a
 * sample is below 2^-125 and not 0. The encoder makes the signal from 16-bit
 * integers and adds 1e-6 or -1e-6 to some, so there are no such samples.
 *
 * Included by silk/float/find_pitch_lags_FLP.c only.
 */
#ifndef SILK_PITCH_WINDOW_NEON_H
#define SILK_PITCH_WINDOW_NEON_H

#include <arm_neon.h>

/* Clang always fuses the C's multiply-adds, gcc only when it optimises */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define PITCH_WINDOW 32
static const silk_float pitch_window32[ 2 ][ PITCH_WINDOW ] = {
    {
        0.0475998893f, 0.0951997787f, 0.142368272f, 0.189536765f, 0.23584637f, 0.282155991f, 0.327187002f, 0.372218043f,
        0.415562361f, 0.45890668f, 0.500171483f, 0.541436255f, 0.580247521f, 0.619058788f, 0.655064821f, 0.691070795f,
        0.7239452f, 0.756819606f, 0.786264479f, 0.815709352f, 0.841457844f, 0.867206335f, 0.889025092f, 0.910843849f,
        0.928535104f, 0.946226358f, 0.959629774f, 0.97303319f, 0.982027292f, 0.991021395f, 0.995524704f, 1.00002801f,
    },
    {
        0.997734249f, 0.995468497f, 0.988691807f, 0.981915057f, 0.97068882f, 0.959462523f, 0.943888426f, 0.928314388f,
        0.908533692f, 0.888752937f, 0.864944816f, 0.841136694f, 0.813516974f, 0.785897195f, 0.754716158f, 0.72353512f,
        0.689075351f, 0.654615641f, 0.617189527f, 0.579763353f, 0.539710045f, 0.499656677f, 0.457339138f, 0.415021598f,
        0.370823383f, 0.326625168f, 0.280946851f, 0.235268533f, 0.188524097f, 0.141779661f, 0.0943927467f, 0.0470058396f,
    },
};

static OPUS_INLINE void pitch_window( silk_float out[], const silk_float in[], const opus_int win_type, const opus_int length )
{
    const silk_float *const w = pitch_window32[ win_type - 1 ];
    opus_int k;
    if( length != PITCH_WINDOW ) {
        silk_apply_sine_window_FLP( out, in, win_type, length );
        return;
    }
    for( k = 0; k < PITCH_WINDOW; k += 4 ) {
        vst1q_f32( &out[ k ], vmulq_f32( vld1q_f32( &in[ k ] ), vld1q_f32( &w[ k ] ) ) );
    }
}
#else
#define pitch_window silk_apply_sine_window_FLP
#endif

#endif
