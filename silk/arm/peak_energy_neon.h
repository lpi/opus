/* Copyright (c) 2010-2011 Xiph.Org Foundation, Skype Limited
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

/* the encoder's running peak of the frame energy,
 *     peak = max( 0.999 * peak, energy )
 * where the energy is a sum in float that adds its terms one after the other.
 * Most frames are far below the peak, and a sum in any order shows that.
 *
 * With n terms, all >= 0, a float sum in any order is off by less than n * 2^-24
 * of itself, 0.07% for the longest input (120 ms of 48 kHz stereo). So if this one is
 * more than 1% below the decayed peak, the C's is below it as well.
 *
 * Included by src/opus_encoder.c only.
 */
#ifndef SILK_PEAK_ENERGY_NEON_H
#define SILK_PEAK_ENERGY_NEON_H

#include <arm_neon.h>

/* 1 if the mean square of x[ 0 .. n - 1 ], as the C computes it, is surely below floor. Not if anything is NaN. */
static OPUS_INLINE int energy_surely_below( const float x[], const int n, const float floor )
{
    float32x4_t s0 = vdupq_n_f32( 0 ), s1 = s0, s2 = s0, s3 = s0;
    float sum;
    int i;
    for( i = 0; i < n - 15; i += 16 ) {
        const float32x4_t a = vld1q_f32( &x[ i ] ), b = vld1q_f32( &x[ i + 4 ] ), c = vld1q_f32( &x[ i + 8 ] ), d = vld1q_f32( &x[ i + 12 ] );
        s0 = vfmaq_f32( s0, a, a );
        s1 = vfmaq_f32( s1, b, b );
        s2 = vfmaq_f32( s2, c, c );
        s3 = vfmaq_f32( s3, d, d );
    }
    sum = vaddvq_f32( vaddq_f32( vaddq_f32( s0, s1 ), vaddq_f32( s2, s3 ) ) );
    for( ; i < n; i++ ) sum += x[ i ] * x[ i ];
    /* a floor this large also keeps the products of this line and the C's out of the denormals */
    return floor > 1e-30f && sum * 1.01f < floor * n;
}

#endif
