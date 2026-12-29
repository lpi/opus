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

/* RES2INT16() of an array, eight samples at a time.
 *
 * Included by silk/enc_API.c only.
 */
#ifndef SILK_RES2INT16_NEON_H
#define SILK_RES2INT16_NEON_H

#include <arm_neon.h>

/* The conversion rounds to nearest, ties to even, as float2int(), and the
 * narrowing saturates. The maximum is there for a NaN: the C makes it -32768. */
static OPUS_INLINE int16x4_t res2int16_4( const float32x4_t x )
{
    return vqmovn_s32( vcvtnq_s32_f32( vmaxnmq_f32( vmulq_n_f32( x, CELT_SIG_SCALE ), vdupq_n_f32( -32768.0f ) ) ) );
}

/* out[ k ] = RES2INT16( in[ stride * k ] ), stride 1 or 2. Returns the first k not done. */
static OPUS_INLINE opus_int res2int16_neon( opus_int16 *out, const opus_res *in, const opus_int n, const opus_int stride )
{
    opus_int k = 0;
    if( stride == 1 ) {
        for( ; k < n - 7; k += 8 ) {
            vst1q_s16( &out[ k ], vcombine_s16( res2int16_4( vld1q_f32( &in[ k ] ) ), res2int16_4( vld1q_f32( &in[ k + 4 ] ) ) ) );
        }
    } else {
        /* reads one sample past the last one it needs */
        for( ; k < n - 8; k += 8 ) {
            vst1q_s16( &out[ k ], vcombine_s16( res2int16_4( vld2q_f32( &in[ 2 * k ] ).val[ 0 ] ), res2int16_4( vld2q_f32( &in[ 2 * k + 8 ] ).val[ 0 ] ) ) );
        }
    }
    return k;
}

#endif
