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

/* silk_VQ_WMat_EC_c() with four codebook vectors at a time, one per
 * lane. Integer arithmetic, with the C's wrapping.
 *
 * Included by silk/VQ_WMat_EC.c only.
 */
#ifndef SILK_VQ_WMAT_EC_NEON_H
#define SILK_VQ_WMAT_EC_NEON_H

#include <arm_neon.h>

/* silk_lin2log() of each lane */
static OPUS_INLINE int32x4_t vq_lin2log( const int32x4_t in )
{
    const int32x4_t lz = vclzq_s32( in );
    /* the 7 bits right after the leading one */
    const int32x4_t f = vreinterpretq_s32_u32( vshrq_n_u32( vshlq_u32( vreinterpretq_u32_s32( in ), vaddq_s32( lz, vdupq_n_s32( 1 ) ) ), 25 ) );
    const int32x4_t par = vshrq_n_s32( vmulq_n_s32( vmulq_s32( f, vsubq_s32( vdupq_n_s32( 128 ), f ) ), 179 ), 16 );
    return vaddq_s32( vaddq_s32( f, par ), vshlq_n_s32( vsubq_s32( vdupq_n_s32( 31 ), lz ), 7 ) );
}

/* L is a multiple of 4, up to 32 */
static OPUS_INLINE void vq_wmat_ec_neon(
    opus_int8                   *ind,                           /* O    index of best codebook vector               */
    opus_int32                  *res_nrg_Q15,                   /* O    best residual energy                        */
    opus_int32                  *rate_dist_Q8,                  /* O    best total bitrate                          */
    opus_int                    *gain_Q7,                       /* O    sum of absolute LTP coefficients            */
    const opus_int32            *XX,                            /* I    correlation matrix                          */
    const opus_int32            *xX_Q17,                        /* I    correlation vector                          */
    const opus_int8             *cb_Q7,                         /* I    codebook                                    */
    const opus_uint8            *cb_gain_Q7,                    /* I    codebook effective gain                     */
    const opus_uint8            *cl_Q5,                         /* I    code length for each codebook vector        */
    const opus_int              subfr_len,                      /* I    number of samples per subframe              */
    const opus_int32            max_gain_Q7,                    /* I    maximum sum of absolute LTP coefficients    */
    const opus_int              L                               /* I    number of vectors in codebook               */
)
{
    /* coefficient i of four rows of five, each into the top byte of its lane */
    static const uint8_t pick_[ 5 ][ 16 ] = {
        /* the second register starts at byte 4 of the rows, so byte b > 15 is at 16 + b - 4 */
        { 255, 255, 255, 0, 255, 255, 255, 5, 255, 255, 255, 10, 255, 255, 255, 15 },
        { 255, 255, 255, 1, 255, 255, 255, 6, 255, 255, 255, 11, 255, 255, 255, 28 },
        { 255, 255, 255, 2, 255, 255, 255, 7, 255, 255, 255, 12, 255, 255, 255, 29 },
        { 255, 255, 255, 3, 255, 255, 255, 8, 255, 255, 255, 13, 255, 255, 255, 30 },
        { 255, 255, 255, 4, 255, 255, 255, 9, 255, 255, 255, 14, 255, 255, 255, 31 }
    };
    const int32x4_t neg = vreinterpretq_s32_u32( vshlq_n_u32( vreinterpretq_u32_s32( vnegq_s32( vld1q_s32( xX_Q17 ) ) ), 7 ) );
    const int32x4_t neg4 = vreinterpretq_s32_u32( vshlq_n_u32( vreinterpretq_u32_s32( vnegq_s32( vld1q_dup_s32( &xX_Q17[ 4 ] ) ) ), 8 ) );
    opus_int32 nrg[ 32 ], bits[ 32 ], best;
    int32x4_t vbest = vdupq_n_s32( silk_int32_MAX );
    opus_int i, k;

    for( k = 0; k < L; k += 4 ) {
        const uint8x16x2_t rows = { { vreinterpretq_u8_s8( vld1q_s8( &cb_Q7[ 5 * k ] ) ), vreinterpretq_u8_s8( vld1q_s8( &cb_Q7[ 5 * k + 4 ] ) ) } };
        int32x4_t h[ 5 ], c[ 5 ], s[ 5 ], sum1, pen, g, b;
        uint8x8_t t;
        for( i = 0; i < 5; i++ ) {
            /* Q15 for the high half doubling multiply: ( a * c ) >> 16 */
            h[ i ] = vshrq_n_s32( vreinterpretq_s32_u8( vqtbl2q_u8( rows, vld1q_u8( pick_[ i ] ) ) ), 9 );
            c[ i ] = vshrq_n_s32( h[ i ], 15 );
        }
        s[ 0 ] = vmlaq_n_s32( vdupq_laneq_s32( neg, 0 ), c[ 1 ], XX[ 1 ] );
        s[ 1 ] = vmlaq_n_s32( vdupq_laneq_s32( neg, 1 ), c[ 2 ], XX[ 7 ] );
        s[ 2 ] = vmlaq_n_s32( vdupq_laneq_s32( neg, 2 ), c[ 3 ], XX[ 13 ] );
        s[ 3 ] = vmlaq_n_s32( vdupq_laneq_s32( neg, 3 ), c[ 4 ], XX[ 19 ] );
        s[ 0 ] = vmlaq_n_s32( s[ 0 ], c[ 2 ], XX[ 2 ] );
        s[ 1 ] = vmlaq_n_s32( s[ 1 ], c[ 3 ], XX[ 8 ] );
        s[ 2 ] = vmlaq_n_s32( s[ 2 ], c[ 4 ], XX[ 14 ] );
        s[ 0 ] = vmlaq_n_s32( s[ 0 ], c[ 3 ], XX[ 3 ] );
        s[ 1 ] = vmlaq_n_s32( s[ 1 ], c[ 4 ], XX[ 9 ] );
        s[ 0 ] = vmlaq_n_s32( s[ 0 ], c[ 4 ], XX[ 4 ] );
        for( i = 0; i < 4; i++ ) s[ i ] = vmlaq_n_s32( vaddq_s32( s[ i ], s[ i ] ), c[ i ], XX[ 6 * i ] );
        s[ 4 ] = vmlaq_n_s32( neg4, c[ 4 ], XX[ 24 ] );
        for( i = 0; i < 5; i++ ) s[ i ] = vqdmulhq_s32( s[ i ], h[ i ] );
        sum1 = vaddq_s32( vaddq_s32( vaddq_s32( s[ 0 ], s[ 1 ] ), vaddq_s32( s[ 2 ], s[ 3 ] ) ), vaddq_s32( s[ 4 ], vdupq_n_s32( SILK_FIX_CONST( 1.001, 15 ) ) ) );

        /* Penalty for too large gain */
        t = vreinterpret_u8_u32( vld1_dup_u32( (const uint32_t *)(const void *)&cb_gain_Q7[ k ] ) );
        g = vreinterpretq_s32_u32( vmovl_u16( vget_low_u16( vmovl_u8( t ) ) ) );
        pen = vshlq_n_s32( vmaxq_s32( vsubq_s32( g, vdupq_n_s32( max_gain_Q7 ) ), vdupq_n_s32( 0 ) ), 11 );
        pen = vaddq_s32( sum1, pen );
        vst1q_s32( &nrg[ k ], pen );

        /* Rate; a negative energy never wins */
        t = vreinterpret_u8_u32( vld1_dup_u32( (const uint32_t *)(const void *)&cl_Q5[ k ] ) );
        b = vmulq_n_s32( vsubq_s32( vq_lin2log( pen ), vdupq_n_s32( 15 << 7 ) ), subfr_len );
        b = vaddq_s32( b, vreinterpretq_s32_u32( vshlq_n_u32( vmovl_u16( vget_low_u16( vmovl_u8( t ) ) ), 3 - 1 ) ) );
        b = vbslq_s32( vcltzq_s32( sum1 ), vdupq_n_s32( silk_int32_MAX ), b );
        vst1q_s32( &bits[ k ], b );
        vbest = vminq_s32( vbest, b );
    }

    /* The last of the best */
    best = vminvq_s32( vbest );
    *rate_dist_Q8 = best;
    *res_nrg_Q15 = silk_int32_MAX;
    *ind = 0;
    if( best < silk_int32_MAX ) {
        for( k = L - 1; bits[ k ] != best; k-- ) {}
        *res_nrg_Q15 = nrg[ k ];
        *ind = (opus_int8)k;
        *gain_Q7 = cb_gain_Q7[ k ];
    }
}

#endif
