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

/* the two first-order all-pass sections of silk_resampler_down2()
 * and silk_ana_filt_bank_1(), and two such filters in a row.
 *
 * With Y the difference of input and state, as in the C, the state is the
 * previous input plus ( Y * c ) >> 16, so
 *     Y[ k ] = in[ k ] - in[ k - 1 ] - ( ( Y[ k - 1 ] * c ) >> 16 )
 * which is one 64-bit multiply-subtract and a shift: 65535 more makes the
 * shift round the negated product the right way. |Y| stays below 2^28, as the
 * input has 16 bits and c is below 0.61. Everything else is done in vectors.
 */
#ifndef SILK_HALFBAND_NEON_H
#define SILK_HALFBAND_NEON_H

#include <arm_neon.h>

#define HALFBAND_BLOCK 32

/* The change of the even and the odd input in Q26, and Y */
typedef struct {
    opus_int64 d0[ HALFBAND_BLOCK ], d1[ HALFBAND_BLOCK ];
    opus_int32 y0[ HALFBAND_BLOCK ], y1[ HALFBAND_BLOCK ];
} halfband_block;

/* Before the recursion over m output samples, a multiple of 4: d0 and d1 from 1 on, y0[ 0 ] and y1[ 0 ] */
static OPUS_INLINE void halfband_open( halfband_block *b, const opus_int16 *in, const opus_int32 S[ 2 ], const opus_int m )
{
    const int64x2_t up = vdupq_n_s64( 65535 );
    int32x4_t e0 = vdupq_n_s32( 0 ), o0 = e0;
    opus_int k;
    for( k = 0; k < m; k += 4 ) {
        const int16x4x2_t v = vld2_s16( &in[ 2 * k ] );
        const int32x4_t e1 = vmovl_s16( v.val[ 0 ] ), o1 = vmovl_s16( v.val[ 1 ] );
        const int32x4_t e = vsubq_s32( e1, vextq_s32( e0, e1, 3 ) ), o = vsubq_s32( o1, vextq_s32( o0, o1, 3 ) );
        vst1q_s64( (int64_t *)&b->d0[ k ],     vaddq_s64( vshlq_n_s64( vmovl_s32( vget_low_s32( e ) ), 26 ), up ) );
        vst1q_s64( (int64_t *)&b->d0[ k + 2 ], vaddq_s64( vshlq_n_s64( vmovl_high_s32( e ), 26 ), up ) );
        vst1q_s64( (int64_t *)&b->d1[ k ],     vaddq_s64( vshlq_n_s64( vmovl_s32( vget_low_s32( o ) ), 26 ), up ) );
        vst1q_s64( (int64_t *)&b->d1[ k + 2 ], vaddq_s64( vshlq_n_s64( vmovl_high_s32( o ), 26 ), up ) );
        e0 = e1;
        o0 = o1;
    }
    b->y0[ 0 ] = silk_SUB32( silk_LSHIFT( (opus_int32)in[ 0 ], 10 ), S[ 0 ] );
    b->y1[ 0 ] = silk_SUB32( silk_LSHIFT( (opus_int32)in[ 1 ], 10 ), S[ 1 ] );
}

/* After it: the state and the output. No high band if outH is NULL; outL may be in. */
static OPUS_INLINE void halfband_close( const halfband_block *b, const opus_int16 *in, opus_int32 S[ 2 ],
    opus_int16 *outL, opus_int16 *outH, const opus_int32 c0, const opus_int32 c1, const opus_int m )
{
    opus_int k;
    S[ 0 ] = silk_ADD32( silk_LSHIFT( (opus_int32)in[ 2 * m - 2 ], 10 ), (opus_int32)( ( (opus_int64)b->y0[ m - 1 ] * c0 ) >> 16 ) );
    S[ 1 ] = silk_ADD32( silk_LSHIFT( (opus_int32)in[ 2 * m - 1 ], 10 ), (opus_int32)( ( (opus_int64)b->y1[ m - 1 ] * c1 ) >> 16 ) );
    /* the state, in - Y, plus ( Y * c ) >> 16 */
    for( k = 0; k < m; k += 4 ) {
        const int16x4x2_t v = vld2_s16( &in[ 2 * k ] );
        const int32x4_t e = vld1q_s32( &b->y0[ k ] ), o = vld1q_s32( &b->y1[ k ] );
        const int32x4_t out1 = vaddq_s32( vsubq_s32( vshll_n_s16( v.val[ 0 ], 10 ), e ), vqdmulhq_n_s32( e, c0 << 15 ) );
        const int32x4_t out2 = vaddq_s32( vsubq_s32( vshll_n_s16( v.val[ 1 ], 10 ), o ), vqdmulhq_n_s32( o, c1 << 15 ) );
        vst1_s16( &outL[ k ], vqrshrn_n_s32( vaddq_s32( out2, out1 ), 11 ) );
        if( outH ) vst1_s16( &outH[ k ], vqrshrn_n_s32( vsubq_s32( out2, out1 ), 11 ) );
    }
}

/* Y[ k ] of both sections of block b; e and o hold Y[ k - 1 ] */
#define HALFBAND_STEP( b, k, e, o ) do {                                             \
        e = (opus_int32)( ( (b).d0[ k ] - (opus_int64)e * c0 ) >> 16 );              \
        o = (opus_int32)( ( (b).d1[ k ] - (opus_int64)o * c1 ) >> 16 );              \
        (b).y0[ k ] = e;                                                             \
        (b).y1[ k ] = o;                                                             \
    } while( 0 )

/* n output samples, n a multiple of 4; coefficients in Q16 */
static OPUS_INLINE void halfband_neon( const opus_int16 *in, opus_int32 S[ 2 ], opus_int16 *outL, opus_int16 *outH,
    const opus_int32 c0, const opus_int32 c1, opus_int n )
{
    while( n > 0 ) {
        const opus_int m = silk_min_int( n, HALFBAND_BLOCK );
        halfband_block b;
        opus_int32 e, o;
        opus_int k;
        halfband_open( &b, in, S, m );
        e = b.y0[ 0 ];
        o = b.y1[ 0 ];
        for( k = 1; k < m; k++ ) HALFBAND_STEP( b, k, e, o );
        halfband_close( &b, in, S, outL, outH, c0, c1, m );
        in += 2 * m;
        outL += m;
        if( outH ) outH += m;
        n -= m;
    }
}

/* halfband_neon() with n outputs to mid[], then with n / 2 outputs from mid[]
 * to outL[], which may be mid[]; n a multiple of 8. The recursions leave the
 * core mostly waiting, so the second filter runs along, one block behind. */
static OPUS_INLINE void halfband_twice_neon( const opus_int16 *in, opus_int32 S[ 2 ], opus_int16 *mid, opus_int16 *midH,
    opus_int32 S2[ 2 ], opus_int16 *outL, opus_int16 *outH, const opus_int32 c0, const opus_int32 c1, const opus_int n )
{
    enum { M = HALFBAND_BLOCK };
    halfband_block b, b2;
    opus_int i, k;
    const opus_int first = silk_min_int( n, M );

    halfband_neon( in, S, mid, midH, c0, c1, first );
    for( i = M; i <= n - M; i += M ) {
        /* the block of the first filter from output i on, and of the second from input i - M on */
        const opus_int j = ( i - M ) >> 1;
        opus_int32 e, o, e2, o2;
        halfband_open( &b, &in[ 2 * i ], S, M );
        halfband_open( &b2, &mid[ i - M ], S2, M / 2 );
        e  = b.y0[ 0 ];  o  = b.y1[ 0 ];
        e2 = b2.y0[ 0 ]; o2 = b2.y1[ 0 ];
        for( k = 1; k < M / 2; k++ ) {
            HALFBAND_STEP( b, 2 * k - 1, e, o );
            HALFBAND_STEP( b2, k, e2, o2 );
            HALFBAND_STEP( b, 2 * k, e, o );
        }
        HALFBAND_STEP( b, M - 1, e, o );
        halfband_close( &b2, &mid[ i - M ], S2, &outL[ j ], outH ? &outH[ j ] : NULL, c0, c1, M / 2 );
        halfband_close( &b, &in[ 2 * i ], S, &mid[ i ], midH ? &midH[ i ] : NULL, c0, c1, M );
    }
    if( i < n ) halfband_neon( &in[ 2 * i ], S, &mid[ i ], midH ? &midH[ i ] : NULL, c0, c1, n - i );
    i = silk_max_int( i - M, 0 );
    halfband_neon( &mid[ i ], S2, &outL[ i >> 1 ], outH ? &outH[ i >> 1 ] : NULL, c0, c1, ( n - i ) >> 1 );
}

#undef HALFBAND_STEP

#endif
