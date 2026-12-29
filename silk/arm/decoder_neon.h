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

/* NEON for the SILK decoder's loops (decode_core.c, PLC.c, CNG.c, LPC_analysis_filter.c), with exactly the C's output.
   Only included under OPUS_ARM_NEON_EXACT; everything here is static. */
#ifndef SILK_DECODER_NEON_H
#define SILK_DECODER_NEON_H

#include <arm_neon.h>
#include "main.h"

/* silk_SMULWW: the low 32 bits of ( a * b ) >> 16 */
static OPUS_INLINE int32x4_t silk_SMULWW_neon( int32x4_t a, int32x2_t b )
{
    return vshrn_high_n_s64( vshrn_n_s64( vmull_lane_s32( vget_low_s32( a ), b, 0 ), 16 ), vmull_high_lane_s32( a, b, 0 ), 16 );
}

/* x[ i ] = silk_SMULWW( gain, x[ i ] ) = x[ i ] * ( gain >> 16 ) + ( x[ i ] * ( gain & 0xFFFF ) >> 16 ), modulo 2^32. The first part is zero
   when the gain factor is below one. */
static OPUS_INLINE void silk_scale_Q16_neon( opus_int32 *x, opus_int32 gain_Q16, opus_int n )
{
    opus_int i;
    const int32x4_t hi = vdupq_n_s32( silk_RSHIFT( gain_Q16, 16 ) ), lo = vdupq_n_s32( ( gain_Q16 & 0xFFFF ) << 15 );
    if( silk_RSHIFT( gain_Q16, 16 ) == 0 ) {
        for( i = 0; i < n - 7; i += 8 ) {
            const int32x4_t x0 = vld1q_s32( &x[ i ] ), x1 = vld1q_s32( &x[ i + 4 ] );
            vst1q_s32( &x[ i     ], vqdmulhq_s32( x0, lo ) );
            vst1q_s32( &x[ i + 4 ], vqdmulhq_s32( x1, lo ) );
        }
    } else {
        for( i = 0; i < n - 7; i += 8 ) {
            const int32x4_t x0 = vld1q_s32( &x[ i ] ), x1 = vld1q_s32( &x[ i + 4 ] );
            vst1q_s32( &x[ i     ], vmlaq_s32( vqdmulhq_s32( x0, lo ), x0, hi ) );
            vst1q_s32( &x[ i + 4 ], vmlaq_s32( vqdmulhq_s32( x1, lo ), x1, hi ) );
        }
    }
    if( i < n - 3 ) {
        const int32x4_t x0 = vld1q_s32( &x[ i ] );
        vst1q_s32( &x[ i ], vmlaq_s32( vqdmulhq_s32( x0, lo ), x0, hi ) );
        i += 4;
    }
    for( ; i < n; i++ ) {
        x[ i ] = silk_SMULWW( gain_Q16, x[ i ] );
    }
}

/* out[ i ] = silk_SMULWB( gain, in[ i ] ). vqdmulh( g, x << 15 ) is ( g * x ) >> 16 and cannot saturate: x << 15 >= -2^30 */
static OPUS_INLINE void silk_scale_s16_neon( opus_int32 *out, const opus_int16 *in, opus_int32 gain, opus_int n )
{
    opus_int i;
    int32x4_t g = vdupq_n_s32( gain );
    for( i = 0; i < n && n >= 8; i += 8 ) {
        int16x8_t x = vld1q_s16( &in[ i = silk_min( i, n - 8 ) ] ); /* the last eight: some of them again */
        vst1q_s32( &out[ i     ], vqdmulhq_s32( g, vshll_n_s16( vget_low_s16( x ), 15 ) ) );
        vst1q_s32( &out[ i + 4 ], vqdmulhq_s32( g, vshll_high_n_s16( x, 15 ) ) );
    }
    for( ; i < n; i++ ) {
        out[ i ] = silk_SMULWB( gain, in[ i ] );
    }
}

/* The excitation of a frame: pulses to Q14, pulled towards zero, plus the offset, with a random sign. The random generator
   r[ i ] = a * ( r[ i-1 ] + p[ i-1 ] ) + c is linear modulo 2^32 and a is odd, so it has an inverse b. In a block of eight,
   r[ i ] = a^(i+1) * ( r[ -1 ] + sum_{j<=i} b^j * p[ j-1 ] ) + c * ( 1 + a + .. + a^i ): a running sum instead of a chain of
   multiplications, and only the last r goes from block to block. The sign goes in with the shift to Q14, which is a multiplication:
   sign * ( p << 14 + x ) = p * ( sign << 14 ) + x * sign. */
static OPUS_INLINE void silk_decode_excitation_neon( opus_int32 *exc_Q14, const opus_int16 *pulses, opus_int32 seed, opus_int32 offset_Q10, opus_int n )
{
    const opus_uint32 a = RAND_MULTIPLIER, c = RAND_INCREMENT, b = 592883229; /* a * b = 1 modulo 2^32 */
    const opus_uint32 a2 = a * a, a3 = a2 * a, a4 = a2 * a2, b2 = b * b, b3 = b2 * b, b4 = b2 * b2;
    const opus_uint32 pw_[ 8 ] = { a, a2, a3, a4, a4 * a, a4 * a2, a4 * a3, a4 * a4 };
    const opus_uint32 ip_[ 8 ] = { 1, b, b2, b3, b4, b4 * b, b4 * b2, b4 * b3 };
    const opus_uint32 k0 = c, k1 = k0 * a + c, k2 = k1 * a + c, k3 = k2 * a + c, k4 = k3 * a + c, k5 = k4 * a + c, k6 = k5 * a + c, k7 = k6 * a + c;
    const opus_uint32 kc_[ 8 ] = { k0, k1, k2, k3, k4, k5, k6, k7 };
    const uint32x4_t  pw0 = vld1q_u32( pw_ ), pw1 = vld1q_u32( pw_ + 4 ), ip0 = vld1q_u32( ip_ ), ip1 = vld1q_u32( ip_ + 4 ), kc0 = vld1q_u32( kc_ ), kc1 = vld1q_u32( kc_ + 4 );
    const uint32x4_t  zero = vdupq_n_u32( 0 );
    const int16x8_t   off = vdupq_n_s16( (opus_int16)silk_LSHIFT( offset_Q10, 4 ) ), one = vdupq_n_s16( 1 ), mone = vdupq_n_s16( -1 );
    uint32x4_t s = vdupq_n_u32( (opus_uint32)seed );
    opus_int   i;

    celt_assert( n >= 8 && ( n & 7 ) == 0 );
    for( i = 0; i < n; i += 8 ) {
        const int16x8_t p = vld1q_s16( &pulses[ i ] ), q = i > 0 ? vld1q_s16( &pulses[ i - 1 ] ) : vextq_s16( vdupq_n_s16( 0 ), p, 7 );
        int16x8_t  x, sg;
        uint32x4_t u0, u1, r0, r1;
        u0 = vmulq_u32( vreinterpretq_u32_s32( vmovl_s16( vget_low_s16( q ) ) ), ip0 );
        u1 = vmulq_u32( vreinterpretq_u32_s32( vmovl_high_s16( q ) ), ip1 );
        u0 = vaddq_u32( u0, vextq_u32( zero, u0, 3 ) );
        u1 = vaddq_u32( u1, vextq_u32( zero, u1, 3 ) );
        u0 = vaddq_u32( u0, vextq_u32( zero, u0, 2 ) );
        u1 = vaddq_u32( u1, vextq_u32( zero, u1, 2 ) );
        u1 = vaddq_u32( u1, vdupq_laneq_u32( u0, 3 ) );
        /* no instruction: keeps gcc from adding s earlier. It goes from block to block and comes in with the last product. */
        __asm__( "" : "+w"( u0 ), "+w"( u1 ) );
        r0 = vmlaq_u32( kc0, vaddq_u32( s, u0 ), pw0 );
        r1 = vmlaq_u32( kc1, u1, pw1 );
        __asm__( "" : "+w"( r1 ) );
        r1 = vmlaq_u32( r1, s, pw1 );
        s  = vdupq_laneq_u32( r1, 3 );
        x  = vmlsq_n_s16( off, vmaxq_s16( vminq_s16( p, one ), mone ), QUANT_LEVEL_ADJUST_Q10 << 4 );
        sg = vorrq_s16( vshrq_n_s16( vuzp2q_s16( vreinterpretq_s16_u32( r0 ), vreinterpretq_s16_u32( r1 ) ), 15 ), one );
        vst1q_s32( &exc_Q14[ i     ], vmlal_s16( vmull_s16( vget_low_s16( p ), vget_low_s16( vshlq_n_s16( sg, 14 ) ) ), vget_low_s16( x ), vget_low_s16( sg ) ) );
        vst1q_s32( &exc_Q14[ i + 4 ], vmlal_high_s16( vmull_high_s16( p, vshlq_n_s16( sg, 14 ) ), x, sg ) );
    }
}

/* Long-term prediction of a subframe: res = exc + ( pred << 1 ), and res << 1 goes back into the history. Four samples at a
   time, which needs lag - LTP_ORDER / 2 >= 4; n is a multiple of 4. */
static OPUS_INLINE void silk_LTP_synthesis_neon( opus_int32 *res_Q14, opus_int32 *sLTP_Q15, const opus_int32 *exc_Q14, const opus_int16 *B_Q14, opus_int lag, opus_int n )
{
    const opus_int32 *p = sLTP_Q15 - lag + LTP_ORDER / 2;
    const int32x4_t  b = vshll_n_s16( vld1_s16( B_Q14 ), 15 ), two = vdupq_n_s32( 2 );
    const int32x4_t  b4 = vdupq_n_s32( silk_LSHIFT( (opus_int32)B_Q14[ 4 ], 15 ) );
    opus_int i;
    for( i = 0; i < n; i += 4 ) {
        int32x4_t x;
        x = vaddq_s32( two, vqdmulhq_laneq_s32( vld1q_s32( &p[ i ] ), b, 0 ) );
        x = vaddq_s32( x, vqdmulhq_laneq_s32( vld1q_s32( &p[ i - 1 ] ), b, 1 ) );
        x = vaddq_s32( x, vqdmulhq_laneq_s32( vld1q_s32( &p[ i - 2 ] ), b, 2 ) );
        x = vaddq_s32( x, vqdmulhq_laneq_s32( vld1q_s32( &p[ i - 3 ] ), b, 3 ) );
        x = vaddq_s32( x, vqdmulhq_s32( vld1q_s32( &p[ i - 4 ] ), b4 ) );
        x = vaddq_s32( vld1q_s32( &exc_Q14[ i ] ), vshlq_n_s32( x, 1 ) );
        vst1q_s32( &res_Q14[ i ], x );
        vst1q_s32( &sLTP_Q15[ i ], vshlq_n_s32( x, 1 ) );
    }
}

/* LPC synthesis: s[ i ] = res[ i ] + 16 * ( order / 2 + sum_k ( s[ i-1-k ] * A[ k ] >> 16 ) ), with s[ -16..-1 ] the history and n
   a multiple of 4; xq = s scaled by the gain and rounded to 16 bits.
   The C saturates twice per sample. Here nothing does; instead the range is checked afterwards: with SA = sum |A[ k ]| and M the
   largest |s| of history and output, every prediction is at most SA * M / 2^16 + 16 + 8 in size, so with SA * M <= 2^42 the shifted
   prediction is under 2^30 + 400, and with |res| <= 2^30 - 1024 no sum reaches 2^31. By induction over the samples nothing then
   saturated or wrapped, and the result is the C's. Returns 0 if the check fails: the caller runs the C loop (s[ < 0 ] is intact).
   Every term of the prediction rounds down by itself. For the 64-bit products that is a mask, since the sum of multiples of 2^16
   and one last product rounds down as that product would. The last product is the only thing that waits for s[ i-1 ]; the one with
   s[ i-2 ] is shifted and added to the residual instead, which is a shorter way than through the mask and the sum.
   Four samples at a time. What they take from their own block and the one before is scalar, because the way through the vector unit
   takes 13 cycles; what they take from the blocks before that (lag 5 and more) is three products of a 4x4 matrix and a block. The last
   two samples also take lag 5 and more of the block before as vectors: scalar, these products held up the ones that are waited for. */
static OPUS_INLINE opus_int silk_LPC_synthesis_neon( opus_int32 *s, const opus_int32 *res_Q14, const opus_int16 *A_Q12, opus_int order, opus_int32 Gain_Q10, opus_int16 *xq, opus_int n )
{
    const int16x8_t zero = vdupq_n_s16( 0 ), Al = vld1q_s16( A_Q12 );
    const int16x8_t Ah = order == MAX_LPC_ORDER ? vld1q_s16( &A_Q12[ 8 ] ) : vsetq_lane_s16( A_Q12[ 9 ], vsetq_lane_s16( A_Q12[ 8 ], zero, 0 ), 1 );
    const opus_int64  a0 = A_Q12[ 0 ], a1 = A_Q12[ 1 ], a2 = A_Q12[ 2 ], a3 = A_Q12[ 3 ], a4 = A_Q12[ 4 ];
    const opus_uint32 SA = vaddlvq_u16( vreinterpretq_u16_s16( vabsq_s16( Al ) ) ) + vaddlvq_u16( vreinterpretq_u16_s16( vabsq_s16( Ah ) ) );
    /* Ck = A[ 4+k .. 7+k ] */
#define SILK_COEF( x, y, k ) vshll_n_s16( vget_low_s16( vextq_s16( x, y, k ) ), 15 )
    const int32x4_t   C0 = SILK_COEF( Al, Ah, 4 ), C1 = SILK_COEF( Al, Ah, 5 ), C2 = SILK_COEF( Al, Ah, 6 ), C3 = SILK_COEF( Al, Ah, 7 );
    const int32x4_t   C4 = SILK_COEF( Ah, zero, 0 ), C5 = SILK_COEF( Ah, zero, 1 ), C6  = SILK_COEF( Ah, zero, 2 ), C7  = SILK_COEF( Ah, zero, 3 );
    const int32x4_t   C8 = SILK_COEF( Ah, zero, 4 ), C9 = SILK_COEF( Ah, zero, 5 ), C10 = SILK_COEF( Ah, zero, 6 ), C11 = SILK_COEF( Ah, zero, 7 );
#undef SILK_COEF
    /* the same for the last two samples of the next block, from the first two of this one: A[ 5 ], A[ 6 ] and A[ 4 ], A[ 5 ] */
    const int32x4_t   D0 = vcombine_s32( vdup_n_s32( 0 ), vget_low_s32( vshll_n_s16( vget_low_s16( vextq_s16( Al, Ah, 5 ) ), 15 ) ) );
    const int32x4_t   D1 = vcombine_s32( vdup_n_s32( 0 ), vget_low_s32( vshll_n_s16( vget_low_s16( vextq_s16( Al, Ah, 4 ) ), 15 ) ) );
    const int32x4_t   bias = vdupq_n_s32( order >> 1 );
    const int32x2_t   g = vdup_n_s32( Gain_Q10 );
    int32x4_t   S0, S1, S2, S3, P0, P1, mx, rx;
    opus_int32  w0, w1, w2, w3;
    opus_uint32 M, R;
    opus_uint64 p01;
    opus_int    i;

    celt_assert( order == 10 || order == MAX_LPC_ORDER );
    celt_assert( n >= 4 && ( n & 3 ) == 0 );
    /* what a block adds to the block two, three and four blocks later; the rounding constant enters with the last */
#define SILK_FAR2( x ) vaddq_s32( vaddq_s32( vqdmulhq_laneq_s32( C3, x, 0 ), vqdmulhq_laneq_s32( C2, x, 1 ) ), \
                                  vaddq_s32( vqdmulhq_laneq_s32( C1, x, 2 ), vqdmulhq_laneq_s32( C0, x, 3 ) ) )
#define SILK_FAR3( x ) vaddq_s32( vaddq_s32( vqdmulhq_laneq_s32( C7, x, 0 ), vqdmulhq_laneq_s32( C6, x, 1 ) ), \
                                  vaddq_s32( vqdmulhq_laneq_s32( C5, x, 2 ), vqdmulhq_laneq_s32( C4, x, 3 ) ) )
#define SILK_FAR4( x ) vaddq_s32( vaddq_s32( vaddq_s32( vqdmulhq_laneq_s32( C11, x, 0 ), bias ), vqdmulhq_laneq_s32( C10, x, 1 ) ), \
                                  vaddq_s32( vqdmulhq_laneq_s32( C9, x, 2 ), vqdmulhq_laneq_s32( C8, x, 3 ) ) )
    S0 = vld1q_s32( s - 16 ); S3 = vld1q_s32( s - 12 ); S2 = vld1q_s32( s - 8 ); S1 = vld1q_s32( s - 4 );
    P0 = vaddq_s32( vaddq_s32( SILK_FAR2( S2 ), SILK_FAR3( S3 ) ), SILK_FAR4( S0 ) ); /* for this block */
    P0 = vaddq_s32( P0, vaddq_s32( vqdmulhq_laneq_s32( D0, S1, 0 ), vqdmulhq_laneq_s32( D1, S1, 1 ) ) );
    P1 = vaddq_s32( vaddq_s32( SILK_FAR2( S1 ), SILK_FAR3( S2 ) ), SILK_FAR4( S3 ) ); /* for the next */
    p01 = vgetq_lane_u64( vreinterpretq_u64_s32( P0 ), 0 );
    mx = vorrq_s32( vorrq_s32( vabsq_s32( S0 ), vabsq_s32( S3 ) ), vorrq_s32( vabsq_s32( S2 ), vabsq_s32( S1 ) ) );
    rx = vdupq_n_s32( 0 );
    w0 = s[ -4 ]; w1 = s[ -3 ]; w2 = s[ -2 ]; w3 = s[ -1 ];

    /* no instruction: keeps gcc from adding in another order, which would put more sums on the path from the last samples */
#define SILK_KEEP( x ) __asm__( "" : "+r"( x ) )
#define SILK_KEEPV( x ) __asm__( "" : "+w"( x ) )
#define SILK_HI( x, a ) ( (opus_uint64)( (opus_int64)( x ) * ( a ) ) & ~(opus_uint64)0xFFFF )
    /* sample j of the block; u: its products with lag 3 and more, p: its lane of P0 */
#define SILK_STEP( j, p, x1, x2, out ) do { \
        opus_uint32 r_ = (opus_uint32)res_Q14[ i + j ] + ( (opus_uint32)( (opus_uint64)( (opus_int64)( x2 ) * a1 ) >> 16 ) << 4 ); \
        SILK_KEEP( r_ ); \
        r_ += (opus_uint32)( p ) << 4; \
        SILK_KEEP( r_ ); \
        SILK_KEEP( u ); \
        u += (opus_uint64)( (opus_int64)( x1 ) * a0 ); \
        out = (opus_int32)( r_ + ( (opus_uint32)( u >> 16 ) << 4 ) ); \
    } while( 0 )
    for( i = 0; i < n; i += 4 ) {
        const opus_uint64 p23 = vgetq_lane_u64( vreinterpretq_u64_s32( P0 ), 1 );
        opus_int32  y0, y1, y2, y3;
        opus_uint64 u;
        int32x2_t   v01, v23;
        int32x4_t   v, N, P2 = vaddq_s32( SILK_FAR3( S1 ), SILK_FAR4( S2 ) );
        SILK_KEEPV( P2 );
        u = SILK_HI( w0, a3 ) + SILK_HI( w1, a2 );
        SILK_STEP( 0, p01, w3, w2, y0 );
        u = SILK_HI( w0, a4 ) + SILK_HI( w1, a3 ) + SILK_HI( w2, a2 );
        SILK_STEP( 1, p01 >> 32, y0, w3, y1 );
        v01 = vreinterpret_s32_u64( vcreate_u64( (opus_uint32)y0 | (opus_uint64)(opus_uint32)y1 << 32 ) );
        P2 = vaddq_s32( P2, vaddq_s32( vqdmulhq_lane_s32( C3, v01, 0 ), vqdmulhq_lane_s32( C2, v01, 1 ) ) );
        SILK_KEEPV( P2 );
        N = vaddq_s32( vqdmulhq_lane_s32( D0, v01, 0 ), vqdmulhq_lane_s32( D1, v01, 1 ) );
        SILK_KEEPV( N );
        u = SILK_HI( w2, a3 ) + SILK_HI( w3, a2 );
        SILK_STEP( 2, p23, y1, y0, y2 );
        u = SILK_HI( w2, a4 ) + SILK_HI( w3, a3 );
        SILK_KEEP( u );
        u += SILK_HI( y0, a2 );
        SILK_STEP( 3, p23 >> 32, y2, y1, y3 );
        v23 = vreinterpret_s32_u64( vcreate_u64( (opus_uint32)y2 | (opus_uint64)(opus_uint32)y3 << 32 ) );
        P2 = vaddq_s32( P2, vqdmulhq_lane_s32( C1, vdup_n_s32( y2 ), 0 ) );
        SILK_KEEPV( P2 );
        p01 = vgetq_lane_u64( vreinterpretq_u64_s32( P1 ), 0 ); /* without N: the next sample must not wait for y1 on this way */
        P0 = vaddq_s32( N, P1 );
        P1 = vaddq_s32( P2, vqdmulhq_lane_s32( C0, v23, 1 ) ); /* y3 last: the block after the next starts five samples after it */
        v  = vcombine_s32( v01, v23 );
        vst1q_s32( &s[ i ], v );
        mx = vorrq_s32( mx, vabsq_s32( v ) );
        rx = vorrq_s32( rx, vabsq_s32( vld1q_s32( &res_Q14[ i ] ) ) );
        /* the output of the block before: the core takes older work first, and nothing waits for this */
        if( i > 0 ) vst1_s16( &xq[ i - 4 ], vqrshrn_n_s32( silk_SMULWW_neon( S1, g ), 8 ) );
        S2 = S1; S1 = v;
        w0 = y0; w1 = y1; w2 = y2; w3 = y3;
    }
    vst1_s16( &xq[ n - 4 ], vqrshrn_n_s32( silk_SMULWW_neon( S1, g ), 8 ) );
#undef SILK_FAR2
#undef SILK_FAR3
#undef SILK_FAR4
#undef SILK_STEP
#undef SILK_HI
#undef SILK_KEEP
#undef SILK_KEEPV
    /* an OR of sizes is not below any of them: M and R are upper bounds */
    M = vmaxvq_u32( vreinterpretq_u32_s32( mx ) );
    R = vmaxvq_u32( vreinterpretq_u32_s32( rx ) );
    return (opus_uint64)SA * M <= (opus_uint64)1 << 42 && R <= ( 1 << 30 ) - 1024;
}

#endif
