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

/* the SILK decoder's loops in AVX2 (silk/decode_core.c, silk/LPC_analysis_filter.c), with exactly the C's output. The ideas
 * are those of silk/arm/decoder_neon.h.
 */
#ifndef SILK_DECODER_AVX2_H
#define SILK_DECODER_AVX2_H

#include <immintrin.h>
#include "main.h"

/* silk_SMULWW() with one factor in all lanes: the low 32 bits of ( a * b ) >> 16 */
static OPUS_INLINE __m256i silk_SMULWW_avx2( __m256i a, __m256i b )
{
    const __m256i e = _mm256_mul_epi32( a, b ), o = _mm256_mul_epi32( _mm256_srli_epi64( a, 32 ), b );
    return _mm256_blend_epi32( _mm256_srli_epi64( e, 16 ), _mm256_slli_epi64( o, 16 ), 0xAA );
}

/* x[ i ] = silk_SMULWW( gain, x[ i ] ) */
static OPUS_INLINE void silk_scale_Q16_avx2( opus_int32 *x, opus_int32 gain_Q16, opus_int n )
{
    opus_int i;
    const __m256i g = _mm256_set1_epi32( gain_Q16 );
    for( i = 0; i < n - 7; i += 8 ) {
        _mm256_storeu_si256( (__m256i *)&x[ i ], silk_SMULWW_avx2( _mm256_loadu_si256( (const __m256i *)&x[ i ] ), g ) );
    }
    for( ; i < n; i++ ) {
        x[ i ] = silk_SMULWW( gain_Q16, x[ i ] );
    }
}

/* out[ i ] = silk_SMULWB( gain, in[ i ] ) */
static OPUS_INLINE void silk_scale_s16_avx2( opus_int32 *out, const opus_int16 *in, opus_int32 gain, opus_int n )
{
    opus_int i;
    const __m256i g = _mm256_set1_epi32( gain );
    for( i = 0; i < n - 7; i += 8 ) {
        _mm256_storeu_si256( (__m256i *)&out[ i ], silk_SMULWW_avx2( _mm256_cvtepi16_epi32( _mm_loadu_si128( (const __m128i *)&in[ i ] ) ), g ) );
    }
    for( ; i < n; i++ ) {
        out[ i ] = silk_SMULWB( gain, in[ i ] );
    }
}

/* The excitation of a frame: pulses to Q14, pulled towards zero, plus the offset, with a random sign. The random generator
 * r[ i ] = a * ( r[ i-1 ] + p[ i-1 ] ) + c is linear modulo 2^32: with S = r + p before a block of eight,
 * r[ j ] = a^(j+1) * S + c * ( a^j + .. + 1 ) + sum_k<j a^(j-k) * p[ k ], and only S waits for the block before. */
static OPUS_INLINE void silk_decode_excitation_avx2( opus_int32 *exc_Q14, const opus_int16 *pulses, opus_int32 seed, opus_int32 offset_Q10, opus_int n )
{
    const opus_uint32 a = RAND_MULTIPLIER, a2 = a * a, a3 = a2 * a, a4 = a2 * a2, a8 = a4 * a4;
    const __m256i pw  = _mm256_setr_epi32( a, a2, a3, a4, a4 * a, a4 * a2, a4 * a3, a8 );
    const __m256i hi  = _mm256_setr_epi32( 0, 0, 0, 0, a, a2, a3, a4 );
    const __m256i m1  = _mm256_set1_epi32( a ), m2 = _mm256_set1_epi32( a2 );
    const __m256i off = _mm256_set1_epi32( silk_LSHIFT( offset_Q10, 4 ) ), adj = _mm256_set1_epi32( QUANT_LEVEL_ADJUST_Q10 << 4 );
    opus_uint32 S = (opus_uint32)seed, c_[ 8 ], c = 0;
    __m256i     cs;
    opus_int    i;

    celt_assert( ( n & 7 ) == 0 );
    for( i = 0; i < 8; i++ ) {
        c_[ i ] = c = c * a + RAND_INCREMENT;
    }
    cs = _mm256_loadu_si256( (const __m256i *)c_ );
    for( i = 0; i < n; i += 8 ) {
        const __m256i p = _mm256_cvtepi16_epi32( _mm_loadu_si128( (const __m128i *)&pulses[ i ] ) );
        __m256i e, r, y, s;
        y = _mm256_mullo_epi32( _mm256_slli_si256( p, 4 ), m1 );
        y = _mm256_add_epi32( y, _mm256_mullo_epi32( _mm256_slli_si256( y, 4 ), m1 ) );
        y = _mm256_add_epi32( y, _mm256_mullo_epi32( _mm256_slli_si256( y, 8 ), m2 ) );
        y = _mm256_add_epi32( y, _mm256_mullo_epi32( _mm256_permutevar8x32_epi32( _mm256_add_epi32( y, p ), _mm256_set1_epi32( 3 ) ), hi ) );
        y = _mm256_add_epi32( y, cs );
        r = _mm256_add_epi32( y, _mm256_mullo_epi32( _mm256_set1_epi32( (opus_int32)S ), pw ) );
        S = S * a8 + (opus_uint32)_mm256_extract_epi32( _mm256_add_epi32( y, p ), 7 );
        e = _mm256_add_epi32( off, _mm256_sub_epi32( _mm256_slli_epi32( p, 14 ), _mm256_sign_epi32( adj, p ) ) );
        s = _mm256_srai_epi32( r, 31 );
        _mm256_storeu_si256( (__m256i *)&exc_Q14[ i ], _mm256_sub_epi32( _mm256_xor_si256( e, s ), s ) );
    }
}

/* Long-term prediction of a subframe: res = exc + ( pred << 1 ), and res << 1 goes back into the history. Eight samples at a time,
 * which needs lag - LTP_ORDER / 2 >= 8; n is a multiple of 4. The odd samples of one tap are the even samples of the load after it.
 * Every product rounds down by itself, here by clearing its low half before the sum. */
static OPUS_INLINE void silk_LTP_synthesis_avx2( opus_int32 *res_Q14, opus_int32 *sLTP_Q15, const opus_int32 *exc_Q14, const opus_int16 *B_Q14, opus_int lag, opus_int n )
{
    const opus_int32 *p = sLTP_Q15 - lag + LTP_ORDER / 2;
    const __m256i b0 = _mm256_set1_epi32( B_Q14[ 0 ] ), b1 = _mm256_set1_epi32( B_Q14[ 1 ] ), b2 = _mm256_set1_epi32( B_Q14[ 2 ] );
    const __m256i b3 = _mm256_set1_epi32( B_Q14[ 3 ] ), b4 = _mm256_set1_epi32( B_Q14[ 4 ] );
    const __m256i m = _mm256_set1_epi64x( ~(opus_int64)0xFFFF ), two = _mm256_set1_epi64x( 2 << 16 );
    opus_int i;
    for( i = 0; i < n; i += 8 ) {
        const opus_int half = n - i < 8;    /* four are left */
#define LTP_X( k ) ( half ? _mm256_castsi128_si256( _mm_loadu_si128( (const __m128i *)&p[ i + ( k ) ] ) ) : _mm256_loadu_si256( (const __m256i *)&p[ i + ( k ) ] ) )
#define LTP_P( x, b ) _mm256_and_si256( _mm256_mul_epi32( x, b ), m )
        const __m256i x0 = LTP_X( 1 ), x1 = LTP_X( 0 ), x2 = LTP_X( -1 ), x3 = LTP_X( -2 ), x4 = LTP_X( -3 ), x5 = LTP_X( -4 );
        __m256i o = _mm256_add_epi64( two, LTP_P( x0, b0 ) ), e = _mm256_add_epi64( two, LTP_P( x1, b0 ) ), x;
        o = _mm256_add_epi64( o, LTP_P( x1, b1 ) ); e = _mm256_add_epi64( e, LTP_P( x2, b1 ) );
        o = _mm256_add_epi64( o, LTP_P( x2, b2 ) ); e = _mm256_add_epi64( e, LTP_P( x3, b2 ) );
        o = _mm256_add_epi64( o, LTP_P( x3, b3 ) ); e = _mm256_add_epi64( e, LTP_P( x4, b3 ) );
        o = _mm256_add_epi64( o, LTP_P( x4, b4 ) ); e = _mm256_add_epi64( e, LTP_P( x5, b4 ) );
#undef LTP_X
#undef LTP_P
        x = _mm256_slli_epi32( _mm256_blend_epi32( _mm256_srli_epi64( e, 16 ), _mm256_slli_epi64( o, 16 ), 0xAA ), 1 );
        if( half ) {
            const __m128i r = _mm_add_epi32( _mm256_castsi256_si128( x ), _mm_loadu_si128( (const __m128i *)&exc_Q14[ i ] ) );
            _mm_storeu_si128( (__m128i *)&res_Q14[ i ], r );
            _mm_storeu_si128( (__m128i *)&sLTP_Q15[ i ], _mm_slli_epi32( r, 1 ) );
        } else {
            x = _mm256_add_epi32( x, _mm256_loadu_si256( (const __m256i *)&exc_Q14[ i ] ) );
            _mm256_storeu_si256( (__m256i *)&res_Q14[ i ], x );
            _mm256_storeu_si256( (__m256i *)&sLTP_Q15[ i ], _mm256_slli_epi32( x, 1 ) );
        }
    }
}

/* LPC synthesis: s[ i ] = res[ i ] + 16 * ( order / 2 + sum_k ( s[ i-1-k ] * A[ k ] >> 16 ) ), with s[ -16..-1 ] the history and n
 * a multiple of 4; xq = s scaled by the gain and rounded to 16 bits.
 *
 * The C saturates twice per sample. Here nothing does; instead the range is checked afterwards: with SA = sum |A[ k ]| and M the
 * largest |s| of history and output, every prediction is at most SA * M / 2^16 + 16 + 8 in size, so with SA * M <= 2^42 the shifted
 * prediction is under 2^30 + 400, and with |res| <= 2^30 - 1024 no sum reaches 2^31. By induction over the samples nothing then
 * saturated or wrapped, and the result is the C's. Returns 0 if the check fails: the caller runs the C loop (s[ < 0 ] is intact).
 *
 * Every term of the prediction rounds down by itself. For the 64-bit products that is a mask, since the sum of multiples of 2^16 and
 * one last product rounds down as that product would. The last product is the only thing that waits for s[ i-1 ]. To make that wait
 * short, split s = 16 * t + l with l the low four bits, which are those of res: with all sums 20 bits up, t[ i ] is the sum's top 28
 * bits, and the next product is t[ i ] * ( A[ 0 ] << 24 ) plus l[ i ] * A[ 0 ], known beforehand. One multiply, one addition, one shift.
 *
 * Lags 2 to 4 are scalar too, and lag 5 of every fourth sample, whose own input would come too late for the vectors. The other lags
 * are added in vectors of four 64-bit lanes to the samples they reach (g4: 4 to 7 after the first of the block, and so on). */
static OPUS_INLINE opus_int silk_LPC_synthesis_avx2( opus_int32 *s, const opus_int32 *res_Q14, const opus_int16 *A_Q12, opus_int order, opus_int32 Gain_Q10, opus_int16 *xq, opus_int n )
{
    opus_int64  c[ 20 ], q[ 4 ], t, w0, w1, w2, w3, l_[ MAX_SUB_FRAME_LENGTH + 4 ], *l = &l_[ 4 ], e[ MAX_SUB_FRAME_LENGTH + 4 ];
    opus_uint64 k0, k1, k2, k3, k4;
    const opus_uint64 top = ~( ( (opus_uint64)1 << 36 ) - 1 );
    const __m256i m = _mm256_set1_epi64x( ~(opus_int64)0xFFFF ), bias = _mm256_set1_epi64x( (opus_int64)( order >> 1 ) << 16 );
    const __m256i g = _mm256_set1_epi32( Gain_Q10 ), one = _mm256_set1_epi32( 1 ), a0 = _mm256_set1_epi64x( A_Q12[ 0 ] );
    __m256i     g4, g8, g12, g16, b0, b1, b2, b3, mx;
    __m128i     rx = _mm_setzero_si128(), h;
    opus_uint32 SA = 0, M, R;
    opus_int    i;

    celt_assert( ( order == 10 || order == MAX_LPC_ORDER ) && ( n & 3 ) == 0 && n <= MAX_SUB_FRAME_LENGTH );
    /* c[ lag ], without the lags done in scalar */
    for( i = 0; i < 20; i++ ) c[ i ] = 0;
    for( i = 0; i < order; i++ ) {
        SA += (opus_uint32)silk_abs( (opus_int32)A_Q12[ i ] );
        if( i >= 4 ) c[ i + 1 ] = A_Q12[ i ];
    }
    k0 = (opus_uint64)(opus_int64)A_Q12[ 0 ] << 24;
    k1 = (opus_uint64)(opus_int64)A_Q12[ 1 ] << 20;
    k2 = (opus_uint64)(opus_int64)A_Q12[ 2 ] << 20;
    k3 = (opus_uint64)(opus_int64)A_Q12[ 3 ] << 20;
    k4 = (opus_uint64)(opus_int64)A_Q12[ 4 ] << 20;

    /* e: what the residual adds to each sum, with the low bits of the sample before times A[ 0 ] */
    l[ -1 ] = 0;    /* the history's last sample goes in whole, below */
    for( i = 0; i < n; i += 4 ) {
        const __m128i r = _mm_loadu_si128( (const __m128i *)&res_Q14[ i ] );
        rx = _mm_or_si128( rx, _mm_abs_epi32( r ) );
        _mm256_storeu_si256( (__m256i *)&l[ i ], _mm256_cvtepu32_epi64( _mm_and_si128( r, _mm_set1_epi32( 15 ) ) ) );
    }
    for( i = 0; i < n; i += 4 ) {
        const __m256i r = _mm256_cvtepu32_epi64( _mm_andnot_si128( _mm_set1_epi32( 15 ), _mm_loadu_si128( (const __m128i *)&res_Q14[ i ] ) ) );
        const __m256i p = _mm256_mul_epi32( _mm256_loadu_si256( (const __m256i *)&l[ i - 1 ] ), a0 );
        _mm256_storeu_si256( (__m256i *)&e[ i ], _mm256_add_epi64( _mm256_slli_epi64( r, 32 ), _mm256_slli_epi64( p, 20 ) ) );
    }
    t = s[ -1 ] >> 4;
    e[ 0 ] = (opus_int64)( (opus_uint64)e[ 0 ] + ( (opus_uint64)( ( s[ -1 ] & 15 ) * (opus_int64)A_Q12[ 0 ] ) << 20 ) );
    _mm256_storeu_si256( (__m256i *)&e[ n ], _mm256_setzero_si256() );

    /* a broadcast from memory needs no shuffle, and the store is there anyway */
#define SILK_BC( v, x ) __asm__( "vpbroadcastd %1, %0" : "=x"( v ) : "m"( x ) )
#define SILK_PUSH( acc, b, lag ) acc = _mm256_add_epi64( acc, _mm256_and_si256( _mm256_mul_epi32( b, _mm256_loadu_si256( (const __m256i *)&c[ lag ] ) ), m ) )
#define SILK_LOAD4( p ) SILK_BC( b0, ( p )[ 0 ] ); SILK_BC( b1, ( p )[ 1 ] ); SILK_BC( b2, ( p )[ 2 ] ); SILK_BC( b3, ( p )[ 3 ] )
#define SILK_PUSH4( acc, d ) SILK_PUSH( acc, b0, d ); SILK_PUSH( acc, b1, d - 1 ); SILK_PUSH( acc, b2, d - 2 ); SILK_PUSH( acc, b3, d - 3 )
    /* the history, where it reaches samples from 0 on */
    g4 = g8 = g12 = g16 = bias;
    SILK_LOAD4( s - 16 ); SILK_PUSH4( g4, 16 );
    SILK_LOAD4( s - 12 ); SILK_PUSH4( g4, 12 ); SILK_PUSH4( g8, 16 );
    SILK_LOAD4( s - 8 );  SILK_PUSH4( g4, 8 );  SILK_PUSH4( g8, 12 ); SILK_PUSH4( g12, 16 );
    SILK_LOAD4( s - 4 );  SILK_PUSH( g4, b0, 4 ); SILK_PUSH( g4, b1, 3 ); SILK_PUSH4( g8, 8 ); SILK_PUSH4( g12, 12 ); SILK_PUSH4( g16, 16 );
    _mm256_storeu_si256( (__m256i *)q, _mm256_add_epi64( _mm256_slli_epi64( g4, 20 ), _mm256_loadu_si256( (const __m256i *)e ) ) );
    g4 = g8; g8 = g12; g12 = g16; g16 = bias;
    w0 = s[ -4 ]; w1 = s[ -3 ]; w2 = s[ -2 ]; w3 = s[ -1 ];

    /* No instructions: these keep the compiler from adding the last product earlier, which would put the other sums on the path, and from
     * storing four samples at once, which would make the vectors wait for the last one */
#define SILK_KEEP( x ) __asm__( "" : "+r"( x ) )
#define SILK_HI( x, k ) ( ( (opus_uint64)( x ) * ( k ) ) & top )
#define SILK_STEP( j, x2, x3, x4, last, out ) do { \
        opus_uint64 u_ = (opus_uint64)q[ j ] + SILK_HI( x4, k3 ); \
        last; \
        u_ += SILK_HI( x3, k2 ); \
        SILK_KEEP( u_ ); \
        u_ += SILK_HI( x2, k1 ); \
        SILK_KEEP( u_ ); \
        u_ += (opus_uint64)t * k0; \
        t = (opus_int64)u_ >> 36; \
        out = t * 16 + l[ i + j ]; \
        s[ i + j ] = (opus_int32)out; \
        __asm__( "" : "+m"( s[ i + j ] ) ); \
    } while( 0 )
    for( i = 0; i < n; i += 4 ) {
        opus_int64 y0, y1, y2, y3;
        SILK_STEP( 0, w2, w1, w0, (void)0, y0 );
        SILK_STEP( 1, w3, w2, w1, (void)0, y1 );
        SILK_STEP( 2, y0, w3, w2, (void)0, y2 );
        SILK_STEP( 3, y1, y0, w3, u_ += SILK_HI( w2, k4 ), y3 );
        SILK_LOAD4( &s[ i ] );
        SILK_PUSH( g4, b0, 4 ); SILK_PUSH( g4, b1, 3 );
        _mm256_storeu_si256( (__m256i *)q, _mm256_add_epi64( _mm256_slli_epi64( g4, 20 ), _mm256_loadu_si256( (const __m256i *)&e[ i + 4 ] ) ) );
        SILK_PUSH4( g8, 8 ); SILK_PUSH4( g12, 12 ); SILK_PUSH4( g16, 16 );
        g4 = g8; g8 = g12; g12 = g16; g16 = bias;
        w0 = y0; w1 = y1; w2 = y2; w3 = y3;
    }
#undef SILK_BC
#undef SILK_PUSH
#undef SILK_LOAD4
#undef SILK_PUSH4
#undef SILK_KEEP
#undef SILK_HI
#undef SILK_STEP

    mx = _mm256_or_si256( _mm256_abs_epi32( _mm256_loadu_si256( (const __m256i *)( s - 16 ) ) ), _mm256_abs_epi32( _mm256_loadu_si256( (const __m256i *)( s - 8 ) ) ) );
#define SILK_OUT( v ) _mm256_srai_epi32( _mm256_add_epi32( _mm256_srai_epi32( silk_SMULWW_avx2( v, g ), 7 ), one ), 1 )
    for( i = 0; i < n - 7; i += 8 ) {
        const __m256i v = _mm256_loadu_si256( (const __m256i *)&s[ i ] ), o = SILK_OUT( v );
        mx = _mm256_or_si256( mx, _mm256_abs_epi32( v ) );
        _mm_storeu_si128( (__m128i *)&xq[ i ], _mm_packs_epi32( _mm256_castsi256_si128( o ), _mm256_extracti128_si256( o, 1 ) ) );
    }
    if( i < n ) {
        const __m256i v = _mm256_zextsi128_si256( _mm_loadu_si128( (const __m128i *)&s[ i ] ) );
        const __m128i o = _mm256_castsi256_si128( SILK_OUT( v ) );
        mx = _mm256_or_si256( mx, _mm256_abs_epi32( v ) );
        _mm_storel_epi64( (__m128i *)&xq[ i ], _mm_packs_epi32( o, o ) );
    }
#undef SILK_OUT
    /* an OR of sizes is not below any of them: M and R are upper bounds */
    h  = _mm_or_si128( _mm256_castsi256_si128( mx ), _mm256_extracti128_si256( mx, 1 ) );
    h  = _mm_or_si128( h, _mm_shuffle_epi32( h, 0x4E ) );
    M  = (opus_uint32)_mm_cvtsi128_si32( _mm_or_si128( h, _mm_shuffle_epi32( h, 0xB1 ) ) );
    rx = _mm_or_si128( rx, _mm_shuffle_epi32( rx, 0x4E ) );
    R  = (opus_uint32)_mm_cvtsi128_si32( _mm_or_si128( rx, _mm_shuffle_epi32( rx, 0xB1 ) ) );
    return (opus_uint64)SA * M <= (opus_uint64)1 << 42 && R <= ( 1 << 30 ) - 1024;
}

/* silk_CNG(): the filter as above on n samples of excitation, which stand where the output goes, and the sum of frame and scaled output.
 * Returns 0, and nothing has changed, if the C has to do it. */
static OPUS_INLINE opus_int silk_CNG_synthesis_avx2( opus_int32 *s, const opus_int16 *A_Q12, opus_int order, opus_int32 gain_Q10, opus_int16 *frame, opus_int n )
{
    opus_int32 res[ MAX_SUB_FRAME_LENGTH ];
    opus_int16 xq[ MAX_SUB_FRAME_LENGTH ];
    opus_int   i;
    silk_memcpy( res, s, n * sizeof( opus_int32 ) );
    if( !silk_LPC_synthesis_avx2( s, res, A_Q12, order, gain_Q10, xq, n ) ) {
        silk_memcpy( s, res, n * sizeof( opus_int32 ) );
        return 0;
    }
    for( i = 0; i < n - 7; i += 8 ) {
        _mm_storeu_si128( (__m128i *)&frame[ i ], _mm_adds_epi16( _mm_loadu_si128( (const __m128i *)&frame[ i ] ), _mm_loadu_si128( (const __m128i *)&xq[ i ] ) ) );
    }
    for( ; i < n; i++ ) frame[ i ] = (opus_int16)silk_ADD_SAT16( frame[ i ], xq[ i ] );
    return 1;
}

/* silk_CNG_exc() for a multiple of 8 samples: eight steps of the generator at once are one with other constants */
static OPUS_INLINE opus_int32 silk_CNG_exc_avx2( opus_int32 *exc, const opus_int32 *buf, opus_int n, opus_int32 seed, opus_int mask )
{
    opus_uint32 mul = 1, add = 0, first[ 8 ];
    __m256i     v;
    opus_int    i;
    for( i = 0; i < 8; i++ ) {
        add = add * RAND_MULTIPLIER + RAND_INCREMENT;
        mul *= RAND_MULTIPLIER;
        first[ i ] = (opus_uint32)seed * mul + add;
    }
    v = _mm256_loadu_si256( (const __m256i *)first );
    for( i = 0; i < n; i += 8 ) {
        const __m256i k = _mm256_and_si256( _mm256_srli_epi32( v, 24 ), _mm256_set1_epi32( mask ) );
        _mm256_storeu_si256( (__m256i *)&exc[ i ], _mm256_i32gather_epi32( (const int *)buf, k, 4 ) );
        seed = _mm256_extract_epi32( v, 7 );
        v = _mm256_add_epi32( _mm256_mullo_epi32( v, _mm256_set1_epi32( (opus_int32)mul ) ), _mm256_set1_epi32( (opus_int32)add ) );
    }
    return seed;
}

/* silk_LPC_analysis_filter() for ix = d .. len-1, sixteen samples at a time and the last sixteen once more where they overlap; needs
 * len - d >= 16. The sums wrap as in the C, the rounding shift cannot overflow, and the packing saturates as silk_SAT16() does. */
static OPUS_INLINE void silk_LPC_filter_kernel_avx2( opus_int16 *out, const opus_int16 *in, const opus_int16 *B, const opus_int len, const opus_int d )
{
    const __m256i one = _mm256_set1_epi32( 1 );
    __m256i  b[ SILK_MAX_ORDER_LPC / 2 ];
    opus_int ix, j;
    for( j = 0; j < d; j += 2 ) {
        b[ j >> 1 ] = _mm256_set1_epi32( (opus_int32)( (opus_uint16)B[ j ] | (opus_uint32)(opus_uint16)B[ j + 1 ] << 16 ) );
    }
    for( ix = d; ; ix = silk_min_int( ix + 16, len - 16 ) ) {
        const __m256i x = _mm256_loadu_si256( (const __m256i *)&in[ ix ] ), z = _mm256_setzero_si256();
        __m256i lo = _mm256_srai_epi32( _mm256_unpacklo_epi16( z, x ), 4 ), hi = _mm256_srai_epi32( _mm256_unpackhi_epi16( z, x ), 4 );
        for( j = 0; j < d; j += 2 ) {
            const __m256i u = _mm256_loadu_si256( (const __m256i *)&in[ ix - 1 - j ] ), v = _mm256_loadu_si256( (const __m256i *)&in[ ix - 2 - j ] );
            lo = _mm256_sub_epi32( lo, _mm256_madd_epi16( _mm256_unpacklo_epi16( u, v ), b[ j >> 1 ] ) );
            hi = _mm256_sub_epi32( hi, _mm256_madd_epi16( _mm256_unpackhi_epi16( u, v ), b[ j >> 1 ] ) );
        }
        lo = _mm256_srai_epi32( _mm256_add_epi32( _mm256_srai_epi32( lo, 11 ), one ), 1 );
        hi = _mm256_srai_epi32( _mm256_add_epi32( _mm256_srai_epi32( hi, 11 ), one ), 1 );
        _mm256_storeu_si256( (__m256i *)&out[ ix ], _mm256_packs_epi32( lo, hi ) );
        if( ix == len - 16 ) break;
    }
}

#endif
