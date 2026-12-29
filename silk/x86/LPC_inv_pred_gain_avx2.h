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

/* silk_LPC_inverse_pred_gain() for order 10 and 16.
 *
 * Each step needs a single new coefficient from the step before, so that one is computed on its own in general registers, and the steps
 * do not wait for the vectors. low holds the coefficients from the start and high those from the end backwards; nothing passes through
 * memory. Where the C saturates or gives up because a coefficient leaves 32 bits, the whole call is left to the C.
 *
 * Included by silk/LPC_inv_pred_gain.c only.
 */
#ifndef SILK_LPC_INV_PRED_GAIN_AVX2_H
#define SILK_LPC_INV_PRED_GAIN_AVX2_H

#include <immintrin.h>

/* the first n lanes: &lpc_gain_lanes[ 8 - n ] */
static const opus_int32 lpc_gain_lanes[ 16 ] = { -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0 };

/* Returns 0 where the C has to do it */
static opus_int lpc_inverse_pred_gain_10_16( opus_int32 *gain_Q30, const opus_int16 *A_Q12, const opus_int order )
{
    const __m256i idx = _mm256_setr_epi32( 1, 2, 3, 4, 5, 6, 7, 7 ), half = _mm256_set1_epi64x( (opus_int64)1 << 31 ), top = _mm256_set1_epi32( silk_int32_MIN );
    const __m128i a0 = _mm_loadu_si128( (const __m128i *)A_Q12 ), a1 = _mm_loadu_si128( (const __m128i *)&A_Q12[ order - 9 ] );
    /* eight from the start, and eight from the last but one backwards */
    __m256i low  = _mm256_slli_epi32( _mm256_cvtepi16_epi32( a0 ), QA - 12 );
    __m256i high = _mm256_slli_epi32( _mm256_cvtepi16_epi32( _mm_shuffle_epi8( a1, _mm_setr_epi8( 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1 ) ) ), QA - 12 );
    __m256i bad = _mm256_setzero_si256( );
    opus_int32 a = silk_LSHIFT32( (opus_int32)A_Q12[ order - 1 ], QA - 12 ), invGain_Q30 = SILK_FIX_CONST( 1, 30 ), rc_Q31, rc_mult1_Q30;
    opus_int   k;

    *gain_Q30 = 0;
    for( k = order - 1; k > 0; k-- ) {
        const opus_int32 first = _mm_cvtsi128_si32( _mm256_castsi256_si128( low ) ), last = _mm_cvtsi128_si32( _mm256_castsi256_si128( high ) );
        opus_int32 rc_mult2, nrm, inv, err;
        opus_int   mult2Q, clz;
        __m256i    rc, m, add, valid, next, l, h;
        __m128i    q;

        if( ( a > A_LIMIT ) || ( a < -A_LIMIT ) ) goto done;
        rc_Q31 = -silk_LSHIFT( a, 31 - QA );
        rc_mult1_Q30 = silk_SUB32( SILK_FIX_CONST( 1, 30 ), silk_SMMUL( rc_Q31, rc_Q31 ) );
        invGain_Q30 = silk_LSHIFT( silk_SMMUL( invGain_Q30, rc_mult1_Q30 ), 2 );
        if( invGain_Q30 < SILK_FIX_CONST( 1.0f / MAX_PREDICTION_POWER_GAIN, 30 ) ) goto done;

        /* silk_INVERSE32_varQ( rc_mult1_Q30, mult2Q + 30 ): with this Q its last shift is always 0 */
        clz      = silk_CLZ32( rc_mult1_Q30 );
        mult2Q   = 32 - clz;
        nrm      = silk_LSHIFT( rc_mult1_Q30, clz - 1 );
        inv      = silk_DIV32_16( silk_int32_MAX >> 2, silk_RSHIFT( nrm, 16 ) );
        err      = silk_LSHIFT( ( (opus_int32)1 << 29 ) - (opus_int32)( ( (opus_int64)nrm * inv ) >> 16 ), 3 );
        rc_mult2 = silk_LSHIFT( inv, 16 ) + (opus_int32)( ( (opus_int64)err * inv ) >> 16 );

        /* The coefficient the next step begins with. If the difference leaves 32 bits, lane 0 of high is bad */
        a = (opus_int32)( ( ( (opus_int64)last - ( ( (opus_int64)first * rc_Q31 + ( (opus_int64)1 << 30 ) ) >> 31 ) ) * rc_mult2 + ( (opus_int64)1 << ( mult2Q - 1 ) ) ) >> mult2Q );

        /* ( d * rc_mult2 + rounding >> mult2Q ) + 2^31 is in [ 0, 2^32 ) where the result fits; the sum itself is never negative */
        rc    = _mm256_set1_epi32( rc_Q31 );
        m     = _mm256_set1_epi32( rc_mult2 );
        q     = _mm_cvtsi32_si128( mult2Q );
        add   = _mm256_set1_epi64x( ( (opus_int64)1 << ( mult2Q - 1 ) ) + ( (opus_int64)1 << ( mult2Q + 31 ) ) );
        valid = _mm256_loadu_si256( (const __m256i *)&lpc_gain_lanes[ 8 - ( ( k + 1 ) >> 1 ) ] );
        next  = _mm256_loadu_si256( (const __m256i *)&lpc_gain_lanes[ 8 - ( ( k - 1 ) >> 1 ) ] );
#define LPC_GAIN_STEP( r, x, y ) do { \
        __m256i e_ = _mm256_mul_epi32( y, rc ), o_ = _mm256_mul_epi32( _mm256_srli_epi64( y, 32 ), rc ), p_, d_; \
        e_ = _mm256_add_epi64( _mm256_add_epi64( e_, e_ ), half ); \
        o_ = _mm256_add_epi64( _mm256_add_epi64( o_, o_ ), half ); \
        p_ = _mm256_blend_epi32( _mm256_srli_epi64( e_, 32 ), o_, 0xAA ); \
        d_ = _mm256_sub_epi32( x, p_ ); \
        p_ = _mm256_and_si256( _mm256_xor_si256( x, p_ ), _mm256_xor_si256( x, d_ ) );   /* bit 31: the difference overflows */ \
        e_ = _mm256_srl_epi64( _mm256_add_epi64( _mm256_mul_epi32( d_, m ), add ), q ); \
        o_ = _mm256_srl_epi64( _mm256_add_epi64( _mm256_mul_epi32( _mm256_srli_epi64( d_, 32 ), m ), add ), q ); \
        r  = _mm256_xor_si256( _mm256_blend_epi32( e_, _mm256_slli_epi64( o_, 32 ), 0xAA ), top ); \
        e_ = _mm256_blend_epi32( _mm256_srli_epi64( e_, 32 ), o_, 0xAA );                /* not 0: the result does not fit */ \
        e_ = _mm256_or_si256( _mm256_srli_epi32( p_, 31 ), e_ ); \
        bad = _mm256_or_si256( bad, _mm256_and_si256( valid, e_ ) ); } while( 0 )
        LPC_GAIN_STEP( l, low, high );
        LPC_GAIN_STEP( h, high, low );
#undef LPC_GAIN_STEP
        high = _mm256_blendv_epi8( l, _mm256_permutevar8x32_epi32( h, idx ), next );
        low  = l;
    }
    if( ( a > A_LIMIT ) || ( a < -A_LIMIT ) ) goto done;
    rc_Q31 = -silk_LSHIFT( a, 31 - QA );
    rc_mult1_Q30 = silk_SUB32( SILK_FIX_CONST( 1, 30 ), silk_SMMUL( rc_Q31, rc_Q31 ) );
    invGain_Q30 = silk_LSHIFT( silk_SMMUL( invGain_Q30, rc_mult1_Q30 ), 2 );
    if( invGain_Q30 >= SILK_FIX_CONST( 1.0f / MAX_PREDICTION_POWER_GAIN, 30 ) ) *gain_Q30 = invGain_Q30;
done:
    return _mm256_testz_si256( bad, bad );
}

#endif
