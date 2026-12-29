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

/* the two stages of silk_NLSF_encode() in AVX2. Integer arithmetic throughout, with the C's wrapping and the C's choices on
 * ties, so the same indices and RD value.
 *
 * The second stage runs the delayed-decision quantiser (silk/NLSF_del_dec_quant.c) on every survivor of the first. Its steps wait for
 * each other, and the C moves states with branches that mispredict on about every other coefficient. Here sixteen survivors run side by
 * side, one per lane, with a vector per state: then picking the 4 best of 8 candidates needs no branch and nothing across lanes. The
 * states' histories are not copied; the winner is traced back at the end.
 *
 * Included by silk/NLSF_encode.c only.
 */
#ifndef SILK_NLSF_ENCODE_AVX2_H
#define SILK_NLSF_ENCODE_AVX2_H

#include <immintrin.h>
#include <string.h>

#define NLSF_STATES  NLSF_QUANT_DEL_DEC_STATES
#define NLSF_AMP     NLSF_QUANT_MAX_AMPLITUDE
#define NLSF_AMP_EXT NLSF_QUANT_MAX_AMPLITUDE_EXT
#define NLSF_LANES   16

/* order (10 or 16) values and zeros after them; reads nothing past them */
static OPUS_INLINE __m256i nlsf_load16( const opus_int16 *p, const opus_int order )
{
    const __m128i lo = _mm_loadu_si128( (const __m128i *)p );
    const __m128i hi = order == 10 ? _mm_srli_si128( _mm_loadu_si128( (const __m128i *)( p + 2 ) ), 12 ) : _mm_loadu_si128( (const __m128i *)( p + 8 ) );
    return _mm256_inserti128_si256( _mm256_castsi128_si256( lo ), hi, 1 );
}
static OPUS_INLINE __m256i nlsf_load8( const opus_uint8 *p, const opus_int order )
{
    if( order == 10 ) {
        return _mm256_cvtepu8_epi16( _mm_unpacklo_epi64( _mm_loadl_epi64( (const __m128i *)p ), _mm_srli_epi64( _mm_loadl_epi64( (const __m128i *)( p + 2 ) ), 48 ) ) );
    }
    return _mm256_cvtepu8_epi16( _mm_loadu_si128( (const __m128i *)p ) );
}

/* silk_NLSF_VQ(): the prediction of an error is half the next weighted difference, not half an error, so nothing here is recursive */
static OPUS_INLINE void nlsf_vq( opus_int32 err_Q24[], const opus_int16 in_Q15[], const silk_NLSF_CB_struct *cb )
{
    const opus_int order = cb->order;
    const __m256i in = nlsf_load16( in_Q15, order );
    opus_int i;
    for( i = 0; i < cb->nVectors; i++ ) {
        /* past the order the weights are 0, and so is all the rest */
        const __m256i w = nlsf_load16( &cb->CB1_Wght_Q9[ i * order ], order );
        const __m256i d = _mm256_sub_epi16( in, _mm256_slli_epi16( nlsf_load8( &cb->CB1_NLSF_Q8[ i * order ], order ), 7 ) );
        const __m256i l = _mm256_mullo_epi16( d, w ), h = _mm256_mulhi_epi16( d, w );
        const __m256i a = _mm256_unpacklo_epi16( l, h ), b = _mm256_unpackhi_epi16( l, h );    /* 0-3 8-11, 4-7 12-15 */
        /* the element after each: 1-4 9-12, 5-8 13-15 and 0 */
        const __m256i a1 = _mm256_alignr_epi8( b, a, 4 );
        const __m256i b1 = _mm256_alignr_epi8( _mm256_permute2x128_si256( a, a, 0x81 ), b, 4 );
        const __m256i s = _mm256_add_epi32( _mm256_abs_epi32( _mm256_sub_epi32( a, _mm256_srai_epi32( a1, 1 ) ) ),
                                            _mm256_abs_epi32( _mm256_sub_epi32( b, _mm256_srai_epi32( b1, 1 ) ) ) );
        __m128i t = _mm_add_epi32( _mm256_castsi256_si128( s ), _mm256_extracti128_si256( s, 1 ) );
        t = _mm_add_epi32( t, _mm_shuffle_epi32( t, 0x4E ) );
        t = _mm_add_epi32( t, _mm_shuffle_epi32( t, 0xB1 ) );
        err_Q24[ i ] = _mm_cvtsi128_si32( t );
    }
}

/* rows l and l + 8, columns 0-7 in v[ 0 .. 7 ] and 8-15 in v[ 8 .. 15 ]: in place to one vector per column */
static OPUS_INLINE void nlsf_transpose( __m256i v[ 16 ] )
{
    __m256i a[ 8 ], b[ 8 ];
    opus_int h, i;
    for( i = 0; i < 8; i++ ) {
        const __m256i lo = v[ i ], hi = v[ i + 8 ];
        v[ i ]     = _mm256_permute2x128_si256( lo, hi, 0x20 );
        v[ i + 8 ] = _mm256_permute2x128_si256( lo, hi, 0x31 );
    }
    for( h = 0; h < 16; h += 8 ) {
        for( i = 0; i < 4; i++ ) {
            a[ 2 * i ]     = _mm256_unpacklo_epi16( v[ h + i ], v[ h + i + 4 ] );
            a[ 2 * i + 1 ] = _mm256_unpackhi_epi16( v[ h + i ], v[ h + i + 4 ] );
        }
        for( i = 0; i < 4; i++ ) {
            b[ 2 * i ]     = _mm256_unpacklo_epi16( a[ i ], a[ i + 4 ] );
            b[ 2 * i + 1 ] = _mm256_unpackhi_epi16( a[ i ], a[ i + 4 ] );
        }
        for( i = 0; i < 4; i++ ) {
            v[ h + 2 * i ]     = _mm256_unpacklo_epi16( b[ i ], b[ i + 4 ] );
            v[ h + 2 * i + 1 ] = _mm256_unpackhi_epi16( b[ i ], b[ i + 4 ] );
        }
    }
}

/* a * b >> 32 for the 32-bit lanes, and a * b >> 16 */
static OPUS_INLINE __m256i nlsf_mulhi32( const __m256i a, const __m256i b )
{
    return _mm256_blend_epi32( _mm256_srli_epi64( _mm256_mul_epi32( a, b ), 32 ),
                               _mm256_mul_epi32( _mm256_srli_epi64( a, 32 ), _mm256_srli_epi64( b, 32 ) ), 0xAA );
}
static OPUS_INLINE __m256i nlsf_mulw32( const __m256i a, const __m256i b )
{
    return _mm256_blend_epi32( _mm256_srli_epi64( _mm256_mul_epi32( a, b ), 16 ),
                               _mm256_slli_epi64( _mm256_mul_epi32( _mm256_srli_epi64( a, 32 ), _mm256_srli_epi64( b, 32 ) ), 16 ), 0xAA );
}

/* silk_DIV32_varQ( W_Q2, W_Q9 * W_Q9, 21 ) for eight values. The codebooks' weights are 1838 .. 5227, so b has 22 .. 25 bits, and W_Q2 is
 * positive and has 15 bits, so W_Q2 << headroom is a multiple of 2^16, a16 << 16. The final shift is a right shift of 15 .. 32 bits. */
static OPUS_INLINE __m256i nlsf_weight_Q5( const __m256i a16, const __m256i a_nrm, const __m256i a_headrm, const __m256i b )
{
    /* the exponent: a float has 24 bits, and b is too far from 2^25 to be rounded to it */
    const __m256i b_headrm = _mm256_sub_epi32( _mm256_set1_epi32( 127 + 30 ), _mm256_srli_epi32( _mm256_castps_si256( _mm256_cvtepi32_ps( b ) ), 23 ) );
    const __m256i b_nrm = _mm256_sllv_epi32( b, b_headrm );
    /* b_inv = ( 2^29 - 1 ) / d. The float quotient of 2^29 / d is never below the wanted integer and at most one above it.
     * d = 2^14 gives 2^15, which has no place in the 16 bits of the products: 32767 is the result then. */
    const __m256i d = _mm256_srli_epi32( b_nrm, 16 );
    __m256i b_inv = _mm256_cvttps_epi32( _mm256_div_ps( _mm256_set1_ps( 536870912.0f ), _mm256_cvtepi32_ps( d ) ) );
    __m256i result, rest;
    b_inv = _mm256_min_epi32( b_inv, _mm256_set1_epi32( 32767 ) );
    b_inv = _mm256_add_epi32( b_inv, _mm256_cmpgt_epi32( _mm256_madd_epi16( b_inv, d ), _mm256_set1_epi32( silk_int32_MAX >> 2 ) ) );
    result = _mm256_madd_epi16( a16, b_inv );
    rest = _mm256_sub_epi32( a_nrm, _mm256_slli_epi32( nlsf_mulhi32( b_nrm, result ), 3 ) );
    result = _mm256_add_epi32( result, nlsf_mulw32( rest, b_inv ) );
    /* >> ( 29 + a_headrm - b_headrm - 21 ) */
    return _mm256_srav_epi32( result, _mm256_add_epi32( _mm256_sub_epi32( a_headrm, b_headrm ), _mm256_set1_epi32( 8 ) ) );
}

/* What the search needs of a coefficient, one lane per survivor */
typedef struct {
    __m256i x_Q10, w_Q5;
    __m256i ec;                         /* 8 * rate table + 3 in both bytes */
    __m256i pred, pred_neg;             /* predictor << 8, and the mask of those that this makes negative */
} nlsf_coef;

typedef struct {
    __m256i RD[ NLSF_STATES ][ 2 ];     /* lanes 0-3 8-11, 4-7 12-15 */
    __m256i out[ NLSF_STATES ];
    /* out << 16 | index of the coefficient << 8 | state it came from */
    __m256i path[ MAX_LPC_ORDER ][ NLSF_STATES ][ 2 ];
    __m256i wrapped;
} nlsf_trellis;

/* Residuals, weights, predictors and rate tables of the survivors */
static OPUS_INLINE void nlsf_setup( nlsf_coef co[ MAX_LPC_ORDER ], const silk_NLSF_CB_struct *cb, const opus_int ind1[ NLSF_LANES ],
    const opus_int16 NLSF_Q15[], const opus_int16 W_Q2[] )
{
    const opus_int order = cb->order;
    const __m256i in = nlsf_load16( NLSF_Q15, order ), zero = _mm256_setzero_si256();
    opus_int16 a16[ MAX_LPC_ORDER ] = { 0 }, headrm[ MAX_LPC_ORDER ] = { 0 };
    /* the two predictor tables have order - 1 entries each; the last coefficient has nothing to predict it from */
    const __m128i predA = _mm_loadu_si128( (const __m128i *)cb->pred_Q8 );
    const __m128i predB = order == 10 ? _mm_srli_si128( _mm_loadu_si128( (const __m128i *)( cb->pred_Q8 + 2 ) ), 7 )
                                      : _mm_srli_si128( _mm_loadu_si128( (const __m128i *)( cb->pred_Q8 + 14 ) ), 1 );
    __m256i a, h, a16_[ 2 ], a_nrm[ 2 ], a_headrm[ 2 ], x[ 16 ], w[ 16 ], pe[ 16 ];
    opus_int i, l;

    for( i = 0; i < order; i++ ) {
        const opus_int s = silk_CLZ32( W_Q2[ i ] ) - 1;
        headrm[ i ] = (opus_int16)s;
        a16[ i ] = (opus_int16)( silk_LSHIFT( (opus_int32)W_Q2[ i ], s ) >> 16 );
    }
    a = _mm256_loadu_si256( (const __m256i *)a16 );
    h = _mm256_loadu_si256( (const __m256i *)headrm );
    a16_[ 0 ] = _mm256_unpacklo_epi16( a, zero );    a16_[ 1 ] = _mm256_unpackhi_epi16( a, zero );
    a_nrm[ 0 ] = _mm256_unpacklo_epi16( zero, a );   a_nrm[ 1 ] = _mm256_unpackhi_epi16( zero, a );
    a_headrm[ 0 ] = _mm256_unpacklo_epi16( h, zero ); a_headrm[ 1 ] = _mm256_unpackhi_epi16( h, zero );
    for( l = 0; l < NLSF_LANES; l++ ) {
        const __m256i wc = nlsf_load16( &cb->CB1_Wght_Q9[ ind1[ l ] * order ], order );
        const __m256i d = _mm256_sub_epi16( in, _mm256_slli_epi16( nlsf_load8( &cb->CB1_NLSF_Q8[ ind1[ l ] * order ], order ), 7 ) );
        const __m256i bl = _mm256_mullo_epi16( wc, wc ), bh = _mm256_mulhi_epi16( wc, wc );
        opus_uint64 sel = 0;
        __m128i n, pred;
        /* d * wc >> 14 */
        x[ l ] = _mm256_or_si256( _mm256_slli_epi16( _mm256_mulhi_epi16( d, wc ), 2 ), _mm256_srli_epi16( _mm256_mullo_epi16( d, wc ), 14 ) );
        w[ l ] = _mm256_packs_epi32( nlsf_weight_Q5( a16_[ 0 ], a_nrm[ 0 ], a_headrm[ 0 ], _mm256_unpacklo_epi16( bl, bh ) ),
                                     nlsf_weight_Q5( a16_[ 1 ], a_nrm[ 1 ], a_headrm[ 1 ], _mm256_unpackhi_epi16( bl, bh ) ) );
        /* silk_NLSF_unpack(): four bits per coefficient, low ones first: predictor table and rate table */
        if( order == 10 ) memcpy( &sel, &cb->ec_sel[ ind1[ l ] * 5 ], 5 ); else memcpy( &sel, &cb->ec_sel[ ind1[ l ] * 8 ], 8 );
        n = _mm_cvtsi64_si128( (opus_int64)sel );
        n = _mm_and_si128( _mm_unpacklo_epi8( n, _mm_srli_epi16( n, 4 ) ), _mm_set1_epi8( 15 ) );
        pred = _mm_blendv_epi8( predA, predB, _mm_slli_epi16( n, 7 ) );
        n = _mm_slli_epi16( _mm_and_si128( n, _mm_set1_epi8( 14 ) ), 2 );
        pe[ l ] = _mm256_or_si256( _mm256_cvtepu8_epi16( n ), _mm256_slli_epi16( _mm256_cvtepu8_epi16( pred ), 8 ) );
    }
    nlsf_transpose( x );
    nlsf_transpose( w );
    nlsf_transpose( pe );
    for( i = 0; i < order; i++ ) {
        const __m256i ec = _mm256_and_si256( pe[ i ], _mm256_set1_epi16( 0xFF ) );
        co[ i ].x_Q10 = x[ i ];
        co[ i ].w_Q5 = w[ i ];
        co[ i ].ec = _mm256_add_epi8( _mm256_or_si256( ec, _mm256_slli_epi16( ec, 8 ) ), _mm256_set1_epi8( 3 ) );
        co[ i ].pred = _mm256_andnot_si256( _mm256_set1_epi16( 0xFF ), pe[ i ] );
        co[ i ].pred_neg = _mm256_srai_epi16( pe[ i ], 15 );
    }
}

typedef struct {
    __m256i rates[ 4 ];                 /* of the levels -3 .. 3 of the 8 tables, 8 bytes each */
    __m256i step, inv_step, mu;
} nlsf_const;

/* mask ? a : b, for masks of whole elements. vpblendvb is three operations where there is AVX-512, this one */
#ifdef OPUS_X86_COPY_AVX512
#define NLSF_SEL( mask, a, b ) _mm256_ternarylogic_epi32( mask, a, b, 0xCA )
#else
#define NLSF_SEL( mask, a, b ) _mm256_blendv_epi8( b, a, mask )
#endif

/* One coefficient, from nStates (1, 2 or 4) states */
static inline __attribute__((always_inline)) void nlsf_step( nlsf_trellis *t, const nlsf_coef *co, __m256i path[ NLSF_STATES ][ 2 ],
    const nlsf_const *k_, const opus_int nStates )
{
    const __m256i in = co->x_Q10, zero = _mm256_setzero_si256();
    const __m256i w[ 2 ] = { _mm256_unpacklo_epi16( co->w_Q5, zero ), _mm256_unpackhi_epi16( co->w_Q5, zero ) };
    __m256i RD[ 2 ][ NLSF_STATES ][ 2 ], P[ 2 ][ NLSF_STATES ][ 2 ];
    opus_int c, g, j;

    for( j = 0; j < nStates; j++ ) {
        /* out * predictor >> 8 */
        const __m256i pred = _mm256_add_epi16( _mm256_mulhi_epi16( t->out[ j ], co->pred ), _mm256_and_si256( t->out[ j ], co->pred_neg ) );
        __m256i k[ 2 ], idx, r8;
        k[ 0 ] = _mm256_mulhi_epi16( _mm256_sub_epi16( in, pred ), k_->inv_step );
        k[ 0 ] = _mm256_min_epi16( _mm256_max_epi16( k[ 0 ], _mm256_set1_epi16( -NLSF_AMP_EXT ) ), _mm256_set1_epi16( NLSF_AMP_EXT - 1 ) );
        k[ 1 ] = _mm256_add_epi16( k[ 0 ], _mm256_set1_epi16( 1 ) );
        /* the rates for k in the even bytes, for k + 1 in the odd ones; whatever for levels outside the tables */
        idx = _mm256_or_si256( _mm256_and_si256( k[ 0 ], _mm256_set1_epi16( 0xFF ) ), _mm256_slli_epi16( k[ 1 ], 8 ) );
        idx = _mm256_add_epi8( idx, co->ec );
        r8 = _mm256_slli_epi16( idx, 3 );
        r8 = _mm256_blendv_epi8( _mm256_blendv_epi8( _mm256_shuffle_epi8( k_->rates[ 0 ], idx ), _mm256_shuffle_epi8( k_->rates[ 1 ], idx ), r8 ),
                                 _mm256_blendv_epi8( _mm256_shuffle_epi8( k_->rates[ 2 ], idx ), _mm256_shuffle_epi8( k_->rates[ 3 ], idx ), r8 ),
                                 _mm256_slli_epi16( idx, 2 ) );
        for( c = 0; c < 2; c++ ) {
            /* ( k << 10, pulled towards zero by the level adjustment ) * step >> 16 */
            const __m256i lev = _mm256_sub_epi16( _mm256_slli_epi16( k[ c ], 10 ), _mm256_sign_epi16( _mm256_set1_epi16( SILK_FIX_CONST( NLSF_QUANT_LEVEL_ADJ, 10 ) ), k[ c ] ) );
            const __m256i out = _mm256_add_epi16( _mm256_mulhi_epi16( lev, k_->step ), pred );
            const __m256i diff = _mm256_sub_epi16( in, out );
            const __m256i mag = _mm256_abs_epi16( k[ c ] );
            /* table inside +-( AMP - 1 ), 280 + 43 per step from AMP on */
            const __m256i rate = NLSF_SEL( _mm256_cmpgt_epi16( mag, _mm256_set1_epi16( NLSF_AMP - 1 ) ),
                _mm256_add_epi16( _mm256_mullo_epi16( mag, _mm256_set1_epi16( 43 ) ), _mm256_set1_epi16( 280 - 43 * NLSF_AMP ) ),
                c ? _mm256_srli_epi16( r8, 8 ) : _mm256_and_si256( r8, _mm256_set1_epi16( 0xFF ) ) );
            const __m256i from = _mm256_or_si256( _mm256_slli_epi16( k[ c ], 8 ), _mm256_set1_epi16( (opus_int16)j ) );
            const __m256i d0 = _mm256_unpacklo_epi16( diff, zero ), d1 = _mm256_unpackhi_epi16( diff, zero );
            RD[ c ][ j ][ 0 ] = _mm256_add_epi32( t->RD[ j ][ 0 ], _mm256_add_epi32( _mm256_mullo_epi32( _mm256_madd_epi16( d0, d0 ), w[ 0 ] ),
                                                                                     _mm256_madd_epi16( _mm256_unpacklo_epi16( rate, zero ), k_->mu ) ) );
            RD[ c ][ j ][ 1 ] = _mm256_add_epi32( t->RD[ j ][ 1 ], _mm256_add_epi32( _mm256_mullo_epi32( _mm256_madd_epi16( d1, d1 ), w[ 1 ] ),
                                                                                     _mm256_madd_epi16( _mm256_unpackhi_epi16( rate, zero ), k_->mu ) ) );
            P[ c ][ j ][ 0 ] = _mm256_unpacklo_epi16( from, out );
            P[ c ][ j ][ 1 ] = _mm256_unpackhi_epi16( from, out );
        }
    }

    for( g = 0; g < 2; g++ ) {
        if( nStates == 1 ) {
            /* two survivors, each twice */
            for( j = 0; j < 4; j++ ) {
                t->RD[ j ][ g ] = RD[ j & 1 ][ 0 ][ g ];
                path[ j ][ g ]  = P[  j & 1 ][ 0 ][ g ];
            }
        } else if( nStates == 2 ) {
            for( j = 0; j < 4; j++ ) {
                t->RD[ j ][ g ] = RD[ j >> 1 ][ j & 1 ][ g ];
                path[ j ][ g ]  = P[  j >> 1 ][ j & 1 ][ g ];
            }
        } else {
            __m256i best[ 4 ], mn[ 4 ], mx[ 4 ], win[ 4 ], lose[ 4 ];
            opus_int r;
            for( j = 0; j < 4; j++ ) {
                const __m256i swap = _mm256_cmpgt_epi32( RD[ 0 ][ j ][ g ], RD[ 1 ][ j ][ g ] );
                mn[ j ] = best[ j ] = _mm256_min_epi32( RD[ 0 ][ j ][ g ], RD[ 1 ][ j ][ g ] );
                mx[ j ] = _mm256_max_epi32( RD[ 0 ][ j ][ g ], RD[ 1 ][ j ][ g ] );
                win[ j ]  = NLSF_SEL( swap, P[ 1 ][ j ][ g ], P[ 0 ][ j ][ g ] );
                lose[ j ] = NLSF_SEL( swap, P[ 0 ][ j ][ g ], P[ 1 ][ j ][ g ] );
            }
            /* The best loser replaces the worst winner while it is better. Its own winner is better still, so this can happen at most
               twice. On ties the first of each, as in the C. */
            for( r = 0; r < 2; r++ ) {
                const __m256i lo = _mm256_min_epi32( _mm256_min_epi32( mx[ 0 ], mx[ 1 ] ), _mm256_min_epi32( mx[ 2 ], mx[ 3 ] ) );
                const __m256i hi = _mm256_max_epi32( _mm256_max_epi32( mn[ 0 ], mn[ 1 ] ), _mm256_max_epi32( mn[ 2 ], mn[ 3 ] ) );
                __m256i left = _mm256_cmpgt_epi32( hi, lo );        /* lanes that still have to place it */
                const __m256i s0 = _mm256_cmpeq_epi32( mx[ 0 ], lo ), s1 = _mm256_cmpeq_epi32( mx[ 1 ], lo ), s2 = _mm256_cmpeq_epi32( mx[ 2 ], lo );
                const __m256i L = NLSF_SEL( s0, lose[ 0 ], NLSF_SEL( s1, lose[ 1 ], NLSF_SEL( s2, lose[ 2 ], lose[ 3 ] ) ) );
                for( j = 0; j < 4; j++ ) {
                    const __m256i dst = j < 3 ? _mm256_and_si256( _mm256_cmpeq_epi32( mn[ j ], hi ), left ) : left;
                    left = _mm256_andnot_si256( dst, left );
                    win[ j ] = NLSF_SEL( dst, L, win[ j ] );
                    best[ j ] = NLSF_SEL( dst, lo, best[ j ] );
                    if( r == 0 ) mn[ j ] = _mm256_andnot_si256( dst, mn[ j ] );
                }
                if( r == 0 ) {
                    const __m256i max = _mm256_set1_epi32( silk_int32_MAX );
                    const __m256i s01 = _mm256_or_si256( s0, s1 );
                    mx[ 0 ] = NLSF_SEL( s0, max, mx[ 0 ] );
                    mx[ 1 ] = NLSF_SEL( _mm256_andnot_si256( s0, s1 ), max, mx[ 1 ] );
                    mx[ 2 ] = NLSF_SEL( _mm256_andnot_si256( s01, s2 ), max, mx[ 2 ] );
                    mx[ 3 ] = NLSF_SEL( _mm256_or_si256( s01, s2 ), mx[ 3 ], max );
                }
            }
            for( j = 0; j < 4; j++ ) {
                t->RD[ j ][ g ] = best[ j ];
                path[ j ][ g ] = win[ j ];
            }
        }
        /* A wrapped RD is negative, so it is among the states that are kept. */
        for( j = 0; j < 4; j++ ) t->wrapped = _mm256_or_si256( t->wrapped, t->RD[ j ][ g ] );
    }
    for( j = 0; j < 4; j++ ) {
        t->out[ j ] = _mm256_packs_epi32( _mm256_srai_epi32( path[ j ][ 0 ], 16 ), _mm256_srai_epi32( path[ j ][ 1 ], 16 ) );
    }
}

/* The second stage. ind1: the survivors, rate_Q25: what their first-stage index costs. Returns the lowest RD value, the first survivor
 * with it and its indices; -1 if an RD value ran past 31 bits (extreme weights). That breaks the order the exchanges rely on: let the C
 * decide those. */
static __attribute__((noinline)) opus_int32 nlsf_search_avx2(
    opus_int                    *best_s,
    opus_int8                   indices[],
    const silk_NLSF_CB_struct   *cb,
    const opus_int              ind1[],
    const opus_int32            rate_Q25[],
    const opus_int              nSurvivors,
    const opus_int16            NLSF_Q15[],
    const opus_int16            W_Q2[],
    const opus_int32            mu_Q20
)
{
    const opus_int order = cb->order;
    opus_int32 best_RD = silk_int32_MAX;
    nlsf_coef co[ MAX_LPC_ORDER ];
    nlsf_trellis t;
    nlsf_const kc;
    opus_uint8 rates[ 64 ] = { 0 };
    opus_int b, i, j, l;

    for( i = 0; i < 8; i++ ) memcpy( &rates[ 8 * i ], &cb->ec_Rates_Q5[ ( 2 * NLSF_AMP + 1 ) * i + 1 ], 2 * NLSF_AMP - 1 );
    for( i = 0; i < 4; i++ ) kc.rates[ i ] = _mm256_broadcastsi128_si256( _mm_loadu_si128( (const __m128i *)&rates[ 16 * i ] ) );
    kc.step = _mm256_set1_epi16( (opus_int16)cb->quantStepSize_Q16 );
    kc.inv_step = _mm256_set1_epi16( cb->invQuantStepSize_Q6 );
    kc.mu = _mm256_set1_epi32( (opus_int16)mu_Q20 & 0xFFFF );

    *best_s = -1;
    for( b = 0; b < nSurvivors; b += NLSF_LANES ) {
        opus_int lane[ NLSF_LANES ], best_l = -1;
        opus_int32 RD[ NLSF_LANES ];
        __m256i m[ 2 ];
        for( l = 0; l < NLSF_LANES; l++ ) lane[ l ] = ind1[ silk_min_int( b + l, nSurvivors - 1 ) ];
        nlsf_setup( co, cb, lane, NLSF_Q15, W_Q2 );

        t.RD[ 0 ][ 0 ] = t.RD[ 0 ][ 1 ] = t.wrapped = t.out[ 0 ] = _mm256_setzero_si256();
        nlsf_step( &t, &co[ order - 1 ], t.path[ order - 1 ], &kc, 1 );
        nlsf_step( &t, &co[ order - 2 ], t.path[ order - 2 ], &kc, 2 );
        for( i = order - 3; i >= 0; i-- ) {
            nlsf_step( &t, &co[ i ], t.path[ i ], &kc, 4 );
        }
        if( _mm256_movemask_ps( _mm256_castsi256_ps( t.wrapped ) ) != 0 ) return -1;

        /* the losers of the last step are never better than its winners */
        for( i = 0; i < 2; i++ ) {
            m[ i ] = _mm256_min_epi32( _mm256_min_epi32( t.RD[ 0 ][ i ], t.RD[ 1 ][ i ] ), _mm256_min_epi32( t.RD[ 2 ][ i ], t.RD[ 3 ][ i ] ) );
        }
        _mm256_storeu_si256( (__m256i *)&RD[ 0 ], _mm256_permute2x128_si256( m[ 0 ], m[ 1 ], 0x20 ) );
        _mm256_storeu_si256( (__m256i *)&RD[ 8 ], _mm256_permute2x128_si256( m[ 0 ], m[ 1 ], 0x31 ) );
        for( l = 0; l < silk_min_int( NLSF_LANES, nSurvivors - b ); l++ ) {
            const opus_int32 total = silk_ADD32_ovflw( RD[ l ], rate_Q25[ b + l ] );
            if( total < best_RD || *best_s < 0 ) {
                best_RD = total;
                *best_s = b + l;
                best_l = l;
            }
        }
        if( best_l >= 0 ) {
            const opus_int g = best_l >> 2 & 1, e = ( best_l >> 3 << 2 ) | ( best_l & 3 );
            opus_int32 v[ 8 ];
            for( j = 0; j < NLSF_STATES - 1; j++ ) {
                _mm256_storeu_si256( (__m256i *)v, t.RD[ j ][ g ] );
                if( v[ e ] == RD[ best_l ] ) break;
            }
            for( i = 0; i < order; i++ ) {
                _mm256_storeu_si256( (__m256i *)v, t.path[ i ][ j ][ g ] );
                indices[ i ] = (opus_int8)( v[ e ] >> 8 );
                j = v[ e ] & ( NLSF_STATES - 1 );
            }
        }
    }
    return best_RD;
}

/* silk_insertion_sort_increasing() for the indices alone: the K smallest of the L errors in order, equal ones by index. An error's place is the
 * number of errors that come before it, counted for all at once; the C's comparisons are branches that nobody can predict. */
static OPUS_INLINE void nlsf_survivors( opus_int idx[], const opus_int32 err_Q24[], const opus_int L, const opus_int K )
{
    /* -1 for the indices above i, from one of its rows */
    static const opus_int32 above[ 2 * NLSF_VQ_MAX_VECTORS ] = {
         0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    __m256i    e[ NLSF_VQ_MAX_VECTORS / 8 ], r[ NLSF_VQ_MAX_VECTORS / 8 ];
    opus_int32 place[ NLSF_VQ_MAX_VECTORS ];
    opus_int   order[ NLSF_VQ_MAX_VECTORS ], i, q;
    celt_assert( NLSF_VQ_MAX_VECTORS == 32 && L <= NLSF_VQ_MAX_VECTORS && ( L & 7 ) == 0 && K <= L );
    for( q = 0; q < L >> 3; q++ ) {
        e[ q ] = _mm256_loadu_si256( (const __m256i *)&err_Q24[ 8 * q ] );
        r[ q ] = _mm256_setzero_si256();
    }
    for( i = 0; i < L; i++ ) {
        /* error i comes before error j if it is less, or equal and i < j; the errors are not negative */
        const __m256i v = _mm256_set1_epi32( err_Q24[ i ] );
        for( q = 0; q < L >> 3; q++ ) {
            const __m256i t = _mm256_add_epi32( v, _mm256_loadu_si256( (const __m256i *)&above[ NLSF_VQ_MAX_VECTORS - 1 - i + 8 * q ] ) );
            r[ q ] = _mm256_sub_epi32( r[ q ], _mm256_cmpgt_epi32( e[ q ], t ) );
        }
    }
    for( q = 0; q < L >> 3; q++ ) _mm256_storeu_si256( (__m256i *)&place[ 8 * q ], r[ q ] );
    for( i = 0; i < L; i++ ) order[ place[ i ] ] = i;
    for( i = 0; i < K; i++ ) idx[ i ] = order[ i ];
}

#endif
