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

/* the two stages of silk_NLSF_encode() in NEON. Integer arithmetic
 * throughout, with the C's wrapping and the C's choices on ties, so the same
 * indices and RD value.
 *
 * The second stage runs the delayed-decision quantiser (silk/NLSF_del_dec_quant.c)
 * on every survivor of the first. Its steps wait for each other, and the C moves
 * states with branches that mispredict on about every other coefficient. Here
 * eight survivors run side by side, one per lane, with a vector per state: then
 * picking the 4 best of 8 candidates needs no branch and nothing across lanes.
 * The states' histories are not copied; the winner is traced back at the end.
 *
 * Included by silk/NLSF_encode.c only.
 */
#ifndef SILK_NLSF_ENCODE_NEON_H
#define SILK_NLSF_ENCODE_NEON_H

#include <arm_neon.h>
#include "arm/NLSF_weight_inv_neon.h"

#define NLSF_STATES  NLSF_QUANT_DEL_DEC_STATES
#define NLSF_AMP     NLSF_QUANT_MAX_AMPLITUDE
#define NLSF_AMP_EXT NLSF_QUANT_MAX_AMPLITUDE_EXT

/* order (10 or 16) values and zeros after them; reads nothing past them */
static OPUS_INLINE int16x8x2_t nlsf_load16( const opus_int16 *p, const opus_int order )
{
    int16x8x2_t v;
    v.val[ 0 ] = vld1q_s16( p );
    v.val[ 1 ] = vld1q_s16( p + order - 8 );
    if( order == 10 ) v.val[ 1 ] = vextq_s16( v.val[ 1 ], vdupq_n_s16( 0 ), 6 );
    return v;
}
static OPUS_INLINE uint8x16_t nlsf_load8( const opus_uint8 *p, const opus_int order )
{
    if( order == 10 ) return vcombine_u8( vld1_u8( p ), vext_u8( vld1_u8( p + 2 ), vdup_n_u8( 0 ), 6 ) );
    return vld1q_u8( p );
}

/* silk_NLSF_VQ(): the prediction of an error is half the next weighted
 * difference, not half an error, so nothing here is recursive */
static OPUS_INLINE void nlsf_vq( opus_int32 err_Q24[], const opus_int16 in_Q15[], const silk_NLSF_CB_struct *cb )
{
    const opus_int order = cb->order;
    const int16x8x2_t in = nlsf_load16( in_Q15, order );
    opus_int i;
    for( i = 0; i < cb->nVectors; i++ ) {
        const uint8x16_t c = nlsf_load8( &cb->CB1_NLSF_Q8[ i * order ], order );
        const int16x8x2_t w = nlsf_load16( &cb->CB1_Wght_Q9[ i * order ], order );
        /* past the order the weights are 0, and so is all the rest */
        const int16x8_t d0 = vsubq_s16( in.val[ 0 ], vreinterpretq_s16_u16( vshll_n_u8( vget_low_u8( c ), 7 ) ) );
        const int16x8_t d1 = vsubq_s16( in.val[ 1 ], vreinterpretq_s16_u16( vshll_high_n_u8( c, 7 ) ) );
        const int32x4_t a = vmull_s16( vget_low_s16( d0 ), vget_low_s16( w.val[ 0 ] ) ), b = vmull_high_s16( d0, w.val[ 0 ] );
        const int32x4_t e = vmull_s16( vget_low_s16( d1 ), vget_low_s16( w.val[ 1 ] ) ), f = vmull_high_s16( d1, w.val[ 1 ] );
        const int32x4_t zero = vdupq_n_s32( 0 );
        int32x4_t s =     vabsq_s32( vsubq_s32( a, vshrq_n_s32( vextq_s32( a, b, 1 ), 1 ) ) );
        s = vaddq_s32( s, vabsq_s32( vsubq_s32( b, vshrq_n_s32( vextq_s32( b, e, 1 ), 1 ) ) ) );
        s = vaddq_s32( s, vabsq_s32( vsubq_s32( e, vshrq_n_s32( vextq_s32( e, f, 1 ), 1 ) ) ) );
        s = vaddq_s32( s, vabsq_s32( vsubq_s32( f, vshrq_n_s32( vextq_s32( f, zero, 1 ), 1 ) ) ) );
        err_Q24[ i ] = vaddvq_s32( s );
    }
}

/* ( k << 10, pulled towards zero by the level adjustment ) * step >> 16 */
static OPUS_INLINE int16x8_t nlsf_level_Q10( const int16x8_t k, const int16x8_t step )
{
    const int16x8_t zero = vdupq_n_s16( 0 );
    /* the masks are -1: sign = 1, 0 or -1 */
    const int16x8_t sign = vsubq_s16( vreinterpretq_s16_u16( vcltq_s16( k, zero ) ), vreinterpretq_s16_u16( vcgtq_s16( k, zero ) ) );
    const int16x8_t v = vmlsq_n_s16( vshlq_n_s16( k, 10 ), sign, SILK_FIX_CONST( NLSF_QUANT_LEVEL_ADJ, 10 ) );
    return vshrq_n_s16( vqdmulhq_s16( v, step ), 1 );   /* 2ab >> 16 >> 1 = ab >> 16 */
}

static OPUS_INLINE void nlsf_transpose16( int16x8_t v[ 8 ] )
{
    int16x8_t a[ 8 ];
    int32x4_t b[ 8 ];
    opus_int i;
    for( i = 0; i < 8; i += 2 ) {
        a[ i ]     = vtrn1q_s16( v[ i ], v[ i + 1 ] );
        a[ i + 1 ] = vtrn2q_s16( v[ i ], v[ i + 1 ] );
    }
    for( i = 0; i < 8; i += 4 ) {
        b[ i ]     = vtrn1q_s32( vreinterpretq_s32_s16( a[ i ] ),     vreinterpretq_s32_s16( a[ i + 2 ] ) );
        b[ i + 1 ] = vtrn1q_s32( vreinterpretq_s32_s16( a[ i + 1 ] ), vreinterpretq_s32_s16( a[ i + 3 ] ) );
        b[ i + 2 ] = vtrn2q_s32( vreinterpretq_s32_s16( a[ i ] ),     vreinterpretq_s32_s16( a[ i + 2 ] ) );
        b[ i + 3 ] = vtrn2q_s32( vreinterpretq_s32_s16( a[ i + 1 ] ), vreinterpretq_s32_s16( a[ i + 3 ] ) );
    }
    for( i = 0; i < 4; i++ ) {
        v[ i ]     = vreinterpretq_s16_s64( vtrn1q_s64( vreinterpretq_s64_s32( b[ i ] ), vreinterpretq_s64_s32( b[ i + 4 ] ) ) );
        v[ i + 4 ] = vreinterpretq_s16_s64( vtrn2q_s64( vreinterpretq_s64_s32( b[ i ] ), vreinterpretq_s64_s32( b[ i + 4 ] ) ) );
    }
}

/* silk_DIV32_varQ( W_Q2, W_Q9 * W_Q9, 21 ) for four values. The codebooks'
 * weights are 1838 .. 5227 and W_Q2 is positive, so the final shift is a right
 * shift of 15 .. 32 bits and the result fits in 15 bits. inv: the quotient the C
 * begins with, from the table. */
static OPUS_INLINE int32x4_t nlsf_weight_Q5( const int32x4_t a_nrm, const int32x4_t a_headrm, const int16x4_t W_Q9, const int16x4_t inv )
{
    const int32x4_t b = vmull_s16( W_Q9, W_Q9 );
    const int32x4_t b_headrm = vsubq_s32( vclzq_s32( b ), vdupq_n_s32( 1 ) );
    const int32x4_t b_nrm = vshlq_s32( b, b_headrm );
    const int32x4_t b_inv15 = vshll_n_s16( inv, 15 );                      /* vqdmulh by it: silk_SMULWB */
    int32x4_t result, rest;
    result = vqdmulhq_s32( a_nrm, b_inv15 );
    rest = vsubq_s32( a_nrm, vshlq_n_s32( vshrq_n_s32( vqdmulhq_s32( b_nrm, result ), 1 ), 3 ) );
    result = vaddq_s32( result, vqdmulhq_s32( rest, b_inv15 ) );
    /* >> ( 29 + a_headrm - b_headrm - 21 ) */
    return vshlq_s32( result, vsubq_s32( vsubq_s32( b_headrm, a_headrm ), vdupq_n_s32( 8 ) ) );
}

/* silk_insertion_sort_increasing( err, idx, 32, K ): the place of a value is the
 * number of smaller ones. If two are equal, places are shared and add up to less
 * than 0 + 1 + .. + 31: the C sorts those. Leaves err[] unsorted. */
static OPUS_INLINE void nlsf_rank( opus_int32 err[ 32 ], opus_int idx[], const opus_int K )
{
    int32x4_t a[ 8 ], r[ 8 ];
    opus_int32 place[ 32 ], sum = 0;
    opus_int all[ 32 ];
    opus_int i, j;
    for( i = 0; i < 8; i++ ) {
        a[ i ] = vld1q_s32( &err[ 4 * i ] );
        r[ i ] = vdupq_n_s32( 0 );
    }
    for( j = 0; j < 32; j++ ) {
        const int32x4_t v = vld1q_dup_s32( &err[ j ] );
        for( i = 0; i < 8; i++ ) r[ i ] = vsubq_s32( r[ i ], vreinterpretq_s32_u32( vcgtq_s32( a[ i ], v ) ) );
    }
    for( i = 0; i < 8; i++ ) {
        vst1q_s32( &place[ 4 * i ], r[ i ] );
        sum += vaddvq_s32( r[ i ] );
    }
    if( sum != 31 * 32 / 2 ) {
        silk_insertion_sort_increasing( err, idx, 32, K );
        return;
    }
    for( i = 0; i < 32; i++ ) all[ place[ i ] ] = i;
    silk_memcpy( idx, all, K * sizeof( opus_int ) );
}

/* What the first stage index costs, bits in Q7: 1024 - silk_lin2log( probability )
 * from CB1_iCDF[], for signal types 0 and 1, then 2 */
static const opus_int16 nlsf_first_rate_WB[ 64 ] = {
     390,  463,  821,  502, 1024,  640,  502,  768, 1024,  492,  512,  768,  896,  821, 1024,  600,
    1024,  821,  512,  582,  512,  896,  896,  821,  896,  582, 1024,  768,  620,  640,  664,  821,
    1024,  768,  512,  728,  492,  582,  728,  536,  524, 1024,  821,  565,  550,  536,  536,  693,
     536,  565,  896,  693, 1024,  565,  565,  582,  600,  821,  600,  728, 1024, 1024, 1024,  821,
};
static const opus_int16 nlsf_first_rate_NB_MB[ 64 ] = {
     326,  374,  396,  482,  463,  565,  582,  821,  821,  896,  512,  896,  896, 1024,  728,  896,
    1024,  821,  821, 1024, 1024,  896,  896,  896,  821, 1024,  620,  620,  896,  664,  896, 1024,
    1024,  600, 1024,  640,  821,  640,  640,  536,  550,  536, 1024,  536,  565,  550,  582,  582,
     565,  582,  600,  600,  582,  640,  620,  640,  664,  640, 1024, 1024,  693, 1024,  693,  728,
};

/* What the search needs of a coefficient, one lane per survivor */
typedef struct {
    int16x8_t x_Q10, w_Q5, pred_Q15;
    uint8x8_t ec;                       /* number of the rate table * 8 */
} nlsf_coef;

/* Eight survivors, one per lane */
typedef struct {
    nlsf_coef  co[ MAX_LPC_ORDER ];
    int32x4_t  RD[ NLSF_STATES ][ 2 ];
    int16x8_t  out[ NLSF_STATES ];
    /* out << 16 | ( index of the coefficient + NLSF_BIAS ) << 8 | state it came from */
    uint32x4_t path[ MAX_LPC_ORDER ][ NLSF_STATES ][ 2 ];
    /* the same for both candidates of every state */
    int32x4_t  next_RD[ 2 ][ NLSF_STATES ][ 2 ];
    uint32x4_t next_path[ 2 ][ NLSF_STATES ][ 2 ];
    int32x4_t  wrapped;
    uint32x4_t tie;                     /* the network could not tell which states the C keeps */
} nlsf_trellis;

/* Indices -3 .. 3 are nearly all there is. For them the quantisation levels and the
 * rates come from small tables, by index + NLSF_BIAS. */
#define NLSF_BIAS 3
typedef struct {
    uint8x16x4_t rates;                 /* 8 per rate table */
    uint8x16_t   level_lo, level_hi;    /* the two bytes of the levels */
    uint8x16x4_t all_rates;             /* the codebook's own: 9 per rate table */
    uint8x16_t   all_rates_end;
    int16x8_t    step, inv_step;
    int16x4_t    mu;
} nlsf_tables;

static OPUS_INLINE void nlsf_make_tables( nlsf_tables *q, const silk_NLSF_CB_struct *cb, const opus_int32 mu_Q20 )
{
    static const opus_int16 k_[ 8 ] = { -3, -2, -1, 0, 1, 2, 3, 0 };
    const opus_uint8 *r = cb->ec_Rates_Q5 + NLSF_AMP - NLSF_BIAS;
    uint8x16_t level;
    opus_int i;
    q->step = vdupq_n_s16( cb->quantStepSize_Q16 );
    q->inv_step = vdupq_n_s16( cb->invQuantStepSize_Q6 );
    q->mu = vdup_n_s16( (opus_int16)mu_Q20 );
    q->all_rates = vld1q_u8_x4( cb->ec_Rates_Q5 );
    q->all_rates_end = vcombine_u8( vld1_u8( cb->ec_Rates_Q5 + 64 ), vdup_n_u8( 0 ) );
    for( i = 0; i < 4; i++ ) q->rates.val[ i ] = vcombine_u8( vld1_u8( r + 18 * i ), vld1_u8( r + 18 * i + 9 ) );
    level = vreinterpretq_u8_s16( nlsf_level_Q10( vld1q_s16( k_ ), q->step ) );
    q->level_lo = vuzp1q_u8( level, level );
    q->level_hi = vuzp2q_u8( level, level );
}

/* Residuals, weights, predictors and rate tables of eight survivors */
static OPUS_INLINE void nlsf_setup( nlsf_coef co[ MAX_LPC_ORDER ], const silk_NLSF_CB_struct *cb, const opus_int ind1[ 8 ],
    const opus_int16 NLSF_Q15[], const opus_int16 W_Q2[] )
{
    const opus_int order = cb->order;
    const int16x8x2_t in = nlsf_load16( NLSF_Q15, order ), w2 = nlsf_load16( W_Q2, order );
    /* the two predictor tables have order - 1 entries each */
    const uint8x16_t predA = vld1q_u8( cb->pred_Q8 );
    const uint8x16_t predB = order == 10 ? vextq_u8( vld1q_u8( cb->pred_Q8 + 2 ), vdupq_n_u8( 0 ), 7 )
                                         : vextq_u8( vld1q_u8( cb->pred_Q8 + 14 ), vdupq_n_u8( 0 ), 1 );
    int32x4_t a_nrm[ 4 ], a_headrm[ 4 ];
    int16x8_t x[ 2 ][ 8 ], w[ 2 ][ 8 ], pe[ 2 ][ 8 ];
    opus_int h, i, l;

    a_nrm[ 0 ] = vmovl_s16( vget_low_s16( w2.val[ 0 ] ) ); a_nrm[ 1 ] = vmovl_high_s16( w2.val[ 0 ] );
    a_nrm[ 2 ] = vmovl_s16( vget_low_s16( w2.val[ 1 ] ) ); a_nrm[ 3 ] = vmovl_high_s16( w2.val[ 1 ] );
    for( i = 0; i < 4; i++ ) {
        a_headrm[ i ] = vsubq_s32( vclzq_s32( a_nrm[ i ] ), vdupq_n_s32( 1 ) );
        a_nrm[ i ] = vshlq_s32( a_nrm[ i ], a_headrm[ i ] );
    }
    for( l = 0; l < 8; l++ ) {
        const uint8x16_t c = nlsf_load8( &cb->CB1_NLSF_Q8[ ind1[ l ] * order ], order );
        const int16x8x2_t wc = nlsf_load16( &cb->CB1_Wght_Q9[ ind1[ l ] * order ], order );
        const int16x8x2_t inv = nlsf_load16( &( order == 10 ? nlsf_weight_inv_NB_MB : nlsf_weight_inv_WB )[ ind1[ l ] * order ], order );
        const opus_uint8 *sel = &cb->ec_sel[ ind1[ l ] * order / 2 ];
        opus_uint8 sel8[ 8 ] = { 0 };
        uint8x8_t e;
        uint8x16_t n, ec, pred;
        for( h = 0; h < 2; h++ ) {
            const uint8x8_t ch = h ? vget_high_u8( c ) : vget_low_u8( c );
            const int16x8_t d = vsubq_s16( in.val[ h ], vreinterpretq_s16_u16( vshll_n_u8( ch, 7 ) ) );
            const int16x8_t wh = wc.val[ h ];
            x[ h ][ l ] = vcombine_s16( vshrn_n_s32( vmull_s16( vget_low_s16( d ), vget_low_s16( wh ) ), 14 ),
                                        vshrn_n_s32( vmull_high_s16( d, wh ), 14 ) );
            w[ h ][ l ] = vcombine_s16( vmovn_s32( nlsf_weight_Q5( a_nrm[ 2 * h ],     a_headrm[ 2 * h ],     vget_low_s16( wh ),  vget_low_s16( inv.val[ h ] ) ) ),
                                        vmovn_s32( nlsf_weight_Q5( a_nrm[ 2 * h + 1 ], a_headrm[ 2 * h + 1 ], vget_high_s16( wh ), vget_high_s16( inv.val[ h ] ) ) ) );
        }
        /* silk_NLSF_unpack(): four bits per coefficient, low ones first: predictor table and rate table */
        if( order == 10 ) {
            for( i = 0; i < 5; i++ ) sel8[ i ] = sel[ i ];
            e = vld1_u8( sel8 );
        } else {
            e = vld1_u8( sel );
        }
        n = vcombine_u8( vand_u8( e, vdup_n_u8( 15 ) ), vshr_n_u8( e, 4 ) );
        n = vzip1q_u8( n, vextq_u8( n, n, 8 ) );
        ec = vshlq_n_u8( vandq_u8( n, vdupq_n_u8( 14 ) ), 2 );
        pred = vbslq_u8( vtstq_u8( n, vdupq_n_u8( 1 ) ), predB, predA );
        pe[ 0 ][ l ] = vreinterpretq_s16_u8( vzip1q_u8( ec, pred ) );
        pe[ 1 ][ l ] = vreinterpretq_s16_u8( vzip2q_u8( ec, pred ) );
    }
    for( h = 0; h < 2; h++ ) {
        nlsf_transpose16( x[ h ] );
        nlsf_transpose16( w[ h ] );
        nlsf_transpose16( pe[ h ] );
        for( i = 0; i < 8; i++ ) {
            const uint16x8_t v = vreinterpretq_u16_s16( pe[ h ][ i ] );
            co[ 8 * h + i ].x_Q10 = x[ h ][ i ];
            co[ 8 * h + i ].w_Q5 = w[ h ][ i ];
            co[ 8 * h + i ].ec = vmovn_u16( v );
            co[ 8 * h + i ].pred_Q15 = vreinterpretq_s16_u16( vshlq_n_u16( vshrq_n_u16( v, 8 ), 7 ) );
        }
    }
}

/* Coefficient i, both candidates of nStates (1, 2 or 4) states */
static inline __attribute__((always_inline)) void nlsf_expand( nlsf_trellis *t, const opus_int i, const nlsf_tables *q, const opus_int nStates )
{
    const nlsf_coef *co = &t->co[ i ];
    const int16x8_t in = co->x_Q10, bias = vdupq_n_s16( NLSF_BIAS );
    const int32x4_t w0 = vmovl_s16( vget_low_s16( co->w_Q5 ) ), w1 = vmovl_high_s16( co->w_Q5 );
    const uint8x16_t ec = vcombine_u8( co->ec, co->ec );
    int16x8_t pred[ NLSF_STATES ], k[ NLSF_STATES ];
    uint16x8_t large = vdupq_n_u16( 0 );
    opus_int c, j, all_small;

    /* index of the lower candidate, biased; large: one of the two is outside +-3 */
    for( j = 0; j < nStates; j++ ) {
        pred[ j ] = vqdmulhq_s16( t->out[ j ], co->pred_Q15 );  /* 2 * out * ( coef << 7 ) >> 16 = out * coef >> 8 */
        k[ j ] = vsraq_n_s16( bias, vqdmulhq_s16( vsubq_s16( in, pred[ j ] ), q->inv_step ), 1 );
        large = vorrq_u16( large, vcgtq_u16( vreinterpretq_u16_s16( k[ j ] ), vdupq_n_u16( 2 * NLSF_BIAS - 1 ) ) );
    }
    all_small = vmaxvq_u16( large ) == 0;

    for( j = 0; j < nStates; j++ ) {
        int16x8_t level[ 2 ], rate[ 2 ], from[ 2 ];
        if( all_small ) {
            const uint8x16_t k0 = vreinterpretq_u8_s16( k[ j ] );
            const uint8x16_t k8 = vuzp1q_u8( k0, vaddq_u8( k0, vdupq_n_u8( 1 ) ) );
            const uint8x16_t lo = vqtbl1q_u8( q->level_lo, k8 ), hi = vqtbl1q_u8( q->level_hi, k8 );
            const uint8x16_t r8 = vqtbl4q_u8( q->rates, vaddq_u8( k8, ec ) );
            level[ 0 ] = vreinterpretq_s16_u8( vzip1q_u8( lo, hi ) );
            level[ 1 ] = vreinterpretq_s16_u8( vzip2q_u8( lo, hi ) );
            rate[ 0 ] = vreinterpretq_s16_u16( vmovl_u8( vget_low_u8( r8 ) ) );
            rate[ 1 ] = vreinterpretq_s16_u16( vmovl_high_u8( r8 ) );
        } else {
            const uint8x16_t ec9 = vaddq_u8( vsraq_n_u8( ec, ec, 3 ), vdupq_n_u8( NLSF_AMP ) );
            int16x8_t k1[ 2 ];
            uint8x16_t idx, r8;
            k1[ 0 ] = vminq_s16( vmaxq_s16( vsubq_s16( k[ j ], bias ), vdupq_n_s16( -NLSF_AMP_EXT ) ), vdupq_n_s16( NLSF_AMP_EXT - 1 ) );
            k1[ 1 ] = vaddq_s16( k1[ 0 ], vdupq_n_s16( 1 ) );
            k[ j ] = vaddq_s16( k1[ 0 ], bias );
            /* 72 rates: the first 64 in four registers, the rest in one */
            idx = vaddq_u8( vuzp1q_u8( vreinterpretq_u8_s16( k1[ 0 ] ), vreinterpretq_u8_s16( k1[ 1 ] ) ), ec9 );
            r8 = vqtbx1q_u8( vqtbl4q_u8( q->all_rates, idx ), q->all_rates_end, vsubq_u8( idx, vdupq_n_u8( 64 ) ) );
            for( c = 0; c < 2; c++ ) {
                const int16x8_t mag = vabsq_s16( k1[ c ] );
                level[ c ] = nlsf_level_Q10( k1[ c ], q->step );
                /* table inside +-( AMP - 1 ), 280 + 43 per step from AMP on */
                rate[ c ] = vbslq_s16( vcgeq_s16( mag, vdupq_n_s16( NLSF_AMP ) ),
                    vmlaq_n_s16( vdupq_n_s16( 280 - 43 * NLSF_AMP ), mag, 43 ),
                    vreinterpretq_s16_u16( c ? vmovl_high_u8( r8 ) : vmovl_u8( vget_low_u8( r8 ) ) ) );
            }
        }
        from[ 0 ] = vsliq_n_s16( vdupq_n_s16( (opus_int16)j ), k[ j ], 8 );
        from[ 1 ] = vaddq_s16( from[ 0 ], vdupq_n_s16( 1 << 8 ) );
        for( c = 0; c < 2; c++ ) {
            const int16x8_t out = vaddq_s16( level[ c ], pred[ j ] );
            const int16x8_t diff = vsubq_s16( in, out );
            t->next_RD[ c ][ j ][ 0 ] = vmlal_s16( vmlaq_s32( t->RD[ j ][ 0 ], vmull_s16( vget_low_s16( diff ), vget_low_s16( diff ) ), w0 ), vget_low_s16( rate[ c ] ), q->mu );
            t->next_RD[ c ][ j ][ 1 ] = vmlal_high_s16( vmlaq_s32( t->RD[ j ][ 1 ], vmull_high_s16( diff, diff ), w1 ), rate[ c ], vcombine_s16( q->mu, q->mu ) );
            t->next_path[ c ][ j ][ 0 ] = vreinterpretq_u32_s16( vzip1q_s16( from[ c ], out ) );
            t->next_path[ c ][ j ][ 1 ] = vreinterpretq_u32_s16( vzip2q_s16( from[ c ], out ) );
        }
    }
}

typedef struct {
    int32x4_t  RD;
    uint32x4_t path;
} nlsf_cand;

/* The better of two in every lane; both, the better one in *a */
static OPUS_INLINE nlsf_cand nlsf_min( const nlsf_cand a, const nlsf_cand b )
{
    nlsf_cand r;
    r.path = vbslq_u32( vcgtq_s32( a.RD, b.RD ), b.path, a.path );
    r.RD = vminq_s32( a.RD, b.RD );
    return r;
}
static OPUS_INLINE void nlsf_order( nlsf_cand *a, nlsf_cand *b )
{
    const uint32x4_t swap = vcgtq_s32( a->RD, b->RD );
    const nlsf_cand x = *a, y = *b;
    a->path = vbslq_u32( swap, y.path, x.path );
    b->path = vbslq_u32( swap, x.path, y.path );
    a->RD = vminq_s32( x.RD, y.RD );
    b->RD = vmaxq_s32( x.RD, y.RD );
}

/* The states that go on, after coefficient i. exact: into the same slots as in
 * the C. Else the four best in some order: slots only matter between equal RD
 * values, and t->tie tells if there were any where it matters. */
static inline __attribute__((always_inline)) void nlsf_select( nlsf_trellis *t, const opus_int i, const opus_int nStates, const opus_int exact )
{
    int32x4_t  (*RD)[ NLSF_STATES ][ 2 ] = t->next_RD, wrapped = t->wrapped;
    uint32x4_t (*P)[ NLSF_STATES ][ 2 ] = t->next_path, (*path)[ 2 ] = t->path[ i ];
    opus_int g, j;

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
        } else if( !exact ) {
            nlsf_cand a[ 2 ][ 4 ], best[ 4 ];
            int32x4_t kept, dropped;
            opus_int h;
            for( h = 0; h < 2; h++ ) {
                /* sort the four candidates of two states */
                nlsf_cand *b = a[ h ];
                for( j = 0; j < 4; j++ ) {
                    b[ j ].RD   = RD[ j >> 1 ][ 2 * h + ( j & 1 ) ][ g ];
                    b[ j ].path = P[  j >> 1 ][ 2 * h + ( j & 1 ) ][ g ];
                }
                nlsf_order( &b[ 0 ], &b[ 2 ] );
                nlsf_order( &b[ 1 ], &b[ 3 ] );
                nlsf_order( &b[ 0 ], &b[ 1 ] );
                nlsf_order( &b[ 2 ], &b[ 3 ] );
                nlsf_order( &b[ 1 ], &b[ 2 ] );
            }
            /* of two sorted fours, the lower of 1st and 4th, 2nd and 3rd, .. */
            for( j = 0; j < 4; j++ ) {
                const int32x4_t high = vmaxq_s32( a[ 0 ][ j ].RD, a[ 1 ][ 3 - j ].RD );
                best[ j ] = nlsf_min( a[ 0 ][ j ], a[ 1 ][ 3 - j ] );
                t->RD[ j ][ g ] = best[ j ].RD;
                path[ j ][ g ] = best[ j ].path;
                kept    = j ? vmaxq_s32( kept, best[ j ].RD ) : best[ j ].RD;
                dropped = j ? vminq_s32( dropped, high ) : high;
            }
            t->tie = vorrq_u32( t->tie, vceqq_s32( kept, dropped ) );
            /* A wrapped RD is negative, so it is among the states that are kept. */
            wrapped = vorrq_s32( wrapped, vorrq_s32( vorrq_s32( best[ 0 ].RD, best[ 1 ].RD ), vorrq_s32( best[ 2 ].RD, best[ 3 ].RD ) ) );
        } else {
            int32x4_t  best[ 4 ], mn[ 4 ], mx[ 4 ];
            uint32x4_t win[ 4 ], lose[ 4 ];
            opus_int r;
            for( j = 0; j < 4; j++ ) {
                const uint32x4_t swap = vcgtq_s32( RD[ 0 ][ j ][ g ], RD[ 1 ][ j ][ g ] );
                mn[ j ] = best[ j ] = vminq_s32( RD[ 0 ][ j ][ g ], RD[ 1 ][ j ][ g ] );
                mx[ j ] = vmaxq_s32( RD[ 0 ][ j ][ g ], RD[ 1 ][ j ][ g ] );
                win[ j ]  = vbslq_u32( swap, P[ 1 ][ j ][ g ], P[ 0 ][ j ][ g ] );
                lose[ j ] = vbslq_u32( swap, P[ 0 ][ j ][ g ], P[ 1 ][ j ][ g ] );
            }
            /* The best loser replaces the worst winner while it is better. Its
               own winner is better still, so this can happen at most twice.
               On ties the first of each, as in the C. */
            for( r = 0; r < 2; r++ ) {
                const int32x4_t lo = vminq_s32( vminq_s32( mx[ 0 ], mx[ 1 ] ), vminq_s32( mx[ 2 ], mx[ 3 ] ) );
                const int32x4_t hi = vmaxq_s32( vmaxq_s32( mn[ 0 ], mn[ 1 ] ), vmaxq_s32( mn[ 2 ], mn[ 3 ] ) );
                uint32x4_t left = vcgtq_s32( hi, lo );      /* lanes that still have to place it */
                const uint32x4_t s0 = vceqq_s32( mx[ 0 ], lo ), s1 = vceqq_s32( mx[ 1 ], lo ), s2 = vceqq_s32( mx[ 2 ], lo );
                const uint32x4_t L = vbslq_u32( s0, lose[ 0 ], vbslq_u32( s1, lose[ 1 ], vbslq_u32( s2, lose[ 2 ], lose[ 3 ] ) ) );
                for( j = 0; j < 4; j++ ) {
                    const uint32x4_t dst = j < 3 ? vandq_u32( vceqq_s32( mn[ j ], hi ), left ) : left;
                    left = vbicq_u32( left, dst );
                    win[ j ] = vbslq_u32( dst, L, win[ j ] );
                    best[ j ] = vbslq_s32( dst, lo, best[ j ] );
                    if( r == 0 ) mn[ j ] = vbicq_s32( mn[ j ], vreinterpretq_s32_u32( dst ) );
                }
                if( r == 0 ) {
                    const int32x4_t max = vdupq_n_s32( silk_int32_MAX );
                    const uint32x4_t s01 = vorrq_u32( s0, s1 );
                    mx[ 0 ] = vbslq_s32( s0, max, mx[ 0 ] );
                    mx[ 1 ] = vbslq_s32( vbicq_u32( s1, s0 ), max, mx[ 1 ] );
                    mx[ 2 ] = vbslq_s32( vbicq_u32( s2, s01 ), max, mx[ 2 ] );
                    mx[ 3 ] = vbslq_s32( vorrq_u32( s01, s2 ), mx[ 3 ], max );
                }
            }
            for( j = 0; j < 4; j++ ) {
                t->RD[ j ][ g ] = best[ j ];
                path[ j ][ g ] = win[ j ];
            }
            /* A wrapped RD is negative, so it is among the states that are kept. */
            wrapped = vorrq_s32( wrapped, vorrq_s32( vorrq_s32( best[ 0 ], best[ 1 ] ), vorrq_s32( best[ 2 ], best[ 3 ] ) ) );
        }
        if( nStates < 4 ) wrapped = vorrq_s32( wrapped, vorrq_s32( vorrq_s32( t->RD[ 0 ][ g ], t->RD[ 1 ][ g ] ), vorrq_s32( t->RD[ 2 ][ g ], t->RD[ 3 ][ g ] ) ) );
    }
    t->wrapped = wrapped;
    for( j = 0; j < 4; j++ ) {
        t->out[ j ] = vuzp2q_s16( vreinterpretq_s16_u32( path[ j ][ 0 ] ), vreinterpretq_s16_u32( path[ j ][ 1 ] ) );
    }
}

/* The second stage. ind1: the survivors, rate_Q25: what their first-stage index
 * costs. Returns the lowest RD value, the first survivor with it and its
 * indices; -1 if an RD value ran past 31 bits (extreme weights). That breaks
 * the order the exchanges rely on: let the C decide those. */
static inline __attribute__((always_inline)) opus_int32 nlsf_search(
    opus_int                    *best_s,
    opus_int8                   indices[],
    const silk_NLSF_CB_struct   *cb,
    const opus_int              ind1[],
    const opus_int32            rate_Q25[],
    const opus_int              nSurvivors,
    const opus_int16            NLSF_Q15[],
    const opus_int16            W_Q2[],
    const opus_int32            mu_Q20,
    const opus_int              exact
)
{
    const opus_int order = cb->order;
    nlsf_tables q;
    opus_int32 best_RD = silk_int32_MAX;
    nlsf_trellis tr[ 2 ];
    opus_int b, h, i, j, l, groups;

    nlsf_make_tables( &q, cb, mu_Q20 );
    *best_s = -1;
    /* Two trellises in turns: what one has to wait for is ready after the other's part */
    for( b = 0; b < nSurvivors; b += 16 ) {
        groups = nSurvivors - b > 8 ? 2 : 1;
#define NLSF_STEP( i, nStates ) do {                                                                                                  \
            for( h = 0; h < groups; h++ ) nlsf_expand( &tr[ h ], i, &q, nStates );                                                    \
            for( h = 0; h < groups; h++ ) nlsf_select( &tr[ h ], i, nStates, exact );                                                 \
        } while( 0 )
        for( h = 0; h < groups; h++ ) {
            opus_int lane[ 8 ];
            for( l = 0; l < 8; l++ ) lane[ l ] = ind1[ silk_min_int( b + 8 * h + l, nSurvivors - 1 ) ];
            nlsf_setup( tr[ h ].co, cb, lane, NLSF_Q15, W_Q2 );
            tr[ h ].RD[ 0 ][ 0 ] = tr[ h ].RD[ 0 ][ 1 ] = tr[ h ].wrapped = vdupq_n_s32( 0 );
            tr[ h ].tie = vdupq_n_u32( 0 );
            tr[ h ].out[ 0 ] = vdupq_n_s16( 0 );
        }
        NLSF_STEP( order - 1, 1 );
        NLSF_STEP( order - 2, 2 );
        for( i = order - 3; i >= 0; i-- ) NLSF_STEP( i, 4 );
#undef NLSF_STEP

        for( h = 0; h < groups; h++ ) {
            const nlsf_trellis *t = &tr[ h ];
            const opus_int first = b + 8 * h;
            opus_int32 RD[ 8 ];
            opus_int best_l = -1;
            if( vminvq_s32( t->wrapped ) < 0 ) return -1;
            if( !exact && vmaxvq_u32( t->tie ) != 0 ) return -2;

            /* the losers of the last step are never better than its winners */
            for( i = 0; i < 2; i++ ) {
                vst1q_s32( &RD[ 4 * i ], vminq_s32( vminq_s32( t->RD[ 0 ][ i ], t->RD[ 1 ][ i ] ), vminq_s32( t->RD[ 2 ][ i ], t->RD[ 3 ][ i ] ) ) );
            }
            for( l = 0; l < silk_min_int( 8, nSurvivors - first ); l++ ) {
                const opus_int32 total = silk_ADD32_ovflw( RD[ l ], rate_Q25[ first + l ] );
                if( total < best_RD || *best_s < 0 ) {
                    best_RD = total;
                    *best_s = first + l;
                    best_l = l;
                }
            }
            if( best_l >= 0 ) {
                opus_int32 v[ 4 ];
                for( j = 0; j < NLSF_STATES - 1; j++ ) {
                    vst1q_s32( v, t->RD[ j ][ best_l >> 2 ] );
                    if( v[ best_l & 3 ] == RD[ best_l ] ) break;
                }
                if( !exact ) {
                    /* the C takes the first of equals */
                    for( i = j + 1; i < NLSF_STATES; i++ ) {
                        vst1q_s32( v, t->RD[ i ][ best_l >> 2 ] );
                        if( v[ best_l & 3 ] == RD[ best_l ] ) return -2;
                    }
                }
                for( i = 0; i < order; i++ ) {
                    const opus_uint32 p = ( (const opus_uint32 *)&t->path[ i ][ j ][ 0 ] )[ best_l ];
                    indices[ i ] = (opus_int8)( (opus_int8)( p >> 8 ) - NLSF_BIAS );
                    j = p & ( NLSF_STATES - 1 );
                }
            }
        }
    }
    return best_RD;
}

static __attribute__((noinline)) opus_int32 nlsf_search_exact( opus_int *best_s, opus_int8 indices[], const silk_NLSF_CB_struct *cb,
    const opus_int ind1[], const opus_int32 rate_Q25[], const opus_int nSurvivors, const opus_int16 NLSF_Q15[], const opus_int16 W_Q2[], const opus_int32 mu_Q20 )
{
    return nlsf_search( best_s, indices, cb, ind1, rate_Q25, nSurvivors, NLSF_Q15, W_Q2, mu_Q20, 1 );
}

static opus_int32 nlsf_search_neon( opus_int *best_s, opus_int8 indices[], const silk_NLSF_CB_struct *cb,
    const opus_int ind1[], const opus_int32 rate_Q25[], const opus_int nSurvivors, const opus_int16 NLSF_Q15[], const opus_int16 W_Q2[], const opus_int32 mu_Q20 )
{
    const opus_int32 ret = nlsf_search( best_s, indices, cb, ind1, rate_Q25, nSurvivors, NLSF_Q15, W_Q2, mu_Q20, 0 );
    if( ret != -2 ) return ret;
    /* about one search in 70 */
    return nlsf_search_exact( best_s, indices, cb, ind1, rate_Q25, nSurvivors, NLSF_Q15, W_Q2, mu_Q20 );
}

#endif
