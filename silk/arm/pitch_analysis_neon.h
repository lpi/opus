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

/* the inner loops of silk_pitch_analysis_core_FLP(). Every sum has the
 * C's terms in the C's order and precision, and ties go to the same candidate.
 *
 * Included by silk/float/pitch_analysis_core_FLP.c only.
 */
#ifndef SILK_PITCH_ANALYSIS_NEON_H
#define SILK_PITCH_ANALYSIS_NEON_H

#include <arm_neon.h>
#include "arm/inner_products_neon.h"

#if defined(__OPTIMIZE__) || defined(__clang__)
#define PE_MADD( s, a, b ) vfmaq_f64( s, a, b )
#else
#define PE_MADD( s, a, b ) vaddq_f64( s, vmulq_f64( a, b ) )
#endif

/* out[ i ] = in[ i ] + in[ i - 1 ] with saturation, as 16 bits in lp[] and as float */
static OPUS_INLINE void pe_lowpass( silk_float out[], opus_int16 lp[], const opus_int16 in[], const opus_int length )
{
    opus_int i;
    celt_assert( ( length & 7 ) == 0 );
    for( i = 0; i < length; i += 8 ) {
        const int16x8_t a = vld1q_s16( &in[ i ] );
        const int16x8_t b = vqaddq_s16( a, i ? vld1q_s16( &in[ i - 1 ] ) : vextq_s16( vdupq_n_s16( 0 ), a, 7 ) );
        vst1q_s16( &lp[ i ], b );
        vst1q_f32( &out[ i ],     vcvtq_f32_s32( vmovl_s16( vget_low_s16( b ) ) ) );
        vst1q_f32( &out[ i + 4 ], vcvtq_f32_s32( vmovl_high_s16( b ) ) );
    }
}

/* First stage, one half of the frame: adds the normalized correlations for the
 * lags min_lag .. max_lag to C[]. The samples are integers, so the C's running
 * sum in double is exact and an integer sum is the same. */
static OPUS_INLINE void pe_stage1( silk_float C[], const opus_int16 target[], const opus_val32 xcorr[],
    const opus_int min_lag, const opus_int max_lag )
{
    enum { SF = PE_SUBFR_LENGTH_MS * 8 };
    opus_int64 normalizer = SF * 4000, n[ ( PE_MAX_LAG_MS - PE_MIN_LAG_MS ) * 4 + 1 ];
    opus_int i, j;
    for( i = 0; i < SF; i++ ) {
        normalizer += target[ i ] * target[ i ] + (opus_int64)( target[ i - min_lag ] * target[ i - min_lag ] );
    }
    n[ 0 ] = normalizer;
    for( i = min_lag + 1; i <= max_lag; i++ ) {
        normalizer += target[ -i ] * target[ -i ] - target[ SF - i ] * target[ SF - i ];
        n[ i - min_lag ] = normalizer;
    }
    for( j = 0; j < max_lag - min_lag; j += 2 ) {
        /* the largest lag comes first in xcorr[] */
        const float32x2_t c = vrev64_f32( vld1_f32( &xcorr[ max_lag - min_lag - 1 - j ] ) );
        const float64x2_t c2 = vcvt_f64_f32( c );
        const float64x2_t r = vdivq_f64( vaddq_f64( c2, c2 ), vcvtq_f64_s64( vld1q_s64( (const int64_t *)&n[ j ] ) ) );
        vst1_f32( &C[ min_lag + j ], vadd_f32( vld1_f32( &C[ min_lag + j ] ), vcvt_f32_f64( r ) ) );
    }
    if( j == max_lag - min_lag ) {
        C[ max_lag ] += (silk_float)( 2 * (double)xcorr[ 0 ] / (double)n[ j ] );
    }
}

static OPUS_INLINE silk_float pe_max( const silk_float C[], const opus_int n )
{
    float32x4_t m = vdupq_n_f32( C[ 0 ] );
    opus_int i;
    for( i = 0; i < n - 3; i += 4 ) m = vmaxq_f32( m, vld1q_f32( &C[ i ] ) );
    for( ; i < n; i++ ) m = vmaxq_f32( m, vdupq_n_f32( C[ i ] ) );
    return vmaxvq_f32( m );
}

/* The K largest values above the threshold, as lags at 8 kHz. They are only
 * marked in a table afterwards, so their order does not matter, and there is
 * nothing to sort unless there are more than K. Returns their number. */
static OPUS_INLINE opus_int pe_candidates( opus_int d_srch[], const silk_float C[], const opus_int n,
    const silk_float threshold, const opus_int min_lag, const opus_int K )
{
    silk_float val[ ( PE_MAX_LAG_MS - PE_MIN_LAG_MS ) * 4 + 1 ];
    opus_int lag[ ( PE_MAX_LAG_MS - PE_MIN_LAG_MS ) * 4 + 1 ];
    opus_int i, m = 0;
    for( i = 0; i < n; i++ ) {
        val[ m ] = C[ i ];
        lag[ m ] = silk_LSHIFT( i + min_lag, 1 );
        m += C[ i ] > threshold;
    }
    if( m <= K ) {
        for( i = 0; i < m; i++ ) d_srch[ i ] = lag[ i ];
        return m;
    }
    silk_insertion_sort_decreasing_FLP( val, d_srch, m, K );
    for( i = 0; i < K; i++ ) d_srch[ i ] = lag[ d_srch[ i ] ];
    return K;
}

/* The lags of the bits set in b[], minus one or two; returns their number */
#define PE_LAG_WORDS ( ( ( PE_MAX_LAG >> 1 ) + 5 + 63 ) / 64 )
#define PE_LIST( out, type, b, minus ) do {                                         \
        for( m = w = 0; w < PE_LAG_WORDS; w++ ) {                                   \
            uint64_t v;                                                             \
            for( v = b[ w ]; v != 0; v &= v - 1 ) out[ m++ ] = (type)( 64 * w + __builtin_ctzll( v ) - ( minus ) ); \
        }                                                                           \
    } while( 0 )

/* The two lists of lags for the second stage, from the n candidates in d_srch[],
 * which are between min_lag and max_lag + 1. The C marks these in an array and adds
 * up neighbours, only to see which sums are not zero. Here a lag is a bit:
 * d_srch[] gets the candidates and the lags next to them, from min_lag to max_lag,
 * d_comp[] the lags from two below a candidate to three above. */
static OPUS_INLINE opus_int pe_lag_lists( opus_int d_srch[], opus_int16 d_comp[], opus_int *length_d_comp, const opus_int n,
    const opus_int min_lag, const opus_int max_lag )
{
    uint64_t b[ PE_LAG_WORDS ] = { 0 }, near[ PE_LAG_WORDS ], wide[ PE_LAG_WORDS ], below = 0;
    opus_int i, m, w, length;

    for( i = 0; i < n; i++ ) b[ d_srch[ i ] >> 6 ] |= (uint64_t)1 << ( d_srch[ i ] & 63 );
    for( w = 0; w < PE_LAG_WORDS; w++ ) {
        /* a bit moves up by k: bits of this word, and the top ones of the word below */
#define PE_UP( k ) ( b[ w ] << ( k ) | below >> ( 64 - ( k ) ) )
        near[ w ] = b[ w ]  | PE_UP( 1 ) | PE_UP( 2 );      /* the lag plus one */
        wide[ w ] = near[ w ] | PE_UP( 3 ) | PE_UP( 4 ) | PE_UP( 5 );   /* the lag plus two */
#undef PE_UP
        below = b[ w ];
    }
    /* lags min_lag - 1, max_lag + 1 and max_lag + 2 are not searched */
    near[ min_lag >> 6 ] &= ~( (uint64_t)1 << ( min_lag & 63 ) );
    for( i = max_lag + 2; i <= max_lag + 3; i++ ) near[ i >> 6 ] &= ~( (uint64_t)1 << ( i & 63 ) );
    PE_LIST( d_srch, opus_int, near, 1 );
    length = m;
    /* the last sum the C makes is for max_lag + 3 */
    for( i = max_lag + 4; i <= max_lag + 6; i++ ) wide[ i >> 6 ] &= ~( (uint64_t)1 << ( i & 63 ) );
    PE_LIST( d_comp, opus_int16, wide, 2 );
    *length_d_comp = m;
    return length;
}
#undef PE_LIST

/* Second stage: C[ k ][ d ] for the lags in d_comp[] (increasing), from
 * frame[], PE_LTP_MEM_LENGTH_MS + 5 * nb_subfr ms at 8 kHz.
 * An energy adds up groups of four samples. A group only depends on where it
 * starts, so all of them are made once, for all lags and subframes.
 * If the samples are whole numbers of 16 bits (whole), all sums are exact in
 * double and their order does not matter: the energies are differences of a
 * running sum, group[ i ] being that of the samples before i. */
static OPUS_INLINE void pe_stage2( silk_float C[][ ( PE_MAX_LAG >> 1 ) + 5 ], const silk_float frame[],
    const opus_int16 d_comp[], const opus_int length_d_comp, const opus_int nb_subfr, const opus_int whole )
{
    enum { SF = PE_SUBFR_LENGTH_MS * 8, MEM = PE_LTP_MEM_LENGTH_MS * 8 };
    double x[ PE_MAX_FRAME_LENGTH_MS * 8 + 4 ], group[ PE_MAX_FRAME_LENGTH_MS * 8 + 6 ];
    double cross[ ( PE_MAX_LAG >> 1 ) + 8 ];
    const opus_int length = MEM + nb_subfr * SF;
    opus_int i, j, k, m, o, run;

    if( length_d_comp <= 0 ) return;
    ip_to_double( x, frame, length );
    for( i = length; i < length + 4; i++ ) x[ i ] = 0;
    /* the largest lag comes first in memory */
    i = MEM - d_comp[ length_d_comp - 1 ];
    if( whole ) {
        const float64x2_t zero = vdupq_n_f64( 0 );
        float64x2_t sum = zero;
        for( ; i < length; i += 4 ) {
            const float64x2_t a = vld1q_f64( &x[ i ] ), b = vld1q_f64( &x[ i + 2 ] );
            const float64x2_t a2 = vmulq_f64( a, a ), b2 = vmulq_f64( b, b );
            const float64x2_t a3 = vpaddq_f64( a2, a2 );
            /* before i and i + 1, before i + 2 and i + 3 */
            vst1q_f64( &group[ i ],     vaddq_f64( sum, vextq_f64( zero, a2, 1 ) ) );
            vst1q_f64( &group[ i + 2 ], vaddq_f64( sum, vaddq_f64( a3, vextq_f64( zero, b2, 1 ) ) ) );
            sum = vaddq_f64( sum, vaddq_f64( a3, vpaddq_f64( b2, b2 ) ) );
        }
        vst1q_f64( &group[ i ], sum );
    } else {
        for( ; i < length; i += 2 ) {
            const float64x2_t a = vld1q_f64( &x[ i ] ), b = vld1q_f64( &x[ i + 1 ] ), c = vld1q_f64( &x[ silk_min_int( i + 2, length + 2 ) ] ), d = vld1q_f64( &x[ silk_min_int( i + 3, length + 2 ) ] );
            vst1q_f64( &group[ i ], PE_MADD( PE_MADD( PE_MADD( vmulq_f64( b, b ), a, a ), c, c ), d, d ) );
        }
    }
    for( k = 0; k < nb_subfr; k++ ) {
        const opus_int target = MEM + k * SF;
        double energy_tmp = 0;
        float64x2_t e_tmp;
        if( whole ) energy_tmp = group[ target + SF ] - group[ target ];
        else for( m = 0; m < SF; m += 4 ) energy_tmp += group[ target + m ];
        energy_tmp += 1.0;
        e_tmp = vdupq_n_f64( energy_tmp );
        for( j = 0; j < length_d_comp; j += run ) {
            const opus_int d_first = d_comp[ j ];
            const double *g;
            for( run = 1; j + run < length_d_comp && d_comp[ j + run ] == d_first + run; run++ );
            /* offset o is lag d_first + run - 1 - o */
            ip_offsets( cross, &x[ target ], &x[ target - ( d_first + run - 1 ) ], SF, run );
            g = &group[ target - ( d_first + run - 1 ) ];
            for( o = 0; o < run; o += 2 ) {
                const float64x2_t c = vld1q_f64( &cross[ o ] );
                float64x2_t e = vld1q_f64( &g[ o ] ), r;
                float32x2_t f;
                if( whole ) e = vsubq_f64( vld1q_f64( &g[ o + SF ] ), e );
                else for( m = 4; m < SF; m += 4 ) e = vaddq_f64( e, vld1q_f64( &g[ o + m ] ) );
                r = vdivq_f64( vaddq_f64( c, c ), vaddq_f64( e, e_tmp ) );
                r = vreinterpretq_f64_u64( vandq_u64( vreinterpretq_u64_f64( r ), vcgtzq_f64( c ) ) );
                f = vcvt_f32_f64( r );
                C[ k ][ d_first + run - 1 - o ] = vget_lane_f32( f, 0 );
                if( o + 1 < run ) C[ k ][ d_first + run - 2 - o ] = vget_lane_f32( f, 1 );
            }
        }
    }
}

/* Search of the second stage: for every lag of d_srch[] (increasing) the sum over
 * the subframes of the best contour, and the first contour with it. Neighbouring
 * lags are lanes; the sums are added up in the C's order. */
static OPUS_INLINE void pe_contours( silk_float CCmax[], opus_int32 CBimax[], silk_float C[][ ( PE_MAX_LAG >> 1 ) + 5 ], const opus_int d_srch[], const opus_int n,
    const opus_int8 *Lag_CB_ptr, const opus_int cbk_size, const opus_int nb_cbk_search, const opus_int nb_subfr )
{
    opus_int i, j, k, run;
    for( k = 0; k < n; k += run ) {
        const opus_int d = d_srch[ k ];
        float32x4_t best = vdupq_n_f32( -1000.0f );
        int32x4_t   index = vdupq_n_s32( 0 );
        for( run = 1; run < 4 && k + run < n && d_srch[ k + run ] == d + run; run++ );
        for( j = 0; j < nb_cbk_search; j++ ) {
            /* adding the first one to 0 would only turn a -0 into 0 */
            float32x4_t sum = vld1q_f32( &C[ 0 ][ d + Lag_CB_ptr[ j ] ] );
            uint32x4_t better;
            for( i = 1; i < nb_subfr; i++ ) sum = vaddq_f32( sum, vld1q_f32( &C[ i ][ d + matrix_ptr( Lag_CB_ptr, i, j, cbk_size ) ] ) );
            better = vcgtq_f32( sum, best );
            best  = vbslq_f32( better, sum, best );
            index = vbslq_s32( better, vdupq_n_s32( j ), index );
        }
        /* lanes past the run are written again by the next one */
        vst1q_f32( &CCmax[ k ], best );
        vst1q_s32( &CBimax[ k ], index );
    }
}

/* Third stage: the best contour and lag. Returns the lag and *CBimax, or leaves
 * both if no contour is allowed. The C goes through the lags and for each
 * through the contours, and takes the first of the best. Here the five lags of a
 * contour are lanes, each keeps its first best contour, and the first best lag
 * wins at the end. */
static OPUS_INLINE opus_int pe_stage3( opus_int *CBimax, const silk_float frame[], const opus_int lag, const opus_int start_lag, const opus_int end_lag,
    const opus_int max_lag, const opus_int sf_length, const opus_int nb_subfr, const opus_int complexity, const silk_float contour_bias, int arch )
{
    /* one more than the C: the lanes past the fifth lag */
    silk_float corr[ PE_MAX_NB_SUBFR ][ SCRATCH_SIZE + 1 ], nrg[ PE_MAX_NB_SUBFR ][ SCRATCH_SIZE + 1 ];
    opus_int   lag_low[ PE_MAX_NB_SUBFR ];
    const opus_int8 *Lag_range_ptr, *Lag_CB_ptr;
    const silk_float *target_ptr = &frame[ silk_LSHIFT( sf_length, 2 ) ];
    opus_int   i, j, k, c, nb_cbk_search, cbk_size, lag_new = lag;
    float32x4_t best0 = vdupq_n_f32( -1000.0f ), best1 = best0;
    int32x4_t  bestj0 = vdupq_n_s32( 0 ), bestj1 = bestj0;
    static const int32_t lanes[ 6 ] = { 0, 1, 2, 3, 4, 5 };
    const int32x4_t d0 = vaddq_s32( vld1q_s32( lanes ), vdupq_n_s32( start_lag ) ), d1 = vaddq_s32( d0, vdupq_n_s32( 4 ) );
    float64x2_t energy_tmp;
    silk_float best[ 8 ], CCmax = -1000.0f;
    int32_t    bestj[ 8 ];

    if( nb_subfr == PE_MAX_NB_SUBFR ) {
        Lag_range_ptr = &silk_Lag_range_stage3[ complexity ][ 0 ][ 0 ];
        Lag_CB_ptr    = &silk_CB_lags_stage3[ 0 ][ 0 ];
        nb_cbk_search = silk_nb_cbk_searchs_stage3[ complexity ];
        cbk_size      = PE_NB_CBKS_STAGE3_MAX;
    } else {
        Lag_range_ptr = &silk_Lag_range_stage3_10_ms[ 0 ][ 0 ];
        Lag_CB_ptr    = &silk_CB_lags_stage3_10_ms[ 0 ][ 0 ];
        nb_cbk_search = PE_NB_CBKS_STAGE3_10MS;
        cbk_size      = PE_NB_CBKS_STAGE3_10MS;
    }
    energy_tmp = vdupq_n_f64( silk_energy_FLP( target_ptr, nb_subfr * sf_length ) + 1.0 );

    /* silk_P_Ana_calc_corr_st3() and silk_P_Ana_calc_energy_st3(), without spreading the results over the contours */
    for( k = 0; k < nb_subfr; k++ ) {
        const opus_int low = matrix_ptr( Lag_range_ptr, k, 0, 2 ), n = matrix_ptr( Lag_range_ptr, k, 1, 2 ) - low + 1;
        const silk_float *basis_ptr = target_ptr - ( start_lag + low );
        opus_val32 xcorr[ SCRATCH_SIZE ];
        double energy;
        celt_assert( n <= SCRATCH_SIZE );
        lag_low[ k ] = low;
        celt_pitch_xcorr( target_ptr, basis_ptr - ( n - 1 ), xcorr, sf_length, n, arch );
        for( i = 0; i < n; i++ ) corr[ k ][ i ] = xcorr[ n - 1 - i ];
        energy = silk_energy_FLP( basis_ptr, sf_length ) + 1e-3;
        nrg[ k ][ 0 ] = (silk_float)energy;
        for( i = 1; i < n; i++ ) {
            /* remove part outside new window, add part that comes into window */
            energy -= basis_ptr[ sf_length - i ] * (double)basis_ptr[ sf_length - i ];
            energy += basis_ptr[ -i ] * (double)basis_ptr[ -i ];
            nrg[ k ][ i ] = (silk_float)energy;
        }
        corr[ k ][ n ] = nrg[ k ][ n ] = 0;
        target_ptr += sf_length;
    }

    for( j = 0; j < nb_cbk_search; j++ ) {
        float64x2_t c0, c1, c2, e0 = energy_tmp, e1 = energy_tmp, e2 = energy_tmp;
        const float32x4_t scale = vdupq_n_f32( 1.0f - contour_bias * j );
        /* the C has the first subframe's 20 ms contours here for 10 ms frames too */
        const int32x4_t room = vdupq_n_s32( max_lag - silk_CB_lags_stage3[ 0 ][ j ] );
        float32x4_t v0, v1;
        uint32x4_t better;
        c0 = c1 = c2 = vdupq_n_f64( 0 );
        for( k = 0; k < nb_subfr; k++ ) {
            const opus_int idx = matrix_ptr( Lag_CB_ptr, k, j, cbk_size ) - lag_low[ k ];
            const float32x4_t a = vld1q_f32( &corr[ k ][ idx ] ), b = vld1q_f32( &nrg[ k ][ idx ] );
            c0 = vaddq_f64( c0, vcvt_f64_f32( vget_low_f32( a ) ) );
            c1 = vaddq_f64( c1, vcvt_high_f64_f32( a ) );
            c2 = vaddq_f64( c2, vcvt_f64_f32( vld1_f32( &corr[ k ][ idx + 4 ] ) ) );
            e0 = vaddq_f64( e0, vcvt_f64_f32( vget_low_f32( b ) ) );
            e1 = vaddq_f64( e1, vcvt_high_f64_f32( b ) );
            e2 = vaddq_f64( e2, vcvt_f64_f32( vld1_f32( &nrg[ k ][ idx + 4 ] ) ) );
        }
#define PE_NORM( c, e ) vreinterpretq_f64_u64( vandq_u64( vreinterpretq_u64_f64( vdivq_f64( vaddq_f64( c, c ), e ) ), vcgtzq_f64( c ) ) )
        v0 = vmulq_f32( vcvt_high_f32_f64( vcvt_f32_f64( PE_NORM( c0, e0 ) ), PE_NORM( c1, e1 ) ), scale );
        v1 = vmulq_f32( vcombine_f32( vcvt_f32_f64( PE_NORM( c2, e2 ) ), vdup_n_f32( 0 ) ), scale );
#undef PE_NORM
        better = vandq_u32( vcgtq_f32( v0, best0 ), vcleq_s32( d0, room ) );
        best0  = vbslq_f32( better, v0, best0 );
        bestj0 = vbslq_s32( better, vdupq_n_s32( j ), bestj0 );
        better = vandq_u32( vcgtq_f32( v1, best1 ), vcleq_s32( d1, room ) );
        best1  = vbslq_f32( better, v1, best1 );
        bestj1 = vbslq_s32( better, vdupq_n_s32( j ), bestj1 );
    }
    vst1q_f32( &best[ 0 ], best0 );
    vst1q_f32( &best[ 4 ], best1 );
    vst1q_s32( &bestj[ 0 ], bestj0 );
    vst1q_s32( &bestj[ 4 ], bestj1 );
    for( c = 0; c <= end_lag - start_lag; c++ ) {
        if( best[ c ] > CCmax ) {
            CCmax = best[ c ];
            lag_new = start_lag + c;
            *CBimax = bestj[ c ];
        }
    }
    return lag_new;
}

#endif
