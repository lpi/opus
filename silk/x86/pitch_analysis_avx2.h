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

/* the inner loops of silk_pitch_analysis_core_FLP(). Every sum has the C's terms in the C's order and precision, and ties go
 * to the same candidate.
 *
 * Included by silk/float/pitch_analysis_core_FLP.c only.
 */
#ifndef SILK_PITCH_ANALYSIS_AVX2_H
#define SILK_PITCH_ANALYSIS_AVX2_H

#include <immintrin.h>
#include "x86/inner_products_avx2.h"

/* out[ i ] = in[ i ] + in[ i - 1 ] with saturation, as 16 bits in lp[] and as float */
static OPUS_INLINE void pe_lowpass( silk_float out[], opus_int16 lp[], const opus_int16 in[], const opus_int length )
{
    opus_int i;
    celt_assert( ( length & 7 ) == 0 );
    for( i = 0; i < length; i += 8 ) {
        const __m128i a = _mm_loadu_si128( (const __m128i *)&in[ i ] );
        const __m128i b = _mm_adds_epi16( a, i ? _mm_loadu_si128( (const __m128i *)&in[ i - 1 ] ) : _mm_slli_si128( a, 2 ) );
        _mm_storeu_si128( (__m128i *)&lp[ i ], b );
        _mm256_storeu_ps( &out[ i ], _mm256_cvtepi32_ps( _mm256_cvtepi16_epi32( b ) ) );
    }
}

/* First stage, one half of the frame: adds the normalized correlations for the lags min_lag .. max_lag to C[]. The samples are integers,
 * so the C's running sum in double is exact and an integer sum is the same. */
static OPUS_INLINE void pe_stage1( silk_float C[], const opus_int16 target[], const opus_val32 xcorr[],
    const opus_int min_lag, const opus_int max_lag )
{
    enum { SF = PE_SUBFR_LENGTH_MS * 8 };
    opus_int64 normalizer = SF * 4000;
    double n[ ( PE_MAX_LAG_MS - PE_MIN_LAG_MS ) * 4 + 1 ];
    opus_int i, j;
    for( i = 0; i < SF; i++ ) {
        normalizer += target[ i ] * target[ i ] + (opus_int64)( target[ i - min_lag ] * target[ i - min_lag ] );
    }
    n[ 0 ] = (double)normalizer;
    for( i = min_lag + 1; i <= max_lag; i++ ) {
        normalizer += target[ -i ] * target[ -i ] - target[ SF - i ] * target[ SF - i ];
        n[ i - min_lag ] = (double)normalizer;
    }
    for( j = 0; j < max_lag - min_lag - 2; j += 4 ) {
        /* the largest lag comes first in xcorr[] */
        const __m256d c = _mm256_cvtps_pd( _mm_permute_ps( _mm_loadu_ps( &xcorr[ max_lag - min_lag - 3 - j ] ), 0x1B ) );
        const __m128 r = _mm256_cvtpd_ps( _mm256_div_pd( _mm256_add_pd( c, c ), _mm256_loadu_pd( &n[ j ] ) ) );
        _mm_storeu_ps( &C[ min_lag + j ], _mm_add_ps( _mm_loadu_ps( &C[ min_lag + j ] ), r ) );
    }
    for( ; j <= max_lag - min_lag; j++ ) {
        C[ min_lag + j ] += (silk_float)( 2 * (double)xcorr[ max_lag - min_lag - j ] / n[ j ] );
    }
}

/* n at least 8 */
static OPUS_INLINE silk_float pe_max( const silk_float C[], const opus_int n )
{
    __m256 m = _mm256_loadu_ps( &C[ n - 8 ] );
    __m128 h;
    opus_int i;
    for( i = 0; i < n - 8; i += 8 ) m = _mm256_max_ps( m, _mm256_loadu_ps( &C[ i ] ) );
    h = _mm_max_ps( _mm256_castps256_ps128( m ), _mm256_extractf128_ps( m, 1 ) );
    h = _mm_max_ps( h, _mm_movehl_ps( h, h ) );
    return _mm_cvtss_f32( _mm_max_ss( h, _mm_movehdup_ps( h ) ) );
}

/* The K largest values above the threshold, as lags at 8 kHz. They are only marked in a table afterwards, so their order does not matter,
 * and there is nothing to sort unless there are more than K. Returns their number. */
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

/* Second stage: C[ k ][ d ] for the lags in d_comp[] (increasing), from frame[], PE_LTP_MEM_LENGTH_MS + 5 * nb_subfr ms at 8 kHz.
 * An energy adds up groups of four samples. A group only depends on where it starts, so all of them are made once, for all lags and
 * subframes. */
static OPUS_INLINE void pe_stage2( silk_float C[][ ( PE_MAX_LAG >> 1 ) + 5 ], const silk_float frame[],
    const opus_int16 d_comp[], const opus_int length_d_comp, const opus_int nb_subfr )
{
    enum { SF = PE_SUBFR_LENGTH_MS * 8, MEM = PE_LTP_MEM_LENGTH_MS * 8 };
    double x[ PE_MAX_FRAME_LENGTH_MS * 8 + 8 ], group[ PE_MAX_FRAME_LENGTH_MS * 8 + 4 ];
    double cross[ ( PE_MAX_LAG >> 1 ) + 8 ];
    const opus_int length = MEM + nb_subfr * SF;
    opus_int i, j, k, m, o, run;

    if( length_d_comp <= 0 ) return;
    ip_to_double( x, frame, length );
    for( i = length; i < length + 8; i++ ) x[ i ] = 0;
    /* the largest lag comes first in memory */
    for( i = MEM - d_comp[ length_d_comp - 1 ]; i < length; i += 4 ) {
        const __m256d a = _mm256_loadu_pd( &x[ i ] ), b = _mm256_loadu_pd( &x[ i + 1 ] ), c = _mm256_loadu_pd( &x[ i + 2 ] ), d = _mm256_loadu_pd( &x[ i + 3 ] );
        _mm256_storeu_pd( &group[ i ], _mm256_add_pd( _mm256_add_pd( _mm256_add_pd( _mm256_mul_pd( a, a ), _mm256_mul_pd( b, b ) ), _mm256_mul_pd( c, c ) ), _mm256_mul_pd( d, d ) ) );
    }
    for( k = 0; k < nb_subfr; k++ ) {
        const opus_int target = MEM + k * SF;
        double energy_tmp = 0;
        __m256d e_tmp;
        for( m = 0; m < SF; m += 4 ) energy_tmp += group[ target + m ];
        energy_tmp += 1.0;
        e_tmp = _mm256_set1_pd( energy_tmp );
        for( j = 0; j < length_d_comp; j += run ) {
            const opus_int d_first = d_comp[ j ];
            const double *g;
            for( run = 1; j + run < length_d_comp && d_comp[ j + run ] == d_first + run; run++ );
            /* offset o is lag d_first + run - 1 - o */
            ip_offsets( cross, &x[ target ], &x[ target - ( d_first + run - 1 ) ], SF, run );
            g = &group[ target - ( d_first + run - 1 ) ];
            for( o = 0; o < run; o += 4 ) {
                const __m256d c = _mm256_loadu_pd( &cross[ o ] );
                __m256d e = _mm256_loadu_pd( &g[ o ] );
                silk_float *out = &C[ k ][ d_first + run - 4 - o ];
                __m128 f;
                for( m = 4; m < SF; m += 4 ) e = _mm256_add_pd( e, _mm256_loadu_pd( &g[ o + m ] ) );
                e = _mm256_div_pd( _mm256_add_pd( c, c ), _mm256_add_pd( e, e_tmp ) );
                f = _mm_permute_ps( _mm256_cvtpd_ps( _mm256_and_pd( e, _mm256_cmp_pd( c, _mm256_setzero_pd(), _CMP_GT_OQ ) ) ), 0x1B );
                if( o + 4 <= run ) {
                    _mm_storeu_ps( out, f );
                } else if( o + 1 == run ) {
                    _mm_store_ss( &out[ 3 ], _mm_permute_ps( f, 0xFF ) );
                } else {
                    _mm_storeh_pi( (__m64 *)&out[ 2 ], f );
                    if( o + 3 == run ) _mm_store_ss( &out[ 1 ], _mm_movehdup_ps( f ) );
                }
            }
        }
    }
}

/* Third stage: the best contour and lag. Returns the lag and *CBimax, or leaves both if no contour is allowed. The C goes through the
 * lags and for each through the contours, and takes the first of the best. Here the five lags of a contour are lanes, each keeps its
 * first best contour, and the first best lag wins at the end. */
static OPUS_INLINE opus_int pe_stage3( opus_int *CBimax, const silk_float frame[], const opus_int lag, const opus_int start_lag, const opus_int end_lag,
    const opus_int max_lag, const opus_int sf_length, const opus_int nb_subfr, const opus_int complexity, const silk_float contour_bias, int arch )
{
    /* one more than the C: the lane past the fifth lag */
    silk_float corr[ PE_MAX_NB_SUBFR ][ SCRATCH_SIZE + 4 ], nrg[ PE_MAX_NB_SUBFR ][ SCRATCH_SIZE + 4 ];
    opus_int   lag_low[ PE_MAX_NB_SUBFR ];
    const opus_int8 *Lag_range_ptr, *Lag_CB_ptr;
    const silk_float *target_ptr = &frame[ silk_LSHIFT( sf_length, 2 ) ];
    opus_int   i, j, k, c, nb_cbk_search, cbk_size, lag_new = lag;
    __m256  best = _mm256_set1_ps( -1000.0f );
    __m256i bestj = _mm256_setzero_si256();
    const __m256i d = _mm256_add_epi32( _mm256_setr_epi32( 0, 1, 2, 3, 4, 5, 6, 7 ), _mm256_set1_epi32( start_lag ) );
    __m256d energy_tmp;
    silk_float best_[ 8 ], CCmax = -1000.0f;
    opus_int32 bestj_[ 8 ];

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
    energy_tmp = _mm256_set1_pd( silk_energy_FLP( target_ptr, nb_subfr * sf_length ) + 1.0 );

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
        __m256d c0 = _mm256_setzero_pd(), e0 = energy_tmp;
        __m128d c1 = _mm_setzero_pd(), e1 = _mm256_castpd256_pd128( energy_tmp );
        /* the C has the first subframe's 20 ms contours here for 10 ms frames too */
        const __m256i room = _mm256_set1_epi32( max_lag - silk_CB_lags_stage3[ 0 ][ j ] );
        __m256 v, better;
        for( k = 0; k < nb_subfr; k++ ) {
            const opus_int idx = matrix_ptr( Lag_CB_ptr, k, j, cbk_size ) - lag_low[ k ];
            c0 = _mm256_add_pd( c0, _mm256_cvtps_pd( _mm_loadu_ps( &corr[ k ][ idx ] ) ) );
            c1 = _mm_add_pd(    c1, _mm_cvtps_pd( _mm_castsi128_ps( _mm_loadl_epi64( (const __m128i *)&corr[ k ][ idx + 4 ] ) ) ) );
            e0 = _mm256_add_pd( e0, _mm256_cvtps_pd( _mm_loadu_ps( &nrg[ k ][ idx ] ) ) );
            e1 = _mm_add_pd(    e1, _mm_cvtps_pd( _mm_castsi128_ps( _mm_loadl_epi64( (const __m128i *)&nrg[ k ][ idx + 4 ] ) ) ) );
        }
        e0 = _mm256_and_pd( _mm256_div_pd( _mm256_add_pd( c0, c0 ), e0 ), _mm256_cmp_pd( c0, _mm256_setzero_pd(), _CMP_GT_OQ ) );
        e1 = _mm_and_pd(    _mm_div_pd(    _mm_add_pd(    c1, c1 ), e1 ), _mm_cmpgt_pd( c1, _mm_setzero_pd() ) );
        v = _mm256_insertf128_ps( _mm256_castps128_ps256( _mm256_cvtpd_ps( e0 ) ), _mm_cvtpd_ps( e1 ), 1 );
        /* Reduce depending on flatness of contour */
        v = _mm256_mul_ps( v, _mm256_set1_ps( 1.0f - contour_bias * j ) );
        better = _mm256_andnot_ps( _mm256_castsi256_ps( _mm256_cmpgt_epi32( d, room ) ), _mm256_cmp_ps( v, best, _CMP_GT_OQ ) );
        best   = _mm256_blendv_ps( best, v, better );
        bestj  = _mm256_blendv_epi8( bestj, _mm256_set1_epi32( j ), _mm256_castps_si256( better ) );
    }
    _mm256_storeu_ps( best_, best );
    _mm256_storeu_si256( (__m256i *)bestj_, bestj );
    for( c = 0; c <= end_lag - start_lag; c++ ) {
        if( best_[ c ] > CCmax ) {
            CCmax = best_[ c ];
            lag_new = start_lag + c;
            *CBimax = bestj_[ c ];
        }
    }
    return lag_new;
}

#define PE_LAGS8 ( ( PE_MAX_LAG_MS * 8 ) + 1 )

/* silk_log2( lag ) */
static const silk_float pe_log2[ PE_LAGS8 ] = {
    0.f, 0.f, 1.f, 1.5849625f, 2.f, 2.321928f, 2.5849626f, 2.807355f, 3.f, 3.169925f,
    3.321928f, 3.4594316f, 3.5849626f, 3.7004397f, 3.807355f, 3.9068906f, 4.f, 4.087463f, 4.169925f, 4.2479277f,
    4.321928f, 4.3923173f, 4.4594316f, 4.523562f, 4.5849624f, 4.643856f, 4.70044f, 4.7548876f, 4.807355f, 4.857981f,
    4.9068904f, 4.9541965f, 5.f, 5.044394f, 5.087463f, 5.129283f, 5.169925f, 5.2094536f, 5.2479277f, 5.2854023f,
    5.321928f, 5.357552f, 5.3923173f, 5.426265f, 5.4594316f, 5.491853f, 5.523562f, 5.554589f, 5.5849624f, 5.61471f,
    5.643856f, 5.6724253f, 5.70044f, 5.7279205f, 5.7548876f, 5.7813597f, 5.807355f, 5.83289f, 5.857981f, 5.882643f,
    5.9068904f, 5.9307375f, 5.9541965f, 5.97728f, 6.f, 6.022368f, 6.044394f, 6.066089f, 6.087463f, 6.1085243f,
    6.129283f, 6.149747f, 6.169925f, 6.1898246f, 6.2094536f, 6.228819f, 6.2479277f, 6.2667866f, 6.2854023f, 6.3037806f,
    6.321928f, 6.33985f, 6.357552f, 6.3750396f, 6.3923173f, 6.409391f, 6.426265f, 6.4429436f, 6.4594316f, 6.4757333f,
    6.491853f, 6.507795f, 6.523562f, 6.539159f, 6.554589f, 6.5698557f, 6.5849624f, 6.5999126f, 6.61471f, 6.6293564f,
    6.643856f, 6.6582117f, 6.6724253f, 6.6865005f, 6.70044f, 6.7142453f, 6.7279205f, 6.741467f, 6.7548876f, 6.768184f,
    6.7813597f, 6.794416f, 6.807355f, 6.820179f, 6.83289f, 6.84549f, 6.857981f, 6.8703647f, 6.882643f, 6.894818f,
    6.9068904f, 6.9188633f, 6.9307375f, 6.9425144f, 6.9541965f, 6.965784f, 6.97728f, 6.9886847f, 7.f, 7.011227f,
    7.022368f, 7.033423f, 7.044394f, 7.0552826f, 7.066089f, 7.0768156f, 7.087463f, 7.098032f, 7.1085243f, 7.1189413f,
    7.129283f, 7.139551f, 7.149747f, 7.159871f, 7.169925f
};

typedef struct { opus_int n, start[ 8 ], in[ 8 ]; } pe_windows;    /* bit c of in[]: start + c is a candidate */

/* The two convolutions of d_comp[], as sets of lags: bit b is lag min_lag + b. The candidates, n peaks and the lags next to them, come out
 * as up to eight windows of four lags in rising order, and the lags whose correlations they need in d_comp[], whose length is returned. */
static OPUS_INLINE opus_int pe_neighbours( pe_windows *w, opus_int16 *d_comp, const opus_int *peaks, opus_int n, opus_int min_lag, opus_int max_lag )
{
    opus_uint64 p[ 4 ] = { 0 }, q[ 4 ] = { 0 }, r;
    const opus_int last = max_lag - min_lag;                        /* up to 128 */
    opus_int i, b, len = 0;
    for( i = 0; i < n; i++ ) {
        b = peaks[ i ] - min_lag;
        p[ 1 + ( b >> 6 ) ] |= (opus_uint64)1 << ( b & 63 );        /* p[ 0 ] stays empty */
    }
#define PE_SHL( x, i, s ) ( x[ i ] << ( s ) | x[ i - 1 ] >> ( 64 - ( s ) ) )
    for( i = 1; i < 4; i++ ) q[ i ] = p[ i ] | PE_SHL( p, i, 1 ) | PE_SHL( p, i, 2 );
    for( i = 1; i < 4; i++ ) {
        r = q[ i ] | PE_SHL( q, i, 1 ) | PE_SHL( q, i, 2 ) | PE_SHL( q, i, 3 );
        b = last + 3 - 64 * ( i - 1 );                              /* the last one that counts */
        if( b < 63 ) r = b < 0 ? 0 : _bzhi_u64( r, b + 1 );
        for( ; r; r = _blsr_u64( r ) ) d_comp[ len++ ] = (opus_int16)( min_lag + 64 * ( i - 1 ) + (opus_int)_tzcnt_u64( r ) - 2 );
    }
#undef PE_SHL
    /* the candidates are one lag lower than q says */
    w->n = 0;
    for( i = -1; ; ) {
        opus_int from = i + 1, word, bits;                          /* bit of q to go on from */
        from = from < 1 ? 1 : from;
        if( from > last + 1 ) break;
        word = from >> 6;
        r = q[ 1 + word ] >> ( from & 63 ) << ( from & 63 );
        while( !r && ++word < 3 ) r = q[ 1 + word ];
        if( !r ) break;
        b = 64 * word + (opus_int)_tzcnt_u64( r );
        if( b > last + 1 ) break;
        b = silk_min_int( b, last + 1 - 3 );                        /* the window ends with max_lag at most */
        r = q[ 1 + ( b >> 6 ) ] >> ( b & 63 );
        if( ( b & 63 ) > 60 && b >> 6 < 2 ) r |= q[ 2 + ( b >> 6 ) ] << ( 64 - ( b & 63 ) );
        bits = (opus_int)( r & 15 );
        if( b < from ) bits &= 15 << ( from - b );                  /* those were in the window before */
        w->start[ w->n ] = min_lag + b - 1;
        w->in[ w->n++ ]  = bits;
        i = b + 3;
    }
    return len;
}

/* The second stage's choice among the candidates: returns the lag or -1. min_corr: what an unbiased correlation has to exceed */
static OPUS_INLINE opus_int pe_choose( silk_float *CCmax, opus_int *CBimax, silk_float C[ PE_MAX_NB_SUBFR ][ ( PE_MAX_LAG >> 1 ) + 5 ], const pe_windows *w,
    const opus_int8 *Lag_CB_ptr, opus_int cbk_size, opus_int nb_cbk_search, opus_int nb_subfr, opus_int prevLag, silk_float prevLag_log2, silk_float LTPCorr, silk_float min_corr )
{
    silk_float cc[ 8 ][ 4 ], bias[ 8 ][ 4 ];
    opus_int32 cb[ 8 ][ 4 ];
    const __m256i bit = _mm256_setr_epi32( 1, 2, 4, 8, 1, 2, 4, 8 );
    __m256 top = _mm256_set1_ps( -1000.0f );
    opus_int g, i, j;
    unsigned at;
    for( g = 0; g < w->n; g += 2 ) {
        const opus_int h = g + 1 < w->n ? g + 1 : g, a = w->start[ g ], b = w->start[ h ];
        const __m256i in = _mm256_and_si256( bit, _mm256_setr_m128i( _mm_set1_epi32( w->in[ g ] ), _mm_set1_epi32( h > g ? w->in[ h ] : 0 ) ) );
        const __m256 lg = _mm256_insertf128_ps( _mm256_castps128_ps256( _mm_loadu_ps( &pe_log2[ a ] ) ), _mm_loadu_ps( &pe_log2[ b ] ), 1 );
        __m256 best = _mm256_set1_ps( -1000.0f ), v, d;
        __m256i arg = _mm256_setzero_si256();
        for( j = 0; j < nb_cbk_search; j++ ) {
            __m256 s = _mm256_setzero_ps(), m;
            for( i = 0; i < nb_subfr; i++ ) {
                const silk_float *c = &C[ i ][ matrix_ptr( Lag_CB_ptr, i, j, cbk_size ) ];
                s = _mm256_add_ps( s, _mm256_insertf128_ps( _mm256_castps128_ps256( _mm_loadu_ps( c + a ) ), _mm_loadu_ps( c + b ), 1 ) );
            }
            m    = _mm256_cmp_ps( s, best, _CMP_GT_OQ );
            best = _mm256_blendv_ps( best, s, m );
            arg  = _mm256_blendv_epi8( arg, _mm256_set1_epi32( j ), _mm256_castps_si256( m ) );
        }
        /* Bias towards shorter lags */
        v = _mm256_sub_ps( best, _mm256_mul_ps( _mm256_set1_ps( PE_SHORTLAG_BIAS * nb_subfr ), lg ) );
        /* Bias towards previous lag */
        if( prevLag > 0 ) {
            d = _mm256_sub_ps( lg, _mm256_set1_ps( prevLag_log2 ) );
            d = _mm256_mul_ps( d, d );
            v = _mm256_sub_ps( v, _mm256_div_ps( _mm256_mul_ps( _mm256_set1_ps( PE_PREVLAG_BIAS * nb_subfr * LTPCorr ), d ), _mm256_add_ps( d, _mm256_set1_ps( 0.5f ) ) ) );
        }
        d = _mm256_and_ps( _mm256_castsi256_ps( _mm256_cmpeq_epi32( in, bit ) ), _mm256_cmp_ps( best, _mm256_set1_ps( min_corr ), _CMP_GT_OQ ) );
        v = _mm256_blendv_ps( _mm256_set1_ps( -1000.0f ), v, d );
        top = _mm256_max_ps( top, v );
        _mm256_storeu_ps( cc[ g ], best );
        _mm256_storeu_ps( bias[ g ], v );
        _mm256_storeu_si256( (__m256i *)cb[ g ], arg );
    }
    top = _mm256_max_ps( top, _mm256_permute2f128_ps( top, top, 1 ) );
    top = _mm256_max_ps( top, _mm256_permute_ps( top, 0x4E ) );
    top = _mm256_max_ps( top, _mm256_permute_ps( top, 0xB1 ) );
    if( !( _mm256_cvtss_f32( top ) > -1000.0f ) ) return -1;
    for( at = 0, g = 0; g < w->n; g += 2 ) at |= (unsigned)_mm256_movemask_ps( _mm256_cmp_ps( _mm256_loadu_ps( bias[ g ] ), top, _CMP_EQ_OQ ) ) << ( 4 * g );
    i = (opus_int)_tzcnt_u32( at );     /* the first of equals */
    *CCmax  = cc[ 0 ][ i ];
    *CBimax = cb[ 0 ][ i ];
    return w->start[ i >> 2 ] + ( i & 3 );
}

#endif
