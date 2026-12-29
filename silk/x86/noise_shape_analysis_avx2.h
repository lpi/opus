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

/* the per-subframe part of silk_noise_shape_analysis_FLP() for the four subframes of a 20 ms frame at once, one subframe
 * per lane.
 *
 * Every step of it is a recursion that waits for its own last result, so one subframe at a time leaves most of the core idle. The
 * subframes do not depend on each other. Each lane does the C's operations in the C's order: bit-identical results.
 *
 * Included by silk/float/noise_shape_analysis_FLP.c only.
 */
#ifndef SILK_NOISE_SHAPE_ANALYSIS_AVX2_H
#define SILK_NOISE_SHAPE_ANALYSIS_AVX2_H

#include <immintrin.h>

/* Allpass sections per pass, and rows of zeros before and after a block */
#define SHP_SECTIONS 8
#define SHP_ROWS     ( SHP_SECTIONS + SHAPE_LPC_WIN_MAX + SHP_SECTIONS + 2 )

/* The window's factors for samples k .. k+3, as silk_apply_sine_window_FLP() makes them; samples k and k+2 are halved first, as there */
static OPUS_INLINE void shape_window( silk_float w[], const opus_int win_type, const opus_int length )
{
    opus_int   k;
    silk_float freq, c, S0, S1;

    celt_assert( ( length & 3 ) == 0 );
    freq = PI / ( length + 1 );
    c = 2.0f - freq * freq;
    if( win_type < 2 ) {
        S0 = 0.0f;
        S1 = freq;
    } else {
        S0 = 1.0f;
        S1 = 0.5f * c;
    }
    for( k = 0; k < length; k += 4 ) {
        w[ k + 0 ] = S0 + S1;
        w[ k + 1 ] = S1;
        S0 = c * S1 - S0;
        w[ k + 2 ] = S1 + S0;
        w[ k + 3 ] = S0;
        S1 = c * S0 - S1;
    }
}

/* SHP_SECTIONS consecutive allpass sections of the warped autocorrelation. x: the input of the first section, y: the output of the last.
 *
 * In the C, section i of sample n needs section i-1 of sample n and sections i and i+1 of sample n-1. Here step t does section i of
 * sample t-i, so the sections of one step do not wait for each other. C[ i ] still collects its products by increasing n. The zeros
 * around the block add only zeros to it.
 *
 * o[ t & 1 ][ i ]: input of section i at step t, which is the output of section i-1 at step t-1; p[ i ]: warping times the newest of them.
 * The output of section i is state[ i ] + w * state[ i + 1 ] - w * x. Its two products are p[ i + 1 ] and p[ i ], so each is made once. */
static inline __attribute__((always_inline)) void shape_warped_sections(
    __m256d C[], __m256d y[], const __m256d x[], const __m256d in[], const __m256d w, const opus_int length, const opus_int last )
{
    __m256d o0[ SHP_SECTIONS + 1 ], o1[ SHP_SECTIONS + 1 ], p[ SHP_SECTIONS + 1 ];
    __m256d c0, c1, c2, c3, c4, c5, c6, c7, c8;
    opus_int t;

    c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = c8 = _mm256_setzero_pd();
    for( t = 0; t <= SHP_SECTIONS; t++ ) o0[ t ] = o1[ t ] = p[ t ] = _mm256_setzero_pd();
    o0[ 0 ] = x[ 0 ];
    p[ 0 ]  = _mm256_mul_pd( w, x[ 0 ] );
/* section i: a holds the inputs of this step, b those of the last, and gets those of the next */
#define SHP_SECTION( t, i, a, b ) do {                                                          \
        const __m256d s_ = _mm256_sub_pd( _mm256_add_pd( b[ i ], p[ (i) + 1 ] ), p[ i ] );      \
        c##i = _mm256_add_pd( c##i, _mm256_mul_pd( in[ (t) - (i) ], a[ i ] ) );                 \
        b[ (i) + 1 ] = s_;                                                                      \
        p[ (i) + 1 ] = _mm256_mul_pd( w, s_ );                                                  \
    } while( 0 )
#define SHP_STEP( t, a, b ) do {                                                                \
        if( last ) c8 = _mm256_add_pd( c8, _mm256_mul_pd( in[ (t) - 8 ], a[ 8 ] ) );            \
        else       y[ (t) - 8 ] = a[ 8 ];                                                       \
        SHP_SECTION( t, 7, a, b );                                                              \
        SHP_SECTION( t, 6, a, b );                                                              \
        SHP_SECTION( t, 5, a, b );                                                              \
        SHP_SECTION( t, 4, a, b );                                                              \
        SHP_SECTION( t, 3, a, b );                                                              \
        SHP_SECTION( t, 2, a, b );                                                              \
        SHP_SECTION( t, 1, a, b );                                                              \
        SHP_SECTION( t, 0, a, b );                                                              \
        b[ 0 ] = x[ (t) + 1 ];                                                                  \
        p[ 0 ] = _mm256_mul_pd( w, b[ 0 ] );                                                    \
    } while( 0 )
    for( t = 0; t < length + SHP_SECTIONS; t += 2 ) {
        SHP_STEP( t,     o0, o1 );
        SHP_STEP( t + 1, o1, o0 );
    }
#undef SHP_STEP
#undef SHP_SECTION
    C[ 0 ] = c0; C[ 1 ] = c1; C[ 2 ] = c2; C[ 3 ] = c3; C[ 4 ] = c4; C[ 5 ] = c5; C[ 6 ] = c6; C[ 7 ] = c7;
    if( last ) C[ 8 ] = c8;
}

/* silk_warped_autocorrelation_FLP(); in: SHP_ROWS rows, the block from row SHP_SECTIONS, zeros around it */
static OPUS_INLINE void shape_warped_autocorrelation(
    __m256d C[ MAX_SHAPE_LPC_ORDER + 1 ], const __m256d in[], const double warping, const opus_int length, const opus_int order )
{
    __m256d y[ SHP_ROWS ];
    const __m256d *x = in;
    const __m256d w = _mm256_set1_pd( warping );
    opus_int i;

    OPUS_CLEAR( &y[ SHP_SECTIONS + length ], SHP_ROWS - SHP_SECTIONS - length );
    for( i = 0; i + SHP_SECTIONS < order; i += SHP_SECTIONS ) {
        shape_warped_sections( &C[ i ], &y[ SHP_SECTIONS ], &x[ SHP_SECTIONS ], &in[ SHP_SECTIONS ], w, length, 0 );
        x = y;
    }
    /* an order of 12 or 20 leaves the last four sections unused */
    shape_warped_sections( &C[ i ], &y[ SHP_SECTIONS ], &x[ SHP_SECTIONS ], &in[ SHP_SECTIONS ], w, length, 1 );
}

/* silk_schur_FLP(); returns the residual energies */
static OPUS_INLINE __m128 shape_schur( __m128 rc[], const __m128 corr[], const opus_int order )
{
    __m256d C0[ MAX_SHAPE_LPC_ORDER + 1 ], C1[ MAX_SHAPE_LPC_ORDER + 1 ];
    const __m256d floor_ = _mm256_set1_pd( 1e-9f ), sign = _mm256_set1_pd( -0.0 );
    opus_int k, n;

    for( k = 0; k <= order; k++ ) {
        C0[ k ] = C1[ k ] = _mm256_cvtps_pd( corr[ k ] );
    }
    for( k = 0; k < order; k++ ) {
        const __m256d r = _mm256_div_pd( _mm256_xor_pd( C0[ k + 1 ], sign ), _mm256_max_pd( C1[ 0 ], floor_ ) );
        rc[ k ] = _mm256_cvtpd_ps( r );
        for( n = 0; n < order - k; n++ ) {
            const __m256d t1 = C0[ n + k + 1 ], t2 = C1[ n ];
            C0[ n + k + 1 ] = _mm256_add_pd( t1, _mm256_mul_pd( t2, r ) );
            C1[ n ]         = _mm256_add_pd( t2, _mm256_mul_pd( t1, r ) );
        }
    }
    return _mm256_cvtpd_ps( C1[ 0 ] );
}

/* silk_k2a_FLP() */
static OPUS_INLINE void shape_k2a( __m128 A[], const __m128 rc[], const opus_int order )
{
    opus_int k, n;
    for( k = 0; k < order; k++ ) {
        const __m128 rck = rc[ k ];
        for( n = 0; n < ( k + 1 ) >> 1; n++ ) {
            const __m128 tmp1 = A[ n ], tmp2 = A[ k - n - 1 ];
            A[ n ]         = _mm_add_ps( tmp1, _mm_mul_ps( tmp2, rck ) );
            A[ k - n - 1 ] = _mm_add_ps( tmp2, _mm_mul_ps( tmp1, rck ) );
        }
        A[ k ] = _mm_xor_ps( rck, _mm_set1_ps( -0.0f ) );
    }
}

/* AR[] and Gains[] of the four subframes; x: start of the first block */
static void shape_analysis_avx2(
    silk_float           AR[ MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER ],
    silk_float           Gains[ MAX_NB_SUBFR ],
    const silk_float     x[],
    const opus_int       subfr_length,
    const opus_int       win_length,
    const opus_int       flat_part,
    const opus_int       order,         /* a multiple of 4 */
    const silk_float     warping,
    const silk_float     BWExp,
    const silk_float     limit
)
{
    __m256d in[ SHP_ROWS ], C[ MAX_SHAPE_LPC_ORDER + 1 ];
    silk_float win[ 2 ][ SHAPE_LPC_WIN_MAX / 2 ], cfac;
    __m128 corr[ MAX_SHAPE_LPC_ORDER + 1 ], rc[ MAX_SHAPE_LPC_ORDER ], A[ MAX_SHAPE_LPC_ORDER ], M[ MAX_SHAPE_LPC_ORDER ], v[ 4 ];
    const __m128 half = _mm_setr_ps( 0.5f, 1.0f, 0.5f, 1.0f ), one = _mm_set1_ps( 1.0f ), sign = _mm_set1_ps( -0.0f );
    const __m128 lambda = _mm_set1_ps( warping ), neg_lambda = _mm_set1_ps( -warping ), bound = _mm_set1_ps( limit );
    __m128 nrg, gain, prev, over;
    opus_int i, k, s, m;
    const opus_int slope_part = ( win_length - flat_part ) / 2;

    /* Window: sine slope, flat part, cosine slope */
    shape_window( win[ 0 ], 1, slope_part );
    shape_window( win[ 1 ], 2, slope_part );
    OPUS_CLEAR( in, SHP_SECTIONS );
    OPUS_CLEAR( &in[ SHP_SECTIONS + win_length ], SHP_ROWS - SHP_SECTIONS - win_length );
    for( k = 0; k < win_length; k += 4 ) {
        for( s = 0; s < 4; s++ ) {
            v[ s ] = _mm_loadu_ps( &x[ s * subfr_length + k ] );
        }
        if( k < slope_part || k >= slope_part + flat_part ) {
            const __m128 f = _mm_loadu_ps( k < slope_part ? &win[ 0 ][ k ] : &win[ 1 ][ k - slope_part - flat_part ] );
            for( s = 0; s < 4; s++ ) {
                v[ s ] = _mm_mul_ps( _mm_mul_ps( v[ s ], half ), f );
            }
        }
        _MM_TRANSPOSE4_PS( v[ 0 ], v[ 1 ], v[ 2 ], v[ 3 ] );
        for( i = 0; i < 4; i++ ) in[ SHP_SECTIONS + k + i ] = _mm256_cvtps_pd( v[ i ] );
    }
    shape_warped_autocorrelation( C, in, warping, win_length, order );
    for( i = 0; i <= order; i++ ) {
        corr[ i ] = _mm256_cvtpd_ps( C[ i ] );
    }

    /* Add white noise, as a fraction of energy */
    corr[ 0 ] = _mm_add_ps( corr[ 0 ], _mm_add_ps( _mm_mul_ps( corr[ 0 ], _mm_set1_ps( SHAPE_WHITE_NOISE_FRACTION ) ), one ) );

    nrg = shape_schur( rc, corr, order );
    shape_k2a( A, rc, order );

    /* The C takes the root of a float in double and rounds to float: for a square root that is always the correctly rounded float root */
    nrg = _mm_sqrt_ps( nrg );

    /* warped_gain() */
    gain = A[ order - 1 ];
    for( i = order - 2; i >= 0; i-- ) {
        gain = _mm_add_ps( _mm_mul_ps( neg_lambda, gain ), A[ i ] );
    }
    gain = _mm_div_ps( one, _mm_sub_ps( one, _mm_mul_ps( neg_lambda, gain ) ) );
    _mm_storeu_ps( Gains, _mm_mul_ps( nrg, gain ) );

    /* silk_bwexpander_FLP() */
    cfac = BWExp;
    for( i = 0; i < order; i++ ) {
        A[ i ] = _mm_mul_ps( A[ i ], _mm_set1_ps( cfac ) );
        cfac *= BWExp;
    }

    /* warped_true2monic_coefs() */
    prev = M[ order - 1 ] = A[ order - 1 ];
    for( i = order - 1; i > 0; i-- ) {
        prev = M[ i - 1 ] = _mm_sub_ps( A[ i - 1 ], _mm_mul_ps( lambda, prev ) );
    }
    gain = _mm_div_ps( _mm_sub_ps( one, _mm_mul_ps( lambda, lambda ) ), _mm_add_ps( one, _mm_mul_ps( lambda, prev ) ) );
    over = _mm_setzero_ps();
    for( i = 0; i < order; i++ ) {
        M[ i ] = _mm_mul_ps( M[ i ], gain );
        over = _mm_or_ps( over, _mm_cmpgt_ps( _mm_andnot_ps( sign, M[ i ] ), bound ) );
    }

    for( i = 0; i < order; i += 4 ) {
        for( k = 0; k < 4; k++ ) v[ k ] = M[ i + k ];
        _MM_TRANSPOSE4_PS( v[ 0 ], v[ 1 ], v[ 2 ], v[ 3 ] );
        for( s = 0; s < 4; s++ ) _mm_storeu_ps( &AR[ s * MAX_SHAPE_LPC_ORDER + i ], v[ s ] );
    }
    m = _mm_movemask_ps( over );
    if( m != 0 ) {
        /* Rare: a coefficient is past the limit. The C does those subframes. */
        silk_float true_[ MAX_SHAPE_LPC_ORDER ][ 4 ];
        for( i = 0; i < order; i++ ) _mm_storeu_ps( true_[ i ], A[ i ] );
        for( s = 0; s < 4; s++ ) {
            if( m >> s & 1 ) {
                for( i = 0; i < order; i++ ) AR[ s * MAX_SHAPE_LPC_ORDER + i ] = true_[ i ][ s ];
                warped_true2monic_coefs( &AR[ s * MAX_SHAPE_LPC_ORDER ], warping, limit, order );
            }
        }
    }
}

#endif
