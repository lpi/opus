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

/* the per-subframe part of silk_noise_shape_analysis_FLP() for the
 * four subframes of a 20 ms frame at once, one subframe per lane.
 *
 * Every step of it is a recursion that waits for its own last result, so one
 * subframe at a time leaves most of the core idle. The subframes do not depend
 * on each other. Each lane does the C's operations in the C's order, with the
 * multiply-adds fused where the compiled C fuses them: bit-identical results.
 *
 * Included by silk/float/noise_shape_analysis_FLP.c only.
 */
#ifndef SILK_NOISE_SHAPE_ANALYSIS_NEON_H
#define SILK_NOISE_SHAPE_ANALYSIS_NEON_H

#include <arm_neon.h>
#include "arm/shape_spectrum_neon.h"

/* Clang always fuses the C's multiply-adds, gcc only when it optimises; an
 * unoptimised gcc build rounds twice, and so does this. */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define SHP_MADD( s, a, b )  vfmaq_f64( s, a, b )
#define SHP_MSUB( s, a, b )  vfmsq_f64( s, a, b )
#define SHP_MADDF( s, a, b ) vfmaq_f32( s, a, b )
#define SHP_MSUBF( s, a, b ) vfmsq_f32( s, a, b )
#else
#define SHP_MADD( s, a, b )  vaddq_f64( s, vmulq_f64( a, b ) )
#define SHP_MSUB( s, a, b )  vsubq_f64( s, vmulq_f64( a, b ) )
#define SHP_MADDF( s, a, b ) vaddq_f32( s, vmulq_f32( a, b ) )
#define SHP_MSUBF( s, a, b ) vsubq_f32( s, vmulq_f32( a, b ) )
#endif

/* Allpass sections per pass; rows of zeros before and after a block: a pass runs
 * at least SHP_SECTIONS steps more than there are samples, and up to 7 past that. */
#define SHP_SECTIONS 8
#define SHP_PAD      SHP_SECTIONS
#define SHP_ROWS     ( SHP_PAD + SHAPE_LPC_WIN_MAX + SHP_SECTIONS + 14 )

static OPUS_INLINE void shape_transpose( float32x4_t v[ 4 ] )
{
    const float32x4_t a = vtrn1q_f32( v[ 0 ], v[ 1 ] ), b = vtrn2q_f32( v[ 0 ], v[ 1 ] );
    const float32x4_t c = vtrn1q_f32( v[ 2 ], v[ 3 ] ), d = vtrn2q_f32( v[ 2 ], v[ 3 ] );
    v[ 0 ] = vreinterpretq_f32_f64( vtrn1q_f64( vreinterpretq_f64_f32( a ), vreinterpretq_f64_f32( c ) ) );
    v[ 1 ] = vreinterpretq_f32_f64( vtrn1q_f64( vreinterpretq_f64_f32( b ), vreinterpretq_f64_f32( d ) ) );
    v[ 2 ] = vreinterpretq_f32_f64( vtrn2q_f64( vreinterpretq_f64_f32( a ), vreinterpretq_f64_f32( c ) ) );
    v[ 3 ] = vreinterpretq_f32_f64( vtrn2q_f64( vreinterpretq_f64_f32( b ), vreinterpretq_f64_f32( d ) ) );
}

/* The window's factors for samples k .. k+3, as silk_apply_sine_window_FLP()
 * makes them. There, samples k and k+2 are halved before the product. Here the
 * factor is: the same, unless the sample is below 2^-125 and not 0. The encoder
 * makes the signal from 16-bit integers and adds 1e-6 or -1e-6 to some, so there
 * are no such samples. */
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
        w[ k + 0 ] = 0.5f * ( S0 + S1 );
        w[ k + 1 ] = S1;
        S0 = c * S1 - S0;
        w[ k + 2 ] = 0.5f * ( S1 + S0 );
        w[ k + 3 ] = S0;
        S1 = c * S0 - S1;
    }
}

/* What shape_window() makes for slopes of 96 samples (16 kHz), with fused multiply-adds */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define SHP_SLOPE 96
static const silk_float shape_window96[ 2 ][ SHP_SLOPE ] = {
    {
        0.0161937773f, 0.0323875546f, 0.0485643446f, 0.0647411346f, 0.0808839649f, 0.0970268026f, 0.113118753f, 0.129210696f,
        0.145234883f, 0.161259055f, 0.177198663f, 0.193138272f, 0.208976597f, 0.224814907f, 0.240535319f, 0.256255716f,
        0.271841705f, 0.287427723f, 0.302863002f, 0.31829825f, 0.333566576f, 0.348834902f, 0.363920271f, 0.379005641f,
        0.393892229f, 0.408778846f, 0.423451066f, 0.438123286f, 0.45256573f, 0.467008173f, 0.481205702f, 0.4954032f,
        0.509340882f, 0.523278594f, 0.536941886f, 0.550605118f, 0.563979626f, 0.577354074f, 0.59042573f, 0.603497446f,
        0.616252661f, 0.629007816f, 0.64143312f, 0.653858423f, 0.665940762f, 0.67802316f, 0.689749956f, 0.701476693f,
        0.71283555f, 0.724194407f, 0.735173464f, 0.74615252f, 0.756740212f, 0.767327964f, 0.777513266f, 0.787698567f,
        0.797470748f, 0.80724293f, 0.81659174f, 0.825940549f, 0.834856153f, 0.843771815f, 0.852244914f, 0.860718012f,
        0.868739724f, 0.876761377f, 0.884323239f, 0.891885102f, 0.898979187f, 0.906073332f, 0.912692249f, 0.919311166f,
        0.925447941f, 0.931584716f, 0.937232912f, 0.942881107f, 0.948034763f, 0.953188479f, 0.957842231f, 0.962496042f,
        0.966645002f, 0.970794022f, 0.974433899f, 0.978073716f, 0.981200576f, 0.984327495f, 0.986938119f, 0.989548802f,
        0.991640449f, 0.993732154f, 0.995302677f, 0.99687314f, 0.997920811f, 0.998968482f, 0.999492228f, 1.00001597f,
    },
    {
        0.99973774f, 0.999475539f, 0.998689115f, 0.997902691f, 0.996592879f, 0.995283127f, 0.993451357f, 0.991619587f,
        0.989267707f, 0.986915886f, 0.984046459f, 0.981176972f, 0.977792919f, 0.974408865f, 0.970513761f, 0.966618657f,
        0.962216616f, 0.957814515f, 0.952910066f, 0.948005676f, 0.942604065f, 0.937202454f, 0.931309342f, 0.925416172f,
        0.9190377f, 0.912659228f, 0.905802131f, 0.898944974f, 0.891616344f, 0.884287775f, 0.876495361f, 0.868703008f,
        0.860455036f, 0.852207065f, 0.843512177f, 0.834817231f, 0.825684488f, 0.816551745f, 0.806990743f, 0.79742974f,
        0.787450552f, 0.777471304f, 0.76708436f, 0.756697357f, 0.745913506f, 0.735129714f, 0.72396034f, 0.712790966f,
        0.701247752f, 0.689704537f, 0.677799582f, 0.665894687f, 0.653640509f, 0.64138639f, 0.628795862f, 0.616205335f,
        0.603291631f, 0.590377927f, 0.577154636f, 0.563931286f, 0.550412178f, 0.536893129f, 0.523092508f, 0.509291828f,
        0.495224059f, 0.481156319f, 0.466836214f, 0.452516109f, 0.437958658f, 0.423401237f, 0.408621728f, 0.39384225f,
        0.378856182f, 0.363870144f, 0.348693252f, 0.333516359f, 0.318164557f, 0.302812755f, 0.287302136f, 0.271791518f,
        0.256138355f, 0.240485191f, 0.224705905f, 0.208926618f, 0.193037748f, 0.177148893f, 0.161167115f, 0.145185351f,
        0.129127443f, 0.113069519f, 0.0969523042f, 0.0808350891f, 0.0646754801f, 0.0485158674f, 0.032330811f, 0.0161457565f,
    },
};
#endif

/* Samples k .. k+3 of the four blocks to double: a has subframes 0 and 1, b has 2 and 3 */
static OPUS_INLINE void shape_store( float64x2_t a[], float64x2_t b[], float32x4_t v[ 4 ] )
{
    const float32x4_t a0 = vzip1q_f32( v[ 0 ], v[ 1 ] ), a1 = vzip2q_f32( v[ 0 ], v[ 1 ] );
    const float32x4_t b0 = vzip1q_f32( v[ 2 ], v[ 3 ] ), b1 = vzip2q_f32( v[ 2 ], v[ 3 ] );
    a[ 0 ] = vcvt_f64_f32( vget_low_f32( a0 ) );
    a[ 1 ] = vcvt_high_f64_f32( a0 );
    a[ 2 ] = vcvt_f64_f32( vget_low_f32( a1 ) );
    a[ 3 ] = vcvt_high_f64_f32( a1 );
    b[ 0 ] = vcvt_f64_f32( vget_low_f32( b0 ) );
    b[ 1 ] = vcvt_high_f64_f32( b0 );
    b[ 2 ] = vcvt_f64_f32( vget_low_f32( b1 ) );
    b[ 3 ] = vcvt_high_f64_f32( b1 );
}

/* SHP_SECTIONS consecutive allpass sections of the warped autocorrelation of
 * two subframes. x: the input of the first section, y: the output of the last.
 *
 * In the C, section i of sample n needs section i-1 of sample n and sections i
 * and i+1 of sample n-1. Here step t does section i of sample t-i, so the
 * sections of one step do not wait for each other and the core's scheduler does
 * not fill up with waiting instructions. C[ i ] still collects its products by
 * increasing n. The zeros around the block add only zeros to it.
 *
 * Between two sections there are the last two outputs of the first one, 15
 * registers in all. The new output of section i replaces the older input of
 * section i, so nothing is moved: the names rotate and are back after 15 steps. */
static inline __attribute__((always_inline)) void shape_warped_sections(
    float64x2_t C[], float64x2_t y[], const float64x2_t x[], const float64x2_t in[],
    const float64x2_t w, const opus_int length, const opus_int last )
{
    const float64x2_t zero = vdupq_n_f64( 0 );
    float64x2_t r0 = zero, r1 = zero, r2 = zero, r3 = zero, r4 = zero, r5 = zero, r6 = zero, r7 = zero;
    float64x2_t r8 = zero, r9 = zero, r10 = zero, r11 = zero, r12 = zero, r13 = zero, r14 = zero;
    float64x2_t c0 = zero, c1 = zero, c2 = zero, c3 = zero, c4 = zero, c5 = zero, c6 = zero, c7 = zero, c8 = zero;
    float64x2_t x0;
    opus_int t;
/* One instruction each, kept in the order written: gcc would move them around
 * and copy half the registers, which costs a sixth of the speed. The operations
 * are those of SHP_MADD() and SHP_MSUB(). */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define SHP_FMLA( s, a, b ) __asm__ __volatile__( "fmla %0.2d, %1.2d, %2.2d" : "+w"( s ) : "w"( a ), "w"( b ) )
#define SHP_FMLS( s, a, b ) __asm__ __volatile__( "fmls %0.2d, %1.2d, %2.2d" : "+w"( s ) : "w"( a ), "w"( b ) )
#define SHP_LOAD( v, m )    __asm__ __volatile__( "ldr %q0, %1" : "=w"( v ) : "m"( m ) )
#else
#define SHP_FMLA( s, a, b ) ( s = SHP_MADD( s, a, b ) )
#define SHP_FMLS( s, a, b ) ( s = SHP_MSUB( s, a, b ) )
#define SHP_LOAD( v, m )    ( v = ( m ) )
#endif
/* Section i: input x, state i in s, state i+1 in u; leaves the output in s.
 * First and second half of the output, and the correlation: */
#define SHP_OUT1( s, u )    SHP_FMLA( s, w, u )
#define SHP_OUT2( s, x )    SHP_FMLS( s, w, x )
#define SHP_CORR( t, i, x ) do { float64x2_t in_; SHP_LOAD( in_, in[ (t) - i ] ); SHP_FMLA( c##i, in_, x ); } while( 0 )
/* The order of a step is the fastest of several hundred on Neoverse-V3: each
 * operation roughly when its input is ready. A step writes only the odd registers
 * and r14, whose old value section 7 reads first; the inputs are the even ones. */
#define SHP_STEP( t, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14 ) do { \
        SHP_OUT1( r13, r14 );                                                 \
        if( last ) SHP_CORR( t, 8, r14 );                                     \
        SHP_OUT1( r9, r10 );                                                  \
        SHP_OUT1( r7, r8 );                                                   \
        SHP_OUT1( r11, r12 );                                                 \
        SHP_OUT2( r13, r12 );                                                 \
        SHP_LOAD( r14, x[ (t) - 1 ] );                                        \
        SHP_OUT1( r5, r6 );                                                   \
        SHP_OUT1( r3, r4 );                                                   \
        SHP_OUT2( r11, r10 );                                                 \
        SHP_OUT1( r14, r0 );                                                  \
        SHP_OUT2( r9, r8 );                                                   \
        SHP_OUT2( r7, r6 );                                                   \
        SHP_OUT1( r1, r2 );                                                   \
        SHP_OUT2( r5, r4 );                                                   \
        SHP_OUT2( r3, r2 );                                                   \
        SHP_OUT2( r1, r0 );                                                   \
        SHP_LOAD( x0, x[ t ] );                                               \
        SHP_OUT2( r14, x0 );                                                  \
        SHP_CORR( t, 0, x0 );                                                 \
        SHP_CORR( t, 1, r0 );                                                 \
        SHP_CORR( t, 2, r2 );                                                 \
        SHP_CORR( t, 3, r4 );                                                 \
        SHP_CORR( t, 4, r6 );                                                 \
        SHP_CORR( t, 5, r8 );                                                 \
        SHP_CORR( t, 6, r10 );                                                \
        SHP_CORR( t, 7, r12 );                                                \
        if( !last ) y[ (t) - 7 ] = r13;                                       \
    } while( 0 )
    for( t = 0; t < length + SHP_SECTIONS; t += 15 ) {
        SHP_STEP( t,      r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9,  r10, r11, r12, r13, r14 );
        SHP_STEP( t + 1,  r14, r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9,  r10, r11, r12, r13 );
        SHP_STEP( t + 2,  r13, r14, r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9,  r10, r11, r12 );
        SHP_STEP( t + 3,  r12, r13, r14, r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9,  r10, r11 );
        SHP_STEP( t + 4,  r11, r12, r13, r14, r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9,  r10 );
        SHP_STEP( t + 5,  r10, r11, r12, r13, r14, r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9 );
        SHP_STEP( t + 6,  r9,  r10, r11, r12, r13, r14, r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8 );
        SHP_STEP( t + 7,  r8,  r9,  r10, r11, r12, r13, r14, r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7 );
        /* a window is a multiple of 60 samples, so the last turn ends here; the rest is for any other length */
        if( t + 8 >= length + SHP_SECTIONS ) break;
        SHP_STEP( t + 8,  r7,  r8,  r9,  r10, r11, r12, r13, r14, r0,  r1,  r2,  r3,  r4,  r5,  r6 );
        SHP_STEP( t + 9,  r6,  r7,  r8,  r9,  r10, r11, r12, r13, r14, r0,  r1,  r2,  r3,  r4,  r5 );
        SHP_STEP( t + 10, r5,  r6,  r7,  r8,  r9,  r10, r11, r12, r13, r14, r0,  r1,  r2,  r3,  r4 );
        SHP_STEP( t + 11, r4,  r5,  r6,  r7,  r8,  r9,  r10, r11, r12, r13, r14, r0,  r1,  r2,  r3 );
        SHP_STEP( t + 12, r3,  r4,  r5,  r6,  r7,  r8,  r9,  r10, r11, r12, r13, r14, r0,  r1,  r2 );
        SHP_STEP( t + 13, r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9,  r10, r11, r12, r13, r14, r0,  r1 );
        SHP_STEP( t + 14, r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9,  r10, r11, r12, r13, r14, r0 );
    }
#undef SHP_STEP
#undef SHP_OUT1
#undef SHP_OUT2
#undef SHP_CORR
    C[ 0 ] = c0; C[ 1 ] = c1; C[ 2 ] = c2; C[ 3 ] = c3; C[ 4 ] = c4; C[ 5 ] = c5; C[ 6 ] = c6; C[ 7 ] = c7;
    if( last ) C[ 8 ] = c8;
}

/* silk_warped_autocorrelation_FLP() of two subframes; in: SHP_ROWS rows, the block from row SHP_PAD, zeros around it */
static OPUS_INLINE void shape_warped_autocorrelation(
    float64x2_t C[ MAX_SHAPE_LPC_ORDER + 1 ], const float64x2_t in[], const double warping, const opus_int length, const opus_int order )
{
    float64x2_t y[ SHP_ROWS ];
    const float64x2_t *x = in;
    const float64x2_t w = vdupq_n_f64( warping );
    opus_int i;

    for( i = SHP_PAD + length; i < SHP_ROWS; i++ ) y[ i ] = vdupq_n_f64( 0 );
    for( i = 0; i + SHP_SECTIONS < order; i += SHP_SECTIONS ) {
        shape_warped_sections( &C[ i ], &y[ SHP_PAD ], &x[ SHP_PAD ], &in[ SHP_PAD ], w, length, 0 );
        x = y;
    }
    /* an order of 20 leaves the last four sections unused */
    shape_warped_sections( &C[ i ], &y[ SHP_PAD ], &x[ SHP_PAD ], &in[ SHP_PAD ], w, length, 1 );
}

/* Step k of silk_k2a_FLP() */
static OPUS_INLINE void shape_k2a_step( float32x4_t A[], const float32x4_t rck, const opus_int k )
{
    opus_int n;
    for( n = 0; n < ( k + 1 ) >> 1; n++ ) {
        const float32x4_t tmp1 = A[ n ], tmp2 = A[ k - n - 1 ];
        A[ n ]         = SHP_MADDF( tmp1, tmp2, rck );
        A[ k - n - 1 ] = SHP_MADDF( tmp2, tmp1, rck );
    }
    A[ k ] = vnegq_f32( rck );
}

/* silk_schur_FLP(), two steps per pass over the arrays; order is even. Step
 * k + 1 needs from step k only the element before and the two that give its
 * reflection coefficient, which are made first. Each pass waits for two
 * divisions, one after the other: silk_k2a_FLP() for the coefficients so far
 * runs meanwhile. Returns the residual energies. */
static OPUS_INLINE float32x4_t shape_schur_k2a( float32x4_t A[], const float32x4_t corr[], const opus_int order )
{
    float64x2_t C0[ MAX_SHAPE_LPC_ORDER + 1 ][ 2 ], C1[ MAX_SHAPE_LPC_ORDER + 1 ][ 2 ];
    const float64x2_t floor = vdupq_n_f64( 1e-9f );
    opus_int k, n, h;

    for( k = 0; k <= order; k++ ) {
        const float32x4_t c = corr[ k ];
        C0[ k ][ 0 ] = C1[ k ][ 0 ] = vcvt_f64_f32( vget_low_f32( c ) );
        C0[ k ][ 1 ] = C1[ k ][ 1 ] = vcvt_high_f64_f32( c );
    }
    for( k = 0; k < order; k += 2 ) {
        float64x2_t (*c0)[ 2 ] = &C0[ k + 1 ];
        float64x2_t r0[ 2 ], r1[ 2 ], y[ 2 ];
        float32x4_t rc0, rc1;
        for( h = 0; h < 2; h++ ) {
            const float64x2_t d = vbslq_f64( vcgtq_f64( C1[ 0 ][ h ], floor ), C1[ 0 ][ h ], floor );
            r0[ h ] = vdivq_f64( vnegq_f64( c0[ 0 ][ h ] ), d );
        }
        for( h = 0; h < 2; h++ ) {
            float64x2_t x;
            y[ h ] = SHP_MADD( C1[ 0 ][ h ], c0[ 0 ][ h ], r0[ h ] );
            x = SHP_MADD( c0[ 1 ][ h ], C1[ 1 ][ h ], r0[ h ] );
            /* not -x: clang would fuse the negation as well, which turns a -0 into 0 */
            r1[ h ] = vdivq_f64( x, vnegq_f64( vbslq_f64( vcgtq_f64( y[ h ], floor ), y[ h ], floor ) ) );
        }
        rc0 = vcvt_high_f32_f64( vcvt_f32_f64( r0[ 0 ] ), r0[ 1 ] );
        rc1 = vcvt_high_f32_f64( vcvt_f32_f64( r1[ 0 ] ), r1[ 1 ] );
        shape_k2a_step( A, rc0, k );
        {
            /* x and before go into two sums each. gcc made four copies per element where one will do:
             * a is loaded twice, and y and b change places from one element to the next. */
            float64x2_t y0 = y[ 0 ], y1 = y[ 1 ], b0, b1;
            const float64x2_t p0 = r0[ 0 ], p1 = r0[ 1 ], q0 = r1[ 0 ], q1 = r1[ 1 ];
#define SHP_SCHUR( n, h, y, b, p, q ) do {                                      \
                float64x2_t a, x, u;                                            \
                SHP_LOAD( a, c0[ (n) + 1 ][ h ] );                              \
                SHP_LOAD( x, c0[ (n) + 1 ][ h ] );                              \
                SHP_LOAD( b, C1[ (n) + 1 ][ h ] );                              \
                SHP_FMLA( x, b, p );                                            \
                SHP_FMLA( b, a, p );                                            \
                u = x;                                                          \
                SHP_FMLA( u, y, q );                                            \
                SHP_FMLA( y, x, q );                                            \
                c0[ (n) + 1 ][ h ] = u;                                         \
                C1[ n ][ h ] = y;                                               \
            } while( 0 )
            /* order - k - 1 is odd */
            for( n = 0; ; n += 2 ) {
                SHP_SCHUR( n, 0, y0, b0, p0, q0 );
                SHP_SCHUR( n, 1, y1, b1, p1, q1 );
                if( n + 1 >= order - k - 1 ) break;
                SHP_SCHUR( n + 1, 0, b0, y0, p0, q0 );
                SHP_SCHUR( n + 1, 1, b1, y1, p1, q1 );
            }
#undef SHP_SCHUR
        }
        shape_k2a_step( A, rc1, k + 1 );
    }
    return vcvt_high_f32_f64( vcvt_f32_f64( C1[ 0 ][ 0 ] ), C1[ 0 ][ 1 ] );
}

#undef SHP_FMLA
#undef SHP_FMLS
#undef SHP_LOAD

/* AR[] and Gains[] of the four subframes; x: start of the first block */
static void shape_analysis_neon(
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
    float64x2_t in[ 2 ][ SHP_ROWS ], C[ 2 ][ MAX_SHAPE_LPC_ORDER + 1 ];
    silk_float win[ 2 ][ SHAPE_LPC_WIN_MAX / 2 ];
    float32x4_t corr[ MAX_SHAPE_LPC_ORDER + 1 ], A[ MAX_SHAPE_LPC_ORDER ], M[ MAX_SHAPE_LPC_ORDER ], v[ 4 ];
    const float32x4_t one = vdupq_n_f32( 1.0f );
    const float32x4_t lambda = vdupq_n_f32( warping ), neg_lambda = vdupq_n_f32( -warping );
    float32x4_t nrg, gain, prev;
    uint32x4_t over;
    silk_float cfac, corr0[ 4 ];
    opus_int i, k, s, certain = 0;
    const opus_int slope_part = ( win_length - flat_part ) / 2;
    const silk_float *up = win[ 0 ], *down = win[ 1 ];

    /* Window: sine slope, flat part, cosine slope */
#ifdef SHP_SLOPE
    if( slope_part == SHP_SLOPE ) {
        up = shape_window96[ 0 ];
        down = shape_window96[ 1 ];
    } else
#endif
    {
        shape_window( win[ 0 ], 1, slope_part );
        shape_window( win[ 1 ], 2, slope_part );
    }
    for( k = 0; k < win_length; k += 4 ) {
        for( s = 0; s < 4; s++ ) {
            v[ s ] = vld1q_f32( &x[ s * subfr_length + k ] );
        }
        if( k < slope_part || k >= slope_part + flat_part ) {
            const float32x4_t f = vld1q_f32( k < slope_part ? &up[ k ] : &down[ k - slope_part - flat_part ] );
            for( s = 0; s < 4; s++ ) {
                v[ s ] = vmulq_f32( v[ s ], f );
            }
        }
        shape_store( &in[ 0 ][ SHP_PAD + k ], &in[ 1 ][ SHP_PAD + k ], v );
    }
    if( win_length == SHS_WIN && order == SHS_ORDER && warping >= 0 && warping <= SHS_WARPING ) {
        float64x2_t *C_[ 2 ] = { C[ 0 ], C[ 1 ] };
        certain = shape_spectrum( C_, &in[ 0 ][ SHP_PAD ], &in[ 1 ][ SHP_PAD ], warping );
    }
    for( s = 0; s < 2; s++ ) {
        if( certain >> s & 1 ) continue;
        for( i = 0; i < SHP_PAD; i++ ) in[ s ][ i ] = vdupq_n_f64( 0 );
        for( i = SHP_PAD + win_length; i < SHP_ROWS; i++ ) in[ s ][ i ] = vdupq_n_f64( 0 );
        shape_warped_autocorrelation( C[ s ], in[ s ], warping, win_length, order );
    }
    for( i = 0; i <= order; i++ ) {
        corr[ i ] = vcvt_high_f32_f64( vcvt_f32_f64( C[ 0 ][ i ] ), C[ 1 ][ i ] );
    }

    /* Add white noise, as a fraction of energy */
    vst1q_f32( corr0, corr[ 0 ] );
    for( s = 0; s < 4; s++ ) {
        corr0[ s ] += corr0[ s ] * SHAPE_WHITE_NOISE_FRACTION + 1.0f;
    }
    corr[ 0 ] = vld1q_f32( corr0 );

    nrg = shape_schur_k2a( A, corr, order );

    /* The C takes the root of a float in double and rounds to float: for a
       square root that is always the correctly rounded float root */
    nrg = vsqrtq_f32( nrg );

    /* warped_gain() */
    gain = A[ order - 1 ];
    for( i = order - 2; i >= 0; i-- ) {
        gain = SHP_MADDF( A[ i ], neg_lambda, gain );
    }
    gain = vdivq_f32( one, SHP_MSUBF( one, neg_lambda, gain ) );
    vst1q_f32( Gains, vmulq_f32( nrg, gain ) );

    /* silk_bwexpander_FLP() */
    cfac = BWExp;
    for( i = 0; i < order; i++ ) {
        A[ i ] = vmulq_n_f32( A[ i ], cfac );
        cfac *= BWExp;
    }

    /* warped_true2monic_coefs() */
    prev = M[ order - 1 ] = A[ order - 1 ];
    for( i = order - 1; i > 0; i-- ) {
        prev = M[ i - 1 ] = SHP_MSUBF( A[ i - 1 ], lambda, prev );
    }
    gain = vdivq_f32( SHP_MSUBF( one, lambda, lambda ), SHP_MADDF( one, lambda, prev ) );
    over = vdupq_n_u32( 0 );
    for( i = 0; i < order; i++ ) {
        M[ i ] = vmulq_f32( M[ i ], gain );
        over = vorrq_u32( over, vcagtq_f32( M[ i ], vdupq_n_f32( limit ) ) );
    }

    for( i = 0; i < order; i += 4 ) {
        for( k = 0; k < 4; k++ ) v[ k ] = M[ i + k ];
        shape_transpose( v );
        for( s = 0; s < 4; s++ ) vst1q_f32( &AR[ s * MAX_SHAPE_LPC_ORDER + i ], v[ s ] );
    }
    if( vmaxvq_u32( over ) != 0 ) {
        /* Rare: a coefficient is past the limit. The C does those subframes. */
        silk_float true_[ MAX_SHAPE_LPC_ORDER ][ 4 ];
        uint32_t o[ 4 ];
        vst1q_u32( o, over );
        for( i = 0; i < order; i++ ) vst1q_f32( true_[ i ], A[ i ] );
        for( s = 0; s < 4; s++ ) {
            if( o[ s ] ) {
                for( i = 0; i < order; i++ ) AR[ s * MAX_SHAPE_LPC_ORDER + i ] = true_[ i ][ s ];
                warped_true2monic_coefs( &AR[ s * MAX_SHAPE_LPC_ORDER ], warping, limit, order );
            }
        }
    }
}

#endif
