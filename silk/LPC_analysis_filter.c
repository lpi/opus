/***********************************************************************
Copyright (c) 2006-2011, Skype Limited. All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
- Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
- Neither the name of Internet Society, IETF or IETF Trust, nor the
names of specific contributors, may be used to endorse or promote
products derived from this software without specific prior written
permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
***********************************************************************/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "SigProc_FIX.h"
#include "celt_lpc.h"
#ifdef OPUS_ARM_NEON_EXACT
#include <arm_neon.h>
#elif defined(OPUS_X86_COPY_AVX2)
#include "x86/decoder_avx2.h"
#endif

/*******************************************/
/* LPC analysis filter                     */
/* NB! State is kept internally and the    */
/* filter always starts with zero state    */
/* first d output samples are set to zero  */
/*******************************************/

/* OPT: Using celt_fir() for this function should be faster, but it may cause
   integer overflows in intermediate values (not final results), which the
   current implementation silences by casting to unsigned. Enabling
   this should be safe in pretty much all cases, even though it is not technically
   C89-compliant. */
#define USE_CELT_FIR 0

void silk_LPC_analysis_filter(
    opus_int16                  *out,               /* O    Output signal                                               */
    const opus_int16            *in,                /* I    Input signal                                                */
    const opus_int16            *B,                 /* I    MA prediction coefficients, Q12 [order]                     */
    const opus_int32            len,                /* I    Signal length                                               */
    const opus_int32            d,                  /* I    Filter order                                                */
    int                         arch                /* I    Run-time architecture                                       */
)
{
    opus_int   j;
#if defined(FIXED_POINT) && USE_CELT_FIR
    opus_int16 num[SILK_MAX_ORDER_LPC];
#else
    int ix;
    opus_int32       out32_Q12, out32;
    const opus_int16 *in_ptr;
#endif

    celt_assert( d >= 6 );
    celt_assert( (d & 1) == 0 );
    celt_assert( d <= len );

#if defined(FIXED_POINT) && USE_CELT_FIR
    celt_assert( d <= SILK_MAX_ORDER_LPC );
    for ( j = 0; j < d; j++ ) {
        num[ j ] = -B[ j ];
    }
    celt_fir( in + d, num, out + d, len - d, d, arch );
    for ( j = 0; j < d; j++ ) {
        out[ j ] = 0;
    }
#else
    (void)arch;
#ifdef OPUS_FAST
    ix = d;
#ifdef OPUS_ARM_NEON_EXACT /* eight samples at a time, the last eight once more in part;
                               the sums wrap as below, and the narrowing rounds and saturates once */
    if( ( d == 16 || d == 10 ) && len - d >= 8 ) {
        int16x8_t b0 = vld1q_s16( B ), b1 = vdupq_n_s16( 0 );
        if( d == 16 ) {
            b1 = vld1q_s16( B + 8 );
        } else {
            b1 = vsetq_lane_s16( B[ 8 ], b1, 0 );
            b1 = vsetq_lane_s16( B[ 9 ], b1, 1 );
        }
        for( ; ix < len; ix += 8 ) {
            const int16_t *p = &in[ ix = silk_min( ix, len - 8 ) ];
            int16x8_t x = vld1q_s16( p );
            int32x4_t lo = vshll_n_s16( vget_low_s16( x ), 12 ), hi = vshll_high_n_s16( x, 12 );
#define SILK_TAP( k, b, l ) x = vld1q_s16( p - ( k ) ); lo = vmlsl_laneq_s16( lo, vget_low_s16( x ), b, l ); hi = vmlsl_high_laneq_s16( hi, x, b, l )
            SILK_TAP( 1, b0, 0 ); SILK_TAP( 2, b0, 1 ); SILK_TAP( 3, b0, 2 ); SILK_TAP( 4, b0, 3 );
            SILK_TAP( 5, b0, 4 ); SILK_TAP( 6, b0, 5 ); SILK_TAP( 7, b0, 6 ); SILK_TAP( 8, b0, 7 );
            SILK_TAP( 9, b1, 0 ); SILK_TAP( 10, b1, 1 );
            if( d == 16 ) {
                SILK_TAP( 11, b1, 2 ); SILK_TAP( 12, b1, 3 ); SILK_TAP( 13, b1, 4 );
                SILK_TAP( 14, b1, 5 ); SILK_TAP( 15, b1, 6 ); SILK_TAP( 16, b1, 7 );
            }
#undef SILK_TAP
            vst1q_s16( &out[ ix ], vqrshrn_high_n_s32( vqrshrn_n_s32( lo, 12 ), hi, 12 ) );
        }
    }
#elif defined(OPUS_X86_COPY_AVX2)
    if( len - d >= 16 ) {
        if( d == 16 ) {
            silk_LPC_filter_kernel_avx2( out, in, B, len, 16 );
        } else {
            silk_LPC_filter_kernel_avx2( out, in, B, len, d );
        }
        ix = len;
    }
#endif
    for( ; ix < len; ix++ ) {
#else
    for( ix = d; ix < len; ix++ ) {
#endif
        in_ptr = &in[ ix - 1 ];

        out32_Q12 = silk_SMULBB( in_ptr[  0 ], B[ 0 ] );
        /* Allowing wrap around so that two wraps can cancel each other. The rare
           cases where the result wraps around can only be triggered by invalid streams*/
        out32_Q12 = silk_SMLABB_ovflw( out32_Q12, in_ptr[ -1 ], B[ 1 ] );
        out32_Q12 = silk_SMLABB_ovflw( out32_Q12, in_ptr[ -2 ], B[ 2 ] );
        out32_Q12 = silk_SMLABB_ovflw( out32_Q12, in_ptr[ -3 ], B[ 3 ] );
        out32_Q12 = silk_SMLABB_ovflw( out32_Q12, in_ptr[ -4 ], B[ 4 ] );
        out32_Q12 = silk_SMLABB_ovflw( out32_Q12, in_ptr[ -5 ], B[ 5 ] );
        for( j = 6; j < d; j += 2 ) {
            out32_Q12 = silk_SMLABB_ovflw( out32_Q12, in_ptr[ -j     ], B[ j     ] );
            out32_Q12 = silk_SMLABB_ovflw( out32_Q12, in_ptr[ -j - 1 ], B[ j + 1 ] );
        }

        /* Subtract prediction */
        out32_Q12 = silk_SUB32_ovflw( silk_LSHIFT( (opus_int32)in_ptr[ 1 ], 12 ), out32_Q12 );

        /* Scale to Q0 */
        out32 = silk_RSHIFT_ROUND( out32_Q12, 12 );

        /* Saturate output */
        out[ ix ] = (opus_int16)silk_SAT16( out32 );
    }

    /* Set first d output samples to zero */
    silk_memset( out, 0, d * sizeof( opus_int16 ) );
#endif
}
