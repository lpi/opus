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

#include "SigProc_FLP.h"
#if defined(OPUS_ARM_NEON_EXACT)
#include <arm_neon.h>
#endif

/* inner product of two silk_float arrays, with result as double */
double silk_inner_product_FLP_c(
    const silk_float    *data1,
    const silk_float    *data2,
    opus_int            dataSize
)
{
    opus_int i;
    double   result;

    /* 4x unrolled loop */
    result = 0.0;
#ifdef OPUS_FAST
    i = 0;
#if defined(OPUS_ARM_NEON_EXACT)
    /* two groups of four per step, each group summed with the fused
       multiply-adds the C compiles to and added to the result in order. */
    for( ; i < dataSize - 7; i += 8 ) {
        const float32x4_t a0 = vld1q_f32( &data1[ i ] ), a1 = vld1q_f32( &data1[ i + 4 ] );
        const float32x4_t b0 = vld1q_f32( &data2[ i ] ), b1 = vld1q_f32( &data2[ i + 4 ] );
        const float32x4_t aa = vtrn1q_f32( a0, a1 ), ab = vtrn2q_f32( a0, a1 ); /* a0 a4 a2 a6, a1 a5 a3 a7 */
        const float32x4_t ba = vtrn1q_f32( b0, b1 ), bb = vtrn2q_f32( b0, b1 );
        float64x2_t s = vmulq_f64( vcvt_f64_f32( vget_low_f32( ab ) ), vcvt_f64_f32( vget_low_f32( bb ) ) );
        s = vfmaq_f64( s, vcvt_f64_f32( vget_low_f32( aa ) ), vcvt_f64_f32( vget_low_f32( ba ) ) );
        s = vfmaq_f64( s, vcvt_high_f64_f32( aa ), vcvt_high_f64_f32( ba ) );
        s = vfmaq_f64( s, vcvt_high_f64_f32( ab ), vcvt_high_f64_f32( bb ) );
        result += vgetq_lane_f64( s, 0 );
        result += vgetq_lane_f64( s, 1 );
    }
#endif
    for( ; i < dataSize - 3; i += 4 ) {
#else
    for( i = 0; i < dataSize - 3; i += 4 ) {
#endif
        result += data1[ i + 0 ] * (double)data2[ i + 0 ] +
                  data1[ i + 1 ] * (double)data2[ i + 1 ] +
                  data1[ i + 2 ] * (double)data2[ i + 2 ] +
                  data1[ i + 3 ] * (double)data2[ i + 3 ];
    }

    /* add any remaining products */
    for( ; i < dataSize; i++ ) {
        result += data1[ i ] * (double)data2[ i ];
    }

    return result;
}
