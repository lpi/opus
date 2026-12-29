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

/* silk_energy_FLP() where only a float made from it is used.
 *
 * It adds its terms one after the other in double. In any other order the sum
 * is a little different, but by how much is known: with n terms >= 0 every sum
 * is off by less than n * 2^-53 of itself, for up to 1000 terms 1.2e-13. So the
 * C's result lies within 1e-12 of a sum in eight lanes. If both ends of that
 * interval round to the same float, that is the C's float. If not, about once
 * in 30000, or with NaN, the C's sum decides.
 *
 * Static, for the files in silk/float that need it.
 */
#ifndef SILK_ENERGY_FLP_NEON_H
#define SILK_ENERGY_FLP_NEON_H

#include <arm_neon.h>
#include "SigProc_FLP.h"

static OPUS_INLINE double energy_any_order( const silk_float x[], const opus_int n )
{
    float64x2_t s0 = vdupq_n_f64( 0 ), s1 = s0, s2 = s0, s3 = s0;
    double r;
    opus_int i;
#define ENERGY_ADD( s, d ) do { const float64x2_t d_ = d; s = vfmaq_f64( s, d_, d_ ); } while( 0 )
    for( i = 0; i < n - 7; i += 8 ) {
        const float32x4_t a = vld1q_f32( &x[ i ] ), b = vld1q_f32( &x[ i + 4 ] );
        ENERGY_ADD( s0, vcvt_f64_f32( vget_low_f32( a ) ) );
        ENERGY_ADD( s1, vcvt_high_f64_f32( a ) );
        ENERGY_ADD( s2, vcvt_f64_f32( vget_low_f32( b ) ) );
        ENERGY_ADD( s3, vcvt_high_f64_f32( b ) );
    }
#undef ENERGY_ADD
    r = vaddvq_f64( vaddq_f64( vaddq_f64( s0, s1 ), vaddq_f64( s2, s3 ) ) );
    for( ; i < n; i++ ) r += x[ i ] * (double)x[ i ];
    return r;
}

/* 1 if every double within 1e-12 of r, relatively, rounds to the same float: *f */
static OPUS_INLINE int energy_rounds( silk_float *f, const double r )
{
    *f = (silk_float)( r * ( 1.0 - 1e-12 ) );
    return *f == (silk_float)( r * ( 1.0 + 1e-12 ) );
}

/* (silk_float)( scale * silk_energy_FLP( x, n ) ), scale >= 0, n <= 1000 */
static OPUS_INLINE silk_float energy_to_float( const silk_float x[], const opus_int n, const double scale )
{
    silk_float f;
    if( energy_rounds( &f, scale * energy_any_order( x, n ) ) ) return f;
    return (silk_float)( scale * silk_energy_FLP( x, n ) );
}

/* (silk_float)( silk_energy_FLP( x, n ) + silk_energy_FLP( y, n ) ), n <= 1000 */
static OPUS_INLINE silk_float energy_to_float_2( const silk_float x[], const silk_float y[], const opus_int n )
{
    silk_float f;
    if( energy_rounds( &f, energy_any_order( x, n ) + energy_any_order( y, n ) ) ) return f;
    return (silk_float)( silk_energy_FLP( x, n ) + silk_energy_FLP( y, n ) );
}

#endif
