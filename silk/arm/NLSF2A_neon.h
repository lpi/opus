/* Copyright (c) 2013, Koen Vos. All rights reserved.
   Copyright (c) 2006-2011, Skype Limited. All rights reserved.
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

/* NEON for NLSF2A.c and LPC_fit.c.
   Only included under OPUS_ARM_NEON_EXACT; everything here is static. */
#ifndef SILK_NLSF2A_NEON_H
#define SILK_NLSF2A_NEON_H

#include <arm_neon.h>
#include "SigProc_FIX.h"

/* P and Q of silk_NLSF2A(), coefficients 1 to 8 (coefficient 0 is 1.0). One step multiplies by 1 - c z^-1 + z^-2; the C code works out the
   lower half of the symmetric product only, in place, and so does this: a coefficient depends only on itself and the two below it.
   (c * p + 2^15) >> 16 is vqrdmulhq of c << 13 and p << 2: |c| <= 2^17, and with all |c| <= 2.0 a coefficient that is still to be multiplied
   is at most C(14,7) = 3432 in Q16, so that both fit in 32 bits and nothing saturates. */
static OPUS_INLINE int32x4x2_t find_poly_neon( const opus_int32 *cLSF, opus_int dd )
{
    const int32x4_t one = vsetq_lane_s32( 65536, vdupq_n_s32( 0 ), 3 );
    int32x4_t lo = vsetq_lane_s32( 65536, vsetq_lane_s32( -cLSF[ 0 ], vdupq_n_s32( 0 ), 0 ), 1 ), hi = vdupq_n_s32( 0 );
    int32x4x2_t r;
    opus_int k;
    for( k = 1; k < dd; k++ ) {
        int32x4_t c = vdupq_n_s32( silk_LSHIFT( cLSF[ 2 * k ], 13 ) );
        int32x4_t lo1 = vextq_s32( one, lo, 3 ), lo2 = vextq_s32( one, lo, 2 ), hi1 = vextq_s32( lo, hi, 3 ), hi2 = vextq_s32( lo, hi, 2 );
        lo = vsubq_s32( vaddq_s32( lo, lo2 ), vqrdmulhq_s32( vshlq_n_s32( lo1, 2 ), c ) );
        hi = vsubq_s32( vaddq_s32( hi, hi2 ), vqrdmulhq_s32( vshlq_n_s32( hi1, 2 ), c ) );
    }
    r.val[ 0 ] = lo; r.val[ 1 ] = hi;
    return r;
}

static OPUS_INLINE int32x4_t reverse_neon( int32x4_t x )
{
    x = vrev64q_s32( x );
    return vextq_s32( x, x, 2 );
}

/* a32_QA1 of silk_NLSF2A() */
static OPUS_INLINE void NLSF2A_coefs_neon( opus_int32 *a32_QA1, const opus_int32 *cos_LSF_QA, opus_int d )
{
    const int32x4_t one = vsetq_lane_s32( 65536, vdupq_n_s32( 0 ), 3 );
    int32x4x2_t P = find_poly_neon( &cos_LSF_QA[ 0 ], d >> 1 ), Q = find_poly_neon( &cos_LSF_QA[ 1 ], d >> 1 );
    int32x4_t p0 = vaddq_s32( P.val[ 0 ], vextq_s32( one, P.val[ 0 ], 3 ) ), p1 = vaddq_s32( P.val[ 1 ], vextq_s32( P.val[ 0 ], P.val[ 1 ], 3 ) );
    int32x4_t q0 = vsubq_s32( Q.val[ 0 ], vextq_s32( one, Q.val[ 0 ], 3 ) ), q1 = vsubq_s32( Q.val[ 1 ], vextq_s32( Q.val[ 0 ], Q.val[ 1 ], 3 ) );
    int32x4_t u1 = reverse_neon( vsubq_s32( q1, p1 ) );
    if( d == 16 ) {
        vst1q_s32( &a32_QA1[ 8 ], u1 );
        vst1q_s32( &a32_QA1[ 4 ], vnegq_s32( vaddq_s32( q1, p1 ) ) );
    } else {
        vst1q_lane_s32( &a32_QA1[ 5 ], u1, 3 );
        vst1q_lane_s32( &a32_QA1[ 4 ], vnegq_s32( vaddq_s32( q1, p1 ) ), 0 );
    }
    vst1q_s32( &a32_QA1[ 0 ], vnegq_s32( vaddq_s32( q0, p0 ) ) );
    vst1q_s32( &a32_QA1[ d - 4 ], reverse_neon( vsubq_s32( q0, p0 ) ) );
}

/* The usual case of silk_LPC_fit(): everything fits. Returns 0, with nothing written, if not. d = 10, 16 or any other number >= 4. */
static OPUS_INLINE opus_int LPC_fit_neon( opus_int16 *a_QOUT, const opus_int32 *a_QIN, opus_int shift, opus_int d )
{
    const int32x4_t s = vdupq_n_s32( -shift );
    int32x4_t m = vabsq_s32( vld1q_s32( &a_QIN[ d - 4 ] ) );
    int16x4_t last = vmovn_s32( vrshlq_s32( vld1q_s32( &a_QIN[ d - 4 ] ), s ) );
    opus_int k;
    for( k = 0; k < d - 4; k += 4 ) m = vmaxq_s32( m, vabsq_s32( vld1q_s32( &a_QIN[ k ] ) ) );
    if( vmaxvq_s32( vrshlq_s32( m, s ) ) > silk_int16_MAX ) return 0;
    for( k = 0; k < d - 4; k += 4 ) vst1_s16( &a_QOUT[ k ], vmovn_s32( vrshlq_s32( vld1q_s32( &a_QIN[ k ] ), s ) ) );
    vst1_s16( &a_QOUT[ d - 4 ], last );
    return 1;
}

#endif
