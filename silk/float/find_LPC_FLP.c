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

#include "define.h"
#include "main_FLP.h"
#include "tuning_parameters.h"
#if defined(OPUS_ARM_NEON_EXACT)
#include "arm/burg_modified_neon.h"
#include "arm/energy_FLP_neon.h"
#include "arm/NLSF2A_four_neon.h"
#include "arm/interpolation_search_neon.h"
#elif defined(OPUS_X86_COPY_AVX2)
#include "x86/burg_avx2.h"
#include "x86/NLSF2A_avx2.h"
#endif

/* LPC analysis */
void silk_find_LPC_FLP(
    silk_encoder_state              *psEncC,                            /* I/O  Encoder state                               */
    opus_int16                      NLSF_Q15[],                         /* O    NLSFs                                       */
    const silk_float                x[],                                /* I    Input signal                                */
    const silk_float                minInvGain,                         /* I    Inverse of max prediction gain              */
    int                             arch
)
{
    opus_int    k, subfr_length;
    silk_float  a[ MAX_LPC_ORDER ];

    /* Used only for NLSF interpolation */
    silk_float  res_nrg, res_nrg_2nd, res_nrg_interp;
    opus_int16  NLSF0_Q15[ MAX_LPC_ORDER ];
    silk_float  a_tmp[ MAX_LPC_ORDER ];
    silk_float  LPC_res[ MAX_FRAME_LENGTH + MAX_NB_SUBFR * MAX_LPC_ORDER ];

    subfr_length = psEncC->subfr_length + psEncC->predictLPCOrder;

    /* Default: No interpolation */
#ifdef OPUS_FAST
    psEncC->indices.NLSFInterpCoef_Q2 = 4;

#if defined(OPUS_ARM_NEON_EXACT)
    /* both calls of silk_burg_modified_FLP() at once, with the same correlations */
    burg_input burg;
    silk_float burg_nrg[ 2 ], a_four[ MAX_LPC_ORDER ][ 4 ];
    opus_uint32 a_done[ 4 ];
    const opus_int interpolate = psEncC->useInterpolatedNLSFs && !psEncC->first_frame_after_reset && psEncC->nb_subfr == MAX_NB_SUBFR;
    burg_prepare( &burg, x, subfr_length, psEncC->nb_subfr, psEncC->predictLPCOrder );
    if( interpolate ) {
        burg_modified_two_neon( burg_nrg, a, a_tmp, &burg, minInvGain );
        res_nrg = burg_nrg[ 0 ];
    } else {
        res_nrg = burg_modified_neon( a, &burg, minInvGain, psEncC->nb_subfr );
    }
#else
#ifdef OPUS_X86_COPY_AVX2
    /* the second call uses the correlations of the first */
    burg_input burg;
    burg_prepare( &burg, x, subfr_length, psEncC->nb_subfr, psEncC->predictLPCOrder );
#define BURG( A, first, nb ) burg_modified_avx2_kernel( A, &burg, minInvGain, first, nb, 1e-1 )
#else
#define BURG( A, first, nb ) silk_burg_modified_FLP( A, x + ( first ) * subfr_length, minInvGain, subfr_length, nb, psEncC->predictLPCOrder, arch )
#endif

#ifdef OPUS_X86_COPY_AVX2
    /* both calls at once */
    const opus_int both = psEncC->useInterpolatedNLSFs && !psEncC->first_frame_after_reset && psEncC->nb_subfr == MAX_NB_SUBFR;
    silk_float nrg[ 2 ];
    if( both ) {
        silk_float *const A[ 2 ] = { a, a_tmp };
        burg_modified_avx2_pair( A, nrg, &burg, minInvGain, 1e-1 );
        res_nrg = nrg[ 0 ];
    } else
#endif
    /* Burg AR analysis for the full frame */
    res_nrg = BURG( a, 0, psEncC->nb_subfr );
#endif

    if( psEncC->useInterpolatedNLSFs && !psEncC->first_frame_after_reset && psEncC->nb_subfr == MAX_NB_SUBFR ) {
#else
    psEncC->indices.NLSFInterpCoef_Q2 = 4;

    /* Burg AR analysis for the full frame */
    res_nrg = silk_burg_modified_FLP( a, x, minInvGain, subfr_length, psEncC->nb_subfr, psEncC->predictLPCOrder, arch );

    if( psEncC->useInterpolatedNLSFs && !psEncC->first_frame_after_reset && psEncC->nb_subfr == MAX_NB_SUBFR ) {
#endif
        /* Optimal solution for last 10 ms; subtract residual energy here, as that's easier than        */
        /* adding it to the residual energy of the first 10 ms in each iteration of the search below    */
#if defined(OPUS_ARM_NEON_EXACT)
        res_nrg -= burg_nrg[ 1 ];
#elif defined(OPUS_X86_COPY_AVX2)
        res_nrg -= nrg[ 1 ];
#else
#ifdef OPUS_FAST
        res_nrg -= BURG( a_tmp, MAX_NB_SUBFR / 2, MAX_NB_SUBFR / 2 );
#else
        res_nrg -= silk_burg_modified_FLP( a_tmp, x + ( MAX_NB_SUBFR / 2 ) * subfr_length, minInvGain, subfr_length, MAX_NB_SUBFR / 2, psEncC->predictLPCOrder, arch );
#endif
#endif

        /* Convert to NLSFs */
        silk_A2NLSF_FLP( NLSF_Q15, a_tmp, psEncC->predictLPCOrder );

        /* Search over interpolation indices to find the one with lowest residual energy */
#ifdef OPUS_FAST
        res_nrg_2nd = silk_float_MAX;
#if defined(OPUS_ARM_NEON_EXACT)
        /* the coefficients of all four, in lanes 0 .. 3 for k = 0 .. 3, and the search with them.
         * The loop below is for the few cases that are too close to tell. */
        k = 3;
        {
            static const opus_int32 k_[ 4 ] = { 0, 1, 2, 3 };
            int32x4_t NLSF_[ MAX_LPC_ORDER ], a_Q12[ MAX_LPC_ORDER ];
            opus_int i, found;
            for( i = 0; i < psEncC->predictLPCOrder; i++ ) {
                const opus_int32 x0 = psEncC->prev_NLSFq_Q15[ i ];
                NLSF_[ i ] = vsraq_n_s32( vdupq_n_s32( x0 ), vmulq_n_s32( vld1q_s32( k_ ), NLSF_Q15[ i ] - x0 ), 2 );
            }
            found = isf_search( a_Q12, a_done, &burg, NLSF_, res_nrg );
            if( found >= 0 ) {
                psEncC->indices.NLSFInterpCoef_Q2 = (opus_int8)found;
                k = -1;
            } else {
                for( i = 0; i < psEncC->predictLPCOrder; i++ ) {
                    vst1q_f32( a_four[ i ], vmulq_n_f32( vcvtq_f32_s32( a_Q12[ i ] ), 1.0f / 4096.0f ) );
                }
            }
        }
#else
        k = 3;
#endif
#ifdef OPUS_X86_COPY_AVX2
        /* the filters for all four at once */
        silk_float a_int[ 4 ][ MAX_LPC_ORDER ];
        const opus_int done = nlsf2a_four( a_int, psEncC->prev_NLSFq_Q15, NLSF_Q15, psEncC->predictLPCOrder );
        /* and the energies of a filter's two halves; those of the first two filters, which are always looked at, in one go */
        silk_float LPC_res2[ MAX_FRAME_LENGTH + MAX_NB_SUBFR * MAX_LPC_ORDER ];
        const opus_int order = psEncC->predictLPCOrder, first2 = ( done & 3 ) == 3;
        const silk_float *const block[ 4 ] = { LPC_res + order, LPC_res + order + subfr_length, first2 ? LPC_res2 + order : LPC_res + order,
            first2 ? LPC_res2 + order + subfr_length : LPC_res + order + subfr_length };
        double energy[ 4 ];
#endif
        for( ; k >= 0; k-- ) {
#if defined(OPUS_ARM_NEON_EXACT)
            if( a_done[ k ] ) {
                opus_int i;
                for( i = 0; i < psEncC->predictLPCOrder; i++ ) a_tmp[ i ] = a_four[ i ][ k ];
            } else
#elif defined(OPUS_X86_COPY_AVX2)
            const silk_float *const a_k = done >> ( 3 - k ) & 1 ? a_int[ 3 - k ] : a_tmp;
            if( a_k == a_tmp )
#endif
            {
#else
        res_nrg_2nd = silk_float_MAX;
        for( k = 3; k >= 0; k-- ) {
#endif
            /* Interpolate NLSFs for first half */
            silk_interpolate( NLSF0_Q15, psEncC->prev_NLSFq_Q15, NLSF_Q15, k, psEncC->predictLPCOrder );

            /* Convert to LPC for residual energy evaluation */
            silk_NLSF2A_FLP( a_tmp, NLSF0_Q15, psEncC->predictLPCOrder, psEncC->arch );
#ifdef OPUS_FAST
            }
#endif

            /* Calculate residual energy with LSF interpolation */
#ifdef OPUS_X86_COPY_AVX2
            if( !first2 || k != 2 ) {
                silk_LPC_analysis_filter_FLP( LPC_res, a_k, x, 2 * subfr_length, order );
                if( first2 && k == 3 ) silk_LPC_analysis_filter_FLP( LPC_res2, a_int[ 1 ], x, 2 * subfr_length, order );
                ip_energy4( energy, block, subfr_length - order );
            }
            res_nrg_interp = (silk_float)( first2 && k == 2 ? energy[ 2 ] + energy[ 3 ] : energy[ 0 ] + energy[ 1 ] );
#elif defined(OPUS_ARM_NEON_EXACT)
            silk_LPC_analysis_filter_FLP( LPC_res, a_tmp, x, 2 * subfr_length, psEncC->predictLPCOrder );
            res_nrg_interp = energy_to_float_2( LPC_res + psEncC->predictLPCOrder,
                LPC_res + psEncC->predictLPCOrder + subfr_length, subfr_length - psEncC->predictLPCOrder );
#else
            silk_LPC_analysis_filter_FLP( LPC_res, a_tmp, x, 2 * subfr_length, psEncC->predictLPCOrder );
            res_nrg_interp = (silk_float)(
                silk_energy_FLP( LPC_res + psEncC->predictLPCOrder,                subfr_length - psEncC->predictLPCOrder ) +
                silk_energy_FLP( LPC_res + psEncC->predictLPCOrder + subfr_length, subfr_length - psEncC->predictLPCOrder ) );
#endif

            /* Determine whether current interpolated NLSFs are best so far */
            if( res_nrg_interp < res_nrg ) {
                /* Interpolation has lower residual energy */
                res_nrg = res_nrg_interp;
                psEncC->indices.NLSFInterpCoef_Q2 = (opus_int8)k;
            } else if( res_nrg_interp > res_nrg_2nd ) {
                /* No reason to continue iterating - residual energies will continue to climb */
                break;
            }
            res_nrg_2nd = res_nrg_interp;
        }
    }

    if( psEncC->indices.NLSFInterpCoef_Q2 == 4 ) {
        /* NLSF interpolation is currently inactive, calculate NLSFs from full frame AR coefficients */
        silk_A2NLSF_FLP( NLSF_Q15, a, psEncC->predictLPCOrder );
    }

    celt_assert( psEncC->indices.NLSFInterpCoef_Q2 == 4 ||
        ( psEncC->useInterpolatedNLSFs && !psEncC->first_frame_after_reset && psEncC->nb_subfr == MAX_NB_SUBFR ) );
}
