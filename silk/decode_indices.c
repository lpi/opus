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

#include "main.h"
#ifdef OPUS_FAST
#include "entdec_inline.h"
#ifdef OPUS_ARM_NEON_EXACT
#include <arm_neon.h>
#endif

#ifdef OPUS_ARM_NEON_EXACT
/* ec_dec_icdf() without a search. With r = rng >> 8, val < r * icdf is the same as val / r < icdf. val < rng, so the quotient is at
   most 256, and as no icdf is above 255, 255 does for that. */

/* 32 values */
EC_DEC_INLINE opus_int dec_icdf32( ec_dec *dec, const opus_uint8 *icdf )
{
    const opus_uint32 rng = dec->rng, d = dec->val, r = rng >> 8, q = d / r;
    const uint8x16_t  qv = vdupq_n_u8( (opus_uint8)silk_min( q, 255 ) );
    const uint8x16_t  above = vaddq_u8( vcgtq_u8( vld1q_u8( icdf ), qv ), vcgtq_u8( vld1q_u8( icdf + 16 ), qv ) );
    const opus_int    k = -(opus_int)vaddvq_s8( vreinterpretq_s8_u8( above ) );
    const opus_uint32 low = r * icdf[ k ];
    dec->rng = ( k > 0 ? r * icdf[ k - ( k > 0 ) ] : rng ) - low;
    dec->val = d - low;
    ec_dec_normalize_ahead( dec );
    return k;
}

/* silk_uniform4_iCDF (bits 2) and silk_uniform8_iCDF (bits 3) */
EC_DEC_INLINE opus_int dec_uniform( ec_dec *dec, const opus_int bits )
{
    const opus_uint32 rng = dec->rng, d = dec->val, r = rng >> 8, q = d / r;
    const opus_uint32 m = silk_min( q, 255 ) >> ( 8 - bits ), low = r * ( m << ( 8 - bits ) );
    dec->rng = m < ( 1u << bits ) - 1 ? r << ( 8 - bits ) : rng - low;
    dec->val = d - low;
    ec_dec_normalize_ahead( dec );
    return ( 1 << bits ) - 1 - m;
}
#else
#define dec_icdf32( dec, icdf )  ec_dec_icdf_inline( dec, icdf, 8 )
#define dec_uniform( dec, bits ) ec_dec_icdf_inline( dec, ( bits ) == 2 ? silk_uniform4_iCDF : silk_uniform8_iCDF, 8 )
#endif

/* Decode side-information parameters from payload */
#else
/* Decode side-information parameters from payload */
#endif
void silk_decode_indices(
    silk_decoder_state          *psDec,                         /* I/O  State                                       */
    ec_dec                      *psRangeDec,                    /* I/O  Compressor data structure                   */
    opus_int                    FrameIndex,                     /* I    Frame number                                */
    opus_int                    decode_LBRR,                    /* I    Flag indicating LBRR data is being decoded  */
    opus_int                    condCoding                      /* I    The type of conditional coding to use       */
)
{
    opus_int   i, k, Ix;
    opus_int   decode_absolute_lagIndex, delta_lagIndex;
    opus_int16 ec_ix[ MAX_LPC_ORDER ];
    opus_uint8 pred_Q8[ MAX_LPC_ORDER ];
#ifdef OPUS_FAST
    ec_dec     rc = *psRangeDec; /* a local copy, written back at the end */

    ec_dec_ahead( &rc, rc.rem );
#endif

    /*******************************************/
    /* Decode signal type and quantizer offset */
    /*******************************************/
    if( decode_LBRR || psDec->VAD_flags[ FrameIndex ] ) {
#ifdef OPUS_FAST
        Ix = ec_dec_icdf_inline( &rc, silk_type_offset_VAD_iCDF, 8 ) + 2;
    } else {
        Ix = ec_dec_icdf_inline( &rc, silk_type_offset_no_VAD_iCDF, 8 );
#else
        Ix = ec_dec_icdf( psRangeDec, silk_type_offset_VAD_iCDF, 8 ) + 2;
    } else {
        Ix = ec_dec_icdf( psRangeDec, silk_type_offset_no_VAD_iCDF, 8 );
#endif
    }
    psDec->indices.signalType      = (opus_int8)silk_RSHIFT( Ix, 1 );
    psDec->indices.quantOffsetType = (opus_int8)( Ix & 1 );

    /****************/
    /* Decode gains */
    /****************/
    /* First subframe */
    if( condCoding == CODE_CONDITIONALLY ) {
        /* Conditional coding */
#ifdef OPUS_FAST
        psDec->indices.GainsIndices[ 0 ] = (opus_int8)ec_dec_icdf_inline( &rc, silk_delta_gain_iCDF, 8 );
    } else {
        /* Independent coding, in two stages: MSB bits followed by 3 LSBs */
        psDec->indices.GainsIndices[ 0 ]  = (opus_int8)silk_LSHIFT( ec_dec_icdf_inline( &rc, silk_gain_iCDF[ psDec->indices.signalType ], 8 ), 3 );
        psDec->indices.GainsIndices[ 0 ] += (opus_int8)dec_uniform( &rc, 3 );
#else
        psDec->indices.GainsIndices[ 0 ] = (opus_int8)ec_dec_icdf( psRangeDec, silk_delta_gain_iCDF, 8 );
    } else {
        /* Independent coding, in two stages: MSB bits followed by 3 LSBs */
        psDec->indices.GainsIndices[ 0 ]  = (opus_int8)silk_LSHIFT( ec_dec_icdf( psRangeDec, silk_gain_iCDF[ psDec->indices.signalType ], 8 ), 3 );
        psDec->indices.GainsIndices[ 0 ] += (opus_int8)ec_dec_icdf( psRangeDec, silk_uniform8_iCDF, 8 );
#endif
    }

    /* Remaining subframes */
    for( i = 1; i < psDec->nb_subfr; i++ ) {
#ifdef OPUS_FAST
        psDec->indices.GainsIndices[ i ] = (opus_int8)ec_dec_icdf_inline( &rc, silk_delta_gain_iCDF, 8 );
#else
        psDec->indices.GainsIndices[ i ] = (opus_int8)ec_dec_icdf( psRangeDec, silk_delta_gain_iCDF, 8 );
#endif
    }

    /**********************/
    /* Decode LSF Indices */
    /**********************/
#ifdef OPUS_FAST
    celt_assert( psDec->psNLSF_CB->nVectors == 32 );
    psDec->indices.NLSFIndices[ 0 ] = (opus_int8)dec_icdf32( &rc, &psDec->psNLSF_CB->CB1_iCDF[ ( psDec->indices.signalType >> 1 ) * 32 ] );
#else
    psDec->indices.NLSFIndices[ 0 ] = (opus_int8)ec_dec_icdf( psRangeDec, &psDec->psNLSF_CB->CB1_iCDF[ ( psDec->indices.signalType >> 1 ) * psDec->psNLSF_CB->nVectors ], 8 );
#endif
    silk_NLSF_unpack( ec_ix, pred_Q8, psDec->psNLSF_CB, psDec->indices.NLSFIndices[ 0 ] );
    celt_assert( psDec->psNLSF_CB->order == psDec->LPC_order );
    for( i = 0; i < psDec->psNLSF_CB->order; i++ ) {
#ifdef OPUS_FAST
        Ix = ec_dec_icdf_inline( &rc, &psDec->psNLSF_CB->ec_iCDF[ ec_ix[ i ] ], 8 );
        if( Ix == 0 ) {
            Ix -= ec_dec_icdf_inline( &rc, silk_NLSF_EXT_iCDF, 8 );
        } else if( Ix == 2 * NLSF_QUANT_MAX_AMPLITUDE ) {
            Ix += ec_dec_icdf_inline( &rc, silk_NLSF_EXT_iCDF, 8 );
#else
        Ix = ec_dec_icdf( psRangeDec, &psDec->psNLSF_CB->ec_iCDF[ ec_ix[ i ] ], 8 );
        if( Ix == 0 ) {
            Ix -= ec_dec_icdf( psRangeDec, silk_NLSF_EXT_iCDF, 8 );
        } else if( Ix == 2 * NLSF_QUANT_MAX_AMPLITUDE ) {
            Ix += ec_dec_icdf( psRangeDec, silk_NLSF_EXT_iCDF, 8 );
#endif
        }
        psDec->indices.NLSFIndices[ i+1 ] = (opus_int8)( Ix - NLSF_QUANT_MAX_AMPLITUDE );
    }

    /* Decode LSF interpolation factor */
    if( psDec->nb_subfr == MAX_NB_SUBFR ) {
#ifdef OPUS_FAST
        psDec->indices.NLSFInterpCoef_Q2 = (opus_int8)ec_dec_icdf_inline( &rc, silk_NLSF_interpolation_factor_iCDF, 8 );
#else
        psDec->indices.NLSFInterpCoef_Q2 = (opus_int8)ec_dec_icdf( psRangeDec, silk_NLSF_interpolation_factor_iCDF, 8 );
#endif
    } else {
        psDec->indices.NLSFInterpCoef_Q2 = 4;
    }

    if( psDec->indices.signalType == TYPE_VOICED )
    {
        /*********************/
        /* Decode pitch lags */
        /*********************/
        /* Get lag index */
        decode_absolute_lagIndex = 1;
        if( condCoding == CODE_CONDITIONALLY && psDec->ec_prevSignalType == TYPE_VOICED ) {
            /* Decode Delta index */
#ifdef OPUS_FAST
            delta_lagIndex = (opus_int16)ec_dec_icdf_inline( &rc, silk_pitch_delta_iCDF, 8 );
#else
            delta_lagIndex = (opus_int16)ec_dec_icdf( psRangeDec, silk_pitch_delta_iCDF, 8 );
#endif
            if( delta_lagIndex > 0 ) {
                delta_lagIndex = delta_lagIndex - 9;
                psDec->indices.lagIndex = (opus_int16)( psDec->ec_prevLagIndex + delta_lagIndex );
                decode_absolute_lagIndex = 0;
            }
        }
        if( decode_absolute_lagIndex ) {
            /* Absolute decoding */
#ifdef OPUS_FAST
            psDec->indices.lagIndex  = (opus_int16)dec_icdf32( &rc, silk_pitch_lag_iCDF ) * silk_RSHIFT( psDec->fs_kHz, 1 );
            psDec->indices.lagIndex += (opus_int16)( psDec->pitch_lag_low_bits_iCDF == silk_uniform8_iCDF ? dec_uniform( &rc, 3 ) : ec_dec_icdf_inline( &rc, psDec->pitch_lag_low_bits_iCDF, 8 ) );
#else
            psDec->indices.lagIndex  = (opus_int16)ec_dec_icdf( psRangeDec, silk_pitch_lag_iCDF, 8 ) * silk_RSHIFT( psDec->fs_kHz, 1 );
            psDec->indices.lagIndex += (opus_int16)ec_dec_icdf( psRangeDec, psDec->pitch_lag_low_bits_iCDF, 8 );
#endif
        }
        psDec->ec_prevLagIndex = psDec->indices.lagIndex;

        /* Get contour index */
#ifdef OPUS_FAST
        psDec->indices.contourIndex = (opus_int8)ec_dec_icdf_inline( &rc, psDec->pitch_contour_iCDF, 8 );
#else
        psDec->indices.contourIndex = (opus_int8)ec_dec_icdf( psRangeDec, psDec->pitch_contour_iCDF, 8 );
#endif

        /********************/
        /* Decode LTP gains */
        /********************/
        /* Decode PERIndex value */
#ifdef OPUS_FAST
        psDec->indices.PERIndex = (opus_int8)ec_dec_icdf_inline( &rc, silk_LTP_per_index_iCDF, 8 );

        for( k = 0; k < psDec->nb_subfr; k++ ) {
            psDec->indices.LTPIndex[ k ] = (opus_int8)ec_dec_icdf_inline( &rc, silk_LTP_gain_iCDF_ptrs[ psDec->indices.PERIndex ], 8 );
#else
        psDec->indices.PERIndex = (opus_int8)ec_dec_icdf( psRangeDec, silk_LTP_per_index_iCDF, 8 );

        for( k = 0; k < psDec->nb_subfr; k++ ) {
            psDec->indices.LTPIndex[ k ] = (opus_int8)ec_dec_icdf( psRangeDec, silk_LTP_gain_iCDF_ptrs[ psDec->indices.PERIndex ], 8 );
#endif
        }

        /**********************/
        /* Decode LTP scaling */
        /**********************/
        if( condCoding == CODE_INDEPENDENTLY ) {
#ifdef OPUS_FAST
            psDec->indices.LTP_scaleIndex = (opus_int8)ec_dec_icdf_inline( &rc, silk_LTPscale_iCDF, 8 );
#else
            psDec->indices.LTP_scaleIndex = (opus_int8)ec_dec_icdf( psRangeDec, silk_LTPscale_iCDF, 8 );
#endif
        } else {
            psDec->indices.LTP_scaleIndex = 0;
        }
    }
    psDec->ec_prevSignalType = psDec->indices.signalType;

    /***************/
    /* Decode seed */
    /***************/
#ifdef OPUS_FAST
    psDec->indices.Seed = (opus_int8)dec_uniform( &rc, 2 );
    ec_dec_write_back( psRangeDec, &rc );
#else
    psDec->indices.Seed = (opus_int8)ec_dec_icdf( psRangeDec, silk_uniform4_iCDF, 8 );
#endif
}
