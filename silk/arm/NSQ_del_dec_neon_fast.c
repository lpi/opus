/***********************************************************************
Copyright (c) 2026 Li Pi
Copyright (c) 2017 Google Inc.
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

#include <arm_neon.h>
#ifdef OPUS_CHECK_ASM
# include <string.h>
#endif
#include "main.h"
#include "stack_alloc.h"
#include "os_support.h"

/* NEON intrinsics optimization now can only parallelize up to 4 delay decision states.    */
/* If there are more states, C function is called, and this optimization must be expanded. */
#define NEON_MAX_DEL_DEC_STATES 4
#define OWNER_STRIDE 48 /* DECISION_DELAY, in whole vectors */
typedef char owner_stride_check[ ( OWNER_STRIDE >= DECISION_DELAY && ( OWNER_STRIDE & 15 ) == 0 ) ? 1 : -1 ];

#if defined(__aarch64__) || defined(_M_ARM64)
# define SILK_AARCH64_NEON4_C10_COPY 1
#else
# define SILK_AARCH64_NEON4_C10_COPY 0
#endif

typedef struct {
    opus_int32 sLPC_Q14[ MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH ][ NEON_MAX_DEL_DEC_STATES ];
    opus_int32 RandState[ DECISION_DELAY ][     NEON_MAX_DEL_DEC_STATES ];
    opus_int32 Q_Q10[     DECISION_DELAY ][     NEON_MAX_DEL_DEC_STATES ];
    opus_int32 Xq_Q14[    DECISION_DELAY ][     NEON_MAX_DEL_DEC_STATES ];
    opus_int32 Pred_Q15[  DECISION_DELAY ][     NEON_MAX_DEL_DEC_STATES ];
    opus_int32 Shape_Q14[ DECISION_DELAY ][     NEON_MAX_DEL_DEC_STATES ];
    opus_int32 sAR2_Q14[ MAX_SHAPE_LPC_ORDER ][ NEON_MAX_DEL_DEC_STATES ];
    opus_int32 LF_AR_Q14[ NEON_MAX_DEL_DEC_STATES ];
    opus_int32 Diff_Q14[  NEON_MAX_DEL_DEC_STATES ];
    opus_int32 Seed[      NEON_MAX_DEL_DEC_STATES ];
    opus_int32 SeedInit[  NEON_MAX_DEL_DEC_STATES ];
    opus_int32 RD_Q10[    NEON_MAX_DEL_DEC_STATES ];
    /* the five rings above are written once and never moved. State k's
       value for a slot is in column owner[ k ][ slot ]: a state that takes over
       another one's past copies 40 bytes here instead of 200 words there. */
    opus_uint8 owner[ NEON_MAX_DEL_DEC_STATES ][ OWNER_STRIDE ];
} NSQ_del_decs_struct;

typedef struct {
    opus_int32 Q_Q10[        NEON_MAX_DEL_DEC_STATES ];
    opus_int32 RD_Q10[       NEON_MAX_DEL_DEC_STATES ];
    opus_int32 xq_Q14[       NEON_MAX_DEL_DEC_STATES ];
    opus_int32 LF_AR_Q14[    NEON_MAX_DEL_DEC_STATES ];
    opus_int32 Diff_Q14[     NEON_MAX_DEL_DEC_STATES ];
    opus_int32 sLTP_shp_Q14[ NEON_MAX_DEL_DEC_STATES ];
    opus_int32 LPC_exc_Q14[  NEON_MAX_DEL_DEC_STATES ];
} NSQ_samples_struct;

static OPUS_INLINE void silk_nsq_del_dec_scale_states_neon(
    const silk_encoder_state *psEncC,               /* I    Encoder State                       */
    silk_nsq_state      *NSQ,                       /* I/O  NSQ state                           */
    NSQ_del_decs_struct psDelDec[],                 /* I/O  Delayed decision states             */
    const opus_int16    x16[],                      /* I    Input                               */
    opus_int32          x_sc_Q10[],                 /* O    Input scaled with 1/Gain in Q10     */
    const opus_int16    sLTP[],                     /* I    Re-whitened LTP state in Q0         */
    opus_int32          sLTP_Q15[],                 /* O    LTP state matching scaled input     */
    opus_int            subfr,                      /* I    Subframe number                     */
    const opus_int      LTP_scale_Q14,              /* I    LTP state scaling                   */
    const opus_int32    Gains_Q16[ MAX_NB_SUBFR ],  /* I                                        */
    const opus_int      pitchL[ MAX_NB_SUBFR ],     /* I    Pitch lag                           */
    const opus_int      signal_type,                /* I    Signal type                         */
    const opus_int      decisionDelay               /* I    Decision delay                      */
);

/******************************************/
/* Noise shape quantizer for one subframe */
/******************************************/
static OPUS_INLINE void silk_noise_shape_quantizer_del_dec_neon(
    silk_nsq_state      *NSQ,                   /* I/O  NSQ state                           */
    NSQ_del_decs_struct psDelDec[],             /* I/O  Delayed decision states             */
    opus_int            signalType,             /* I    Signal type                         */
    const opus_int32    x_Q10[],                /* I                                        */
    opus_int8           pulses[],               /* O                                        */
    opus_int16          xq[],                   /* O                                        */
    opus_int32          sLTP_Q15[],             /* I/O  LTP filter state                    */
    opus_int32          delayedGain_Q10[],      /* I/O  Gain delay buffer                   */
    const opus_int16    a_Q12[],                /* I    Short term prediction coefs         */
    const opus_int16    b_Q14[],                /* I    Long term prediction coefs          */
    const opus_int16    AR_shp_Q13[],           /* I    Noise shaping coefs                 */
    opus_int            lag,                    /* I    Pitch lag                           */
    opus_int32          HarmShapeFIRPacked_Q14, /* I                                        */
    opus_int            Tilt_Q14,               /* I    Spectral tilt                       */
    opus_int32          LF_shp_Q14,             /* I                                        */
    opus_int32          Gain_Q16,               /* I                                        */
    opus_int            Lambda_Q10,             /* I                                        */
    opus_int            offset_Q10,             /* I                                        */
    opus_int            length,                 /* I    Input length                        */
    opus_int            subfr,                  /* I    Subframe number                     */
    opus_int            shapingLPCOrder,        /* I    Shaping LPC filter order            */
    opus_int            predictLPCOrder,        /* I    Prediction filter order             */
    opus_int            warping_Q16,            /* I                                        */
    opus_int            nStatesDelayedDecision, /* I    Number of states in decision tree   */
    opus_int            *smpl_buf_idx,          /* I/O  Index to newest samples in buffers  */
    opus_int            decisionDelay,          /* I                                        */
    opus_int            use_neon4_c10_copy      /* I    Use narrow four-state copy          */
);

#if SILK_AARCH64_NEON4_C10_COPY
# if defined(_MSC_VER)
#  define SILK_NOINLINE __declspec(noinline)
# elif defined(__GNUC__)
#  define SILK_NOINLINE __attribute__((noinline))
# else
#  define SILK_NOINLINE
# endif
static SILK_NOINLINE void silk_neon4_c10_copy_state_lane(
    opus_int32 (*rows)[NEON_MAX_DEL_DEC_STATES],
    opus_int count,
    opus_int destination,
    opus_int source)
{
    opus_int32 *destination_ptr;
    const opus_int32 *source_ptr;
    opus_int row = 0;

    if( destination == source ) return;
    destination_ptr = &rows[ 0 ][ destination ];
    source_ptr = &rows[ 0 ][ source ];
# if defined(__clang__)
#  pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
# elif defined(__GNUC__)
#  pragma GCC unroll 0
# endif
    for( ; row + 3 < count; row += 4 ) {
        destination_ptr[  0 ] = source_ptr[  0 ];
        destination_ptr[  4 ] = source_ptr[  4 ];
        destination_ptr[  8 ] = source_ptr[  8 ];
        destination_ptr[ 12 ] = source_ptr[ 12 ];
        destination_ptr += 4 * NEON_MAX_DEL_DEC_STATES;
        source_ptr += 4 * NEON_MAX_DEL_DEC_STATES;
    }
    for( ; row < count; row++ ) {
        destination_ptr[ 0 ] = source_ptr[ 0 ];
        destination_ptr += NEON_MAX_DEL_DEC_STATES;
        source_ptr += NEON_MAX_DEL_DEC_STATES;
    }
}
# undef SILK_NOINLINE
#endif

static OPUS_INLINE void copy_winner_state(
    const NSQ_del_decs_struct *psDelDec,
    const opus_int            decisionDelay,
    const opus_int            smpl_buf_idx,
    const opus_int            Winner_ind,
    const opus_int32          gain,
    const opus_int32          shift,
    opus_int8 *const          pulses,
    opus_int16                *pxq,
    silk_nsq_state            *NSQ
)
{
    const opus_uint8 *owner = psDelDec->owner[ Winner_ind ];
    opus_int32 *shp = &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - decisionDelay ];
    opus_int i, slot = smpl_buf_idx + decisionDelay;

    /* smpl_buf_idx is below DECISION_DELAY and decisionDelay not above it: no division to stay in the ring */
    if( slot >= DECISION_DELAY ) slot -= DECISION_DELAY;
    for( i = 0; i < decisionDelay; i++ ) {
        opus_int col;
        slot = slot ? slot - 1 : DECISION_DELAY - 1;
        col = owner[ slot ];
        pulses[ i - decisionDelay ] = (opus_int8)silk_RSHIFT_ROUND( psDelDec->Q_Q10[ slot ][ col ], 10 );
        pxq[ i - decisionDelay ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND( silk_SMULWW( psDelDec->Xq_Q14[ slot ][ col ], gain ), shift ) );
        shp[ i ] = psDelDec->Shape_Q14[ slot ][ col ];
    }
}

void silk_NSQ_del_dec_neon(
    const silk_encoder_state    *psEncC,                                    /* I    Encoder State                   */
    silk_nsq_state              *NSQ,                                       /* I/O  NSQ state                       */
    SideInfoIndices             *psIndices,                                 /* I/O  Quantization Indices            */
    const opus_int16            x16[],                                      /* I    Input                           */
    opus_int8                   pulses[],                                   /* O    Quantized pulse signal          */
    const opus_int16            *PredCoef_Q12,                              /* I    Short term prediction coefs     */
    const opus_int16            LTPCoef_Q14[ LTP_ORDER * MAX_NB_SUBFR ],    /* I    Long term prediction coefs      */
    const opus_int16            AR_Q13[ MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER ], /* I Noise shaping coefs              */
    const opus_int              HarmShapeGain_Q14[ MAX_NB_SUBFR ],          /* I    Long term shaping coefs         */
    const opus_int              Tilt_Q14[ MAX_NB_SUBFR ],                   /* I    Spectral tilt                   */
    const opus_int32            LF_shp_Q14[ MAX_NB_SUBFR ],                 /* I    Low frequency shaping coefs     */
    const opus_int32            Gains_Q16[ MAX_NB_SUBFR ],                  /* I    Quantization step sizes         */
    const opus_int              pitchL[ MAX_NB_SUBFR ],                     /* I    Pitch lags                      */
    const opus_int              Lambda_Q10,                                 /* I    Rate/distortion tradeoff        */
    const opus_int              LTP_scale_Q14                               /* I    LTP state scaling               */
)
{
#ifdef OPUS_CHECK_ASM
    silk_nsq_state NSQ_c;
    SideInfoIndices psIndices_c;
    opus_int8 pulses_c[ MAX_FRAME_LENGTH ];
    const opus_int8 *const pulses_a = pulses;

    ( void )pulses_a;
    silk_memcpy( &NSQ_c, NSQ, sizeof( NSQ_c ) );
    silk_memcpy( &psIndices_c, psIndices, sizeof( psIndices_c ) );
    silk_memcpy( pulses_c, pulses, sizeof( pulses_c ) );
    silk_NSQ_del_dec_c( psEncC, &NSQ_c, &psIndices_c, x16, pulses_c, PredCoef_Q12, LTPCoef_Q14, AR_Q13, HarmShapeGain_Q14, Tilt_Q14, LF_shp_Q14, Gains_Q16,
                       pitchL, Lambda_Q10, LTP_scale_Q14 );
#endif

    /* The optimization parallelizes the different delay decision states. */
    if(( psEncC->nStatesDelayedDecision > NEON_MAX_DEL_DEC_STATES ) || ( psEncC->nStatesDelayedDecision <= 2 )) {
        /* NEON intrinsics optimization now can only parallelize up to 4 delay decision states.    */
        /* If there are more states, C function is called, and this optimization must be expanded. */
        /* When the number of delay decision states is less than 3, there are penalties using this */
        /* optimization, and C function is called.                                                 */
        /* When the number of delay decision states is 2, it's better to specialize another        */
        /* structure NSQ_del_dec2_struct and optimize with shorter NEON registers. (Low priority)  */
        silk_NSQ_del_dec_c( psEncC, NSQ, psIndices, x16, pulses, PredCoef_Q12, LTPCoef_Q14, AR_Q13, HarmShapeGain_Q14,
            Tilt_Q14, LF_shp_Q14, Gains_Q16, pitchL, Lambda_Q10, LTP_scale_Q14 );
    } else {
        opus_int            i, k, lag, start_idx, LSF_interpolation_flag, Winner_ind, subfr;
        opus_int            smpl_buf_idx, decisionDelay;
        const opus_int16    *A_Q12, *B_Q14, *AR_shp_Q13;
        opus_int16          *pxq;
        VARDECL( opus_int32, sLTP_Q15 );
        VARDECL( opus_int16, sLTP );
        opus_int32          HarmShapeFIRPacked_Q14;
        opus_int            offset_Q10;
        opus_int32          RDmin_Q10, Gain_Q10;
        const opus_int      use_neon4_c10_copy = SILK_AARCH64_NEON4_C10_COPY &&
            psEncC->Complexity == 10 && psEncC->nStatesDelayedDecision == NEON_MAX_DEL_DEC_STATES;
        VARDECL( opus_int32, x_sc_Q10 );
        VARDECL( opus_int32, delayedGain_Q10 );
        VARDECL( NSQ_del_decs_struct, psDelDec );
        int32x4_t           t_s32x4;
        SAVE_STACK;

        /* Set unvoiced lag to the previous one, overwrite later for voiced */
        lag = NSQ->lagPrev;

        silk_assert( NSQ->prev_gain_Q16 != 0 );

        /* Initialize delayed decision states */
        ALLOC( psDelDec, 1, NSQ_del_decs_struct );
        OPUS_CLEAR(psDelDec, 1);
        /* Only RandState and RD_Q10 need to be initialized to 0. */
        silk_memset( psDelDec->RandState, 0, sizeof( psDelDec->RandState ) );
        vst1q_s32( psDelDec->RD_Q10, vdupq_n_s32( 0 ) );
        for( k = 0; k < NEON_MAX_DEL_DEC_STATES; k++ ) {
            silk_memset( psDelDec->owner[ k ], k, OWNER_STRIDE );
        }

        for( k = 0; k < psEncC->nStatesDelayedDecision; k++ ) {
            psDelDec->SeedInit[ k ] = psDelDec->Seed[ k ] = ( k + psIndices->Seed ) & 3;
        }
        vst1q_s32( psDelDec->LF_AR_Q14, vld1q_dup_s32( &NSQ->sLF_AR_shp_Q14 ) );
        vst1q_s32( psDelDec->Diff_Q14, vld1q_dup_s32( &NSQ->sDiff_shp_Q14 ) );
        vst1q_s32( psDelDec->Shape_Q14[ 0 ], vld1q_dup_s32( &NSQ->sLTP_shp_Q14[ psEncC->ltp_mem_length - 1 ] ) );
        for( i = 0; i < NSQ_LPC_BUF_LENGTH; i++ ) {
            vst1q_s32( psDelDec->sLPC_Q14[ i ], vld1q_dup_s32( &NSQ->sLPC_Q14[ i ] ) );
        }
        for( i = 0; i < (opus_int)( sizeof( NSQ->sAR2_Q14 ) / sizeof( NSQ->sAR2_Q14[ 0 ] ) ); i++ ) {
            vst1q_s32( psDelDec->sAR2_Q14[ i ], vld1q_dup_s32( &NSQ->sAR2_Q14[ i ] ) );
        }

        offset_Q10   = silk_Quantization_Offsets_Q10[ psIndices->signalType >> 1 ][ psIndices->quantOffsetType ];
        smpl_buf_idx = 0; /* index of oldest samples */

        decisionDelay = silk_min_int( DECISION_DELAY, psEncC->subfr_length );

        /* For voiced frames limit the decision delay to lower than the pitch lag */
        if( psIndices->signalType == TYPE_VOICED ) {
            opus_int pitch_min = pitchL[ 0 ];
            for( k = 1; k < psEncC->nb_subfr; k++ ) {
                pitch_min = silk_min_int( pitch_min, pitchL[ k ] );
            }
            decisionDelay = silk_min_int( decisionDelay, pitch_min - LTP_ORDER / 2 - 1 );
        } else {
            if( lag > 0 ) {
                decisionDelay = silk_min_int( decisionDelay, lag - LTP_ORDER / 2 - 1 );
            }
        }

        if( psIndices->NLSFInterpCoef_Q2 == 4 ) {
            LSF_interpolation_flag = 0;
        } else {
            LSF_interpolation_flag = 1;
        }

        ALLOC( sLTP_Q15, psEncC->ltp_mem_length + psEncC->frame_length, opus_int32 );
        ALLOC( sLTP, psEncC->ltp_mem_length + psEncC->frame_length, opus_int16 );
        ALLOC( x_sc_Q10, psEncC->subfr_length, opus_int32 );
        ALLOC( delayedGain_Q10, DECISION_DELAY, opus_int32 );
        /* Set up pointers to start of sub frame */
        pxq                   = &NSQ->xq[ psEncC->ltp_mem_length ];
        NSQ->sLTP_shp_buf_idx = psEncC->ltp_mem_length;
        NSQ->sLTP_buf_idx     = psEncC->ltp_mem_length;
        subfr = 0;
        for( k = 0; k < psEncC->nb_subfr; k++ ) {
            A_Q12      = &PredCoef_Q12[ ( ( k >> 1 ) | ( 1 - LSF_interpolation_flag ) ) * MAX_LPC_ORDER ];
            B_Q14      = &LTPCoef_Q14[ k * LTP_ORDER           ];
            AR_shp_Q13 = &AR_Q13[     k * MAX_SHAPE_LPC_ORDER ];

            /* Noise shape parameters */
            silk_assert( HarmShapeGain_Q14[ k ] >= 0 );
            HarmShapeFIRPacked_Q14  =                          silk_RSHIFT( HarmShapeGain_Q14[ k ], 2 );
            HarmShapeFIRPacked_Q14 |= silk_LSHIFT( (opus_int32)silk_RSHIFT( HarmShapeGain_Q14[ k ], 1 ), 16 );

            NSQ->rewhite_flag = 0;
            if( psIndices->signalType == TYPE_VOICED ) {
                /* Voiced */
                lag = pitchL[ k ];

                /* Re-whitening */
                if( ( k & ( 3 - silk_LSHIFT( LSF_interpolation_flag, 1 ) ) ) == 0 ) {
                    if( k == 2 ) {
                        /* RESET DELAYED DECISIONS */
                        /* Find winner */
                        int32x4_t RD_Q10_s32x4;
                        RDmin_Q10 = psDelDec->RD_Q10[ 0 ];
                        Winner_ind = 0;
                        for( i = 1; i < psEncC->nStatesDelayedDecision; i++ ) {
                            if( psDelDec->RD_Q10[ i ] < RDmin_Q10 ) {
                                RDmin_Q10 = psDelDec->RD_Q10[ i ];
                                Winner_ind = i;
                            }
                        }
                        psDelDec->RD_Q10[ Winner_ind ] -= ( silk_int32_MAX >> 4 );
                        RD_Q10_s32x4 = vld1q_s32( psDelDec->RD_Q10 );
                        RD_Q10_s32x4 = vaddq_s32( RD_Q10_s32x4, vdupq_n_s32( silk_int32_MAX >> 4 ) );
                        vst1q_s32( psDelDec->RD_Q10, RD_Q10_s32x4 );

                        /* Copy final part of signals from winner state to output and long-term filter states */
                        copy_winner_state( psDelDec, decisionDelay, smpl_buf_idx, Winner_ind, Gains_Q16[ 1 ], 14, pulses, pxq, NSQ );

                        subfr = 0;
                    }

                    /* Rewhiten with new A coefs */
                    start_idx = psEncC->ltp_mem_length - lag - psEncC->predictLPCOrder - LTP_ORDER / 2;
                    silk_assert( start_idx > 0 );

                    silk_LPC_analysis_filter( &sLTP[ start_idx ], &NSQ->xq[ start_idx + k * psEncC->subfr_length ],
                        A_Q12, psEncC->ltp_mem_length - start_idx, psEncC->predictLPCOrder, psEncC->arch );

                    NSQ->sLTP_buf_idx = psEncC->ltp_mem_length;
                    NSQ->rewhite_flag = 1;
                }
            }

            silk_nsq_del_dec_scale_states_neon( psEncC, NSQ, psDelDec, x16, x_sc_Q10, sLTP, sLTP_Q15, k,
                LTP_scale_Q14, Gains_Q16, pitchL, psIndices->signalType, decisionDelay );

            silk_noise_shape_quantizer_del_dec_neon( NSQ, psDelDec, psIndices->signalType, x_sc_Q10, pulses, pxq, sLTP_Q15,
                delayedGain_Q10, A_Q12, B_Q14, AR_shp_Q13, lag, HarmShapeFIRPacked_Q14, Tilt_Q14[ k ], LF_shp_Q14[ k ],
                Gains_Q16[ k ], Lambda_Q10, offset_Q10, psEncC->subfr_length, subfr++, psEncC->shapingLPCOrder,
                psEncC->predictLPCOrder, psEncC->warping_Q16, psEncC->nStatesDelayedDecision, &smpl_buf_idx, decisionDelay,
                use_neon4_c10_copy );

            x16    += psEncC->subfr_length;
            pulses += psEncC->subfr_length;
            pxq    += psEncC->subfr_length;
        }

        /* Find winner */
        RDmin_Q10 = psDelDec->RD_Q10[ 0 ];
        Winner_ind = 0;
        for( k = 1; k < psEncC->nStatesDelayedDecision; k++ ) {
            if( psDelDec->RD_Q10[ k ] < RDmin_Q10 ) {
                RDmin_Q10 = psDelDec->RD_Q10[ k ];
                Winner_ind = k;
            }
        }

        /* Copy final part of signals from winner state to output and long-term filter states */
        psIndices->Seed = psDelDec->SeedInit[ Winner_ind ];
        Gain_Q10 = silk_RSHIFT32( Gains_Q16[ psEncC->nb_subfr - 1 ], 6 );
        copy_winner_state( psDelDec, decisionDelay, smpl_buf_idx, Winner_ind, Gain_Q10, 8, pulses, pxq, NSQ );

        t_s32x4 = vdupq_n_s32( 0 ); /* initialization */
        for( i = 0; i < ( NSQ_LPC_BUF_LENGTH - 3 ); i += 4 ) {
            t_s32x4 = vld1q_lane_s32( &psDelDec->sLPC_Q14[ i + 0 ][ Winner_ind ], t_s32x4, 0 );
            t_s32x4 = vld1q_lane_s32( &psDelDec->sLPC_Q14[ i + 1 ][ Winner_ind ], t_s32x4, 1 );
            t_s32x4 = vld1q_lane_s32( &psDelDec->sLPC_Q14[ i + 2 ][ Winner_ind ], t_s32x4, 2 );
            t_s32x4 = vld1q_lane_s32( &psDelDec->sLPC_Q14[ i + 3 ][ Winner_ind ], t_s32x4, 3 );
            vst1q_s32( &NSQ->sLPC_Q14[ i ], t_s32x4 );
        }

        for( ; i < NSQ_LPC_BUF_LENGTH; i++ ) {
          NSQ->sLPC_Q14[ i ] = psDelDec->sLPC_Q14[ i ][ Winner_ind ];
        }

        for( i = 0; i < (opus_int)( sizeof( NSQ->sAR2_Q14 ) / sizeof( NSQ->sAR2_Q14[ 0 ] ) - 3 ); i += 4 ) {
            t_s32x4 = vld1q_lane_s32( &psDelDec->sAR2_Q14[ i + 0 ][ Winner_ind ], t_s32x4, 0 );
            t_s32x4 = vld1q_lane_s32( &psDelDec->sAR2_Q14[ i + 1 ][ Winner_ind ], t_s32x4, 1 );
            t_s32x4 = vld1q_lane_s32( &psDelDec->sAR2_Q14[ i + 2 ][ Winner_ind ], t_s32x4, 2 );
            t_s32x4 = vld1q_lane_s32( &psDelDec->sAR2_Q14[ i + 3 ][ Winner_ind ], t_s32x4, 3 );
            vst1q_s32( &NSQ->sAR2_Q14[ i ], t_s32x4 );
        }

        for( ; i < (opus_int)( sizeof( NSQ->sAR2_Q14 ) / sizeof( NSQ->sAR2_Q14[ 0 ] ) ); i++ ) {
          NSQ->sAR2_Q14[ i ] = psDelDec->sAR2_Q14[ i ][ Winner_ind ];
        }

        /* Update states */
        NSQ->sLF_AR_shp_Q14 = psDelDec->LF_AR_Q14[ Winner_ind ];
        NSQ->sDiff_shp_Q14  = psDelDec->Diff_Q14[ Winner_ind ];
        NSQ->lagPrev        = pitchL[ psEncC->nb_subfr - 1 ];

        /* Save quantized speech signal */
        silk_memmove( NSQ->xq,           &NSQ->xq[           psEncC->frame_length ], psEncC->ltp_mem_length * sizeof( opus_int16 ) );
        silk_memmove( NSQ->sLTP_shp_Q14, &NSQ->sLTP_shp_Q14[ psEncC->frame_length ], psEncC->ltp_mem_length * sizeof( opus_int32 ) );
        RESTORE_STACK;
    }

#ifdef OPUS_CHECK_ASM
    silk_assert( !memcmp( &NSQ_c, NSQ, sizeof( NSQ_c ) ) );
    silk_assert( !memcmp( &psIndices_c, psIndices, sizeof( psIndices_c ) ) );
    silk_assert( !memcmp( pulses_c, pulses_a, sizeof( pulses_c ) ) );
#endif
}

/******************************************/
/* Noise shape quantizer for one subframe */
/******************************************/
/* Note: Function silk_short_prediction_create_arch_coef_neon() defined in NSQ_neon.h is actually a hacking C function. */
/*       Therefore here we append "_local" to the NEON function name to avoid confusion.                                */
static OPUS_INLINE void silk_short_prediction_create_arch_coef_neon_local(opus_int32 *out, const opus_int16 *in, opus_int order)
{
  int16x8_t t_s16x8;
  int32x4_t t0_s32x4, t1_s32x4, t2_s32x4, t3_s32x4;
  silk_assert( order == 10 || order == 16 );

  t_s16x8 = vld1q_s16( in + 0 );                                                   /* 7 6 5 4  3 2 1 0    */
  t_s16x8 = vrev64q_s16( t_s16x8 );                                                /* 4 5 6 7  0 1 2 3    */
  t2_s32x4 = vshll_n_s16( vget_high_s16( t_s16x8 ), 15 );                          /* 4 5 6 7             */
  t3_s32x4 = vshll_n_s16( vget_low_s16(  t_s16x8 ), 15 );                          /* 0 1 2 3             */

  if( order == 16 ) {
      t_s16x8 = vld1q_s16( in + 8 );                                               /* F E D C  B A 9 8    */
      t_s16x8 = vrev64q_s16( t_s16x8 );                                            /* C D E F  8 9 A B    */
      t0_s32x4 = vshll_n_s16( vget_high_s16( t_s16x8 ), 15 );                      /* C D E F             */
      t1_s32x4 = vshll_n_s16( vget_low_s16(  t_s16x8 ), 15 );                      /* 8 9 A B             */
  } else {
      int16x4_t t_s16x4;

      t0_s32x4 = vdupq_n_s32( 0 );                                                 /* zero zero zero zero */
      t_s16x4 = vld1_s16( in + 6 );                                                /* 9    8    7    6    */
      t_s16x4 = vrev64_s16( t_s16x4 );                                             /* 6    7    8    9    */
      t1_s32x4 = vshll_n_s16( t_s16x4, 15 );
      t1_s32x4 = vcombine_s32( vget_low_s32(t0_s32x4), vget_low_s32( t1_s32x4 ) ); /* 8    9    zero zero */
  }
  vst1q_s32( out +  0, t0_s32x4 );
  vst1q_s32( out +  4, t1_s32x4 );
  vst1q_s32( out +  8, t2_s32x4 );
  vst1q_s32( out + 12, t3_s32x4 );
}

static OPUS_INLINE int32x4_t silk_SMLAWB_lane0_neon(
    const int32x4_t out_s32x4,
    const int32x4_t in_s32x4,
    const int32x2_t coef_s32x2
)
{
    return vaddq_s32( out_s32x4, vqdmulhq_lane_s32( in_s32x4, coef_s32x2, 0 ) );
}

static OPUS_INLINE int32x4_t silk_SMLAWB_lane1_neon(
    const int32x4_t out_s32x4,
    const int32x4_t in_s32x4,
    const int32x2_t coef_s32x2
)
{
    return vaddq_s32( out_s32x4, vqdmulhq_lane_s32( in_s32x4, coef_s32x2, 1 ) );
}

/* Note: This function has different return value than silk_noise_shape_quantizer_short_prediction_neon(). */
/*       Therefore here we append "_local" to the function name to avoid confusion.                        */
static OPUS_INLINE int32x4_t silk_noise_shape_quantizer_short_prediction_neon_local(const opus_int32 *buf32, const opus_int32 *a_Q12_arch, opus_int order)
{
    const int32x4_t a_Q12_arch0_s32x4 = vld1q_s32( a_Q12_arch + 0 );
    const int32x4_t a_Q12_arch1_s32x4 = vld1q_s32( a_Q12_arch + 4 );
    const int32x4_t a_Q12_arch2_s32x4 = vld1q_s32( a_Q12_arch + 8 );
    const int32x4_t a_Q12_arch3_s32x4 = vld1q_s32( a_Q12_arch + 12 );
    int32x4_t LPC_pred_Q14_s32x4;

    silk_assert( order == 10 || order == 16 );
    /* Avoids introducing a bias because silk_SMLAWB() always rounds to -inf */
    LPC_pred_Q14_s32x4 = vdupq_n_s32( silk_RSHIFT( order, 1 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane0_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  0 * NEON_MAX_DEL_DEC_STATES ), vget_low_s32(  a_Q12_arch0_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane1_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  1 * NEON_MAX_DEL_DEC_STATES ), vget_low_s32(  a_Q12_arch0_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane0_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  2 * NEON_MAX_DEL_DEC_STATES ), vget_high_s32( a_Q12_arch0_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane1_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  3 * NEON_MAX_DEL_DEC_STATES ), vget_high_s32( a_Q12_arch0_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane0_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  4 * NEON_MAX_DEL_DEC_STATES ), vget_low_s32(  a_Q12_arch1_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane1_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  5 * NEON_MAX_DEL_DEC_STATES ), vget_low_s32(  a_Q12_arch1_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane0_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  6 * NEON_MAX_DEL_DEC_STATES ), vget_high_s32( a_Q12_arch1_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane1_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  7 * NEON_MAX_DEL_DEC_STATES ), vget_high_s32( a_Q12_arch1_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane0_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  8 * NEON_MAX_DEL_DEC_STATES ), vget_low_s32(  a_Q12_arch2_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane1_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 +  9 * NEON_MAX_DEL_DEC_STATES ), vget_low_s32(  a_Q12_arch2_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane0_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 + 10 * NEON_MAX_DEL_DEC_STATES ), vget_high_s32( a_Q12_arch2_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane1_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 + 11 * NEON_MAX_DEL_DEC_STATES ), vget_high_s32( a_Q12_arch2_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane0_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 + 12 * NEON_MAX_DEL_DEC_STATES ), vget_low_s32(  a_Q12_arch3_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane1_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 + 13 * NEON_MAX_DEL_DEC_STATES ), vget_low_s32(  a_Q12_arch3_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane0_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 + 14 * NEON_MAX_DEL_DEC_STATES ), vget_high_s32( a_Q12_arch3_s32x4 ) );
    LPC_pred_Q14_s32x4 = silk_SMLAWB_lane1_neon( LPC_pred_Q14_s32x4, vld1q_s32( buf32 + 15 * NEON_MAX_DEL_DEC_STATES ), vget_high_s32( a_Q12_arch3_s32x4 ) );

    return LPC_pred_Q14_s32x4;
}

/* the quantiser's loop for the one configuration a 16 kHz encoder uses at complexity 8 and 9: four states, a
   warped shaping filter of order 24, a predictor of order 16.

   The loop below this one waits: 24 allpass sections, each a subtract, a multiply and an add on the result of the section
   before, then a branch nobody can predict (half the samples replace a state). Here
   - the sections run in general registers, two states in one 64-bit word. warping_Q16 is 983 * 16 at 16 kHz, so
         x[j] = s[j-1] + ( ( s[j] - x[j-1] ) * warping_Q16 >> 16 ) = ( 4096 * s[j-1] + 983 * ( s[j] - x[j-1] ) ) >> 12,
     a multiply-subtract and a masked shift. A state is kept as X = x + WB4_BIAS, so that a 32-bit lane is never negative and
     never borrows from its neighbour; WB4_IN_RANGE has the argument.
   - both levels of every state go through the filter while the search still decides which of the eight survive; the
     decision is then a table lookup on each section's result.
   - the short-term predictor takes only the last three samples when a sample is decided. The older ones' products are added up
     in blocks of four samples, before the decision, while the search leaves the vector units idle.
   The ranges are checked after every sample: the filter states are in WB4_IN_RANGE, the costs below 2^29 and the other sums below 2^26, so nothing
   the C adds with saturation reaches 2^30. A sample that leaves them ends this loop with the states as the loop below keeps them,
   and that one does the rest of the subframe. Returns the number of samples done. */
#define WB4_ORDER 24
#define WB4_BIAS  ( 10 << 16 )
#define WB4_WARP  983
#define WB4_MASK  0x000FFFFF000FFFFFULL
/* A lane G[j] = 4096 * X[j-1] + 983 * X[j] and the lanes X[j] of the last sample are below 2^20 (the shift and the mask see to it),
   so G[j] < 5079 * 2^20 < 2^32 + 2^30 before it is cut to 32 bits. If bit 31 is set afterwards, nothing was cut off and
   G[j] >= 2^31. The next sample's lane G[j] - 983 * X'[j-1] is then in [ 0, 2^32 ), for any X'[j-1] below 2^20, and it holds
   4096 * X'[j]. X'[0] is checked by itself. The bias puts states of 0 in the middle: 5079 * WB4_BIAS = 0.775 * 2^32. It is a
   multiple of 2^16 so that its products with the coefficients come out exactly.
   One AND over the words as the sections load them is the whole test. */
#define WB4_IN_RANGE 0x8000000080000000ULL
/* The sections' scalar half, for two levels of four states and, once both levels agree, for one. In assembly because gcc
   otherwise turns the words into vectors again (three times as slow) and splits the masked shift in two (4 cycles a section
   instead of 3). Volatile: the results that count are in memory. The 16-byte stores are what the vector half's loads can take their data from while they are on their way. */
typedef struct {
    opus_uint64 G[ WB4_ORDER ][ 2 ];        /* 4096 * X[ j - 1 ] + 983 * X[ j ] of the last sample */
    opus_uint64 X[ 2 ][ WB4_ORDER ][ 4 ];   /* the sections of this sample and the last: first level of states 0-3, second level */
} __attribute__(( aligned( 64 ) )) wb4_sections;
#define WB4_X( j ) ( 32 * ( j ) - 16 * WB4_ORDER ) /* from the middle of X: all in reach of ldp and stp */
#define WB4_S0( ) \
    __asm__ __volatile__( "stp %[a1], %[b1], [%[s], %[x]]\n\t" \
             "stp %[a2], %[b2], [%[s], %[x] + 16]" \
             : : [a1] "r"( p1a ), [b1] "r"( p1b ), [a2] "r"( p2a ), [b2] "r"( p2b ), [s] "r"( Xm ), [x] "i"( WB4_X( 0 ) ) : "memory" )
#define WB4_S2( j ) do { opus_uint64 ga_, gb_; \
    __asm__ __volatile__( "ldp %[ga], %[gb], [%[G], %[g]]\n\t" \
             "and %[r], %[r], %[ga]\n\t" \
             "and %[r], %[r], %[gb]\n\t" \
             "msub %[a1], %[a1], %[w], %[ga]\n\t" \
             "msub %[b1], %[b1], %[w], %[gb]\n\t" \
             "msub %[a2], %[a2], %[w], %[ga]\n\t" \
             "msub %[b2], %[b2], %[w], %[gb]\n\t" \
             "and %[a1], %[m], %[a1], lsr #12\n\t" \
             "and %[b1], %[m], %[b1], lsr #12\n\t" \
             "and %[a2], %[m], %[a2], lsr #12\n\t" \
             "and %[b2], %[m], %[b2], lsr #12\n\t" \
             "stp %[a1], %[b1], [%[s], %[x]]\n\t" \
             "stp %[a2], %[b2], [%[s], %[x] + 16]" \
             : [ga] "=&r"( ga_ ), [gb] "=&r"( gb_ ), [r] "+&r"( range ), [a1] "+&r"( p1a ), [b1] "+&r"( p1b ), [a2] "+&r"( p2a ), [b2] "+&r"( p2b ) \
             : [w] "r"( w ), [m] "r"( mask ), [s] "r"( Xm ), [G] "r"( sec.G ), [g] "i"( 16 * ( j ) ), [x] "i"( WB4_X( j ) ) \
             : "memory" ); } while( 0 )
#define WB4_S1( j ) do { opus_uint64 ga_, gb_; \
    __asm__ __volatile__( "ldp %[ga], %[gb], [%[G], %[g]]\n\t" \
             "and %[r], %[r], %[ga]\n\t" \
             "and %[r], %[r], %[gb]\n\t" \
             "msub %[a1], %[a1], %[w], %[ga]\n\t" \
             "msub %[b1], %[b1], %[w], %[gb]\n\t" \
             "and %[a1], %[m], %[a1], lsr #12\n\t" \
             "and %[b1], %[m], %[b1], lsr #12\n\t" \
             "stp %[a1], %[b1], [%[s], %[x]]" \
             : [ga] "=&r"( ga_ ), [gb] "=&r"( gb_ ), [r] "+&r"( range ), [a1] "+&r"( p1a ), [b1] "+&r"( p1b ) \
             : [w] "r"( w ), [m] "r"( mask ), [s] "r"( Xm ), [G] "r"( sec.G ), [g] "i"( 16 * ( j ) ), [x] "i"( WB4_X( j ) ) \
             : "memory" ); } while( 0 )
/* The vector half: the survivors' values, picked from both levels or, when they agree, from one */
#define WB4_PICK2( j, out ) \
    __asm__( "ldp q30, q31, [%[s], %[x]]\n\t" \
             "tbl %[o].16b, {v30.16b, v31.16b}, %[i].16b" \
             : [o] "=w"( out ) : [s] "r"( Xm ), [i] "w"( sel ), [x] "i"( WB4_X( j ) ) : "v30", "v31", "memory" )
#define WB4_PICK1( j, out ) out = wb4_tbl1( vreinterpretq_s32_u64( vld1q_u64( (const opus_uint64 *)( Xm + WB4_X( j ) ) ) ), hist )
/* The last section's, which everything waits for: 6 cycles sooner than through memory, but one word a cycle */
#define WB4_PICKW( j, out ) out = wb4_tbl1( vreinterpretq_s32_u64( vcombine_u64( vcreate_u64( p1a ), vcreate_u64( p1b ) ) ), hist )

static OPUS_INLINE int32x4_t wb4_tbl1( int32x4_t a, uint8x16_t idx )
{
    return vreinterpretq_s32_u8( vqtbl1q_u8( vreinterpretq_u8_s32( a ), idx ) );
}

static OPUS_INLINE int32x4_t wb4_tbl2( int32x4_t a, int32x4_t b, uint8x16_t idx )
{
    uint8x16x2_t t;
    t.val[ 0 ] = vreinterpretq_u8_s32( a );
    t.val[ 1 ] = vreinterpretq_u8_s32( b );
    return vreinterpretq_s32_u8( vqtbl2q_u8( t, idx ) );
}

/* The long-term prediction and shaping of num samples, as silk_noise_shape_quantizer_del_dec has them; n_LTP_Q14 comes with the 8
   that rounds the sum it goes into. Writes up to 3 more. */
static OPUS_INLINE void silk_nsq_wb4_pitch(
    opus_int32          LTP_pred_Q14[],
    opus_int32          n_LTP_Q14[],
    const opus_int32    pred_lag_ptr[],
    const opus_int32    shp_lag_ptr[],
    const opus_int16    b_Q14[],
    opus_int32          HarmShapeFIRPacked_Q14,
    opus_int            voiced,
    opus_int            has_lag,
    opus_int            num
)
{
    const int32x4_t harm_lo = vdupq_n_s32( silk_LSHIFT32( HarmShapeFIRPacked_Q14, 16 ) >> 1 );
    const int32x4_t harm_hi = vdupq_n_s32( silk_LSHIFT32( HarmShapeFIRPacked_Q14 >> 16, 15 ) );
    opus_int i, k;
    for( i = 0; i < num; i += 4 ) {
        int32x4_t pred = vdupq_n_s32( 0 ), shp = vdupq_n_s32( 0 );
        if( voiced ) {
            pred = vdupq_n_s32( 2 );
            for( k = 0; k < LTP_ORDER; k++ ) {
                pred = vaddq_s32( pred, vqdmulhq_n_s32( vld1q_s32( &pred_lag_ptr[ i - k ] ), silk_LSHIFT32( (opus_int32)b_Q14[ k ], 15 ) ) );
            }
            pred = vshlq_n_s32( pred, 1 );
        }
        if( has_lag ) {
            shp = vqdmulhq_s32( vqaddq_s32( vld1q_s32( &shp_lag_ptr[ i ] ), vld1q_s32( &shp_lag_ptr[ i - 2 ] ) ), harm_lo );
            shp = vaddq_s32( shp, vqdmulhq_s32( vld1q_s32( &shp_lag_ptr[ i - 1 ] ), harm_hi ) );
            shp = vsubq_s32( pred, vshlq_n_s32( shp, 2 ) );
        }
        shp = vaddq_s32( shp, vdupq_n_s32( 8 ) );
        vst1q_s32( &LTP_pred_Q14[ i ], pred );
        vst1q_s32( &n_LTP_Q14[ i ], shp );
    }
}

/* Not inlined: in the caller's 16 kB frame every spill needs its address computed first. */
static __attribute__(( noinline )) opus_int silk_noise_shape_quantizer_del_dec_wb4_neon(
    silk_nsq_state      *NSQ,                   /* I/O  NSQ state                           */
    NSQ_del_decs_struct *psDelDec,              /* I/O  Delayed decision states             */
    opus_int            signalType,             /* I    Signal type                         */
    const opus_int32    x_Q10[],                /* I                                        */
    opus_int8           pulses[],               /* O                                        */
    opus_int16          xq[],                   /* O                                        */
    opus_int32          sLTP_Q15[],             /* I/O  LTP filter state                    */
    opus_int32          delayedGain_Q10[],      /* I/O  Gain delay buffer                   */
    const opus_int16    a_Q12[],                /* I    Short term prediction coefs         */
    const opus_int16    b_Q14[],                /* I    Long term prediction coefs          */
    const opus_int16    AR_shp_Q13[],           /* I    Noise shaping coefs                 */
    opus_int            lag,                    /* I    Pitch lag                           */
    opus_int32          HarmShapeFIRPacked_Q14, /* I                                        */
    opus_int            Tilt_Q14,               /* I    Spectral tilt                       */
    opus_int32          LF_shp_Q14,             /* I                                        */
    opus_int32          Gain_Q10,               /* I                                        */
    opus_int            Lambda_Q10,             /* I                                        */
    opus_int            offset_Q10,             /* I                                        */
    opus_int            length,                 /* I    Input length                        */
    opus_int            subfr,                  /* I    Subframe number                     */
    opus_int            *smpl_buf_idx,          /* I/O  Index to newest samples in buffers  */
    opus_int            decisionDelay           /* I                                        */
)
{
    wb4_sections sec;
    const opus_uint64 w = WB4_WARP, mask = WB4_MASK;
    int32x4_t   AR[ WB4_ORDER / 4 ], R[ MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER ], a_near;
    int32x4_t   lpc, R1, X0, X1, X2, X3, x_0, x_1, x_2, x_3;
    int32x4_t   Diff, LF_AR, Shape, RD, Seed, SeedInit, LPC_pred, base, sign, sums, AT, n_AR, n_LF, x4, T, X_prev, W, S, P[ 4 ];
    int32x4_t   D1, D2, L1, L2, rd1, rd2, xq_s32x4;
    uint32x4_t  over, lt, best_3, worst, max_worst, min_best;
    uint8x16_t  sel, sel_used, hist, start, perm, block, block_last;
    opus_uint64 p1a, p1b, p2a, p2b, range = WB4_IN_RANGE;
    opus_int32  a_far[ MAX_LPC_ORDER + 4 ], AR_sum = 0, LTP_pred[ MAX_SUB_FRAME_LENGTH + 3 ], n_LTP[ MAX_SUB_FRAME_LENGTH + 3 ];
    opus_int    n = 0, ready = 0, batch, j, k, idx = *smpl_buf_idx, last, merged, merged_used = 0, Winner_col, own0, own1, own2, own3;
    char        *Xm = (char *)sec.X[ 0 ][ WB4_ORDER / 2 ], *Xm_used;
    const opus_int32 *pred_lag_ptr = &sLTP_Q15[ NSQ->sLTP_buf_idx - lag + LTP_ORDER / 2 ];
    const opus_int32 *shp_lag_ptr  = &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2 ];
    opus_int32       *shp_out      = &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - decisionDelay ];
    opus_int32       *pred_out     = &sLTP_Q15[ NSQ->sLTP_buf_idx - decisionDelay ];
    const uint32x4_t up        = vcombine_u32( vcreate_u32( 0x0000000100000000 ), vcreate_u32( 0x0000000300000002 ) );
    const uint32x4_t down      = vsubq_u32( vdupq_n_u32( 3 ), up );
    const uint32x4_t bytes     = vdupq_n_u32( 0x04040404 );
    const uint8x16_t ident     = vreinterpretq_u8_u32( vmlaq_u32( vdupq_n_u32( 0x03020100 ), up, bytes ) );
    const int32x4_t  bias      = vdupq_n_s32( WB4_BIAS );
    const int32x4_t  warp      = vdupq_n_s32( WB4_WARP );
    const int32x4_t  tilt      = vdupq_n_s32( silk_LSHIFT32( Tilt_Q14, 16 ) >> 1 );
    const int32x4_t  LF_lo     = vdupq_n_s32( silk_LSHIFT32( LF_shp_Q14, 16 ) >> 1 );
    const int32x4_t  LF_hi     = vdupq_n_s32( silk_LSHIFT32( LF_shp_Q14 >> 16, 15 ) );
    const int32x4_t  offset    = vdupq_n_s32( offset_Q10 );
    const int32x4_t  lambda    = vdupq_n_s32( Lambda_Q10 );
    const int32x4_t  adjust    = vdupq_n_s32( QUANT_LEVEL_ADJUST_Q10 );
    const int32x4_t  clamp_lo  = vdupq_n_s32( -( 31 << 10 ) - offset_Q10 );
    const int32x4_t  clamp_hi  = vdupq_n_s32( ( 30 << 10 ) - offset_Q10 );
    int32x4_t   AR_const;

    /* What the next sample relies on is collected so that it holds if every lane is below 2^26 */
#define WB4_ABS( v ) vreinterpretq_u32_s32( vabsq_s32( v ) )
#define WB4_SMALL( d ) vqshlq_n_u32( d, 26 - 18 )

    /* ---- Sample n: the pieces. The order they run in is the loop's, below. ---- */

    /* Long-term prediction and shaping, common to all states, for samples n and on: as many as only need finished samples. The */
    /* newest one sample n + i reads is n + i - lag + 2, and those before n - decisionDelay are written. A whole subframe or  */
    /* eight at a time where that allows it: lengths that follow the lag cannot be predicted.                                 */
#define WB4_COMMON( ) do { \
        if( n == ready ) { \
            ready = silk_min_int( length, n + batch ); \
            silk_nsq_wb4_pitch( &LTP_pred[ n ], &n_LTP[ n ], &pred_lag_ptr[ n ], &shp_lag_ptr[ n ], b_Q14, HarmShapeFIRPacked_Q14, \
                signalType == TYPE_VOICED, lag > 0, ready - n ); \
        } \
    } while( 0 )

    /* Everything in the difference from the input but the shaping filter's sum. (base - n_AR - n_LF) >> 4, where n_AR has     */
    /* 8 * the sum: the shift is split into 3 and 1 around it.                                                               */
#define WB4_BASE( ) do { \
        LPC_pred = vshlq_n_s32( lpc, 4 ); \
        base = vaddq_s32( vld1q_dup_s32( &n_LTP[ n ] ), LPC_pred ); \
        /* Generate dither */ \
        Seed = vmlaq_s32( vdupq_n_s32( RAND_INCREMENT ), Seed, vdupq_n_s32( RAND_MULTIPLIER ) ); \
        sign = vshrq_n_s32( Seed, 31 ); \
        AT   = vaddq_s32( vshlq_n_s32( AR_const, 1 ), vqdmulhq_s32( LF_AR, tilt ) ); \
        n_LF = vshlq_n_s32( vaddq_s32( vqdmulhq_s32( Shape, LF_lo ), vqdmulhq_s32( LF_AR, LF_hi ) ), 2 ); \
        sums = vsubq_s32( base, vaddq_s32( n_LF, vshlq_n_s32( AT, 2 ) ) ); \
        sums = vshrq_n_s32( sums, 3 ); \
    } while( 0 )

    /* A section's vector half: its product with the shaping coefficient, and G for the next sample. The products are added up */
    /* in four sums: one would grow as slowly as the sections come, and any delay add up. The last section's stays in W.       */
#define WB4_V( j, pick ) do { int32x4_t X_; \
        pick( j, X_ ); \
        W = vqdmulhq_laneq_s32( X_, AR[ (j) / 4 ], (j) % 4 ); \
        if( (j) < 4 ) { P[ (j) % 4 ] = W; } else if( (j) < WB4_ORDER - 1 ) { P[ (j) % 4 ] = vaddq_s32( P[ (j) % 4 ], W ); } \
        if( (j) > 0 ) { \
            const int32x4_t g_ = vmlaq_s32( vshlq_n_s32( X_prev, 12 ), X_, warp ); \
            vst1q_u64( sec.G[ j ], vreinterpretq_u64_s32( g_ ) ); \
        } else { \
            T = vshrq_n_s32( vmulq_s32( X_, warp ), 12 ); /* + 983 * WB4_BIAS / 2^12, an integer */ \
        } \
        X_prev = X_; } while( 0 )

    /* A cost and its state's number in one lane, so that a minimum finds both, and the first of equals. Costs are below 2^30: */
    /* 2^29 at the start of a sample, which adds less than 2^17 and 2^27 for an expired state.                                 */
#define WB4_KEYS( v, number ) vsliq_n_u32( number, vreinterpretq_u32_s32( v ), 2 )

    /* Best and second level of each state; the winner; increase RD values of expired states */
#define WB4_FIN_COST( ) do { \
        lt  = vcltq_s32( rd1, rd2 ); \
        S   = vminq_s32( rd1, rd2 ); \
        rd2 = vaddq_s32( RD, vmaxq_s32( rd1, rd2 ) ); \
        RD  = vaddq_s32( RD, S ); \
        idx  = idx ? idx - 1 : DECISION_DELAY - 1; \
        last = idx + decisionDelay; \
        if( last >= DECISION_DELAY ) last -= DECISION_DELAY; \
        own0 = psDelDec->owner[ 0 ][ last ]; \
        own1 = psDelDec->owner[ 1 ][ last ]; \
        own2 = psDelDec->owner[ 2 ][ last ]; \
        own3 = psDelDec->owner[ 3 ][ last ]; \
        Winner_col = own0; \
        if( ( own0 ^ own1 ) | ( own0 ^ own2 ) | ( own0 ^ own3 ) ) { \
            const opus_int32 *rand = psDelDec->RandState[ last ]; \
            int32x4_t e = vdupq_n_s32( rand[ own0 ] ); \
            e = vsetq_lane_s32( rand[ own1 ], e, 1 ); \
            e = vsetq_lane_s32( rand[ own2 ], e, 2 ); \
            e = vsetq_lane_s32( rand[ own3 ], e, 3 ); \
            Winner_col = psDelDec->owner[ vminvq_u32( WB4_KEYS( RD, up ) ) & 3 ][ last ]; \
            e   = vreinterpretq_s32_u32( vshrq_n_u32( vmvnq_u32( vceqq_s32( e, vdupq_n_s32( rand[ Winner_col ] ) ) ), 5 ) ); \
            RD  = vaddq_s32( RD, e ); \
            rd2 = vaddq_s32( rd2, e ); \
        } \
    } while( 0 )
    /* Find worst in first set and best in second set; replace the one if the other is better */
#define WB4_FIN_WORST( ) do { worst = WB4_KEYS( RD, down ); max_worst = vdupq_n_u32( vmaxvq_u32( worst ) ); } while( 0 )
#define WB4_FIN_BEST( )  do { min_best = vdupq_n_u32( vminvq_u32( WB4_KEYS( rd2, up ) ) ); } while( 0 )
    /* perm: ident, but the lane to replace comes from lane 4 + (the best's number). sel: where the filter's and the levels'   */
    /* survivors come from, 16 bytes a level. hist: the same for what a state had before.                                     */
#define WB4_FIN_PICK( ) do { \
        uint8x16_t s1_, s2_; \
        best_3 = vorrq_u32( min_best, vdupq_n_u32( 3 ) ); \
        perm = vbslq_u8( vreinterpretq_u8_u32( vandq_u32( vceqq_u32( worst, max_worst ), vcgtq_u32( max_worst, best_3 ) ) ), \
            vreinterpretq_u8_u32( vmlaq_u32( vdupq_n_u32( 0x13121110 ), vandq_u32( min_best, vdupq_n_u32( 3 ) ), bytes ) ), ident ); \
        s1_  = vorrq_u8( ident, vbicq_u8( vdupq_n_u8( 16 ), vreinterpretq_u8_u32( lt ) ) ); \
        s2_  = veorq_u8( s1_, vdupq_n_u8( 16 ) ); \
        sel_used = sel; \
        sel  = vreinterpretq_u8_s32( wb4_tbl2( vreinterpretq_s32_u8( s1_ ), vreinterpretq_s32_u8( s2_ ), perm ) ); \
        hist = vandq_u8( perm, vdupq_n_u8( 15 ) ); \
        RD   = wb4_tbl2( RD, rd2, perm ); \
    } while( 0 )
#define WB4_FIN_OWNER( ) do { \
        const opus_int64  w_ = vgetq_lane_u32( max_worst, 0 ), b_ = vgetq_lane_u32( min_best, 0 ); \
        const opus_int    to = ~(opus_int)w_ & 3; \
        /* to itself if the best is not better; written as a comparison it becomes a branch */ \
        const opus_int    from = to ^ ( ( to ^ (opus_int)b_ ) & 3 & (opus_int)( ( ( b_ | 3 ) - w_ ) >> 63 ) ); \
        opus_uint8       *owner_to   = psDelDec->owner[ to ]; \
        const opus_uint8 *owner_from = psDelDec->owner[ from ]; \
        const uint8x16_t  o0 = vld1q_u8( owner_from ), o1 = vld1q_u8( owner_from + 16 ), o2 = vld1q_u8( owner_from + 32 ); \
        vst1q_u8( owner_to, o0 ); vst1q_u8( owner_to + 16, o1 ); vst1q_u8( owner_to + 32, o2 ); \
        for( k = 0; k < NEON_MAX_DEL_DEC_STATES; k++ ) { \
            psDelDec->owner[ k ][ idx ] = (opus_uint8)k; \
        } \
    } while( 0 )
    /* Write samples from winner to output and long-term filter states */
#define WB4_FIN_OUT( ) do { \
        if( subfr > 0 || n >= decisionDelay ) { \
            pulses[  n - decisionDelay ] = (opus_int8)silk_RSHIFT_ROUND( psDelDec->Q_Q10[ last ][ Winner_col ], 10 ); \
            xq[ n - decisionDelay ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND( \
                silk_SMULWW( psDelDec->Xq_Q14[ last ][ Winner_col ], delayedGain_Q10[ last ] ), 8 ) ); \
            shp_out[  n ] = psDelDec->Shape_Q14[ last ][ Winner_col ]; \
            pred_out[ n ] = psDelDec->Pred_Q15[  last ][ Winner_col ]; \
        } \
    } while( 0 )
#define WB4_FIN_STATE( ) do { \
        Diff     = wb4_tbl2( D1, D2, sel ); \
        xq_s32x4 = vaddq_s32( Diff, x4 ); \
        L1       = wb4_tbl2( L1, L2, sel ); \
        LF_AR    = vsubq_s32( Diff, wb4_tbl1( n_AR, hist ) ); \
        Shape    = vsubq_s32( LF_AR, wb4_tbl1( n_LF, hist ) ); \
        Seed     = vaddq_s32( wb4_tbl1( Seed, hist ), vrshrq_n_s32( L1, 10 ) ); \
        block    = vqtbl1q_u8( block, hist ); \
    } while( 0 )
#define WB4_FIN_RINGS( ) do { \
        vst1q_s32( psDelDec->Xq_Q14[ idx ], xq_s32x4 ); \
        vst1q_s32( psDelDec->Q_Q10[ idx ], L1 ); \
        vst1q_s32( psDelDec->Pred_Q15[ idx ], vshlq_n_s32( vsubq_s32( xq_s32x4, wb4_tbl1( LPC_pred, hist ) ), 1 ) ); \
        vst1q_s32( psDelDec->Shape_Q14[ idx ], Shape ); \
        vst1q_s32( psDelDec->RandState[ idx ], Seed ); \
        delayedGain_Q10[ idx ] = Gain_Q10; \
    } while( 0 )
    /* Short-term prediction. Taps 3 to 15 work on blocks of four samples: X0-X3 are the last whole block, R[ t ] is what sample */
    /* t's prediction has so far. Both are in the order the states had at the start of this block; block has the replacements  */
    /* since then, block_last those of the block before, which the sums from that time have yet to follow.                      */
#define WB4_FAR_TAPS( t, c ) do { \
        const int32x4_t c_ = vld1q_s32( c ); \
        t = vaddq_s32( t, vaddq_s32( vaddq_s32( vqdmulhq_laneq_s32( X3, c_, 0 ), vqdmulhq_laneq_s32( X2, c_, 1 ) ), \
                                     vaddq_s32( vqdmulhq_laneq_s32( X1, c_, 2 ), vqdmulhq_laneq_s32( X0, c_, 3 ) ) ) ); } while( 0 )
#define WB4_FAR12( ) do { int32x4_t t_ = vdupq_n_s32( MAX_LPC_ORDER / 2 ); WB4_FAR_TAPS( t_, &a_far[ ( n & 3 ) + 12 ] ); R[ n + 12 ] = t_; } while( 0 )
#define WB4_FAR8( )  do { int32x4_t t_ = wb4_tbl1( R[ n + 8 ], block_last ); WB4_FAR_TAPS( t_, &a_far[ ( n & 3 ) + 8 ] ); R[ n + 8 ] = t_; } while( 0 )
#define WB4_FAR4( )  do { int32x4_t t_ = wb4_tbl1( R[ n + 4 ], block_last ); WB4_FAR_TAPS( t_, &a_far[ ( n & 3 ) + 4 ] ); R[ n + 4 ] = t_; } while( 0 )
#define WB4_FAR1( )  do { \
        if( ( n & 3 ) != 3 ) { \
            R1 = wb4_tbl1( R[ n + 1 ], block_last ); WB4_FAR_TAPS( R1, &a_far[ ( n & 3 ) + 1 ] ); \
        } else { \
            R1 = R[ n + 1 ]; /* after WB4_FAR4 */ \
        } \
    } while( 0 )
#define WB4_NEAR( ) do { \
        x_3 = wb4_tbl1( x_2, hist ); \
        x_2 = wb4_tbl1( x_1, hist ); \
        x_1 = wb4_tbl1( x_0, hist ); \
        x_0 = xq_s32x4; \
        lpc = vaddq_s32( vaddq_s32( wb4_tbl1( R1, block ), vqdmulhq_laneq_s32( x_2, a_near, 2 ) ), \
                         vaddq_s32( vqdmulhq_laneq_s32( x_1, a_near, 1 ), vqdmulhq_laneq_s32( x_0, a_near, 0 ) ) ); \
        if( ( n & 3 ) == 3 ) { \
            lpc = vaddq_s32( lpc, vqdmulhq_laneq_s32( x_3, a_near, 3 ) ); \
            X0 = x_3; X1 = x_2; X2 = x_1; X3 = x_0; \
            start = vqtbl1q_u8( start, block ); \
            block_last = block; \
            block = ident; \
        } \
    } while( 0 )

    /* Load the states */
    Diff     = vld1q_s32( psDelDec->Diff_Q14 );
    LF_AR    = vld1q_s32( psDelDec->LF_AR_Q14 );
    Shape    = vld1q_s32( psDelDec->Shape_Q14[ idx ] );
    RD       = vld1q_s32( psDelDec->RD_Q10 );
    Seed     = vld1q_s32( psDelDec->Seed );
    SeedInit = vld1q_s32( psDelDec->SeedInit );
    for( j = 0; j < WB4_ORDER; j += 8 ) {
        const int16x8_t c = vld1q_s16( &AR_shp_Q13[ j ] );
        AR[ j / 4 + 0 ] = vshll_n_s16( vget_low_s16( c ), 15 );
        AR[ j / 4 + 1 ] = vshll_n_s16( vget_high_s16( c ), 15 );
        AR_sum += vaddlvq_s16( c );
    }
    /* 12 is half the order, against the rounding down; the bias times AR_shp_Q13 >> 16 is an integer */
    AR_const = vdupq_n_s32( WB4_ORDER / 2 - ( WB4_BIAS >> 16 ) * AR_sum );
    for( j = 0; j < MAX_LPC_ORDER; j += 8 ) {
        const int16x8_t c = vld1q_s16( &a_Q12[ j ] );
        vst1q_s32( &a_far[ j + 0 ], vshll_n_s16( vget_low_s16( c ), 15 ) );
        vst1q_s32( &a_far[ j + 4 ], vshll_n_s16( vget_high_s16( c ), 15 ) );
    }
    a_near = vld1q_s32( a_far );
    a_far[ 0 ] = a_far[ 1 ] = a_far[ 2 ] = 0;                               /* these are a_near's */
    vst1q_s32( &a_far[ MAX_LPC_ORDER ], vdupq_n_s32( 0 ) );
    /* The blocks before the last one, in the sums of the first three */
    for( j = 0; j < 12; j++ ) {
        R[ j ] = vdupq_n_s32( MAX_LPC_ORDER / 2 );
    }
    for( k = NSQ_LPC_BUF_LENGTH - 16; k < NSQ_LPC_BUF_LENGTH - 4; k += 4 ) {
        X0 = vld1q_s32( psDelDec->sLPC_Q14[ k + 0 ] );
        X1 = vld1q_s32( psDelDec->sLPC_Q14[ k + 1 ] );
        X2 = vld1q_s32( psDelDec->sLPC_Q14[ k + 2 ] );
        X3 = vld1q_s32( psDelDec->sLPC_Q14[ k + 3 ] );
        for( j = 0; j < k + 20 - NSQ_LPC_BUF_LENGTH; j++ ) {
            WB4_FAR_TAPS( R[ j ], &a_far[ NSQ_LPC_BUF_LENGTH - 4 - k + j ] );
        }
    }
    X0 = x_3 = vld1q_s32( psDelDec->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 4 ] );
    X1 = x_2 = vld1q_s32( psDelDec->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 3 ] );
    X2 = x_1 = vld1q_s32( psDelDec->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 2 ] );
    X3 = x_0 = vld1q_s32( psDelDec->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 1 ] );
    lpc = vaddq_s32( vaddq_s32( R[ 0 ], vqdmulhq_laneq_s32( x_3, a_near, 3 ) ), vaddq_s32( vqdmulhq_laneq_s32( x_2, a_near, 2 ),
        vaddq_s32( vqdmulhq_laneq_s32( x_1, a_near, 1 ), vqdmulhq_laneq_s32( x_0, a_near, 0 ) ) ) );
    batch = lag > 0 ? silk_max_int( lag - decisionDelay - LTP_ORDER / 2, 1 ) : length;
    if( batch < length && batch > 8 ) {
        batch = 8;
    }
    WB4_COMMON( );
    over = vorrq_u32( vorrq_u32( WB4_ABS( LF_AR ), WB4_ABS( Shape ) ), vshrq_n_u32( vreinterpretq_u32_s32( RD ), 3 ) );
    over = vorrq_u32( over, WB4_SMALL( WB4_ABS( Diff ) ) );
    X_prev = vdupq_n_s32( 0 );
    for( j = 0; j < WB4_ORDER; j++ ) {
        int32x4_t X = vld1q_s32( psDelDec->sAR2_Q14[ j ] );
        over = vorrq_u32( over, WB4_SMALL( WB4_ABS( X ) ) );
        X = vaddq_s32( X, bias );
        X_prev = vmlaq_s32( vshlq_n_s32( X_prev, 12 ), X, warp );
        vst1q_u64( sec.G[ j ], vreinterpretq_u64_s32( X_prev ) );
        if( j > 0 ) {
            over = vorrq_u32( over, vcgezq_s32( X_prev ) );
        }
        X_prev = X;
    }
    X_prev = vaddq_s32( Diff, vaddq_s32( bias, vshrq_n_s32( vmulq_s32( vld1q_s32( psDelDec->sAR2_Q14[ 0 ] ), warp ), 12 ) ) );
    over = vorrq_u32( over, WB4_ABS( vaddq_s32( vdupq_n_s32( n_LTP[ 0 ] ), vshlq_n_s32( lpc, 4 ) ) ) );
    if( vmaxvq_u32( over ) >= 1U << 26 ) {
        return 0;
    }
    WB4_BASE( );
    p1a = p2a = vgetq_lane_u64( vreinterpretq_u64_s32( X_prev ), 0 );
    p1b = p2b = vgetq_lane_u64( vreinterpretq_u64_s32( X_prev ), 1 );
    sel = sel_used = hist = start = block = block_last = ident;

    /* The first sample's sections, both levels the same */
    WB4_S0( );
#define WB4_ALL( M ) M(  1 ) M(  2 ) M(  3 ) M(  4 ) M(  5 ) M(  6 ) M(  7 ) M(  8 ) M(  9 ) M( 10 ) M( 11 ) M( 12 ) \
                     M( 13 ) M( 14 ) M( 15 ) M( 16 ) M( 17 ) M( 18 ) M( 19 ) M( 20 ) M( 21 ) M( 22 ) M( 23 )
#define WB4_S2_( j ) WB4_S2( j );
#define WB4_V2_( j ) WB4_V( j, WB4_PICK2 );
    WB4_ALL( WB4_S2_ )
    WB4_V( 0, WB4_PICK2 );
    WB4_ALL( WB4_V2_ )
    merged = 0;

    for( ; ; ) {
        /* ---- Quantise sample n: r = +-( x - ( sums - the filter's sum ) ), limited, less the offset. -+t = ( t ^ ~sign ) + 1 + sign ---- */
        {
            const int32x4_t x = vdupq_n_s32( x_Q10[ n ] ), zero = vdupq_n_s32( 0 );
            int32x4_t u, ge0, ge1, gem1, frac, d1, d2, b4, flip, W0;
            S    = vaddq_s32( vaddq_s32( P[ 0 ], P[ 3 ] ), vaddq_s32( P[ 1 ], P[ 2 ] ) );
            u    = veorq_s32( vhsubq_s32( vsubq_s32( sums, S ), W ), vmvnq_s32( sign ) );
            u    = vaddq_s32( u, vsubq_s32( veorq_s32( x, sign ), vdupq_n_s32( offset_Q10 - 1 ) ) );
            u    = vminq_s32( vmaxq_s32( u, clamp_lo ), clamp_hi );

            /* The levels around it: level q is 1024 * q + offset, 80 nearer to zero unless q is 0, and costs lambda times its size */
            ge0  = vandq_s32( vreinterpretq_s32_u32( vcgeq_s32( u, zero ) ), adjust );
            ge1  = vandq_s32( vreinterpretq_s32_u32( vcgeq_s32( u, vdupq_n_s32( 1024 ) ) ), adjust );
            gem1 = vandq_s32( vreinterpretq_s32_u32( vcgeq_s32( u, vdupq_n_s32( -1024 ) ) ), adjust );
            frac = vsubq_s32( vandq_s32( u, vdupq_n_s32( 1023 ) ), adjust );
            d1   = vaddq_s32( frac, vaddq_s32( ge0, ge1 ) );
            d2   = vaddq_s32( vsubq_s32( frac, vdupq_n_s32( 1024 ) ), vaddq_s32( ge0, gem1 ) );
            u    = vaddq_s32( u, offset );
            L1   = vsubq_s32( u, d1 );
            L2   = vsubq_s32( u, d2 );

            /* Diff_Q14 = +-level + predictions - x for both, and the filter's first section of the next sample, X[0] < 2^20 */
            x4   = vshlq_n_s32( x, 4 );
            b4   = vaddq_s32( vsubq_s32( vld1q_dup_s32( &LTP_pred[ n ] ), x4 ), LPC_pred );
            flip = vshlq_n_s32( vorrq_s32( sign, vdupq_n_s32( 1 ) ), 4 );                                       /* +-16 */
            D1   = vmlaq_s32( b4, L1, flip );
            D2   = vmlaq_s32( b4, L2, flip );
            W0   = vaddq_s32( T, vdupq_n_s32( WB4_BIAS - ( WB4_WARP * WB4_BIAS >> 12 ) ) );
            {
                const uint64x2_t v1 = vreinterpretq_u64_s32( vaddq_s32( D1, W0 ) ), v2 = vreinterpretq_u64_s32( vaddq_s32( D2, W0 ) );
                p1a = vgetq_lane_u64( v1, 0 ); p2a = vgetq_lane_u64( v2, 0 );
                p1b = vgetq_lane_u64( v1, 1 ); p2b = vgetq_lane_u64( v2, 1 );
                over = vqshlq_n_u32( vreinterpretq_u32_u64( vorrq_u64( v1, v2 ) ), 26 - 20 );
            }
            rd1  = vshrq_n_s32( vmlaq_s32( vmulq_s32( d1, d1 ), vabsq_s32( L1 ), lambda ), 10 );
            rd2  = vshrq_n_s32( vmlaq_s32( vmulq_s32( d2, d2 ), vabsq_s32( L2 ), lambda ), 10 );
            n_AR = vshlq_n_s32( vaddq_s32( vshlq_n_s32( vaddq_s32( S, W ), 1 ), AT ), 2 );
        }
        Xm_used     = Xm;
        merged_used = merged;
        if( n == length - 1 ) {
            WB4_FIN_COST( ); WB4_FIN_WORST( ); WB4_FIN_BEST( ); WB4_FIN_PICK( ); WB4_FIN_OUT( ); WB4_FIN_OWNER( ); WB4_FIN_STATE( ); WB4_FIN_RINGS( );
            n++;
            break;
        }

        /* ---- The search's decision on sample n, while sample n + 1 goes through the filter ----                                */
        /* The sections are a chain the core has to walk step by step, and it can only look some six of them ahead: what does not */
        /* depend on them must stand between them. The order was found by trying a few thousand on a Neoverse-V3; what it has to  */
        /* keep: COST, WORST and BEST, PICK, STATE, NEAR; FAR4 before FAR1, all FARs before NEAR; OUT before OWNER; and a section */
        /* after PICK and its first half.                                                                                        */
        Xm = (char *)sec.X[ ( n + 1 ) & 1 ][ WB4_ORDER / 2 ];
        WB4_S0( );
        WB4_S2(  1 ); WB4_FIN_COST( ); WB4_FAR12( );
        WB4_S2(  2 ); WB4_FIN_BEST( ); WB4_FIN_OUT( ); WB4_FIN_WORST( ); WB4_FAR4( ); WB4_FAR8( );
        WB4_S2(  3 );
        WB4_S2(  4 ); WB4_FIN_PICK( ); WB4_FAR1( ); WB4_FIN_STATE( );
        WB4_S2(  5 ); WB4_NEAR( );
        WB4_S2(  6 ); WB4_V(  0, WB4_PICK2 );
        WB4_S2(  7 ); WB4_V(  1, WB4_PICK2 ); WB4_V(  2, WB4_PICK2 ); WB4_FIN_OWNER( );
        WB4_S2(  8 );
        WB4_S2(  9 ); WB4_V(  3, WB4_PICK2 ); WB4_V(  4, WB4_PICK2 );
        WB4_S2( 10 ); WB4_FIN_RINGS( );
        WB4_S2( 11 );
        /* The two levels enter 1024 << 4 apart and a section takes the difference down to 983 / 4096 of it, so by now they nearly */
        /* always agree in every bit, and then they do to the end.                                                                 */
        merged = ( ( p1a ^ p2a ) | ( p1b ^ p2b ) ) == 0;
        if( merged ) {
            WB4_S1( 12 );
            WB4_S1( 13 );
            WB4_S1( 14 );
            WB4_S1( 15 ); WB4_V(  5, WB4_PICK2 ); WB4_V(  6, WB4_PICK2 );
            WB4_S1( 16 ); WB4_V(  7, WB4_PICK2 ); WB4_V(  8, WB4_PICK2 );
            WB4_S1( 17 ); WB4_V(  9, WB4_PICK2 ); n++; WB4_COMMON( ); WB4_BASE( ); WB4_V( 10, WB4_PICK2 );
            WB4_V( 11, WB4_PICK2 );
            WB4_S1( 18 ); WB4_V( 12, WB4_PICK1 );
            WB4_S1( 19 );
            WB4_S1( 20 );
            WB4_S1( 21 ); WB4_V( 13, WB4_PICK1 ); WB4_V( 14, WB4_PICK1 );
            WB4_S1( 22 ); WB4_V( 15, WB4_PICK1 ); WB4_V( 16, WB4_PICK1 ); WB4_V( 17, WB4_PICK1 );
            WB4_V( 18, WB4_PICK1 ); WB4_V( 19, WB4_PICK1 );
            WB4_S1( 23 ); WB4_V( 20, WB4_PICK1 ); WB4_V( 21, WB4_PICK1 ); WB4_V( 22, WB4_PICK1 );
            WB4_V( 23, WB4_PICKW );
        } else {
            WB4_S2( 12 );
            WB4_S2( 13 );
            WB4_S2( 14 );
            WB4_S2( 15 ); WB4_V(  5, WB4_PICK2 ); WB4_V(  6, WB4_PICK2 );
            WB4_S2( 16 ); WB4_V(  7, WB4_PICK2 ); WB4_V(  8, WB4_PICK2 );
            WB4_S2( 17 ); WB4_V(  9, WB4_PICK2 ); n++; WB4_COMMON( ); WB4_BASE( ); WB4_V( 10, WB4_PICK2 );
            WB4_V( 11, WB4_PICK2 );
            WB4_S2( 18 ); WB4_V( 12, WB4_PICK2 );
            WB4_S2( 19 );
            WB4_S2( 20 );
            WB4_S2( 21 ); WB4_V( 13, WB4_PICK2 ); WB4_V( 14, WB4_PICK2 );
            WB4_S2( 22 ); WB4_V( 15, WB4_PICK2 ); WB4_V( 16, WB4_PICK2 ); WB4_V( 17, WB4_PICK2 );
            WB4_V( 18, WB4_PICK2 ); WB4_V( 19, WB4_PICK2 );
            WB4_S2( 23 ); WB4_V( 20, WB4_PICK2 ); WB4_V( 21, WB4_PICK2 ); WB4_V( 22, WB4_PICK2 );
            WB4_V( 23, WB4_PICK2 );
        }

        over = vorrq_u32( over, vorrq_u32( WB4_ABS( LF_AR ), vorrq_u32( WB4_ABS( Shape ), WB4_ABS( base ) ) ) );
        over = vorrq_u32( over, vshrq_n_u32( vreinterpretq_u32_s32( RD ), 3 ) );
        if( ( vmaxvq_u32( over ) >> 26 ) | ( ~range & WB4_IN_RANGE ) ) {
            /* Sample n is not for this loop. Its dither has been drawn: take that back. */
            Seed = vld1q_s32( psDelDec->RandState[ idx ] );
            break;
        }
    }

    /* Store the states as the general loop keeps them */
    start    = vqtbl1q_u8( start, block );
    SeedInit = wb4_tbl1( SeedInit, start );
    for( j = 0; j < WB4_ORDER; j++ ) {
        const opus_uint64 *X = (const opus_uint64 *)( Xm_used + WB4_X( j ) );
        const int32x4_t t = wb4_tbl2( vreinterpretq_s32_u64( vld1q_u64( X ) ),
            vreinterpretq_s32_u64( vld1q_u64( X + ( merged_used && j >= 12 ? 0 : 2 ) ) ), sel_used );
        vst1q_s32( psDelDec->sAR2_Q14[ j ], wb4_tbl1( vsubq_s32( t, bias ), hist ) );
    }
    for( j = n; j < n + NSQ_LPC_BUF_LENGTH; j++ ) {
        /* row j is sample j - NSQ_LPC_BUF_LENGTH */
        const opus_int age = n - 1 - ( j - NSQ_LPC_BUF_LENGTH );
        if( j < NSQ_LPC_BUF_LENGTH ) {
            vst1q_s32( psDelDec->sLPC_Q14[ j ], wb4_tbl1( vld1q_s32( psDelDec->sLPC_Q14[ j ] ), start ) );
        } else {
            const opus_int slot = idx + age < DECISION_DELAY ? idx + age : idx + age - DECISION_DELAY;
            for( k = 0; k < NEON_MAX_DEL_DEC_STATES; k++ ) {
                psDelDec->sLPC_Q14[ j ][ k ] = psDelDec->Xq_Q14[ slot ][ psDelDec->owner[ k ][ slot ] ];
            }
        }
    }
    vst1q_s32( psDelDec->Diff_Q14, Diff );
    vst1q_s32( psDelDec->LF_AR_Q14, LF_AR );
    vst1q_s32( psDelDec->RD_Q10, RD );
    vst1q_s32( psDelDec->Seed, Seed );
    vst1q_s32( psDelDec->SeedInit, SeedInit );
    NSQ->sLTP_shp_buf_idx += n;
    NSQ->sLTP_buf_idx     += n;
    *smpl_buf_idx = idx;
    return n;
}

static OPUS_INLINE void silk_noise_shape_quantizer_del_dec_neon(
    silk_nsq_state      *NSQ,                   /* I/O  NSQ state                           */
    NSQ_del_decs_struct psDelDec[],             /* I/O  Delayed decision states             */
    opus_int            signalType,             /* I    Signal type                         */
    const opus_int32    x_Q10[],                /* I                                        */
    opus_int8           pulses[],               /* O                                        */
    opus_int16          xq[],                   /* O                                        */
    opus_int32          sLTP_Q15[],             /* I/O  LTP filter state                    */
    opus_int32          delayedGain_Q10[],      /* I/O  Gain delay buffer                   */
    const opus_int16    a_Q12[],                /* I    Short term prediction coefs         */
    const opus_int16    b_Q14[],                /* I    Long term prediction coefs          */
    const opus_int16    AR_shp_Q13[],           /* I    Noise shaping coefs                 */
    opus_int            lag,                    /* I    Pitch lag                           */
    opus_int32          HarmShapeFIRPacked_Q14, /* I                                        */
    opus_int            Tilt_Q14,               /* I    Spectral tilt                       */
    opus_int32          LF_shp_Q14,             /* I                                        */
    opus_int32          Gain_Q16,               /* I                                        */
    opus_int            Lambda_Q10,             /* I                                        */
    opus_int            offset_Q10,             /* I                                        */
    opus_int            length,                 /* I    Input length                        */
    opus_int            subfr,                  /* I    Subframe number                     */
    opus_int            shapingLPCOrder,        /* I    Shaping LPC filter order            */
    opus_int            predictLPCOrder,        /* I    Prediction filter order             */
    opus_int            warping_Q16,            /* I                                        */
    opus_int            nStatesDelayedDecision, /* I    Number of states in decision tree   */
    opus_int            *smpl_buf_idx,          /* I/O  Index to newest samples in buffers  */
    opus_int            decisionDelay,          /* I                                        */
    opus_int            use_neon4_c10_copy      /* I    Use narrow four-state copy          */
)
{
    opus_int     i, j, k, first, Winner_ind, Winner_col, RDmin_ind, RDmax_ind, last_smple_idx;
    opus_int32   Winner_rand_state;
    opus_int32   LTP_pred_Q14, n_LTP_Q14;
    opus_int32   RDmin_Q10, RDmax_Q10;
    opus_int32   Gain_Q10;
    opus_int32   *pred_lag_ptr, *shp_lag_ptr;
    opus_int32   a_Q12_arch[MAX_LPC_ORDER];
    const int32x2_t warping_Q16_s32x2 = vdup_n_s32( silk_LSHIFT32( warping_Q16, 16 ) >> 1 );
    const opus_int32 LF_shp_Q29 = silk_LSHIFT32( LF_shp_Q14, 16 ) >> 1;
    opus_int32 AR_shp_Q28[ MAX_SHAPE_LPC_ORDER ];
    const uint32x4_t rand_multiplier_u32x4 = vdupq_n_u32( RAND_MULTIPLIER );
    const uint32x4_t rand_increment_u32x4 = vdupq_n_u32( RAND_INCREMENT );

    VARDECL( NSQ_samples_struct, psSampleState );
    SAVE_STACK;

    silk_assert( nStatesDelayedDecision > 0 );
    silk_assert( ( shapingLPCOrder & 1 ) == 0 );   /* check that order is even */
    ALLOC( psSampleState, 2, NSQ_samples_struct );
    OPUS_CLEAR(psSampleState, 2);
    Gain_Q10     = silk_RSHIFT( Gain_Q16, 6 );

    first = 0;
    if( nStatesDelayedDecision == 4 && shapingLPCOrder == WB4_ORDER && predictLPCOrder == MAX_LPC_ORDER &&
        warping_Q16 == 16 * WB4_WARP && Lambda_Q10 >= 0 && Lambda_Q10 <= 2048 ) {
        first = silk_noise_shape_quantizer_del_dec_wb4_neon( NSQ, psDelDec, signalType, x_Q10, pulses, xq, sLTP_Q15, delayedGain_Q10,
            a_Q12, b_Q14, AR_shp_Q13, lag, HarmShapeFIRPacked_Q14, Tilt_Q14, LF_shp_Q14, Gain_Q10, Lambda_Q10, offset_Q10, length,
            subfr, smpl_buf_idx, decisionDelay );
        if( first == length ) {
            /* All done. Not only to save time: the last subframe leaves sLTP_shp_buf_idx at the end of the buffer, and with */
            /* lag 0 the pointer below would be behind it.                                                                  */
            silk_memcpy( psDelDec->sLPC_Q14[ 0 ], psDelDec->sLPC_Q14[ length ], NEON_MAX_DEL_DEC_STATES * NSQ_LPC_BUF_LENGTH * sizeof( opus_int32 ) );
            RESTORE_STACK;
            return;
        }
    }

    shp_lag_ptr  = &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2 ];
    pred_lag_ptr = &sLTP_Q15[ NSQ->sLTP_buf_idx - lag + LTP_ORDER / 2 ];

    for( i = 0; i < ( MAX_SHAPE_LPC_ORDER - 7 ); i += 8 ) {
      const int16x8_t t_s16x8 = vld1q_s16( AR_shp_Q13 +  i );
      vst1q_s32( AR_shp_Q28 + i + 0, vshll_n_s16( vget_low_s16(  t_s16x8 ), 15 ) );
      vst1q_s32( AR_shp_Q28 + i + 4, vshll_n_s16( vget_high_s16( t_s16x8 ), 15 ) );
    }

    for( ; i < MAX_SHAPE_LPC_ORDER; i++ ) {
      AR_shp_Q28[i] = silk_LSHIFT32( AR_shp_Q13[i], 15 );
    }

    silk_short_prediction_create_arch_coef_neon_local( a_Q12_arch, a_Q12, predictLPCOrder );

    for( i = first; i < length; i++ ) {
        int32x4_t Seed_s32x4, LPC_pred_Q14_s32x4;
        int32x4_t sign_s32x4, tmp1_s32x4, tmp2_s32x4;
        int32x4_t n_AR_Q14_s32x4, n_LF_Q14_s32x4;
        int32x2_t AR_shp_Q28_s32x2;
        int16x4_t r_Q10_s16x4, rr_Q10_s16x4;

        /* Perform common calculations used in all states */

        /* Long-term prediction */
        if( signalType == TYPE_VOICED ) {
            /* Unrolled loop */
            /* Avoids introducing a bias because silk_SMLAWB() always rounds to -inf */
            LTP_pred_Q14 = 2;
            LTP_pred_Q14 = silk_SMLAWB( LTP_pred_Q14, pred_lag_ptr[  0 ], b_Q14[ 0 ] );
            LTP_pred_Q14 = silk_SMLAWB( LTP_pred_Q14, pred_lag_ptr[ -1 ], b_Q14[ 1 ] );
            LTP_pred_Q14 = silk_SMLAWB( LTP_pred_Q14, pred_lag_ptr[ -2 ], b_Q14[ 2 ] );
            LTP_pred_Q14 = silk_SMLAWB( LTP_pred_Q14, pred_lag_ptr[ -3 ], b_Q14[ 3 ] );
            LTP_pred_Q14 = silk_SMLAWB( LTP_pred_Q14, pred_lag_ptr[ -4 ], b_Q14[ 4 ] );
            LTP_pred_Q14 = silk_LSHIFT( LTP_pred_Q14, 1 );                          /* Q13 -> Q14 */
            pred_lag_ptr++;
        } else {
            LTP_pred_Q14 = 0;
        }

        /* Long-term shaping */
        if( lag > 0 ) {
            /* Symmetric, packed FIR coefficients */
            n_LTP_Q14 = silk_SMULWB( silk_ADD_SAT32( shp_lag_ptr[ 0 ], shp_lag_ptr[ -2 ] ), HarmShapeFIRPacked_Q14 );
            n_LTP_Q14 = silk_SMLAWT( n_LTP_Q14, shp_lag_ptr[ -1 ],                      HarmShapeFIRPacked_Q14 );
            n_LTP_Q14 = silk_SUB_LSHIFT32( LTP_pred_Q14, n_LTP_Q14, 2 );            /* Q12 -> Q14 */
            shp_lag_ptr++;
        } else {
            n_LTP_Q14 = 0;
        }

        /* Generate dither */
        Seed_s32x4 = vld1q_s32( psDelDec->Seed );
        Seed_s32x4 = vreinterpretq_s32_u32( vmlaq_u32( rand_increment_u32x4, vreinterpretq_u32_s32( Seed_s32x4 ), rand_multiplier_u32x4 ) );
        vst1q_s32( psDelDec->Seed, Seed_s32x4 );

        /* Short-term prediction */
        LPC_pred_Q14_s32x4 = silk_noise_shape_quantizer_short_prediction_neon_local(psDelDec->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 16 + i ], a_Q12_arch, predictLPCOrder);
        LPC_pred_Q14_s32x4 = vshlq_n_s32( LPC_pred_Q14_s32x4, 4 ); /* Q10 -> Q14 */

        /* Noise shape feedback */
        /* Output of lowpass section */
        tmp2_s32x4 = silk_SMLAWB_lane0_neon( vld1q_s32( psDelDec->Diff_Q14 ), vld1q_s32( psDelDec->sAR2_Q14[ 0 ] ), warping_Q16_s32x2 );
        /* Output of allpass section */
        tmp1_s32x4 = vsubq_s32( vld1q_s32( psDelDec->sAR2_Q14[ 1 ] ), tmp2_s32x4 );
        tmp1_s32x4 = silk_SMLAWB_lane0_neon( vld1q_s32( psDelDec->sAR2_Q14[ 0 ] ), tmp1_s32x4, warping_Q16_s32x2 );
        vst1q_s32( psDelDec->sAR2_Q14[ 0 ], tmp2_s32x4 );
        AR_shp_Q28_s32x2 = vld1_s32( AR_shp_Q28 );
        n_AR_Q14_s32x4 = vaddq_s32( vdupq_n_s32( silk_RSHIFT( shapingLPCOrder, 1 ) ), vqdmulhq_lane_s32( tmp2_s32x4, AR_shp_Q28_s32x2, 0 ) );

        /* Loop over allpass sections */
        for( j = 2; j < shapingLPCOrder; j += 2 ) {
            /* Output of allpass section */
            tmp2_s32x4 = vsubq_s32( vld1q_s32( psDelDec->sAR2_Q14[ j + 0 ] ), tmp1_s32x4 );
            tmp2_s32x4 = silk_SMLAWB_lane0_neon( vld1q_s32( psDelDec->sAR2_Q14[ j - 1 ] ), tmp2_s32x4, warping_Q16_s32x2 );
            vst1q_s32( psDelDec->sAR2_Q14[ j - 1 ], tmp1_s32x4 );
            n_AR_Q14_s32x4 = vaddq_s32( n_AR_Q14_s32x4, vqdmulhq_lane_s32( tmp1_s32x4, AR_shp_Q28_s32x2, 1 ) );
            /* Output of allpass section */
            tmp1_s32x4 = vsubq_s32( vld1q_s32( psDelDec->sAR2_Q14[ j + 1 ] ), tmp2_s32x4 );
            tmp1_s32x4 = silk_SMLAWB_lane0_neon( vld1q_s32( psDelDec->sAR2_Q14[ j + 0 ] ), tmp1_s32x4, warping_Q16_s32x2 );
            vst1q_s32( psDelDec->sAR2_Q14[ j + 0 ], tmp2_s32x4 );
            AR_shp_Q28_s32x2 = vld1_s32( &AR_shp_Q28[ j ] );
            n_AR_Q14_s32x4 = vaddq_s32( n_AR_Q14_s32x4, vqdmulhq_lane_s32( tmp2_s32x4, AR_shp_Q28_s32x2, 0 ) );
        }
        vst1q_s32( psDelDec->sAR2_Q14[ shapingLPCOrder - 1 ], tmp1_s32x4 );
        n_AR_Q14_s32x4 = vaddq_s32( n_AR_Q14_s32x4, vqdmulhq_lane_s32( tmp1_s32x4, AR_shp_Q28_s32x2, 1 ) );
        n_AR_Q14_s32x4 = vshlq_n_s32( n_AR_Q14_s32x4, 1 );                                                                                        /* Q11 -> Q12 */
        n_AR_Q14_s32x4 = vaddq_s32( n_AR_Q14_s32x4, vqdmulhq_n_s32( vld1q_s32( psDelDec->LF_AR_Q14 ), silk_LSHIFT32( Tilt_Q14, 16 ) >> 1 ) );     /* Q12 */
        n_AR_Q14_s32x4 = vshlq_n_s32( n_AR_Q14_s32x4, 2 );                                                                                        /* Q12 -> Q14 */
        n_LF_Q14_s32x4 = vqdmulhq_n_s32( vld1q_s32( psDelDec->Shape_Q14[ *smpl_buf_idx ] ), LF_shp_Q29 );                                         /* Q12 */
        n_LF_Q14_s32x4 = vaddq_s32( n_LF_Q14_s32x4, vqdmulhq_n_s32( vld1q_s32( psDelDec->LF_AR_Q14 ), silk_LSHIFT32( LF_shp_Q14 >> 16 , 15 ) ) ); /* Q12 */
        n_LF_Q14_s32x4 = vshlq_n_s32( n_LF_Q14_s32x4, 2 );                                                                                        /* Q12 -> Q14 */

        /* Input minus prediction plus noise feedback                       */
        /* r = x[ i ] - LTP_pred - LPC_pred + n_AR + n_Tilt + n_LF + n_LTP  */
        /* saturates exactly where silk_NSQ_del_dec_c does (silk_ADD_SAT32, silk_SUB_SAT32); */
        /* everything else here wraps, as it does there.                                              */
        tmp1_s32x4 = vqaddq_s32( n_AR_Q14_s32x4, n_LF_Q14_s32x4 );              /* Q14 */
        tmp2_s32x4 = vaddq_s32( vdupq_n_s32( n_LTP_Q14 ), LPC_pred_Q14_s32x4 ); /* Q13 */
        tmp1_s32x4 = vqsubq_s32( tmp2_s32x4, tmp1_s32x4 );                      /* Q13 */
        tmp1_s32x4 = vrshrq_n_s32( tmp1_s32x4, 4 );                             /* Q10 */
        tmp1_s32x4 = vsubq_s32( vdupq_n_s32( x_Q10[ i ] ), tmp1_s32x4 );        /* residual error Q10 */

        /* Flip sign depending on dither */
        sign_s32x4 = vreinterpretq_s32_u32( vcltq_s32( Seed_s32x4, vdupq_n_s32( 0 ) ) );
        tmp1_s32x4 = veorq_s32( tmp1_s32x4, sign_s32x4 );
        tmp1_s32x4 = vsubq_s32( tmp1_s32x4, sign_s32x4 );
        tmp1_s32x4 = vmaxq_s32( tmp1_s32x4, vdupq_n_s32( -( 31 << 10 ) ) );
        tmp1_s32x4 = vminq_s32( tmp1_s32x4, vdupq_n_s32( 30 << 10 ) );
        r_Q10_s16x4 = vmovn_s32( tmp1_s32x4 );

        /* Find two quantization level candidates and measure their rate-distortion */
        {
            int16x4_t q1_Q10_s16x4 = vsub_s16( r_Q10_s16x4, vdup_n_s16( offset_Q10 ) );
            int16x4_t q1_Q0_s16x4 = vshr_n_s16( q1_Q10_s16x4, 10 );
            int16x4_t q2_Q10_s16x4;
            int32x4_t rd1_Q10_s32x4, rd2_Q10_s32x4;
            uint32x4_t t_u32x4;

            if( Lambda_Q10 > 2048 ) {
                /* For aggressive RDO, the bias becomes more than one pulse. */
                const int rdo_offset = Lambda_Q10/2 - 512;
                const uint16x4_t greaterThanRdo = vcgt_s16( q1_Q10_s16x4, vdup_n_s16( rdo_offset ) );
                const uint16x4_t lessThanMinusRdo = vclt_s16( q1_Q10_s16x4, vdup_n_s16( -rdo_offset ) );
                int16x4_t signed_offset = vbsl_s16( greaterThanRdo, vdup_n_s16( -rdo_offset ), vdup_n_s16( 0 ) );
                signed_offset = vbsl_s16( lessThanMinusRdo, vdup_n_s16( rdo_offset ), signed_offset );
                /* If Lambda_Q10 > 32767, then q1_Q0, q1_Q10 and q2_Q10 must change to 32-bit. */
                silk_assert( Lambda_Q10 <= 32767 );

                q1_Q0_s16x4 = vreinterpret_s16_u16( vclt_s16( q1_Q10_s16x4, vdup_n_s16( 0 ) ) );
                q1_Q0_s16x4 = vbsl_s16(vorr_u16(greaterThanRdo, lessThanMinusRdo), vadd_s16( q1_Q10_s16x4 , signed_offset), q1_Q0_s16x4);
                q1_Q0_s16x4 = vshr_n_s16( q1_Q0_s16x4, 10 );
            }
            {
                const uint16x4_t equal0_u16x4 = vceq_s16( q1_Q0_s16x4, vdup_n_s16( 0 ) );
                const uint16x4_t equalMinus1_u16x4 = vceq_s16( q1_Q0_s16x4, vdup_n_s16( -1 ) );
                const uint16x4_t lessThanMinus1_u16x4 = vclt_s16( q1_Q0_s16x4, vdup_n_s16( -1 ) );
                int16x4_t tmp1_s16x4, tmp2_s16x4, tmp_summand_s16x4;

                q1_Q10_s16x4 = vshl_n_s16( q1_Q0_s16x4, 10 );
                tmp_summand_s16x4 = vand_s16( vreinterpret_s16_u16(vcge_s16(q1_Q0_s16x4, vdup_n_s16(0))), vdup_n_s16( offset_Q10 - QUANT_LEVEL_ADJUST_Q10 ) );
                tmp1_s16x4 = vadd_s16( q1_Q10_s16x4, tmp_summand_s16x4 );
                tmp_summand_s16x4 = vbsl_s16( lessThanMinus1_u16x4, vdup_n_s16( offset_Q10 + QUANT_LEVEL_ADJUST_Q10 ), vdup_n_s16(0) );
                q1_Q10_s16x4 = vadd_s16( q1_Q10_s16x4,  tmp_summand_s16x4);
                q1_Q10_s16x4 = vbsl_s16( lessThanMinus1_u16x4, q1_Q10_s16x4, tmp1_s16x4 );
                q1_Q10_s16x4 = vbsl_s16( equal0_u16x4, vdup_n_s16( offset_Q10 ), q1_Q10_s16x4 );
                q1_Q10_s16x4 = vbsl_s16( equalMinus1_u16x4, vdup_n_s16( offset_Q10 - ( 1024 - QUANT_LEVEL_ADJUST_Q10 ) ), q1_Q10_s16x4 );
                q2_Q10_s16x4 = vadd_s16( q1_Q10_s16x4, vdup_n_s16( 1024 ) );
                q2_Q10_s16x4 = vbsl_s16( equal0_u16x4, vdup_n_s16( offset_Q10 + 1024 - QUANT_LEVEL_ADJUST_Q10 ), q2_Q10_s16x4 );
                q2_Q10_s16x4 = vbsl_s16( equalMinus1_u16x4, vdup_n_s16( offset_Q10 ), q2_Q10_s16x4 );
                tmp1_s16x4 = q1_Q10_s16x4;
                tmp2_s16x4 = q2_Q10_s16x4;
                tmp1_s16x4 = vbsl_s16( vorr_u16( equalMinus1_u16x4, lessThanMinus1_u16x4 ), vneg_s16( tmp1_s16x4 ), tmp1_s16x4 );
                tmp2_s16x4 = vbsl_s16( lessThanMinus1_u16x4, vneg_s16( tmp2_s16x4 ), tmp2_s16x4 );
                rd1_Q10_s32x4 = vmull_s16( tmp1_s16x4, vdup_n_s16( Lambda_Q10 ) );
                rd2_Q10_s32x4 = vmull_s16( tmp2_s16x4, vdup_n_s16( Lambda_Q10 ) );
            }

            rr_Q10_s16x4 = vsub_s16( r_Q10_s16x4, q1_Q10_s16x4 );
            rd1_Q10_s32x4 = vmlal_s16( rd1_Q10_s32x4, rr_Q10_s16x4, rr_Q10_s16x4 );
            rd1_Q10_s32x4 = vshrq_n_s32( rd1_Q10_s32x4, 10 );

            rr_Q10_s16x4 = vsub_s16( r_Q10_s16x4, q2_Q10_s16x4 );
            rd2_Q10_s32x4 = vmlal_s16( rd2_Q10_s32x4, rr_Q10_s16x4, rr_Q10_s16x4 );
            rd2_Q10_s32x4 = vshrq_n_s32( rd2_Q10_s32x4, 10 );

            tmp2_s32x4 = vld1q_s32( psDelDec->RD_Q10 );
            tmp1_s32x4 = vaddq_s32( tmp2_s32x4, vminq_s32( rd1_Q10_s32x4, rd2_Q10_s32x4 ) );
            tmp2_s32x4 = vaddq_s32( tmp2_s32x4, vmaxq_s32( rd1_Q10_s32x4, rd2_Q10_s32x4 ) );
            vst1q_s32( psSampleState[ 0 ].RD_Q10, tmp1_s32x4 );
            vst1q_s32( psSampleState[ 1 ].RD_Q10, tmp2_s32x4 );
            t_u32x4 = vcltq_s32( rd1_Q10_s32x4, rd2_Q10_s32x4 );
            tmp1_s32x4 = vbslq_s32( t_u32x4, vmovl_s16( q1_Q10_s16x4 ), vmovl_s16( q2_Q10_s16x4 ) );
            tmp2_s32x4 = vbslq_s32( t_u32x4, vmovl_s16( q2_Q10_s16x4 ), vmovl_s16( q1_Q10_s16x4 ) );
            vst1q_s32( psSampleState[ 0 ].Q_Q10, tmp1_s32x4 );
            vst1q_s32( psSampleState[ 1 ].Q_Q10, tmp2_s32x4 );
        }

        {
            /* Update states for best quantization */
            int32x4_t exc_Q14_s32x4, LPC_exc_Q14_s32x4, xq_Q14_s32x4, sLF_AR_shp_Q14_s32x4;

            /* Quantized excitation */
            exc_Q14_s32x4 = vshlq_n_s32( tmp1_s32x4, 4 );
            exc_Q14_s32x4 = veorq_s32( exc_Q14_s32x4, sign_s32x4 );
            exc_Q14_s32x4 = vsubq_s32( exc_Q14_s32x4, sign_s32x4 );

            /* Add predictions */
            LPC_exc_Q14_s32x4 = vaddq_s32( exc_Q14_s32x4, vdupq_n_s32( LTP_pred_Q14 ) );
            xq_Q14_s32x4      = vaddq_s32( LPC_exc_Q14_s32x4, LPC_pred_Q14_s32x4 );

            /* Update states */
            tmp1_s32x4 = vsubq_s32( xq_Q14_s32x4, vshlq_n_s32( vdupq_n_s32( x_Q10[ i ] ), 4 ) );
            vst1q_s32( psSampleState[ 0 ].Diff_Q14, tmp1_s32x4 );
            sLF_AR_shp_Q14_s32x4 = vsubq_s32( tmp1_s32x4, n_AR_Q14_s32x4 );
            vst1q_s32( psSampleState[ 0 ].sLTP_shp_Q14, vqsubq_s32( sLF_AR_shp_Q14_s32x4, n_LF_Q14_s32x4 ) );
            vst1q_s32( psSampleState[ 0 ].LF_AR_Q14, sLF_AR_shp_Q14_s32x4 );
            vst1q_s32( psSampleState[ 0 ].LPC_exc_Q14, LPC_exc_Q14_s32x4 );
            vst1q_s32( psSampleState[ 0 ].xq_Q14, xq_Q14_s32x4 );

            /* Quantized excitation */
            exc_Q14_s32x4 = vshlq_n_s32( tmp2_s32x4, 4 );
            exc_Q14_s32x4 = veorq_s32( exc_Q14_s32x4, sign_s32x4 );
            exc_Q14_s32x4 = vsubq_s32( exc_Q14_s32x4, sign_s32x4 );

            /* Add predictions */
            LPC_exc_Q14_s32x4 = vaddq_s32( exc_Q14_s32x4, vdupq_n_s32( LTP_pred_Q14 ) );
            xq_Q14_s32x4      = vaddq_s32( LPC_exc_Q14_s32x4, LPC_pred_Q14_s32x4 );

            /* Update states */
            tmp1_s32x4 = vsubq_s32( xq_Q14_s32x4, vshlq_n_s32( vdupq_n_s32( x_Q10[ i ] ), 4 ) );
            vst1q_s32( psSampleState[ 1 ].Diff_Q14, tmp1_s32x4 );
            sLF_AR_shp_Q14_s32x4 = vsubq_s32( tmp1_s32x4, n_AR_Q14_s32x4 );
            vst1q_s32( psSampleState[ 1 ].sLTP_shp_Q14, vqsubq_s32( sLF_AR_shp_Q14_s32x4, n_LF_Q14_s32x4 ) );
            vst1q_s32( psSampleState[ 1 ].LF_AR_Q14, sLF_AR_shp_Q14_s32x4 );
            vst1q_s32( psSampleState[ 1 ].LPC_exc_Q14, LPC_exc_Q14_s32x4 );
            vst1q_s32( psSampleState[ 1 ].xq_Q14, xq_Q14_s32x4 );
        }

        *smpl_buf_idx = *smpl_buf_idx ? ( *smpl_buf_idx - 1 ) : ( DECISION_DELAY - 1);
        last_smple_idx = *smpl_buf_idx + decisionDelay + DECISION_DELAY;
        if( last_smple_idx >= DECISION_DELAY ) last_smple_idx -= DECISION_DELAY;
        if( last_smple_idx >= DECISION_DELAY ) last_smple_idx -= DECISION_DELAY;

        /* Find winner */
        RDmin_Q10 = psSampleState[ 0 ].RD_Q10[ 0 ];
        Winner_ind = 0;
        for( k = 1; k < nStatesDelayedDecision; k++ ) {
            if( psSampleState[ 0 ].RD_Q10[ k ] < RDmin_Q10 ) {
                RDmin_Q10 = psSampleState[ 0 ].RD_Q10[ k ];
                Winner_ind = k;
            }
        }

        /* clear unused part of RD_Q10 to avoid overflows */
        if( nStatesDelayedDecision < NEON_MAX_DEL_DEC_STATES )
        {
            OPUS_CLEAR(psSampleState[0].RD_Q10 + nStatesDelayedDecision, NEON_MAX_DEL_DEC_STATES - nStatesDelayedDecision);
            OPUS_CLEAR(psSampleState[1].RD_Q10 + nStatesDelayedDecision, NEON_MAX_DEL_DEC_STATES - nStatesDelayedDecision);
        }

        /* Increase RD values of expired states */
        {
            uint32x4_t t_u32x4;
            const opus_int32 *rand = psDelDec->RandState[ last_smple_idx ];
            int32x4_t rand_s32x4 = vld1q_dup_s32( &rand[ psDelDec->owner[ 0 ][ last_smple_idx ] ] );
            rand_s32x4 = vld1q_lane_s32( &rand[ psDelDec->owner[ 1 ][ last_smple_idx ] ], rand_s32x4, 1 );
            rand_s32x4 = vld1q_lane_s32( &rand[ psDelDec->owner[ 2 ][ last_smple_idx ] ], rand_s32x4, 2 );
            rand_s32x4 = vld1q_lane_s32( &rand[ psDelDec->owner[ 3 ][ last_smple_idx ] ], rand_s32x4, 3 );
            Winner_col = psDelDec->owner[ Winner_ind ][ last_smple_idx ];
            Winner_rand_state = rand[ Winner_col ];
            t_u32x4 = vceqq_s32( rand_s32x4, vdupq_n_s32( Winner_rand_state ) );
            t_u32x4 = vmvnq_u32( t_u32x4 );
            t_u32x4 = vshrq_n_u32( t_u32x4, 5 );
            tmp1_s32x4 = vld1q_s32( psSampleState[ 0 ].RD_Q10 );
            tmp2_s32x4 = vld1q_s32( psSampleState[ 1 ].RD_Q10 );
            tmp1_s32x4 = vaddq_s32( tmp1_s32x4, vreinterpretq_s32_u32( t_u32x4 ) );
            tmp2_s32x4 = vaddq_s32( tmp2_s32x4, vreinterpretq_s32_u32( t_u32x4 ) );
            vst1q_s32( psSampleState[ 0 ].RD_Q10, tmp1_s32x4 );
            vst1q_s32( psSampleState[ 1 ].RD_Q10, tmp2_s32x4 );

            /* Find worst in first set and best in second set */
            RDmax_Q10 = psSampleState[ 0 ].RD_Q10[ 0 ];
            RDmin_Q10 = psSampleState[ 1 ].RD_Q10[ 0 ];
            RDmax_ind = 0;
            RDmin_ind = 0;
            for( k = 1; k < nStatesDelayedDecision; k++ ) {
                /* find worst in first set */
                if( psSampleState[ 0 ].RD_Q10[ k ] > RDmax_Q10 ) {
                    RDmax_Q10 = psSampleState[ 0 ].RD_Q10[ k ];
                    RDmax_ind = k;
                }
                /* find best in second set */
                if( psSampleState[ 1 ].RD_Q10[ k ] < RDmin_Q10 ) {
                    RDmin_Q10 = psSampleState[ 1 ].RD_Q10[ k ];
                    RDmin_ind = k;
                }
            }
        }

        /* Replace a state if best from second set outperforms worst in first set */
        if( RDmin_Q10 < RDmax_Q10 ) {
            opus_uint8 *owner_to = psDelDec->owner[ RDmax_ind ];
            const opus_uint8 *owner_from = psDelDec->owner[ RDmin_ind ];
            /* Only ( predictLPCOrder - 1 ) of sLPC_Q14 buffer need to be updated, though the first several     */
            /* useless sLPC_Q14[] will be different comparing with C when predictLPCOrder < NSQ_LPC_BUF_LENGTH. */
            /* Here just update constant ( NSQ_LPC_BUF_LENGTH - 1 ) for simplicity.                             */
#if SILK_AARCH64_NEON4_C10_COPY
            if( use_neon4_c10_copy ) {
                silk_neon4_c10_copy_state_lane( &psDelDec->sLPC_Q14[ i + 1 ], NSQ_LPC_BUF_LENGTH - 1, RDmax_ind, RDmin_ind );
                silk_neon4_c10_copy_state_lane( psDelDec->sAR2_Q14, shapingLPCOrder, RDmax_ind, RDmin_ind );
            } else
#else
            (void)use_neon4_c10_copy;
#endif
            {
                for( j = i + 1; j < i + NSQ_LPC_BUF_LENGTH; j++ ) {
                    psDelDec->sLPC_Q14[ j ][ RDmax_ind ] = psDelDec->sLPC_Q14[ j ][ RDmin_ind ];
                }
                for( j = 0; j < shapingLPCOrder; j++ ) {
                    psDelDec->sAR2_Q14[ j ][ RDmax_ind ] = psDelDec->sAR2_Q14[ j ][ RDmin_ind ];
                }
            }
            /* LF_AR_Q14, Diff_Q14 and RD_Q10 come from psSampleState below. */
            psDelDec->Seed[ RDmax_ind ] = psDelDec->Seed[ RDmin_ind ];
            psDelDec->SeedInit[ RDmax_ind ] = psDelDec->SeedInit[ RDmin_ind ];
            for( j = 0; j < OWNER_STRIDE; j += 16 ) {
                vst1q_u8( &owner_to[ j ], vld1q_u8( &owner_from[ j ] ) );
            }

            psSampleState[ 0 ].Q_Q10[ RDmax_ind ] = psSampleState[ 1 ].Q_Q10[ RDmin_ind ];
            psSampleState[ 0 ].RD_Q10[ RDmax_ind ] = psSampleState[ 1 ].RD_Q10[ RDmin_ind ];
            psSampleState[ 0 ].xq_Q14[ RDmax_ind ] = psSampleState[ 1 ].xq_Q14[ RDmin_ind ];
            psSampleState[ 0 ].LF_AR_Q14[ RDmax_ind ] = psSampleState[ 1 ].LF_AR_Q14[ RDmin_ind ];
            psSampleState[ 0 ].Diff_Q14[ RDmax_ind ] = psSampleState[ 1 ].Diff_Q14[ RDmin_ind ];
            psSampleState[ 0 ].sLTP_shp_Q14[ RDmax_ind ] = psSampleState[ 1 ].sLTP_shp_Q14[ RDmin_ind ];
            psSampleState[ 0 ].LPC_exc_Q14[ RDmax_ind ] = psSampleState[ 1 ].LPC_exc_Q14[ RDmin_ind ];
        }

        /* Write samples from winner to output and long-term filter states */
        if( subfr > 0 || i >= decisionDelay ) {
            pulses[  i - decisionDelay ] = (opus_int8)silk_RSHIFT_ROUND( psDelDec->Q_Q10[ last_smple_idx ][ Winner_col ], 10 );
            xq[ i - decisionDelay ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND(
                silk_SMULWW( psDelDec->Xq_Q14[ last_smple_idx ][ Winner_col ], delayedGain_Q10[ last_smple_idx ] ), 8 ) );
            NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - decisionDelay ] = psDelDec->Shape_Q14[ last_smple_idx ][ Winner_col ];
            sLTP_Q15[          NSQ->sLTP_buf_idx     - decisionDelay ] = psDelDec->Pred_Q15[  last_smple_idx ][ Winner_col ];
        }
        NSQ->sLTP_shp_buf_idx++;
        NSQ->sLTP_buf_idx++;

        /* Update states */
        vst1q_s32( psDelDec->LF_AR_Q14, vld1q_s32( psSampleState[ 0 ].LF_AR_Q14 ) );
        vst1q_s32( psDelDec->Diff_Q14, vld1q_s32( psSampleState[ 0 ].Diff_Q14 ) );
        vst1q_s32( psDelDec->sLPC_Q14[ NSQ_LPC_BUF_LENGTH + i ], vld1q_s32( psSampleState[ 0 ].xq_Q14 ) );
        vst1q_s32( psDelDec->Xq_Q14[ *smpl_buf_idx ], vld1q_s32( psSampleState[ 0 ].xq_Q14 ) );
        tmp1_s32x4 = vld1q_s32( psSampleState[ 0 ].Q_Q10 );
        vst1q_s32( psDelDec->Q_Q10[ *smpl_buf_idx ], tmp1_s32x4 );
        vst1q_s32( psDelDec->Pred_Q15[ *smpl_buf_idx ], vshlq_n_s32( vld1q_s32( psSampleState[ 0 ].LPC_exc_Q14 ), 1 ) );
        vst1q_s32( psDelDec->Shape_Q14[ *smpl_buf_idx ], vld1q_s32( psSampleState[ 0 ].sLTP_shp_Q14 ) );
        tmp1_s32x4 = vrshrq_n_s32( tmp1_s32x4, 10 );
        tmp1_s32x4 = vreinterpretq_s32_u32( vaddq_u32( vreinterpretq_u32_s32(
            vld1q_s32( psDelDec->Seed ) ), vreinterpretq_u32_s32( tmp1_s32x4 ) ) );
        vst1q_s32( psDelDec->Seed, tmp1_s32x4 );
        vst1q_s32( psDelDec->RandState[ *smpl_buf_idx ], tmp1_s32x4 );
        for( k = 0; k < NEON_MAX_DEL_DEC_STATES; k++ ) {
            psDelDec->owner[ k ][ *smpl_buf_idx ] = (opus_uint8)k;
        }
        vst1q_s32( psDelDec->RD_Q10, vld1q_s32( psSampleState[ 0 ].RD_Q10 ) );
        delayedGain_Q10[ *smpl_buf_idx ] = Gain_Q10;
    }
    /* Update LPC states */
    silk_memcpy( psDelDec->sLPC_Q14[ 0 ], psDelDec->sLPC_Q14[ length ], NEON_MAX_DEL_DEC_STATES * NSQ_LPC_BUF_LENGTH * sizeof( opus_int32 ) );

    RESTORE_STACK;
}

static OPUS_INLINE void silk_SMULWB_8_neon(
    const opus_int16 *a,
    const int32x2_t  b,
    opus_int32       *o
)
{
    const int16x8_t a_s16x8 = vld1q_s16( a );
    int32x4_t o0_s32x4, o1_s32x4;

    o0_s32x4 = vshll_n_s16( vget_low_s16( a_s16x8 ), 15 );
    o1_s32x4 = vshll_n_s16( vget_high_s16( a_s16x8 ), 15 );
    o0_s32x4 = vqdmulhq_lane_s32( o0_s32x4, b, 0 );
    o1_s32x4 = vqdmulhq_lane_s32( o1_s32x4, b, 0 );
    vst1q_s32( o, o0_s32x4 );
    vst1q_s32( o + 4, o1_s32x4 );
}

/* Only works when ( b >= -65536 ) && ( b < 65536 ). */
static OPUS_INLINE void silk_SMULWW_small_b_4_neon(
    opus_int32       *a,
    const int32x2_t  b_s32x2)
{
    int32x4_t o_s32x4;

    o_s32x4 = vld1q_s32( a );
    o_s32x4 = vqdmulhq_lane_s32( o_s32x4, b_s32x2, 0 );
    vst1q_s32( a, o_s32x4 );
}

/* Only works when ( b >= -65536 ) && ( b < 65536 ). */
static OPUS_INLINE void silk_SMULWW_small_b_8_neon(
    opus_int32       *a,
    const int32x2_t  b_s32x2
)
{
    int32x4_t o0_s32x4, o1_s32x4;

    o0_s32x4 = vld1q_s32( a );
    o1_s32x4 = vld1q_s32( a + 4 );
    o0_s32x4 = vqdmulhq_lane_s32( o0_s32x4, b_s32x2, 0 );
    o1_s32x4 = vqdmulhq_lane_s32( o1_s32x4, b_s32x2, 0 );
    vst1q_s32( a, o0_s32x4 );
    vst1q_s32( a + 4, o1_s32x4 );
}

static OPUS_INLINE void silk_SMULWW_4_neon(
    opus_int32       *a,
    const int32x2_t  b_s32x2)
{
    int32x4_t a_s32x4, o_s32x4;

    a_s32x4 = vld1q_s32( a );
    o_s32x4 = vqdmulhq_lane_s32( a_s32x4, b_s32x2, 0 );
    o_s32x4 = vmlaq_lane_s32( o_s32x4, a_s32x4, b_s32x2, 1 );
    vst1q_s32( a, o_s32x4 );
}

static OPUS_INLINE void silk_SMULWW_8_neon(
    opus_int32       *a,
    const int32x2_t  b_s32x2
)
{
    int32x4_t a0_s32x4, a1_s32x4, o0_s32x4, o1_s32x4;

    a0_s32x4 = vld1q_s32( a );
    a1_s32x4 = vld1q_s32( a + 4 );
    o0_s32x4 = vqdmulhq_lane_s32( a0_s32x4, b_s32x2, 0 );
    o1_s32x4 = vqdmulhq_lane_s32( a1_s32x4, b_s32x2, 0 );
    o0_s32x4 = vmlaq_lane_s32( o0_s32x4, a0_s32x4, b_s32x2, 1 );
    o1_s32x4 = vmlaq_lane_s32( o1_s32x4, a1_s32x4, b_s32x2, 1 );
    vst1q_s32( a, o0_s32x4 );
    vst1q_s32( a + 4, o1_s32x4 );
}

static OPUS_INLINE void silk_SMULWW_loop_neon(
    const opus_int16 *a,
    const opus_int32 b,
    opus_int32       *o,
    const opus_int   loop_num
)
{
    opus_int i;
    int32x2_t b_s32x2;

    b_s32x2 = vdup_n_s32( b );
    for( i = 0; i < loop_num - 7; i += 8 ) {
        silk_SMULWB_8_neon( a + i, b_s32x2, o + i );
    }
    for( ; i < loop_num; i++ ) {
        o[ i ] = silk_SMULWW( a[ i ], b );
    }
}

static OPUS_INLINE void silk_nsq_del_dec_scale_states_neon(
    const silk_encoder_state *psEncC,               /* I    Encoder State                       */
    silk_nsq_state      *NSQ,                       /* I/O  NSQ state                           */
    NSQ_del_decs_struct psDelDec[],                 /* I/O  Delayed decision states             */
    const opus_int16    x16[],                      /* I    Input                               */
    opus_int32          x_sc_Q10[],                 /* O    Input scaled with 1/Gain in Q10     */
    const opus_int16    sLTP[],                     /* I    Re-whitened LTP state in Q0         */
    opus_int32          sLTP_Q15[],                 /* O    LTP state matching scaled input     */
    opus_int            subfr,                      /* I    Subframe number                     */
    const opus_int      LTP_scale_Q14,              /* I    LTP state scaling                   */
    const opus_int32    Gains_Q16[ MAX_NB_SUBFR ],  /* I                                        */
    const opus_int      pitchL[ MAX_NB_SUBFR ],     /* I    Pitch lag                           */
    const opus_int      signal_type,                /* I    Signal type                         */
    const opus_int      decisionDelay               /* I    Decision delay                      */
)
{
    opus_int            i, lag;
    opus_int32          gain_adj_Q16, inv_gain_Q31, inv_gain_Q26;

    lag          = pitchL[ subfr ];
    inv_gain_Q31 = silk_INVERSE32_varQ( silk_max( Gains_Q16[ subfr ], 1 ), 47 );
    silk_assert( inv_gain_Q31 != 0 );

    /* Scale input */
    inv_gain_Q26 = silk_RSHIFT_ROUND( inv_gain_Q31, 5 );
    silk_SMULWW_loop_neon( x16, inv_gain_Q26, x_sc_Q10, psEncC->subfr_length );

    /* After rewhitening the LTP state is un-scaled, so scale with inv_gain_Q16 */
    if( NSQ->rewhite_flag ) {
        if( subfr == 0 ) {
            /* Do LTP downscaling */
            inv_gain_Q31 = silk_LSHIFT( silk_SMULWB( inv_gain_Q31, LTP_scale_Q14 ), 2 );
        }
        silk_SMULWW_loop_neon( sLTP + NSQ->sLTP_buf_idx - lag - LTP_ORDER / 2, inv_gain_Q31, sLTP_Q15 + NSQ->sLTP_buf_idx - lag - LTP_ORDER / 2, lag + LTP_ORDER / 2 );
    }

    /* Adjust for changing gain */
    if( Gains_Q16[ subfr ] != NSQ->prev_gain_Q16 ) {
        int32x2_t gain_adj_Q16_s32x2;
        gain_adj_Q16 = silk_DIV32_varQ( NSQ->prev_gain_Q16, Gains_Q16[ subfr ], 16 );

        /* Scale long-term shaping state */
        if( ( gain_adj_Q16 >= -65536 ) && ( gain_adj_Q16 < 65536 ) ) {
            gain_adj_Q16_s32x2 = vdup_n_s32( silk_LSHIFT32( gain_adj_Q16, 15 ) );
            for( i = NSQ->sLTP_shp_buf_idx - psEncC->ltp_mem_length; i < NSQ->sLTP_shp_buf_idx - 7; i += 8 ) {
                silk_SMULWW_small_b_8_neon( NSQ->sLTP_shp_Q14 + i, gain_adj_Q16_s32x2 );
            }
            for( ; i < NSQ->sLTP_shp_buf_idx; i++ ) {
                NSQ->sLTP_shp_Q14[ i ] = silk_SMULWW( gain_adj_Q16, NSQ->sLTP_shp_Q14[ i ] );
            }

            /* Scale long-term prediction state */
            if( signal_type == TYPE_VOICED && NSQ->rewhite_flag == 0 ) {
                for( i = NSQ->sLTP_buf_idx - lag - LTP_ORDER / 2; i < NSQ->sLTP_buf_idx - decisionDelay - 7; i += 8 ) {
                    silk_SMULWW_small_b_8_neon( sLTP_Q15 + i, gain_adj_Q16_s32x2 );
                }
                for( ; i < NSQ->sLTP_buf_idx - decisionDelay; i++ ) {
                    sLTP_Q15[ i ] = silk_SMULWW( gain_adj_Q16, sLTP_Q15[ i ] );
                }
            }

            /* Scale scalar states */
            silk_SMULWW_small_b_4_neon( psDelDec->LF_AR_Q14, gain_adj_Q16_s32x2 );
            silk_SMULWW_small_b_4_neon( psDelDec->Diff_Q14,  gain_adj_Q16_s32x2 );

            /* Scale short-term prediction and shaping states */
            for( i = 0; i < NSQ_LPC_BUF_LENGTH; i++ ) {
                silk_SMULWW_small_b_4_neon( psDelDec->sLPC_Q14[ i ], gain_adj_Q16_s32x2 );
            }

            for( i = 0; i < MAX_SHAPE_LPC_ORDER; i++ ) {
                silk_SMULWW_small_b_4_neon( psDelDec->sAR2_Q14[ i ], gain_adj_Q16_s32x2 );
            }

            for( i = 0; i < DECISION_DELAY; i++ ) {
                silk_SMULWW_small_b_4_neon( psDelDec->Pred_Q15[  i ], gain_adj_Q16_s32x2 );
                silk_SMULWW_small_b_4_neon( psDelDec->Shape_Q14[ i ], gain_adj_Q16_s32x2 );
            }
        } else {
            gain_adj_Q16_s32x2 = vdup_n_s32( silk_LSHIFT32( gain_adj_Q16 & 0x0000FFFF, 15 ) );
            gain_adj_Q16_s32x2 = vset_lane_s32( gain_adj_Q16 >> 16, gain_adj_Q16_s32x2, 1 );
            for( i = NSQ->sLTP_shp_buf_idx - psEncC->ltp_mem_length; i < NSQ->sLTP_shp_buf_idx - 7; i += 8 ) {
                silk_SMULWW_8_neon( NSQ->sLTP_shp_Q14 + i, gain_adj_Q16_s32x2 );
            }
            for( ; i < NSQ->sLTP_shp_buf_idx; i++ ) {
                NSQ->sLTP_shp_Q14[ i ] = silk_SMULWW( gain_adj_Q16, NSQ->sLTP_shp_Q14[ i ] );
            }

            /* Scale long-term prediction state */
            if( signal_type == TYPE_VOICED && NSQ->rewhite_flag == 0 ) {
                for( i = NSQ->sLTP_buf_idx - lag - LTP_ORDER / 2; i < NSQ->sLTP_buf_idx - decisionDelay - 7; i += 8 ) {
                    silk_SMULWW_8_neon( sLTP_Q15 + i, gain_adj_Q16_s32x2 );
                }
                for( ; i < NSQ->sLTP_buf_idx - decisionDelay; i++ ) {
                    sLTP_Q15[ i ] = silk_SMULWW( gain_adj_Q16, sLTP_Q15[ i ] );
                }
            }

            /* Scale scalar states */
            silk_SMULWW_4_neon( psDelDec->LF_AR_Q14, gain_adj_Q16_s32x2 );
            silk_SMULWW_4_neon( psDelDec->Diff_Q14,  gain_adj_Q16_s32x2 );

            /* Scale short-term prediction and shaping states */
            for( i = 0; i < NSQ_LPC_BUF_LENGTH; i++ ) {
                silk_SMULWW_4_neon( psDelDec->sLPC_Q14[ i ], gain_adj_Q16_s32x2 );
            }

            for( i = 0; i < MAX_SHAPE_LPC_ORDER; i++ ) {
                silk_SMULWW_4_neon( psDelDec->sAR2_Q14[ i ], gain_adj_Q16_s32x2 );
            }

            for( i = 0; i < DECISION_DELAY; i++ ) {
                silk_SMULWW_4_neon( psDelDec->Pred_Q15[  i ], gain_adj_Q16_s32x2 );
                silk_SMULWW_4_neon( psDelDec->Shape_Q14[ i ], gain_adj_Q16_s32x2 );
            }
        }

        /* Save inverse gain */
        NSQ->prev_gain_Q16 = Gains_Q16[ subfr ];
    }
}
