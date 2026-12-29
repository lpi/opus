FAST_CELT_SOURCES_ARM64 = \
celt/arm/pitch_neon_exact.c \
celt/arm/select_arch.c

FAST_SILK_SOURCES_ARM64 = \
silk/arm/biquad_alt_neon_intr.c \
silk/arm/LPC_inv_pred_gain_neon_fast.c \
silk/arm/NSQ_del_dec_neon_fast.c \
silk/arm/NSQ_neon.c

FAST_DNN_SOURCES_ARM64_DOTPROD = \
dnn/arm/vec_neon_dotprod.c

FAST_SOURCES_X86_DISPATCH = \
celt/x86/opus_x86_dispatch.c

FAST_SOURCES_X86_SHARED = \
celt/celt_tx_tables.c \
silk/pitch_est_tables.c \
silk/resampler_rom.c \
silk/table_LSF_cos.c \
silk/tables_gain.c \
silk/tables_LTP.c \
silk/tables_NLSF_CB_NB_MB.c \
silk/tables_NLSF_CB_WB.c \
silk/tables_other.c \
silk/tables_pitch_lag.c \
silk/tables_pulses_per_block.c \
src/mlp_data.c \
dnn/bbwenet_data.c \
dnn/dred_rdovae_dec_data.c \
dnn/dred_rdovae_enc_data.c \
dnn/dred_rdovae_stats_data.c \
dnn/fargan_data.c \
dnn/lace_data.c \
dnn/lpcnet_tables.c \
dnn/nolace_data.c \
dnn/parse_lpcnet_weights.c \
dnn/pitchdnn_data.c \
dnn/plc_data.c
