/* Copyright (c) 2026 Li Pi */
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

/* Compares two builds of libopus call by call: the fork and upstream.

   compare FORK.so UPSTREAM.so matrix SHARD SHARDS [full]
   compare FORK.so UPSTREAM.so fuzz SEED SECONDS

   Both libraries get the same input. Every packet, every decoded sample (as
   bits), every return value and every final range must be equal. The upstream
   packets go to both decoders. All input is generated here. Ends with exit
   code 1 at the first difference and says how to repeat it. */
#include <dlfcn.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "opus.h"
#include "opus_multistream.h"
#include "opus_projection.h"

#define SET_FORCE_MODE 11002 /* src/opus_private.h, used by opus_demo too */
#define MAX_FRAME 5760       /* 120 ms at 48 kHz */
#define MAX_PACKET 7650
#define MAX_CHANNELS 8

typedef struct {
   const char *name;
   OpusEncoder *(*enc_create)(opus_int32, int, int, int *);
   void (*enc_destroy)(OpusEncoder *);
   int (*enc_ctl)(OpusEncoder *, int, ...);
   opus_int32 (*encode)(OpusEncoder *, const opus_int16 *, int, unsigned char *, opus_int32);
   opus_int32 (*encode24)(OpusEncoder *, const opus_int32 *, int, unsigned char *, opus_int32);
   opus_int32 (*encode_float)(OpusEncoder *, const float *, int, unsigned char *, opus_int32);
   OpusDecoder *(*dec_create)(opus_int32, int, int *);
   void (*dec_destroy)(OpusDecoder *);
   int (*dec_ctl)(OpusDecoder *, int, ...);
   int (*decode)(OpusDecoder *, const unsigned char *, opus_int32, opus_int16 *, int, int);
   int (*decode24)(OpusDecoder *, const unsigned char *, opus_int32, opus_int32 *, int, int);
   int (*decode_float)(OpusDecoder *, const unsigned char *, opus_int32, float *, int, int);
   OpusDREDDecoder *(*dd_create)(int *);
   void (*dd_destroy)(OpusDREDDecoder *);
   OpusDRED *(*dred_alloc)(int *);
   void (*dred_free)(OpusDRED *);
   int (*dred_parse)(OpusDREDDecoder *, OpusDRED *, const unsigned char *, opus_int32, opus_int32, opus_int32, int *, int);
   int (*dred_decode_float)(OpusDecoder *, const OpusDRED *, opus_int32, float *, opus_int32);
   OpusMSEncoder *(*ms_enc_create)(opus_int32, int, int, int *, int *, unsigned char *, int, int *);
   void (*ms_enc_destroy)(OpusMSEncoder *);
   int (*ms_enc_ctl)(OpusMSEncoder *, int, ...);
   int (*ms_encode_float)(OpusMSEncoder *, const float *, int, unsigned char *, opus_int32);
   OpusMSDecoder *(*ms_dec_create)(opus_int32, int, int, int, const unsigned char *, int *);
   void (*ms_dec_destroy)(OpusMSDecoder *);
   int (*ms_decode_float)(OpusMSDecoder *, const unsigned char *, opus_int32, float *, int, int);
   OpusProjectionEncoder *(*pr_enc_create)(opus_int32, int, int, int *, int *, int, int *);
   void (*pr_enc_destroy)(OpusProjectionEncoder *);
   int (*pr_enc_ctl)(OpusProjectionEncoder *, int, ...);
   int (*pr_encode_float)(OpusProjectionEncoder *, const float *, int, unsigned char *, opus_int32);
   int (*frame_samples)(const unsigned char *, opus_int32);
   int (*frame_count)(const unsigned char *, opus_int32);
   /* custom modes; NULL if the library was built without them */
   void *(*mode_create)(opus_int32, int, int *);
   void (*mode_destroy)(void *);
   void *(*c_enc_create)(const void *, int, int *);
   void (*c_enc_destroy)(void *);
   int (*c_enc_ctl)(void *, int, ...);
   int (*c_encode_float)(void *, const float *, int, unsigned char *, int);
   void *(*c_dec_create)(const void *, int, int *);
   void (*c_dec_destroy)(void *);
   int (*c_decode_float)(void *, const unsigned char *, int, float *, int);
} lib;

static lib L[2]; /* 0: the fork, 1: upstream */
static char what[1024];
static struct { long long streams, silk, hybrid, celt, frames, lost, fec, dred, damaged, samples, custom, multi; } count;

static void *sym(void *so, const char *name, int must)
{
   void *p = dlsym(so, name);
   if (!p && must) { fprintf(stderr, "no %s\n", name); exit(2); }
   return p;
}

static void load(lib *l, const char *path)
{
   void *so = dlopen(path, RTLD_NOW | RTLD_LOCAL);
   int custom;
   if (!so) { fprintf(stderr, "%s\n", dlerror()); exit(2); }
   l->name = path;
#define GET(field, name) *(void **)&l->field = sym(so, name, 1)
   GET(enc_create, "opus_encoder_create"); GET(enc_destroy, "opus_encoder_destroy"); GET(enc_ctl, "opus_encoder_ctl");
   GET(encode, "opus_encode"); GET(encode24, "opus_encode24"); GET(encode_float, "opus_encode_float");
   GET(dec_create, "opus_decoder_create"); GET(dec_destroy, "opus_decoder_destroy"); GET(dec_ctl, "opus_decoder_ctl");
   GET(decode, "opus_decode"); GET(decode24, "opus_decode24"); GET(decode_float, "opus_decode_float");
   GET(dd_create, "opus_dred_decoder_create"); GET(dd_destroy, "opus_dred_decoder_destroy");
   GET(dred_alloc, "opus_dred_alloc"); GET(dred_free, "opus_dred_free");
   GET(dred_parse, "opus_dred_parse"); GET(dred_decode_float, "opus_decoder_dred_decode_float");
   GET(ms_enc_create, "opus_multistream_surround_encoder_create"); GET(ms_enc_destroy, "opus_multistream_encoder_destroy");
   GET(ms_enc_ctl, "opus_multistream_encoder_ctl"); GET(ms_encode_float, "opus_multistream_encode_float");
   GET(ms_dec_create, "opus_multistream_decoder_create"); GET(ms_dec_destroy, "opus_multistream_decoder_destroy");
   GET(ms_decode_float, "opus_multistream_decode_float");
   GET(pr_enc_create, "opus_projection_ambisonics_encoder_create"); GET(pr_enc_destroy, "opus_projection_encoder_destroy");
   GET(pr_enc_ctl, "opus_projection_encoder_ctl"); GET(pr_encode_float, "opus_projection_encode_float");
   GET(frame_samples, "opus_packet_get_samples_per_frame"); GET(frame_count, "opus_packet_get_nb_frames");
   custom = dlsym(so, "opus_custom_mode_create") != NULL;
#define GETC(field, name) *(void **)&l->field = custom ? sym(so, name, 1) : NULL
   GETC(mode_create, "opus_custom_mode_create"); GETC(mode_destroy, "opus_custom_mode_destroy");
   GETC(c_enc_create, "opus_custom_encoder_create"); GETC(c_enc_destroy, "opus_custom_encoder_destroy");
   GETC(c_enc_ctl, "opus_custom_encoder_ctl"); GETC(c_encode_float, "opus_custom_encode_float");
   GETC(c_dec_create, "opus_custom_decoder_create"); GETC(c_dec_destroy, "opus_custom_decoder_destroy");
   GETC(c_decode_float, "opus_custom_decode_float");
}

static void differ(const char *fmt, ...)
{
   va_list ap;
   printf("DIFFERENT: ");
   va_start(ap, fmt); vprintf(fmt, ap); va_end(ap);
   printf("\n  in %s\n", what);
   exit(1);
}

static void same_int(const char *name, long a, long b, int frame)
{
   if (a != b) differ("%s at frame %d: fork %ld, upstream %ld", name, frame, a, b);
}

static void same_bytes(const char *name, const void *a, const void *b, size_t n, size_t unit, int frame)
{
   size_t i;
   if (memcmp(a, b, n) == 0) return;
   for (i = 0; ((const unsigned char *)a)[i] == ((const unsigned char *)b)[i]; i++);
   differ("%s at frame %d, element %lu", name, frame, (unsigned long)(i / unit));
}

/* ---- input ---- */

static unsigned long long rng_state;
static unsigned rnd(void)
{
   rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
   return (unsigned)(rng_state >> 33);
}
static int pick(int n) { return (int)(rnd() % (unsigned)n); }
static float unit(void) { return (float)(rnd() & 0xffffff) * (2.f / 16777216.f) - 1.f; }

typedef struct {
   int kind, fs, ch;
   long t;
   float phase, f0, level, amp[MAX_CHANNELS];
   float y1[3], y2[3], fc[3], bw[3];
   int voiced;
   struct { float phase[MAX_CHANNELS], step, env, decay, pan; } note[6];
} source;

enum { VOICE, MUSIC, CLICKS, CLIPPED, QUIET, WHITE, SWEEP, MIXED, HUGE_LEVEL, KINDS };

static void source_init(source *s, int kind, int fs, int ch)
{
   memset(s, 0, sizeof(*s));
   s->kind = kind; s->fs = fs; s->ch = ch; s->f0 = 120;
}

/* one sample for every channel; the pieces last 80 ms */
static void source_sample(source *s, float *x)
{
   int c, k;
   const float pi2 = 6.2831853f;
   int piece = s->fs * 2 / 25;
   int kind = s->kind;
   if (kind == MIXED) kind = (int)((s->t / (s->fs / 2)) % 6);
   if (s->t % piece == 0) {
      static const float formant[5][3] = {{730, 1090, 2440}, {270, 2290, 3010}, {300, 870, 2240}, {530, 1840, 2480}, {660, 1720, 2410}};
      int v = pick(5);
      s->voiced = pick(4);        /* 0 pause, 1 unvoiced, 2 and 3 voiced */
      s->f0 = 75.f + (float)pick(230);
      s->level = .05f + .4f * (float)fabs(unit());
      for (k = 0; k < 3; k++) { s->fc[k] = formant[v][k]; s->bw[k] = 60.f + 40.f * (float)k; }
      k = pick(6);
      s->note[k].step = 55.f * (float)pow(2., pick(60) / 12.) / (float)s->fs;
      s->note[k].env = .25f; s->note[k].decay = 1.f - 3.f / (float)s->fs; s->note[k].pan = unit();
      for (c = 0; c < s->ch; c++) s->amp[c] = .3f + .7f * (float)fabs(unit());
   }
   switch (kind) {
   case VOICE: {
      float e = 0, y = 0;
      s->phase += s->f0 / (float)s->fs;
      if (s->phase >= 1.f) { s->phase -= 1.f; if (s->voiced >= 2) e = 6.f; }
      if (s->voiced == 1) e = .7f * unit(); else if (s->voiced >= 2) e += .03f * unit();
      for (k = 0; k < 3; k++) {
         float r, f = s->fc[k], a1, o;
         if (f > .45f * (float)s->fs) f = .45f * (float)s->fs;
         r = (float)exp(-pi2 * .5f * s->bw[k] / (float)s->fs);
         a1 = 2.f * r * (float)cos(pi2 * f / (float)s->fs);
         o = (1.f - r) * e + a1 * s->y1[k] - r * r * s->y2[k];
         s->y2[k] = s->y1[k]; s->y1[k] = o; y += o;
      }
      for (c = 0; c < s->ch; c++) x[c] = s->level * s->amp[c] * y + .0005f * unit();
      break; }
   case MUSIC:
      for (c = 0; c < s->ch; c++) x[c] = 0;
      for (k = 0; k < 6; k++) {
         s->note[k].env *= s->note[k].decay;
         for (c = 0; c < s->ch; c++) {
            float p = s->note[k].phase[c] += s->note[k].step;
            if (p >= 1.f) p = s->note[k].phase[c] -= 1.f;
            x[c] += s->note[k].env * (1.f + (c & 1 ? s->note[k].pan : -s->note[k].pan)) *
               (float)(sin(pi2 * p) + .4 * sin(2 * pi2 * p) + .25 * sin(5 * pi2 * p) + .1 * sin(9 * pi2 * p)) * .5f;
         }
      }
      break;
   case CLICKS:
      for (c = 0; c < s->ch; c++) x[c] = (s->t % piece) < 20 ? .9f * unit() : .0001f * unit();
      break;
   case CLIPPED:
      s->phase += s->f0 / (float)s->fs; if (s->phase >= 1.f) s->phase -= 1.f;
      for (c = 0; c < s->ch; c++) x[c] = s->phase < .5f ? 1.f : -1.f;
      break;
   case QUIET:
      for (c = 0; c < s->ch; c++) x[c] = s->voiced ? .0002f * unit() : 0.f;
      break;
   case SWEEP:
      s->phase += (float)(s->t % (2 * s->fs)) / (4.f * (float)s->fs); if (s->phase >= 1.f) s->phase -= 1.f;
      for (c = 0; c < s->ch; c++) x[c] = .5f * (float)sin(pi2 * s->phase + (float)c);
      break;
   case HUGE_LEVEL: /* beyond full scale, which the float interface allows */
      for (c = 0; c < s->ch; c++) x[c] = 8.f * unit();
      break;
   default:
      for (c = 0; c < s->ch; c++) x[c] = s->level * unit();
   }
   s->t++;
}

typedef struct { float f[MAX_FRAME * MAX_CHANNELS]; opus_int16 s[MAX_FRAME * 2]; opus_int32 l[MAX_FRAME * 2]; } pcm;

static void source_read(source *s, pcm *p, int n)
{
   int i;
   for (i = 0; i < n; i++) source_sample(s, p->f + i * s->ch);
   if (s->ch > 2) return;
   for (i = 0; i < n * s->ch; i++) {
      float v = p->f[i] > 1.f ? 1.f : p->f[i] < -1.f ? -1.f : p->f[i];
      p->s[i] = (opus_int16)floor(.5 + 32767. * v);
      p->l[i] = (opus_int32)floor(.5 + 8388607. * v);
   }
}

/* ---- one encoder in both libraries, and decoders for its packets ---- */

typedef struct { OpusEncoder *st[2]; int fs, ch, api; opus_int32 range; unsigned char pkt[2][MAX_PACKET]; } encoder;

static void enc_ctl(encoder *e, int request, int value)
{
   same_int("encoder ctl", L[0].enc_ctl(e->st[0], request, value), L[1].enc_ctl(e->st[1], request, value), request);
}

static void encoder_open(encoder *e, int fs, int ch, int app, int api)
{
   int k, err[2];
   e->fs = fs; e->ch = ch; e->api = api;
   for (k = 0; k < 2; k++) e->st[k] = L[k].enc_create(fs, ch, app, &err[k]);
   if (err[0] || err[1]) { fprintf(stderr, "encoder: %d %d in %s\n", err[0], err[1], what); exit(2); }
}

static void encoder_close(encoder *e) { int k; for (k = 0; k < 2; k++) L[k].enc_destroy(e->st[k]); }

static int encode(encoder *e, const pcm *x, int n, int max, int frame)
{
   int k; opus_int32 len[2]; opus_uint32 r[2];
   for (k = 0; k < 2; k++) {
      len[k] = e->api == 0 ? L[k].encode(e->st[k], x->s, n, e->pkt[k], max) :
               e->api == 1 ? L[k].encode_float(e->st[k], x->f, n, e->pkt[k], max) :
                             L[k].encode24(e->st[k], x->l, n, e->pkt[k], max);
      L[k].enc_ctl(e->st[k], OPUS_GET_FINAL_RANGE_REQUEST, &r[k]);
   }
   same_int("packet length", len[0], len[1], frame);
   if (len[1] > 0) {
      int toc = e->pkt[1][0];
      same_bytes("packet", e->pkt[0], e->pkt[1], (size_t)len[1], 1, frame);
      same_int("encoder range", (long)r[0], (long)r[1], frame);
      if (toc & 0x80) count.celt++; else if ((toc & 0x60) == 0x60) count.hybrid++; else count.silk++;
   }
   return len[1];
}

typedef struct { OpusDecoder *st[2]; OpusDREDDecoder *dd[2]; OpusDRED *dred[2]; int fs, ch, api, gap, frame; } decoder;

static void dec_ctl(decoder *d, int request, int value)
{
   same_int("decoder ctl", L[0].dec_ctl(d->st[0], request, value), L[1].dec_ctl(d->st[1], request, value), request);
}

static void decoder_open(decoder *d, int fs, int ch, int cx, int api)
{
   int k, err;
   memset(d, 0, sizeof(*d));
   d->fs = fs; d->ch = ch; d->api = api;
   for (k = 0; k < 2; k++) {
      d->st[k] = L[k].dec_create(fs, ch, &err);
      if (err) { fprintf(stderr, "decoder: %d\n", err); exit(2); }
      d->dd[k] = L[k].dd_create(&err);
      if (err) d->dd[k] = NULL;
      d->dred[k] = L[k].dred_alloc(&err);
      if (err) d->dred[k] = NULL;
   }
   dec_ctl(d, OPUS_SET_COMPLEXITY_REQUEST, cx);
   dec_ctl(d, OPUS_SET_OSCE_BWE_REQUEST, 1);
}

static void decoder_close(decoder *d)
{
   int k;
   for (k = 0; k < 2; k++) {
      L[k].dec_destroy(d->st[k]);
      if (d->dd[k]) L[k].dd_destroy(d->dd[k]);
      if (d->dred[k]) L[k].dred_free(d->dred[k]);
   }
}

static float out[2][MAX_FRAME * MAX_CHANNELS];

/* offset >= 0: from DRED, that far before the packet that was parsed last */
static void decode(decoder *d, const unsigned char *pkt, opus_int32 len, int n, int fec, int offset)
{
   int k, r[2]; opus_uint32 rg[2];
   memset(out, 0, sizeof(out));
   for (k = 0; k < 2; k++) {
      if (offset >= 0) r[k] = L[k].dred_decode_float(d->st[k], d->dred[k], offset, out[k], n);
      else if (d->api == 0) r[k] = L[k].decode(d->st[k], pkt, len, (opus_int16 *)(void *)out[k], n, fec);
      else if (d->api == 1) r[k] = L[k].decode_float(d->st[k], pkt, len, out[k], n, fec);
      else r[k] = L[k].decode24(d->st[k], pkt, len, (opus_int32 *)(void *)out[k], n, fec);
      L[k].dec_ctl(d->st[k], OPUS_GET_FINAL_RANGE_REQUEST, &rg[k]);
   }
   same_int("decoder return value", r[0], r[1], d->frame);
   same_bytes("decoded audio", out[0], out[1], sizeof(out[0]), d->api == 0 && offset < 0 ? 2 : 4, d->frame);
   same_int("decoder range", (long)rg[0], (long)rg[1], d->frame);
   if (r[1] > 0) count.samples += (long long)r[1] * d->ch;
   count.frames++; d->frame++;
}

/* how: 0 conceal everything, 1 use the FEC, 2 use DRED, then the FEC */
static void receive(decoder *d, const unsigned char *pkt, opus_int32 len, int lost, int how)
{
   int n, k, av[2] = {0, 0}, end[2] = {0, 0};
   if (lost) { d->gap++; count.lost++; if (d->gap <= 50) return; }
   if (len <= 0) return;
   n = L[1].frame_samples(pkt, d->fs) * L[1].frame_count(pkt, len);
   if (n <= 0 || n > d->fs * 3 / 25) n = d->fs / 50;
   if (d->gap && how == 2 && d->dd[0] && d->dd[1]) {
      for (k = 0; k < 2; k++) av[k] = L[k].dred_parse(d->dd[k], d->dred[k], pkt, len, d->fs, d->fs, &end[k], 0);
      same_int("DRED length", av[0], av[1], d->frame);
      same_int("DRED end", end[0], end[1], d->frame);
   }
   for (; d->gap > 0; d->gap--) {
      if (av[1] >= d->gap * n) { decode(d, NULL, 0, n, 0, d->gap * n); count.dred++; }
      else if (d->gap == 1 && how >= 1) { decode(d, pkt, len, n, 1, -1); count.fec++; }
      else decode(d, NULL, 0, n, 0, -1);
   }
   if (!lost) decode(d, pkt, len, d->fs * 3 / 25, 0, -1);
}

/* ---- the matrix ---- */

static const int rates[5] = {8000, 12000, 16000, 24000, 48000};
static const int dec_cx[6] = {0, 5, 6, 7, 10, 3};
static const int units[9] = {8, 8, 4, 16, 24, 8, 1, 2, 48}; /* of 2.5 ms */
static const char *const feature_name[4] = {"plain", "fec", "dtx", "dred"};

static void stream(int mode, int fs, int ch, int cx, int feature, int index, float seconds)
{
   static encoder e; static pcm x;
   decoder d[3]; source s;
   int i, k, u, n, frames, bitrate, app, burst = 0;
   rng_state = 77 + (unsigned)index;
   u = units[(index * 7 + feature) % 9];
   if (mode != 1002 && u < 4) u = 4;
   if (mode == 1001 && u > 8) u = 8;
   n = fs / 400 * u;
   app = mode == 1002 && index % 3 == 0 ? OPUS_APPLICATION_RESTRICTED_LOWDELAY : (index & 1) ? OPUS_APPLICATION_AUDIO : OPUS_APPLICATION_VOIP;
   bitrate = (mode == 1000 ? 8000 + fs * 3 / 4 + 4000 * (index % 5) : mode == 1001 ? 24000 + 6000 * (index % 5) : 24000 + 24000 * (index % 7)) * (ch + 1) / 2;
   if (feature == 3) bitrate += 24000;
   sprintf(what, "matrix: mode %d, %d Hz, %d channels, complexity %d, %s, %d b/s, frame %g ms, application %d (job %d)",
      mode, fs, ch, cx, feature_name[feature], bitrate, u * 2.5, app, index);
   encoder_open(&e, fs, ch, app, index % 3);
   if (app != OPUS_APPLICATION_RESTRICTED_LOWDELAY) enc_ctl(&e, SET_FORCE_MODE, mode);
   enc_ctl(&e, OPUS_SET_BITRATE_REQUEST, bitrate);
   enc_ctl(&e, OPUS_SET_COMPLEXITY_REQUEST, cx);
   enc_ctl(&e, OPUS_SET_VBR_REQUEST, index % 4 != 3);
   enc_ctl(&e, OPUS_SET_VBR_CONSTRAINT_REQUEST, index % 5 == 0);
   if (mode == 1001) enc_ctl(&e, OPUS_SET_BANDWIDTH_REQUEST, fs == 24000 || index % 2 ? OPUS_BANDWIDTH_SUPERWIDEBAND : OPUS_BANDWIDTH_FULLBAND);
   if (feature == 1) { enc_ctl(&e, OPUS_SET_INBAND_FEC_REQUEST, 1 + index % 2); enc_ctl(&e, OPUS_SET_PACKET_LOSS_PERC_REQUEST, 10 + index % 20); }
   if (feature == 2) enc_ctl(&e, OPUS_SET_DTX_REQUEST, 1);
   if (feature == 3) { enc_ctl(&e, OPUS_SET_PACKET_LOSS_PERC_REQUEST, 20); enc_ctl(&e, OPUS_SET_DRED_DURATION_REQUEST, 20 + index % 80); }
   decoder_open(&d[0], fs, ch, dec_cx[index % 6], (index + 1) % 3);
   decoder_open(&d[1], rates[(index / 2) % 5], 1 + index % 2, dec_cx[(index / 6) % 6], index % 3);
   decoder_open(&d[2], index % 2 ? 48000 : 16000, ch, dec_cx[1 + index % 4], 1);
   source_init(&s, feature == 2 ? (index % 2 ? QUIET : MIXED) : mode == 1002 ? (index % 3 ? MUSIC : MIXED) : (index % 4 == 3 ? MIXED : VOICE), fs, ch);
   frames = (int)(seconds * 400 / (float)u);
   if (frames < 8) frames = 8;
   for (i = 0; i < frames; i++) {
      opus_int32 len;
      source_read(&s, &x, n);
      len = encode(&e, &x, n, 1500 > MAX_PACKET ? MAX_PACKET : 1500 * (u + 7) / 8 > MAX_PACKET ? MAX_PACKET : 1500 * (u + 7) / 8, i);
      if (len <= 0) continue;
      receive(&d[0], e.pkt[1], len, 0, 0);
      receive(&d[1], e.pkt[1], len, i > 1 && pick(5) == 0, 1);
      if (burst > 0) burst--; else if (i > 1 && pick(12) == 0) burst = 1 + pick(6);
      receive(&d[2], e.pkt[1], len, burst > 0, feature == 3 ? 2 : 0);
   }
   for (k = 0; k < 3; k++) decoder_close(&d[k]);
   encoder_close(&e);
   count.streams++;
}

static void multistream(int ambisonics, int fs, int ch, int cx, float seconds)
{
   static pcm x; static unsigned char pkt[2][MAX_PACKET * 4];
   OpusMSEncoder *e[2]; OpusProjectionEncoder *p[2]; OpusMSDecoder *d[2]; source s;
   int k, i, err, streams, coupled, n = fs / 50; unsigned char map[256];
   sprintf(what, "%s, %d Hz, %d channels, complexity %d", ambisonics ? "ambisonics" : "surround", fs, ch, cx);
   rng_state = 5; source_init(&s, MIXED, fs, ch);
   for (k = 0; k < 2; k++) {
      if (ambisonics) {
         p[k] = L[k].pr_enc_create(fs, ch, 3, &streams, &coupled, OPUS_APPLICATION_AUDIO, &err);
         if (err) { fprintf(stderr, "projection encoder: %d\n", err); exit(2); }
         L[k].pr_enc_ctl(p[k], OPUS_SET_COMPLEXITY_REQUEST, cx);
         for (i = 0; i < streams + coupled; i++) map[i] = (unsigned char)i;
      } else {
         e[k] = L[k].ms_enc_create(fs, ch, 1, &streams, &coupled, map, OPUS_APPLICATION_AUDIO, &err);
         if (err) { fprintf(stderr, "surround encoder: %d\n", err); exit(2); }
         L[k].ms_enc_ctl(e[k], OPUS_SET_COMPLEXITY_REQUEST, cx);
      }
      d[k] = L[k].ms_dec_create(fs, ch, streams, coupled, map, &err);
      if (err) { fprintf(stderr, "multistream decoder: %d\n", err); exit(2); }
   }
   for (i = 0; i < (int)(seconds * 50); i++) {
      int len[2], r[2], lost = i % 9 == 8;
      source_read(&s, &x, n);
      for (k = 0; k < 2; k++) len[k] = ambisonics ? L[k].pr_encode_float(p[k], x.f, n, pkt[k], sizeof(pkt[k])) : L[k].ms_encode_float(e[k], x.f, n, pkt[k], sizeof(pkt[k]));
      same_int("packet length", len[0], len[1], i);
      if (len[1] <= 0) continue;
      same_bytes("packet", pkt[0], pkt[1], (size_t)len[1], 1, i);
      memset(out, 0, sizeof(out));
      for (k = 0; k < 2; k++) r[k] = L[k].ms_decode_float(d[k], lost ? NULL : pkt[1], lost ? 0 : len[1], out[k], n, 0);
      same_int("decoder return value", r[0], r[1], i);
      same_bytes("decoded audio", out[0], out[1], sizeof(out[0]), 4, i);
      count.multi++; count.samples += (long long)n * ch;
   }
   for (k = 0; k < 2; k++) { if (ambisonics) L[k].pr_enc_destroy(p[k]); else L[k].ms_enc_destroy(e[k]); L[k].ms_dec_destroy(d[k]); }
   count.streams++;
}

static void custom(int fs, int n, int ch, int cx, float seconds)
{
   static pcm x; static unsigned char pkt[2][1275];
   void *m[2], *e[2], *d[2]; source s; int i, k, err, frames;
   sprintf(what, "custom mode, %d Hz, frame %d, %d channels, complexity %d", fs, n, ch, cx);
   rng_state = 9; source_init(&s, MIXED, fs, ch);
   for (k = 0; k < 2; k++) {
      m[k] = L[k].mode_create(fs, n, &err);
      if (err) { fprintf(stderr, "custom mode: %d in %s\n", err, what); exit(2); }
      e[k] = L[k].c_enc_create(m[k], ch, &err); d[k] = L[k].c_dec_create(m[k], ch, &err);
      L[k].c_enc_ctl(e[k], OPUS_SET_COMPLEXITY_REQUEST, cx);
   }
   frames = (int)(seconds * (float)fs / (float)n);
   for (i = 0; i < frames; i++) {
      int len[2], r[2], lost = i % 11 == 10;
      source_read(&s, &x, n);
      for (k = 0; k < 2; k++) len[k] = L[k].c_encode_float(e[k], x.f, n, pkt[k], 40 + 60 * ch + (i % 7) * 8);
      same_int("packet length", len[0], len[1], i);
      if (len[1] <= 0) { fprintf(stderr, "custom encoder: %d in %s\n", len[1], what); exit(2); }
      same_bytes("packet", pkt[0], pkt[1], (size_t)len[1], 1, i);
      memset(out, 0, sizeof(out));
      for (k = 0; k < 2; k++) r[k] = L[k].c_decode_float(d[k], lost ? NULL : pkt[1], lost ? 0 : len[1], out[k], n);
      same_int("decoder return value", r[0], r[1], i);
      same_bytes("decoded audio", out[0], out[1], sizeof(out[0]), 4, i);
      count.custom++; count.samples += (long long)n * ch;
   }
   for (k = 0; k < 2; k++) { L[k].c_enc_destroy(e[k]); L[k].c_dec_destroy(d[k]); L[k].mode_destroy(m[k]); }
   count.streams++;
}

static void matrix(int shard, int shards, int full)
{
   int mode, r, ch, cx, f, job = 0;
   float seconds = full ? 4.f : 1.f;
#define MINE (job++ % shards == shard)
   for (cx = 10; cx >= 0; cx--) for (mode = 1000; mode <= 1002; mode++) for (r = 0; r < 5; r++) for (ch = 1; ch <= 2; ch++) {
      if (mode == 1001 && rates[r] < 24000) continue; /* no hybrid mode there */
      for (f = 0; f < 4; f++) {
         int index = job;
         if (!full && f != (cx + r + ch + mode) % 4) continue;
         if (MINE) stream(mode, rates[r], ch, cx, f, index, seconds);
      }
   }
   for (cx = 0; cx <= 10; cx += full ? 1 : 5) {
      if (MINE) multistream(0, 48000, 6, cx, seconds / 2);
      if (MINE) multistream(1, 48000, 4, cx, seconds / 2);
      if (MINE) multistream(0, 16000, 3, cx, seconds / 2);
   }
   if (L[0].mode_create && L[1].mode_create) {
      static const int modes[8][2] = {{48000, 960}, {48000, 480}, {48000, 120}, {44100, 1024}, {44100, 512}, {48000, 640}, {32000, 512}, {24000, 480}};
      for (cx = 0; cx <= 10; cx += full ? 2 : 5) for (r = 0; r < 8; r++) for (ch = 1; ch <= 2; ch++)
         if (MINE) custom(modes[r][0], modes[r][1], ch, cx, seconds / 2);
   }
}

/* ---- the fuzz: settings that change in mid-stream, any input, lost and damaged packets ---- */

static void change(encoder *e)
{
   static const int modes[4] = {OPUS_AUTO, 1000, 1001, 1002};
   static const int bw[6] = {OPUS_AUTO, OPUS_BANDWIDTH_NARROWBAND, OPUS_BANDWIDTH_MEDIUMBAND, OPUS_BANDWIDTH_WIDEBAND, OPUS_BANDWIDTH_SUPERWIDEBAND, OPUS_BANDWIDTH_FULLBAND};
   switch (pick(14)) {
   case 0: enc_ctl(e, SET_FORCE_MODE, modes[pick(4)]); break;
   case 1: enc_ctl(e, OPUS_SET_BANDWIDTH_REQUEST, bw[pick(6)]); break;
   case 2: enc_ctl(e, OPUS_SET_BITRATE_REQUEST, 6000 + pick(pick(2) ? 40000 : 250000)); break;
   case 3: enc_ctl(e, OPUS_SET_COMPLEXITY_REQUEST, pick(11)); break;
   case 4: enc_ctl(e, OPUS_SET_VBR_REQUEST, pick(2)); enc_ctl(e, OPUS_SET_VBR_CONSTRAINT_REQUEST, pick(2)); break;
   case 5: enc_ctl(e, OPUS_SET_INBAND_FEC_REQUEST, pick(3)); enc_ctl(e, OPUS_SET_PACKET_LOSS_PERC_REQUEST, pick(40)); break;
   case 6: enc_ctl(e, OPUS_SET_DTX_REQUEST, pick(2)); break;
   case 7: enc_ctl(e, OPUS_SET_SIGNAL_REQUEST, pick(2) ? OPUS_AUTO : pick(2) ? OPUS_SIGNAL_VOICE : OPUS_SIGNAL_MUSIC); break;
   case 8: enc_ctl(e, OPUS_SET_FORCE_CHANNELS_REQUEST, pick(3) ? OPUS_AUTO : 1 + pick(e->ch)); break;
   case 9: enc_ctl(e, OPUS_SET_LSB_DEPTH_REQUEST, 8 + pick(17)); break;
   case 10: enc_ctl(e, OPUS_SET_PREDICTION_DISABLED_REQUEST, pick(4) == 0); break;
   case 11: enc_ctl(e, OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, pick(2)); break;
   case 12: enc_ctl(e, OPUS_SET_DRED_DURATION_REQUEST, pick(3) ? 0 : pick(104)); break;
   default: enc_ctl(e, OPUS_RESET_STATE, 0);
   }
}

static void fuzz_stream(unsigned long long seed)
{
   static const int apps[3] = {OPUS_APPLICATION_VOIP, OPUS_APPLICATION_AUDIO, OPUS_APPLICATION_RESTRICTED_LOWDELAY};
   static encoder e; static pcm x; static unsigned char bad[MAX_PACKET];
   decoder d[2]; source s;
   int i, k, fs, ch, u, frames = 60 + pick(120), burst[2] = {0, 0};
   (void)seed;
   fs = rates[pick(5)]; ch = 1 + pick(2);
   encoder_open(&e, fs, ch, apps[pick(3)], pick(3));
   for (i = pick(12); i > 0; i--) change(&e);
   for (k = 0; k < 2; k++) decoder_open(&d[k], rates[pick(5)], 1 + pick(2), pick(11), pick(3));
   source_init(&s, pick(KINDS), fs, ch);
   u = units[pick(9)];
   for (i = 0; i < frames; i++) {
      opus_int32 len; int max = pick(6) ? 1500 : 2 + pick(400);
      if (pick(12) == 0) change(&e);
      if (pick(25) == 0) u = units[pick(9)];
      if (pick(40) == 0) s.kind = pick(KINDS);
      source_read(&s, &x, fs / 400 * u);
      len = encode(&e, &x, fs / 400 * u, max, i);
      if (len <= 0) continue;
      for (k = 0; k < 2; k++) {
         const unsigned char *p = e.pkt[1]; opus_int32 l = len;
         if (pick(60) == 0) dec_ctl(&d[k], OPUS_SET_COMPLEXITY_REQUEST, pick(11));
         if (pick(200) == 0) dec_ctl(&d[k], OPUS_RESET_STATE, 0);
         if (pick(200) == 0) dec_ctl(&d[k], OPUS_SET_GAIN_REQUEST, pick(4000) - 2000);
         if (pick(20) == 0) { /* damaged, not lost */
            int j; memcpy(bad, p, (size_t)l); p = bad;
            if (pick(5) == 0) l = 1 + pick(l);
            for (j = 1 + pick(8); j > 0; j--) bad[pick(4) ? pick(l) : 0] ^= (unsigned char)(1 << pick(8));
            count.damaged++;
         }
         if (burst[k] > 0) burst[k]--; else if (pick(15) == 0) burst[k] = 1 + pick(8);
         receive(&d[k], p, l, burst[k] > 0, pick(3));
      }
   }
   for (k = 0; k < 2; k++) decoder_close(&d[k]);
   encoder_close(&e);
   count.streams++;
}

int main(int argc, char **argv)
{
   if (argc < 6) { fprintf(stderr, "usage: compare FORK.so UPSTREAM.so matrix SHARD SHARDS [full] | fuzz SEED SECONDS\n"); return 2; }
   setvbuf(stdout, NULL, _IOLBF, 0);
   load(&L[0], argv[1]); load(&L[1], argv[2]);
   if (L[0].encode == L[1].encode) { fprintf(stderr, "this is one library twice\n"); return 2; }
   if (strcmp(argv[3], "matrix") == 0) matrix(atoi(argv[4]), atoi(argv[5]), argc > 6 && strcmp(argv[6], "full") == 0);
   else {
      unsigned long long seed = strtoull(argv[4], NULL, 10);
      time_t end = time(NULL) + atoi(argv[5]);
      /* at least one stream, so that "fuzz SEED 0" repeats a difference */
      do {
         sprintf(what, "fuzz %llu 0", seed);
         rng_state = seed * 0x9E3779B97F4A7C15ULL;
         fuzz_stream(seed);
         seed++;
      } while (time(NULL) < end);
   }
   printf("same: streams=%lld silk=%lld hybrid=%lld celt=%lld multistream=%lld custom=%lld decodes=%lld lost=%lld fec=%lld dred=%lld damaged=%lld samples=%lld\n",
      count.streams, count.silk, count.hybrid, count.celt, count.multi, count.custom, count.frames, count.lost, count.fec, count.dred, count.damaged, count.samples);
   return 0;
}
