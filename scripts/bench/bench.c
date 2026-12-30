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

/* Times builds of libopus against each other in one process, taking turns.

   bench [-r ROUNDS] [-p FRAMES] [-c ROUND.csv] DIRECTORY JOB NAME=LIBRARY[,VARIABLE=VALUE] ...

   DIRECTORY has the input: speech48.s16 and speech16.s16 (mono), music48.s16
   (stereo), 16 bit PCM in the byte order of the machine. The first library is
   the reference; it also writes the packets that all decoders get. -p: one
   frame every 20 ms instead of back to back, that many frames per round.
   VARIABLE is set in the environment while the library is loaded.

   A round is the whole input once for every library, from a new encoder or
   decoder, and the order changes from round to round. The clock is read at the
   start and the end of a round, or around every frame with -p. An untimed pass
   before the first round takes the checksums of the output. Prints for each library
   the median time and cycles of a frame, the median over the rounds of
   (reference time / its time), the 10th and 90th percentile of that, and
   whether its output is the same as each of the others'. */
#ifdef __linux__
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "opus.h"

#define MAX_LIBS 8
#define MAX_ROUNDS 201
#define MAX_PACKET 4000
#define MAX_FRAMES 6000
#define MAX_GAP 20

typedef struct {
   const char *name, *input;
   int fs, ch, application, bitrate, complexity;
   int fec, loss_perc;       /* encoder settings */
   int dred;                 /* encoder: length in 10 ms */
   int decode;               /* time the decoder, not the encoder */
   int decoder_complexity;
   int loss;                 /* percent of the packets the decoder misses */
   enum { NONE, CONCEAL, FEC, DRED } repair;
   const char *what;
} job;

#define VOIP OPUS_APPLICATION_VOIP
#define AUDIO OPUS_APPLICATION_AUDIO
static const job jobs[] = {
   /* voice call */
   {"enc-voice-24k", "speech48", 48000, 1, VOIP, 24000, 9, 1, 10, 0, 0, 0, 0, NONE, "encode, voice call, 48 kHz mono, 24 kb/s, FEC"},
   {"enc-voice-32k", "speech48", 48000, 1, VOIP, 32000, 9, 1, 10, 0, 0, 0, 0, NONE, "encode, voice call, 48 kHz mono, 32 kb/s, FEC"},
   {"enc-voice-32k-c5", "speech48", 48000, 1, VOIP, 32000, 5, 1, 10, 0, 0, 0, 0, NONE, "the same at complexity 5"},
   {"enc-voice-32k-c10", "speech48", 48000, 1, VOIP, 32000, 10, 1, 10, 0, 0, 0, 0, NONE, "the same at complexity 10"},
   {"enc-wideband-16k", "speech16", 16000, 1, VOIP, 16000, 9, 0, 0, 0, 0, 0, 0, NONE, "encode, wideband voice, 16 kHz mono, 16 kb/s"},
   {"enc-wideband-20k", "speech16", 16000, 1, VOIP, 20000, 9, 0, 0, 0, 0, 0, 0, NONE, "encode, wideband voice, 16 kHz mono, 20 kb/s"},
   {"enc-chat-64k", "speech48", 48000, 1, VOIP, 64000, 9, 0, 0, 0, 0, 0, 0, NONE, "encode, group voice chat, 48 kHz mono, 64 kb/s"},
   {"enc-music-128k", "music48", 48000, 2, AUDIO, 128000, 9, 0, 0, 0, 0, 0, 0, NONE, "encode, music, 48 kHz stereo, 128 kb/s"},
   {"enc-music-128k-c10", "music48", 48000, 2, AUDIO, 128000, 10, 0, 0, 0, 0, 0, 0, NONE, "the same at complexity 10"},
   {"dec-voice-24k", "speech48", 48000, 1, VOIP, 24000, 9, 1, 10, 0, 1, 0, 0, NONE, "decode, voice call, 24 kb/s"},
   {"dec-voice-32k", "speech48", 48000, 1, VOIP, 32000, 9, 1, 10, 0, 1, 0, 0, NONE, "decode, voice call, 32 kb/s"},
   {"dec-wideband-20k", "speech16", 16000, 1, VOIP, 20000, 9, 0, 0, 0, 1, 0, 0, NONE, "decode, wideband voice, 20 kb/s"},
   {"dec-chat-64k", "speech48", 48000, 1, VOIP, 64000, 9, 0, 0, 0, 1, 0, 0, NONE, "decode, group voice chat, 64 kb/s"},
   {"dec-music-128k", "music48", 48000, 2, AUDIO, 128000, 9, 0, 0, 0, 1, 0, 0, NONE, "decode, music, 48 kHz stereo, 128 kb/s"},
   {"dec-voice-32k-loss-plc", "speech48", 48000, 1, VOIP, 32000, 9, 1, 10, 0, 1, 0, 5, CONCEAL, "decode, voice call, 32 kb/s, 5 % loss, classic concealment"},
   {"dec-voice-32k-loss-fec", "speech48", 48000, 1, VOIP, 32000, 9, 1, 10, 0, 1, 0, 5, FEC, "decode, voice call, 32 kb/s, 5 % loss, FEC"},
   /* neural decoder features, only with a raised decoder complexity */
   {"dec-voice-32k-loss-deepplc", "speech48", 48000, 1, VOIP, 32000, 9, 1, 10, 0, 1, 5, 5, CONCEAL, "decode, 32 kb/s, 5 % loss, deep PLC (decoder complexity 5)"},
   {"dec-wideband-20k-loss-deepplc", "speech16", 16000, 1, VOIP, 20000, 9, 0, 0, 0, 1, 5, 5, CONCEAL, "decode, wideband, 20 kb/s, 5 % loss, deep PLC (decoder complexity 5)"},
   {"dec-wideband-20k-loss-lace", "speech16", 16000, 1, VOIP, 20000, 9, 0, 0, 0, 1, 6, 5, CONCEAL, "decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE LACE (6)"},
   {"dec-wideband-20k-loss-nolace", "speech16", 16000, 1, VOIP, 20000, 9, 0, 0, 0, 1, 7, 5, CONCEAL, "decode, wideband, 20 kb/s, 5 % loss, deep PLC and OSCE NoLACE (7)"},
   /* builds with DRED */
   {"enc-dred-voice-48k", "speech48", 48000, 1, VOIP, 48000, 9, 1, 20, 100, 0, 0, 0, NONE, "encode, voice call, 48 kb/s, FEC, 1 s of DRED"},
   {"enc-dred-wideband-40k", "speech16", 16000, 1, VOIP, 40000, 9, 0, 20, 100, 0, 0, 0, NONE, "encode, wideband voice, 40 kb/s, 1 s of DRED"},
   {"dec-dred-voice-48k", "speech48", 48000, 1, VOIP, 48000, 9, 1, 20, 100, 1, 5, 5, DRED, "decode, voice call, 48 kb/s, 5 % loss, gaps filled from DRED"},
   {"dec-dred-wideband-40k", "speech16", 16000, 1, VOIP, 40000, 9, 0, 20, 100, 1, 5, 5, DRED, "decode, wideband voice, 40 kb/s, 5 % loss, gaps filled from DRED"},
   {NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NONE, NULL}
};

typedef struct {
   const char *name;
   OpusEncoder *(*enc_create)(opus_int32, int, int, int *);
   void (*enc_destroy)(OpusEncoder *);
   int (*enc_ctl)(OpusEncoder *, int, ...);
   opus_int32 (*encode)(OpusEncoder *, const opus_int16 *, int, unsigned char *, opus_int32);
   OpusDecoder *(*dec_create)(opus_int32, int, int *);
   void (*dec_destroy)(OpusDecoder *);
   int (*dec_ctl)(OpusDecoder *, int, ...);
   int (*decode)(OpusDecoder *, const unsigned char *, opus_int32, opus_int16 *, int, int);
   OpusDREDDecoder *(*dd_create)(int *);
   void (*dd_destroy)(OpusDREDDecoder *);
   OpusDRED *(*dred_alloc)(int *);
   void (*dred_free)(OpusDRED *);
   int (*dred_parse)(OpusDREDDecoder *, OpusDRED *, const unsigned char *, opus_int32, opus_int32, opus_int32, int *, int);
   int (*dred_decode)(OpusDecoder *, const OpusDRED *, opus_int32, opus_int16 *, opus_int32);
   const char *(*version)(void);
   unsigned long long hash;
   double ns[MAX_ROUNDS], cycles[MAX_ROUNDS];
} lib;

static lib libs[MAX_LIBS];
static opus_int16 *pcm;
static int frames;
static unsigned char packet[MAX_FRAMES][MAX_PACKET];
static int length[MAX_FRAMES];
static unsigned char missing[MAX_FRAMES];
static int paced, counter = -1;

static void die(const char *what) { fprintf(stderr, "bench: %s\n", what); exit(2); }
#define CHECK(call) do { if ((call) != OPUS_OK) die(#call); } while (0)

static void load(lib *l, char *arg)
{
   char *path = strchr(arg, '='), *var, *value = NULL;
   void *so;
   if (!path) die("NAME=LIBRARY expected");
   *path++ = 0;
   var = strchr(path, ',');
   if (var) { *var++ = 0; value = strchr(var, '='); if (!value) die("VARIABLE=VALUE expected"); *value++ = 0; setenv(var, value, 1); }
   so = dlopen(path, RTLD_NOW | RTLD_LOCAL);
   if (!so) die(dlerror());
   l->name = arg;
#define GET(field, name) do { *(void **)&l->field = dlsym(so, name); if (!l->field) die(name); } while (0)
   GET(enc_create, "opus_encoder_create"); GET(enc_destroy, "opus_encoder_destroy"); GET(enc_ctl, "opus_encoder_ctl"); GET(encode, "opus_encode");
   GET(dec_create, "opus_decoder_create"); GET(dec_destroy, "opus_decoder_destroy"); GET(dec_ctl, "opus_decoder_ctl"); GET(decode, "opus_decode");
   GET(dd_create, "opus_dred_decoder_create"); GET(dd_destroy, "opus_dred_decoder_destroy"); GET(dred_alloc, "opus_dred_alloc");
   GET(dred_free, "opus_dred_free"); GET(dred_parse, "opus_dred_parse"); GET(dred_decode, "opus_decoder_dred_decode");
   GET(version, "opus_get_version_string");
   if (var) { int e; OpusDecoder *d = l->dec_create(48000, 1, &e); if (d) l->dec_destroy(d); unsetenv(var); }
}

static void counter_open(void)
{
#ifdef __linux__
   struct perf_event_attr a;
   memset(&a, 0, sizeof(a));
   a.type = PERF_TYPE_HARDWARE; a.size = sizeof(a); a.config = PERF_COUNT_HW_CPU_CYCLES; a.exclude_kernel = 1; a.exclude_hv = 1;
   counter = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
#endif
}
static unsigned long long cycles(void)
{
   unsigned long long v = 0;
   if (counter >= 0 && read(counter, &v, 8) != 8) die("cycle counter");
   return v;
}
static double now(clockid_t c) { struct timespec t; clock_gettime(c, &t); return (double)t.tv_sec * 1e9 + (double)t.tv_nsec; }

static void hash(unsigned long long *h, const void *data, size_t n)
{
   const unsigned char *p = data; size_t i;
   for (i = 0; i < n; i++) *h = (*h ^ p[i]) * 1099511628211ULL;
}

static double t_ns, t_wait, t_start; static unsigned long long t_cycles, c_start;
static int checking; /* the untimed pass that takes the checksums */
/* The cycle counter is a system call, so it is outside of what is timed; the clock of a paced frame is not one. */
static void start(clockid_t c) { c_start = cycles(); t_start = now(c); }
static void stop(clockid_t c) { t_ns += now(c) - t_start; t_cycles += cycles() - c_start; }
#define ROUND(f) do { if (!paced && !checking) f(CLOCK_THREAD_CPUTIME_ID); } while (0)
#define BEGIN do { if (paced && !checking) { wait_turn(); start(CLOCK_MONOTONIC); } } while (0)
#define END do { if (paced && !checking) stop(CLOCK_MONOTONIC); } while (0)
static void wait_turn(void)
{
   double left;
   t_wait += 20e6;
   left = t_wait - now(CLOCK_MONOTONIC);
   if (left > 0) { struct timespec s; s.tv_sec = 0; s.tv_nsec = (long)left; nanosleep(&s, NULL); }
}

static OpusEncoder *encoder(const lib *l, const job *j)
{
   int e; OpusEncoder *st = l->enc_create(j->fs, j->ch, j->application, &e);
   if (e) die("encoder");
   CHECK(l->enc_ctl(st, OPUS_SET_BITRATE(j->bitrate)));
   if (j->complexity != 9) CHECK(l->enc_ctl(st, OPUS_SET_COMPLEXITY(j->complexity)));
   CHECK(l->enc_ctl(st, OPUS_SET_INBAND_FEC(j->fec)));
   CHECK(l->enc_ctl(st, OPUS_SET_PACKET_LOSS_PERC(j->loss_perc)));
   if (j->dred) CHECK(l->enc_ctl(st, OPUS_SET_DRED_DURATION(j->dred)));
   return st;
}

static void run_encoder(lib *l, const job *j, int n, int keep)
{
   static unsigned char buf[MAX_PACKET];
   OpusEncoder *st = encoder(l, j); int i, size = j->fs / 50;
   unsigned long long h = 14695981039346656037ULL;
   ROUND(start);
   for (i = 0; i < n; i++) {
      int len;
      BEGIN; len = l->encode(st, pcm + i * size * j->ch, size, buf, sizeof(buf)); END;
      if (len < 0) die("encode");
      if (checking) { hash(&h, &len, sizeof(len)); hash(&h, buf, (size_t)len); }
      if (keep) { memcpy(packet[i], buf, (size_t)len); length[i] = len; }
   }
   ROUND(stop);
   l->enc_destroy(st);
   if (checking) l->hash = h;
}

static void run_decoder(lib *l, const job *j, int n)
{
   static opus_int16 out[MAX_GAP * 960 * 2];
   int e, i, gap = 0, size = j->fs / 50;
   unsigned long long h = 14695981039346656037ULL;
   OpusDecoder *st = l->dec_create(j->fs, j->ch, &e);
   OpusDREDDecoder *dd = NULL; OpusDRED *dred = NULL;
   if (e) die("decoder");
   if (j->decoder_complexity) CHECK(l->dec_ctl(st, OPUS_SET_COMPLEXITY(j->decoder_complexity)));
   if (j->repair == DRED) { dd = l->dd_create(&e); if (e) die("DRED decoder"); dred = l->dred_alloc(&e); if (e) die("DRED"); }
#define DECODE(call) do { if ((call) != size) die("decode"); } while (0)
   ROUND(start);
   for (i = 0; i < n; i++) {
      if (missing[i] && i + 1 < n && gap < MAX_GAP) { gap++; continue; }
      if (gap) {
         int k, have = 0, end = 0; opus_int16 *o = out;
         BEGIN;
         if (dred) have = l->dred_parse(dd, dred, packet[i], length[i], j->fs, j->fs, &end, 0);
         for (k = gap; k > 0; k--, o += size * j->ch) {
            if (dred && have >= k * size) DECODE(l->dred_decode(st, dred, k * size, o, size));
            else if (k == 1 && j->repair >= FEC) DECODE(l->decode(st, packet[i], length[i], o, size, 1));
            else DECODE(l->decode(st, NULL, 0, o, size, 0));
         }
         END;
         if (checking) hash(&h, out, (size_t)(gap * size * j->ch) * 2);
         gap = 0;
      }
      BEGIN; DECODE(l->decode(st, packet[i], length[i], out, size, 0)); END;
      if (checking) hash(&h, out, (size_t)(size * j->ch) * 2);
   }
   ROUND(stop);
   l->dec_destroy(st);
   if (dd) { l->dd_destroy(dd); l->dred_free(dred); }
   if (checking) l->hash = h;
}

static int compare(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double quantile(const double *v, int n, double q)
{
   double s[MAX_ROUNDS];
   memcpy(s, v, sizeof(double) * (size_t)n); qsort(s, (size_t)n, sizeof(double), compare);
   return s[(int)(q * (n - 1) + .5)];
}

int main(int argc, char **argv)
{
   int rounds = 21, i, k, r, n_libs, n; const char *csv = NULL; const job *j; char path[1024]; FILE *f; size_t size; long bytes;
   unsigned seed = 1;
   while ((i = getopt(argc, argv, "r:p:c:")) != -1) {
      if (i == 'r') rounds = atoi(optarg); else if (i == 'p') paced = atoi(optarg); else if (i == 'c') csv = optarg; else return 2;
   }
   argc -= optind; argv += optind;
   if (argc == 0) { for (j = jobs; j->name; j++) printf("%s\t%s\n", j->name, j->what); return 0; }
   if (argc < 3 || argc > MAX_LIBS + 2 || rounds < 1 || rounds > MAX_ROUNDS) die("usage: bench [-r ROUNDS] [-p FRAMES] [-c CSV] DIRECTORY JOB NAME=LIBRARY ...; without arguments: the jobs");
   for (j = jobs; j->name && strcmp(j->name, argv[1]); j++);
   if (!j->name) die("unknown job");
   snprintf(path, sizeof(path), "%s/%s.s16", argv[0], j->input);
   f = fopen(path, "rb"); if (!f) die(path);
   fseek(f, 0, SEEK_END); bytes = ftell(f); rewind(f);
   size = (size_t)(j->fs / 50 * j->ch) * 2;
   frames = (int)((size_t)bytes / size); if (frames > MAX_FRAMES) frames = MAX_FRAMES;
   pcm = malloc((size_t)frames * size);
   if (fread(pcm, size, (size_t)frames, f) != (size_t)frames) die(path);
   fclose(f);
   n_libs = argc - 2;
   for (k = 0; k < n_libs; k++) load(&libs[k], argv[k + 2]);
   counter_open();
   for (i = 0; i < frames; i++) { seed = seed * 1103515245u + 12345u; missing[i] = i > 5 && (int)((seed >> 16) % 100) < j->loss; }
   checking = 1;
   run_encoder(&libs[0], j, frames, 1);
   n = paced ? (paced < frames ? paced : frames) : frames;
   for (k = 0; k < n_libs; k++) if (j->decode) run_decoder(&libs[k], j, frames); else run_encoder(&libs[k], j, frames, 0);
   checking = 0;
   for (r = 0; r < rounds; r++) for (i = 0; i < n_libs; i++) {
      k = (r & 1) ? (n_libs - 1 - i + r / 2) % n_libs : (i + r / 2) % n_libs;
      t_ns = 0; t_cycles = 0; t_wait = now(CLOCK_MONOTONIC);
      if (j->decode) run_decoder(&libs[k], j, n); else run_encoder(&libs[k], j, n, 0);
      libs[k].ns[r] = t_ns / n; libs[k].cycles[r] = (double)t_cycles / n;
   }
   if (csv && (f = fopen(csv, "a")) != NULL) {
      for (k = 0; k < n_libs; k++) for (r = 0; r < rounds; r++)
         fprintf(f, "%s,%s,%s,%d,%.1f,%.1f\n", paced ? "paced" : "back-to-back", j->name, libs[k].name, r, libs[k].ns[r], libs[k].cycles[r]);
      fclose(f);
   }
   for (k = 0; k < n_libs; k++) {
      double t[MAX_ROUNDS], c[MAX_ROUNDS];
      for (r = 0; r < rounds; r++) { t[r] = libs[0].ns[r] / libs[k].ns[r]; c[r] = counter >= 0 ? libs[0].cycles[r] / libs[k].cycles[r] : 0; }
      printf("%s\t%s\t%s\t%d\t%.0f\t%.0f\t%.4f\t%.4f\t%.4f\t%.4f\t", paced ? "paced" : "back-to-back", j->name, libs[k].name, rounds,
         quantile(libs[k].ns, rounds, .5), quantile(libs[k].cycles, rounds, .5), quantile(t, rounds, .5), quantile(t, rounds, .1), quantile(t, rounds, .9), quantile(c, rounds, .5));
      for (i = r = 0; i < n_libs; i++) if (i != k && libs[i].hash == libs[k].hash) printf("%s%s", r++ ? "," : "", libs[i].name);
      printf("%s\t%s\n", r ? "" : "-", libs[k].version());
   }
   return 0;
}
