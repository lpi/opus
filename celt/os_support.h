/* Copyright (C) 2007 Jean-Marc Valin

   File: os_support.h
   This is the (tiny) OS abstraction layer. Aside from math.h, this is the
   only place where system headers are allowed.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are
   met:

   1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
   IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
   OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
   DISCLAIMED. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT,
   INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
   (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
   SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
   HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
   STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
   ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
   POSSIBILITY OF SUCH DAMAGE.
*/

#ifndef OS_SUPPORT_H
#define OS_SUPPORT_H

#ifdef CUSTOM_SUPPORT
#  include "custom_support.h"
#endif

#include "opus_types.h"
#include "opus_defines.h"

#include <string.h>
#include <stdlib.h>

/** Opus wrapper for malloc(). To do your own dynamic allocation replace this function, opus_realloc, and opus_free */
#ifndef OVERRIDE_OPUS_ALLOC
static OPUS_INLINE void *opus_alloc (size_t size)
{
   return malloc(size);
}
#endif

#ifndef OVERRIDE_OPUS_REALLOC
static OPUS_INLINE void *opus_realloc (void *ptr, size_t size)
{
   return realloc(ptr, size);
}
#endif

/** Used only for non-threadsafe pseudostack.
    If desired, this can always return the same area of memory rather than allocating a new one every time. */
#ifndef OVERRIDE_OPUS_ALLOC_SCRATCH
static OPUS_INLINE void *opus_alloc_scratch (size_t size)
{
   /* Scratch space doesn't need to be cleared */
   return opus_alloc(size);
}
#endif

/** Opus wrapper for free(). To do your own dynamic allocation replace this function, opus_realloc, and opus_free */
#ifndef OVERRIDE_OPUS_FREE
static OPUS_INLINE void opus_free (void *ptr)
{
   free(ptr);
}
#endif

#ifdef OPUS_FAST
/* musl's memcpy() uses a string instruction, which takes long to start. What gcc expands itself stays with it. */
#endif
#if defined(OPUS_X86_COPY_AVX2) && !defined(OVERRIDE_OPUS_COPY)
#include <immintrin.h>
static OPUS_INLINE void opus_copy_avx2(void *dst, const void *src, size_t n)
{
   unsigned char *d = (unsigned char *)dst;
   const unsigned char *s = (const unsigned char *)src;
   if (n < 32 || (__builtin_constant_p(n) && n <= 128)) {
      memcpy(d, s, n);
   } else {
      const __m256i t = _mm256_loadu_si256((const __m256i *)(const void *)(s + n - 32));
      size_t i;
      for (i = 0; i + 32 < n; i += 32) {
         __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(s + i));
         __asm__("" : "+x"(v));   /* or gcc sees what the loop does and makes a call of memcpy() from it */
         _mm256_storeu_si256((__m256i *)(void *)(d + i), v);
      }
      _mm256_storeu_si256((__m256i *)(void *)(d + n - 32), t);
   }
}
#define OVERRIDE_OPUS_COPY
#define OPUS_COPY(dst, src, n) (opus_copy_avx2((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#endif

/** Copy n elements from src to dst. The 0* term provides compile-time type checking  */
#ifndef OVERRIDE_OPUS_COPY
#define OPUS_COPY(dst, src, n) (memcpy((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#endif

/** Copy n elements from src to dst, allowing overlapping regions. The 0* term
    provides compile-time type checking */
#if defined(OPUS_ARM_NEON_EXACT) && !defined(OVERRIDE_OPUS_MOVE)
/* musl's memmove goes 8 bytes at a time when the regions overlap,
   which is every use in here */
#include <arm_neon.h>
static OPUS_INLINE void opus_move_neon(void *dst, const void *src, size_t n)
{
   unsigned char *d = (unsigned char *)dst;
   const unsigned char *s = (const unsigned char *)src;
   if (n < 64) {
      memmove(d, s, n);
   } else if (d <= s) {
      /* upwards; the last 64 bytes are read before anything is written */
      const uint8x16x4_t tail = vld1q_u8_x4(s + n - 64);
      size_t i;
      for (i = 0; i + 64 < n; i += 64) vst1q_u8_x4(d + i, vld1q_u8_x4(s + i));
      vst1q_u8_x4(d + n - 64, tail);
   } else {
      const uint8x16x4_t head = vld1q_u8_x4(s);
      size_t i;
      for (i = n; i > 64; i -= 64) vst1q_u8_x4(d + i - 64, vld1q_u8_x4(s + i - 64));
      vst1q_u8_x4(d, head);
   }
}
#define OVERRIDE_OPUS_MOVE
#define OPUS_MOVE(dst, src, n) (opus_move_neon((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#endif
#if defined(OPUS_X86_COPY_AVX2) && !defined(OVERRIDE_OPUS_MOVE)
/* the same for x86_64, where musl's memmove goes backwards with a
   "rep movsq" that takes more than a cycle per 8 bytes */
#include <immintrin.h>
static OPUS_INLINE void opus_move_avx2(void *dst, const void *src, size_t n)
{
   unsigned char *d = (unsigned char *)dst;
   const unsigned char *s = (const unsigned char *)src;
#define OPUS_MOVE_LD(p) _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define OPUS_MOVE_ST(p, v) _mm256_storeu_si256((__m256i *)(void *)(p), v)
   if (n < 64) {
      memmove(d, s, n);
   } else if (d <= s) {
      /* upwards; the last 64 bytes are read before anything is written */
      const __m256i t0 = OPUS_MOVE_LD(s + n - 64), t1 = OPUS_MOVE_LD(s + n - 32);
      size_t i;
      for (i = 0; i + 64 < n; i += 64) {
         const __m256i a = OPUS_MOVE_LD(s + i), b = OPUS_MOVE_LD(s + i + 32);
         OPUS_MOVE_ST(d + i, a);
         OPUS_MOVE_ST(d + i + 32, b);
      }
      OPUS_MOVE_ST(d + n - 64, t0);
      OPUS_MOVE_ST(d + n - 32, t1);
   } else {
      const __m256i h0 = OPUS_MOVE_LD(s), h1 = OPUS_MOVE_LD(s + 32);
      size_t i;
      for (i = n; i > 64; i -= 64) {
         const __m256i a = OPUS_MOVE_LD(s + i - 64), b = OPUS_MOVE_LD(s + i - 32);
         OPUS_MOVE_ST(d + i - 64, a);
         OPUS_MOVE_ST(d + i - 32, b);
      }
      OPUS_MOVE_ST(d, h0);
      OPUS_MOVE_ST(d + 32, h1);
   }
#undef OPUS_MOVE_LD
#undef OPUS_MOVE_ST
}
#define OVERRIDE_OPUS_MOVE
#define OPUS_MOVE(dst, src, n) (opus_move_avx2((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#endif
#ifndef OVERRIDE_OPUS_MOVE
#define OPUS_MOVE(dst, src, n) (memmove((dst), (src), (n)*sizeof(*(dst)) + 0*((dst)-(src)) ))
#endif

/** Set n elements of dst to zero */
#if defined(OPUS_X86_COPY_AVX2) && !defined(OVERRIDE_OPUS_CLEAR)
/* musl's memset() is a string instruction as well */
static OPUS_INLINE void opus_set_avx2(void *dst, int c, size_t n)
{
   unsigned char *d = (unsigned char *)dst;
   if (n < 32 || (__builtin_constant_p(n) && n <= 128)) {
      memset(d, c, n);
   } else {
      __m256i v = _mm256_set1_epi8((char)c);
      size_t i;
      __asm__("" : "+x"(v));   /* or gcc sees a memset() in the loop, and calls it */
      for (i = 0; i + 32 < n; i += 32) _mm256_storeu_si256((__m256i *)(void *)(d + i), v);
      _mm256_storeu_si256((__m256i *)(void *)(d + n - 32), v);
   }
}
#define OVERRIDE_OPUS_CLEAR
#define OPUS_CLEAR(dst, n) (opus_set_avx2((dst), 0, (n)*sizeof(*(dst))))
#endif
#ifndef OVERRIDE_OPUS_CLEAR
#define OPUS_CLEAR(dst, n) (memset((dst), 0, (n)*sizeof(*(dst))))
#endif

/*#ifdef __GNUC__
#pragma GCC poison printf sprintf
#pragma GCC poison malloc free realloc calloc
#endif*/

#endif /* OS_SUPPORT_H */
