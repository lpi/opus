# Copyright (c) 2026 Li Pi
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# - Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
#
# - Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
#
# - Neither the name of Internet Society, IETF or IETF Trust, nor the
# names of specific contributors, may be used to endorse or promote
# products derived from this software without specific prior written
# permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# The x86-64 build of the fast kernels: the codec again for AVX2 and for
# AVX-512 (see celt/x86/opus_x86_dispatch.c).  Needs GNU make.
FAST_X86_BASE_FLAGS = -DOPUS_X86_BASE -DOPUS_EXPORT= -include $(top_srcdir)/celt/x86/opus_x86_names.h
FAST_X86_COPY_SOURCES = $(filter-out $(FAST_SOURCES_X86_SHARED),$(libopus_la_SOURCES))
FAST_X86_AVX2_OBJ = $(FAST_X86_COPY_SOURCES:.c=.avx2.lo)
FAST_X86_AVX512_OBJ = $(FAST_X86_COPY_SOURCES:.c=.avx512.lo)

FAST_X86_USERS = libopus.la tests/test_opus_extensions$(EXEEXT) tests/test_opus_projection$(EXEEXT)

$(FAST_X86_USERS): celt/x86/opus_x86_dispatch.lo $(FAST_X86_AVX2_OBJ) $(FAST_X86_AVX512_OBJ)
$(libopus_la_OBJECTS): FAST_LIB_FLAGS = $(FAST_X86_BASE_FLAGS) $(FAST_X86_DATA_CFLAGS)
$(FAST_X86_AVX2_OBJ) $(FAST_X86_AVX512_OBJ): $(noinst_HEADERS) $(BUILT_SOURCES) config.h

celt/x86/opus_x86_dispatch.lo: celt/x86/opus_x86_dispatch.c celt/x86/opus_x86_names.h config.h
	@$(MKDIR_P) $(@D)
	$(LTCOMPILE) -fno-lto -c -o $@ $<

%.avx2.lo: %.c
	@$(MKDIR_P) $(@D)
	$(LTCOMPILE) $(FAST_X86_AVX2_CFLAGS) -DOPUS_X86_COPY_AVX2 -DOPUS_EXPORT= -include $(top_srcdir)/celt/x86/opus_x86_names.h -c -o $@ $<

%.avx512.lo: %.c
	@$(MKDIR_P) $(@D)
	$(LTCOMPILE) $(FAST_X86_AVX2_CFLAGS) $(FAST_X86_AVX512_CFLAGS) -DOPUS_X86_COPY_AVX2 -DOPUS_X86_COPY_AVX512 -DOPUS_EXPORT= -include $(top_srcdir)/celt/x86/opus_x86_names.h -c -o $@ $<
