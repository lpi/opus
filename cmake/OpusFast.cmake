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

# The fast kernels of this fork: see README.fast.md and celt/fast_target.h.

# Sets OPUS_FAST_TARGET to arm64, x86_64 or, if the kernels do not cover the
# target, the compiler or the options, to nothing.
macro(opus_fast_detect)
  set(OPUS_FAST_HELP_STR "build the fast kernels of this fork where they cover the target.")
  option(OPUS_FAST ${OPUS_FAST_HELP_STR} ON)
  set(OPUS_FAST_TARGET "")
  set(OPUS_FAST_AVX2_FLAGS
      -mavx2 -mbmi -mbmi2 -mlzcnt -mpopcnt -ffp-contract=off -fno-trapping-math
      -fno-math-errno -falign-functions=64 -falign-loops=32)
  set(OPUS_FAST_AVX512_FLAGS
      -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512ifma -mavx512vnni
      -mprefer-vector-width=256 -mtune=sapphirerapids)
  if(OPUS_FAST AND OPUS_ENABLE_FLOAT_API AND NOT MSVC
     AND NOT (OPUS_DISABLE_INTRINSICS OR OPUS_FIXED_POINT OR OPUS_PFA
              OR OPUS_FUZZING OR OPUS_CHECK_ASM OR OPUS_DNN_FLOAT_DEBUG
              OR OPUS_FAST_MATH))
    include(CheckCSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES ${PROJECT_SOURCE_DIR}/celt)
    set(CMAKE_REQUIRED_FLAGS "")
    set(opus_fast_main "\n#include \"fast_target.h\"\nint main(void) { return 0; }")
    check_c_source_compiles("#define OPUS_FAST_WANT_ARM64${opus_fast_main}" OPUS_FAST_COVERS_ARM64)
    if(OPUS_FAST_COVERS_ARM64)
      set(OPUS_FAST_TARGET arm64)
    else()
      check_c_source_compiles("#define OPUS_FAST_WANT_X86${opus_fast_main}" OPUS_FAST_COVERS_X86_64)
      if(OPUS_FAST_COVERS_X86_64)
        string(REPLACE ";" " " CMAKE_REQUIRED_FLAGS "${OPUS_FAST_AVX2_FLAGS};${OPUS_FAST_AVX512_FLAGS}")
        check_c_source_compiles("#define OPUS_FAST_WANT_X86\n#define OPUS_FAST_WANT_AVX512${opus_fast_main}"
                                OPUS_FAST_COVERS_AVX512)
        if(OPUS_FAST_COVERS_AVX512)
          set(OPUS_FAST_TARGET x86_64)
        endif()
      endif()
    endif()
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_FLAGS)
  endif()
  add_feature_info(OPUS_FAST OPUS_FAST_TARGET ${OPUS_FAST_HELP_STR})
  if(OPUS_FAST_TARGET)
    message(STATUS "Fast kernels: ${OPUS_FAST_TARGET}")
    # They take the place of upstream's intrinsics and run-time detection.
    set(OPUS_DISABLE_INTRINSICS ON)
  endif()
endmacro()

# Adds the kernels to the target opus, after everything else is set on it.
function(opus_fast_add_kernels)
  if(NOT OPUS_FAST_TARGET)
    return()
  endif()
  target_compile_definitions(opus PRIVATE OPUS_FAST)

  if(OPUS_FAST_TARGET STREQUAL "arm64")
    get_opus_sources(FAST_CELT_SOURCES_ARM64 fast_sources.mk fast_celt)
    get_opus_sources(FAST_SILK_SOURCES_ARM64 fast_sources.mk fast_silk)
    get_opus_sources(FAST_DNN_SOURCES_ARM64_DOTPROD fast_sources.mk fast_dotprod)
    add_sources_group(opus celt ${fast_celt})
    add_sources_group(opus silk ${fast_silk})
    target_include_directories(opus PRIVATE silk/fixed)
    if(OPUS_DNN)
      add_sources_group(opus lpcnet ${fast_dotprod})
      set_source_files_properties(${fast_dotprod} PROPERTIES COMPILE_OPTIONS -march=armv8.2-a+dotprod)
    endif()
    target_compile_definitions(opus PRIVATE
      OPUS_ARM_NEON_EXACT OPUS_ARM_DOTPROD_DISPATCH
      OPUS_ARM_MAY_HAVE_NEON OPUS_ARM_MAY_HAVE_NEON_INTR
      OPUS_ARM_PRESUME_NEON OPUS_ARM_PRESUME_NEON_INTR
      OPUS_ARM_PRESUME_AARCH64_NEON_INTR)
    # GCC fuses products and sums where its optimiser finds them, so on arm64
    # the last bits of upstream's C depend on the options. The kernels have those
    # of -O3 without link-time optimisation, and the C around them must too.
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
      target_compile_options(opus PRIVATE -O3 -fno-lto)
    endif()
    return()
  endif()

  # x86-64: the codec again for AVX2 and for AVX-512, and thunks that pick one
  # of the three (celt/x86/opus_x86_dispatch.c). Tables and weights are shared.
  get_opus_sources(FAST_SOURCES_X86_DISPATCH fast_sources.mk fast_dispatch)
  get_opus_sources(FAST_SOURCES_X86_SHARED fast_sources.mk fast_shared)
  get_target_property(fast_copy opus SOURCES)
  list(FILTER fast_copy INCLUDE REGEX "\\.c$")
  list(REMOVE_ITEM fast_copy ${fast_shared})
  set(fast_names "SHELL:-include \"${PROJECT_SOURCE_DIR}/celt/x86/opus_x86_names.h\"")
  foreach(level avx2 avx512)
    add_library(opus_${level} OBJECT ${fast_copy})
    target_include_directories(opus_${level} PRIVATE $<TARGET_PROPERTY:opus,INCLUDE_DIRECTORIES>)
    target_compile_definitions(opus_${level} PRIVATE
      $<FILTER:$<TARGET_PROPERTY:opus,COMPILE_DEFINITIONS>,EXCLUDE,^OPUS_X86_BASE$> OPUS_X86_COPY_AVX2)
    get_target_property(fast_options opus COMPILE_OPTIONS)
    if(fast_options)
      target_compile_options(opus_${level} PRIVATE ${fast_options})
    endif()
    target_compile_options(opus_${level} PRIVATE ${OPUS_FAST_AVX2_FLAGS} ${fast_names})
    set_target_properties(opus_${level} PROPERTIES
      C_VISIBILITY_PRESET hidden
      POSITION_INDEPENDENT_CODE $<TARGET_PROPERTY:opus,POSITION_INDEPENDENT_CODE>)
    if(BUILD_SHARED_LIBS)
      set_target_properties(opus_${level} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    target_sources(opus PRIVATE $<TARGET_OBJECTS:opus_${level}>)
  endforeach()
  target_compile_options(opus_avx512 PRIVATE ${OPUS_FAST_AVX512_FLAGS})
  target_compile_definitions(opus_avx512 PRIVATE OPUS_X86_COPY_AVX512)

  add_sources_group(opus celt ${fast_dispatch})
  # The names in the thunks are in assembly, where the link-time optimiser does not see them.
  set_source_files_properties(${fast_dispatch} PROPERTIES COMPILE_OPTIONS -fno-lto)
  target_compile_definitions(opus PRIVATE OPUS_X86_BASE OPUS_EXPORT=)
  target_compile_options(opus PRIVATE ${fast_names})
  include(CheckCCompilerFlag)
  check_c_compiler_flag(-malign-data=cacheline OPUS_FAST_ALIGN_DATA)
  if(OPUS_FAST_ALIGN_DATA)
    target_compile_options(opus PRIVATE -malign-data=cacheline)
  endif()
endfunction()
