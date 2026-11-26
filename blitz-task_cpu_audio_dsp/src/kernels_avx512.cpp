// Built with -mavx512f. See BlitzKernelTiers.cmake.
#include <platform.h>

#if BLITZBENCH_ARCH_X86
#define AUDIO_DSP_TIER avx512
#include "engine_impl.inl"
#endif
