// Built with -mavx2 -mfma. See BlitzKernelTiers.cmake.
#include <platform.h>

#if BLITZBENCH_ARCH_X86
#define AUDIO_DSP_TIER avx2_fma
#include "engine_impl.inl"
#endif
