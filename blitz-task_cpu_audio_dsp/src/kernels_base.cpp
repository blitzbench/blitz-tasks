// Built at the scalar baseline. The compiler still vectorizes with what the baseline guarantees: SSE2 on x86-64, NEON
// on AArch64. See BlitzKernelTiers.cmake.
#define AUDIO_DSP_TIER base
#include "engine_impl.inl"
