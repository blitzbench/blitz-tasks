#pragma once

#include <string>

#include "engine.hpp"

namespace cpu_audio_dsp {

/**
 * @brief Decodes the bundled instrument samples from @p dir (WAV and Ogg Vorbis), converts them to stereo at
 *        kSampleRate and generates the reverb impulse response.
 *
 * @param dir directory holding the bundled samples
 * @param out loaded set
 * @param error set when false is returned
 * @return true on success
 */
bool load_samples(const std::string& dir, SampleSet& out, std::string& error);

}  // namespace cpu_audio_dsp
