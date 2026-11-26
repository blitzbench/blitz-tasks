#include "samples.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

// stb_vorbis decodes the Ogg Vorbis samples; its integer API is all this task needs.
#define STB_VORBIS_NO_PUSHDATA_API
#include <stb_vorbis.c>

namespace cpu_audio_dsp {

namespace {

const char* const kSampleFiles[] = {"drum_loop.wav", "percussion_loop.wav", "bass.wav", "keys.wav", "guitar.wav"};

constexpr double kImpulseSeconds = 1.6;

struct Decoded {
  int rate = 0;
  std::vector<float> left, right;
};

std::uint32_t le32(const unsigned char* p) {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}
std::uint16_t le16(const unsigned char* p) { return std::uint16_t(p[0] | (p[1] << 8)); }

// PCM 16/24/32 bit integer and 32 bit float, plain or WAVE_FORMAT_EXTENSIBLE. Channels beyond two are dropped.
bool decode_wav(const std::string& path, Decoded& out, std::string& error) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    error = "cannot open " + path;
    return false;
  }
  const std::vector<unsigned char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (data.size() < 12 || std::memcmp(data.data(), "RIFF", 4) != 0 || std::memcmp(data.data() + 8, "WAVE", 4) != 0) {
    error = path + " is not a RIFF/WAVE file";
    return false;
  }
  int format = 0, channels = 0, bits = 0;
  const unsigned char* pcm = nullptr;
  std::size_t pcm_bytes = 0;
  for (std::size_t pos = 12; pos + 8 <= data.size();) {
    const unsigned char* chunk = data.data() + pos;
    const std::size_t size = le32(chunk + 4);
    const std::size_t avail = std::min(size, data.size() - pos - 8);
    if (std::memcmp(chunk, "fmt ", 4) == 0 && avail >= 16) {
      format = le16(chunk + 8);
      channels = le16(chunk + 10);
      out.rate = static_cast<int>(le32(chunk + 12));
      bits = le16(chunk + 22);
      if (format == 0xfffe && avail >= 40) format = le16(chunk + 32);
    } else if (std::memcmp(chunk, "data", 4) == 0) {
      pcm = chunk + 8;
      pcm_bytes = avail;
    }
    pos += 8 + size + (size & 1);
  }
  const bool supported = (format == 1 && (bits == 16 || bits == 24 || bits == 32)) || (format == 3 && bits == 32);
  if (!pcm || channels < 1 || out.rate <= 0 || !supported) {
    error = path + ": unsupported WAV format";
    return false;
  }
  const std::size_t stride = std::size_t(channels) * (bits / 8);
  const std::size_t frames = pcm_bytes / stride;
  out.left.resize(frames);
  out.right.resize(frames);
  auto read = [&](const unsigned char* p) -> float {
    switch (bits) {
      case 16:
        return float(std::int16_t(le16(p))) / 32768.0f;
      case 24:
        return float(std::int32_t(le32(p - 1) & 0xffffff00u) >> 8) / 8388608.0f;
      default:
        if (format == 3) {
          float f;
          const std::uint32_t u = le32(p);
          std::memcpy(&f, &u, sizeof(f));
          return f;
        }
        return float(double(std::int32_t(le32(p))) / 2147483648.0);
    }
  };
  for (std::size_t i = 0; i < frames; ++i) {
    const unsigned char* frame = pcm + i * stride;
    out.left[i] = read(frame);
    out.right[i] = channels > 1 ? read(frame + bits / 8) : out.left[i];
  }
  return true;
}

bool decode_ogg(const std::string& path, Decoded& out, std::string& error) {
  int channels = 0, rate = 0;
  short* pcm = nullptr;
  const int frames = stb_vorbis_decode_filename(path.c_str(), &channels, &rate, &pcm);
  if (frames <= 0 || !pcm) {
    error = "cannot decode " + path;
    return false;
  }
  out.rate = rate;
  out.left.resize(std::size_t(frames));
  out.right.resize(std::size_t(frames));
  for (int i = 0; i < frames; ++i) {
    out.left[std::size_t(i)] = float(pcm[std::size_t(i) * channels]) / 32768.0f;
    out.right[std::size_t(i)] = channels > 1 ? float(pcm[std::size_t(i) * channels + 1]) / 32768.0f : out.left[i];
  }
  std::free(pcm);
  return true;
}

// Cubic resampling to kSampleRate and peak normalization to -6 dBFS, so every sample enters the mixer alike.
void conform(const Decoded& in, Sample& out) {
  const double step = double(in.rate) / double(kSampleRate);
  const auto frames = static_cast<std::size_t>(double(in.left.size()) / step);
  out.left.resize(frames);
  out.right.resize(frames);
  const auto last = static_cast<std::int64_t>(in.left.size()) - 1;
  auto at = [last](const std::vector<float>& v, std::int64_t i) {
    return v[std::size_t(std::clamp<std::int64_t>(i, 0, last))];
  };
  float peak = 1e-6f;
  for (std::size_t i = 0; i < frames; ++i) {
    const double pos = double(i) * step;
    const auto i1 = static_cast<std::int64_t>(pos);
    const float t = float(pos - double(i1));
    for (int c = 0; c < 2; ++c) {
      const std::vector<float>& v = c == 0 ? in.left : in.right;
      const float y0 = at(v, i1 - 1), y1 = at(v, i1), y2 = at(v, i1 + 1), y3 = at(v, i1 + 2);
      const float c1 = 0.5f * (y2 - y0);
      const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
      const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
      const float y = ((c3 * t + c2) * t + c1) * t + y1;
      (c == 0 ? out.left : out.right)[i] = y;
      peak = std::max(peak, std::fabs(y));
    }
  }
  const float gain = 0.5f / peak;
  for (std::size_t i = 0; i < frames; ++i) {
    out.left[i] *= gain;
    out.right[i] *= gain;
  }
}

// Hall impulse response: pre-delay, a handful of early reflections and a decorrelated noise tail that decays faster
// at high than at low frequencies.
void generate_impulse_response(Sample& ir) {
  const auto frames = static_cast<std::size_t>(kImpulseSeconds * kSampleRate);
  ir.name = "generated hall";
  ir.left.assign(frames, 0.0f);
  ir.right.assign(frames, 0.0f);
  const double rt60[3] = {1.6, 1.3, 0.6};  // low, mid, high band
  const double split_lo = 1.0 - std::exp(-2.0 * 3.141592653589793 * 500.0 / kSampleRate);
  const double split_hi = 1.0 - std::exp(-2.0 * 3.141592653589793 * 4000.0 / kSampleRate);
  const auto predelay = static_cast<std::size_t>(0.012 * kSampleRate);

  for (int c = 0; c < 2; ++c) {
    std::vector<float>& out = c == 0 ? ir.left : ir.right;
    std::uint64_t state = 0x68616c6c00ull + std::uint64_t(c);
    auto noise = [&state] {
      std::uint64_t x = (state += 0x9e3779b97f4a7c15ull);
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
      x ^= x >> 31;
      return double(x >> 11) * (2.0 / 9007199254740992.0) - 1.0;
    };
    for (int r = 0; r < 8; ++r) {
      const auto at = predelay + static_cast<std::size_t>((0.004 + 0.006 * r + 0.003 * noise()) * kSampleRate);
      out[at] += float(0.5 * std::pow(0.8, r) * (noise() < 0 ? -1.0 : 1.0));
    }
    double lp_lo = 0, lp_hi = 0;
    for (std::size_t i = predelay; i < frames; ++i) {
      const double t = double(i - predelay) / kSampleRate;
      const double n = noise();
      lp_lo += split_lo * (n - lp_lo);
      lp_hi += split_hi * (n - lp_hi);
      const double bands[3] = {lp_lo, lp_hi - lp_lo, n - lp_hi};
      double v = 0;
      for (int b = 0; b < 3; ++b) v += bands[b] * std::pow(10.0, -3.0 * t / rt60[b]);
      const double fade_in = std::min(1.0, t / 0.03);
      out[i] += float(0.3 * fade_in * v);
    }
  }
  double energy = 0;
  for (std::size_t i = 0; i < frames; ++i)
    energy += double(ir.left[i]) * ir.left[i] + double(ir.right[i]) * ir.right[i];
  const auto norm = float(1.0 / std::sqrt(0.5 * energy));
  for (std::size_t i = 0; i < frames; ++i) {
    ir.left[i] *= norm;
    ir.right[i] *= norm;
  }
}

}  // namespace

bool load_samples(const std::string& dir, SampleSet& out, std::string& error) {
  out = {};
  for (const char* file : kSampleFiles) {
    const std::string path = dir + "/" + file;
    char magic[4] = {};
    std::ifstream(path, std::ios::binary).read(magic, sizeof(magic));
    Decoded decoded;
    const bool ok =
        std::memcmp(magic, "OggS", 4) == 0 ? decode_ogg(path, decoded, error) : decode_wav(path, decoded, error);
    if (!ok) return false;
    if (decoded.left.size() < 4) {
      error = path + " holds no audio";
      return false;
    }
    Sample sample;
    sample.name = file;
    conform(decoded, sample);
    out.samples.push_back(std::move(sample));
  }
  generate_impulse_response(out.impulse_response);
  return true;
}

}  // namespace cpu_audio_dsp
