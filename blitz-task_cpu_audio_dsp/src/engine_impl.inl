// Session implementation, included once by every tier TU after it defined AUDIO_DSP_TIER.
//
// PocketFFT and everything below land in tier specific namespaces, so the instantiations built with different ISA
// flags never share a symbol name. std templates are still merged across TUs, which is why the tier objects are
// linked in ascending ISA order (see CMakeLists.txt).
//
// The inner loops run over the frames of a block or the bins of a spectrum and are written for the compiler to
// vectorize at the tier's width; recursive filters stay sample by sample, as they are in every audio engine.

#ifndef AUDIO_DSP_TIER
#error "define AUDIO_DSP_TIER before including engine_impl.inl"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "engine.hpp"

#define AUDIO_DSP_CAT_(a, b) a##b
#define AUDIO_DSP_CAT(a, b) AUDIO_DSP_CAT_(a, b)

#define POCKETFFT_NAMESPACE AUDIO_DSP_CAT(blitz_audio_pocketfft_, AUDIO_DSP_TIER)
// MSVC has no GCC vector extensions, PocketFFT then runs its scalar code path.
#if defined(_MSC_VER) && !defined(__clang__)
#define POCKETFFT_NO_VECTORS
#endif
#include <pocketfft_hdronly.h>

namespace cpu_audio_dsp {
namespace AUDIO_DSP_TIER {

namespace {

constexpr int N = kBlockFrames;
constexpr float kPi = 3.14159265358979f;

// Deterministic parameters: the same session sounds the same on every machine.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed) {}
  float uniform(float lo, float hi) {
    std::uint64_t x = (state_ += 0x9e3779b97f4a7c15ull);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x ^= x >> 31;
    return lo + (hi - lo) * float(x >> 40) * (1.0f / 16777216.0f);
  }

 private:
  std::uint64_t state_;
};

float db_to_gain(float db) { return std::pow(10.0f, db * 0.05f); }

/// Stereo biquad (RBJ cookbook), transposed direct form II.
struct Biquad {
  enum class Type { HighPass, LowShelf, Peak, HighShelf };

  float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
  float l1 = 0, l2 = 0, r1 = 0, r2 = 0;

  static Biquad make(Type type, float freq, float q, float gain_db) {
    const float w = 2.0f * kPi * freq / float(kSampleRate);
    const float cw = std::cos(w), sw = std::sin(w);
    const float alpha = sw / (2.0f * q);
    const float a = std::pow(10.0f, gain_db / 40.0f);
    float b0, b1, b2, a0, a1, a2;
    switch (type) {
      case Type::HighPass:
        b0 = (1 + cw) / 2, b1 = -(1 + cw), b2 = (1 + cw) / 2;
        a0 = 1 + alpha, a1 = -2 * cw, a2 = 1 - alpha;
        break;
      case Type::Peak:
        b0 = 1 + alpha * a, b1 = -2 * cw, b2 = 1 - alpha * a;
        a0 = 1 + alpha / a, a1 = -2 * cw, a2 = 1 - alpha / a;
        break;
      case Type::LowShelf: {
        const float s = 2 * std::sqrt(a) * alpha;
        b0 = a * ((a + 1) - (a - 1) * cw + s), b1 = 2 * a * ((a - 1) - (a + 1) * cw),
        b2 = a * ((a + 1) - (a - 1) * cw - s);
        a0 = (a + 1) + (a - 1) * cw + s, a1 = -2 * ((a - 1) + (a + 1) * cw), a2 = (a + 1) + (a - 1) * cw - s;
        break;
      }
      default: {
        const float s = 2 * std::sqrt(a) * alpha;
        b0 = a * ((a + 1) + (a - 1) * cw + s), b1 = -2 * a * ((a - 1) + (a + 1) * cw),
        b2 = a * ((a + 1) + (a - 1) * cw - s);
        a0 = (a + 1) - (a - 1) * cw + s, a1 = 2 * ((a - 1) - (a + 1) * cw), a2 = (a + 1) - (a - 1) * cw - s;
        break;
      }
    }
    Biquad bq;
    bq.b0 = b0 / a0, bq.b1 = b1 / a0, bq.b2 = b2 / a0, bq.a1 = a1 / a0, bq.a2 = a2 / a0;
    return bq;
  }

  void process(float* l, float* r) {
    for (int i = 0; i < N; ++i) {
      const float x = l[i];
      const float y = b0 * x + l1;
      l1 = b1 * x - a1 * y + l2;
      l2 = b2 * x - a2 * y;
      l[i] = y;
    }
    for (int i = 0; i < N; ++i) {
      const float x = r[i];
      const float y = b0 * x + r1;
      r1 = b1 * x - a1 * y + r2;
      r2 = b2 * x - a2 * y;
      r[i] = y;
    }
  }
};

/// Stereo linked feed forward compressor with soft knee and makeup gain.
struct Compressor {
  float threshold_db = -18, ratio = 4, knee_db = 6, makeup = 1;
  float attack = 0, release = 0, env = 0;
  float detector[N];
  float gain[N];

  Compressor() = default;
  Compressor(float threshold, float ratio_, float attack_ms, float release_ms)
      : threshold_db(threshold), ratio(ratio_), makeup(db_to_gain(-0.5f * threshold * (1.0f - 1.0f / ratio_))) {
    attack = std::exp(-1.0f / (attack_ms * 0.001f * float(kSampleRate)));
    release = std::exp(-1.0f / (release_ms * 0.001f * float(kSampleRate)));
  }

  void process(float* l, float* r) {
    for (int i = 0; i < N; ++i) {
      const float x = std::max(std::fabs(l[i]), std::fabs(r[i]));
      const float c = x > env ? attack : release;
      env = c * env + (1.0f - c) * x;
      detector[i] = env;
    }
    const float slope = 1.0f / ratio - 1.0f;
    for (int i = 0; i < N; ++i) {
      const float level = 20.0f * std::log10(detector[i] + 1e-9f);
      const float over = level - threshold_db;
      float g_db;
      if (2.0f * over < -knee_db) {
        g_db = 0.0f;
      } else if (2.0f * over > knee_db) {
        g_db = slope * over;
      } else {
        const float k = over + 0.5f * knee_db;
        g_db = slope * k * k / (2.0f * knee_db);
      }
      gain[i] = makeup * std::pow(10.0f, 0.05f * g_db);
    }
    for (int i = 0; i < N; ++i) {
      l[i] *= gain[i];
      r[i] *= gain[i];
    }
  }
};

/// Drive into a soft clipper at twice the sample rate, so the harmonics it creates do not alias.
struct Saturator {
  static constexpr int kTaps = 32;  // lowpass of the 2x stream, split into two 16 tap phases for upsampling
  static constexpr int kPhase = kTaps / 2;

  float drive = 1, out_gain = 1;
  // Coefficients reversed for a forward dot product, the up phases already scaled by the factor 2.
  float down_h[kTaps];
  float up_h[2][kPhase];
  // [history | block] per channel: input at 1x, clipped signal at 2x.
  float in_l[kPhase - 1 + N] = {}, in_r[kPhase - 1 + N] = {};
  float os_l[kTaps - 1 + 2 * N] = {}, os_r[kTaps - 1 + 2 * N] = {};

  explicit Saturator(float drive_db = 0)
      : drive(db_to_gain(drive_db)), out_gain(1.0f / std::sqrt(db_to_gain(drive_db))) {
    // Windowed sinc (Blackman) with its cutoff just below the original Nyquist frequency.
    float h[kTaps];
    float sum = 0;
    const float fc = 0.22f;
    for (int i = 0; i < kTaps; ++i) {
      const float t = float(i) - 0.5f * float(kTaps - 1);
      const float sinc = std::fabs(t) < 1e-6f ? 2 * fc : std::sin(2 * kPi * fc * t) / (kPi * t);
      const float wnd = 0.42f - 0.5f * std::cos(2 * kPi * float(i) / float(kTaps - 1)) +
                        0.08f * std::cos(4 * kPi * float(i) / float(kTaps - 1));
      h[i] = sinc * wnd;
      sum += h[i];
    }
    for (int i = 0; i < kTaps; ++i) down_h[i] = h[kTaps - 1 - i] / sum;
    for (int p = 0; p < 2; ++p)
      for (int k = 0; k < kPhase; ++k) up_h[p][k] = 2.0f * h[2 * (kPhase - 1 - k) + p] / sum;
  }

  static float clip(float x) {
    x = std::min(std::max(x, -3.0f), 3.0f);
    return x * (27.0f + x * x) / (27.0f + 9.0f * x * x);
  }

  void channel(float* io, float* in, float* os) {
    std::memcpy(in + kPhase - 1, io, sizeof(float) * N);
    float* up = os + kTaps - 1;
    for (int n = 0; n < N; ++n) {
      const float* x = in + n;
      for (int p = 0; p < 2; ++p) {
        float acc = 0;
        for (int k = 0; k < kPhase; ++k) acc += up_h[p][k] * x[k];
        up[2 * n + p] = clip(drive * acc);
      }
    }
    for (int n = 0; n < N; ++n) {
      const float* u = os + 2 * n + 1;
      float acc = 0;
      for (int k = 0; k < kTaps; ++k) acc += down_h[k] * u[k];
      io[n] = out_gain * acc;
    }
    std::memmove(in, in + N, sizeof(float) * (kPhase - 1));
    std::memmove(os, os + 2 * N, sizeof(float) * (kTaps - 1));
  }

  void process(float* l, float* r) {
    channel(l, in_l, os_l);
    channel(r, in_r, os_r);
  }
};

/// Looping sample playback at a fixed pitch, 4 point Hermite interpolation.
struct Voice {
  const Sample* sample = nullptr;
  double pos = 0, rate = 1;
  float gain_l = 0, gain_r = 0;

  void render(float* l, float* r) {
    const float* sl = sample->left.data();
    const float* sr = sample->right.data();
    const auto len = static_cast<std::int64_t>(sample->left.size());
    for (int i = 0; i < N; ++i) {
      const auto i1 = static_cast<std::int64_t>(pos);
      const float t = float(pos - double(i1));
      const std::int64_t i0 = i1 == 0 ? len - 1 : i1 - 1;
      const std::int64_t i2 = i1 + 1 < len ? i1 + 1 : i1 + 1 - len;
      const std::int64_t i3 = i2 + 1 < len ? i2 + 1 : i2 + 1 - len;
      auto hermite = [t](float y0, float y1, float y2, float y3) {
        const float c1 = 0.5f * (y2 - y0);
        const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        return ((c3 * t + c2) * t + c1) * t + y1;
      };
      l[i] += gain_l * hermite(sl[i0], sl[i1], sl[i2], sl[i3]);
      r[i] += gain_r * hermite(sr[i0], sr[i1], sr[i2], sr[i3]);
      pos += rate;
      if (pos >= double(len)) pos -= double(len);
    }
  }
};

/// Uniformly partitioned convolution (overlap-save), mono send in, stereo return out.
class ConvolutionReverb {
 public:
  ConvolutionReverb(const Sample& ir, float wet) : plan_(kFft), wet_(wet) {
    parts_ = static_cast<int>((ir.left.size() + N - 1) / N);
    for (int c = 0; c < 2; ++c) {
      const std::vector<float>& src = c == 0 ? ir.left : ir.right;
      h_re_[c].assign(static_cast<std::size_t>(parts_) * kBins, 0.0f);
      h_im_[c].assign(static_cast<std::size_t>(parts_) * kBins, 0.0f);
      for (int p = 0; p < parts_; ++p) {
        float buf[kFft] = {};
        for (int i = 0; i < N && std::size_t(p * N + i) < src.size(); ++i) buf[i] = src[std::size_t(p) * N + i];
        plan_.exec(buf, 1.0f, true);
        unpack(buf, &h_re_[c][std::size_t(p) * kBins], &h_im_[c][std::size_t(p) * kBins]);
      }
    }
    fdl_re_.assign(static_cast<std::size_t>(parts_) * kBins, 0.0f);
    fdl_im_.assign(static_cast<std::size_t>(parts_) * kBins, 0.0f);
  }

  void process(const float* in, float* out_l, float* out_r) {
    std::memmove(input_, input_ + N, sizeof(float) * N);
    std::memcpy(input_ + N, in, sizeof(float) * N);
    float buf[kFft];
    std::memcpy(buf, input_, sizeof(buf));
    plan_.exec(buf, 1.0f, true);
    unpack(buf, &fdl_re_[std::size_t(head_) * kBins], &fdl_im_[std::size_t(head_) * kBins]);

    float* outs[2] = {out_l, out_r};
    for (int c = 0; c < 2; ++c) {
      float acc_re[kBins] = {}, acc_im[kBins] = {};
      for (int p = 0; p < parts_; ++p) {
        const int slot = head_ - p < 0 ? head_ - p + parts_ : head_ - p;
        const float* xr = &fdl_re_[std::size_t(slot) * kBins];
        const float* xi = &fdl_im_[std::size_t(slot) * kBins];
        const float* hr = &h_re_[c][std::size_t(p) * kBins];
        const float* hi = &h_im_[c][std::size_t(p) * kBins];
        for (int k = 0; k < kBins; ++k) {
          acc_re[k] += xr[k] * hr[k] - xi[k] * hi[k];
          acc_im[k] += xr[k] * hi[k] + xi[k] * hr[k];
        }
      }
      pack(acc_re, acc_im, buf);
      plan_.exec(buf, 1.0f / float(kFft), false);
      for (int i = 0; i < N; ++i) outs[c][i] += wet_ * buf[N + i];
    }
    head_ = head_ + 1 == parts_ ? 0 : head_ + 1;
  }

  [[nodiscard]] int partitions() const { return parts_; }

 private:
  static constexpr int kFft = 2 * N;
  static constexpr int kBins = N + 1;

  // PocketFFT's real transform uses the FFTPACK layout r0, r1, i1, ..., r(n/2-1), i(n/2-1), r(n/2).
  static void unpack(const float* buf, float* re, float* im) {
    re[0] = buf[0], im[0] = 0;
    for (int k = 1; k < N; ++k) re[k] = buf[2 * k - 1], im[k] = buf[2 * k];
    re[N] = buf[kFft - 1], im[N] = 0;
  }
  static void pack(const float* re, const float* im, float* buf) {
    buf[0] = re[0];
    for (int k = 1; k < N; ++k) buf[2 * k - 1] = re[k], buf[2 * k] = im[k];
    buf[kFft - 1] = re[N];
  }

  POCKETFFT_NAMESPACE::detail::pocketfft_r<float> plan_;
  float wet_;
  int parts_ = 0;
  int head_ = 0;
  float input_[kFft] = {};
  std::vector<float> h_re_[2], h_im_[2];
  std::vector<float> fdl_re_, fdl_im_;
};

/// Stereo ping-pong delay with a darkening lowpass in the feedback path.
class PingPongDelay {
 public:
  PingPongDelay() : left_(kSampleRate * 3 / 8, 0.0f), right_(kSampleRate / 4, 0.0f) {}

  void process(const float* in_l, const float* in_r, float* out_l, float* out_r) {
    for (int i = 0; i < N; ++i) {
      const float dl = left_[pos_l_], dr = right_[pos_r_];
      lp_l_ += 0.3f * (dl - lp_l_);
      lp_r_ += 0.3f * (dr - lp_r_);
      left_[pos_l_] = in_l[i] + kFeedback * lp_r_;
      right_[pos_r_] = in_r[i] + kFeedback * lp_l_;
      out_l[i] += kWet * dl;
      out_r[i] += kWet * dr;
      pos_l_ = pos_l_ + 1 == left_.size() ? 0 : pos_l_ + 1;
      pos_r_ = pos_r_ + 1 == right_.size() ? 0 : pos_r_ + 1;
    }
  }

 private:
  static constexpr float kFeedback = 0.45f;
  static constexpr float kWet = 0.35f;
  std::vector<float> left_, right_;
  std::size_t pos_l_ = 0, pos_r_ = 0;
  float lp_l_ = 0, lp_r_ = 0;
};

/// Lookahead peak limiter: the gain reaches its target before the peak leaves the delay line.
class Limiter {
 public:
  void process(float* l, float* r) {
    for (int i = 0; i < N; ++i) {
      peak_[pos_] = std::max(std::fabs(l[i]), std::fabs(r[i]));
      float peak = 0;
      for (int k = 0; k < kLookahead; ++k) peak = std::max(peak, peak_[k]);
      const float target = peak > kCeiling ? kCeiling / peak : 1.0f;
      gain_ = target < gain_ ? target : gain_ + kRelease * (target - gain_);
      const float dl = delay_l_[pos_], dr = delay_r_[pos_];
      delay_l_[pos_] = l[i];
      delay_r_[pos_] = r[i];
      l[i] = gain_ * dl;
      r[i] = gain_ * dr;
      pos_ = pos_ + 1 == kLookahead ? 0 : pos_ + 1;
    }
  }

 private:
  static constexpr int kLookahead = 64;
  static constexpr float kCeiling = 0.891f;  // -1 dBFS
  static constexpr float kRelease = 0.0005f;
  float peak_[kLookahead] = {};
  float delay_l_[kLookahead] = {}, delay_r_[kLookahead] = {};
  float gain_ = 1;
  int pos_ = 0;
};

struct Track {
  Voice voices[2];
  Biquad eq[4];
  Compressor comp;
  Saturator sat;
  float pan_l = 0, pan_r = 0, reverb_send = 0, delay_send = 0;
  int group = 0;
  float l[N], r[N];
};

struct Group {
  Biquad eq[3];
  Compressor comp;
  float l[N], r[N];
};

class Session final : public Engine {
 public:
  Session(const SessionConfig& config, const SampleSet& set)
      : tracks_(static_cast<std::size_t>(config.tracks)),
        groups_(static_cast<std::size_t>(config.groups)),
        reverb_(set.impulse_response, 0.5f) {
    static const float kSemitones[] = {0, -12, 7, 3, 5, -5, 12, -7};
    const float track_gain = 1.5f / std::sqrt(float(config.tracks));
    for (std::size_t t = 0; t < tracks_.size(); ++t) {
      Track& tr = tracks_[t];
      Rng rng(0x617564696fu + t);
      tr.group = static_cast<int>(t % groups_.size());
      const Sample& sample = set.samples[t % set.samples.size()];
      for (int v = 0; v < 2; ++v) {
        Voice& voice = tr.voices[v];
        voice.sample = &sample;
        const float semis = kSemitones[(t + 3 * v) % 8] + rng.uniform(-0.1f, 0.1f);
        voice.rate = std::pow(2.0, double(semis) / 12.0);
        voice.pos = double(rng.uniform(0.0f, 1.0f)) * double(sample.left.size() - 1);
        const float pan = rng.uniform(0.15f, 0.85f);
        voice.gain_l = 0.5f * std::cos(0.5f * kPi * pan);
        voice.gain_r = 0.5f * std::sin(0.5f * kPi * pan);
      }
      tr.eq[0] = Biquad::make(Biquad::Type::HighPass, rng.uniform(30, 120), 0.707f, 0);
      tr.eq[1] = Biquad::make(Biquad::Type::Peak, rng.uniform(200, 800), 1.0f, rng.uniform(-4, 3));
      tr.eq[2] = Biquad::make(Biquad::Type::Peak, rng.uniform(1500, 5000), 1.4f, rng.uniform(-3, 4));
      tr.eq[3] = Biquad::make(Biquad::Type::HighShelf, 9000, 0.707f, rng.uniform(-2, 3));
      tr.comp = Compressor(rng.uniform(-24, -12), rng.uniform(2, 6), rng.uniform(2, 15), rng.uniform(60, 200));
      tr.sat = Saturator(rng.uniform(3, 12));
      const float pan = rng.uniform(0.2f, 0.8f);
      tr.pan_l = track_gain * std::cos(0.5f * kPi * pan);
      tr.pan_r = track_gain * std::sin(0.5f * kPi * pan);
      tr.reverb_send = rng.uniform(0.05f, 0.3f);
      tr.delay_send = t % 3 == 0 ? rng.uniform(0.05f, 0.2f) : 0.0f;
    }
    for (std::size_t g = 0; g < groups_.size(); ++g) {
      Rng rng(0x67726f7570u + g);
      groups_[g].eq[0] = Biquad::make(Biquad::Type::LowShelf, 120, 0.707f, rng.uniform(-2, 2));
      groups_[g].eq[1] = Biquad::make(Biquad::Type::Peak, rng.uniform(300, 3000), 0.8f, rng.uniform(-2, 2));
      groups_[g].eq[2] = Biquad::make(Biquad::Type::HighShelf, 8000, 0.707f, rng.uniform(-1, 2));
      groups_[g].comp = Compressor(-10, 2, 10, 150);
    }
    master_eq_[0] = Biquad::make(Biquad::Type::HighPass, 25, 0.707f, 0);
    master_eq_[1] = Biquad::make(Biquad::Type::Peak, 2500, 0.7f, 1);
  }

  void process(float* left, float* right) override {
    std::memset(reverb_in_, 0, sizeof(reverb_in_));
    std::memset(delay_l_, 0, sizeof(delay_l_));
    std::memset(delay_r_, 0, sizeof(delay_r_));
    for (Group& g : groups_) {
      std::memset(g.l, 0, sizeof(g.l));
      std::memset(g.r, 0, sizeof(g.r));
    }

    for (Track& tr : tracks_) {
      std::memset(tr.l, 0, sizeof(tr.l));
      std::memset(tr.r, 0, sizeof(tr.r));
      for (Voice& v : tr.voices) v.render(tr.l, tr.r);
      for (Biquad& bq : tr.eq) bq.process(tr.l, tr.r);
      tr.comp.process(tr.l, tr.r);
      tr.sat.process(tr.l, tr.r);
      Group& g = groups_[static_cast<std::size_t>(tr.group)];
      for (int i = 0; i < N; ++i) {
        const float l = tr.pan_l * tr.l[i], r = tr.pan_r * tr.r[i];
        g.l[i] += l;
        g.r[i] += r;
        reverb_in_[i] += tr.reverb_send * (l + r);
        delay_l_[i] += tr.delay_send * l;
        delay_r_[i] += tr.delay_send * r;
      }
    }

    std::memset(left, 0, sizeof(float) * N);
    std::memset(right, 0, sizeof(float) * N);
    for (Group& g : groups_) {
      for (Biquad& bq : g.eq) bq.process(g.l, g.r);
      g.comp.process(g.l, g.r);
      for (int i = 0; i < N; ++i) {
        left[i] += g.l[i];
        right[i] += g.r[i];
      }
    }
    reverb_.process(reverb_in_, left, right);
    delay_.process(delay_l_, delay_r_, left, right);
    for (Biquad& bq : master_eq_) bq.process(left, right);
    limiter_.process(left, right);
  }

 private:
  std::vector<Track> tracks_;
  std::vector<Group> groups_;
  ConvolutionReverb reverb_;
  PingPongDelay delay_;
  Biquad master_eq_[2];
  Limiter limiter_;
  float reverb_in_[N];
  float delay_l_[N], delay_r_[N];
};

std::unique_ptr<Engine> create(const SessionConfig& config, const SampleSet& set) {
  return std::make_unique<Session>(config, set);
}

const EngineKernels kKernels{&create};

}  // namespace

}  // namespace AUDIO_DSP_TIER

const EngineKernels* AUDIO_DSP_CAT(engine_, AUDIO_DSP_TIER)() { return &AUDIO_DSP_TIER::kKernels; }

}  // namespace cpu_audio_dsp
