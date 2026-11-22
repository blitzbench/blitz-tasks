#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "filter_context.hpp"

namespace gpu_image_filters {

/// Output pixels of one tile, computed on the CPU.
struct ReferenceTile {
  int x0{0};
  int y0{0};
  std::vector<std::uint32_t> pixels;
};

struct Photo {
  Image image;
  std::vector<ReferenceTile> reference;
};

/// The bundled photos with their reference tiles.
struct PhotoSet {
  std::vector<Photo> photos;
  std::size_t max_pixels{0};
  std::size_t total_pixels{0};
};

/**
 * @brief Decodes the bundled photos from @p dir and computes their reference tiles.
 *
 * @param dir directory holding the bundled JPEG files
 * @param out loaded set
 * @param error set when false is returned
 * @return true on success
 */
bool load_photos(const std::string& dir, PhotoSet& out, std::string& error);

/**
 * @brief Compares the reference tiles of @p photo with a filtered image.
 *
 * @param photo photo with reference tiles
 * @param output filtered image as produced by FilterContext::process
 * @param error describes the first mismatch when false is returned
 * @return true if every reference pixel matches within the tolerance
 */
bool check_output(const Photo& photo, const std::uint32_t* output, std::string& error);

}  // namespace gpu_image_filters
