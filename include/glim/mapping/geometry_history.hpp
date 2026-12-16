#pragma once

#include <cstdint>
#include <glim/mapping/sub_map.hpp>
#include <glim/odometry/scan_geometry.hpp>

namespace glim {

struct GeometryRun {
  int submap;
  size_t first, last;  // Inclusive frame indices within this submap.
  GeometryState state;
};

struct GeometryInterval {
  double start = 0;
  double end = 0;
  double single_seconds = 0;
  double dual_seconds = 0;
  GeometryState peak = GeometryState::Normal;
  std::vector<GeometryRun> runs;
};

struct GeometryHistory {
  bool available = false;
  std::vector<GeometryInterval> intervals;
  std::vector<GeometryState> submap_peaks;
};

// Use original recording boundaries even when the archive is itself a merge.
GeometryHistory analyze_geometry(const std::vector<SubMap::ConstPtr>& submaps, const std::vector<uint8_t>& pruned, const std::vector<int>& recordings);

}  // namespace glim
