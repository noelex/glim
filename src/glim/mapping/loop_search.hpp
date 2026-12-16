#pragma once
#include "loop_registration.hpp"
#include <array>

namespace glim::loops {

// One bit per occupied metre of height. A nearby wall gets one vote per
// voxel, independent of the local point density or the scanning pattern.
struct Projection {
  struct Column {
    int x, y;
    uint64_t heights;
  };
  std::vector<Column> columns;
  std::array<uint64_t, 64 * 64> grid{};
  int count = 0;
};

struct Hypothesis {
  int target, source;
  double score = 0.0;
  Pose initial = Pose::Identity();
};

struct Proposals {
  std::vector<Hypothesis> manual;
  std::vector<MissingLoop> overlapping;
};

Proposals proposals(const LoopSnapshot& map, LoopSearch& search);
Projection project(const Node& node, const Points& normals);
void correlate(const LoopSnapshot& map, const std::vector<Projection>& projections, Hypothesis& pair);

}  // namespace glim::loops
