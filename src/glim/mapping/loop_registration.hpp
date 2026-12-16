#pragma once

#include <glim/mapping/loop_detection.hpp>

namespace glim::loops {

using Pose = Eigen::Isometry3d;
using Node = LoopSnapshot::Node;
using Points = std::vector<Eigen::Vector3f>;

struct Alignment {
  Pose transform = Pose::Identity();
  double fraction = 0;
  double structural_fraction = 0;
  double rms = 0;
  double conditioning = 0;
};

// Normals in the submap's original coordinates.
Points normals(const gtsam_points::PointCloud& cloud);
Alignment align(const Node& target, const Node& source, const Points& target_normals, const Points& source_normals,
                const Pose& initial, const LoopSearch& search);

}  // namespace glim::loops
