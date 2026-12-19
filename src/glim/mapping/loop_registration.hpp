#pragma once

#include <glim/mapping/loop_detection.hpp>

namespace glim::loops {

using Pose = Eigen::Isometry3d;
using Node = LoopSnapshot::Node;
using Points = std::vector<Eigen::Vector3f>;
constexpr int min_registration_inliers = 24;

struct Alignment {
  Pose transform = Pose::Identity();
  double fraction = 0;
  double structural_fraction = 0;
  double rms = 0;
  double conditioning = 0;

  bool has_geometric_support() const {
    return fraction >= 0.12 && structural_fraction >= 0.03 && rms <= 0.10 && conditioning >= 0.04;
  }
};

// Normals in the submap's original coordinates.
Points normals(const gtsam_points::PointCloud& cloud);
// Test the current relative pose without fitting another transform.
Alignment check_alignment(const Node& target, const Node& source);
Alignment align(const Node& target, const Node& source, const Points& target_normals, const Points& source_normals,
                const Pose& initial, const LoopSearch& search);

}  // namespace glim::loops
