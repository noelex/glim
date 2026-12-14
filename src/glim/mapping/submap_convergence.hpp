#pragma once

#include <vector>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/Values.h>

namespace glim {

// VGICP correspondences can change the cost even after the poses have settled.
// This additional LM stop condition is local to a single gravity submap solve.
class SubmapConvergence {
public:
  explicit SubmapConvergence(size_t num_frames) : previous(num_frames) {}

  bool operator()(const gtsam::Values& values) {
    using gtsam::symbol_shorthand::X;
    constexpr double max_translation = 0.0005;  // m
    constexpr double max_rotation = 0.0002;     // rad
    constexpr double max_tilt = 0.0001;         // rad

    bool stable = initialized;
    for (size_t i = 0; i < previous.size(); ++i) {
      const auto& pose = values.at<gtsam::Pose3>(X(i));
      if (stable) {
        // ||R1 - R2||_F^2 = 8 sin^2(theta / 2). The third row gives
        // the negative local gravity direction used by gravity_observation().
        const Eigen::Matrix3d delta_R = pose.rotation().matrix() - previous[i].rotation().matrix();
        stable = (pose.translation() - previous[i].translation()).squaredNorm() <= max_translation * max_translation &&
                 delta_R.squaredNorm() <= 2.0 * max_rotation * max_rotation &&
                 (i != previous.size() / 2 || delta_R.row(2).squaredNorm() <= max_tilt * max_tilt);
      }
      previous[i] = pose;
    }
    initialized = true;
    stable_steps = stable ? stable_steps + 1 : 0;
    return stable_steps >= 2;
  }

private:
  std::vector<gtsam::Pose3> previous;
  bool initialized = false;
  int stable_steps = 0;
};

}  // namespace glim
