#include <gtest/gtest.h>
#include "submap_convergence.hpp"

namespace {
using gtsam::symbol_shorthand::X;

gtsam::Values initial_poses() {
  gtsam::Values values;
  for (int i = 0; i < 4; ++i) values.insert(X(i), gtsam::Pose3());
  return values;
}

TEST(SubmapConvergence, RequiresTwoConsecutiveSmallStepsAcrossAllFrames) {
  auto values = initial_poses();
  glim::SubmapConvergence converged(4);
  EXPECT_FALSE(converged(values));
  EXPECT_FALSE(converged(values));
  values.update(X(1), gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.0006, 0, 0)));
  EXPECT_FALSE(converged(values));
  EXPECT_FALSE(converged(values));
  values.update(X(3), gtsam::Pose3(gtsam::Rot3::Rz(0.0003), gtsam::Point3::Zero()));
  EXPECT_FALSE(converged(values));
  EXPECT_FALSE(converged(values));
  EXPECT_TRUE(converged(values));
}

TEST(SubmapConvergence, StricterCenterThresholdAppliesToTiltOnly) {
  auto values = initial_poses();
  glim::SubmapConvergence converged(4);
  EXPECT_FALSE(converged(values));
  EXPECT_FALSE(converged(values));
  const auto roll = gtsam::Rot3::Rx(0.00015);
  values.update(X(2), gtsam::Pose3(roll, gtsam::Point3::Zero()));
  EXPECT_FALSE(converged(values));
  values.update(X(2), gtsam::Pose3(gtsam::Rot3::Rz(0.00015) * roll, gtsam::Point3::Zero()));
  EXPECT_FALSE(converged(values));
  values.update(X(0), gtsam::Pose3(roll, gtsam::Point3(0.0004, 0, 0)));
  EXPECT_TRUE(converged(values));
}
}  // namespace
