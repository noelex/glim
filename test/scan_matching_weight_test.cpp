#include <glim/odometry/scan_matching_weight.hpp>

#include <gtest/gtest.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>

namespace {
struct Scan : glim::ScanMatchingWeight {
  using ScanMatchingWeight::scale_linearization;
};

TEST(ScanMatchingWeight, FixedTarget) {
  const gtsam::Vector6 v = gtsam::Vector6::Ones();
  auto factor = gtsam::make_shared<gtsam::HessianFactor>(0, v * v.transpose(), v, 1.);
  gtsam::Values values;
  values.insert(0, gtsam::Pose3());
  Scan scan;
  const auto z = Eigen::Vector3d::UnitZ();
  EXPECT_EQ(scan.scale_linearization(factor, values, z), factor);
  EXPECT_THROW(scan.set_planar_information_scale(0.), std::invalid_argument);
  EXPECT_THROW(scan.set_planar_information_scale(1.1), std::invalid_argument);
  EXPECT_THROW(scan.set_planar_information_scale(NAN), std::invalid_argument);

  scan.set_planar_information_scale(.001);
  const auto h = scan.scale_linearization(factor, values, z)->augmentedInformation();
  const bool planar[] = {false, false, true, true, true, false, false};
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j < 7; ++j) {
      EXPECT_DOUBLE_EQ(h(i, j), planar[i] || planar[j] ? .001 : 1.);
    }
  }
}

TEST(ScanMatchingWeight, BothPosesFollowGravityOnRelinearization) {
  const gtsam::Matrix6 id = gtsam::Matrix6::Identity();
  const gtsam::Vector6 zero = gtsam::Vector6::Zero();
  auto factor = gtsam::make_shared<gtsam::HessianFactor>(1, 2, id, -id, zero, id, zero, 0.);
  Scan scan;
  scan.set_planar_information_scale(.01);
  const Eigen::Vector3d up = Eigen::Vector3d(1., 2., 3.).normalized();
  const Eigen::Vector3d horizontal = up.unitOrthogonal();
  for (double pitch : {0., .5}) {
    gtsam::Values values;
    values.insert(1, gtsam::Pose3(gtsam::Rot3::RzRyRx(.2, pitch, .8), gtsam::Point3::Zero()));
    values.insert(2, gtsam::Pose3(gtsam::Rot3::RzRyRx(-.4, -.1, .2), gtsam::Point3::Zero()));
    const auto h = scan.scale_linearization(factor, values, up)->augmentedInformation();
    for (int i : {0, 1}) {
      const auto r = values.at<gtsam::Pose3>(i + 1).rotation();
      for (int j : {0, 1}) {
        const auto s = values.at<gtsam::Pose3>(j + 1).rotation();
        for (const auto& direction : {up, horizontal}) {
          const auto a = r.unrotate(direction);
          const auto b = s.unrotate(direction);
          const double raw = (i == j ? 1. : -1.) * a.dot(b);
          const bool vertical = direction == up;
          EXPECT_NEAR(a.dot(h.block<3, 3>(6 * i, 6 * j) * b), raw * (vertical ? .01 : 1.), 1e-12);
          EXPECT_NEAR(a.dot(h.block<3, 3>(6 * i + 3, 6 * j + 3) * b), raw * (vertical ? 1. : .01), 1e-12);
        }
      }
    }
  }
}
}  // namespace
