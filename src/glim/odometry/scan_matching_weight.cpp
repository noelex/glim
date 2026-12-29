#include <glim/odometry/scan_matching_weight.hpp>

#include <stdexcept>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>

namespace glim {

void ScanMatchingWeight::set_planar_information_scale(double scale) {
  if (!(scale > 0.0 && scale <= 1.0)) throw std::invalid_argument("Planar information scale must be in (0, 1]");
  scale_ = scale;
}

gtsam::GaussianFactor::shared_ptr ScanMatchingWeight::scale_linearization(
  const gtsam::GaussianFactor::shared_ptr& factor, const gtsam::Values& values, const Eigen::Vector3d& vertical) const {
  if (scale_ == 1.0 || !factor) return factor;

  const auto& keys = factor->keys();
  const auto a = factor->augmentedInformation();
  if ((keys.size() != 1 && keys.size() != 2) || a.rows() != 6 * static_cast<int>(keys.size()) + 1) {
    throw std::invalid_argument("Expected a unary or binary Pose3 scan factor");
  }

  // Project local Pose3 increments onto tilt and height in the same world
  // plane for both endpoints. Recompute the local axes on relinearization.
  gtsam::Matrix p = gtsam::Matrix::Identity(a.rows(), a.rows());
  for (size_t i = 0; i < keys.size(); ++i) {
    const auto axis = values.at<gtsam::Pose3>(keys[i]).rotation().unrotate(vertical);
    const Eigen::Matrix3d height = axis * axis.transpose();
    p.block<3, 3>(6 * i, 6 * i) -= height;
    p.block<3, 3>(6 * i + 3, 6 * i + 3) = height;
  }

  // Blend complete quadratic forms, including the gradient. This preserves
  // positive semidefiniteness and scales mixed terms only once.
  const gtsam::Matrix h = scale_ * a + (1.0 - scale_) * (p.transpose() * a * p);
  if (keys.size() == 1) {
    return gtsam::make_shared<gtsam::HessianFactor>(keys[0], h.topLeftCorner(6, 6), h.block(0, 6, 6, 1), h(6, 6));
  }
  return gtsam::make_shared<gtsam::HessianFactor>(
    keys[0], keys[1], h.topLeftCorner(6, 6), h.block(0, 6, 6, 6), h.block(0, 12, 6, 1), h.block(6, 6, 6, 6), h.block(6, 12, 6, 1), h(12, 12));
}

}  // namespace glim
