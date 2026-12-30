#include <glim/odometry/scan_matching_weight.hpp>

#include <cmath>
#include <stdexcept>
#include <Eigen/Geometry>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>

namespace glim {

void ScanMatchingWeight::set_planar_information_scale(double scale, const std::optional<Eigen::Vector2d>& weak_direction) {
  if (!(scale > 0.0 && scale <= 1.0)) throw std::invalid_argument("Planar information scale must be in (0, 1]");
  if (weak_direction && !(std::abs(weak_direction->squaredNorm() - 1.0) <= 1e-6)) {
    throw std::invalid_argument("Expected a unit horizontal direction");
  }
  scale_ = scale;
  weak_direction_ = weak_direction;
}

gtsam::GaussianFactor::shared_ptr ScanMatchingWeight::scale_linearization(
  const gtsam::GaussianFactor::shared_ptr& factor, const gtsam::Values& values, const Eigen::Vector3d& vertical) const {
  if (scale_ == 1.0 || !factor) return factor;

  const auto& keys = factor->keys();
  const auto a = factor->augmentedInformation();
  if ((keys.size() != 1 && keys.size() != 2) || a.rows() != 6 * static_cast<int>(keys.size()) + 1) {
    throw std::invalid_argument("Expected a unary or binary Pose3 scan factor");
  }

  // Undo the leveling used by ScanGeometry. Both endpoints use the same
  // odometry axis, expressed in each pose's current local coordinates.
  Eigen::Vector3d direction = vertical;
  if (weak_direction_) {
    const auto level = Eigen::Quaterniond::FromTwoVectors(vertical, -Eigen::Vector3d::UnitZ());
    direction = level.inverse() * Eigen::Vector3d(weak_direction_->x(), weak_direction_->y(), 0.);
  }
  gtsam::Matrix p = gtsam::Matrix::Identity(a.rows(), a.rows());
  for (size_t i = 0; i < keys.size(); ++i) {
    const auto axis = values.at<gtsam::Pose3>(keys[i]).rotation().unrotate(direction);
    const Eigen::Matrix3d projection = axis * axis.transpose();
    if (weak_direction_) {
      p.block<3, 3>(6 * i + 3, 6 * i + 3) -= projection;
    } else {
      p.block<3, 3>(6 * i, 6 * i) -= projection;
      p.block<3, 3>(6 * i + 3, 6 * i + 3) = projection;
    }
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
