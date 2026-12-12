#include <glim/mapping/pose3_gauge_factor.hpp>

#include <cmath>

namespace glim {

Pose3GaugeFactor::Pose3GaugeFactor(gtsam::Key key, const gtsam::Pose3& reference, const gtsam::SharedNoiseModel& noise)
: NoiseModelFactorN(noise, key),
  translation_(reference.translation()),
  reference_x_(reference.rotation().unrotate(gtsam::Point3(1, 0, 0))),
  reference_y_(reference.rotation().unrotate(gtsam::Point3(0, 1, 0))) {}

gtsam::Vector Pose3GaugeFactor::evaluateError(const gtsam::Pose3& pose, gtsam::OptionalMatrixType H) const {
  gtsam::Matrix36 H_translation;
  gtsam::Matrix3 H_x;
  gtsam::Matrix3 H_y;
  const auto translation = pose.translation(H ? &H_translation : nullptr);
  const auto x = pose.rotation().rotate(reference_x_, H ? &H_x : nullptr);
  const auto y = pose.rotation().rotate(reference_y_, H ? &H_y : nullptr);

  // The best planar alignment of the two projected reference axes. It is well-defined
  // even when one axis points vertically. Opposed vertical axes make this alignment ambiguous.
  double cosine = x.x() + y.y();
  double sine = x.y() - y.x();
  const bool ambiguous = cosine * cosine + sine * sine < 1e-12;
  const bool use_x = x.head<2>().squaredNorm() >= y.head<2>().squaredNorm();
  if (ambiguous) {
    cosine = use_x ? x.x() : y.y();
    sine = use_x ? x.y() : -y.x();
  }

  if (H) {
    H->resize(4, 6);
    H->topRows<3>() = H_translation;
    H->bottomRows<1>().setZero();
    Eigen::RowVector3d d_cosine = H_x.row(0) + H_y.row(1);
    Eigen::RowVector3d d_sine = H_x.row(1) - H_y.row(0);
    if (ambiguous) {
      d_cosine = use_x ? Eigen::RowVector3d(H_x.row(0)) : Eigen::RowVector3d(H_y.row(1));
      d_sine = use_x ? Eigen::RowVector3d(H_x.row(1)) : Eigen::RowVector3d(-H_y.row(0));
    }
    H->block<1, 3>(3, 0) = (cosine * d_sine - sine * d_cosine) / (cosine * cosine + sine * sine);
  }

  gtsam::Vector4 residual;
  residual << translation - translation_, std::atan2(sine, cosine);
  return residual;
}

gtsam::NonlinearFactor::shared_ptr Pose3GaugeFactor::clone() const {
  return gtsam::make_shared<Pose3GaugeFactor>(*this);
}

}  // namespace glim
