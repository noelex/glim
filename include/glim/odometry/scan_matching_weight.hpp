#pragma once

#include <optional>
#include <gtsam/linear/GaussianFactor.h>
#include <gtsam/nonlinear/Values.h>

namespace glim {

// Optional interface for odometry scan factors. Set once on new factors in
// on_smoother_update, before iSAM2 takes ownership. The last key is the source.
class ScanMatchingWeight {
public:
  virtual ~ScanMatchingWeight() = default;
  // Supply a leveled horizontal axis to scale only translation along that
  // axis. Omitting it scales both horizontal translations and yaw.
  void set_planar_information_scale(double scale, const std::optional<Eigen::Vector2d>& weak_direction = std::nullopt);
  double planar_information_scale() const { return scale_; }

protected:
  // Vertical is the unit down vector in odometry coordinates at scan time.
  gtsam::GaussianFactor::shared_ptr scale_linearization(
    const gtsam::GaussianFactor::shared_ptr& factor, const gtsam::Values& values, const Eigen::Vector3d& vertical) const;

private:
  double scale_ = 1.0;
  std::optional<Eigen::Vector2d> weak_direction_;
};

}  // namespace glim
