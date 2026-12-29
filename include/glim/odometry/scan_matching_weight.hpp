#pragma once

#include <gtsam/linear/GaussianFactor.h>
#include <gtsam/nonlinear/Values.h>

namespace glim {

// Optional interface for odometry scan factors. Set once on new factors in
// on_smoother_update, before iSAM2 takes ownership. The last key is the source.
class ScanMatchingWeight {
public:
  virtual ~ScanMatchingWeight() = default;
  void set_planar_information_scale(double scale);
  double planar_information_scale() const { return scale_; }

protected:
  // Vertical is the unit gravity axis in odometry coordinates at scan time.
  gtsam::GaussianFactor::shared_ptr scale_linearization(
    const gtsam::GaussianFactor::shared_ptr& factor, const gtsam::Values& values, const Eigen::Vector3d& vertical) const;

private:
  double scale_ = 1.0;
};

}  // namespace glim
