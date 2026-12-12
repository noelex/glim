#pragma once

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

namespace glim {

/// Anchors world XYZ and the heading around world Z of a pose.
class Pose3GaugeFactor : public gtsam::NoiseModelFactorN<gtsam::Pose3> {
public:
  Pose3GaugeFactor(gtsam::Key key, const gtsam::Pose3& reference, const gtsam::SharedNoiseModel& noise);

  gtsam::Vector evaluateError(const gtsam::Pose3& pose, gtsam::OptionalMatrixType H = {}) const override;

  gtsam::NonlinearFactor::shared_ptr clone() const override;

private:
#if GTSAM_ENABLE_BOOST_SERIALIZATION
  friend class boost::serialization::access;
  Pose3GaugeFactor() = default;

  template <class Archive>
  void serialize(Archive& ar, const unsigned int /*version*/) {
    using Base = gtsam::NoiseModelFactorN<gtsam::Pose3>;
    ar& boost::serialization::make_nvp("NoiseModelFactorN", boost::serialization::base_object<Base>(*this));
    ar& BOOST_SERIALIZATION_NVP(translation_);
    ar& BOOST_SERIALIZATION_NVP(reference_x_);
    ar& BOOST_SERIALIZATION_NVP(reference_y_);
  }
#endif

  gtsam::Point3 translation_;
  gtsam::Vector3 reference_x_;
  gtsam::Vector3 reference_y_;
};

}  // namespace glim
