#pragma once

#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/BetweenFactor.h>

namespace glim {

/// In-memory alignment between sessions. Maps cannot be saved while any remain.
class TemporaryBetweenFactor final : public gtsam::BetweenFactor<gtsam::Pose3> {
public:
  using gtsam::BetweenFactor<gtsam::Pose3>::BetweenFactor;

  gtsam::NonlinearFactor::shared_ptr clone() const override { return std::make_shared<TemporaryBetweenFactor>(*this); }
};

}  // namespace glim
