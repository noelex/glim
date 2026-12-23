#pragma once

#include <memory>
#include <gtsam_points/optimizers/isam2_ext.hpp>

namespace glim {

// Live graphs and graph-edit trials must use the same solver policy.
std::unique_ptr<gtsam_points::ISAM2Ext> make_global_optimizer(const gtsam::ISAM2Params& params, bool offline);

}  // namespace glim
