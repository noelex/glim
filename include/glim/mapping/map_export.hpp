#pragma once

#include <filesystem>
#include <functional>
#include <ostream>
#include <vector>

#include <glim/mapping/sub_map.hpp>
#include <gtsam_points/types/point_cloud.hpp>

namespace glim {

/// A submap and its world pose at the time of export.
struct ExportSubMap {
  SubMap::ConstPtr submap;
  Eigen::Isometry3d T_world_origin;
};

void write_tum_pose(std::ostream& stream, double stamp, const Eigen::Isometry3d& pose);
void write_submap_trajectories(std::ostream& imu, std::ostream& lidar, const SubMap& submap, const Eigen::Isometry3d& T_world_origin);

/// Write the cloud and its two trajectories from a single snapshot.
bool write_map_export(
  const std::filesystem::path& map_dir,
  const std::vector<ExportSubMap>& submaps,
  const std::function<bool(const std::filesystem::path&)>& write_points);

/// Concatenate the submaps in the graph frame, preserving complete intensity data.
gtsam_points::PointCloud::Ptr collect_export_points(const std::vector<ExportSubMap>& submaps);

}  // namespace glim
