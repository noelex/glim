#pragma once

#include <filesystem>
#include <functional>
#include <ostream>
#include <string>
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
void write_submap_trajectories(std::ostream& imu, std::ostream& lidar, const SubMap& submap, const Eigen::Isometry3d& T_output_origin);

/// Read the coordinate frame of existing map artifacts. Missing metadata implies the graph frame.
Eigen::Isometry3d read_map_artifact_transform(const std::filesystem::path& map_path);

/// Write the cloud and its two trajectories from a single snapshot.
bool write_map_export(
  const std::filesystem::path& points_path,
  const std::string& trajectory_prefix,
  const std::vector<ExportSubMap>& submaps,
  const std::function<bool(const std::filesystem::path&)>& write_points,
  bool write_metadata = false);

/// Concatenate the submaps in the graph frame, preserving complete intensity data.
gtsam_points::PointCloud::Ptr collect_export_points(const std::vector<ExportSubMap>& submaps);

}  // namespace glim
