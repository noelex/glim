#include <glim/mapping/map_export.hpp>

#include <array>
#include <fstream>

#include <boost/format.hpp>
#include <boost/filesystem.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <spdlog/spdlog.h>

namespace glim {

void write_tum_pose(std::ostream& stream, double stamp, const Eigen::Isometry3d& pose) {
  const Eigen::Quaterniond q(pose.linear());
  const Eigen::Vector3d t = pose.translation();
  stream << boost::format("%.9f %.6f %.6f %.6f %.6f %.6f %.6f %.6f") % stamp % t.x() % t.y() % t.z() % q.x() % q.y() % q.z() % q.w() << '\n';
}

void write_submap_trajectories(std::ostream& imu, std::ostream& lidar, const SubMap& submap, const Eigen::Isometry3d& T_world_origin) {
  if (submap.frames.empty()) {
    return;
  }
  const Eigen::Isometry3d T_world_submapping = T_world_origin * submap.T_origin_endpoint_L * submap.frames.front()->T_world_imu.inverse();
  for (const auto& frame : submap.frames) {
    const Eigen::Isometry3d T_world_imu = T_world_submapping * frame->T_world_imu;
    write_tum_pose(imu, frame->stamp, T_world_imu);
    write_tum_pose(lidar, frame->stamp, T_world_imu * frame->T_lidar_imu.inverse());
  }
}

bool write_map_export(
  const std::filesystem::path& map_dir,
  const std::vector<ExportSubMap>& submaps,
  const std::function<bool(const std::filesystem::path&)>& write_points) {
  namespace fs = std::filesystem;
  const auto parent = fs::absolute(map_dir);
  const auto staging = parent / boost::filesystem::unique_path(".map-export-%%%%-%%%%-%%%%").string();
  constexpr std::array<const char*, 3> files{"traj_imu.txt", "traj_lidar.txt", "points.ply"};
  std::array<bool, files.size()> backed_up{};
  size_t installed = 0;
  try {
    fs::create_directories(parent);
    fs::create_directory(staging);
    fs::create_directory(staging / "previous");
    for (const auto& file : files) {
      if (fs::is_directory(parent / file)) {
        throw std::runtime_error("export destination is a directory: " + (parent / file).string());
      }
    }
    std::ofstream imu(staging / files[0]);
    std::ofstream lidar(staging / files[1]);
    for (const auto& [submap, T_world_origin] : submaps) {
      write_submap_trajectories(imu, lidar, *submap, T_world_origin);
    }
    imu.close();
    lidar.close();
    if (!imu || !lidar || !write_points(staging / files[2])) {
      throw std::runtime_error("failed to write point cloud or trajectory");
    }

    for (size_t i = 0; i < files.size(); ++i) {
      if (fs::exists(fs::symlink_status(parent / files[i]))) {
        fs::rename(parent / files[i], staging / "previous" / files[i]);
        backed_up[i] = true;
      }
    }
    for (; installed < files.size(); ++installed) {
      fs::rename(staging / files[installed], parent / files[installed]);
    }
  } catch (const std::exception& e) {
    spdlog::error("could not export map to {}: {}", parent.string(), e.what());
    std::error_code error;
    bool restored = true;
    for (size_t i = 0; i < files.size(); ++i) {
      if (backed_up[i]) {
        fs::rename(staging / "previous" / files[i], parent / files[i], error);
      } else if (i < installed) {
        fs::remove(parent / files[i], error);
      }
      if (error) {
        restored = false;
        spdlog::error("could not restore {}: {}", (parent / files[i]).string(), error.message());
        error.clear();
      }
    }
    if (restored) {
      fs::remove_all(staging, error);
    } else {
      spdlog::error("previous export files are available in {}", (staging / "previous").string());
    }
    return false;
  }
  std::error_code error;
  fs::remove_all(staging, error);
  return true;
}

gtsam_points::PointCloud::Ptr collect_export_points(const std::vector<ExportSubMap>& submaps) {
  size_t total_points = 0;
  bool has_intensities = true;
  for (const auto& entry : submaps) {
    const auto& frame = entry.submap->frame;
    if (frame) {
      total_points += frame->size();
    }
    has_intensities &= frame && frame->has_intensities();
  }

  std::vector<Eigen::Vector4d> points;
  points.reserve(total_points);
  std::vector<double> intensities;
  if (has_intensities) {
    intensities.reserve(total_points);
  }

  for (const auto& [submap, T_world_origin] : submaps) {
    const auto& frame = submap->frame;
    if (!frame) {
      continue;
    }
    for (size_t i = 0; i < frame->size(); ++i) {
      points.push_back(T_world_origin * frame->points[i]);
      if (has_intensities) {
        intensities.push_back(frame->intensities[i]);
      }
    }
  }

  auto cloud = std::make_shared<gtsam_points::PointCloudCPU>();
  if (!points.empty()) {
    cloud->add_points(points);
    if (has_intensities) {
      cloud->add_intensities(intensities);
    }
  }
  return cloud;
}

}  // namespace glim
