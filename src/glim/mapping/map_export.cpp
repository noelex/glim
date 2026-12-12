#include <glim/mapping/map_export.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>

#include <boost/format.hpp>
#include <boost/filesystem.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <spdlog/spdlog.h>
#include <glim/util/config_impl.hpp>

namespace glim {
namespace {

nlohmann::json read_map_metadata(const std::filesystem::path& path) {
  if (!std::filesystem::exists(path)) {
    return nlohmann::json::object();
  }
  std::ifstream input(path);
  auto metadata = nlohmann::json::parse(input);
  if (metadata.value("format_version", 1) != 1) {
    throw std::runtime_error("unsupported map metadata version");
  }
  return metadata;
}

void stage_map_metadata(const std::filesystem::path& previous, const std::filesystem::path& staged) {
  auto metadata = read_map_metadata(previous);
  metadata["format_version"] = 1;
  metadata["frames"]["T_map_graph"] = traits<Eigen::Isometry3d>::invert(Eigen::Isometry3d::Identity());
  std::ofstream output(staged);
  output << metadata.dump(2) << '\n';
  output.close();
  if (!output) {
    throw std::runtime_error("failed to write map metadata");
  }
}

}  // namespace

Eigen::Isometry3d read_map_artifact_transform(const std::filesystem::path& map_path) {
  const auto metadata = read_map_metadata(map_path / "metadata.json");
  const auto frames = metadata.find("frames");
  if (frames == metadata.end() || !frames->contains("T_map_graph")) {
    return Eigen::Isometry3d::Identity();
  }
  const auto values = frames->at("T_map_graph").get<std::vector<double>>();
  if (values.size() != 7 || !std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); }) ||
      std::abs(Eigen::Map<const Eigen::Vector4d>(values.data() + 3).stableNorm() - 1.0) > 1e-6) {
    throw std::runtime_error("invalid frames.T_map_graph in map metadata");
  }
  return *traits<Eigen::Isometry3d>::convert(values);
}

void write_tum_pose(std::ostream& stream, double stamp, const Eigen::Isometry3d& pose) {
  const Eigen::Quaterniond q(pose.linear());
  const Eigen::Vector3d t = pose.translation();
  stream << boost::format("%.9f %.6f %.6f %.6f %.6f %.6f %.6f %.6f") % stamp % t.x() % t.y() % t.z() % q.x() % q.y() % q.z() % q.w() << '\n';
}

void write_submap_trajectories(std::ostream& imu, std::ostream& lidar, const SubMap& submap, const Eigen::Isometry3d& T_output_origin) {
  if (submap.frames.empty()) {
    return;
  }
  const Eigen::Isometry3d T_output_submapping = T_output_origin * submap.T_origin_endpoint_L * submap.frames.front()->T_world_imu.inverse();
  for (const auto& frame : submap.frames) {
    const Eigen::Isometry3d T_output_imu = T_output_submapping * frame->T_world_imu;
    write_tum_pose(imu, frame->stamp, T_output_imu);
    write_tum_pose(lidar, frame->stamp, T_output_imu * frame->T_lidar_imu.inverse());
  }
}

bool write_map_export(
  const std::filesystem::path& points_path,
  const std::string& trajectory_prefix,
  const std::vector<ExportSubMap>& submaps,
  const std::function<bool(const std::filesystem::path&)>& write_points,
  bool write_metadata) {
  namespace fs = std::filesystem;
  const auto parent = fs::absolute(points_path).parent_path();
  const auto staging = parent / boost::filesystem::unique_path(".map-export-%%%%-%%%%-%%%%").string();
  std::vector<fs::path> files{trajectory_prefix + "traj_imu.txt", trajectory_prefix + "traj_lidar.txt", points_path.filename()};
  if (write_metadata) {
    files.emplace_back("metadata.json");
  }
  std::vector<bool> backed_up(files.size(), false);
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
    if (write_metadata) {
      stage_map_metadata(parent / files.back(), staging / files.back());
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
    spdlog::error("could not export map to {}: {}", points_path.string(), e.what());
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
