#include <glim/mapping/sub_map.hpp>
#include <glim/odometry/scan_geometry.hpp>
#include <glim/util/checked_output.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <Eigen/Eigen>
#include <spdlog/spdlog.h>
#include <boost/format.hpp>
#include <boost/filesystem.hpp>

#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/util/covariance_estimation.hpp>

namespace glim {
namespace {
// One record per data.txt frame, including scans with no usable normals.
// Keep the version in the filename so older readers can ignore this sidecar.
constexpr const char* geometry_file = "/scan_geometry_v1.bin";
static_assert(sizeof(ScanGeometry::Upper) == 21 * sizeof(float));

void save_geometry(const std::string& path, const std::vector<EstimationFrame::ConstPtr>& frames, std::ostream& metadata) {
  const auto recorded = std::count_if(frames.begin(), frames.end(), [](const EstimationFrame::ConstPtr& frame) {
    return frame->get_custom_data<ScanGeometry>(ScanGeometry::key) != nullptr;
  });
  if (!recorded || recorded != frames.size()) {
    if (recorded) spdlog::warn("Skipping incomplete scan geometry in {}", path);
    boost::filesystem::remove(path);  // Saving a legacy map over a previously used directory.
    return;
  }
  std::ofstream out(path, std::ios::binary);
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto* geometry = frames[i]->get_custom_data<ScanGeometry>(ScanGeometry::key);
    out.write(reinterpret_cast<const char*>(geometry->upper.data()), sizeof(geometry->upper));
    // Optional metadata keeps the v1 matrix records readable by older viewers.
    if (geometry->after_empty_scan) metadata << "empty_scan_before: " << i << '\n';
  }
  close_checked(out, path);
}

std::vector<std::shared_ptr<ScanGeometry>> load_geometry(const std::string& path, int count) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in || count <= 0) return {};
  const auto bytes = std::streamoff(count) * std::streamoff(sizeof(ScanGeometry::Upper));
  if (in.tellg() == bytes) {
    std::vector<std::shared_ptr<ScanGeometry>> scans;
    scans.reserve(count);
    in.seekg(0);
    for (int i = 0; i < count; ++i) {
      auto scan = std::make_shared<ScanGeometry>();
      auto& upper = scan->upper;
      if (!in.read(reinterpret_cast<char*>(upper.data()), sizeof(upper)) ||
          !std::all_of(upper.begin(), upper.end(), [](float x) { return std::isfinite(x); })) break;
      scans.push_back(std::move(scan));
    }
    if (scans.size() == count) return scans;
  }
  spdlog::warn("Ignoring invalid scan geometry in {}", path);
  return {};
}
}  // namespace

SubMap::EndpointVelocities SubMap::endpoint_velocities_in_origin() const {
  if (local_endpoint_velocities) {
    return *local_endpoint_velocities;
  }
  // The center frame and the endpoint velocities share the submapping world frame.
  const Eigen::Matrix3d R_origin_world = origin_frame()->T_world_sensor().linear().transpose();
  return {R_origin_world * frames.front()->v_world_imu, R_origin_world * frames.back()->v_world_imu};
}

void SubMap::drop_frame_points() {
  for (auto& frame : frames) {
    frame = frame->clone_wo_points();
  }

  for (auto& frame : odom_frames) {
    frame = frame->clone_wo_points();
  }
}

void SubMap::save(const std::string& path) const {
  boost::filesystem::create_directories(path);
  std::ofstream ofs(path + "/data.txt");
  ofs << "id: " << id << std::endl;
  ofs << "T_world_origin: " << std::endl << T_world_origin.matrix() << std::endl;
  ofs << "T_origin_endpoint_L: " << std::endl << T_origin_endpoint_L.matrix() << std::endl;
  ofs << "T_origin_endpoint_R: " << std::endl << T_origin_endpoint_R.matrix() << std::endl;

  if (!frames.empty()) {
    ofs << "T_lidar_imu: " << std::endl << frames.back()->T_lidar_imu.matrix() << std::endl;
    ofs << "imu_bias: " << frames.back()->imu_bias.transpose() << std::endl;
    ofs << "frame_id: " << static_cast<int>(frames.back()->frame_id) << std::endl;
  }

  ofs << "num_frames: " << frames.size() << std::endl;

  for (int i = 0; i < frames.size(); i++) {
    ofs << "frame_" << i << std::endl;
    ofs << "id: " << frames[i]->id << std::endl;
    ofs << "stamp: " << boost::format("%.9f") % frames[i]->stamp << std::endl;
    ofs << "T_odom_lidar: " << std::endl << odom_frames[i]->T_world_lidar.matrix() << std::endl;
    ofs << "T_world_lidar: " << std::endl << frames[i]->T_world_lidar.matrix() << std::endl;
    ofs << "v_world_imu: " << frames[i]->v_world_imu.transpose() << std::endl;
  }

  if (local_endpoint_velocities) {
    const auto& [left, right] = *local_endpoint_velocities;
    ofs << "endpoint_velocities_in_origin: " << std::setprecision(std::numeric_limits<double>::max_digits10) << left.transpose() << " " << right.transpose()
        << std::endl;
  }
  if (gravity) {
    const auto& covariance = gravity->covariance;
    ofs << "gravity: " << std::setprecision(std::numeric_limits<double>::max_digits10) << gravity->direction.transpose() << " "
        << covariance.row(0) << " " << covariance.row(1) << std::endl;
  }

  std::ofstream ofs_imu_rate(path + "/imu_rate.txt");
  for (const auto& frame : frames) {
    if (!frame->imu_rate_trajectory.size()) {
      continue;
    }

    for (int i = 0; i < frame->imu_rate_trajectory.cols(); i++) {
      const auto& data = frame->imu_rate_trajectory.col(i);
      ofs_imu_rate << boost::format("%.9f %.6f %.6f %.6f %.6f %.6f %.6f %.6f") % data[0] % data[1] % data[2] % data[3] % data[4] % data[5] % data[6] % data[7] << std::endl;
    }
  }

  save_geometry(path + geometry_file, frames, ofs);
  close_checked(ofs, path + "/data.txt");
  close_checked(ofs_imu_rate, path + "/imu_rate.txt");
  frame->save_compact(path);

  // PointCloud::save_compact does not return stream errors.
  const auto check = [&](const std::string& name, size_t stride) {
    const auto file = path + "/" + name + ".bin";
    if (boost::filesystem::file_size(file) != frame->size() * stride) {
      throw std::runtime_error("incomplete submap data in " + file);
    }
  };
  if (frame->points) check("points_compact", sizeof(Eigen::Vector3f));
  if (frame->times) check("times_compact", sizeof(float));
  if (frame->normals) check("normals_compact", sizeof(Eigen::Vector3f));
  if (frame->covs) check("covs_compact", sizeof(float) * 6);
  if (frame->intensities) check("intensities_compact", sizeof(float));
  for (const auto& attrib : frame->aux_attributes) check("aux_" + attrib.first, attrib.second.first);
}

namespace {
template <int ROWS, int COLS>
Eigen::Matrix<double, ROWS, COLS> read_matrix(std::istream& ifs) {
  Eigen::Matrix<double, ROWS, COLS> m;
  for (int i = 0; i < ROWS; i++) {
    for (int j = 0; j < COLS; j++) {
      ifs >> m(i, j);
    }
  }
  return m;
}
}  // namespace

SubMap::Ptr SubMap::load(const std::string& path) {
  std::ifstream ifs(path + "/data.txt");
  if (!ifs) {
    spdlog::error("failed to open {}/data.txt", path);
    return nullptr;
  }

  SubMap::Ptr submap(new SubMap);

  std::string token;
  ifs >> token >> submap->id;

  ifs >> token;
  submap->T_world_origin.matrix() = read_matrix<4, 4>(ifs);
  ifs >> token;
  submap->T_origin_endpoint_L.matrix() = read_matrix<4, 4>(ifs);
  ifs >> token;
  submap->T_origin_endpoint_R.matrix() = read_matrix<4, 4>(ifs);

  ifs >> token;
  Eigen::Isometry3d T_lidar_imu(read_matrix<4, 4>(ifs));
  ifs >> token;
  Eigen::Matrix<double, 6, 1> imu_bias = read_matrix<6, 1>(ifs);

  int frame_id;
  ifs >> token >> frame_id;

  int num_frames;
  ifs >> token >> num_frames;
  const auto geometry = load_geometry(path + geometry_file, num_frames);

  for (int i = 0; i < num_frames; i++) {
    int id;
    double stamp;
    ifs >> token >> token >> id;
    ifs >> token >> stamp;

    ifs >> token;
    Eigen::Isometry3d T_odom_lidar(read_matrix<4, 4>(ifs));

    ifs >> token;
    Eigen::Isometry3d T_world_lidar(read_matrix<4, 4>(ifs));

    ifs >> token;
    Eigen::Vector3d v_world_imu = read_matrix<3, 1>(ifs);

    EstimationFrame::Ptr frame(new EstimationFrame);
    frame->id = id;
    frame->stamp = stamp;
    frame->T_lidar_imu = T_lidar_imu;
    frame->T_world_lidar = T_world_lidar;
    frame->T_world_imu = T_world_lidar * T_lidar_imu;

    frame->v_world_imu = v_world_imu;
    frame->imu_bias = imu_bias;
    frame->frame_id = static_cast<FrameID>(frame_id);
    if (!geometry.empty()) frame->custom_data[ScanGeometry::key] = geometry[i];

    EstimationFrame::Ptr odom_frame(new EstimationFrame);
    *odom_frame = *frame;
    odom_frame->T_world_lidar = T_odom_lidar;
    odom_frame->T_world_imu = T_odom_lidar * T_lidar_imu;

    submap->frames.push_back(frame);
    submap->odom_frames.push_back(odom_frame);
  }

  std::string line;
  while (std::getline(ifs, line)) {
    std::istringstream field(line);
    if (!(field >> token)) {
      continue;
    }
    if (token == "empty_scan_before:") {
      size_t index;
      if (field >> index && index < geometry.size()) geometry[index]->after_empty_scan = true;
    } else if (token == "endpoint_velocities_in_origin:") {
      const auto left = read_matrix<3, 1>(field);
      const auto right = read_matrix<3, 1>(field);
      if (field && left.allFinite() && right.allFinite()) {
        submap->local_endpoint_velocities = EndpointVelocities{left, right};
      } else {
        spdlog::warn("invalid local endpoint velocities in {}/data.txt", path);
      }
    } else if (token == "gravity:") {
      const auto direction = read_matrix<3, 1>(field);
      const auto covariance = read_matrix<2, 2>(field);
      if (field && direction.allFinite() && std::abs(direction.squaredNorm() - 1.0) < 1e-6 && covariance.allFinite() &&
          covariance.isApprox(covariance.transpose()) && covariance(0, 0) > 0.0 && covariance.determinant() > 0.0) {
        submap->gravity = GravityObservation{direction, covariance};
      } else {
        spdlog::warn("invalid gravity observation in {}/data.txt", path);
      }
    }
  }

  auto frame = gtsam_points::PointCloudCPU::load(path);

  if (!frame) {
    spdlog::error("failed to load frame from {}", path);
    return nullptr;
  }

  if (frame->size()) {
    const auto valid_point = [](const Eigen::Vector4d& p) { return std::abs(p.w() - 1.0) < 1e-3 && p.head<3>().allFinite(); };
    const auto valid_cov = [](const Eigen::Matrix4d& cov) {
      if (!cov.allFinite() || !cov.rightCols<1>().isZero(1e-6) || !cov.bottomRows<1>().isZero(1e-6)) {
        return false;
      }

      if (!(cov - cov.transpose()).isZero(1e-6)) {
        return false;
      }

      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
      eig.computeDirect(cov.topLeftCorner<3, 3>());
      if (eig.eigenvalues()[0] < 1e-6 || eig.eigenvalues()[2] > 1e6) {
        return false;
      }

      return true;
    };

    const bool points_corrupted = !valid_point(frame->points[0]) || !valid_point(frame->points[frame->size() - 1]);
    bool cov_corrupted = !valid_cov(frame->covs[0]) || !valid_cov(frame->covs[frame->size() - 1]) || !frame->has_covs();

    if (points_corrupted) {
      spdlog::warn("corrupted points detected in {}", path);
      size_t nonhomo_count = 0;
      for (size_t i = 0; i < frame->size(); i++) {
        nonhomo_count += std::abs(frame->points[i].w() - 1.0) > 1e-3;
        frame->points[i].w() = 1.0;
      }

      size_t nonfinite_count = 0;
      auto remove_loc = std::remove_if(frame->points_storage.begin(), frame->points_storage.end(), [](const Eigen::Vector4d& p) { return !p.allFinite(); });
      if (remove_loc != frame->points_storage.end()) {
        nonfinite_count = std::distance(remove_loc, frame->points_storage.end());
        frame->points_storage.erase(remove_loc, frame->points_storage.end());
        frame->num_points = frame->points_storage.size();
        cov_corrupted = true;
      }

      spdlog::warn("nonhomo_count={} nonfinite_count={}", nonhomo_count, nonfinite_count);
    }

    if (cov_corrupted) {
      spdlog::warn("corrupted covariances detected in {}", path);
      spdlog::warn("recomputing covariances for submap_{}", submap->id);
      frame->add_covs(gtsam_points::estimate_covariances(frame->points, frame->size()));
    }
  } else {
    spdlog::warn("no points in {}", path);
  }

  submap->frame = frame;

  return submap;
}

}  // namespace glim
