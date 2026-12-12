#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <Eigen/Eigenvalues>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_points/config.hpp>
#include <gtsam_points/factors/linear_damping_factor.hpp>
#include <gtsam_points/optimizers/levenberg_marquardt_ext.hpp>
#ifdef GTSAM_POINTS_USE_CUDA
#include <gtsam_points/cuda/nonlinear_factor_set_gpu_create.hpp>
#include <gtsam_points/optimizers/linearization_hook.hpp>
#endif

#include <glim/mapping/callbacks.hpp>
#include <glim/mapping/global_mapping.hpp>
#include <glim/mapping/graph_edit.hpp>
#include <glim/mapping/pose3_gauge_factor.hpp>
#include <glim/util/config.hpp>

namespace {
namespace fs = std::filesystem;
using gtsam::symbol_shorthand::X;

const Eigen::Vector3d down(0, 0, -1);
constexpr double radians_to_degrees = 57.29577951308232;

struct Trial {
  const char* name;
  double gravity_information;
  bool four_dof;
};

struct Observation {
  gtsam::Key key;
  gtsam::Unit3 direction;
  double variance;
};

double angle_to_down(const gtsam::Pose3& pose, const gtsam::Unit3& local_direction) {
  const Eigen::Vector3d direction = pose.rotation().rotate(local_direction.unitVector());
  return std::atan2(direction.cross(down).norm(), direction.dot(down)) * radians_to_degrees;
}

void export_result(const fs::path& input, const fs::path& output, const std::vector<glim::SubMap::Ptr>& submaps, const gtsam::Values& values) {
  fs::create_directory(output);
  fs::copy_file(input / "odom_imu.txt", output / "odom_imu.txt");

  std::ofstream trajectory(output / "traj_imu.txt");
  std::ofstream ply(output / "points.ply", std::ios::binary);
  if (!trajectory || !ply) {
    throw std::runtime_error("cannot open experiment outputs in " + output.string());
  }

  size_t point_count = 0;
  for (const auto& submap : submaps) {
    if (values.exists(X(submap->id))) {
      point_count += submap->frame->size();
    }
  }
  ply << "ply\nformat binary_little_endian 1.0\nelement vertex " << point_count << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
  trajectory << std::fixed << std::setprecision(9);

  for (const auto& submap : submaps) {
    const auto key = X(submap->id);
    if (!values.exists(key)) {
      continue;
    }
    const Eigen::Isometry3d T_world_origin(values.at<gtsam::Pose3>(key).matrix());
    const Eigen::Isometry3d T_world_from_submapping = T_world_origin * submap->T_origin_endpoint_L * submap->frames.front()->T_world_imu.inverse();
    for (const auto& frame : submap->frames) {
      const Eigen::Isometry3d pose = T_world_from_submapping * frame->T_world_imu;
      const Eigen::Quaterniond quat(pose.linear());
      trajectory << frame->stamp << ' ' << pose.translation().transpose() << ' ' << quat.coeffs().transpose() << '\n';
    }
    for (size_t i = 0; i < submap->frame->size(); ++i) {
      const Eigen::Vector3f point = (T_world_origin * submap->frame->points[i]).head<3>().cast<float>();
      ply.write(reinterpret_cast<const char*>(point.data()), 3 * sizeof(float));
    }
  }
  trajectory.close();
  ply.close();
  if (!trajectory || !ply) {
    throw std::runtime_error("failed to write experiment outputs in " + output.string());
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: glim_gravity_experiment <saved-submap-gravity-map> <new-output-directory>\n";
    return 1;
  }

  try {
    const fs::path input = argv[1];
    const fs::path output = argv[2];
    if (fs::exists(output)) {
      throw std::runtime_error("experiment output already exists: " + output.string());
    }

    glim::GlobalConfig::instance((input / "config").string());
    glim::GlobalMappingParams params;
    params.enable_optimization = false;
#ifdef GTSAM_POINTS_USE_CUDA
    if (params.enable_gpu) {
      gtsam_points::LinearizationHook::register_hook([] { return gtsam_points::create_nonlinear_factor_set_gpu(); });
    }
#endif
    glim::GlobalMapping mapping(params);
    gtsam::NonlinearFactorGraph base_graph;
    gtsam::Values initial;
    std::vector<glim::SubMap::Ptr> submaps;
    using Callbacks = glim::GlobalMappingCallbacks;
    const auto graph_slot = Callbacks::on_smoother_update.add([&](auto&, const auto& graph, const auto& values) {
      base_graph = graph;
      initial = values;
    });
    const auto submaps_slot = Callbacks::on_update_submaps.add([&](const auto& loaded) { submaps = loaded; });
    const bool loaded = mapping.load(input.string());
    Callbacks::on_smoother_update.remove(graph_slot);
    Callbacks::on_update_submaps.remove(submaps_slot);
    if (!loaded || initial.empty() || submaps.empty()) {
      throw std::runtime_error("failed to load a fixed mapping graph");
    }

    const auto anchors = glim::find_pose_gauge_anchors(base_graph);
    if (anchors.size() != 1) {
      throw std::runtime_error("offline comparison requires exactly one original pose anchor");
    }
    const auto anchor_key = anchors.front().key;
    const auto& reference = initial.at<gtsam::Pose3>(anchor_key);

    std::vector<Observation> observations;
    for (const auto& submap : submaps) {
      const auto key = X(submap->id);
      if (!submap->gravity || !initial.exists(key)) {
        continue;
      }
      const gtsam::Unit3 direction(submap->gravity->direction);
      if (angle_to_down(initial.at<gtsam::Pose3>(key), direction) >= 90.0) {
        std::cerr << "Gravity observation at submap " << submap->id << " is outside the initial down hemisphere\n";
        continue;
      }
      const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eigen(submap->gravity->covariance, Eigen::EigenvaluesOnly);
      observations.push_back({key, direction, eigen.eigenvalues().maxCoeff()});
    }
    if (observations.empty()) {
      throw std::runtime_error("no usable gravity observations in the saved submaps");
    }

    fs::create_directories(output);
    std::ofstream diagnostics(output / "gravity-residuals.csv");
    if (!diagnostics) {
      throw std::runtime_error("cannot create gravity diagnostics");
    }
    diagnostics << "trial,submap,is_anchor,sigma_deg,initial_angle_deg,optimized_angle_deg\n";
    const std::array<Trial, 7> trials{{
      {"offline-control", 0.0, false}, {"gravity-6dof", 1.0, false}, {"gravity-4dof", 1.0, true},
      {"gravity-6dof-half", 0.5, false}, {"gravity-4dof-half", 0.5, true},
      {"gravity-6dof-double", 2.0, false}, {"gravity-4dof-double", 2.0, true},
    }};

    for (const auto& trial : trials) {
      gtsam::NonlinearFactorGraph graph;
      for (const auto& factor : base_graph) {
        // Remove saved gravity constraints so each trial applies its own weight exactly once.
        if (dynamic_cast<const gtsam::Pose3AttitudeFactor*>(factor.get())) {
          continue;
        }
        const bool is_anchor = factor->keys().size() == 1 && factor->keys().front() == anchor_key &&
                               (dynamic_cast<const gtsam_points::LinearDampingFactor*>(factor.get()) ||
                                dynamic_cast<const gtsam::PriorFactor<gtsam::Pose3>*>(factor.get()));
        if (!dynamic_cast<const glim::Pose3GaugeFactor*>(factor.get()) && (!trial.four_dof || !is_anchor)) {
          graph.push_back(factor);
        }
      }
      if (trial.four_dof) {
        graph.emplace_shared<glim::Pose3GaugeFactor>(anchor_key, reference, gtsam::noiseModel::Isotropic::Precision(4, params.init_pose_damping_scale));
      } else if (anchors.front().type == glim::PoseGaugeAnchor::Type::POSITION_HEADING) {
        graph.emplace_shared<gtsam_points::LinearDampingFactor>(anchor_key, 6, params.init_pose_damping_scale);
      }
      if (trial.gravity_information > 0.0) {
        for (const auto& obs : observations) {
          const auto noise = gtsam::noiseModel::Isotropic::Variance(2, obs.variance / trial.gravity_information);
          graph.emplace_shared<gtsam::Pose3AttitudeFactor>(obs.key, gtsam::Unit3(down), noise, obs.direction);
        }
      }

      gtsam_points::LevenbergMarquardtExtParams lm_params;
      lm_params.setMaxIterations(50);
      const auto start = std::chrono::steady_clock::now();
      gtsam_points::LevenbergMarquardtOptimizerExt optimizer(graph, initial, lm_params);
      const auto result = optimizer.optimize();
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      if (!std::isfinite(optimizer.error())) {
        throw std::runtime_error(std::string(trial.name) + " returned a nonfinite objective");
      }
      export_result(input, output / trial.name, submaps, result);
      for (const auto& obs : observations) {
        const auto initial_angle = angle_to_down(initial.at<gtsam::Pose3>(obs.key), obs.direction);
        const auto final_angle = angle_to_down(result.at<gtsam::Pose3>(obs.key), obs.direction);
        const double sigma = std::sqrt(obs.variance / (trial.gravity_information > 0.0 ? trial.gravity_information : 1.0)) * radians_to_degrees;
        diagnostics << trial.name << ',' << gtsam::Symbol(obs.key).index() << ',' << (obs.key == anchor_key) << ',' << sigma << ',' << initial_angle << ','
                    << final_angle << '\n';
      }
      std::cout << trial.name << " factors=" << graph.size() << " observations=" << observations.size() << " iterations=" << optimizer.iterations()
                << " error=" << optimizer.error() << " solve_s=" << seconds << '\n';
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
