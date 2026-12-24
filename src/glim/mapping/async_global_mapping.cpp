#include <glim/mapping/mapping_metrics.hpp>
#include <glim/mapping/async_global_mapping.hpp>

#include <stdexcept>
#include <spdlog/spdlog.h>

#include <glim/util/logging.hpp>
#include <glim/mapping/callbacks.hpp>

namespace glim {
using Phase = GlobalMapping::OptimizationPhase;

AsyncGlobalMapping::AsyncGlobalMapping(const std::shared_ptr<glim::GlobalMappingBase>& global_mapping, const int optimization_interval)
: global_mapping(global_mapping),
  optimization_interval(optimization_interval),
  logger(create_module_logger("global")) {
  optimize_callback_id = GlobalMappingCallbacks::request_to_optimize.add([this] {
    // The online viewer requests optimization every render frame.
    if (optimize_pending.exchange(true)) {
      return;
    }
    graph_requests.push_back([this](GlobalMappingBase& map) {
      optimize_pending = false;
      if (map.graph_edit_state() == GraphEditState::IDLE) {
        map.optimize();
      }
    });
  });
  graph_factors_callback_id = GlobalMappingCallbacks::request_to_add_graph_factors.add([this](const gtsam::NonlinearFactorGraph& factors) {
    graph_requests.push_back([factors](GlobalMappingBase& map) { map.add_graph_factors(factors); });
  });
  merge_sessions_callback_id = GlobalMappingCallbacks::request_to_merge_sessions.add([this](const SessionMergeOptions& options) {
    graph_requests.push_back([options](GlobalMappingBase& map) { map.merge_sessions(options); });
  });
  recover_callback_id = GlobalMappingCallbacks::request_to_recover.add([this] {
    graph_requests.push_back([](GlobalMappingBase& map) { map.recover_graph(); });
  });
  find_overlaps_callback_id = GlobalMappingCallbacks::request_to_find_overlapping_submaps.add([this](double min_overlap) {
    if (!(min_overlap > 0.0)) return;
    std::lock_guard<std::mutex> lock(overlap_mutex);
    if (overlap.busy()) return;
    graph_requests.push_back([this, min_overlap](GlobalMappingBase& map) { find_overlaps(map, min_overlap); });
    overlap = {OverlapStatus::State::RUNNING, "Overlap search queued"};
  });

  kill_switch = false;
  end_of_sequence = false;
  thread = std::thread([this] { run(); });
}

OverlapStatus AsyncGlobalMapping::overlap_status() const {
  std::lock_guard<std::mutex> lock(overlap_mutex);
  return overlap;
}

void AsyncGlobalMapping::find_overlaps(GlobalMappingBase& map, double min_overlap) {
  using State = OverlapStatus::State;
  const auto publish = [this](OverlapStatus status) {
    std::lock_guard<std::mutex> lock(overlap_mutex);
    overlap = std::move(status);
  };
  try {
    if (map.graph_edit_state() == GraphEditState::SESSION_MERGE_PENDING) {
      publish({State::FAILED, "Merge sessions before searching"});
      logger->warn("cannot find overlapping submaps before the pending session merge is created");
      return;
    }
    if (auto* mapping = dynamic_cast<GlobalMapping*>(&map)) {
      const auto progress = [&](int step, int total, const std::string& label) {
        publish({State::RUNNING, label, step, total});
      };
      std::size_t found = 0;
      auto previous = optimization.load();
      const auto phase = mapping->find_overlapping_submaps(min_overlap, progress, &found);
      if (phase && !previous.running()) optimization.compare_exchange_strong(previous, {*phase});
      publish({State::FINISHED, "Done. " + std::to_string(found) + (found == 1 ? " new factor found" : " new factors found")});
    } else {
      publish({State::RUNNING, "Finding overlapping submaps"});
      map.find_overlapping_submaps(min_overlap);
      publish({State::FINISHED, "Overlap search complete"});
    }
  } catch (const std::exception& e) {
    publish({State::FAILED, e.what()});
    throw;
  }
}

AsyncGlobalMapping::~AsyncGlobalMapping() {
  GlobalMappingCallbacks::request_to_optimize.remove(optimize_callback_id);
  GlobalMappingCallbacks::request_to_add_graph_factors.remove(graph_factors_callback_id);
  GlobalMappingCallbacks::request_to_merge_sessions.remove(merge_sessions_callback_id);
  GlobalMappingCallbacks::request_to_recover.remove(recover_callback_id);
  GlobalMappingCallbacks::request_to_find_overlapping_submaps.remove(find_overlaps_callback_id);

  kill_switch = true;
  join();
}

#ifdef GLIM_USE_OPENCV
void AsyncGlobalMapping::insert_image(const double stamp, const cv::Mat& image) {
  input_image_queue.push_back(std::make_pair(stamp, image));
}
#endif

void AsyncGlobalMapping::insert_imu(const double stamp, const Eigen::Vector3d& linear_acc, const Eigen::Vector3d& angular_vel) {
  Eigen::Matrix<double, 7, 1> imu_data;
  imu_data << stamp, linear_acc, angular_vel;
  input_imu_queue.push_back(imu_data);
}

void AsyncGlobalMapping::insert_submap(const SubMap::Ptr& submap) {
  MappingMetrics::on_submit(submap->id, MappingMetrics::Clock::now());
  input_submap_queue.push_back(submap);
}

void AsyncGlobalMapping::join() {
  set_continuous_optimization(false);
  end_of_sequence = true;
  if (thread.joinable()) {
    thread.join();
  }
}

void AsyncGlobalMapping::process_pending_requests() {
  std::lock_guard<std::mutex> lock(global_mapping_mutex);
  apply_graph_requests();
}

void AsyncGlobalMapping::prepare_for_inspection() {
  std::lock_guard<std::mutex> lock(global_mapping_mutex);
  apply_graph_requests();
  global_mapping->optimize();
}

bool AsyncGlobalMapping::save_snapshot(const std::string& path) {
  std::lock_guard<std::mutex> lock(global_mapping_mutex);
  return global_mapping->save_snapshot(path);
}

int AsyncGlobalMapping::workload() const {
  return input_submap_queue.size();
}

bool AsyncGlobalMapping::save(const std::string& path) {
  set_continuous_optimization(false);
  logger->info("saving to {}...", path);
  std::lock_guard<std::mutex> lock(global_mapping_mutex);
  apply_graph_requests();
  if (!global_mapping->save(path)) return false;
  logger->info("saved");
  return true;
}

gtsam_points::PointCloud::Ptr AsyncGlobalMapping::export_points() {
  std::lock_guard<std::mutex> lock(global_mapping_mutex);
  apply_graph_requests();
  logger->info("exporting points");
  return global_mapping->export_points();
}

void AsyncGlobalMapping::set_continuous_optimization(bool enabled) {
  optimization.store({enabled ? Phase::INCREMENTAL : Phase::STOPPED});
}

std::future<GraphConnectivity> AsyncGlobalMapping::preview_pruning(const std::vector<SubmapRange>& ranges) {
  auto task = std::make_shared<std::packaged_task<GraphConnectivity(GlobalMappingBase&)>>([ranges](GlobalMappingBase& map) {
    return dynamic_cast<GlobalMapping&>(map).preview_pruning(ranges);
  });
  auto result = task->get_future();
  graph_requests.push_back([task](GlobalMappingBase& map) { (*task)(map); });
  return result;
}

void AsyncGlobalMapping::prune_submaps(const std::vector<SubmapRange>& ranges) {
  set_continuous_optimization(false);
  std::lock_guard<std::mutex> lock(global_mapping_mutex);
  apply_graph_requests();
  dynamic_cast<GlobalMapping&>(*global_mapping).prune_submaps(ranges);
}

bool AsyncGlobalMapping::load_additional_map(const std::string& path) {
  set_continuous_optimization(false);
  std::lock_guard<std::mutex> lock(global_mapping_mutex);
  apply_graph_requests();
  const auto mapping = std::dynamic_pointer_cast<GlobalMapping>(global_mapping);
  return mapping && mapping->load(path);
}

std::size_t AsyncGlobalMapping::change_registration_levels(
  GlobalMapping::RegistrationAction action,
  const GlobalMapping::RefinementProgress& progress,
  bool* limit_reached) {
  if (optimization.load().running()) set_continuous_optimization(false);
  std::lock_guard<std::mutex> lock(global_mapping_mutex);
  apply_graph_requests();
  const auto mapping = std::dynamic_pointer_cast<GlobalMapping>(global_mapping);
  if (!mapping) {
    throw std::logic_error("Registration refinement requires a VGICP map");
  }
  // A failed or no-op edit leaves the previous convergence status intact.
  bool reached = false;
  if (!limit_reached) limit_reached = &reached;
  auto previous = optimization.load();
  const auto changed = mapping->change_registration_levels(action, progress, limit_reached);
  if (changed && !previous.running()) {
    optimization.compare_exchange_strong(previous, {*limit_reached ? Phase::LIMIT_REACHED : Phase::STOPPED});
  }
  return changed;
}

// Dequeue only under global_mapping_mutex, so a synchronous graph operation
// cannot overtake a request that the worker has already picked up.
void AsyncGlobalMapping::apply_graph_requests() {
  // Only process the current batch. If a request throws, later requests
  // stay queued. This is the only consumer and holds global_mapping_mutex.
  for (int remaining = graph_requests.size(); remaining > 0; --remaining) {
    auto request = graph_requests.pop();
    (*request)(*global_mapping);
  }
}

void AsyncGlobalMapping::run() {
  auto last_optimization_time = std::chrono::high_resolution_clock::now();
  const auto mapping = std::dynamic_pointer_cast<GlobalMapping>(global_mapping);

  while (!kill_switch) {
    const bool draining = end_of_sequence.load();
#ifdef GLIM_USE_OPENCV
    auto images = input_image_queue.get_all_and_clear();
#endif
    auto imu_frames = input_imu_queue.get_all_and_clear();
    auto submaps = input_submap_queue.get_all_and_clear();

    if (
#ifdef GLIM_USE_OPENCV
      images.empty() &&
#endif
      imu_frames.empty() && submaps.empty()) {
      if (draining) {
        break;
      }

      const bool periodic = std::chrono::high_resolution_clock::now() - last_optimization_time > std::chrono::seconds(optimization_interval);
      if (!graph_requests.empty() || periodic || optimization.load().running()) {
        std::lock_guard<std::mutex> lock(global_mapping_mutex);
        auto current = optimization.load();
        try {
          if (!graph_requests.empty()) {
            apply_graph_requests();
          } else if (global_mapping->graph_edit_state() != GraphEditState::IDLE) {
            set_continuous_optimization(false);
          } else if (current.running()) {
            const auto next = mapping ? mapping->optimize_continuous_step(current) : GlobalMapping::OptimizationState{};
            // Respect cancellation while the optimizer was busy.
            optimization.compare_exchange_strong(current, next);
          } else if (periodic) {
            global_mapping->optimize_incremental();
          }
        } catch (const std::exception& e) {
          logger->error("Global mapping update failed: {}", e.what());
          set_continuous_optimization(false);
        }
        last_optimization_time = std::chrono::high_resolution_clock::now();
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      continue;
    }

    std::lock_guard<std::mutex> lock(global_mapping_mutex);
    for (const auto& imu : imu_frames) {
      const double stamp = imu[0];
      const Eigen::Vector3d linear_acc = imu.block<3, 1>(1, 0);
      const Eigen::Vector3d angular_vel = imu.block<3, 1>(4, 0);
      global_mapping->insert_imu(stamp, linear_acc, angular_vel);
    }

#ifdef GLIM_USE_OPENCV
    for (const auto& image : images) {
      global_mapping->insert_image(image.first, image.second);
    }
#endif

    for (const auto& submap : submaps) {
      const auto start = MappingMetrics::Clock::now();
      global_mapping->insert_submap(submap);
      MappingMetrics::on_global(submap->id, start, MappingMetrics::Clock::now());
    }

    last_optimization_time = std::chrono::high_resolution_clock::now();
  }
}

}  // namespace glim
