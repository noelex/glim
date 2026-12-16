#include <glim/mapping/mapping_metrics.hpp>
#include <glim/odometry/async_odometry_estimation.hpp>
#include <glim/odometry/odometry_health.hpp>

#include <algorithm>
#include <optional>
#include <spdlog/spdlog.h>
#include <glim/util/logging.hpp>

namespace glim {

AsyncOdometryEstimation::AsyncOdometryEstimation(const std::shared_ptr<OdometryEstimationBase>& odometry_estimation, bool enable_imu)
: AsyncOdometryEstimation(odometry_estimation, enable_imu, nullptr) {}

AsyncOdometryEstimation::AsyncOdometryEstimation(
  const std::shared_ptr<OdometryEstimationBase>& odometry_estimation, bool enable_imu, std::shared_ptr<OdometryHealth> health)
: odometry_estimation(odometry_estimation),
  logger(create_module_logger("odom")) {
  this->enable_imu = enable_imu;
  kill_switch = false;
  end_of_sequence = false;
  internal_frame_queue_size = 0;
  thread = std::thread([this, health] {
    if (!health) return run(nullptr);
    try {
      run(health.get());
    } catch (const std::exception& e) {
      // A failed optimizer may have modified only part of the active window.
      // Do not drain it through get_remaining_frames().
      health->fail(std::string("Odometry failed. ") + e.what());
    } catch (...) {
      health->fail("Odometry failed with an unknown exception.");
    }
  });
}

AsyncOdometryEstimation::~AsyncOdometryEstimation() {
  kill_switch = true;
  join();
}

#ifdef GLIM_USE_OPENCV
void AsyncOdometryEstimation::insert_image(const double stamp, const cv::Mat& image) {
  input_image_queue.push_back(std::make_pair(stamp, image));
}
#endif

void AsyncOdometryEstimation::insert_imu(const double stamp, const Eigen::Vector3d& linear_acc, const Eigen::Vector3d& angular_vel) {
  Eigen::Matrix<double, 7, 1> imu_data;
  imu_data << stamp, linear_acc, angular_vel;
  input_imu_queue.push_back(imu_data);
}

void AsyncOdometryEstimation::insert_frame(const PreprocessedFrame::Ptr& frame) {
  input_frame_queue.push_back(frame);
}

void AsyncOdometryEstimation::join() {
  end_of_sequence = true;
  if (thread.joinable()) {
    thread.join();
  }
}

int AsyncOdometryEstimation::workload() const {
  return input_frame_queue.size() + internal_frame_queue_size;
}

void AsyncOdometryEstimation::get_results(std::vector<EstimationFrame::ConstPtr>& estimation_results, std::vector<EstimationFrame::ConstPtr>& marginalized_frames) {
  estimation_results = output_estimation_results.get_all_and_clear();
  marginalized_frames = output_marginalized_frames.get_all_and_clear();
}

void AsyncOdometryEstimation::run(OdometryHealth* health) {
  constexpr double max_lidar_loss_sec = 1.0;
  std::optional<double> lost_since;
  bool loss_timeout = false;
  bool skipped_empty_scan = false;
  std::vector<EstimationFrame::ConstPtr> pending;
  const auto publish = [&] {
    if (health) {
      for (const auto& frame : pending) OdometryHealth::validate(*frame);
    }
    output_marginalized_frames.insert(pending);
    pending.clear();
  };
  double last_imu_time = enable_imu ? 0.0 : std::numeric_limits<double>::max();
#ifdef GLIM_USE_OPENCV
  std::deque<std::pair<double, cv::Mat>> images;
#endif
  std::deque<PreprocessedFrame::Ptr> raw_frames;

  while (!kill_switch && !loss_timeout) {
    // Only the queues drained after join() are guaranteed to contain the last IMUs.
    const bool draining = end_of_sequence.load();
    auto imu_frames = input_imu_queue.get_all_and_clear();
    auto new_raw_frames = input_frame_queue.get_all_and_clear();
    raw_frames.insert(raw_frames.end(), new_raw_frames.begin(), new_raw_frames.end());
    internal_frame_queue_size = raw_frames.size();

#ifdef GLIM_USE_OPENCV
    auto new_images = input_image_queue.get_all_and_clear();
    images.insert(images.end(), new_images.begin(), new_images.end());
#endif

    if (
#ifdef GLIM_USE_OPENCV
      images.empty() &&
#endif
      imu_frames.empty() && raw_frames.empty()) {
      if (draining) {
        break;
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }

    for (const auto& imu : imu_frames) {
      const double stamp = imu[0];
      const Eigen::Vector3d linear_acc = imu.block<3, 1>(1, 0);
      const Eigen::Vector3d angular_vel = imu.block<3, 1>(4, 0);
      odometry_estimation->insert_imu(stamp, linear_acc, angular_vel);

      last_imu_time = stamp;
    }

#ifdef GLIM_USE_OPENCV
    while (!images.empty()) {
      if (images.front().first > last_imu_time) {
        if (draining) {
          images.clear();
          break;
        }
        logger->debug("waiting for IMU data (image_time={:.6f}, last_imu_time={:.6f} |images|={})", images.front().first, last_imu_time, images.size());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        if (images.size() > 10) {
          logger->warn("waiting for IMU data (image_time={:.6f}, last_imu_time={:.6f} |images|={})", images.front().first, last_imu_time, images.size());
        }

        break;
      }

      const auto image = images.front();
      odometry_estimation->insert_image(image.first, image.second);
      images.pop_front();
    }
#endif

    while (!raw_frames.empty()) {
      if (raw_frames.front()->scan_end_time > last_imu_time) {
        if (draining) {
          logger->warn("discarding scan without IMU coverage at shutdown (scan_end={:.6f} last_imu={:.6f})",
                       raw_frames.front()->scan_end_time, last_imu_time);
          raw_frames.pop_front();
          continue;
        }
        logger->debug("waiting for IMU data (scan_end_time={:.6f}, last_imu_time={:.6f} |frames|={})", raw_frames.front()->scan_end_time, last_imu_time, raw_frames.size());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        if (raw_frames.size() > 10) {
          logger->warn("waiting for IMU data (scan_end_time={:.6f}, last_imu_time={:.6f} |frames|={})", raw_frames.front()->scan_end_time, last_imu_time, raw_frames.size());
        }

        break;
      }

      const auto frame = raw_frames.front();
      raw_frames.pop_front();
      internal_frame_queue_size = raw_frames.size();

      // Empty scans cannot initialize a target or constrain a pose. Keep the
      // IMU samples for integration through a short interruption.
      bool unsupported = health && !frame->size();
      if (unsupported) {
        skipped_empty_scan = true;
      } else {
        frame->after_empty_scan = skipped_empty_scan;
        std::vector<EstimationFrame::ConstPtr> marginalized;
        const auto start = MappingMetrics::Clock::now();
        auto state = odometry_estimation->insert_frame(frame, marginalized);
        if (state) skipped_empty_scan = false;
        MappingMetrics::on_odometry(MappingMetrics::ms(start, MappingMetrics::Clock::now()));
        if (health && state) {
          OdometryHealth::validate(*state);
          unsupported = state->custom_data.count(OdometryHealth::no_lidar_support);
        }
        output_estimation_results.push_back(state);
        pending.insert(pending.end(), marginalized.begin(), marginalized.end());
      }

      // Hold marginalized frames until recovery, even for a lag shorter
      // than the loss interval. Use scan time so replay speed is irrelevant.
      if (!unsupported) {
        lost_since.reset();
        publish();
      } else if (!lost_since) {
        lost_since = frame->stamp;
      } else if (frame->stamp - *lost_since >= max_lidar_loss_sec - 1e-6) {
        loss_timeout = true;
        health->fail("No effective LiDAR registration constraints for 1 second since " + std::to_string(*lost_since));
        break;
      }
    }
  }

  auto marginalized = odometry_estimation->get_remaining_frames();
  pending.insert(pending.end(), marginalized.begin(), marginalized.end());
  if (loss_timeout) {
    pending.erase(std::remove_if(pending.begin(), pending.end(), [&](const auto& frame) { return frame->stamp >= *lost_since; }), pending.end());
  }
  publish();
}
}  // namespace glim
