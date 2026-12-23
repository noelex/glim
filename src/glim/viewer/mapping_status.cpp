#include "mapping_status.hpp"
#include "geometry_style.hpp"

#include <cmath>
#include <numeric>
#include <fmt/format.h>
#include <glim/util/config.hpp>
#include <glim/util/trajectory_manager.hpp>
#include <glim/odometry/callbacks.hpp>
#include <glim/odometry/submap_gravity_feedback.hpp>
#include <glim/viewer/standard_viewer.hpp>
#include <guik/viewer/light_viewer.hpp>
#include <imgui.h>

namespace glim {

MappingStatus::MappingStatus(StandardViewer& owner) : viewer(owner) {
  using M = MappingMetrics;
  const Config ros(GlobalConfig::get_config_path("config_ros"));
  history.global_enabled = ros.param<bool>("glim_ros", "enable_global_mapping", true);
  if (ros.param<bool>("glim_ros", "enable_local_mapping", true)) {
    const Config local(GlobalConfig::get_config_path("config_sub_mapping"));
    gravity_enabled = local.param<bool>("sub_mapping", "enable_gravity_estimation").value_or(false);
    const Config odom(GlobalConfig::get_config_path("config_odometry"));
    feedback_enabled = odom.param<bool>("odometry_estimation", "enable_submap_gravity_feedback").value_or(true);
  }
  odom_callback = M::on_odometry.add([this](double ms) { viewer.invoke([this, ms] { history.odometry.add(ms); }); });
  geometry_callback = OdometryEstimationCallbacks::on_update_new_frame.add([this](const EstimationFrame::ConstPtr& frame) {
    if (const auto* data = frame->get_custom_data<ScanGeometry>(ScanGeometry::key)) {
      const auto* axes = frame->get_custom_data<HorizontalConstraints>(HorizontalConstraints::key);
      const auto* gravity = frame->get_custom_data<Eigen::Vector3d>(SubmapGravityFeedback::deskew_gravity_key);
      const Eigen::Vector3d down = gravity ? *gravity : -Eigen::Vector3d::UnitZ();
      const Eigen::Vector3d lidar = frame->T_world_lidar.translation();
      viewer.invoke([this, stamp = frame->stamp, scan = *data, sample = axes ? std::optional(*axes) : std::nullopt, lidar, down] {
        if (!geometry) geometry.emplace();
        geometry->update(stamp, scan);
        constraints = sample;
        degeneracy = DegeneracyOverlay::make(geometry->state(), lidar, down, constraints);
      });
    } else {
      viewer.invoke([this] {
        geometry.reset();
        constraints.reset();
        degeneracy.reset();
      });
    }
  });
  feedback_callback = M::on_feedback.add([this](bool active) { viewer.invoke([this, active] { feedback_active = active; }); });
  local_callback = M::on_local.add([this](const M::Local& sample) {
    viewer.invoke([this, sample] {
      gravity_enabled = sample.gravity_enabled;
      history.generated(sample);
    });
  });
  submit_callback = M::on_submit.add([this](int id, auto stamp) {
    viewer.invoke([this, id, stamp] { history.submitted(id, stamp); });
  });
  global_callback = M::on_global.add([this](int id, auto start, auto end) {
    viewer.invoke([this, id, start, end] { history.processed(id, start, end); });
  });
}

MappingStatus::~MappingStatus() {
  OdometryEstimationCallbacks::on_update_new_frame.remove(geometry_callback);
  MappingMetrics::on_odometry.remove(odom_callback);
  MappingMetrics::on_feedback.remove(feedback_callback);
  MappingMetrics::on_local.remove(local_callback);
  MappingMetrics::on_submit.remove(submit_callback);
  MappingMetrics::on_global.remove(global_callback);
}

const char* MappingStatus::title(State state) {
  switch (state) {
    case State::Waiting: return "Waiting for stable sensor data";
    case State::Mapping: return "Mapping";
    case State::Replay: return "Replay";
    case State::FinishingOdometry: return "Finishing odometry";
    case State::FinishingLocal: return "Finishing local mapping";
    case State::FinishingGlobal: return "Finishing global mapping";
    case State::Ready: return "Ready to save";
    case State::Optimizing: return "Optimizing...";
    case State::Saving: return "Saving...";
    case State::Saved: return "Data saved";
    case State::RecordingOnly: return "Recording saved. No map was generated.";
    case State::NoData: return "No data was recorded.";
    case State::SaveFailed: return "Save failed";
  }
  return "";
}

namespace {
constexpr ImVec4 aqua{0.31f, 0.88f, 0.96f, 1.0f};
constexpr ImVec4 green{0.39f, 0.92f, 0.64f, 1.0f};
constexpr ImVec4 amber{1.0f, 0.78f, 0.29f, 1.0f};
constexpr ImVec4 violet{0xE5 / 255.0f, 0x8A / 255.0f, 1.0f, 1.0f};

void constraint_row(const char* label, const HorizontalConstraints::Axis& axis, double full_scale) {
  const float unit = ImGui::GetFontSize();
  ImGui::BeginGroup();
  ImGui::TextUnformatted(label);
  ImGui::SameLine(6.6f * unit);
  ImGui::Text("%.1fx", axis.strength);
  ImGui::SameLine(12 * unit);
  const auto pos = ImGui::GetCursorScreenPos();
  const float width = std::max(1.0f, ImGui::GetContentRegionAvail().x);
  ImGui::Dummy({width, unit});
  // Log only the total length. The two segments retain their linear shares.
  const float filled = width * std::min(1.0, std::log1p(axis.strength) / std::log1p(full_scale));
  const float split = filled * (1.0 - axis.tangent_fraction);
  auto draw = ImGui::GetWindowDrawList();
  const auto bar = [&](float left, float right, ImVec4 color) {
    if (right > left) draw->AddRectFilled({pos.x + left, pos.y + unit * 0.2f}, {pos.x + right, pos.y + unit * 0.8f}, ImGui::ColorConvertFloat4ToU32(color));
  };
  bar(0, width, ImGui::GetStyleColorVec4(ImGuiCol_FrameBg));
  bar(0, split, aqua);
  bar(split, filled, amber);
  ImGui::EndGroup();
  if (ImGui::IsItemHovered()) {
    ImGui::BeginTooltip();
    ImGui::Text("%s horizontal axis   %.2fx per match", label, axis.strength);
    ImGui::TextDisabled("Log scale, 1x = planar tangent");
    ImGui::TextColored(aqua, "Normal  (est.)   %.1f%%", 100 * (1.0 - axis.tangent_fraction));
    ImGui::TextColored(amber, "Tangent (est.)   %.1f%%", 100 * axis.tangent_fraction);
    ImGui::EndTooltip();
  }
}

std::string elapsed(double seconds) {
  const auto t = static_cast<int64_t>(std::max(0.0, seconds));
  if (t >= 3600) return fmt::format("{}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60);
  return fmt::format("{:02}:{:02}", t / 60, t % 60);
}

void timing_details(const SubmapStats& stats) {
  if (stats.local) {
    const auto& s = *stats.local;
    ImGui::Text("Local             %.1f ms", s.local_ms);
    ImGui::Text("  Solve           %.1f ms", s.solve_ms);
    if (s.covariance_ms) ImGui::Text("  Covariance      %.1f ms", *s.covariance_ms);
    ImGui::Text("  Merge           %.1f ms", s.merge_ms);
  }
  if (stats.wait_ms) ImGui::Text("Queue wait        %.1f ms", *stats.wait_ms);
  if (stats.global_ms) ImGui::Text("Global            %.1f ms", *stats.global_ms);
}

void timing_row(const char* name, const TimingHistory& history, ImVec4 tint, const SubmapStats* stats = nullptr) {
  const auto& values = history.samples;
  const float unit = ImGui::GetFontSize();
  const auto start = ImGui::GetCursorScreenPos();
  ImGui::TextUnformatted(name);
  ImGui::SameLine(6.6f * unit);
  if (values.empty()) {
    ImGui::TextDisabled("N/A");
    return;
  }
  ImGui::Text("%.1f ms", values.back());
  ImGui::SameLine(13 * unit);
  const auto pos = ImGui::GetCursorScreenPos();
  const float width = ImGui::GetContentRegionAvail().x;
  const float max = *std::max_element(values.begin(), values.end());
  ImGui::Dummy({width, unit});
  const auto color = ImGui::ColorConvertFloat4ToU32(tint);
  auto draw = ImGui::GetWindowDrawList();
  const float dx = width / 30;
  for (size_t i = 0; i < values.size(); ++i) {
    const float x = pos.x + (30 - values.size() + i) * dx;
    const float height = std::max(1.0f, unit * values[i] / std::max(max, 0.01f));
    draw->AddRectFilled({x, pos.y + unit - height}, {x + dx - 1, pos.y + unit}, color);
  }
  if (ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect(start, {pos.x + width, pos.y + unit})) {
    ImGui::BeginTooltip();
    ImGui::Text("%s   Last %zu", name, values.size());
    ImGui::Text("Mean %.1f ms   Max %.1f ms", std::accumulate(values.begin(), values.end(), 0.0) / values.size(), max);
    if (stats) {
      ImGui::Separator();
      if (stats->local) ImGui::Text("Submap #%d", stats->local->id);
      timing_details(*stats);
    }
    ImGui::EndTooltip();
  }
}
}  // namespace

void MappingStatus::timings() {
  const auto& stats = history.stats;
  timing_row("Odometry", history.odometry, aqua);
  timing_row("Local", history.local, green, history.recent.empty() ? nullptr : &stats.at(history.recent.back().id));
  if (history.global_enabled) {
    timing_row("Global", history.global, amber, history.last_completed ? &stats.at(*history.last_completed) : nullptr);
  }
}

void MappingStatus::inclinometer() {
  ImGui::TextUnformatted("Gravity");
  if (!gravity_enabled) {
    ImGui::SameLine();
    ImGui::TextDisabled("Disabled");
    return;
  }
  const auto& recent = history.gravity_samples();
  if (recent.empty()) {
    ImGui::SameLine();
    ImGui::TextDisabled("Waiting for submap");
    return;
  }
  const auto& latest = recent.back();
  ImGui::SameLine();
  ImGui::TextDisabled("#%d", latest.id);
  const auto& last_local = history.recent.back();
  if (last_local.missing_gravity >= 3) {
    ImGui::TextColored(amber, "No gravity for %d complete submaps", last_local.missing_gravity);
  }
  const float unit = ImGui::GetFontSize();
  const float r = 3.6f * unit;
  const auto p = ImGui::GetCursorScreenPos();
  const ImVec2 c(p.x + r + 2, p.y + r + 2);
  auto draw = ImGui::GetWindowDrawList();
  const auto grid = IM_COL32(157, 182, 205, 125);
  draw->AddCircleFilled(c, r, IM_COL32(14, 23, 34, 220), 64);
  draw->AddCircle(c, r, grid, 64);
  draw->AddCircle(c, r / 2, grid, 48);
  draw->AddLine({c.x - r, c.y}, {c.x + r, c.y}, grid);
  draw->AddLine({c.x, c.y - r}, {c.x, c.y + r}, grid);
  double range = 2.0;
  for (const auto& sample : recent) {
    if (sample.estimated_down) range = std::max(range, std::ceil(gravity::tilt(*sample.estimated_down)));
    if (sample.applied_down) range = std::max(range, std::ceil(gravity::tilt(*sample.applied_down)));
    if (const auto down = history.map_down(sample.id)) range = std::max(range, std::ceil(gravity::tilt(*down)));
  }
  enum class Mark { Dot, Ring, Cross };
  for (size_t i = 0; i < recent.size(); ++i) {
    const auto mark = [&](const std::optional<Eigen::Vector3d>& down, ImVec4 color, Mark shape) {
      if (!down) return;
      const Eigen::Vector2f d = gravity::inclination(*down) * float((r - 8) / range);
      const ImVec2 pt(c.x + d.x(), c.y - d.y());
      const bool last = i + 1 == recent.size();
      color.w = last ? 1.0f : 0.1f + 0.45f * i / recent.size();
      const auto tint = ImGui::ColorConvertFloat4ToU32(color);
      if (shape == Mark::Cross) {
        const float length = last ? 8.0f : 3.0f;
        const float width = last ? 1.5f : 1.0f;
        draw->AddLine({pt.x - length, pt.y}, {pt.x + length, pt.y}, tint, width);
        draw->AddLine({pt.x, pt.y - length}, {pt.x, pt.y + length}, tint, width);
      } else if (shape == Mark::Ring) {
        draw->AddCircle(pt, last ? 5 : 2.5f, tint, 16, last ? 2.0f : 1.0f);
      } else {
        draw->AddCircleFilled(pt, last ? 3.5f : 2, tint);
      }
    };
    mark(recent[i].estimated_down, amber, Mark::Dot);
    mark(recent[i].applied_down, aqua, Mark::Ring);
    mark(history.map_down(recent[i].id), violet, Mark::Cross);
  }
  const auto map_down = history.map_down(latest.id);
  const auto delta = [](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::atan2(a.cross(b).norm(), a.dot(b)) * 180.0 / M_PI;
  };
  ImGui::Dummy({2 * r + 4, 2 * r + 4});
  if (ImGui::IsItemHovered()) {
    ImGui::BeginTooltip();
    ImGui::Text("Odometry frame  +X right, +Y up");
    ImGui::Text("Radius %.0f deg. Last %zu submaps.", range, recent.size());
    ImGui::TextColored(amber, "Dot    Submap estimate");
    ImGui::TextColored(aqua, "Ring   Gravity used by odometry at the same scan");
    if (history.global_enabled) ImGui::TextColored(violet, "Cross  Map -Z at the same scan");
    ImGui::Separator();
    ImGui::Text("Submap #%d", latest.id);
    if (last_local.id != latest.id) ImGui::TextDisabled("Local #%d is waiting for global mapping.", last_local.id);
    if (latest.estimated_down && latest.applied_down)
      ImGui::Text("Submap vs odometry     %.3f deg", delta(*latest.estimated_down, *latest.applied_down));
    if (map_down) {
      if (latest.estimated_down) ImGui::Text("Gravity residual       %.3f deg", delta(*latest.estimated_down, *map_down));
      if (latest.applied_down) ImGui::Text("Odometry vs map        %.3f deg", delta(*latest.applied_down, *map_down));
    } else if (history.global_enabled) {
      ImGui::TextDisabled("No gravity-aligned map pose for this submap yet.");
    }
    ImGui::EndTooltip();
  }
  ImGui::SameLine();
  ImGui::BeginGroup();
  const auto angle = [](const auto& down) { return down ? fmt::format("{:.2f} deg", gravity::tilt(*down)) : "N/A"; };
  ImGui::TextColored(amber, "Submap   %s", angle(latest.estimated_down).c_str());
  ImGui::TextColored(aqua, "Odometry %s", angle(latest.applied_down).c_str());
  if (history.global_enabled) ImGui::TextColored(violet, "Map      %s", angle(map_down).c_str());
  if (latest.estimated_down && latest.applied_down) {
    ImGui::Text("Delta    %.2f deg", delta(*latest.estimated_down, *latest.applied_down));
  } else ImGui::TextDisabled("Delta    N/A");
  if (latest.imu_coverage) ImGui::Text("IMU      %.1f%%", 100 * *latest.imu_coverage);
  else ImGui::TextDisabled("IMU      N/A");
  ImGui::Text("Feedback %s", !feedback_enabled ? "Disabled" : feedback_active ? "Active" : "Holding");
  ImGui::EndGroup();
}

std::optional<DegeneracyOverlay> DegeneracyOverlay::make(
  GeometryState state,
  const Eigen::Vector3d& lidar,
  const Eigen::Vector3d& down,
  const std::optional<HorizontalConstraints>& constraints) {
  if (state != GeometryState::Single && state != GeometryState::Dual) return std::nullopt;
  if (!lidar.allFinite() || !down.allFinite() || down.squaredNorm() < 1e-12) return std::nullopt;

  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = lidar;
  // The VGICP eigenvector already includes sensor attitude. Only undo the
  // gravity leveling used for this scan, never rotate by the LiDAR yaw again.
  pose.linear() = Eigen::Quaterniond::FromTwoVectors(down, -Eigen::Vector3d::UnitZ()).conjugate().toRotationMatrix();
  if (state == GeometryState::Single) {
    if (!constraints || constraints->strong.strength <= constraints->weak.strength) return std::nullopt;
    const auto& axis = constraints->weak_direction;
    if (!axis.allFinite() || axis.squaredNorm() < 1e-12) return std::nullopt;
    pose.rotate(Eigen::AngleAxisd(std::atan2(axis.y(), axis.x()), Eigen::Vector3d::UnitZ()));
  }
  return DegeneracyOverlay{state, pose};
}

void DegeneracyOverlay::draw(const inspector::Projection& projection, const Eigen::Isometry3d& map_from_odom) const {
  const Eigen::Isometry3f pose = (map_from_odom * odom_from_marker).cast<float>();
  Eigen::Vector2f center;
  if (!projection.project(pose.translation(), center) || (center.array() < 0).any() || (center.array() >= projection.size.array()).any()) return;

  auto* draw = ImGui::GetBackgroundDrawList();
  const auto tint = ImGui::ColorConvertFloat4ToU32(geometry_color(state));
  const auto shadow = IM_COL32(0, 0, 0, 200);
  const auto segment = [&](float x0, float y0, float x1, float y1) {
    Eigen::Vector2f a, b;
    if (!projection.project(pose * Eigen::Vector3f(x0, y0, 0), a) || !projection.project(pose * Eigen::Vector3f(x1, y1, 0), b)) return;
    draw->AddLine({a.x(), a.y()}, {b.x(), b.y()}, shadow, 5);
    draw->AddLine({a.x(), a.y()}, {b.x(), b.y()}, tint, 3);
  };
  if (state == GeometryState::Single) {
    constexpr float length = 2.5f;
    Eigen::Vector2f tip;
    if (projection.project(pose * Eigen::Vector3f(length, 0, 0), tip) && (tip - center).norm() < 4) {
      // Viewed end-on, the transverse caps alone would indicate the wrong axis.
      draw->AddCircleFilled({center.x(), center.y()}, 5, shadow);
      draw->AddCircleFilled({center.x(), center.y()}, 3, tint);
      return;
    }
    for (float sign : {-1.0f, 1.0f}) {
      for (int i = 0; i < 8; ++i) {
        const float end = sign * (length - i * 0.3f);
        segment(end - sign * 0.2f, 0, end, 0);
      }
      segment(sign * length, -0.16f, sign * length, 0.16f);
    }
  } else {
    constexpr float radius = 1.5f;
    for (int i = 0; i < 24; ++i) {
      const float a = i * (2 * M_PI / 24);
      const float b = a + 0.65f * (2 * M_PI / 24);
      segment(radius * std::cos(a), radius * std::sin(a), radius * std::cos(b), radius * std::sin(b));
    }
  }
}

void MappingStatus::arrows() {
  auto window = guik::LightViewer::instance();
  const auto size = ImGui::GetIO().DisplaySize;
  if (size.x <= 0 || size.y <= 0) return;
  gravity::Overlay overlay({window->projection_matrix() * window->view_matrix(), {size.x, size.y}, 0});
  for (const auto& [id, stats] : history.stats) {
    if (stats.observation) overlay.add(id, *stats.observation, stats.pose);
  }
  const int hot = overlay.draw();
  if (hot < 0) return;
  const auto& stats = history.stats.at(hot);
  ImGui::BeginTooltip();
  ImGui::Text("Submap #%d", hot);
  gravity::details(*stats.observation, stats.pose.linear());
  if (stats.local && stats.local->imu_coverage) ImGui::Text("IMU coverage      %.1f%%", 100 * *stats.local->imu_coverage);
  ImGui::Separator();
  timing_details(stats);
  ImGui::EndTooltip();
}

void MappingStatus::draw(State state, bool show_submaps) {
  const float unit = ImGui::GetFontSize();
  const auto size = ImGui::GetIO().DisplaySize;
  const bool monitor = geometry && (state == State::Mapping || state == State::Replay) && viewer.stop_reason.empty();
  if (monitor && geometry->state() != GeometryState::Normal) {
    const auto color = geometry_color(geometry->state());
    ImGui::SetNextWindowPos({size.x * 0.5f, unit * 0.6f}, ImGuiCond_Always, {0.5f, 0});
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.09f, 0.10f, 0.12f, 0.95f));
    ImGui::PushStyleColor(ImGuiCol_Border, color);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {unit, 0.6f * unit});
    ImGui::Begin("##geometry_warning", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoInputs |
                   ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing);
    ImGui::TextColored(color, "%s   |   %.1f s", geometry_label(geometry->state()), geometry->duration());
    ImGui::End();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
  }
  ImGui::SetNextWindowPos({size.x - unit, 2 * unit}, ImGuiCond_Always, {1, 0});
  ImGui::SetNextWindowSizeConstraints({21 * unit, 0}, {FLT_MAX, std::max(10 * unit, size.y - 3 * unit)});
  ImGui::SetNextWindowBgAlpha(0.89f);
  if (ImGui::Begin("Mapping Status", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
    const bool paused = state == State::Replay && playback.paused;
    ImGui::TextColored(paused ? amber : green, "%s", paused ? "Paused" : title(state));
    if (state == State::Replay) {
      if (playback.speed > 0) {
        ImGui::SameLine(15 * unit);
        ImGui::Text("%.2fx", playback.speed);
      }
      const auto t = elapsed(playback.elapsed);
      if (playback.duration > 0) {
        const auto fraction = std::clamp(playback.elapsed / playback.duration, 0.0, 1.0);
        const auto label = fmt::format("{} / {}   {:.0f}%", t, elapsed(playback.duration), fraction * 100);
        ImGui::ProgressBar(fraction, {-1, 0}, label.c_str());
      } else ImGui::Text("Elapsed   %s", t.c_str());
    }
    if (state == State::Ready) ImGui::TextDisabled("Close viewer to save");
    if (monitor) {
      ImGui::TextUnformatted("Geometry");
      ImGui::SameLine();
      ImGui::TextColored(geometry_color(geometry->state()), "%s", geometry_label(geometry->state()));
      if (constraints) {
        constraint_row("Strong", constraints->strong, constraints->full_scale);
        constraint_row("Weak", constraints->weak, constraints->full_scale);
      } else {
        ImGui::TextDisabled("Strong     N/A");
        ImGui::TextDisabled("Weak       N/A");
      }
      ImGui::Checkbox("Degeneracy overlay", &show_degeneracy);
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Yellow dashes mark the weak axis. A red ring indicates dual-axis degeneracy.");
    }
    if (viewer.capacity) {
      ImGui::Separator();
      viewer.mapping_capacity_ui();
    }
    if (state != State::Waiting) {
      ImGui::Separator();
      if (history.global_enabled) {
        const auto pending = history.pending.size();
        const auto total = history.completed + pending;
        ImGui::Text("Submaps    %zu / %zu    (+%zu)", history.completed, total, pending);
        if (state == State::FinishingGlobal && total > 0) ImGui::ProgressBar(float(history.completed) / total, {-1, 0});
        const double age = history.age(MappingMetrics::Clock::now());
        const bool delayed = state == State::Mapping && age > 10;
        ImGui::TextColored(delayed ? amber : ImGui::GetStyleColorVec4(ImGuiCol_Text), "Backlog    %.1f s%s", age, delayed ? "   Delayed" : "");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Age of the oldest unfinished submap, including work in progress.");
      }
      timings();
      ImGui::Separator();
      inclinometer();
      if (history.global_enabled) {
        ImGui::Checkbox("Gravity arrows", &show_gravity);
        if (show_gravity) gravity::legend();
      }
    }
  }
  ImGui::End();
  if (show_gravity && show_submaps) arrows();
  if (monitor && show_degeneracy && degeneracy && size.x > 0 && size.y > 0) {
    const auto window = guik::LightViewer::instance();
    degeneracy->draw({window->projection_matrix() * window->view_matrix(), {size.x, size.y}, 0}, viewer.trajectory->get_T_world_odom());
  }
}

}  // namespace glim
