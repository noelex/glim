#include "loop_panel.hpp"
#include "submap_navigation.hpp"

#include <algorithm>
#include <chrono>
#include <fmt/format.h>
#include <glim/mapping/async_global_mapping.hpp>
#include <guik/viewer/light_viewer.hpp>
#include <imgui.h>
#include <spdlog/spdlog.h>

namespace glim {
namespace {
template <class T>
bool ready(std::future<T>& f) {
  return f.valid() && f.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

std::string progress_label(const LoopSearch::Progress& progress) {
  if (!progress.total) return progress.stage;
  return fmt::format("{}  {} / {}", progress.stage, progress.completed, progress.total);
}

std::string percent_label(double percent) {
  if (percent == 0) return "Preparing...";
  return percent < 0.1 ? "<0.1%" : fmt::format("{:.1f}%", percent);
}

std::string span_label(SubmapRange range) {
  const auto first = "#" + std::to_string(range.first);
  return range.first == range.last ? first : first + "-" + std::to_string(range.last);
}

std::string pair_label(const MissingLoop& c) {
  if (c.kind == LoopKind::Overlapping) return span_label(c.target_range) + " / " + span_label(c.source_range);
  return "#" + std::to_string(c.source) + " -> #" + std::to_string(c.target);
}

void highlight(const LoopSnapshot& map, const MissingLoop& c, bool hovered) {
  const auto viewer = guik::viewer();
  const auto size = ImGui::GetIO().DisplaySize;
  const inspector::Projection projection{viewer->projection_matrix() * viewer->view_matrix(), {size.x, size.y}, 0};
  Eigen::Vector2f a, b;
  if (!projection.project(map.nodes[c.target].pose.translation().cast<float>(), a) ||
      !projection.project(map.nodes[c.source].pose.translation().cast<float>(), b)) return;
  auto* draw = ImGui::GetBackgroundDrawList();
  ImU32 color = IM_COL32(50, 235, 176, 255);
  if (c.kind == LoopKind::Overlapping) color = IM_COL32(83, 192, 255, 255);
  if (c.kind == LoopKind::Review) color = IM_COL32(255, 185, 65, 255);
  if (hovered) color = IM_COL32_WHITE;
  draw->AddLine({a.x(), a.y()}, {b.x(), b.y()}, color, hovered ? 3 : 2);
  for (const auto& p : {a, b}) draw->AddCircle({p.x(), p.y()}, hovered ? 14 : 9, color, 24, 2);
}
}  // namespace

LoopPanel::~LoopPanel() {
  if (job) job->cancel = true;
}

void LoopPanel::invalidate() {
  if (job) job->cancel = true;
  results.clear();
  snapshot.reset();
  error.clear();
  requested = true;
  start_after = ImGui::GetTime() + 0.35;
}

void LoopPanel::reset() {
  invalidate();
  pending = {};
  worker = {};
  job.reset();
  open = false;
  auto_open_pending = true;
}

void LoopPanel::update(AsyncGlobalMapping& mapping, std::size_t revision, float min_overlap, bool busy) {
  if (generation != revision || threshold != min_overlap || (!paused && busy)) {
    generation = revision;
    threshold = min_overlap;
    invalidate();
  }
  paused = busy;

  // Drain superseded jobs without blocking the UI or starting overlapping
  // scans. A snapshot request always goes through the mapping thread.
  try {
    if (ready(pending)) {
      auto data = pending.get();
      if (job->cancel || !data) {
        job.reset();
      } else {
        snapshot = data;
        worker = std::async(std::launch::async, [data, task = job] { return detect_missing_loops(*data, *task); });
      }
    }
    if (ready(worker)) {
      auto found = worker.get();
      if (!job->cancel) results = std::move(found);
      job.reset();
    }
    if (requested && !paused && !job && ImGui::GetTime() >= start_after) {
      requested = false;
      job = std::make_shared<LoopSearch>();
      job->min_overlap = threshold;
      pending = mapping.loop_snapshot();
    }
  } catch (const std::exception& e) {
    if (job && !job->cancel) {
      error = e.what();
      spdlog::error("Loop detection failed: {}", error);
    }
    job.reset();
  }
}

std::size_t LoopPanel::missing_count() const {
  return std::count_if(results.begin(), results.end(), [](const auto& c) { return c.kind != LoopKind::Review; });
}

void LoopPanel::menu() {
  std::string label = "Missing Loops ";
  const auto progress = job && !requested && !paused && !job->cancel ? std::optional(job->progress()) : std::nullopt;
  if (paused) label += "(paused)";
  else if (requested) label += "...";
  else if (progress) label += percent_label(progress->percent);
  else if (job) label += "(cancelling)";
  else if (!error.empty()) label += "!";
  else if (!snapshot) label += "(stopped)";
  else label += "(" + std::to_string(missing_count()) + ")";
  if (ImGui::MenuItem((label + "###loops").c_str(), nullptr, open)) {
    open = !open;
    // Respect a manual open and close even while the first scan is running.
    auto_open_pending = false;
  }
  if (ImGui::IsItemHovered()) {
    if (progress) ImGui::SetTooltip("%s", progress_label(*progress).c_str());
    else ImGui::SetTooltip("Missing loops requiring manual alignment or Find overlapping submaps");
  }
}

std::optional<MissingLoop> LoopPanel::draw(bool finding_overlaps) {
  // Only closing the map re-arms the automatic notice. Empty scans and
  // review-only results leave it pending for a later graph revision.
  const bool first_notice = auto_open_pending && missing_count() > 0;
  if (first_notice) {
    auto_open_pending = false;
    open = true;
    ImGui::SetNextWindowCollapsed(false);
  }
  if (!open) return {};
  ImGui::SetNextWindowPos(ImVec2(ImGui::GetIO().DisplaySize.x - 16, 36), ImGuiCond_FirstUseEver, ImVec2(1, 0));
  ImGui::SetNextWindowSize(ImVec2(440, 320), ImGuiCond_FirstUseEver);
  if (!ImGui::Begin("Missing Loops", &open, first_notice ? ImGuiWindowFlags_NoFocusOnAppearing : 0)) {
    ImGui::End();
    return {};
  }

  if (paused) {
    ImGui::TextDisabled("%s", finding_overlaps ? "Waiting for the overlap search to finish." : "Waiting for map edits or optimization to finish.");
  } else if (requested || job) {
    if (job && job->cancel && !requested) {
      ImGui::TextDisabled("Cancelling...");
    } else if (ImGui::Button("Cancel")) {
      invalidate();
      requested = false;
    } else if (requested) {
      ImGui::SameLine();
      ImGui::TextDisabled("Waiting to start...");
    } else {
      const auto progress = job->progress();
      ImGui::SameLine();
      ImGui::ProgressBar(progress.percent / 100.0f, ImVec2(-1, 0), percent_label(progress.percent).c_str());
      ImGui::TextWrapped("%s", progress_label(progress).c_str());
    }
  } else if (ImGui::Button("Detect Loop Closures")) {
    invalidate();
    start_after = 0;
  }
  if (!error.empty()) ImGui::TextWrapped("Detection failed. %s", error.c_str());
  if (!snapshot || job) {
    ImGui::End();
    return {};
  }

  const auto count = [&](LoopKind kind) {
    return std::count_if(results.begin(), results.end(), [kind](const auto& c) { return c.kind == kind; });
  };
  const auto manual = count(LoopKind::Manual);
  const auto overlapping = count(LoopKind::Overlapping);
  const auto review = count(LoopKind::Review);
  const auto primary = manual ? LoopKind::Manual : LoopKind::Overlapping;
  ImGui::Separator();
  if (results.empty()) ImGui::TextDisabled("No pending loop closures.");

  std::optional<MissingLoop> selected;
  const auto group = [&](LoopKind kind, const char* title, int size) {
    if (!size) return;
    const std::string header = std::string(title) + " (" + std::to_string(size) + ")###" + title;
    ImGui::SetNextItemOpen(kind == primary, first_notice ? ImGuiCond_Always : ImGuiCond_Once);
    if (!ImGui::CollapsingHeader(header.c_str())) return;
    if (kind == LoopKind::Overlapping) {
      ImGui::TextWrapped("Use Find overlapping submaps to fix.");
    }
    for (const auto& c : results) {
      if (c.kind != kind) continue;
      const auto& first = snapshot->nodes[c.target].pose;
      const auto& second = snapshot->nodes[c.source].pose;
      ImGui::PushID(c.target);
      ImGui::PushID(c.source);
      ImGui::TextUnformatted(pair_label(c).c_str());
      bool hovered = ImGui::IsItemHovered();
      ImGui::SameLine();
      if (kind == LoopKind::Overlapping) {
        ImGui::TextDisabled("%zu %s", c.pair_count, c.pair_count == 1 ? "pair" : "pairs");
      } else {
        if (ImGui::SmallButton("Align")) selected = c;
        hovered |= ImGui::IsItemHovered();
      }
      ImGui::SameLine();
      if (ImGui::SmallButton("Locate")) guik::viewer()->lookat(((first.translation() + second.translation()) * 0.5).cast<float>().eval());
      hovered |= ImGui::IsItemHovered();
      if (kind != LoopKind::Overlapping) {
        const auto corrected = first * c.target_from_source;
        const Eigen::Vector3d shift = corrected.translation() - second.translation();
        ImGui::Text("dZ %+.2f m   XY %.2f m   Inliers %.0f%%", shift.z(), shift.head<2>().norm(), 100 * c.inlier_fraction);
      }
      highlight(*snapshot, c, hovered);
      ImGui::PopID();
      ImGui::PopID();
    }
  };
  group(LoopKind::Manual, "Manual alignment required", manual);
  group(LoopKind::Overlapping, "Overlapping submaps", overlapping);
  group(LoopKind::Review, "Needs review", review);
  ImGui::End();
  return selected;
}

}  // namespace glim
