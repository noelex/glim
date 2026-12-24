#include <glim/viewer/interactive_viewer.hpp>
#include "submap_inspector.hpp"

#include <algorithm>
#include <atomic>
#include <regex>
#include <thread>
#include <spdlog/spdlog.h>
#include <glim/mapping/async_global_mapping.hpp>
#include <glim/mapping/sub_map.hpp>
#include <glim/mapping/callbacks.hpp>
#include <glim/mapping/graph_edit.hpp>
#include <glim/mapping/temporary_between_factor.hpp>
#include <glim/odometry/callbacks.hpp>
#include <glim/util/concurrent_vector.hpp>
#include <glim/util/config.hpp>
#include <glim/util/logging.hpp>
#include <glim/util/trajectory_manager.hpp>

#include <glim/viewer/interactive/manual_loop_close_modal.hpp>
#include <glim/viewer/interactive/bundle_adjustment_modal.hpp>

#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>

#include <gtsam_points/config.hpp>
#include <gtsam_points/factors/integrated_matching_cost_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/optimizers/isam2_result_ext.hpp>

#include <glk/thin_lines.hpp>
#include <glk/pointcloud_buffer.hpp>
#include <guik/spdlog_sink.hpp>
#include <guik/viewer/light_viewer.hpp>

namespace glim {
using gtsam::symbol_shorthand::X;

namespace {

class SubmapCloud final : public glk::PointCloudBuffer {
public:
  SubmapCloud(const SubMap& submap, const SubmapInspector& inspector)
  : PointCloudBuffer(submap.frame->points, submap.frame->size()), id(submap.id), inspector(inspector) {}

  void draw(glk::GLSLShader& shader) const override {
    if (!ebo_id() || !inspector.highlight_cloud(id)) return PointCloudBuffer::draw(shader);

    // Both highlight passes need the same points. Drawing the full cloud leaves
    // the partial rendering cursor and its shuffled index buffer intact.
    if (!size()) return;
    bind(shader);
    glDrawArrays(GL_POINTS, 0, size());
    unbind(shader);
  }

private:
  const int id;
  const SubmapInspector& inspector;
};

std::vector<std::tuple<InteractiveViewer::FactorType, std::uint64_t, std::uint64_t>> extract_display_factors(
  const gtsam::NonlinearFactorGraph& factors, std::size_t& temporary_count) {
  std::vector<std::tuple<InteractiveViewer::FactorType, std::uint64_t, std::uint64_t>> display_factors;

  for (const auto& factor : factors) {
    if (dynamic_cast<gtsam::BetweenFactor<gtsam::Pose3>*>(factor.get())) {
      if (dynamic_cast<const TemporaryBetweenFactor*>(factor.get())) ++temporary_count;
      display_factors.emplace_back(InteractiveViewer::FactorType::BETWEEN, factor->keys()[0], factor->keys()[1]);
    }
    if (dynamic_cast<gtsam_points::IntegratedMatchingCostFactor*>(factor.get())) {
      display_factors.emplace_back(InteractiveViewer::FactorType::MATCHING_COST, factor->keys()[0], factor->keys()[1]);
    }
#ifdef GTSAM_POINTS_USE_CUDA
    if (dynamic_cast<gtsam_points::IntegratedVGICPFactorGPU*>(factor.get())) {
      display_factors.emplace_back(InteractiveViewer::FactorType::MATCHING_COST, factor->keys()[0], factor->keys()[1]);
    }
#endif
    if (dynamic_cast<gtsam::ImuFactor*>(factor.get())) {
      display_factors.emplace_back(InteractiveViewer::FactorType::IMU, factor->keys()[0], factor->keys()[2]);
    }
  }

  return display_factors;
}

}  // namespace

InteractiveViewer::InteractiveViewer() : logger(create_module_logger("viewer")) {
  glim::Config config(glim::GlobalConfig::get_config_path("config_viewer"));

  kill_switch = false;
  request_to_terminate = false;
  request_to_clear = false;

#ifdef _OPENMP
  num_threads = omp_get_max_threads();
#else
  num_threads = 1;
#endif

  color_mode = 0;
  coord_scale = 1.0f;
  sphere_scale = 0.5f;

  draw_current = true;
  draw_traj = false;
  draw_points = true;
  draw_factors = true;
  inspector = std::make_unique<SubmapInspector>(*this);

  min_overlap = 0.2f;
  cont_optimize = false;

  needs_session_merge = false;
  current_graph_edit_state = GraphEditState::IDLE;
  session_merge_in_progress = false;
  candidate_orphaned_subgraph_count = 0;

  enable_partial_rendering = config.param("interactive_viewer", "enable_partial_rendering", false);
  partial_rendering_budget = config.param("interactive_viewer", "partial_rendering_budget", 1024);

  points_alpha = config.param("interactive_viewer", "points_alpha", 1.0);
  factors_alpha = config.param("interactive_viewer", "factors_alpha", 1.0);

  point_size = config.param("interactive_viewer", "point_size", 0.025);
  point_size_metric = config.param("interactive_viewer", "point_size_metric", false);
  point_shape_circle = config.param("interactive_viewer", "point_shape_circle", true);

  z_range = config.param("interactive_viewer", "default_z_range", Eigen::Vector2d(-2.0, 4.0)).cast<float>();

  trajectory.reset(new TrajectoryManager);

  using std::placeholders::_1;
  using std::placeholders::_2;
  using std::placeholders::_3;

  OdometryEstimationCallbacks::on_new_frame.add(std::bind(&InteractiveViewer::odometry_on_new_frame, this, _1));
  GlobalMappingCallbacks::on_insert_submap.add(std::bind(&InteractiveViewer::globalmap_on_insert_submap, this, _1));
  GlobalMappingCallbacks::on_update_submaps.add(std::bind(&InteractiveViewer::globalmap_on_update_submaps, this, _1));
  GlobalMappingCallbacks::on_smoother_update.add(std::bind(&InteractiveViewer::globalmap_on_smoother_update, this, _1, _2, _3));
  GlobalMappingCallbacks::on_smoother_update_result.add(std::bind(&InteractiveViewer::globalmap_on_smoother_update_result, this, _1, _2));
  GlobalMappingCallbacks::on_graph_edit_state_changed.add(std::bind(&InteractiveViewer::globalmap_on_graph_edit_state_changed, this, _1, _2));
  GlobalMappingCallbacks::on_candidate_graph_updated.add(std::bind(&InteractiveViewer::globalmap_on_candidate_graph_updated, this, _1));

  thread = std::thread([this] { viewer_loop(); });
}

InteractiveViewer::~InteractiveViewer() {
  kill_switch = true;
  if (thread.joinable()) {
    thread.join();
  }
}

/**
 * @brief Main viewer loop
 */
void InteractiveViewer::viewer_loop() {
  auto viewer = guik::LightViewer::instance(Eigen::Vector2i(2560, 1440));
  viewer->enable_info_buffer();
  viewer->enable_vsync();
  viewer->shader_setting().add("z_range", z_range);

  viewer->shader_setting().set_point_size(point_size);

  if (point_size_metric) {
    viewer->shader_setting().set_point_scale_metric();
  }

  if (point_shape_circle) {
    viewer->shader_setting().set_point_shape_circle();
  }

  if (enable_partial_rendering) {
    viewer->enable_partial_rendering(0.1);
    viewer->shader_setting().add("dynamic_object", 1);
  }

  viewer->register_ui_callback("selection", [this] { drawable_selection(); });
  inspector->register_ui();
  viewer->register_ui_callback("context_menu", [this] { context_menu(); });
  viewer->register_ui_callback("run_modals", [this] { run_modals(); });
  viewer->register_ui_callback("logging", guik::create_logger_ui(glim::get_ringbuffer_sink(), 0.5));

  viewer->register_drawable_filter("filter", [this](const std::string& name) {
    const auto starts_with = [](const std::string& name, const std::string& pattern) {
      return name.size() < pattern.size() ? false : std::equal(pattern.begin(), pattern.end(), name.begin());
    };

    if (!draw_current && name == "current") {
      return false;
    }

    // Each trajectory drawable spans multiple submaps. The inspector draws
    // the highlighted submap's own segment separately during isolation.
    if ((!draw_traj || inspector->isolated) && starts_with(name, "traj")) {
      return false;
    }

    if (!draw_points && starts_with(name, "submap_")) {
      return false;
    }
    if ((!draw_factors || inspector->isolated) && name == "factors") {
      return false;
    }
    for (const auto* prefix : {"submap_", "traj_"}) {
      if (starts_with(name, prefix)) {
        const int id = std::stoi(name.substr(std::char_traits<char>::length(prefix)));
        return inspector->show_drawable(id);
      }
    }
    if (name == "inspector_occluded") return draw_points && !inspector->isolated;
    return true;
  });

  manual_loop_close_modal.reset(new ManualLoopCloseModal(logger, num_threads));
  bundle_adjustment_modal.reset(new BundleAdjustmentModal);

  setup_ui();

  logger->info("Starting interactive viewer");

  while (!kill_switch) {
    if (!viewer->spin_once()) {
      request_to_terminate = true;
    }

    std::vector<std::function<void()>> tasks;
    {
      std::lock_guard<std::mutex> lock(invoke_queue_mutex);
      tasks.swap(invoke_queue);
    }
    for (const auto& task : tasks) task();
    // Batch insertion callbacks from a map load instead of rebuilding all
    // preceding point and trajectory drawables once per inserted submap.
    if (scene_dirty) update_viewer();
  }

  manual_loop_close_modal.reset();
  bundle_adjustment_modal.reset();
  guik::LightViewer::destroy();
}

/**
 * @brief Request to invoke a task on the GUI thread
 */
void InteractiveViewer::invoke(const std::function<void()>& task) {
  if (kill_switch) {
    return;
  }
  std::lock_guard<std::mutex> lock(invoke_queue_mutex);
  invoke_queue.push_back(task);
}

/**
 * @brief Drawable selection UI
 */
void InteractiveViewer::drawable_selection() {
  if (!ImGui::Begin("Selection", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::End();
    return;
  }

  const auto show_note = [](const std::string& text) {
    if (ImGui::IsItemHovered()) {
      ImGui::BeginTooltip();
      ImGui::Text("%s", text.c_str());
      ImGui::EndTooltip();
    }
    return false;
  };
  std::vector<const char*> color_modes = {"RAINBOW", "INTENSITY", "SESSION"};
  if (ImGui::Combo("ColorMode", &color_mode, color_modes.data(), color_modes.size())) {
    update_viewer();
  }
  show_note("Color mode for rendering submaps.\n- RAINBOW=Altitude encoding color\n- INTENSITY=Point intensity\n- SESSION=Session ID");

  bool visibility_changed = ImGui::Checkbox("Trajectory", &draw_traj);
  ImGui::SameLine();
  const float second_column = ImGui::GetCursorPosX();
  visibility_changed |= ImGui::Checkbox("Submaps", &draw_points);

  visibility_changed |= ImGui::Checkbox("Factors", &draw_factors);
  ImGui::SameLine(second_column);
  visibility_changed |= ImGui::Checkbox("Current scan", &draw_current);
  if (visibility_changed && enable_partial_rendering) guik::viewer()->clear_partial_rendering();

  inspector->controls();

  if (ImGui::BeginMenu("Display settings")) {
    bool do_update_viewer = false;

    do_update_viewer |= ImGui::DragFloat("coord scale", &coord_scale, 0.01f, 0.01f, 100.0f);
    show_note("Submap coordinate system maker scale.");

    do_update_viewer |= ImGui::DragFloat("sphere scale", &sphere_scale, 0.01f, 0.01f, 100.0f);
    show_note("Submap selection sphere maker scale.");

    auto viewer = guik::viewer();
    if (ImGui::Checkbox("Cumulative rendering", &enable_partial_rendering)) {
      if (enable_partial_rendering && !viewer->partial_rendering_enabled()) {
        viewer->enable_partial_rendering(1e-1);
        viewer->shader_setting().add("dynamic_object", 1);
      } else {
        viewer->disable_partial_rendering();
      }

      // Update existing submap buffers
      for (int i = 0; i < submaps.size(); i++) {
        auto found = viewer->find_drawable("submap_" + std::to_string(i));
        if (!found.first) {
          continue;
        }

        auto cb = std::dynamic_pointer_cast<const glk::PointCloudBuffer>(found.second);
        auto cloud_buffer = std::const_pointer_cast<glk::PointCloudBuffer>(cb);  // !!

        if (enable_partial_rendering) {
          cloud_buffer->enable_partial_rendering(partial_rendering_budget);
          found.first->add("dynamic_object", 0).make_transparent();
        } else {
          cloud_buffer->disable_partial_rendering();
          found.first->add("dynamic_object", 1);
        }
        inspector->style_cloud(i);
      }
    }

    ImGui::SameLine();
    ImGui::SetNextItemWidth(60);
    ImGui::DragInt("Budget", &partial_rendering_budget, 1, 1, 1000000);

    ImGui::EndMenu();

    if (do_update_viewer) {
      update_viewer();
    }
  }

  ImGui::Separator();
  const auto overlap = overlap_status();
  ImGui::BeginDisabled(overlap.busy());
  ImGui::DragFloat("Min overlap", &min_overlap, 0.01f, 0.01f, 1.0f);
  show_note("Minimum overlap ratio for finding overlapping submaps.");
  ImGui::EndDisabled();

  const GraphEditState edit_state = current_graph_edit_state.load();
  const bool merge_pending = edit_state == GraphEditState::SESSION_MERGE_PENDING || needs_session_merge.load();
  const bool graph_editing = edit_state != GraphEditState::IDLE || needs_session_merge.load();

  ImGui::BeginDisabled(overlap.busy() || merge_pending || (inspector->offline && submaps.empty()));
  if (ImGui::Button("Find overlapping submaps") || show_note("Find overlapping submaps and create matching cost factors between them.")) {
    logger->info("finding overlapping submaps...");
    GlobalMappingCallbacks::request_to_find_overlapping_submaps(min_overlap);
  }
  ImGui::EndDisabled();

  if (overlap.busy()) {
    ImGui::Text("%c %s", "|/-\\"[int(ImGui::GetTime() * 10) % 4], overlap.message.c_str());
    if (overlap.total > 0) {
      ImGui::ProgressBar(static_cast<float>(overlap.step) / overlap.total, ImVec2(-1, 6), "");
    }
  } else if (overlap.state == OverlapStatus::State::FINISHED) {
    ImGui::TextColored(ImVec4(0.5f, 0.9f, 0.65f, 1.0f), "%s", overlap.message.c_str());
  } else if (overlap.state == OverlapStatus::State::FAILED) {
    ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "Overlap search failed");
    ImGui::TextWrapped("%s", overlap.message.c_str());
  }

  if (temporary_factor_count) {
    ImGui::TextColored(ImVec4(1.0f, 0.65f, 0.2f, 1.0f), "Temporary merge constraints: %zu", temporary_factor_count);
    ImGui::TextDisabled("Run Find overlapping submaps before saving.");
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Connect the sessions through overlapping scans or manual loops. Find retries all temporary merges together.");
    }
  }

  ImGui::BeginDisabled(graph_editing);
  if (ImGui::Button("Recover graph") || show_note("Detect and fix corrupted graph.")) {
    logger->info("recovering graph...");
    GlobalMappingCallbacks::request_to_recover();
  }
  ImGui::EndDisabled();

  if (inspector->offline && !graph_editing && !submaps.empty()) {
    ImGui::Separator();
    inspector->pruning_controls();
  }

  if (edit_state == GraphEditState::SESSION_MERGE_PENDING && !submaps.empty()) {
    ImGui::Separator();

    ImGui::BeginDisabled(session_merge_in_progress);
    inspector->pruning_controls();
    ImGui::Separator();

    const bool target_empty = !has_remaining_submaps(false);
    const bool source_empty = !has_remaining_submaps(true);
    ImGui::BeginDisabled(target_empty || source_empty);
    if (ImGui::Button("Merge sessions") || show_note("Align and merge the lastly loaded session with the active graph.")) {
      begin_session_merge();
    }
    ImGui::EndDisabled();
    if (target_empty) {
      ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "Current map must retain at least one active submap.");
    } else if (source_empty) {
      ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "Incoming map must retain at least one active submap.");
    }
    ImGui::EndDisabled();
  }

  if (edit_state == GraphEditState::CANDIDATE_EDITING) {
    ImGui::Separator();
    if (candidate_orphaned_subgraph_count > 0) {
      ImGui::TextColored(ImVec4(1.0f, 0.65f, 0.0f, 1.0f), "Graph has %zu orphaned subgraph(s).", candidate_orphaned_subgraph_count);
      ImGui::TextWrapped("Add loop closures or find overlapping submaps to connect the graph.");
    } else if (!candidate_diagnostic.empty()) {
      ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "Candidate graph could not be committed.");
      ImGui::TextWrapped("%s", candidate_diagnostic.c_str());
    }
  }

  ImGui::BeginDisabled(graph_editing);
  if (ImGui::Button("Optimize")) {
    logger->info("optimizing...");
    GlobalMappingCallbacks::request_to_optimize();
  }
  if (!graph_editing) {
    show_note("Optimize the graph.");
  }

  ImGui::SameLine();
  draw_continuous_optimization(graph_editing);
  draw_refinement_controls();
  ImGui::EndDisabled();

  ImGui::End();
}

OverlapStatus InteractiveViewer::overlap_status() const {
  return {};
}

void InteractiveViewer::draw_continuous_optimization(bool graph_editing) {
  ImGui::Checkbox("##Cont optimize", &cont_optimize);
  if (graph_editing) {
    cont_optimize = false;
  } else if (cont_optimize) {
    GlobalMappingCallbacks::request_to_optimize();
  }
  if (!graph_editing && ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Continuously optimize the graph.");
  }
}

bool InteractiveViewer::is_unavailable_submap(int submap_id) const {
  return submap_id >= 0 && submap_id < unavailable_submap_mask.size() && unavailable_submap_mask[submap_id];
}

bool InteractiveViewer::is_orphaned_submap(int submap_id) const {
  return submap_id >= 0 && submap_id < orphaned_submap_mask.size() && orphaned_submap_mask[submap_id];
}

bool InteractiveViewer::is_source_submap(int submap_id) const {
  return submap_id >= 0 && submap_id < submaps.size() && !submaps.empty() && submaps[submap_id]->session_id == submaps.back()->session_id;
}

bool InteractiveViewer::has_remaining_submaps(bool source) const {
  for (const auto& submap : submaps) {
    if (is_source_submap(submap->id) == source && !is_unavailable_submap(submap->id) && !inspector->selected_for_pruning(submap->id)) {
      return true;
    }
  }
  return false;
}

void InteractiveViewer::begin_session_merge() {
  if (current_graph_edit_state != GraphEditState::SESSION_MERGE_PENDING || submaps.empty()) {
    return;
  }

  std::vector<SubMap::ConstPtr> target_submaps;
  std::vector<SubMap::ConstPtr> source_submaps;
  // Preview filters do not affect the merge. Only explicit pruning removes submaps.
  for (const auto& submap : submaps) {
    if (is_unavailable_submap(submap->id) || inspector->selected_for_pruning(submap->id)) continue;
    auto& remaining = is_source_submap(submap->id) ? source_submaps : target_submaps;
    remaining.push_back(submap);
  }

  if (target_submaps.empty() || source_submaps.empty()) {
    logger->warn("session merge requires active target and source submaps");
    return;
  }

  pending_merge_options = std::make_unique<SessionMergeOptions>();
  pending_merge_options->prune_ranges = inspector->prune_ranges();
  inspector->pruning_open = false;
  session_merge_in_progress = true;
  logger->info("aligning sessions with {} target and {} source submaps", target_submaps.size(), source_submaps.size());
  manual_loop_close_modal->set_submaps(target_submaps, source_submaps);
}

void InteractiveViewer::reset_graph_edit_ui() {
  inspector->reset_pruning();
  session_merge_in_progress = false;
  pending_merge_options.reset();
  orphaned_submap_mask.clear();
  candidate_orphaned_subgraph_count = 0;
  candidate_diagnostic.clear();
}

void InteractiveViewer::context_menu() {
  if (inspector->popup_requested) {
    ImGui::OpenPopup("context menu");
    inspector->popup_requested = false;
  }
  if (ImGui::BeginPopup("context menu")) {
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
    const PickType type = static_cast<PickType>(right_clicked_info[0]);

    if (type == PickType::FRAME) {
      const int frame_id = right_clicked_info[3];
      if (!inspector->selectable(frame_id)) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
      }
      ImGui::Text("Submap #%d", frame_id);
      if (inspector->pruning_open) {
        inspector->pruning_menu(frame_id);
      } else {
        const bool accepts_graph_factors = current_graph_edit_state.load() != GraphEditState::SESSION_MERGE_PENDING && !needs_session_merge.load();
        const bool active = accepts_graph_factors && !is_unavailable_submap(frame_id);
        if (ImGui::MenuItem("Loop begin", nullptr, manual_loop_close_modal->is_target_set(), active)) {
          manual_loop_close_modal->set_target(X(frame_id), submaps[frame_id]->frame, submap_poses[frame_id]);
        }
        if (ImGui::MenuItem("Loop end", nullptr, manual_loop_close_modal->is_source_set(), active)) {
          manual_loop_close_modal->set_source(X(frame_id), submaps[frame_id]->frame, submap_poses[frame_id]);
        }
      }
    }

    if (type == PickType::POINTS) {
      const bool accepts_graph_factors = current_graph_edit_state.load() != GraphEditState::SESSION_MERGE_PENDING && !needs_session_merge.load();
      if (ImGui::MenuItem("Bundle adjustment (Plane)", nullptr, false, accepts_graph_factors)) {
        std::vector<SubMap::ConstPtr> active;
        std::vector<Eigen::Isometry3d> poses;
        for (int i = 0; i < submaps.size(); ++i) {
          if (is_unavailable_submap(i)) continue;
          active.push_back(submaps[i]);
          poses.push_back(submap_poses[i]);
        }
        bundle_adjustment_modal->set_frames(active, poses, right_clicked_pos.cast<double>());
      }
    }

    ImGui::EndPopup();
  }
}

/**
 * @brief Run modals
 */
void InteractiveViewer::run_modals() {
  std::vector<gtsam::NonlinearFactor::shared_ptr> factors;

  auto manual_loop_close_factor = manual_loop_close_modal->run();
  const bool alignment_cancelled = manual_loop_close_modal->consume_cancelled();
  if (alignment_cancelled && session_merge_in_progress) {
    pending_merge_options.reset();
    session_merge_in_progress = false;
    logger->info("session merge alignment cancelled");
  }

  if (manual_loop_close_factor && pending_merge_options) {
    pending_merge_options->merge_factor = manual_loop_close_factor;

    GlobalMappingCallbacks::request_to_merge_sessions(*pending_merge_options);
    pending_merge_options.reset();
  } else {
    factors.push_back(manual_loop_close_factor);
  }
  factors.push_back(bundle_adjustment_modal->run());

  factors.erase(std::remove(factors.begin(), factors.end(), nullptr), factors.end());

  if (factors.size()) {
    gtsam::NonlinearFactorGraph graph;
    graph.add(factors);
    GlobalMappingCallbacks::request_to_add_graph_factors(graph);
  }
}

/**
 * @brief Update viewer
 */
void InteractiveViewer::update_viewer() {
  scene_dirty = false;
  auto viewer = guik::LightViewer::instance();

  Eigen::Vector2f auto_z_range(0.0f, 0.0f);
  for (int i = 0; i < submaps.size(); i++) {
    const auto& submap = submaps[i];
    if (is_unavailable_submap(submap->id)) {
      viewer->remove_drawable("submap_" + std::to_string(submap->id));
      continue;
    }

    const Eigen::Affine3f submap_pose = submap_poses[i].cast<float>();
    auto_z_range[0] = std::min(auto_z_range[0], submap_pose.translation().z());
    auto_z_range[1] = std::max(auto_z_range[1], submap_pose.translation().z());

    auto drawable = viewer->find_drawable("submap_" + std::to_string(submap->id));
    if (drawable.first) {
      drawable.first->add("model_matrix", submap_pose.matrix());
    } else {
      const Eigen::Vector4i info(static_cast<int>(PickType::POINTS), 0, 0, submap->id);
      auto cloud_buffer = std::make_shared<SubmapCloud>(*submap, *inspector);

      if (submap->frame->has_intensities() && submap->frame->size()) {
        // Keep the scalar attribute so changing the palette never re-uploads point colors.
        const auto* values = submap->frame->intensities;
        const auto count = submap->frame->size();
        const float scale = 1.0 / std::max(1.0e-9, *std::max_element(values, values + count));
        std::vector<float> intensities(values, values + count);
        cloud_buffer->add_colormap(intensities, scale);
      }

      auto shader_setting = guik::Rainbow(submap_pose).add("info_values", info);
      if (enable_partial_rendering) {
        cloud_buffer->enable_partial_rendering(partial_rendering_budget);
        shader_setting.add("dynamic_object", 0).make_transparent();
      }

      viewer->update_drawable("submap_" + std::to_string(submap->id), cloud_buffer, shader_setting);
    }

    inspector->style_cloud(i);
  }
  inspector->sync_highlight();
  inspector->poses_changed();

  viewer->shader_setting().add<Eigen::Vector2f>("z_range", z_range + auto_z_range);

  std::vector<Eigen::Vector3f> factor_lines;
  std::vector<Eigen::Vector4f> factor_colors;
  factor_lines.reserve(global_factors.size() * 2);
  factor_colors.reserve(global_factors.size() * 2);

  const auto get_position = [this](const gtsam::Key key) -> Eigen::Vector3d {
    gtsam::Symbol symbol(key);
    switch (symbol.chr()) {
      case 'x':
        return submap_poses[symbol.index()].translation();
      case 'e': {
        const int right = symbol.index() % 2;
        const int submap_id = (symbol.index() - right) / 2;

        const auto& submap = submaps[submap_id];
        const auto& T_origin_endpoint = right ? submap->T_origin_endpoint_R : submap->T_origin_endpoint_L;
        const Eigen::Isometry3d T_world_endpoint = submap_poses[submap_id] * T_origin_endpoint;

        return T_world_endpoint.translation();
      }
    }

    std::cout << "warning: unknown symbol " << symbol << std::endl;
    return Eigen::Vector3d(0.0, 0.0, 0.0);
  };

  const auto visible_key = [this](gtsam::Key key) {
    const gtsam::Symbol s(key);
    return inspector->visible(s.chr() == 'x' ? s.index() : s.index() / 2);
  };
  for (const auto& factor : global_factors) {
    if (!visible_key(std::get<1>(factor)) || !visible_key(std::get<2>(factor))) continue;
    FactorType type = std::get<0>(factor);
    factor_lines.push_back(get_position(std::get<1>(factor)).cast<float>());
    factor_lines.push_back(get_position(std::get<2>(factor)).cast<float>());

    Eigen::Vector4f color;
    switch (type) {
      case FactorType::MATCHING_COST:
        color = Eigen::Vector4f(0.0f, 1.0f, 0.0f, factors_alpha);
        break;
      case FactorType::BETWEEN:
        color = Eigen::Vector4f(0.0f, 0.0f, 1.0f, factors_alpha);
        break;
      case FactorType::IMU:
        color = Eigen::Vector4f(1.0f, 0.0f, 0.0f, factors_alpha);
        break;
    }

    factor_colors.push_back(color);
    factor_colors.push_back(color);
  }

  viewer->update_drawable("factors", std::make_shared<glk::ThinLines>(factor_lines, factor_colors), guik::VertexColor().set_alpha(factors_alpha).add("info_values", Eigen::Vector4i(-1, -1, -1, -1)));

  viewer->remove_drawable(std::regex("traj.*"));
  std::vector<Eigen::Vector3f> traj;
  int first = -1;
  const auto draw_segment = [&] {
    if (traj.empty()) return;
    auto line = std::make_shared<glk::ThinLines>(traj, true);
    line->set_line_width(2.0f);
    const Eigen::Vector4f color = color_mode == 2 ? inspector->color(first) : Eigen::Vector4f(0, 1, 0, 1);
    viewer->update_drawable("traj_" + std::to_string(first), line, guik::FlatColor(color).add("info_values", Eigen::Vector4i(-1, -1, -1, -1)));
    traj.clear();
  };
  for (int i = 0; i < submaps.size(); i++) {
    if (!inspector->visible(i)) {
      draw_segment();
      continue;
    }
    if (!traj.empty() && inspector->session(first) != inspector->session(i)) draw_segment();
    if (traj.empty()) first = i;
    const auto& submap = submaps[i];
    const Eigen::Isometry3d world_odom = submap_poses[i] * submap->T_origin_endpoint_L * submap->frames.front()->T_world_imu.inverse();
    for (const auto& frame : submap->frames) {
      traj.emplace_back((world_odom * frame->T_world_imu.translation()).cast<float>());
    }
  }
  draw_segment();
}

void InteractiveViewer::odometry_on_new_frame(const EstimationFrame::ConstPtr& new_frame) {
  invoke([this, new_frame] {
    auto viewer = guik::viewer();
    auto cloud_buffer = std::make_shared<glk::PointCloudBuffer>(new_frame->frame->points, new_frame->frame->size());

    trajectory->add_odom(new_frame->stamp, new_frame->T_world_sensor(), 1);
    const Eigen::Isometry3d pose = trajectory->odom2world(new_frame->T_world_sensor());
    viewer->update_drawable("current", cloud_buffer, guik::FlatOrange(pose).set_point_scale(2.0f));
  });
}

/**
 * @brief New submap insertion callback
 */
void InteractiveViewer::globalmap_on_insert_submap(const SubMap::ConstPtr& submap) {
  std::shared_ptr<Eigen::Isometry3d> pose(new Eigen::Isometry3d(submap->T_world_origin));
  invoke([this, submap, pose] {
    if (submaps.size() && submaps.back()->session_id != submap->session_id) {
      needs_session_merge = true;
    }

    trajectory->update_anchor(submap->frames[submap->frames.size() / 2]->stamp, submap->T_world_origin);

    submap_poses.push_back(*pose);
    submaps.push_back(submap);
    // Offline loads end with a full graph notification, even for a pending merge.
    if (!inspector->offline) scene_dirty = true;
  });
}

/**
 * @brief Submap pose update callback
 */
void InteractiveViewer::globalmap_on_update_submaps(const std::vector<SubMap::Ptr>& updated_submaps) {
  std::vector<Eigen::Isometry3d> poses(updated_submaps.size());
  std::transform(updated_submaps.begin(), updated_submaps.end(), poses.begin(), [](const SubMap::ConstPtr& submap) { return submap->T_world_origin; });

  invoke([this, poses] {
    ++inspector->graph_revision;
    for (int i = 0; i < std::min(submaps.size(), poses.size()); i++) {
      submap_poses[i] = poses[i];
    }
    scene_dirty = true;
  });
}

/**
 * @brief Smoother update callback
 */
void InteractiveViewer::globalmap_on_smoother_update(gtsam_points::ISAM2Ext& isam2, gtsam::NonlinearFactorGraph& new_factors, gtsam::Values& new_values) {
  if (new_factors.empty() && new_values.empty()) return;
  std::size_t temporary = 0;
  const auto inserted_factors = extract_display_factors(new_factors, temporary);
  invoke([this, inserted_factors, temporary] {
    ++inspector->graph_revision;
    temporary_factor_count += temporary;
    global_factors.insert(global_factors.end(), inserted_factors.begin(), inserted_factors.end());
    inspector->invalidate_pruning_preview();
  });
}

/**
 * @brief Smoother update result callback
 */
void InteractiveViewer::globalmap_on_smoother_update_result(gtsam_points::ISAM2Ext& isam2, const gtsam_points::ISAM2ResultExt& result) {
  const std::string text = result.to_string();
  logger->info("--- smoother_updated ---\n{}", text);
}

void InteractiveViewer::globalmap_on_graph_edit_state_changed(GraphEditState state, const std::vector<uint8_t>& pruned_mask) {
  const GraphEditState previous = current_graph_edit_state.exchange(state);
  needs_session_merge = state == GraphEditState::SESSION_MERGE_PENDING;

  invoke([this, state, previous, pruned_mask] {
    ++inspector->graph_revision;
    inspector->invalidate_pruning_preview();
    unavailable_submap_mask = pruned_mask;
    inspector->map_changed();
    if (state == GraphEditState::IDLE && previous != GraphEditState::IDLE) {
      reset_graph_edit_ui();
    } else if (state == GraphEditState::SESSION_MERGE_PENDING || state == GraphEditState::CANDIDATE_EDITING) {
      session_merge_in_progress = false;
    }
    scene_dirty = true;
  });
}

void InteractiveViewer::globalmap_on_candidate_graph_updated(const CandidateGraph& candidate) {
  std::vector<std::pair<int, Eigen::Isometry3d>> poses;
  for (const auto& value : candidate.values) {
    const gtsam::Symbol symbol(value.key);
    if (symbol.chr() == 'x') {
      poses.emplace_back(symbol.index(), Eigen::Isometry3d(value.value.cast<gtsam::Pose3>().matrix()));
    }
  }

  std::vector<int> orphaned_submap_ids;
  for (const auto key : candidate.connectivity.unreachable_pose_keys) {
    orphaned_submap_ids.push_back(gtsam::Symbol(key).index());
  }

  std::size_t temporary = 0;
  const auto factors = extract_display_factors(candidate.factors, temporary);
  const std::size_t orphaned_subgraph_count = candidate.connectivity.orphaned_subgraph_count();
  const std::string diagnostic = candidate.diagnostic;
  invoke([this, poses, orphaned_submap_ids, factors, temporary, orphaned_subgraph_count, diagnostic] {
    inspector->invalidate_pruning_preview();
    for (const auto& [id, pose] : poses) {
      submap_poses[id] = pose;
    }
    orphaned_submap_mask.assign(submaps.size(), 0);
    for (const int id : orphaned_submap_ids) {
      orphaned_submap_mask[id] = 1;
    }
    global_factors = factors;
    temporary_factor_count = temporary;
    candidate_orphaned_subgraph_count = orphaned_subgraph_count;
    candidate_diagnostic = diagnostic;
    scene_dirty = true;
  });
}

bool InteractiveViewer::ok() const {
  return !request_to_terminate;
}

void InteractiveViewer::wait() {
  while (!request_to_terminate) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  stop();
}

void InteractiveViewer::stop() {
  std::this_thread::sleep_for(std::chrono::seconds(1));

  kill_switch = true;
  if (thread.joinable()) {
    thread.join();
  }
}

void InteractiveViewer::clear() {
  std::lock_guard<std::mutex> lock(invoke_queue_mutex);
  invoke_queue.clear();

  inspector->reset();
  scene_dirty = false;
  submaps.clear();
  submap_poses.clear();
  global_factors.clear();
  temporary_factor_count = 0;
  unavailable_submap_mask.clear();
  current_graph_edit_state = GraphEditState::IDLE;
  needs_session_merge = false;
  reset_graph_edit_ui();

  guik::LightViewer::instance()->clear_drawables();
}

}  // namespace glim

extern "C" glim::ExtensionModule* create_extension_module() {
  return new glim::InteractiveViewer();
}
