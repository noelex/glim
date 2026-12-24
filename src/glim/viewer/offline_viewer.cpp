#include <glim/viewer/offline_viewer.hpp>
#include "submap_inspector.hpp"
#include "loop_panel.hpp"
#include <gtsam/inference/Symbol.h>
#include <glim/viewer/interactive/manual_loop_close_modal.hpp>

#include <utility>
#include <boost/filesystem.hpp>
#include <gtsam_points/config.hpp>
#include <gtsam_points/optimizers/linearization_hook.hpp>
#include <gtsam_points/cuda/nonlinear_factor_set_gpu_create.hpp>
#include <glim/util/config.hpp>

#include <spdlog/spdlog.h>
#include <portable-file-dialogs.h>
#include <glk/io/ply_io.hpp>
#include <guik/recent_files.hpp>
#include <guik/progress_modal.hpp>
#include <guik/viewer/light_viewer.hpp>

namespace glim {
namespace {
struct RegistrationResult {
  std::string message;
  bool failed = false;
};
}  // namespace

OfflineViewer::OfflineViewer(const std::string& init_map_path, const std::string& export_map_path,
                             std::shared_ptr<OfflineMapCallbacks> callbacks, bool enable_optimization)
: init_map_path(init_map_path), export_map_path(export_map_path), map_callbacks(std::move(callbacks)),
  enable_optimization(enable_optimization && export_map_path.empty()) {}

OfflineViewer::~OfflineViewer() {}

void OfflineViewer::setup_ui() {
  inspector->offline = true;
  auto viewer = guik::LightViewer::instance();
  viewer->register_ui_callback("main_menu", [this, loops = std::make_shared<LoopPanel>()] { main_menu(*loops); });

  progress_modal.reset(new guik::ProgressModal("offline_viewer_progress"));

#ifdef GTSAM_POINTS_USE_CUDA
  gtsam_points::LinearizationHook::register_hook([] { return gtsam_points::create_nonlinear_factor_set_gpu(); });
#endif
}

void OfflineViewer::draw_continuous_optimization(bool graph_editing) {
  using Phase = GlobalMapping::OptimizationPhase;
  if (graph_editing && async_global_mapping) {
    async_global_mapping->set_continuous_optimization(false);
  }
  const auto phase = async_global_mapping ? async_global_mapping->optimization_phase() : Phase::STOPPED;
  bool enabled = phase != Phase::STOPPED;
  ImGui::BeginDisabled(!refinement_enabled);
  if (ImGui::Checkbox("##Cont optimize", &enabled) && async_global_mapping) {
    async_global_mapping->set_continuous_optimization(enabled);
  }
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Optimize incrementally, then check the full graph. Uncheck to stop after the current step.");
  }
  if (enabled) {
    ImGui::SameLine();
    ImGui::TextUnformatted(phase == Phase::VERIFY ? "Full check" : "Incremental");
  } else if (async_global_mapping && async_global_mapping->optimization_limit_reached()) {
    ImGui::SameLine();
    ImGui::TextColored(ImVec4(1.0f, 0.65f, 0.2f, 1.0f), "Did not converge");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("The iteration limit was reached. Check alignment and use Optimize to continue.");
  }
  ImGui::EndDisabled();
}

OverlapStatus OfflineViewer::overlap_status() const {
  return async_global_mapping ? async_global_mapping->overlap_status() : OverlapStatus{};
}

void OfflineViewer::draw_refinement_controls() {
  if (!refinement_enabled) {
    return;
  }
  if (ImGui::Button("Refine")) {
    pending_registration_action = GlobalMapping::RegistrationAction::REFINE;
  }
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Optimize with the finest active VGICP level. Keep coarse levels on pairs without fine matches.");
  }
  ImGui::SameLine();
  if (ImGui::Button("Restore coarse")) {
    pending_registration_action = GlobalMapping::RegistrationAction::RESTORE_COARSE;
  }
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Rebuild all coarser levels of existing VGICP pairs and optimize from the current poses.");
  }
  if (ImGui::GetTime() < registration_notice_until) {
    ImGui::TextDisabled("%s", registration_notice.c_str());
  }
}

void OfflineViewer::main_menu(LoopPanel& loops) {
  bool start_open_map = false || !init_map_path.empty();
  bool start_close_map = false;
  bool start_save_map = false;
  bool start_export_map = false;
  const bool graph_editing = current_graph_edit_state.load() != GraphEditState::IDLE || needs_session_merge.load();

  if (ImGui::BeginMainMenuBar()) {
    if (ImGui::BeginMenu("File")) {
      if (!async_global_mapping) {  // if a previously loaded map does not yet exist
        if (ImGui::MenuItem("Open New Map")) {
          start_open_map = true;
        }
      } else {
        if (ImGui::MenuItem("Open Additional Map", nullptr, false, !graph_editing)) {
          start_open_map = true;
        }
      }

      if (ImGui::MenuItem("Close Map")) {
        if (pfd::message("Warning", "Close the map?").result() == pfd::button::ok) {
          start_close_map = true;
        }
      }

      if (ImGui::BeginMenu("Save")) {
        const bool output_enabled = async_global_mapping && !graph_editing;
        if (ImGui::MenuItem("Save Map", nullptr, false, output_enabled && temporary_factor_count == 0)) {
          start_save_map = true;
        }
        if (temporary_factor_count && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
          ImGui::SetTooltip("Run Find overlapping submaps to remove all temporary merge constraints before saving.");
        }
        if (ImGui::MenuItem("Export Points", nullptr, false, output_enabled)) {
          start_export_map = true;
        }

        ImGui::EndMenu();
      }

      if (ImGui::MenuItem("Quit")) {
        if (pfd::message("Warning", "Quit?").result() == pfd::button::ok) {
          request_to_terminate = true;
        }
      }

      ImGui::EndMenu();
    }

    if (async_global_mapping) {
      loops.menu();
      inspector->geometry_menu();
    }
    ImGui::EndMainMenuBar();
  }

  if (async_global_mapping && !inspector->confirmed_pruning.empty()) {
    const auto ranges = std::exchange(inspector->confirmed_pruning, {});
    progress_modal->open<std::string>("prune", [this, ranges](guik::ProgressInterface& progress) {
      progress.set_title("Apply pruning");
      progress.set_maximum(1);
      progress.set_text("Validating the remaining graph");
      try {
        async_global_mapping->prune_submaps(ranges);
        progress.increment();
        return std::string();
      } catch (const std::exception& e) {
        logger->error("Pruning failed: {}", e.what());
        return std::string(e.what());
      }
    });
  }
  if (const auto result = progress_modal->run<std::string>("prune")) {
    if (result->empty()) {
      manual_loop_close_modal->clear();
      inspector->reset_pruning();
      scene_dirty = true;
    } else {
      inspector->pruning_error = *result;
    }
  }
  if (async_global_mapping && !progress_modal->is_running()) inspector->update_pruning_preview(*async_global_mapping);

  if (pending_registration_action) {
    const auto action = *pending_registration_action;
    pending_registration_action.reset();
    registration_notice_until = 0;
    progress_modal->open<RegistrationResult>("registration", [this, action](guik::ProgressInterface& progress) -> RegistrationResult {
      const bool refine = action == GlobalMapping::RegistrationAction::REFINE;
      progress.set_title(refine ? "Refine map" : "Restore coarse levels");
      progress.set_maximum(1);
      try {
        const auto report_progress = [&](int step, int total, const std::string& text) {
          progress.set_maximum(total);
          progress.set_current(step);
          progress.set_text(text);
        };
        const auto changed = async_global_mapping->change_registration_levels(action, report_progress);
        if (!changed) {
          return {refine ? "No coarse levels to remove." : "No coarse levels to restore."};
        }
        return {};
      } catch (const std::exception& e) {
        logger->error("Registration edit failed: {}", e.what());
        return {std::string("Registration edit failed. ") + e.what(), true};
      }
    });
  }
  if (const auto result = progress_modal->run<RegistrationResult>("registration")) {
    if (result->failed) {
      pfd::message("Registration", result->message, pfd::choice::ok, pfd::icon::error).result();
    } else if (!result->message.empty()) {
      registration_notice = result->message;
      registration_notice_until = ImGui::GetTime() + 5.0;
    }
  }

  // open map
  if (start_open_map) {
    logger->debug("open map");
    std::string map_path;

    guik::RecentFiles recent_files("offline_viewer_open");
    if (init_map_path.empty()) {
      map_path = pfd::select_folder("Select a dump directory", recent_files.most_recent()).result();
    } else {
      map_path = init_map_path;
      init_map_path.clear();
    }

    if (!map_path.empty()) {
      logger->debug("open map from {}", map_path);
      recent_files.push(map_path);

      const auto config_dir = map_path + "/config";
      std::string ros_config_path;
      if (!boost::filesystem::is_regular_file(config_dir + "/config.json")) {
        logger->warn("No config found in {}", map_path);
      } else if (!async_global_mapping) {
        logger->info("Use config from {}", config_dir);
        GlobalConfig::instance(config_dir, true);
      } else {
        // Import the source's extension classes without replacing the target
        // configuration that will be dumped on save.
        const Config source(config_dir + "/config.json");
        ros_config_path = config_dir + "/" + source.param<std::string>("global", "config_ros").value_or("config_ros.json");
      }

      if (ros_config_path.empty()) ros_config_path = GlobalConfig::get_config_path("config_ros");
      ExtensionModule::export_map_classes(ros_config_path, imported_shared_libs);

      // if a map is already loaded, use existing map to load new map into
      std::shared_ptr<GlobalMapping> global_mapping;
      if (async_global_mapping) {
        async_global_mapping->set_continuous_optimization(false);
        logger->info("global map already exists, loading new map into existing global map");
        global_mapping = std::dynamic_pointer_cast<GlobalMapping>(async_global_mapping->get_global_mapping());
      }

      progress_modal->open<std::shared_ptr<GlobalMapping>>("open", [this, map_path, global_mapping](guik::ProgressInterface& progress) {
        return load_map(progress, map_path, global_mapping);
      });
    }
  }
  auto open_result = progress_modal->run<std::shared_ptr<GlobalMapping>>("open");
  if (open_result) {
    if (!(*open_result)) {
      pfd::message("Error", "Failed to load map").result();
    } else {
      refinement_enabled = (*open_result)->can_refine();
      if (!async_global_mapping) {
        async_global_mapping = std::make_unique<AsyncGlobalMapping>(*open_result, 1e6);
      }
    }
  }

  // save map
  if (start_save_map) {
    if (!async_global_mapping) {
      logger->warn("No map data to save");
    } else {
      guik::RecentFiles recent_files("offline_viewer_save");
      const std::string path = pfd::select_folder("Select a directory to save the map", recent_files.most_recent()).result();
      if (!path.empty()) {
        recent_files.push(path);
        progress_modal->open<bool>("save", [this, path](guik::ProgressInterface& progress) { return save_map(progress, path); });
      }
    }
  }
  auto save_result = progress_modal->run<bool>("save");

  // export map
  if (start_export_map) {
    guik::RecentFiles recent_files("offline_viewer_export");
    const std::string path = pfd::save_file("Select the file destination", recent_files.most_recent(), {"PLY", "*.ply"}).result();
    if (!path.empty()) {
      recent_files.push(path);
      progress_modal->open<bool>("export", [this, path](guik::ProgressInterface& progress) { return export_map(progress, path); });
    }
  }
  auto export_result = progress_modal->run<bool>("export");

  // Reopen the shared progress popup on the frame after the load popup closes.
  if (async_global_mapping && !export_map_path.empty() && !open_result) {
    logger->info("Exporting map to {}", export_map_path);
    const std::string path = export_map_path;
    progress_modal->open<bool>("auto_export", [this, path](guik::ProgressInterface& progress) { return export_map(progress, path); });
    export_map_path.clear();
  }
  auto auto_export_result = progress_modal->run<bool>("auto_export");
  if (auto_export_result) {
    request_to_terminate = true;
  }

  if (async_global_mapping && !start_close_map && !request_to_terminate) {
    inspector->geometry_panel();
    const bool finding_overlaps = overlap_status().busy();
    const bool busy = finding_overlaps || graph_editing || progress_modal->is_running() ||
                      async_global_mapping->optimization_phase() != GlobalMapping::OptimizationPhase::STOPPED;
    loops.update(*async_global_mapping, inspector->graph_revision, min_overlap, busy);
    if (const auto match = loops.draw(finding_overlaps)) {
      using gtsam::symbol_shorthand::X;
      const int a = match->target, b = match->source;
      if (!busy && a < submaps.size() && b < submaps.size() && !is_unavailable_submap(a) && !is_unavailable_submap(b)) {
        manual_loop_close_modal->clear();
        manual_loop_close_modal->set_target(X(a), submaps[a]->frame, submap_poses[a]);
        manual_loop_close_modal->set_source(X(b), submaps[b]->frame, submap_poses[b], match->target_from_source);
      }
    }
  }

  // close map
  if (start_close_map) {
    if (async_global_mapping) {
      logger->info("Closing map");
      loops.reset();
      refinement_enabled = false;
      registration_notice_until = 0;
      async_global_mapping->join();
      async_global_mapping.reset();
      clear();
    } else {
      logger->warn("No map to close");
    }
  }
}

std::shared_ptr<glim::GlobalMapping> OfflineViewer::load_map(guik::ProgressInterface& progress, const std::string& path, std::shared_ptr<GlobalMapping> global_mapping) {
  progress.set_title("Load map");
  progress.set_text("Now loading");
  progress.set_maximum(1);

  if (global_mapping == nullptr) {  // if no map is loaded yet initialize new GlobalMapping
    glim::GlobalMappingParams params;
    params.offline = true;
    params.enable_optimization = enable_optimization;
    logger->info("enable_optimization={}", params.enable_optimization);
    global_mapping.reset(new glim::GlobalMapping(params));
  }

  const bool loaded = async_global_mapping ? async_global_mapping->load_additional_map(path) : global_mapping->load(path);
  if (!loaded) {
    logger->error("failed to load {}", path);
    return nullptr;
  }

  if (map_callbacks) map_callbacks->on_map_loaded(path, async_global_mapping != nullptr);
  invoke([this, recordings = global_mapping->recordings()] { inspector->set_recordings(recordings); });
  return global_mapping;
}

bool OfflineViewer::save_map(guik::ProgressInterface& progress, const std::string& path) {
  progress.set_title("Save map");
  progress.set_text("Now saving");
  try {
    if (!async_global_mapping->save(path)) return false;
    if (map_callbacks) map_callbacks->on_map_saved(path);
    return true;
  } catch (const std::exception& e) {
    logger->error("Failed to save map: {}", e.what());
    return false;
  }
}

bool OfflineViewer::export_map(guik::ProgressInterface& progress, const std::string& path) {
  progress.set_title("Export points");
  progress.set_text("Concatenating submaps");
  progress.set_maximum(3);
  progress.increment();
  const auto points = async_global_mapping->export_points();

  if (!points || !points->has_points()) {
    logger->warn("No points available for export");
    return false;
  }

  progress.set_text("Writing to file");
  progress.increment();

  glk::PLYData ply;
  ply.vertices.reserve(points->size());
  const bool has_intensities = points->has_intensities();
  if (has_intensities) {
    ply.intensities.reserve(points->size());
  }

  for (size_t i = 0; i < points->size(); ++i) {
    ply.vertices.push_back(points->points[i].head<3>().cast<float>());
    if (has_intensities) {
      ply.intensities.push_back(points->intensities[i]);
    }
  }

  return glk::save_ply_binary(path, ply);
}

}  // namespace glim
