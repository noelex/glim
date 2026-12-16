#pragma once

#include "submap_navigation.hpp"
#include "submap_pruning.hpp"
#include <array>
#include <future>
#include <glim/mapping/graph_edit.hpp>
#include <glim/mapping/geometry_history.hpp>
#include <string>
#include <Eigen/Geometry>
#include <imgui.h>

namespace glim {
class InteractiveViewer;
class AsyncGlobalMapping;

// Owned by the viewer and accessed only on its UI thread.
class SubmapInspector {
public:
  explicit SubmapInspector(InteractiveViewer& owner) : v(owner) {}
  void controls();
  void register_ui();
  void reset();
  void set_recordings(const std::vector<RegistrationSession>& recordings);
  void map_changed();
  void poses_changed();
  bool visible(int id) const;
  bool selectable(int id) const;
  bool show_drawable(int id) const;
  bool highlight_cloud(int id) const { return highlighted == id && !isolated; }
  int session(int id) const;
  Eigen::Vector4f color(int id) const;
  void style_cloud(int id);
  void sync_highlight();
  void geometry_menu();
  void geometry_panel();

  void pruning_controls();
  void pruning_menu(int id);
  void reset_pruning();
  void invalidate_pruning_preview();
  void update_pruning_preview(AsyncGlobalMapping& mapping);
  std::vector<SubmapRange> confirmed_pruning;
  std::string pruning_error;
  bool selected_for_pruning(int id) const;
  std::vector<SubmapRange> prune_ranges() const;
  bool pruning_open = false;

  std::size_t graph_revision = 0;
  bool offline = false;
  bool popup_requested = false;
  bool isolated = false;

private:
  static constexpr ImU32 magenta = IM_COL32(255, 0, 255, 255);
  static constexpr ImU32 hover_color = IM_COL32(60, 225, 255, 255);
  enum class Scroll { Center, Edge, Keep };
  void draw();
  void open_context(int id);
  void sync_input();
  void switch_map(int map);
  void select(int id, Scroll scroll = Scroll::Center);
  void jump(int id);
  void focus(int id);
  Eigen::Vector3f focus_position(int id) const;
  void draw_geometry(const inspector::Projection& projection) const;
  void timeline();
  void pruning_window();
  void pruning_changed();
  void single_map_pruning_controls();
  void tooltip(int id, bool candidates) const;
  void draw_markers(const inspector::Projection& projection);
  void handle_mouse(const inspector::Projection& projection);
  int point_at_cursor(Eigen::Vector3f* position = nullptr) const;
  void invalidate_hover();
  void update_highlight(int id, bool isolate);

  InteractiveViewer& v;
  GeometryHistory geometry;
  bool geometry_open = false;
  int geometry_selection = -1;
  int highlighted = -1;
  std::vector<SubmapRange> sessions;
  std::vector<int> recording;
  std::vector<bool> hidden;
  int active_map = 0;
  bool show_other = false;
  bool show_gravity = false;
  std::array<inspector::Timeline, 2> maps;
  std::array<inspector::PruningState, 2> pruning;
  std::future<GraphConnectivity> pruning_preview;
  std::size_t preview_components = 0;
  int active_submaps = 0;
  bool hide_selected_submaps = false;
  inspector::Timeline& current() { return maps[active_map]; }
  const inspector::Timeline& current() const { return maps[active_map]; }
  int hover_id = -1;
  int timeline_hover = -1;
  int pressed_id = -1;
  int pressed_button = -1;
  bool pressed_ctrl = false;
  int timeline_pressed = -1;
  float drag_offset = 0;
  std::array<char, 16> jump_input{};
  std::string message;
  double message_until = 0;
  std::vector<inspector::Marker> markers;
  inspector::Candidates candidates;
  inspector::Candidates selected_candidates;
  int camera_target = -1;
  Eigen::Vector3f camera_start = Eigen::Vector3f::Zero();
  double camera_since = 0;
};

}  // namespace glim
