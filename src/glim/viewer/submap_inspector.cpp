#include "submap_inspector.hpp"
#include "gravity_overlay.hpp"

#include <cstdio>
#include <glim/viewer/interactive_viewer.hpp>
#include <glk/colormap.hpp>
#include <glk/frame_buffer.hpp>
#include <glk/texture.hpp>
#include <guik/viewer/light_viewer.hpp>

namespace glim {
namespace {

// A second pass on the very same vertex buffer. Keep the frontmost point's ID and depth
// for picking, even where the selected cloud is visible through a different submap.
class OccludedPoints : public glk::Drawable {
public:
  explicit OccludedPoints(glk::Drawable::ConstPtr points) : points(std::move(points)) {}
  void draw(glk::GLSLShader& shader) const override {
    GLint depth_func;
    GLboolean depth_write;
    glGetIntegerv(GL_DEPTH_FUNC, &depth_func);
    glGetBooleanv(GL_DEPTH_WRITEMASK, &depth_write);
    glDepthFunc(GL_GREATER);
    glDepthMask(GL_FALSE);
    glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    points->draw(shader);
    glColorMaski(1, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(depth_write);
    glDepthFunc(depth_func);
  }

private:
  glk::Drawable::ConstPtr points;
};

// GLCanvas uses units 0 and 1 for its normal colormap and texture.
constexpr int background_unit = 2;

// Keep luma above the 0.27 gray canvas while retaining more of Turbo's hue contrast.
Eigen::Vector3f background_color(const Eigen::Vector3f& rgb) {
  const float luma = rgb.dot(Eigen::Vector3f(0.2126f, 0.7152f, 0.0722f));
  const float background_luma = 0.33f + 0.17f * luma;
  return (background_luma + 0.34f * (rgb.array() - luma)).matrix();
}

ImVec2 xy(const Eigen::Vector2f& p) {
  return {p.x(), p.y()};
}

float active_radius(const inspector::Marker& marker) {
  return std::max(7.0f, marker.radius * 1.2f);
}

}  // namespace

void SubmapInspector::register_ui() {
  auto table = glk::colormap_table(glk::COLORMAP::TURBO);
  for (auto& rgb : table) {
    const auto color = background_color(Eigen::Vector3f(rgb[0], rgb[1], rgb[2]) / 255.0f);
    for (int i = 0; i < 3; ++i) rgb[i] = std::lround(255 * color[i]);
  }
  // Share one palette across all background clouds. The callback owns it for the GL context's lifetime.
  auto palette = std::make_shared<glk::Texture>(Eigen::Vector2i(table.size(), 1), GL_RGBA, GL_RGB, GL_UNSIGNED_BYTE, table.data());
  guik::viewer()->register_ui_callback("submap_pruning", [this] { pruning_window(); });
  guik::viewer()->register_ui_callback("submap_inspector", [this, palette] {
    draw();
    if (offline) palette->bind(GL_TEXTURE0 + background_unit);
  });
}

void SubmapInspector::reset() {
  geometry = {};
  geometry_open = false;
  geometry_selection = -1;
  camera_target = highlighted = -1;
  isolated = false;
  maps = {};
  active_map = 0;
  show_other = false;
  sessions.clear();
  recording.clear();
  hidden.clear();
  markers.clear();
  message.clear();
  sync_input();
  popup_requested = false;
  v.right_clicked_info.setConstant(-1);
  invalidate_hover();
}

void SubmapInspector::set_recordings(const std::vector<RegistrationSession>& recordings) {
  sessions.clear();
  recording.assign(v.submaps.size(), 0);
  for (const auto& rec : recordings) {
    const int index = sessions.size();
    sessions.push_back(rec.range);
    for (int id = rec.range.first; id <= rec.range.last && id < recording.size(); ++id) recording[id] = index;
  }
  hidden.resize(sessions.size(), false);
  map_changed();
}

int SubmapInspector::session(int id) const {
  return id < recording.size() ? recording[id] : v.submaps[id]->session_id;
}

Eigen::Vector4f SubmapInspector::color(int id) const {
  return glk::colormapf(glk::COLORMAP::TURBO, 0.12f + 0.78f * std::fmod(session(id) * 0.618034f, 1.0f));
}

void SubmapInspector::invalidate_hover() {
  hover_id = timeline_hover = pressed_button = timeline_pressed = -1;
  candidates = {};
  selected_candidates = {};
}

void SubmapInspector::map_changed() {
  if (offline && recording.size() == v.submaps.size()) {
    geometry = analyze_geometry(v.submaps, v.unavailable_submap_mask, recording);
    geometry_selection = -1;
  }
  const int count = v.submaps.size();
  int split = count;
  if (v.current_graph_edit_state == GraphEditState::SESSION_MERGE_PENDING) {
    while (split > 0 && v.is_source_submap(split - 1)) --split;
  }
  active_submaps = count - std::count(v.unavailable_submap_mask.begin(), v.unavailable_submap_mask.end(), uint8_t{1});
  maps[0].end = split;
  maps[1].first = split;
  maps[1].end = count;
  if (split == count) {
    if (active_map == 1) maps[0] = maps[1];
    maps[0].first = 0;
    maps[0].end = count;
    active_map = 0;
    maps[1] = {};
    show_other = false;
  }
  for (auto& m : maps) {
    m.pan(m.left);
    if (!m.contains(m.selected) || v.is_unavailable_submap(m.selected)) m.selected = -1;
  }
  invalidate_hover();
  sync_input();
  if (!selectable(highlighted)) {
    isolated = false;
    highlighted = -1;
  }
  if (!selectable(camera_target)) camera_target = -1;
  v.scene_dirty = true;
}

bool SubmapInspector::visible(int id) const {
  if (id < 0 || id >= v.submaps.size() || v.is_unavailable_submap(id)) return false;
  if (hide_selected_submaps && selected_for_pruning(id)) return false;
  if (!offline) return true;
  return (show_other || current().contains(id)) && (session(id) >= hidden.size() || !hidden[session(id)]);
}

bool SubmapInspector::show_drawable(int id) const {
  return visible(id) && (!isolated || id == highlighted);
}

bool SubmapInspector::selectable(int id) const {
  return visible(id) && (!offline || current().contains(id));
}

void SubmapInspector::switch_map(int map) {
  if (active_map == map) return;
  geometry_selection = -1;
  active_map = map;
  message.clear();
  invalidate_hover();
  camera_target = -1;
  sync_input();
  focus(current().selected);
  v.scene_dirty = true;
}

void SubmapInspector::sync_input() {
  jump_input[0] = 0;
  if (current().selected >= 0) std::snprintf(jump_input.data(), jump_input.size(), "%d", current().selected);
}

void SubmapInspector::select(int id, Scroll scroll) {
  if (id >= 0 && !selectable(id)) return;
  auto& m = current();
  if (m.selected != id) {
    geometry_selection = -1;
    m.selected = id;
    selected_candidates = {};
    sync_input();
    camera_target = -1;
  }
  if (id < 0) return;
  // Selecting the same submap again recenters the camera after manual panning.
  focus(id);
  if (scroll != Scroll::Keep) m.reveal(id, scroll == Scroll::Center);
}

void SubmapInspector::jump(int id) {
  message.clear();
  const int map = maps[1].contains(id) ? 1 : 0;
  if (id < 0 || id >= v.submaps.size()) {
    message = "Valid IDs: 0 - " + std::to_string(v.submaps.size() - 1);
  } else if (v.is_unavailable_submap(id)) {
    message = "Pruned #" + std::to_string(id);
  } else if (hide_selected_submaps && selected_for_pruning(id)) {
    message = "Hidden by pruning: #" + std::to_string(id);
  }
  if (!message.empty()) {
    message_until = ImGui::GetTime() + 3;
    sync_input();
    return;
  }
  if (session(id) < hidden.size() && hidden[session(id)]) {
    hidden[session(id)] = false;
    v.scene_dirty = true;
  }
  switch_map(map);
  select(id);
}

void SubmapInspector::focus(int id) {
  if (!selectable(id)) return;
  // Explicit focus always targets the submap, even after locating a scan in it.
  geometry_selection = -1;
  auto camera = guik::viewer()->get_camera_control();
  // Recover the current orbit center (including manual panning) without changing distance or rotation.
  const Eigen::Matrix4f before = camera->view_matrix();
  camera->reset_center();
  camera->lookat(Eigen::Vector3f::Zero().eval());
  const Eigen::Matrix4f origin = camera->view_matrix();
  camera_start = before.topLeftCorner<3, 3>().transpose() * (origin - before).topRightCorner<3, 1>();
  camera->lookat(camera_start);
  camera_target = id;
  camera_since = ImGui::GetTime();
}

void SubmapInspector::poses_changed() {
  if (offline && selectable(current().selected) && camera_target < 0) {
    guik::viewer()->lookat(focus_position(current().selected));
  }
}

void SubmapInspector::controls() {
  if (!offline || v.submaps.empty()) return;
  ImGui::Checkbox("Gravity", &show_gravity);
  if (show_gravity) gravity::legend();
  if (maps[1].end > maps[1].first) {
    int map = active_map;
    if (ImGui::Combo("Map", &map, "Current map\0Incoming map\0")) switch_map(map);
    if (ImGui::Checkbox("Show other map", &show_other)) v.scene_dirty = true;
  }
  if (sessions.size() > 1 && ImGui::TreeNode("Sessions")) {
    bool changed = false;
    if (ImGui::SmallButton("Show all")) {
      std::fill(hidden.begin(), hidden.end(), false);
      changed = true;
    }
    for (int i = 0; i < sessions.size(); ++i) {
      const auto r = sessions[i];
      if (!current().contains(r.first)) continue;
      ImGui::PushID(i);
      const auto c = color(r.first);
      ImGui::ColorButton("##recording", {c.x(), c.y(), c.z(), 1}, ImGuiColorEditFlags_NoTooltip);
      ImGui::SameLine();
      bool shown = !hidden[i];
      if (ImGui::Checkbox("##shown", &shown)) {
        hidden[i] = !shown;
        changed = true;
      }
      ImGui::SameLine();
      ImGui::Text("%d  #%d - #%d", i + 1, r.first, r.last);
      ImGui::PopID();
    }
    ImGui::TreePop();
    if (changed) {
      invalidate_hover();
      if (!selectable(current().selected)) select(-1);
      v.scene_dirty = true;
    }
  }
}

void SubmapInspector::style_cloud(int id) {
  auto setting = guik::viewer()->find_drawable("submap_" + std::to_string(id)).first;
  if (!setting) return;
  Eigen::Vector4f rgba = color(id);
  rgba.w() = v.points_alpha;
  int mode = guik::ColorMode::FLAT_COLOR;
  int sampler = 0;
  const bool strong = highlight_cloud(id);
  if (strong) {
    rgba = {1, 0, 1, 1};
  } else if (v.is_orphaned_submap(id)) {
    rgba = {1, 0, 0, rgba.w()};
  } else if (selected_for_pruning(id)) {
    rgba = {1, 0.6f, 0, rgba.w()};
  } else {
    if (v.color_mode == 0) mode = guik::ColorMode::RAINBOW;
    if (v.color_mode == 1) mode = guik::ColorMode::VERTEX_COLORMAP;
    if (offline && ((highlighted >= 0 && !isolated) || !current().contains(id))) {
      // Preserve depth for the occluded pass and keep overlapping submaps at the same brightness.
      rgba.w() = 1.0f;
      sampler = background_unit;
      if (mode == guik::ColorMode::FLAT_COLOR) rgba.head<3>() = background_color(rgba.head<3>());
    }
  }
  setting->set_color(rgba).set_alpha(rgba.w()).set_point_scale(strong ? 1.6f : 1.0f);
  setting->set_color_mode(mode).add("colormap_sampler", sampler);
  if (v.enable_partial_rendering && highlighted < 0) setting->make_transparent();
}

void SubmapInspector::sync_highlight() {
  auto viewer = guik::viewer();
  viewer->clear_partial_rendering();
  viewer->remove_drawable("inspector_occluded");
  if (highlighted < 0 || isolated) return;
  auto cloud = viewer->find_drawable("submap_" + std::to_string(highlighted)).second;
  if (!cloud) return;
  auto shader = guik::FlatColor(Eigen::Vector4f(0.6f, 0.0f, 0.6f, 1.0f), v.submap_poses[highlighted].cast<float>());
  shader.set_point_scale(1.6f).make_transparent();
  viewer->update_drawable("inspector_occluded", std::make_shared<OccludedPoints>(cloud), shader);
}

void SubmapInspector::update_highlight(int id, bool isolate) {
  if (id == highlighted && isolate == isolated) return;
  const int old = highlighted;
  const bool old_dim = old >= 0 && !isolated;
  highlighted = id;
  isolated = isolate;
  if (old_dim != (id >= 0 && !isolated)) {
    for (int i = 0; i < v.submaps.size(); ++i) style_cloud(i);
  } else {
    if (old >= 0) style_cloud(old);
    if (id >= 0) style_cloud(id);
  }
  sync_highlight();
}

// Markers are drawn outside the point ID buffer. Read a small square once and unproject
// the exact pixel that supplied the nearest valid point (including the Y offset).
int SubmapInspector::point_at_cursor(Eigen::Vector3f* position) const {
  auto viewer = guik::viewer();
  const auto& io = ImGui::GetIO();
  const auto size = viewer->canvas_size();
  const int x = int(io.MousePos.x * size.x() / io.DisplaySize.x);
  const int y = size.y() - 1 - int(io.MousePos.y * size.y() / io.DisplaySize.y);
  if (x < 0 || x >= size.x() || y < 0 || y >= size.y()) return -1;
  const int left = std::max(0, x - 2), bottom = std::max(0, y - 2);
  const int width = std::min(size.x(), x + 3) - left, height = std::min(size.y(), y + 3) - bottom;
  std::array<Eigen::Vector4i, 25> ids;
  auto& fbo = *viewer->get_canvas().frame_buffer;
  fbo.bind();
  glReadBuffer(GL_COLOR_ATTACHMENT1);
  glReadPixels(left, bottom, width, height, GL_RGBA_INTEGER, GL_INT, ids.data());
  glReadBuffer(GL_COLOR_ATTACHMENT0);
  int best = -1, distance = 100;
  for (int i = 0; i < width * height; ++i) {
    if (ids[i][0] != int(InteractiveViewer::PickType::POINTS) || !selectable(ids[i][3])) continue;
    const int dx = left + i % width - x, dy = bottom + i / width - y;
    const int d = dx * dx + dy * dy;
    if (d < distance) {
      distance = d;
      best = i;
    }
  }
  if (best >= 0 && position) {
    const int px = left + best % width, py = bottom + best / width;
    float depth = 1;
    glReadPixels(px, py, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &depth);
    if (depth < 1) {
      *position = viewer->unproject({px, size.y() - py}, depth);
    } else {
      best = -1;
    }
  }
  fbo.unbind();
  return best < 0 ? -1 : ids[best][3];
}

void SubmapInspector::open_context(int id) {
  if (!selectable(id)) return;
  v.right_clicked_info = {int(InteractiveViewer::PickType::FRAME), 0, 0, id};
  popup_requested = true;
}

void SubmapInspector::handle_mouse(const inspector::Projection& projection) {
  auto& io = ImGui::GetIO();
  const Eigen::Vector2f cursor(io.MousePos.x, io.MousePos.y);
  markers.clear();
  for (int id = 0; id < v.submaps.size(); ++id) {
    if ((isolated && id != highlighted) || !selectable(id)) continue;
    inspector::Marker m;
    m.id = id;
    if (!projection.project(v.submap_poses[id].translation().cast<float>(), m.center, &m.radius)) continue;
    if ((m.center.array() < -m.radius).any() || (m.center.array() > projection.size.array() + m.radius).any()) continue;
    markers.push_back(m);
  }

  hover_id = -1;
  if (io.WantCaptureMouse || ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) || !ImGui::IsMousePosValid()) {
    pressed_button = -1;
    return;
  }
  const bool zooming = offline && io.MouseWheel != 0 && !io.KeyAlt;
  if (zooming || ImGui::IsMouseDragging(0) || ImGui::IsMouseDragging(1) || ImGui::IsMouseDragging(2)) {
    pressed_button = -1;
    candidates.cycling = false;
    camera_target = -1;
    return;
  }
  if (io.KeyCtrl) {
    candidates.cycling = false;
    if (offline) hover_id = point_at_cursor();
  } else {
    candidates.update(markers, cursor);
    if (io.KeyAlt && io.MouseWheel) {
      auto group = candidates.cycle_or_resume(io.MouseWheel > 0 ? -1 : 1, selected_candidates);
      if (group.ids.size() > 1) {
        io.MouseWheel = 0;
        if (offline) {
          select(group.current());
          selected_candidates = std::move(group);
        }
      }
    }
    hover_id = candidates.current();
  }

  for (int button = 0; button <= 1; ++button) {
    if ((button == 0 && !offline) || !ImGui::IsMouseClicked(button)) continue;
    pressed_id = hover_id;
    pressed_ctrl = io.KeyCtrl;
    pressed_button = button;
    if (button == 1 && (pressed_ctrl || pressed_id < 0)) {
      pressed_ctrl = true;
      pressed_id = point_at_cursor(&v.right_clicked_pos);
    }
  }
  if (pressed_button < 0 || !ImGui::IsMouseReleased(pressed_button)) return;
  const int button = pressed_button;
  pressed_button = -1;
  if (io.MouseDragMaxDistanceSqr[button] >= io.MouseDragThreshold * io.MouseDragThreshold) return;
  if (button == 0) {
    select(pressed_id);
    if (!pressed_ctrl && pressed_id >= 0 && candidates.current() == pressed_id) selected_candidates = candidates;
  } else if (selectable(pressed_id)) {
    if (pressed_ctrl) {
      v.right_clicked_info = {int(InteractiveViewer::PickType::POINTS), 0, 0, pressed_id};
      popup_requested = true;
    } else {
      open_context(pressed_id);
    }
  }
}

void SubmapInspector::draw_markers(const inspector::Projection& projection) {
  auto draw = ImGui::GetBackgroundDrawList();
  const bool context = popup_requested || ImGui::IsPopupOpen("context menu");
  const int target = context ? v.right_clicked_info[3] : (timeline_hover >= 0 ? timeline_hover : hover_id);
  if (v.draw_traj && highlighted >= 0 && show_drawable(highlighted)) {
    const auto& submap = v.submaps[highlighted];
    const Eigen::Isometry3d world_odom = v.submap_poses[highlighted] * submap->T_origin_endpoint_L * submap->frames.front()->T_world_imu.inverse();
    Eigen::Vector2f prev;
    bool have_prev = false;
    for (const auto& frame : submap->frames) {
      Eigen::Vector2f p;
      const bool valid = projection.project((world_odom * frame->T_world_imu.translation()).cast<float>(), p);
      if (have_prev && valid) draw->AddLine(xy(prev), xy(p), magenta, 4);
      have_prev = valid;
      if (valid) prev = p;
    }
  }

  if (geometry_selection >= 0) draw_geometry(projection);

  // Draw the metric sphere silhouettes over the cloud so neither occlusion nor tiny
  // markers prevent selection. This also leaves Ctrl-picking free of marker geometry.
  const auto draw_marker = [&](const inspector::Marker& m) {
    const auto& pose = v.submap_poses[m.id];
    const ImVec2 center = xy(m.center);
    const bool hot = target == m.id;
    const bool selected = offline && current().selected == m.id;
    const ImU32 fill = selected                          ? magenta
                       : hot                             ? IM_COL32(60, 225, 255, 150)
                       : v.is_orphaned_submap(m.id)      ? IM_COL32(255, 0, 0, 240)
                       : selected_for_pruning(m.id)      ? IM_COL32(255, 152, 0, 180)
                                                         : IM_COL32(255, 42, 42, 130);
    const float radius = hot || selected ? active_radius(m) : std::max(1.0f, m.radius);
    draw->AddCircleFilled(center, radius, fill);
    if (m.radius >= 2 || hot) {
      for (int axis = 0; axis < 3; ++axis) {
        Eigen::Vector2f endpoint;
        if (projection.project((pose.translation() + pose.linear().col(axis) * v.coord_scale).cast<float>(), endpoint)) {
          const ImU32 colors[] = {IM_COL32(255, 65, 65, 215), IM_COL32(44, 245, 85, 215), IM_COL32(80, 132, 255, 215)};
          draw->AddLine(center, xy(endpoint), colors[axis], 1.5f);
        }
      }
    }
    if (hot || selected) draw->AddCircle(center, radius + 2, selected ? IM_COL32_WHITE : hover_color, 0, 2.0f);
  };
  // Draw the active targets last even if several origins project to one pixel.
  const inspector::Marker* hot_marker = nullptr;
  const inspector::Marker* selected_marker = nullptr;
  for (const auto& m : markers) {
    if (offline && m.id == current().selected)
      selected_marker = &m;
    else if (m.id == target)
      hot_marker = &m;
    else
      draw_marker(m);
  }
  if (selected_marker) draw_marker(*selected_marker);
  if (hot_marker) draw_marker(*hot_marker);
  if (hover_id >= 0 && !context) tooltip(hover_id, !ImGui::GetIO().KeyCtrl);
}

void SubmapInspector::draw() {
  if (v.submaps.empty()) return;
  auto viewer = guik::viewer();
  auto& io = ImGui::GetIO();
  if (io.DisplaySize.x <= 0 || io.DisplaySize.y <= 0) return;
  timeline_hover = -1;
  if (offline) {
    if (current().selected >= 0 && !selectable(current().selected)) select(-1);
    if (selectable(camera_target)) {
      const float t = std::clamp(float((ImGui::GetTime() - camera_since) / 0.22), 0.0f, 1.0f);
      const Eigen::Vector3f target = focus_position(camera_target);
      viewer->lookat((camera_start + t * t * (3 - 2 * t) * (target - camera_start)).eval());
      if (t >= 1) camera_target = -1;
    }
  }

  const Eigen::Matrix4f proj = viewer->projection_matrix();
  const inspector::Projection projection{proj * viewer->view_matrix(), {io.DisplaySize.x, io.DisplaySize.y}, 0.5f * io.DisplaySize.y * std::abs(proj(1, 1)) * v.sphere_scale};
  handle_mouse(projection);
  const bool keyboard = offline && !io.WantCaptureKeyboard && !io.KeyCtrl && !io.KeyAlt && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
  auto& m = current();
  if (keyboard) {
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) select(-1);
    if (ImGui::IsKeyPressed(ImGuiKey_F, false)) focus(m.target(hover_id));
    const int direction = int(ImGui::IsKeyPressed(ImGuiKey_RightArrow)) - int(ImGui::IsKeyPressed(ImGuiKey_LeftArrow));
    if (direction) {
      const int from = m.target(hover_id >= 0 ? hover_id : highlighted);
      const int next = m.step(from, direction, [this](int id) { return selectable(id); });
      if (next >= 0) select(next, Scroll::Edge);
    }
  }
  if (offline) {
    // Draw the timeline after scene input so the selection and its label change in the same frame.
    if (m.end > m.first) timeline();
    const bool space = keyboard && ImGui::IsKeyDown(ImGuiKey_Space);
    const int hover = timeline_hover >= 0 ? timeline_hover : hover_id;
    const int target = current().target(space && isolated ? highlighted : hover);
    const int id = selectable(target) ? target : -1;
    update_highlight(id, space && id >= 0);
  }
  if (show_gravity) {
    gravity::Overlay overlay(projection);
    for (int id = 0; id < v.submaps.size(); ++id) {
      if (!show_drawable(id)) continue;
      if (auto sample = gravity::observation(*v.submaps[id])) {
        overlay.add(id, *sample, v.submap_poses[id], id == m.selected || id == hover_id || id == timeline_hover);
      }
    }
    const int arrow = overlay.draw();
    if (arrow >= 0 && hover_id < 0 && timeline_hover < 0) tooltip(arrow, false);
  }
  draw_markers(projection);
}

}  // namespace glim
