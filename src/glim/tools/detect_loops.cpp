#include <glim/mapping/global_mapping.hpp>
#include <glim/mapping/loop_detection.hpp>
#include <glim/util/config.hpp>
#include <glim/util/extension_module.hpp>
#include <chrono>
#include <iostream>
#include <unordered_set>
#include <spdlog/spdlog.h>

namespace {
std::string range_label(glim::SubmapRange range) {
  const auto first = std::to_string(range.first);
  return range.first == range.last ? first : first + "-" + std::to_string(range.last);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "Usage: detect_loops MAP_DIRECTORY [MIN_OVERLAP]\n";
    return 1;
  }
  try {
    // Older archives predate config_logging.json. Keep this inspection
    // command on stdout regardless of the archived file logging settings.
    spdlog::register_logger(spdlog::default_logger()->clone("global"));
    glim::GlobalConfig::instance(std::string(argv[1]) + "/config");
    glim::GlobalMappingParams params;
    params.enable_optimization = false;
    params.offline = true;
    glim::LoopSearch search;
    if (argc > 2) {
      std::size_t end;
      search.min_overlap = std::stod(argv[2], &end);
      if (argv[2][end] != '\0') throw std::invalid_argument("Invalid min overlap");
    }
    if (!(search.min_overlap > 0 && search.min_overlap <= 1)) throw std::invalid_argument("Invalid min overlap");
    std::unordered_set<std::string> imported;
    glim::ExtensionModule::export_map_classes(glim::GlobalConfig::get_config_path("config_ros"), imported);
    glim::GlobalMapping mapping(params);
    if (!mapping.load(argv[1])) return 1;
    const auto start = std::chrono::steady_clock::now();
    auto map = mapping.loop_snapshot();
    if (!map) throw std::runtime_error("Map is awaiting a graph edit");
    auto candidates = glim::detect_missing_loops(*map, search);
    for (const auto& c : candidates) {
      if (c.kind == glim::LoopKind::Overlapping) {
        spdlog::info("Overlapping {} / {}  {} {}  best {} -> {}", range_label(c.target_range), range_label(c.source_range),
          c.pair_count, c.pair_count == 1 ? "pair" : "pairs", c.source, c.target);
        continue;
      }
      const auto& original = map->nodes[c.source].pose;
      const auto corrected = map->nodes[c.target].pose * c.target_from_source;
      const auto shift = corrected.translation() - original.translation();
      const Eigen::Matrix3d rot = corrected.linear() * original.linear().transpose();
      spdlog::info("{} {} -> {}  XYZ [{:.2f}, {:.2f}, {:.2f}] m  yaw {:.2f} deg  inliers {:.1f}%",
        c.kind == glim::LoopKind::Manual ? "Manual" : "Review", c.source, c.target, shift.x(), shift.y(), shift.z(),
        std::atan2(rot(1, 0), rot(0, 0)) * 180.0 / M_PI, c.inlier_fraction * 100);
    }
    spdlog::info("{} {} in {:.2f} s (excluding load)", candidates.size(), candidates.size() == 1 ? "region" : "regions",
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  } catch (const std::exception& e) {
    spdlog::error("Loop detection failed: {}", e.what());
    return 1;
  }
}
