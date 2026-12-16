#include <glim/util/extension_module.hpp>

#include <boost/filesystem.hpp>
#include <spdlog/spdlog.h>
#include <glim/util/config.hpp>
#include <glim/util/load_module.hpp>

namespace glim {

std::shared_ptr<ExtensionModule> ExtensionModule::load_module(const std::string& so_name) {
  return load_module_from_so<ExtensionModule>(so_name, "create_extension_module");
}

void ExtensionModule::export_classes(const std::string& so_name) {
  open_so(so_name);
}

void ExtensionModule::export_map_classes(const std::string& ros_config_path, std::unordered_set<std::string>& imported) {
  if (!boost::filesystem::is_regular_file(ros_config_path)) return;
  const Config config(ros_config_path);
  for (const auto& name : config.param<std::vector<std::string>>("glim_ros", "extension_modules", {})) {
    const auto filename = boost::filesystem::path(name).filename().string();
    if (filename.find("viewer") != std::string::npos || filename.find("monitor") != std::string::npos) continue;
    if (!imported.insert(name).second) continue;
    spdlog::info("Export classes from {}", name);
    export_classes(name);
  }
}

}  // namespace glim
