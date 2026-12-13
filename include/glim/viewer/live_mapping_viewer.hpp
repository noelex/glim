#pragma once

#include <string>
#include <glim/util/extension_module.hpp>

namespace glim {

// Optional interface for live sessions. Neither replay nor headless mapping
// needs to link against a viewer or create a graphics context.
class LiveMappingViewer : public ExtensionModule {
public:
  enum class State { Waiting, Mapping, Saving, Saved, RecordingOnly, NoData, SaveFailed };

  // The reason remains set through saving and inspection after a failure.
  virtual void set_mapping_state(State state, const std::string& reason, const std::string& save_error) = 0;
};

}  // namespace glim
