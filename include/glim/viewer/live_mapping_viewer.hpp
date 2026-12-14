#pragma once

#include <string>
#include <glim/util/extension_module.hpp>

namespace glim {

// Optional status interface for live mapping and bag replay. Headless
// sessions do not need to link against a viewer or create a graphics context.
class LiveMappingViewer : public ExtensionModule {
public:
  enum class State { Waiting, Mapping, Saving, Saved, RecordingOnly, NoData, SaveFailed, Replay };

  // The reason remains set through saving and inspection after a failure.
  virtual void set_mapping_state(State state, const std::string& reason, const std::string& save_error) = 0;
};

}  // namespace glim
