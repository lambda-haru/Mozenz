#include "unix/fcitx5/mozc_direct_client.h"

#include <fcitx-utils/macros.h>
#include <sys/stat.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include "absl/base/no_destructor.h"
#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "base/config_file_stream.h"
#include "base/process.h"
#include "config/config_handler.h"
#include "config/gru_config.h"
#include "data_manager/oss/oss_data_manager.h"
#include "engine/engine.h"
#include "protocol/commands.pb.h"
#include "protocol/config.pb.h"
#include "session/key_info_util.h"
#include "session/session_handler.h"
#include "unix/fcitx5/mozc_client_interface.h"

ABSL_DECLARE_FLAG(bool, enable_gru_rewriter);
ABSL_DECLARE_FLAG(std::string, gru_model_path);
ABSL_DECLARE_FLAG(std::string, gru_chardata_path);
ABSL_DECLARE_FLAG(bool, enable_zenzai_rewriter);
ABSL_DECLARE_FLAG(std::string, zenzai_model_path);
ABSL_DECLARE_FLAG(std::string, zenzai_engine_mode);
ABSL_DECLARE_FLAG(std::string, gru_user_model_path);
ABSL_DECLARE_FLAG(double, gru_score_weight);
ABSL_DECLARE_FLAG(bool, enable_gru_auto_alpha);
ABSL_DECLARE_FLAG(bool, show_gru_score);
ABSL_DECLARE_FLAG(bool, enable_gru_resegmentation);
ABSL_DECLARE_FLAG(int32_t, gru_resegment_cost_threshold);
ABSL_DECLARE_FLAG(bool, enable_live_conversion);
ABSL_DECLARE_FLAG(bool, enable_gru_online_learning);

namespace fcitx {

namespace {

void SyncGruFlagsFromConfig() {
  const mozc::GruPenaltyConfig cfg =
      mozc::config::GruConfigManager::LoadConfig();
  absl::SetFlag(&FLAGS_enable_gru_rewriter, true);
  absl::SetFlag(&FLAGS_gru_model_path, "");
  absl::SetFlag(&FLAGS_gru_chardata_path, "");
  absl::SetFlag(&FLAGS_gru_user_model_path, "");
  absl::SetFlag(&FLAGS_gru_score_weight, cfg.gru_score_weight);
  absl::SetFlag(&FLAGS_enable_gru_auto_alpha, true);
  absl::SetFlag(&FLAGS_show_gru_score, cfg.show_gru_score);
  absl::SetFlag(&FLAGS_enable_gru_resegmentation, cfg.enable_resegmentation);
  absl::SetFlag(&FLAGS_gru_resegment_cost_threshold,
                static_cast<int32_t>(cfg.resegment_threshold));
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  absl::SetFlag(&FLAGS_enable_gru_online_learning, cfg.enable_online_learning);
  absl::SetFlag(&FLAGS_enable_zenzai_rewriter, true);
  absl::SetFlag(&FLAGS_zenzai_model_path, "");
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "");
}

std::unique_ptr<mozc::SessionHandler> CreateSessionHandler() {
  SyncGruFlagsFromConfig();
  auto engine =
      mozc::Engine::CreateEngine(std::make_unique<mozc::oss::OssDataManager>());
  CHECK_OK(engine);
  return std::make_unique<mozc::SessionHandler>(std::move(engine.value()));
}

mozc::SessionHandler* GetSessionHandler() {
  static absl::NoDestructor<std::unique_ptr<mozc::SessionHandler>>
      g_session_handler(CreateSessionHandler());
  return g_session_handler->get();
}

struct DirectConfigWatchState {
  std::mutex mutex;
  std::string config_path;
  absl::Time last_check = absl::InfinitePast();
  bool has_stat = false;
  time_t last_mtime_sec = 0;
  long last_mtime_nsec = 0;
  std::atomic<uint64_t> generation{1};
};

DirectConfigWatchState& GetConfigWatchState() {
  static absl::NoDestructor<DirectConfigWatchState> state;
  return *state;
}

uint64_t MaybeReloadConfig(bool force) {
  auto& state = GetConfigWatchState();
  const absl::Time now = absl::Now();
  if (!force) {
    // Fast path: skip locking/stat within the 500ms throttle window.
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.last_check != absl::InfinitePast() &&
        (now - state.last_check) < absl::Milliseconds(500)) {
      return state.generation.load(std::memory_order_acquire);
    }
    state.last_check = now;
    if (state.config_path.empty()) {
      state.config_path =
          mozc::ConfigFileStream::GetFileName("user://config1.db");
    }
    struct stat st;
    if (::stat(state.config_path.c_str(), &st) == 0) {
      const time_t sec = st.st_mtim.tv_sec;
      const long nsec = st.st_mtim.tv_nsec;
      const bool changed =
          !state.has_stat || sec != state.last_mtime_sec ||
          nsec != state.last_mtime_nsec;
      const bool first_seen = !state.has_stat;
      state.has_stat = true;
      state.last_mtime_sec = sec;
      state.last_mtime_nsec = nsec;
      if (changed && !first_seen) {
        mozc::config::GruConfigManager::InvalidateConfigCache();
        SyncGruFlagsFromConfig();
        mozc::config::ConfigHandler::Reload();
        mozc::commands::Command reload_cmd;
        reload_cmd.mutable_input()->set_type(mozc::commands::Input::RELOAD);
        GetSessionHandler()->EvalCommand(&reload_cmd);
        return state.generation.fetch_add(1, std::memory_order_acq_rel) + 1;
      }
      if (first_seen) {
        mozc::config::ConfigHandler::Reload();
        return state.generation.fetch_add(1, std::memory_order_acq_rel) + 1;
      }
    }
    return state.generation.load(std::memory_order_acquire);
  }

  std::lock_guard<std::mutex> lock(state.mutex);
  state.last_check = now;
  if (state.config_path.empty()) {
    state.config_path =
        mozc::ConfigFileStream::GetFileName("user://config1.db");
  }
  struct stat st;
  if (::stat(state.config_path.c_str(), &st) == 0) {
    state.has_stat = true;
    state.last_mtime_sec = st.st_mtim.tv_sec;
    state.last_mtime_nsec = st.st_mtim.tv_nsec;
  }
  mozc::config::GruConfigManager::InvalidateConfigCache();
  SyncGruFlagsFromConfig();
  mozc::config::ConfigHandler::Reload();
  mozc::commands::Command reload_cmd;
  reload_cmd.mutable_input()->set_type(mozc::commands::Input::RELOAD);
  GetSessionHandler()->EvalCommand(&reload_cmd);
  return state.generation.fetch_add(1, std::memory_order_acq_rel) + 1;
}

}  // namespace

MozcDirectClient::MozcDirectClient() : id_(0) {
  RefreshDirectModeKeysIfNeeded(/*force=*/false);
  InitRequestForSvsJapanese(true);
}

void MozcDirectClient::RefreshDirectModeKeysIfNeeded(bool force) const {
  const uint64_t current_gen = MaybeReloadConfig(force);
  if (direct_mode_keys_generation_ != current_gen) {
    direct_mode_keys_ = mozc::KeyInfoUtil::ExtractSortedDirectModeKeys(
        *mozc::config::ConfigHandler::GetSharedConfig());
    direct_mode_keys_generation_ = current_gen;
  }
}

MozcDirectClient::~MozcDirectClient() { DeleteSession(); }

void MozcDirectClient::InitRequestForSvsJapanese(bool use_svs) {
  request_ = std::make_unique<mozc::commands::Request>();

  mozc::commands::DecoderExperimentParams params;
  uint32_t variation_types = params.variation_character_types();
  if (use_svs) {
    variation_types |= mozc::commands::DecoderExperimentParams::SVS_JAPANESE;
  } else {
    variation_types &= ~mozc::commands::DecoderExperimentParams::SVS_JAPANESE;
  }
  request_->mutable_decoder_experiment_params()->set_variation_character_types(
      variation_types);
}

bool MozcDirectClient::EnsureSession() {
  if (server_status_ == SERVER_OK) {
    return true;
  }
  if (!CreateSession()) {
    LOG(ERROR) << "CreateSession failed";
    return false;
  }

  // Call SET_REQUEST if request_ is not nullptr.
  if (request_) {
    mozc::commands::Input input;
    input.set_id(id_);
    input.set_type(mozc::commands::Input::SET_REQUEST);
    *input.mutable_request() = *request_;
    mozc::commands::Output output;
    Call(input, &output);
  }

  server_status_ = SERVER_OK;
  return true;
}

bool MozcDirectClient::SendKeyWithContext(
    const mozc::commands::KeyEvent& key, const mozc::commands::Context& context,
    mozc::commands::Output* output) {
  mozc::commands::Input input;
  input.set_type(mozc::commands::Input::SEND_KEY);
  *input.mutable_key() = key;
  // If the pointer of |context| is not the default_instance, update the data.
  if (&context != &mozc::commands::Context::default_instance()) {
    *input.mutable_context() = context;
  }
  return EnsureCallCommand(&input, output);
}

bool MozcDirectClient::SendCommandWithContext(
    const mozc::commands::SessionCommand& command,
    const mozc::commands::Context& context, mozc::commands::Output* output) {
  mozc::commands::Input input;
  input.set_type(mozc::commands::Input::SEND_COMMAND);
  *input.mutable_command() = command;
  // If the pointer of |context| is not the default_instance, update the data.
  if (&context != &mozc::commands::Context::default_instance()) {
    *input.mutable_context() = context;
  }
  return EnsureCallCommand(&input, output);
}

bool MozcDirectClient::EnsureCallCommand(mozc::commands::Input* input,
                                         mozc::commands::Output* output) {
  RefreshDirectModeKeysIfNeeded(/*force=*/false);
  if (!EnsureSession()) {
    LOG(ERROR) << "EnsureSession failed";
    return false;
  }
  InitInput(input);
  output->set_id(0);

  if (!Call(*input, output)) {
    LOG(ERROR) << "Call command failed";
    return false;
  }
  if (output->id() != input->id() ||
      output->error_code() == mozc::commands::Output::SESSION_FAILURE) {
    LOG(WARNING) << "Session evicted or invalid; recreating session and retrying.";
    server_status_ = SERVER_INVALID_SESSION;
    id_ = 0;
    if (!EnsureSession()) {
      LOG(ERROR) << "EnsureSession failed on retry";
      return false;
    }
    InitInput(input);
    output->Clear();
    output->set_id(0);
    if (!Call(*input, output)) {
      LOG(ERROR) << "Call command failed on retry";
      return false;
    }
  }
  return true;
}

void MozcDirectClient::set_client_capability(
    const mozc::commands::Capability& capability) {
  client_capability_ = capability;
}

bool MozcDirectClient::CreateSession() {
  id_ = 0;
  mozc::commands::Input input;
  input.set_type(mozc::commands::Input::CREATE_SESSION);

  *input.mutable_capability() = client_capability_;

  mozc::commands::Output output;
  if (!Call(input, &output)) {
    return false;
  }

  if (output.error_code() != mozc::commands::Output::SESSION_SUCCESS) {
    LOG(ERROR) << "Server returns an error";
    server_status_ = SERVER_INVALID_SESSION;
    return false;
  }

  id_ = output.id();
  return true;
}

bool MozcDirectClient::DeleteSession() {
  // No need to delete session
  if (id_ == 0) {
    return true;
  }

  mozc::commands::Input input;
  InitInput(&input);
  input.set_type(mozc::commands::Input::DELETE_SESSION);

  mozc::commands::Output output;
  if (!Call(input, &output)) {
    LOG(ERROR) << "DeleteSession failed";
    return false;
  }
  id_ = 0;
  return true;
}

bool MozcDirectClient::IsDirectModeCommand(
    const mozc::commands::KeyEvent& key) const {
  RefreshDirectModeKeysIfNeeded(/*force=*/false);
  return mozc::KeyInfoUtil::ContainsKey(direct_mode_keys_, key);
}

bool MozcDirectClient::GetConfig(mozc::config::Config* config) {
  RefreshDirectModeKeysIfNeeded(/*force=*/false);
  mozc::commands::Input input;
  InitInput(&input);
  input.set_type(mozc::commands::Input::GET_CONFIG);

  mozc::commands::Output output;
  if (!Call(input, &output)) {
    return false;
  }

  if (!output.has_config()) {
    return false;
  }

  config->Clear();
  *config = output.config();
  return true;
}

bool MozcDirectClient::SyncData() {
  return CallCommand(mozc::commands::Input::SYNC_DATA);
}

bool MozcDirectClient::ReloadConfig() {
  RefreshDirectModeKeysIfNeeded(/*force=*/true);
  return true;
}

bool MozcDirectClient::CallCommand(mozc::commands::Input::CommandType type) {
  mozc::commands::Input input;
  InitInput(&input);
  input.set_type(type);
  mozc::commands::Output output;
  return Call(input, &output);
}

bool MozcDirectClient::Call(const mozc::commands::Input& input,
                            mozc::commands::Output* output) {
  mozc::commands::Command command;
  *command.mutable_input() = input;
  if (!GetSessionHandler()->EvalCommand(&command)) {
    return false;
  }
  *output = command.output();
  return true;
}

void MozcDirectClient::InitInput(mozc::commands::Input* input) const {
  input->set_id(id_);
  input->mutable_config()->set_use_cascading_window(false);
}

bool MozcDirectClient::TranslateProtoBufToMozcToolArg(
    const mozc::commands::Output& output, std::string* mode) {
  if (!output.has_launch_tool_mode() || mode == nullptr) {
    return false;
  }

  switch (output.launch_tool_mode()) {
    case mozc::commands::Output::CONFIG_DIALOG:
      mode->assign("config_dialog");
      break;
    case mozc::commands::Output::DICTIONARY_TOOL:
      mode->assign("dictionary_tool");
      break;
    case mozc::commands::Output::WORD_REGISTER_DIALOG:
      mode->assign("word_register_dialog");
      break;
    case mozc::commands::Output::NO_TOOL:
    default:
      // do nothing
      return false;
      break;
  }

  return true;
}

bool MozcDirectClient::LaunchToolWithProtoBuf(
    const mozc::commands::Output& output) {
  std::string mode;
  if (!TranslateProtoBufToMozcToolArg(output, &mode)) {
    return false;
  }

  // TODO(nona): extends output message to support extra argument.
  return LaunchTool(mode, "");
}

bool MozcDirectClient::LaunchTool(const std::string& mode,
                                  const std::string_view extra_arg) {
  FCITX_UNUSED(extra_arg);
  if (mode != "config_dialog" && mode != "dictionary_tool" &&
      mode != "word_register_dialog" && mode != "about_dialog") {
    return false;
  }
  return mozc::Process::SpawnMozcProcess("mozenz_tool",
                                         absl::StrCat("--mode=", mode));
}

std::unique_ptr<MozcClientInterface> createClient() {
  return std::make_unique<MozcDirectClient>();
}

}  // namespace fcitx
