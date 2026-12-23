/*
 * Copyright (C) 2017~2017 by CSSlayer
 * wengxt@gmail.com
 *
 * This library is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation; either version 2 of the
 * License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; see the file COPYING. If not,
 * see <http://www.gnu.org/licenses/>.
 */

#include "unix/fcitx5/mozc_engine.h"

#include <fcitx-config/iniparser.h>
#include <fcitx-config/rawconfig.h>
#include <fcitx-module/dbus/dbus_public.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/semver.h>
#include <fcitx-utils/stringutils.h>
#include <fcitx/action.h>
#include <fcitx/addoninstance.h>
#include <fcitx/event.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/inputmethodmanager.h>
#include <fcitx/instance.h>
#include <fcitx/statusarea.h>
#include <fcitx/userinterface.h>
#include <fcitx/userinterfacemanager.h>

#include <cstddef>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <string>

#include "absl/strings/match.h"
#include "base/init_mozc.h"
#include "base/process.h"
#include "config/gru_config.h"
#include "protocol/commands.pb.h"
#include "unix/fcitx5/app_name_resolver.h"
#include "unix/fcitx5/gnome_app_tracker.h"
#include "unix/fcitx5/i18nwrapper.h"
#include "unix/fcitx5/mozc_client_interface.h"
#include "unix/fcitx5/mozc_client_pool.h"
#include "unix/fcitx5/mozc_response_parser.h"
#include "unix/fcitx5/mozc_state.h"

namespace fcitx {

const struct CompositionModeInfo {
  const char* name;
  const char* icon;
  const char* label;
  const char* description;
  mozc::commands::CompositionMode mode;
} kPropCompositionModes[] = {
    {
        "mozenz-mode-direct",
        "fcitx_mozenz_direct",
        "A",
        N_("Direct"),
        mozc::commands::DIRECT,
    },
    {
        "mozenz-mode-hiragana",
        "fcitx_mozenz_hiragana",
        "\xe3\x81\x82",  // Hiragana letter A in UTF-8.
        N_("Hiragana"),
        mozc::commands::HIRAGANA,
    },
    {
        "mozenz-mode-katakana_full",
        "fcitx_mozenz_katakana_full",
        "\xe3\x82\xa2",  // Katakana letter A.
        N_("Full Katakana"),
        mozc::commands::FULL_KATAKANA,
    },
    {

        "mozenz-mode-alpha_half",
        "fcitx_mozenz_alpha_half",
        "A",
        N_("Half ASCII"),
        mozc::commands::HALF_ASCII,
    },
    {

        "mozenz-mode-alpha_full",
        "fcitx_mozenz_alpha_full",
        "\xef\xbc\xa1",  // Full width ASCII letter A.
        N_("Full ASCII"),
        mozc::commands::FULL_ASCII,
    },
    {
        "mozenz-mode-katakana_half",
        "fcitx_mozenz_katakana_half",
        "\xef\xbd\xb1",  // Half width Katakana letter A.
        N_("Half Katakana"),
        mozc::commands::HALF_KATAKANA,
    },
};
const size_t kNumCompositionModes = FCITX_ARRAY_SIZE(kPropCompositionModes);

MozcModeSubAction::MozcModeSubAction(MozcEngine* engine,
                                     mozc::commands::CompositionMode mode)
    : engine_(engine), mode_(mode) {
  setShortText(_(kPropCompositionModes[mode].description));
  setLongText(_(kPropCompositionModes[mode].description));
  setIcon(kPropCompositionModes[mode].icon);
  setCheckable(true);
}

bool MozcModeSubAction::isChecked(InputContext* ic) const {
  auto* mozc_state = engine_->mozcState(ic);
  return mozc_state->GetCompositionMode() == mode_;
}

void MozcModeSubAction::activate(InputContext* ic) {
  auto* mozc_state = engine_->mozcState(ic);
  mozc_state->SendCompositionMode(mode_);
}

// This array must correspond with the CompositionMode enum in the
// mozc/session/command.proto file.
static_assert(mozc::commands::NUM_OF_COMPOSITIONS == kNumCompositionModes,
              "number of modes must match");

Instance* Init(Instance* instance) {
  static std::once_flag init_once;
  std::call_once(init_once, []() {
    int argc = 1;
    char argv0[] = "fcitx_mozenz";
    char* _argv[] = {argv0};
    char** argv = _argv;
    mozc::InitMozc(argv[0], &argc, &argv);
  });
  return instance;
}

MozcEngine::MozcEngine(Instance* instance, std::string addonName)
    : instance_(Init(instance)),
      parser_(std::make_unique<MozcResponseParser>(this)),
      client_(createClient()),
      factory_([this](InputContext& ic) { return new MozcState(&ic, this); }),
      addonName_(std::move(addonName)) {
  const char* wayland_display = std::getenv("WAYLAND_DISPLAY");
  const char* desktop = std::getenv("XDG_CURRENT_DESKTOP");
  is_gnome_wayland_ =
      (wayland_display != nullptr && wayland_display[0] != '\0') &&
      (desktop != nullptr && absl::StrContainsIgnoreCase(desktop, "GNOME"));

  readAsIni(config_, GetConfigPath());
  pool_ = std::make_unique<MozcClientPool>(GetSharedStatePolicy());
  for (auto command :
       {mozc::commands::DIRECT, mozc::commands::HIRAGANA,
        mozc::commands::FULL_KATAKANA, mozc::commands::HALF_ASCII,
        mozc::commands::FULL_ASCII, mozc::commands::HALF_KATAKANA}) {
    modeActions_.push_back(std::make_unique<MozcModeSubAction>(this, command));
  }

  instance_->inputContextManager().registerProperty("mozenzState", &factory_);
  instance_->userInterfaceManager().registerAction("mozenz-tool",
                                                   &toolAction_);
  toolAction_.setShortText(_("Mozenz Settings"));
  toolAction_.setLongText(_("Mozenz Settings"));
  toolAction_.setIcon("fcitx_mozenz_tool");

  for (auto& modeAction : modeActions_) {
    const size_t idx = static_cast<size_t>(modeAction->mode());
    if (idx < kNumCompositionModes) {
      instance_->userInterfaceManager().registerAction(
          kPropCompositionModes[idx].name, modeAction.get());
      toolMenu_.addAction(modeAction.get());
    }
  }

  separatorAction_.setSeparator(true);
  instance_->userInterfaceManager().registerAction("mozenz-separator",
                                                   &separatorAction_);

  SemanticVersion version;
  version.setMajor(5);
  version.setMinor(0);
  version.setPatch(22);
  // Where we fix the support for separator
  if (auto fcitxVersion = SemanticVersion::parse(Instance::version());
      fcitxVersion && *fcitxVersion >= version) {
    toolMenu_.addAction(&separatorAction_);
  }

  instance_->userInterfaceManager().registerAction("mozenz-tool-config",
                                                   &configToolAction_);
  configToolAction_.setShortText(_("Configuration Tool"));
  configToolAction_.setIcon("fcitx_mozenz_properties");
  configToolAction_.connect<SimpleAction::Activated>([](InputContext*) {
    mozc::Process::SpawnMozcProcess("mozenz_tool", "--mode=config_dialog");
  });

  instance_->userInterfaceManager().registerAction("mozenz-tool-dict",
                                                   &dictionaryToolAction_);
  dictionaryToolAction_.setShortText(_("Dictionary Tool"));
  dictionaryToolAction_.setIcon("fcitx_mozenz_dictionary");
  dictionaryToolAction_.connect<SimpleAction::Activated>([](InputContext*) {
    mozc::Process::SpawnMozcProcess("mozenz_tool", "--mode=dictionary_tool");
  });

  instance_->userInterfaceManager().registerAction("mozenz-tool-add",
                                                   &addWordAction_);
  addWordAction_.setShortText(_("Add Word"));
  addWordAction_.connect<SimpleAction::Activated>([](InputContext*) {
    mozc::Process::SpawnMozcProcess("mozenz_tool", "--mode=word_register_dialog");
  });

  instance_->userInterfaceManager().registerAction("mozenz-tool-about",
                                                   &aboutAction_);
  aboutAction_.setShortText(_("About Mozenz"));
  aboutAction_.connect<SimpleAction::Activated>([](InputContext*) {
    mozc::Process::SpawnMozcProcess("mozenz_tool", "--mode=about_dialog");
  });

  toolMenu_.addAction(&configToolAction_);
  toolMenu_.addAction(&dictionaryToolAction_);
  toolMenu_.addAction(&addWordAction_);
  toolMenu_.addAction(&aboutAction_);

  toolAction_.setMenu(&toolMenu_);

  globalConfigReloadHandle_ =
      instance_->watchEvent(EventType::GlobalConfigReloaded,
                            EventWatcherPhase::Default, [this](Event&) {
                              reloadConfig();
                              return true;
                            });

  reloadConfig();
  InitGnomeAppTracker();
}

MozcEngine::~MozcEngine() {
  ClearPreeditOverlay();
  gnomeAppTracker_.reset();
}

void MozcEngine::InitGnomeAppTracker() {
  try {
    auto* dbus_addon = dbus();
    if (dbus_addon == nullptr) {
      return;
    }
    auto* bus = dbus_addon->call<IDBusModule::bus>();
    if (bus == nullptr || !bus->isOpen()) {
      return;
    }
    gnomeAppTracker_ = std::make_unique<GnomeAppTracker>(
        bus,
        [this](const std::string& /*app_name*/,
               const std::string& /*window_id*/) {
          OnFocusedAppChanged();
        },
        [this](const std::string& closed_window_id) {
          NotifyWindowClosed(closed_window_id);
        });
  } catch (const std::exception& e) {
    FCITX_LOG(Warn) << "Failed to initialize GnomeAppTracker: " << e.what();
    gnomeAppTracker_.reset();
  }
}

void MozcEngine::OnFocusedAppChanged() {
  instance_->inputContextManager().foreachFocused([this](InputContext* ic) {
    if (ic == nullptr) {
      return true;
    }
    if (!IsMozenzActiveInputMethod(instance_->inputMethod(ic))) {
      return true;
    }
    if (auto* state = mozcState(ic)) {
      state->RefreshFocusedAppProfile();
    }
    return true;
  });
}

void MozcEngine::NotifyWindowClosed(const std::string& window_id) {
  if (window_id.empty()) {
    return;
  }
  mozc::config::GruConfigManager::ClearWindowProfileOverride(window_id);
  if (client_ != nullptr && !client_->IsInProcess()) {
    mozc::commands::SessionCommand command;
    command.set_type(mozc::commands::SessionCommand::NONE);
    mozc::commands::Context context;
    context.add_experimental_features(
        std::string("close_window:") + window_id);
    mozc::commands::Output output;
    client_->SendCommandWithContext(command, context, &output);
  }
}

bool MozcEngine::IsPreeditOverlayAvailable() const {
  return gnomeAppTracker_ != nullptr && gnomeAppTracker_->is_service_available();
}

void MozcEngine::UpdatePreeditOverlay(
    const MozcState* owner,
    const GnomeAppTracker::PreeditOverlayPayload& payload) {
  if (gnomeAppTracker_ != nullptr) {
    overlay_owner_ = owner;
    gnomeAppTracker_->SetPreeditOverlay(payload);
  }
}

void MozcEngine::ClearPreeditOverlay(const MozcState* owner) {
  if (owner != nullptr && overlay_owner_ != nullptr &&
      overlay_owner_ != owner) {
    return;
  }
  overlay_owner_ = nullptr;
  if (gnomeAppTracker_ != nullptr) {
    gnomeAppTracker_->ClearPreeditOverlay();
  }
}
 
std::string MozcEngine::GetConfigPath() const {
  std::string name;
  if (addonInfo()) {
    name = addonInfo()->uniqueName();
  } else if (!addonName_.empty()) {
    name = addonName_;
  } else {
    name = "mozenz";
  }

  return "conf/" + name + ".conf";
}

const Configuration* MozcEngine::getConfig() const {
  return &config_;
}

void MozcEngine::setConfig(const RawConfig& config) {
  config_.load(config, true);
  safeSaveAsIni(config_, GetConfigPath());
  mozc::config::GruConfigManager::InvalidateConfigCache();
  if (client_ != nullptr) {
    client_->ReloadConfig();
  }
  ResetClientPool();
}

void MozcEngine::reloadConfig() {
  readAsIni(config_, GetConfigPath());
  mozc::config::GruConfigManager::InvalidateConfigCache();
  if (client_ != nullptr) {
    client_->ReloadConfig();
  }
  ResetClientPool();
}
void MozcEngine::activate(const fcitx::InputMethodEntry& /*entry*/,
                          fcitx::InputContextEvent& event) {
  if (client_) {
    client_->EnsureConnection();
  }
  auto* ic = event.inputContext();
  auto* mozc_state = mozcState(ic);
  mozc_state->FocusIn();
  ic->statusArea().addAction(StatusGroup::InputMethod, &toolAction_);
}
void MozcEngine::deactivate(const fcitx::InputMethodEntry& /*entry*/,
                            fcitx::InputContextEvent& event) {
  struct DeactivatingGuard {
    bool& flag;
    explicit DeactivatingGuard(bool& f) : flag(f) { flag = true; }
    ~DeactivatingGuard() { flag = false; }
  };
  auto* ic = event.inputContext();
  DeactivatingGuard guard(deactivating_);
  auto* mozc_state = mozcState(ic);
  mozc_state->FocusOut(event);
}
void MozcEngine::keyEvent(const InputMethodEntry& entry, KeyEvent& event) {
  auto* mozc_state = mozcState(event.inputContext());

  const auto& group = instance_->inputMethodManager().currentGroup();
  std::string layout = group.layoutFor(entry.uniqueName());
  if (layout.empty()) {
    layout = group.defaultLayout();
  }

  const bool isJP = (layout == "jp" || layout.starts_with("jp-"));

  if (mozc_state->ProcessKeyEvent(event.rawKey().sym(), event.rawKey().code(),
                                  event.rawKey().states(), isJP,
                                  event.isRelease())) {
    event.filterAndAccept();
  }
}

void MozcEngine::reset(const InputMethodEntry& /*entry*/,
                       InputContextEvent& event) {
  auto* mozc_state = mozcState(event.inputContext());
  mozc_state->Reset();
}

void MozcEngine::save() {
  if (client_ == nullptr) {
    return;
  }
  client_->SyncData();
}

std::string MozcEngine::ResolveApplicationName(const InputContext* ic) const {
  const std::string ic_program = (ic != nullptr) ? ic->program() : "";
  const std::string gnome_app =
      (gnomeAppTracker_ != nullptr) ? gnomeAppTracker_->focused_app() : "";
  return fcitx::ResolveApplicationName(ic_program, gnome_app);
}

std::string MozcEngine::ResolveWindowId(const InputContext* ic) const {
  const bool gnome_available =
      (gnomeAppTracker_ != nullptr && gnomeAppTracker_->is_service_available());
  if (gnome_available) {
    return fcitx::ResolveWindowId(true, gnomeAppTracker_->focused_window_id(),
                                  false, "");
  }
  std::string ic_uuid_id;
  bool allow_ic_fallback = false;
  if (ic != nullptr) {
    const std::string& ic_prog = ic->program();
    const bool is_proxy_ic =
        mozc::config::GruConfigManager::IsCompositorOrProxyAppName(ic_prog);
    const bool is_gnome_shared_wayland =
        is_gnome_wayland_ && (ic_prog.empty() || is_proxy_ic);
    allow_ic_fallback = !is_proxy_ic && !is_gnome_shared_wayland;
    if (allow_ic_fallback) {
      const auto uuid = ic->uuid();
      ic_uuid_id = FormatInputContextWindowId(uuid.data(), uuid.size());
    }
  }
  return fcitx::ResolveWindowId(false, "", allow_ic_fallback, ic_uuid_id);
}

mozc::config::ModeIndicatorProfileInfo
MozcEngine::ResolveModeIndicatorProfileInfo(InputContext& ic,
                                            bool force_mtime_check) const {
  mozc::commands::Context context;
  const std::string app_name = ResolveApplicationName(&ic);
  if (!app_name.empty()) {
    context.set_application_name(app_name);
  }
  const std::string window_id = ResolveWindowId(&ic);
  if (!window_id.empty()) {
    context.set_window_id(window_id);
  }
  return mozc::config::GruConfigManager::ResolveModeIndicatorProfileInfo(
      &context, "", force_mtime_check);
}

std::string MozcEngine::subMode(const fcitx::InputMethodEntry& /*entry*/,
                                fcitx::InputContext& ic) {
  auto* mozc_state = mozcState(&ic);
  const auto mode = mozc_state->GetCompositionMode();
  const size_t idx =
      (static_cast<size_t>(mode) < kNumCompositionModes)
          ? static_cast<size_t>(mode)
          : static_cast<size_t>(mozc::commands::HIRAGANA);
  const bool is_direct = (idx == mozc::commands::DIRECT);
  const auto info = ResolveModeIndicatorProfileInfo(ic, /*force_mtime_check=*/false);
  return mozc::config::GruConfigManager::FormatModeIndicatorLabel(
      _(kPropCompositionModes[idx].description), is_direct,
      info.active_profile, info.show_profile_in_mode_indicator);
}

std::string MozcEngine::subModeIconImpl(
    const fcitx::InputMethodEntry& /*unused*/, fcitx::InputContext& ic) {
  auto* mozc_state = mozcState(&ic);
  const auto mode = mozc_state->GetCompositionMode();
  const size_t idx =
      (static_cast<size_t>(mode) < kNumCompositionModes)
          ? static_cast<size_t>(mode)
          : static_cast<size_t>(mozc::commands::HIRAGANA);
  return kPropCompositionModes[idx].icon;
}

std::string MozcEngine::subModeLabelImpl(
    const fcitx::InputMethodEntry& /*entry*/, fcitx::InputContext& ic) {
  auto* mozc_state = mozcState(&ic);
  const auto mode = mozc_state->GetCompositionMode();
  const size_t idx =
      (static_cast<size_t>(mode) < kNumCompositionModes)
          ? static_cast<size_t>(mode)
          : static_cast<size_t>(mozc::commands::HIRAGANA);
  const bool is_direct = (idx == mozc::commands::DIRECT);
  const auto info = ResolveModeIndicatorProfileInfo(ic, /*force_mtime_check=*/false);
  return mozc::config::GruConfigManager::FormatModeIndicatorLabel(
      kPropCompositionModes[idx].label, is_direct, info.active_profile,
      info.show_profile_in_mode_indicator);
}

MozcState* MozcEngine::mozcState(InputContext* ic) {
  return ic->propertyFor(&factory_);
}

void MozcEngine::compositionModeUpdated(InputContext* ic) {
  for (const auto& modeAction : modeActions_) {
    modeAction->update(ic);
  }
  ic->updateUserInterface(UserInterfaceComponent::StatusArea);
}

AddonInstance* MozcEngine::clipboardAddon() { return clipboard(); }

void MozcEngine::ResetClientPool() {
  if (pool_->policy() != GetSharedStatePolicy()) {
    instance_->inputContextManager().foreach ([this](InputContext* ic) {
      if (auto* state = this->mozcState(ic)) {
        state->ReleaseClient();
      }
      return true;
    });
    pool_->setPolicy(GetSharedStatePolicy());
  }
}

PropertyPropagatePolicy MozcEngine::GetSharedStatePolicy() {
  switch (*config_.sharedStatePolicy) {
    case SharedStatePolicy::All:
      return PropertyPropagatePolicy::All;
    case SharedStatePolicy::Program:
      return PropertyPropagatePolicy::Program;
    case SharedStatePolicy::No:
      return PropertyPropagatePolicy::No;
    case SharedStatePolicy::FollowGlobalConfig:
    default:
      return instance_->globalConfig().shareInputState();
  }
}

}  // namespace fcitx
