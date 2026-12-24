// Copyright 2010-2021, Google Inc.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//     * Neither the name of Google Inc. nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "prediction/user_history_storage.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "base/config_file_stream.h"
#include "base/file_util.h"
#include "base/hash.h"
#include "base/util.h"
#include "config/character_form_manager.h"
#include "config/gru_config.h"
#include "prediction/user_history_predictor.pb.h"
#include "storage/encrypted_string_storage.h"
#include "storage/lru_cache.h"

namespace mozc::prediction {

namespace {

// Uses '\t' as a key/value delimiter
constexpr absl::string_view kDelimiter = "\t";

// On-memory LRU cache size.
// Typically memory/storage footprint becomes kLruCacheSize * 70 bytes.
// Note that actual entries serialized to the disk may be smaller
// than this size.
constexpr size_t kLruCacheSize = 10000;

// File name for the history
#ifdef _WIN32
constexpr absl::string_view kFileName = "user://history.db";
#else   // _WIN32
constexpr absl::string_view kFileName = "user://.history.db";
#endif  // _WIN32
}  // namespace

UserHistoryStorage::UserHistoryStorage(absl::string_view filename)
    : dic_(std::make_unique<DicCache>(kLruCacheSize)),
      filename_(filename),
      has_custom_filename_(true) {
  AsyncLoad();
}

UserHistoryStorage::UserHistoryStorage()
    : dic_(std::make_unique<DicCache>(kLruCacheSize)),
      active_profile_(config::GruConfigManager::ResolveEffectiveActiveProfile()),
      has_custom_filename_(false) {
  filename_ = config::GruConfigManager::ResolveProfileHistoryFileName(
      kFileName, active_profile_);
  AsyncLoad();
}

UserHistoryStorage::~UserHistoryStorage() {
  if (IsSyncerRunning()) {
    // Stops the loading thread immediately.
    canceled_ = true;
  }
  Wait();

  // Call Saves() just in case as the internal data may be updated while syncer
  // thread is running.
  Save();
}

void UserHistoryStorage::Wait() const {
  task_manager_.Wait();
  profile_save_task_manager_.Wait();
}

bool UserHistoryStorage::IsSyncerRunning() const {
  return task_manager_.IsRunning();
}

bool UserHistoryStorage::IsSyncerInCriticalSection() const {
  // syncer is running, and mutex is owned by syncer thread.
  return !mutex_.owns_lock() && task_manager_.IsRunning();
}

void UserHistoryStorage::AsyncSave() {
  if ((needs_sync_ || config::CharacterFormManager::GetCharacterFormManager()
                          ->IsStorageDirty()) &&
      !IsSyncerRunning()) {
    task_manager_.Schedule([this] { Save(); });
  }
}

void UserHistoryStorage::AsyncLoad() {
  if (!IsSyncerRunning()) {
    task_manager_.Schedule([this] { Load(); });
  }
}

void UserHistoryStorage::Clear() {
  absl::MutexLock transition_lock(transition_mutex_);
  canceled_ = true;
  Wait();
  canceled_ = false;
  auto lock = AcquireUniqueLock();
  dic_ = std::make_unique<DicCache>(kLruCacheSize);
  config::CharacterFormManager::GetCharacterFormManager()->ClearHistory();
  file_existed_on_disk_ = false;
  needs_sync_ = true;
  Save();
}

bool UserHistoryStorage::Load() {
  const std::string target_filename = filename();
  storage::EncryptedStringStorage storage(target_filename);

  std::string input;
  if (!storage.Load(&input)) {
    LOG(ERROR) << "Can't load user history data.";
    return false;
  }

  user_history_predictor::UserHistory proto;
  if (!proto.ParseFromString(input)) {
    LOG(ERROR) << "ParseFromString failed. message looks broken";
    return false;
  }

  MigrateNextEntries(&proto);
  {
    auto lock = AcquireUniqueLock();
    if (filename_ == target_filename) {
      file_existed_on_disk_ = true;
    }
  }

  return Load(std::move(proto));
}

bool UserHistoryStorage::PopulateDicLocked(
    user_history_predictor::UserHistory&& proto, bool check_canceled) {
  dic_->Clear();

  // 1) After loading `dic_` no need to sync.
  // 2) When AsyncLoad is canceled, `dic_` has incomplete data,
  //    so must not be synced.
  needs_sync_ = false;

  for (Entry& entry : *proto.mutable_entries()) {
    if (check_canceled && canceled_) {
      LOG(ERROR) << "Loading thread is canceled";
      return false;
    }

    if (entry.value().empty() || entry.key().empty()) {
      continue;
    }
    // Workaround for b/116826494: Some garbled characters are suggested
    // from user history. This filters such entries.
    if (!Util::IsValidUtf8(entry.value())) {
      LOG(ERROR) << "Invalid UTF8 found in user history: "
                 << absl::BytesToHexString(entry.value());
      continue;
    }
    // conversion_freq is migrated to suggestion_freq.
    entry.set_suggestion_freq(
        std::max(entry.suggestion_freq(), entry.conversion_freq_deprecated()));
    entry.clear_conversion_freq_deprecated();
    // Avoid std::move() is called before Fingerprint.

    const uint64_t fp = Fingerprint(entry);
    dic_->Insert(fp, std::move(entry));
  }

  config::CharacterFormManager::GetCharacterFormManager()->LoadStorage(proto);

  return true;
}

bool UserHistoryStorage::Load(user_history_predictor::UserHistory&& proto) {
  // Enters syncer's critical section.
  auto lock = AcquireUniqueLock();
  return PopulateDicLocked(std::move(proto), /*check_canceled=*/true);
}

bool UserHistoryStorage::Save() {
  auto* character_form_manager =
      config::CharacterFormManager::GetCharacterFormManager();

  user_history_predictor::UserHistory proto;
  std::string target_filename;
  {
    // Enters syncer's critical section.
    auto lock = AcquireUniqueLock();
    if (!needs_sync_ && !character_form_manager->IsStorageDirty()) {
      return true;
    }
    target_filename = filename_;

    proto.mutable_entries()->Reserve(dic_->Size());

    for (const DicElement& elm : *dic_) {
      if (proto.entries_size() >= kLruCacheSize) {
        break;
      }
      *proto.add_entries() = elm.value;
    }

    character_form_manager->SaveStorage(&proto);
  }

  // Reverse the contents to keep the LRU order when loading.
  absl::c_reverse(*proto.mutable_entries());

  std::string output;
  if (!proto.AppendToString(&output)) {
    LOG(ERROR) << "AppendToString failed";
    return false;
  }

  // Remove the storage file when proto is empty because
  // storing empty file causes an error.
  if (output.empty()) {
    FileUtil::UnlinkIfExists(target_filename).IgnoreError();
    auto lock = AcquireUniqueLock();
    if (filename_ == target_filename) {
      file_existed_on_disk_ = false;
      needs_sync_ = false;
    }
    return true;
  }

  storage::EncryptedStringStorage storage(target_filename);
  if (!storage.Save(output)) {
    LOG(ERROR) << "Can't save user history data.";
    return false;
  }

  {
    auto lock = AcquireUniqueLock();
    if (filename_ == target_filename) {
      file_existed_on_disk_ = true;
      needs_sync_ = false;
    }
  }

  return true;
}

bool UserHistoryStorage::EnsureProfileLoaded(absl::string_view profile_name) {
  if (has_custom_filename_) {
    return false;
  }
  const std::string prof =
      config::GruConfigManager::SanitizeProfileName(profile_name);
  {
    auto lock = AcquireUniqueLock();
    if (active_profile_ == prof) {
      if (!file_existed_on_disk_ || FileUtil::FileExists(filename_).ok()) {
        return false;
      }
    }
  }

  absl::MutexLock transition_lock(transition_mutex_);
  {
    bool same_profile = false;
    bool deleted_externally = false;
    {
      auto lock = AcquireUniqueLock();
      if (active_profile_ == prof) {
        same_profile = true;
        deleted_externally =
            file_existed_on_disk_ && !FileUtil::FileExists(filename_).ok();
      }
    }
    if (same_profile) {
      if (!deleted_externally) {
        return false;
      }
      canceled_ = true;
      Wait();
      canceled_ = false;
      auto lock = AcquireUniqueLock();
      if (active_profile_ == prof && file_existed_on_disk_ &&
          !FileUtil::FileExists(filename_).ok()) {
        dic_->Clear();
        config::CharacterFormManager::GetCharacterFormManager()->ClearHistory();
        needs_sync_ = false;
        file_existed_on_disk_ = false;
        return true;
      }
      return false;
    }
  }

  const std::string target_filename =
      config::GruConfigManager::ResolveProfileHistoryFileName(kFileName, prof);

  // Wait for any in-flight async save/load so we never read stale data if
  // switching back to a profile whose async save is still running.
  Wait();

  // Load the new profile's history from disk outside `mutex_`.
  user_history_predictor::UserHistory new_proto;
  bool has_new_proto = false;
  if (FileUtil::FileExists(target_filename).ok()) {
    storage::EncryptedStringStorage storage(target_filename);
    std::string input;
    if (storage.Load(&input) && new_proto.ParseFromString(input)) {
      MigrateNextEntries(&new_proto);
      has_new_proto = true;
    } else {
      LOG(ERROR) << "Can't load user history data for profile: " << prof;
    }
  }

  // Atomically snapshot any dirty old-profile data and swap to the new profile.
  bool has_old_proto = false;
  std::string old_filename;
  user_history_predictor::UserHistory old_proto;
  {
    auto* character_form_manager =
        config::CharacterFormManager::GetCharacterFormManager();
    auto lock = AcquireUniqueLock();
    if (needs_sync_ || character_form_manager->IsStorageDirty()) {
      has_old_proto = true;
      old_filename = filename_;
      old_proto.mutable_entries()->Reserve(dic_->Size());
      for (const DicElement& elm : *dic_) {
        if (old_proto.entries_size() >= kLruCacheSize) {
          break;
        }
        *old_proto.add_entries() = elm.value;
      }
      character_form_manager->SaveStorage(&old_proto);
    }

    active_profile_ = prof;
    filename_ = target_filename;
    file_existed_on_disk_ = has_new_proto;
    dic_->Clear();
    character_form_manager->ClearHistory();
    if (has_new_proto) {
      PopulateDicLocked(std::move(new_proto), /*check_canceled=*/false);
    } else {
      needs_sync_ = false;
    }
  }

  // Persist the previous profile's snapshot asynchronously so profile
  // switching does not block the typing thread on disk writes.
  if (has_old_proto) {
    absl::c_reverse(*old_proto.mutable_entries());
    std::string old_output;
    if (old_proto.AppendToString(&old_output)) {
      profile_save_task_manager_.Schedule(
          [old_filename = std::move(old_filename),
           old_output = std::move(old_output)] {
        if (old_output.empty()) {
          FileUtil::UnlinkIfExists(old_filename).IgnoreError();
          return;
        }
        storage::EncryptedStringStorage storage(old_filename);
        if (!storage.Save(old_output)) {
          LOG(ERROR) << "Can't save user history data for previous profile.";
        }
      });
    } else {
      LOG(ERROR) << "AppendToString failed for previous profile snapshot";
    }
  }
  return true;
}

UserHistoryStorage::UniqueLock UserHistoryStorage::AcquireUniqueLock() const {
  return UniqueLock(mutex_);
}

void UserHistoryStorage::ForEach(
    absl::FunctionRef<bool(uint64_t fp, const Entry& entry)> func) const {
  auto lock = AcquireUniqueLock();

  for (const DicElement& elm : *dic_) {
    if (!func(elm.key, elm.value)) {
      break;
    }
  }
}

void UserHistoryStorage::ForEach(
    absl::FunctionRef<bool(uint64_t fp, Entry& entry)> func) {
  auto lock = AcquireUniqueLock();

  for (DicElement& elm : *dic_) {
    if (!func(elm.key, elm.value)) {
      break;
    }
  }
}

UserHistoryStorage::EntrySnapshot UserHistoryStorage::Insert(
    uint64_t fp) const {
  auto lock = AcquireUniqueLock();
  needs_sync_ = true;

  DicElement* elm = dic_->Insert(fp);
  return EntrySnapshot(elm ? &elm->value : nullptr, std::move(lock));
}

void UserHistoryStorage::Insert(Entry entry) const {
  const uint64_t fp = Fingerprint(entry);

  auto lock = AcquireUniqueLock();
  needs_sync_ = true;
  dic_->Insert(fp, std::move(entry));
}

UserHistoryStorage::EntrySnapshot UserHistoryStorage::MutableLookup(
    uint64_t fp) const {
  auto lock = AcquireUniqueLock();
  needs_sync_ = true;
  return EntrySnapshot(dic_->MutableLookupWithoutInsert(fp), std::move(lock));
}

UserHistoryStorage::ConstEntrySnapshot UserHistoryStorage::Lookup(
    uint64_t fp) const {
  auto lock = AcquireUniqueLock();
  return ConstEntrySnapshot(dic_->LookupWithoutInsert(fp), std::move(lock));
}

UserHistoryStorage::ConstEntrySnapshot UserHistoryStorage::Head() const {
  auto lock = AcquireUniqueLock();
  const DicElement* elm = dic_->Head();
  return ConstEntrySnapshot(elm ? &elm->value : nullptr, std::move(lock));
}

UserHistoryStorage::ConstEntrySnapshot UserHistoryStorage::HeadNext() const {
  auto lock = AcquireUniqueLock();
  const DicElement* elm = dic_->Head();
  return ConstEntrySnapshot((elm && elm->next) ? &elm->next->value : nullptr,
                            std::move(lock));
}

UserHistoryStorage::ConstEntrySnapshot UserHistoryStorage::NullEntry() const {
  auto lock = AcquireUniqueLock();
  return ConstEntrySnapshot(nullptr, std::move(lock));
}

UserHistoryStorage::ConstEntrySnapshot UserHistoryStorage::FindIf(
    absl::FunctionRef<bool(uint64_t, const Entry&)> func, int size) const {
  auto lock = AcquireUniqueLock();

  if (size < 0) size = dic_->Size();

  for (const DicElement& elm : *dic_) {
    if (size-- <= 0) break;
    if (func(elm.key, elm.value)) {
      return ConstEntrySnapshot(&elm.value, std::move(lock));
    }
  }

  return ConstEntrySnapshot(nullptr, std::move(lock));
}

void UserHistoryStorage::Erase(absl::Span<const uint64_t> fps) const {
  if (fps.empty()) {
    return;
  }

  auto lock = AcquireUniqueLock();
  needs_sync_ = true;

  for (const uint64_t fp : fps) {
    dic_->Erase(fp);
  }
}

bool UserHistoryStorage::IsEmpty() const {
  auto lock = AcquireUniqueLock();
  return dic_->empty();
}

// static
uint64_t UserHistoryStorage::Fingerprint(const absl::string_view key,
                                         const absl::string_view value) {
  return CityFingerprint(absl::StrCat(key, kDelimiter, value));
}

// static
uint32_t UserHistoryStorage::FingerprintDepereated(
    const absl::string_view key, const absl::string_view value) {
  return LegacyFingerprint32(absl::StrCat(key, kDelimiter, value));
}

// static
uint64_t UserHistoryStorage::Fingerprint(const Entry& entry) {
  return Fingerprint(entry.key(), entry.value());
}

// static
void UserHistoryStorage::MigrateNextEntries(
    mozc::user_history_predictor::UserHistory* absl_nonnull proto) {
  DCHECK(proto);

  bool migrated = true;
  for (const auto& entry : proto->entries()) {
    if (entry.next_entries_deprecated_size() > 0) {
      migrated = false;
      break;
    }
  }

  if (migrated) {
    return;
  }

  absl::flat_hash_map<uint32_t, uint64_t> old2new_fp;
  for (const auto& entry : proto->entries()) {
    const uint32_t old_fp = FingerprintDepereated(entry.key(), entry.value());
    const uint64_t new_fp = Fingerprint(entry.key(), entry.value());
    old2new_fp[old_fp] = new_fp;
  }

  for (auto& entry : *proto->mutable_entries()) {
    for (const auto& next_entry : entry.next_entries_deprecated()) {
      if (const auto it = old2new_fp.find(next_entry.entry_fp());
          it != old2new_fp.end()) {
        entry.add_next_entry_fps(it->second);
      }
    }
    entry.clear_next_entries_deprecated();
  }
}

}  // namespace mozc::prediction
