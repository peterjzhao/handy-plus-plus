//! Handy++ Speech: the one model Handy++ offers outside debug mode, and the
//! one onboarding downloads without asking. A fine-tune of Qwen3-ASR 1.7B, so
//! it borrows that catalog entry's languages and capabilities. It downloads
//! from Hugging Face like every catalog model.

use super::{DiskStatus, ModelInfo, ModelManager, ModelSource};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub const MODEL_ID: &str = "handy-plus-speech";
const MODEL_NAME: &str = "Handy++ Speech";

// ============================================================================
// DOWNLOAD SOURCE. Fill in once the Hugging Face repo exists; nothing else
// needs to change.
//
// - REPO_ID: the model repo. While it still starts with PLACEHOLDER_OWNER,
//   a download fails at once with the normal error notice.
// - REVISION: the commit to download (pin it, like the catalog does).
// - FILE_NAME: the file in the repo. A file of this name already in
//   `<app data>/models/` counts as downloaded once it matches the hash.
// - FILE_SIZE, FILE_SHA256: of that file. Every copy is checked against
//   them before the model is offered.
//
// A release build (`--release`) fails to compile while REPO_ID still starts
// with PLACEHOLDER_OWNER or REVISION is not a 40-character commit id. Set
// HANDY_PLUS_ALLOW_UNPINNED_MODEL=1 to build a release for testing anyway.
// ============================================================================
const REPO_ID: &str = "dihmaxxer/handy-plus-speech";
const REVISION: &str = "d175fb9df8fae34d3c535aeea32c28c73448ed23";
pub const FILE_NAME: &str = "handy-plus-speech-1-Q8_0.gguf";
const FILE_SIZE: u64 = 2_185_030_752;
pub const FILE_SHA256: &str = "e5441622661b20864ffc7ba3feaa34fa0f49e03aefa701ad70e4d6a480d656e8";
// ============================================================================

/// The repo owner in [`REPO_ID`] until the repo exists.
const PLACEHOLDER_OWNER: &str = "OWNER/";

/// The catalog model it was trained from, for its languages and capabilities.
const BASE_REPO: &str = "handy-computer/Qwen3-ASR-1.7B-gguf";

/// Whether the source names a real repo at a pinned commit, for the release
/// check below.
#[cfg_attr(debug_assertions, allow(dead_code))]
const fn source_is_pinned() -> bool {
    let owner = PLACEHOLDER_OWNER.as_bytes();
    let repo = REPO_ID.as_bytes();
    let mut placeholder = repo.len() >= owner.len();
    let mut i = 0;
    while placeholder && i < owner.len() {
        placeholder = repo[i] == owner[i];
        i += 1;
    }
    let revision = REVISION.as_bytes();
    let mut commit = revision.len() == 40;
    let mut j = 0;
    while commit && j < revision.len() {
        commit = revision[j].is_ascii_hexdigit();
        j += 1;
    }
    !placeholder && commit
}

#[cfg(not(debug_assertions))]
const _: () = assert!(
    source_is_pinned() || option_env!("HANDY_PLUS_ALLOW_UNPINNED_MODEL").is_some(),
    "Handy++ Speech has no download source: fill in REPO_ID and REVISION in src-tauri/src/managers/model/handy_plus_speech.rs"
);

/// Whether the download location has been filled in.
pub fn source_is_set() -> bool {
    repo_is_set(REPO_ID)
}

fn repo_is_set(repo_id: &str) -> bool {
    !repo_id.starts_with(PLACEHOLDER_OWNER)
}

/// The registry entry, before the disk is checked.
pub fn model_info() -> ModelInfo {
    let base = crate::catalog::CATALOG.iter().find(
        |d| matches!(&d.source, ModelSource::HuggingFace { repo_id, .. } if repo_id == BASE_REPO),
    );
    let mut info = match base {
        Some(desc) => desc.to_model_info(&DiskStatus::default()),
        // The base left the catalog: still offer the model, English only
        // until it is loaded and reports its own languages.
        None => ModelInfo {
            id: String::new(),
            name: String::new(),
            description: String::new(),
            filename: String::new(),
            source: ModelSource::Local,
            size_mb: 0,
            is_downloaded: false,
            is_downloading: false,
            partial_size: 0,
            accuracy_score: 0.0,
            speed_score: 0.0,
            supports_translation: false,
            is_recommended: false,
            supported_languages: vec!["en".to_string()],
            supports_language_selection: false,
            is_custom: false,
            supports_streaming: false,
            supports_language_detection: true,
        },
    };
    info.id = MODEL_ID.to_string();
    info.name = MODEL_NAME.to_string();
    // Shown only where the UI has no translation for it.
    info.description = "Dictation".to_string();
    info.filename = FILE_NAME.to_string();
    info.source = ModelSource::HuggingFace {
        repo_id: REPO_ID.to_string(),
        revision: REVISION.to_string(),
    };
    info.size_mb = FILE_SIZE / (1024 * 1024);
    info.is_recommended = true;
    info.is_custom = false;
    info
}

/// The record of the last copy that matched the hash, in the models dir.
const RECORD_NAME: &str = "handy-plus-speech.verified.json";

/// What a hash proved about one copy of the file: which file, as it was then.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct VerifiedRecord {
    path: String,
    size: u64,
    modified_secs: u64,
    modified_nanos: u32,
    sha256: String,
}

/// What is known about a copy of the model file.
#[derive(Debug, PartialEq)]
pub enum FileCheck {
    /// It matched the hash, and hasn't changed since.
    Verified,
    /// Right size, but unproven: no record, or the file changed since.
    NeedsHash,
    /// Not the published file; no hash needed to tell.
    WrongSize,
}

pub fn record_path(models_dir: &Path) -> PathBuf {
    models_dir.join(RECORD_NAME)
}

fn record_for(file: &Path, sha256: &str) -> Option<VerifiedRecord> {
    let meta = fs::metadata(file).ok()?;
    let modified = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(VerifiedRecord {
        path: file.to_string_lossy().into_owned(),
        size: meta.len(),
        modified_secs: modified.as_secs(),
        modified_nanos: modified.subsec_nanos(),
        sha256: sha256.to_string(),
    })
}

/// [`FileCheck`] for `file` against the published size and hash.
pub fn check_file(file: &Path, record: &Path) -> FileCheck {
    check_file_against(file, record, FILE_SIZE, FILE_SHA256)
}

fn check_file_against(file: &Path, record: &Path, size: u64, sha256: &str) -> FileCheck {
    match fs::metadata(file) {
        Ok(meta) if meta.len() != size => return FileCheck::WrongSize,
        Ok(_) => {}
        Err(_) => return FileCheck::NeedsHash,
    }
    let saved: Option<VerifiedRecord> = fs::read(record)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    match (saved, record_for(file, sha256)) {
        (Some(saved), Some(now)) if saved == now => FileCheck::Verified,
        _ => FileCheck::NeedsHash,
    }
}

/// Hash `file` (slow: run it off the main thread) and, only if it matches,
/// record that it did. The old record goes first, so a quit or crash
/// mid-hash leaves none and the next start hashes again.
pub fn hash_and_record(file: &Path, record: &Path) -> anyhow::Result<bool> {
    hash_and_record_against(file, record, FILE_SHA256)
}

fn hash_and_record_against(file: &Path, record: &Path, sha256: &str) -> anyhow::Result<bool> {
    let _ = fs::remove_file(record);
    let before =
        record_for(file, sha256).ok_or_else(|| anyhow::anyhow!("can't read {}", file.display()))?;
    if ModelManager::compute_sha256(file)? != sha256 {
        return Ok(false);
    }
    // Changed while it was being read: prove nothing.
    if record_for(file, sha256).as_ref() != Some(&before) {
        return Ok(false);
    }
    let partial = record.with_extension("json.partial");
    fs::write(&partial, serde_json::to_vec(&before)?)?;
    fs::rename(&partial, record)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_repo_is_not_downloadable() {
        assert!(!repo_is_set("OWNER/handy-plus-speech"));
        assert!(repo_is_set("someone/handy-plus-speech"));
        assert_eq!(FILE_SHA256.len(), 64);
    }

    #[test]
    fn its_file_in_the_models_dir_is_this_entry_not_a_custom_model() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(dir.path().join(FILE_NAME), b"GGUF").unwrap();
        let mut models = std::collections::HashMap::new();
        models.insert(MODEL_ID.to_string(), model_info());
        super::super::ModelManager::discover_custom_transcribe_models(dir.path(), &mut models)
            .unwrap();
        assert_eq!(models.len(), 1, "no custom entry for our own file");
        assert!(models.contains_key(MODEL_ID));
    }

    fn sha_hex(data: &[u8]) -> String {
        use sha2::Digest;
        format!("{:x}", sha2::Sha256::digest(data))
    }

    /// A model file, its record's path, and the file's size and hash.
    fn fixture(data: &[u8]) -> (tempfile::TempDir, PathBuf, PathBuf, u64, String) {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("model.gguf");
        fs::write(&file, data).unwrap();
        let record = record_path(dir.path());
        (dir, file, record, data.len() as u64, sha_hex(data))
    }

    #[test]
    fn a_file_without_a_record_needs_a_hash_then_counts() {
        let (_dir, file, record, size, sha) = fixture(b"model bytes");
        assert_eq!(
            check_file_against(&file, &record, size, &sha),
            FileCheck::NeedsHash
        );
        assert!(hash_and_record_against(&file, &record, &sha).unwrap());
        assert_eq!(
            check_file_against(&file, &record, size, &sha),
            FileCheck::Verified
        );
    }

    #[test]
    fn a_changed_file_makes_its_record_stale() {
        let (_dir, file, record, size, sha) = fixture(b"model bytes");
        assert!(hash_and_record_against(&file, &record, &sha).unwrap());
        // Same size, different bytes and modified time.
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&file, b"MODEL BYTES").unwrap();
        assert_eq!(
            check_file_against(&file, &record, size, &sha),
            FileCheck::NeedsHash
        );
        // A record for another path doesn't vouch for this one either.
        let other = file.with_file_name("other.gguf");
        fs::copy(&file, &other).unwrap();
        assert_eq!(
            check_file_against(&other, &record, size, &sha),
            FileCheck::NeedsHash
        );
    }

    #[test]
    fn a_wrong_size_fails_without_hashing() {
        let (_dir, file, record, size, sha) = fixture(b"model bytes");
        assert!(hash_and_record_against(&file, &record, &sha).unwrap());
        fs::write(&file, b"model by").unwrap();
        assert_eq!(
            check_file_against(&file, &record, size, &sha),
            FileCheck::WrongSize
        );
    }

    #[test]
    fn a_mismatch_writes_no_record() {
        let (_dir, file, record, size, _) = fixture(b"model bytes");
        let wrong = sha_hex(b"other bytes");
        assert!(!hash_and_record_against(&file, &record, &wrong).unwrap());
        assert!(!record.exists());
        assert_eq!(
            check_file_against(&file, &record, size, &wrong),
            FileCheck::NeedsHash
        );
    }

    #[test]
    fn a_hash_cut_off_leaves_no_record_so_it_runs_again() {
        let (_dir, file, record, size, sha) = fixture(b"model bytes");
        assert!(hash_and_record_against(&file, &record, &sha).unwrap());
        // A new hash starts by dropping the record; a crash right after it
        // (before the hash finishes) must leave the file unproven.
        fs::remove_file(&record).unwrap();
        assert_eq!(
            check_file_against(&file, &record, size, &sha),
            FileCheck::NeedsHash
        );
        // A record for a different published hash doesn't count.
        assert!(hash_and_record_against(&file, &record, &sha).unwrap());
        assert_eq!(
            check_file_against(&file, &record, size, &sha_hex(b"new weights")),
            FileCheck::NeedsHash
        );
    }

    #[test]
    fn borrows_the_base_models_languages() {
        let info = model_info();
        assert_eq!(info.id, MODEL_ID);
        assert_eq!(info.filename, FILE_NAME);
        assert!(matches!(info.source, ModelSource::HuggingFace { .. }));
        assert!(info.supported_languages.iter().any(|l| l == "en"));
        assert!(info.supported_languages.len() > 1);
    }
}
