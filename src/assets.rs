//! Where the voice and the dictionaries are.
//!
//! `$SIRI_RU_ASSETS` when it is set, else the directory `assets` next to the executable, else
//! `assets` in the working directory - which is how `cargo run`, the tests, the benchmark and
//! the examples find them.  A distribution is the executable next to `assets/`.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The name of the directory.
pub const DIR_NAME: &str = "assets";

/// The assets directory.  The error says where was looked.
pub fn dir() -> Result<PathBuf, String> {
    static DIR: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    DIR.get_or_init(find).clone()
}

/// The voice: `assets/voice`.
pub fn voice_dir() -> Result<PathBuf, String> {
    let voice = dir()?.join("voice");
    if voice.is_dir() {
        Ok(voice)
    } else {
        Err(format!("no voice in the assets: {:?} is not a directory", voice))
    }
}

/// The generated stress dictionary when it is built: `$SIRI_RU_STRESS_DICT`, else
/// `assets/stress-ru.txt`.
pub fn stress_dict() -> Option<PathBuf> {
    match env::var_os("SIRI_RU_STRESS_DICT") {
        Some(p) => Some(PathBuf::from(p)),
        None => dir().ok().map(|d| d.join(super::stress_dict::FILE_NAME)),
    }
}

/// The user's overrides of that dictionary, `assets/stress-ru-overrides.txt`.  It comes with
/// siri-ru, so it has to be there.
pub fn stress_overrides() -> Result<PathBuf, String> {
    required(&super::stress_dict::OVERRIDES_FILE_NAME)
}

/// The words in which е is said as э, `assets/hard-e-ru.txt`.  It comes with siri-ru too.
pub fn hard_e() -> Result<PathBuf, String> {
    required(&super::hard_e::FILE_NAME)
}

/// The е-as-ё list, `assets/e-to-yo-ru-overrides.txt`: which words stay as written (все)
/// and which are said with their ё whatever the rule says.  It comes with siri-ru too.
pub fn e_to_yo() -> Result<PathBuf, String> {
    required(&super::e_to_yo::FILE_NAME)
}

fn required(file_name: &str) -> Result<PathBuf, String> {
    let dir = dir()?;
    let path = dir.join(file_name);
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!(
            "{} is missing from the assets ({}); it comes with siri-ru",
            path.file_name().unwrap().to_string_lossy(),
            dir.display()
        ))
    }
}

fn find() -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    if let Some(p) = env::var_os("SIRI_RU_ASSETS") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(exe_dir) = env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf)) {
        candidates.push(exe_dir.join(DIR_NAME));
    }
    candidates.push(PathBuf::from(DIR_NAME));
    let found = candidates.iter().find(|p| p.is_dir()).cloned();
    found.ok_or_else(|| {
        // a relative path is spelled out, so that the message cannot be misread
        let looked: Vec<String> = candidates
            .iter()
            .map(|p| match (p.is_absolute(), env::current_dir()) {
                (true, _) => p.display().to_string(),
                (false, Ok(cwd)) => cwd.join(p).display().to_string(),
                (false, Err(_)) => p.display().to_string(),
            })
            .collect();
        format!("{} directory not found: looked in {}", DIR_NAME, looked.join(", "))
    })
}
