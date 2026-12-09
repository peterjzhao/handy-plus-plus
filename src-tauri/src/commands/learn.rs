//! Handy++: the words learned from the user's corrections.

use std::sync::Arc;
use tauri::State;

use crate::learn::store::LearnedWord;
use crate::learn::Learner;

/// The learned words, most recently learned or confirmed first.
#[tauri::command]
#[specta::specta]
pub fn get_learned_words(learner: State<'_, Arc<Learner>>) -> Result<Vec<LearnedWord>, String> {
    learner.learned_words().map_err(|e| e.to_string())
}

/// Removes a learned word; it is not learned again on its own.
#[tauri::command]
#[specta::specta]
pub fn remove_learned_word(learner: State<'_, Arc<Learner>>, word: String) -> Result<(), String> {
    learner.remove(&word).map_err(|e| e.to_string())
}
