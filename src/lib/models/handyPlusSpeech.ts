/**
 * Handy++ Speech: the one model offered outside debug mode (the backend's
 * `handy_plus_speech` module). Not in the shared catalog, so onboarding gets a
 * catalog-shaped stand-in built from the model it was trained from; it has no
 * benchmark results of its own, so it shows no grades.
 */
import { catalog } from "@handy-computer/models";
import { CURATED_ASR, type CatalogModel } from "./catalog";

export const HANDY_PLUS_SPEECH_ID = "handy-plus-speech";

const base = catalog.models.find((m) => m.id === "Qwen3-ASR-1.7B");

export const HANDY_PLUS_SPEECH_MODEL: CatalogModel | undefined = base && {
  ...base,
  id: HANDY_PLUS_SPEECH_ID,
  name: "Handy++ Speech",
  description: "",
  repository: "",
  curated: true,
};

/** The models the app offers: the curated list in debug mode, else ours. */
export const offeredModels = (debug: boolean): readonly CatalogModel[] =>
  debug
    ? CURATED_ASR
    : HANDY_PLUS_SPEECH_MODEL
      ? [HANDY_PLUS_SPEECH_MODEL]
      : [];
