import { useMemo } from "react";
import type { ModelInfo } from "@/bindings";
import { useModelStore } from "@/stores/modelStore";
import { useSettingsStore } from "@/stores/settingsStore";
import {
  CURATED_ASR,
  groupModels,
  picksFor,
  type CatalogModel,
} from "@/lib/models/catalog";
import { makeGrading } from "@/lib/models/grading";
import { repoIdOf } from "@/lib/models/retired";
import {
  HANDY_PLUS_SPEECH_ID,
  HANDY_PLUS_SPEECH_MODEL,
} from "@/lib/models/handyPlusSpeech";
import { useMachineTier } from "./useMachineTier";

/**
 * The app's models joined to the catalog by repo, with the picks, groups and
 * grades for these languages on this machine. Shared by onboarding and the
 * Models page; only curated models the app can download are offered, and
 * Handy++ Speech. Outside debug mode that is Handy++ Speech alone, as the one
 * pick.
 */
export const useModelCatalog = (languages: string[]) => {
  const tier = useMachineTier();
  const infos = useModelStore((s) => s.models);
  const debug = useSettingsStore((s) => s.settings?.debug_mode ?? false);
  const ownInfo = infos.find((i) => i.id === HANDY_PLUS_SPEECH_ID);

  const infoByRepo = useMemo(() => {
    const map = new Map<string, ModelInfo>();
    for (const info of infos) {
      const repo = repoIdOf(info);
      if (repo && !info.is_custom && !map.has(repo)) map.set(repo, info);
    }
    return map;
  }, [infos]);

  const infoFor = (model: CatalogModel) =>
    model.id === HANDY_PLUS_SPEECH_ID
      ? ownInfo
      : infoByRepo.get(model.repository);

  const own = ownInfo && HANDY_PLUS_SPEECH_MODEL;
  const offered = useMemo(
    () =>
      debug
        ? [
            ...CURATED_ASR.filter((m) => infoByRepo.has(m.repository)),
            ...(own ? [own] : []),
          ]
        : own
          ? [own]
          : [],
    [debug, own, infoByRepo],
  );

  // Keyed by the codes: callers may pass a new array every render.
  const langsKey = languages.join();
  const langs = useMemo(
    () => (langsKey ? langsKey.split(",") : []),
    [langsKey],
  );

  const picks = useMemo(
    () =>
      debug
        ? picksFor(langs, (m) => infoByRepo.has(m.repository))
        : own
          ? [{ model: own, role: "pick" as const }]
          : [],
    [debug, own, langs, infoByRepo],
  );

  const groups = useMemo(
    () => groupModels(langs, tier, offered, picks),
    [langs, tier, offered, picks],
  );

  const grading = useMemo(
    () => makeGrading(langs, tier, picks),
    [langs, tier, picks],
  );

  /** A catalog model for a ModelInfo id (the backend's), if it's offered. */
  const catalogFor = (infoId: string): CatalogModel | undefined =>
    offered.find((m) => infoFor(m)?.id === infoId);

  /**
   * A model by catalog id, offered or not: a pick made before debug mode
   * changed what is offered keeps its download and selection.
   */
  const lookup = (id: string): CatalogModel | undefined =>
    offered.find((m) => m.id === id) ??
    CURATED_ASR.find((m) => m.id === id) ??
    (own && own.id === id ? own : undefined);

  return {
    tier,
    offered,
    picks,
    groups,
    grading,
    infoFor,
    catalogFor,
    lookup,
  };
};
