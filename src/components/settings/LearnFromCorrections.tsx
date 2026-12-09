import React, { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { commands, type LearnedWord } from "@/bindings";
import { notify } from "@/stores/noticeStore";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { Button } from "../ui/Button";
import { useSettings } from "../../hooks/useSettings";
import { useOsType } from "../../hooks/useOsType";

interface LearnFromCorrectionsProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

/** Handy++: the switch for learning from corrections, and the words learned. */
export const LearnFromCorrections: React.FC<LearnFromCorrectionsProps> =
  React.memo(({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();
    const [words, setWords] = useState<LearnedWord[]>([]);
    const [removing, setRemoving] = useState<string | null>(null);

    const enabled = getSetting("learn_from_corrections") ?? true;
    const osType = useOsType();

    const load = useCallback(async () => {
      const result = await commands.getLearnedWords();
      if (result.status === "ok") setWords(result.data);
    }, []);

    useEffect(() => {
      void load();
      // Words are learned in the background while the window may be open.
      window.addEventListener("focus", load);
      return () => window.removeEventListener("focus", load);
    }, [load]);

    const handleRemove = async (word: string) => {
      setRemoving(word);
      const result = await commands.removeLearnedWord(word);
      setRemoving(null);
      if (result.status === "error") {
        notify({
          title: t("settings.advanced.learnFromCorrections.removeFailed", {
            word,
          }),
        });
      }
      await load();
    };

    // Fixes are watched through macOS Accessibility only.
    if (osType !== "macos") {
      return null;
    }

    return (
      <>
        <ToggleSwitch
          checked={enabled}
          onChange={(value) => updateSetting("learn_from_corrections", value)}
          isUpdating={isUpdating("learn_from_corrections")}
          label={t("settings.advanced.learnFromCorrections.label")}
          description={t("settings.advanced.learnFromCorrections.description")}
          descriptionMode={descriptionMode}
          grouped={grouped}
        />
        {words.length > 0 && (
          <div
            className={`px-4 p-2 ${grouped ? "" : "rounded-lg border border-line"} flex flex-wrap gap-1`}
          >
            {words.map(({ word, heard }) => (
              <Button
                key={word}
                onClick={() => handleRemove(word)}
                disabled={removing !== null}
                variant="secondary"
                size="sm"
                className="inline-flex items-center gap-1 cursor-pointer"
                title={t("settings.advanced.learnFromCorrections.heardAs", {
                  heard,
                })}
                aria-label={t("settings.advanced.learnFromCorrections.remove", {
                  word,
                })}
              >
                <span>{word}</span>
                <svg
                  className="w-3 h-3"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M6 18L18 6M6 6l12 12"
                  />
                </svg>
              </Button>
            ))}
          </div>
        )}
      </>
    );
  });
