import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface ScreenContextProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const ScreenContext: React.FC<ScreenContextProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const enabled = getSetting("context_enabled") ?? true;

    return (
      <ToggleSwitch
        checked={enabled}
        onChange={(enabled) => updateSetting("context_enabled", enabled)}
        isUpdating={isUpdating("context_enabled")}
        label={t("settings.advanced.screenContext.label")}
        description={t("settings.advanced.screenContext.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      />
    );
  },
);
