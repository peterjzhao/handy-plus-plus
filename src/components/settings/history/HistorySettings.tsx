import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { convertFileSrc } from "@tauri-apps/api/core";
import { readFile } from "@tauri-apps/plugin-fs";
import {
  Check,
  CircleCheck,
  Copy,
  FileAudio,
  FilePlus,
  FolderOpen,
  Pencil,
  RotateCcw,
  Star,
  Trash2,
  X,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { notify } from "@/stores/noticeStore";
import {
  commands,
  events,
  type HistoryEntry,
  type HistoryUpdatePayload,
} from "@/bindings";
import { useOsType } from "@/hooks/useOsType";
import {
  useTranscriptionJobsStore,
  type ActiveJobStatus,
} from "@/stores/transcriptionJobsStore";
import { formatDateTime } from "@/utils/dateFormat";
import { AudioPlayer, AudioPlayerGroup } from "../../ui/AudioPlayer";
import { Button } from "../../ui/Button";
import { Textarea } from "../../ui/Textarea";
import { copyToClipboard } from "./clipboard";
import {
  pickAndTranscribeFiles,
  useFileReadsStore,
  type FileRead,
} from "./transcribeFiles";

const IconButton: React.FC<{
  onClick: () => void;
  title: string;
  disabled?: boolean;
  active?: boolean;
  children: React.ReactNode;
}> = ({ onClick, title, disabled, active, children }) => (
  <button
    onClick={onClick}
    disabled={disabled}
    className={`p-1.5 rounded-md flex items-center justify-center transition-colors cursor-pointer disabled:cursor-not-allowed disabled:text-text/20 ${
      active
        ? "text-logo-primary hover:text-logo-primary"
        : "text-ink-3 hover:text-logo-primary"
    }`}
    title={title}
  >
    {children}
  </button>
);

const PAGE_SIZE = 30;

// What an entry pasted: after post-processing and the user's hook when
// recorded, otherwise the transcription.
const pastedText = (entry: HistoryEntry) =>
  entry.final_text ?? entry.transcription_text;

// The one text an entry shows, edits and copies: the user's correction if
// there is one, otherwise what was pasted.
const entryText = (entry: HistoryEntry) =>
  entry.corrected_text ?? pastedText(entry);

// Long text folds to this many lines until "Show more".
const FOLDED_LINES = 4;

// The pulse of an entry's text while it's being transcribed.
const TRANSCRIBE_PULSE = {
  animation: "transcribe-pulse 3s ease-in-out infinite",
};

const TranscribePulseKeyframes: React.FC = () => (
  <style>{`
    @keyframes transcribe-pulse {
      0%, 100% { color: var(--color-ink-3); }
      50% { color: var(--color-text); }
    }
  `}</style>
);

// A dropped or picked file while its audio is read, before it's an entry.
const FileReadRow: React.FC<{ read: FileRead }> = ({ read }) => {
  const { t } = useTranslation();
  return (
    <div className="px-4 py-2 pb-5 flex flex-col gap-3">
      <span
        className="flex items-center gap-1 min-w-0 h-7 text-sm text-ink-3"
        title={read.name}
      >
        <FileAudio width={14} height={14} className="shrink-0" />
        <span className="truncate">{read.name}</span>
      </span>
      <p className="italic text-sm w-full" style={TRANSCRIBE_PULSE}>
        <TranscribePulseKeyframes />
        {t("settings.history.readingFile")}
      </p>
    </div>
  );
};

interface HeaderButtonProps {
  onClick: () => void;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const HeaderButton: React.FC<HeaderButtonProps> = ({
  onClick,
  label,
  icon: Icon,
}) => (
  <Button
    onClick={onClick}
    variant="secondary"
    size="sm"
    className="flex items-center gap-2"
    title={label}
  >
    <Icon className="w-4 h-4" />
    <span>{label}</span>
  </Button>
);

export const HistorySettings: React.FC = () => {
  const { t } = useTranslation();
  const osType = useOsType();
  const jobs = useTranscriptionJobsStore((state) => state.jobs);
  const reads = useFileReadsStore((state) => state.reads);
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [hasMore, setHasMore] = useState(true);
  const sentinelRef = useRef<HTMLDivElement>(null);
  const entriesRef = useRef<HistoryEntry[]>([]);
  const loadingRef = useRef(false);

  // Keep ref in sync for use in IntersectionObserver callback
  useEffect(() => {
    entriesRef.current = entries;
  }, [entries]);

  const loadPage = useCallback(async (cursor?: number) => {
    const isFirstPage = cursor === undefined;
    if (!isFirstPage && loadingRef.current) return;
    loadingRef.current = true;

    if (isFirstPage) setLoading(true);

    try {
      const result = await commands.getHistoryEntries(
        cursor ?? null,
        PAGE_SIZE,
      );
      if (result.status === "ok") {
        const { entries: newEntries, has_more } = result.data;
        setEntries((prev) => {
          if (isFirstPage) return newEntries;
          const existingIds = new Set(prev.map((entry) => entry.id));
          return [
            ...prev,
            ...newEntries.filter((entry) => !existingIds.has(entry.id)),
          ];
        });
        setHasMore(has_more);
      }
    } catch (error) {
      console.error("Failed to load history entries:", error);
    } finally {
      setLoading(false);
      loadingRef.current = false;
    }
  }, []);

  // Initial load
  useEffect(() => {
    loadPage();
  }, [loadPage]);

  // Infinite scroll via IntersectionObserver
  useEffect(() => {
    if (loading) return;

    const sentinel = sentinelRef.current;
    if (!sentinel || !hasMore) return;

    const observer = new IntersectionObserver(
      (observerEntries) => {
        const first = observerEntries[0];
        if (first.isIntersecting) {
          const lastEntry = entriesRef.current[entriesRef.current.length - 1];
          if (lastEntry) {
            loadPage(lastEntry.id);
          }
        }
      },
      { threshold: 0 },
    );

    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [loading, hasMore, loadPage]);

  // Listen for new entries added from the transcription pipeline
  useEffect(() => {
    const unlisten = events.historyUpdatePayload.listen((event) => {
      const payload: HistoryUpdatePayload = event.payload;
      if (payload.action === "added") {
        setEntries((prev) => [
          payload.entry,
          ...prev.filter((entry) => entry.id !== payload.entry.id),
        ]);
      } else if (payload.action === "updated") {
        setEntries((prev) =>
          prev.map((e) => (e.id === payload.entry.id ? payload.entry : e)),
        );
      }
      // "deleted" and "toggled" are handled by optimistic updates only,
      // so we intentionally ignore them here to avoid double-mutation.
    });

    return () => {
      unlisten.then((fn) => fn());
    };
  }, []);

  const toggleSaved = async (id: number) => {
    // Optimistic update
    setEntries((prev) =>
      prev.map((e) => (e.id === id ? { ...e, saved: !e.saved } : e)),
    );
    try {
      const result = await commands.toggleHistoryEntrySaved(id);
      if (result.status !== "ok") {
        // Revert on failure
        setEntries((prev) =>
          prev.map((e) => (e.id === id ? { ...e, saved: !e.saved } : e)),
        );
      }
    } catch (error) {
      console.error("Failed to toggle saved status:", error);
      // Revert on failure
      setEntries((prev) =>
        prev.map((e) => (e.id === id ? { ...e, saved: !e.saved } : e)),
      );
    }
  };

  const replaceEntry = (entry: HistoryEntry) =>
    setEntries((prev) => prev.map((e) => (e.id === entry.id ? entry : e)));

  const saveCorrection = async (id: number, text: string) => {
    const result = await commands.setHistoryEntryCorrection(id, text);
    if (result.status !== "ok") {
      throw new Error(String(result.error));
    }
    replaceEntry(result.data);
  };

  const discardEdit = async (id: number) => {
    const result = await commands.discardHistoryEntryObserved(id);
    if (result.status !== "ok") {
      throw new Error(String(result.error));
    }
    replaceEntry(result.data);
  };

  const toggleReviewed = async (entry: HistoryEntry) => {
    const reviewed = entry.reviewed_at === null;
    // Optimistic update
    replaceEntry({
      ...entry,
      reviewed_at: reviewed ? Math.floor(Date.now() / 1000) : null,
    });
    try {
      const result = await commands.setHistoryEntryReviewed(entry.id, reviewed);
      if (result.status !== "ok") {
        throw new Error(String(result.error));
      }
      replaceEntry(result.data);
    } catch (error) {
      console.error("Failed to mark entry:", error);
      replaceEntry(entry);
      notify({ title: t("settings.history.reviewError") });
    }
  };

  const getAudioUrl = useCallback(
    async (fileName: string) => {
      try {
        const result = await commands.getAudioFilePath(fileName);
        if (result.status === "ok") {
          if (osType === "linux") {
            const fileData = await readFile(result.data);
            const blob = new Blob([fileData], { type: "audio/wav" });
            return URL.createObjectURL(blob);
          }
          return convertFileSrc(result.data, "asset");
        }
        return null;
      } catch (error) {
        console.error("Failed to get audio file path:", error);
        return null;
      }
    },
    [osType],
  );

  const deleteAudioEntry = async (id: number) => {
    // Optimistically remove
    setEntries((prev) => prev.filter((e) => e.id !== id));
    try {
      const result = await commands.deleteHistoryEntry(id);
      if (result.status !== "ok") {
        throw new Error(String(result.error));
      }
    } catch (error) {
      console.error("Failed to delete entry:", error);
      loadPage();
      throw error;
    }
  };

  const transcribeFile = async () => {
    try {
      await pickAndTranscribeFiles();
    } catch (error) {
      console.error("Failed to pick a file to transcribe:", error);
      notify({ title: t("settings.history.transcribeFailed") });
    }
  };

  const openRecordingsFolder = async () => {
    try {
      const result = await commands.openRecordingsFolder();
      if (result.status !== "ok") {
        throw new Error(String(result.error));
      }
    } catch (error) {
      console.error("Failed to open recordings folder:", error);
    }
  };

  let content: React.ReactNode;

  if (loading) {
    content = (
      <div className="px-4 py-3 text-center text-ink-2">
        {t("settings.history.loading")}
      </div>
    );
  } else if (entries.length === 0 && reads.length === 0) {
    content = (
      <div className="px-4 py-3 text-center text-ink-2">
        {t("settings.history.empty")}
      </div>
    );
  } else {
    content = (
      <>
        <AudioPlayerGroup>
          <div className="divide-y divide-line">
            {reads.map((read) => (
              <FileReadRow key={`read-${read.id}`} read={read} />
            ))}
            {entries.map((entry) => (
              <HistoryEntryComponent
                key={entry.id}
                entry={entry}
                job={jobs[entry.id]}
                onToggleSaved={() => toggleSaved(entry.id)}
                onToggleReviewed={() => toggleReviewed(entry)}
                onSaveCorrection={(text) => saveCorrection(entry.id, text)}
                onDiscardEdit={() => discardEdit(entry.id)}
                onCopyText={() => copyToClipboard(entryText(entry))}
                getAudioUrl={getAudioUrl}
                deleteAudio={deleteAudioEntry}
                retryTranscription={commands.retryHistoryEntryTranscription}
                cancelTranscription={commands.cancelHistoryEntryTranscription}
              />
            ))}
          </div>
        </AudioPlayerGroup>
        {/* Sentinel for infinite scroll */}
        <div ref={sentinelRef} className="h-1" />
      </>
    );
  }

  return (
    <div className="max-w-3xl w-full mx-auto space-y-6">
      <div className="space-y-2">
        <div className="px-4 flex items-center justify-between">
          <div>
            <h2 className="text-xs font-medium text-ink-3 uppercase tracking-wide">
              {t("settings.history.title")}
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <HeaderButton
              onClick={transcribeFile}
              label={t("settings.history.transcribeFile")}
              icon={FilePlus}
            />
            <HeaderButton
              onClick={openRecordingsFolder}
              label={t("settings.history.openFolder")}
              icon={FolderOpen}
            />
          </div>
        </div>
        <div className="bg-background border border-line rounded-lg overflow-visible">
          {content}
        </div>
      </div>
    </div>
  );
};

interface HistoryEntryProps {
  entry: HistoryEntry;
  job?: ActiveJobStatus;
  onToggleSaved: () => void;
  onToggleReviewed: () => Promise<void>;
  onSaveCorrection: (text: string) => Promise<void>;
  onDiscardEdit: () => Promise<void>;
  onCopyText: () => Promise<boolean>;
  getAudioUrl: (fileName: string) => Promise<string | null>;
  deleteAudio: (id: number) => Promise<void>;
  retryTranscription: (id: number) => Promise<void>;
  cancelTranscription: (id: number) => Promise<void>;
}

const HistoryEntryComponent: React.FC<HistoryEntryProps> = ({
  entry,
  job,
  onToggleSaved,
  onToggleReviewed,
  onSaveCorrection,
  onDiscardEdit,
  onCopyText,
  getAudioUrl,
  deleteAudio,
  retryTranscription,
  cancelTranscription,
}) => {
  const { t, i18n } = useTranslation();
  const [showCopied, setShowCopied] = useState(false);
  // Pressed cancel: a running job stops after its current chunk.
  const [cancelling, setCancelling] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [overflows, setOverflows] = useState(false);
  // The correction being written, while editing.
  const [draft, setDraft] = useState<string | null>(null);
  const [savingDraft, setSavingDraft] = useState(false);
  // Pressed mark: wait for it, so two clicks can't land out of order.
  const [marking, setMarking] = useState(false);
  const textRef = useRef<HTMLParagraphElement>(null);

  // Queued or being transcribed in the background.
  const retrying = job !== undefined;
  useEffect(() => {
    if (retrying) setDraft(null);
    else setCancelling(false);
  }, [retrying]);
  const editing = draft !== null;
  const reviewed = entry.reviewed_at !== null;
  const shownText = entryText(entry);
  const hasTranscription = shownText.trim().length > 0;
  // Corrected to nothing: nothing should have come out.
  const correctedToNothing =
    entry.corrected_text !== null && entry.corrected_text.trim() === "";
  // The entry is part of the answer key, so its text mustn't change.
  const locked = reviewed || entry.corrected_text !== null;
  // The user edited the pasted text where it went, and hasn't reviewed it
  // here: the edit is offered as the correction.
  const savedEdit = locked ? null : entry.observed_text;
  const folded = hasTranscription && !retrying && !expanded;

  // Offer "Show more" only when the folded text is actually cut off.
  useLayoutEffect(() => {
    const el = textRef.current;
    if (!el || !folded) return;
    const measure = () => setOverflows(el.scrollHeight > el.clientHeight + 1);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [folded, shownText, editing]);

  const handleLoadAudio = useCallback(
    () => getAudioUrl(entry.file_name),
    [getAudioUrl, entry.file_name],
  );

  const handleCopyText = async () => {
    if (!hasTranscription) {
      return;
    }

    const copied = await onCopyText();
    if (!copied) {
      notify({ title: t("settings.history.copyError") });
      return;
    }

    setShowCopied(true);
    setTimeout(() => setShowCopied(false), 2000);
  };

  const startEditing = () => {
    if (editing) return;
    setDraft(savedEdit ?? shownText);
  };

  // With a saved edit, the check accepts it as the correction.
  const handleToggleReviewed = async () => {
    if (editing || marking) return;
    setMarking(true);
    try {
      if (savedEdit !== null) {
        await onSaveCorrection(savedEdit.trim());
      } else {
        await onToggleReviewed();
      }
    } catch (error) {
      console.error("Failed to accept the edit:", error);
      notify({ title: t("settings.history.correctionError") });
    } finally {
      setMarking(false);
    }
  };

  const handleDiscardEdit = async () => {
    if (marking) return;
    setMarking(true);
    try {
      await onDiscardEdit();
    } catch (error) {
      console.error("Failed to discard the edit:", error);
      notify({ title: t("settings.history.reviewError") });
    } finally {
      setMarking(false);
    }
  };

  const handleSaveDraft = async () => {
    if (draft === null || savingDraft) return;
    setSavingDraft(true);
    try {
      // Trimmed; empty means nothing should have come out.
      await onSaveCorrection(draft.trim());
      setDraft(null);
    } catch (error) {
      console.error("Failed to save correction:", error);
      notify({ title: t("settings.history.correctionError") });
    } finally {
      setSavingDraft(false);
    }
  };

  const handleDraftKeyDown = (
    event: React.KeyboardEvent<HTMLTextAreaElement>,
  ) => {
    // Escape or Enter during an input method's composition belongs to it.
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Escape") {
      event.preventDefault();
      setDraft(null);
    } else if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      void handleSaveDraft();
    }
  };

  const handleDeleteEntry = async () => {
    try {
      await deleteAudio(entry.id);
    } catch (error) {
      console.error("Failed to delete entry:", error);
      notify({ title: t("settings.history.deleteError") });
    }
  };

  const formattedDate = formatDateTime(String(entry.timestamp), i18n.language);

  let progressText = t("settings.history.transcribing");
  if (job?.state === "queued") {
    progressText = t("settings.history.waiting");
  } else if (job?.state === "running" && job.percent > 0) {
    progressText = t("settings.history.transcribingPercent", {
      percent: job.percent,
    });
  }

  return (
    <div className="px-4 py-2 pb-5 flex flex-col gap-3">
      <div className="flex justify-between items-center gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <p className="text-sm font-medium shrink-0">{formattedDate}</p>
          {entry.source_name && (
            <span
              className="flex items-center gap-1 min-w-0 text-sm text-ink-3"
              title={entry.source_name}
            >
              <FileAudio width={14} height={14} className="shrink-0" />
              <span className="truncate">{entry.source_name}</span>
            </span>
          )}
        </div>
        <div className="flex items-center shrink-0">
          <IconButton
            onClick={handleCopyText}
            disabled={!hasTranscription || retrying}
            title={t("settings.history.copyToClipboard")}
          >
            {showCopied ? (
              <Check width={16} height={16} />
            ) : (
              <Copy width={16} height={16} />
            )}
          </IconButton>
          <IconButton
            onClick={startEditing}
            disabled={retrying || editing}
            active={editing}
            title={t("settings.history.edit")}
          >
            <Pencil width={16} height={16} />
          </IconButton>
          <IconButton
            onClick={handleToggleReviewed}
            disabled={retrying || editing || marking}
            active={reviewed}
            title={
              reviewed
                ? t("settings.history.unmarkRight")
                : savedEdit !== null
                  ? t("settings.history.acceptEdit")
                  : t("settings.history.markRight")
            }
          >
            <CircleCheck
              width={16}
              height={16}
              fill={reviewed ? "currentColor" : "none"}
              stroke={reviewed ? "var(--color-background)" : "currentColor"}
            />
          </IconButton>
          <IconButton
            onClick={onToggleSaved}
            active={entry.saved}
            title={
              entry.saved
                ? t("settings.history.unsave")
                : t("settings.history.save")
            }
          >
            <Star
              width={16}
              height={16}
              fill={entry.saved ? "currentColor" : "none"}
            />
          </IconButton>
          {retrying ? (
            <IconButton
              onClick={() => {
                setCancelling(true);
                void cancelTranscription(entry.id);
              }}
              disabled={cancelling}
              title={t("settings.history.cancelTranscription")}
            >
              <X width={16} height={16} />
            </IconButton>
          ) : (
            <IconButton
              onClick={() => retryTranscription(entry.id)}
              disabled={editing || locked}
              title={
                reviewed
                  ? t("settings.history.retranscribeReviewed")
                  : entry.corrected_text !== null
                    ? t("settings.history.retranscribeCorrected")
                    : t("settings.history.retranscribe")
              }
            >
              <RotateCcw width={16} height={16} />
            </IconButton>
          )}
          <IconButton
            onClick={handleDeleteEntry}
            title={t("settings.history.delete")}
          >
            <Trash2 width={16} height={16} />
          </IconButton>
        </div>
      </div>

      {editing ? (
        <div className="flex flex-col gap-2 pb-2">
          <Textarea
            value={draft ?? ""}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={handleDraftKeyDown}
            disabled={savingDraft}
            variant="compact"
            className="w-full"
            autoFocus
          />
          <div className="flex gap-2">
            <Button
              onClick={handleSaveDraft}
              variant="primary"
              size="sm"
              disabled={savingDraft}
            >
              {t("settings.history.saveCorrection")}
            </Button>
            <Button
              onClick={() => setDraft(null)}
              variant="secondary"
              size="sm"
              disabled={savingDraft}
            >
              {t("settings.history.cancelEdit")}
            </Button>
          </div>
        </div>
      ) : (
        <div className="flex flex-col items-start gap-1 pb-2">
          <p
            ref={textRef}
            className={`italic text-sm w-full ${
              retrying
                ? ""
                : hasTranscription
                  ? "text-text select-text cursor-text whitespace-pre-wrap break-words"
                  : "text-ink-3"
            }`}
            style={
              retrying
                ? TRANSCRIBE_PULSE
                : folded
                  ? {
                      display: "-webkit-box",
                      WebkitLineClamp: FOLDED_LINES,
                      WebkitBoxOrient: "vertical",
                      overflow: "hidden",
                    }
                  : undefined
            }
          >
            {retrying && <TranscribePulseKeyframes />}
            {retrying
              ? progressText
              : hasTranscription
                ? shownText
                : correctedToNothing
                  ? t("settings.history.nothingSaid")
                  : entry.source_name
                    ? // Cancelled, interrupted by a quit, or failed.
                      t("settings.history.notTranscribed")
                    : t("settings.history.transcriptionFailed")}
          </p>
          {hasTranscription && !retrying && (expanded || overflows) && (
            <button
              type="button"
              onClick={() => setExpanded(!expanded)}
              className="text-xs font-medium text-ink-3 hover:text-logo-primary cursor-pointer"
            >
              {expanded
                ? t("settings.history.showLess")
                : t("settings.history.showMore")}
            </button>
          )}
          {savedEdit !== null && !retrying && (
            <div className="flex items-start gap-2 w-full pt-1">
              <span className="inline-flex items-center gap-0.5 shrink-0 rounded ps-1.5 pe-0.5 py-0.5 text-[11px] font-medium leading-none bg-text text-background">
                {t("settings.history.edited")}
                <button
                  type="button"
                  onClick={handleDiscardEdit}
                  disabled={marking}
                  aria-label={t("settings.history.discardEdit")}
                  title={t("settings.history.discardEdit")}
                  className="p-0.5 rounded-sm cursor-pointer disabled:cursor-not-allowed"
                >
                  <X width={11} height={11} strokeWidth={2.5} />
                </button>
              </span>
              <p className="text-sm text-ink-2 select-text cursor-text whitespace-pre-wrap break-words min-w-0">
                {savedEdit}
              </p>
            </div>
          )}
        </div>
      )}

      <AudioPlayer onLoadRequest={handleLoadAudio} className="w-full" />
    </div>
  );
};
