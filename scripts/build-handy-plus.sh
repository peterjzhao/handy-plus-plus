#!/usr/bin/env bash
# Build the Handy++ debug .app bundle on macOS.
#
# Signing: a stable signature lets macOS keep the Accessibility and
# Microphone permissions across rebuilds (ad-hoc signatures change every
# build). The identity is never committed:
#   - set APPLE_SIGNING_IDENTITY yourself (name or SHA-1 hash), or
#   - leave it unset and this script picks the first "Apple Development" or
#     "Developer ID Application" identity in your keychain (by hash), or
#   - set HANDY_PLUS_ADHOC=1 to force the ad-hoc signature from tauri.conf.json.
#
# Output: src-tauri/target/debug/bundle/macos/Handy++.app
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${APPLE_SIGNING_IDENTITY:-}" && "${HANDY_PLUS_ADHOC:-0}" != "1" ]]; then
  hash=$(security find-identity -v -p codesigning 2>/dev/null \
    | grep -E '"(Apple Development|Developer ID Application)' \
    | head -n 1 | awk '{print $2}' || true)
  if [[ -n "$hash" ]]; then
    export APPLE_SIGNING_IDENTITY="$hash"
  fi
fi

if [[ -n "${APPLE_SIGNING_IDENTITY:-}" ]]; then
  echo "Signing with keychain identity ${APPLE_SIGNING_IDENTITY:0:8}..."
else
  echo "Signing ad-hoc"
fi

export CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}"
exec nice -n 19 bun run tauri build --debug --bundles app "$@"
