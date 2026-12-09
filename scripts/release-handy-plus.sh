#!/usr/bin/env bash
# Build a signed Handy++ release DMG on macOS, ready to notarize.
#
#   scripts/release-handy-plus.sh               # the release
#   scripts/release-handy-plus.sh --test-build  # a test build, see below
#
# A release fails to compile until the Handy++ Speech download source is
# pinned (src-tauri/src/managers/model/handy_plus_speech.rs). --test-build
# lets it through with HANDY_PLUS_ALLOW_UNPINNED_MODEL=1, puts TEST in the
# DMG's name and never notarizes, so it can't be mistaken for the release.
#
# Steps:
#   1. Release build of the .app (`tauri build --bundles app --no-sign`;
#      Tauri's own dmg bundler is not used because it scripts Finder).
#   2. Sign every nested Mach-O, then the app, with the keychain's
#      "Developer ID Application" identity: hardened runtime, secure
#      timestamp, src-tauri/Entitlements.plist on the app.
#   3. If the notarytool profile `handy-plus-notary` exists: submit the app,
#      wait, staple it.
#   4. Build a compressed read-only DMG (Handy++.app plus an /Applications
#      link) with hdiutil and sign it.
#   5. If the profile exists: submit the DMG, wait, staple it, verify.
#      Otherwise stop after signing and say notarization was skipped.
#
# The script never asks for, reads or stores a password. To set up
# notarization once, store an app-specific password with
#   xcrun notarytool store-credentials handy-plus-notary --apple-id <id> --team-id <team>
#
# Output: <target>/release/bundle/dmg/Handy++_<version>_<arch>[_TEST].dmg, where
# <target> is $CARGO_TARGET_DIR or src-tauri/target.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

NOTARY_PROFILE="handy-plus-notary"
ENTITLEMENTS="$ROOT/src-tauri/Entitlements.plist"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/src-tauri/target}"
export CARGO_TARGET_DIR="$TARGET_DIR"

die() { echo "error: $*" >&2; exit 1; }

TEST_BUILD=0
for arg in "$@"; do
  case "$arg" in
    --test-build) TEST_BUILD=1 ;;
    *) die "unknown argument $arg (usage: $0 [--test-build])" ;;
  esac
done

[[ "$(uname)" == "Darwin" ]] || die "macOS only"

# The release check only looks at whether the variable is set, so a release
# must not inherit it from the shell.
if [[ "$TEST_BUILD" == 1 ]]; then
  export HANDY_PLUS_ALLOW_UNPINNED_MODEL=1
  SUFFIX="_TEST"
  echo "Test build: the model source need not be pinned; no notarization"
else
  unset HANDY_PLUS_ALLOW_UNPINNED_MODEL
  SUFFIX=""
fi

# --- Identity (never printed) -------------------------------------------------
IDENTITY=$(security find-identity -v -p codesigning 2>/dev/null \
  | grep '"Developer ID Application' | head -n 1 | awk '{print $2}' || true)
[[ -n "$IDENTITY" ]] || die "no Developer ID Application identity in the keychain"
echo "Signing with the Developer ID identity"

# Keep Tauri from signing or notarizing on its own with whatever is in the env.
unset APPLE_SIGNING_IDENTITY APPLE_CERTIFICATE APPLE_CERTIFICATE_PASSWORD \
  APPLE_ID APPLE_PASSWORD APPLE_TEAM_ID APPLE_API_KEY APPLE_API_ISSUER APPLE_API_KEY_PATH

VERSION=$(/usr/bin/plutil -extract version raw -o - src-tauri/tauri.conf.json)
ARCH=$(uname -m)
[[ "$ARCH" == "arm64" ]] && ARCH="aarch64"

# --- 1. Build -----------------------------------------------------------------
export CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}"
# Panic messages carry source paths; keep the home folder out of the binary.
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }--remap-path-prefix=$HOME=~"
export CFLAGS="${CFLAGS:+$CFLAGS }-ffile-prefix-map=$HOME=~"
export CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-ffile-prefix-map=$HOME=~"
nice -n 19 bun run tauri build --bundles app --no-sign

APP="$TARGET_DIR/release/bundle/macos/Handy++.app"
[[ -d "$APP" ]] || die "build did not produce $APP"

# --- 2. Sign the app, inside out ------------------------------------------------
sign() { codesign --force --timestamp --options runtime --sign "$IDENTITY" "$@"; }

MAIN_EXE="$APP/Contents/MacOS/$(/usr/bin/plutil -extract CFBundleExecutable raw -o - "$APP/Contents/Info.plist")"
# Nested Mach-O files (dylibs, helpers), deepest paths first.
while IFS= read -r f; do
  [[ "$f" == "$MAIN_EXE" ]] && continue
  if file -b "$f" | grep -q 'Mach-O'; then
    echo "Signing nested $(basename "$f")"
    sign "$f"
  fi
done < <(find "$APP/Contents" -type f -not -path '*/_CodeSignature/*' | awk '{print length, $0}' | sort -rn | cut -d' ' -f2-)
# Nested bundles (frameworks, helper apps), if any.
while IFS= read -r b; do
  echo "Signing nested $(basename "$b")"
  sign "$b"
done < <(find "$APP/Contents" -depth -type d \( -name '*.framework' -o -name '*.app' -o -name '*.xpc' \) 2>/dev/null)

sign --entitlements "$ENTITLEMENTS" "$APP"
codesign --verify --deep --strict "$APP"

# --- 3. Notarize the app (only with a stored profile) -------------------------
NOTARIZE=0
if [[ "$TEST_BUILD" == 1 ]]; then
  :
elif out=$(xcrun notarytool history --keychain-profile "$NOTARY_PROFILE" 2>&1); then
  NOTARIZE=1
elif ! grep -q "No Keychain password item found" <<<"$out"; then
  die "notarytool could not use profile $NOTARY_PROFILE: $out"
fi

notarize() { # path
  local log
  log=$(xcrun notarytool submit "$1" --keychain-profile "$NOTARY_PROFILE" --wait 2>&1) || true
  echo "$log"
  if ! grep -q "status: Accepted" <<<"$log"; then
    local id
    id=$(grep -m1 -E '^\s*id:' <<<"$log" | awk '{print $2}')
    die "notarization of $(basename "$1") was not accepted; see: xcrun notarytool log ${id:-<id>} --keychain-profile $NOTARY_PROFILE"
  fi
}

WORK="$TARGET_DIR/release/bundle/dmg-work"
rm -rf "$WORK"
mkdir -p "$WORK"

if [[ "$NOTARIZE" == 1 ]]; then
  echo "Notarizing the app"
  ditto -c -k --keepParent "$APP" "$WORK/Handy++.zip"
  notarize "$WORK/Handy++.zip"
  xcrun stapler staple "$APP"
  xcrun stapler validate "$APP"
fi

# --- 4. DMG ---------------------------------------------------------------------
DMG_DIR="$TARGET_DIR/release/bundle/dmg"
DMG="$DMG_DIR/Handy++_${VERSION}_${ARCH}${SUFFIX}.dmg"
mkdir -p "$DMG_DIR" "$WORK/root"
ditto "$APP" "$WORK/root/Handy++.app"
ln -s /Applications "$WORK/root/Applications"
rm -f "$DMG"
hdiutil create -quiet -volname "Handy++" -srcfolder "$WORK/root" \
  -fs HFS+ -format UDZO -imagekey zlib-level=9 -ov "$DMG"
codesign --force --timestamp --sign "$IDENTITY" "$DMG"
codesign --verify --strict "$DMG"
rm -rf "$WORK"

# --- 5. Notarize the DMG ------------------------------------------------------------
if [[ "$NOTARIZE" == 1 ]]; then
  echo "Notarizing the DMG"
  notarize "$DMG"
  xcrun stapler staple "$DMG"
  xcrun stapler validate "$DMG"
  spctl --assess --type open --context context:primary-signature -vv "$DMG"
  spctl --assess --type execute -vv "$APP"
elif [[ "$TEST_BUILD" == 1 ]]; then
  echo "Notarization skipped: test build."
else
  echo "Notarization skipped: no notarytool profile named $NOTARY_PROFILE."
fi

echo "$DMG"
shasum -a 256 "$DMG"
