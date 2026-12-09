#!/usr/bin/env bash
# Convert audio to 16 kHz mono 16-bit PCM WAV, the format the detector
# bake-off (src-tauri/examples/vad_bakeoff.rs) reads. macOS only: uses the
# built-in afconvert, which converts files and never plays them.
#
#   scripts/to-16k-mono.sh <input file> <output.wav>
#   scripts/to-16k-mono.sh <input folder> <output folder>
#
# A folder converts every .wav, .aif, .aiff, .m4a, .caf, .mp3 and .flac in it
# (not in subfolders) to <output folder>/<name>.wav. Existing outputs are
# overwritten.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <input file|folder> <output file|folder>" >&2
  exit 2
fi
in=$1
out=$2

convert() {
  afconvert -f WAVE -d LEI16@16000 -c 1 "$1" "$2"
}

if [[ -d "$in" ]]; then
  mkdir -p "$out"
  shopt -s nullglob nocaseglob
  count=0
  for f in "$in"/*.{wav,aif,aiff,m4a,caf,mp3,flac}; do
    name=$(basename "$f")
    convert "$f" "$out/${name%.*}.wav"
    count=$((count + 1))
  done
  echo "converted $count file(s) into $out"
else
  convert "$in" "$out"
fi
