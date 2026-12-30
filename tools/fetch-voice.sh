#!/bin/bash
# Puts Siri's Russian voice (Yelena) into assets/voice/.
#
# The voice is Apple's and is not part of this repository: this script copies the files the
# engine reads out of the macOS system assets, where macOS keeps the voice once it has
# downloaded it (README.md, "Where to get the voice").  The asset's folder is named by a hash
# that differs between macOS versions, so the voice is looked up by its Info.plist.
#
# macOS downloads the voice when Siri speaks Russian (System Settings > Siri > Language), and
# `say` without -v then speaks with it.  `say -v Yelena` is another voice that only shares
# the name - not a way to get at this one.
#
#   make voice                           # the same as this script
#   tools/fetch-voice.sh                 # from this Mac's system assets
#   SIRI_VOICE_SRC=DIR tools/fetch-voice.sh
#                                        # from DIR instead: the voice's AssetData folder on
#                                        # another Mac, a backup, a USB stick.  Windows and
#                                        # Linux have no system assets: they take it so.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/assets/voice"
SYS_ASSETS=/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Siri_TextToSpeech
PLISTBUDDY=/usr/libexec/PlistBuddy

# What the engine reads of the asset (src/voice.rs, src/espresso.rs).  The rest of it is
# Apple's own: other vocoders for the Neural Engine and a fallback one, compact voices,
# Apple's front-ends.
FILES=(
  Info.plist
  gryphon.cfg
  symmap.json
  fastspeech2/encoder/model.espresso.net
  fastspeech2/encoder/model.espresso.shape
  fastspeech2/encoder/model.espresso.weights
  fastspeech2/decoder/model.espresso.net
  fastspeech2/decoder/model.espresso.shape
  fastspeech2/decoder/model.espresso.weights
  wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.net
  wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.shape
  wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.weights
)

die() { echo "fetch-voice: $*" >&2; exit 1; }

# plist_value FILE KEY: the value of KEY in the plist, or nothing.
plist_value() {
  [ -x "$PLISTBUDDY" ] || return 0
  "$PLISTBUDDY" -c "Print :$2" "$1" 2>/dev/null || true
}

# The voice on this Mac: the asset whose Info.plist names it "yelena", the newest of several.
find_system_voice() {
  [ -d "$SYS_ASSETS" ] || return 1
  local best='' best_version=0 plist dir version
  while IFS= read -r plist; do
    [ "$(plist_value "$plist" MobileAssetProperties:Name)" = "yelena" ] || continue
    dir="$(dirname "$plist")"
    version="$(plist_value "$plist" MobileAssetProperties:_ContentVersion)"
    [[ "$version" =~ ^[0-9]+$ ]] || version=0
    if [ "$version" -gt "$best_version" ]; then best="$dir" best_version="$version"; fi
  done < <(find "$SYS_ASSETS" -path '*/AssetData/Info.plist' 2>/dev/null)
  [ -n "$best" ] || return 1
  echo "$best"
}

if [ -n "${SIRI_VOICE_SRC:-}" ]; then
  SRC="$SIRI_VOICE_SRC"
else
  SRC="$(find_system_voice)" || die "Siri's Russian voice (Yelena) is not on this Mac.
macOS downloads it when Siri speaks Russian; make it do so once:
  System Settings > Siri > Language > Russian (Russia)
The language can be switched back afterwards: the asset stays.  Then run this again.
(say without -v speaks with that voice; say -v Yelena is another voice that only shares
the name.)"
fi

# everything in place before anything is copied
missing=()
for f in "${FILES[@]}"; do [ -f "$SRC/$f" ] || missing+=("$f"); done
[ ${#missing[@]} -eq 0 ] || die "not Siri's voice: $SRC has no ${missing[*]}"

for f in "${FILES[@]}"; do
  mkdir -p "$DEST/$(dirname "$f")"
  rm -f "$DEST/$f"
  cp "$SRC/$f" "$DEST/$f"
  chmod 644 "$DEST/$f"
done

echo "Siri's voice is in $DEST"
echo "  from    $SRC"
version="$(plist_value "$SRC/Info.plist" MobileAssetProperties:_ContentVersion)"
[ -n "$version" ] && echo "  version $version ($(du -sh "$DEST" | cut -f1))"
