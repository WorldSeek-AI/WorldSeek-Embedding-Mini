#!/bin/sh
# Deploy the model and standalone HTTP service through an authorized ADB connection.
set -eu
caller=$(pwd -P)
cd "$(dirname "$0")/.."
dest=/data/local/tmp/worldseek-mini
adb_cmd() { "${ADB:-adb}" "$@"; }
if [ "$#" -gt 1 ]; then echo 'Usage: install-phone.sh [arm64-QNN-library-directory]' >&2; exit 2; fi
adb_cmd shell mkdir -p "$dest/lib"
if [ "$#" -eq 1 ]; then
    # The caller may pass a directory relative to the calling terminal.
    lib=$(CDPATH= cd -- "$caller" && cd -- "$1" && pwd -P)
    for f in libonnxruntime.so libonnxruntime_providers_qnn.so libQnnHtp.so; do
        [ -f "$lib/$f" ] || { echo "Missing $lib/$f" >&2; exit 1; }
    done
    adb_cmd push --sync "$lib/." "$dest/lib/"
fi
adb_cmd shell test -r "$dest/lib/libQnnHtp.so" || {
    echo 'First install: supply the Android arm64 ONNX Runtime and QNN libraries.' >&2; exit 1;
}
adb_cmd push --sync android/bin/worldseek-server android/bin/qnn_embed android/phone-service.sh \
    tokenizer.json.xz native-embedding.bin text-body-native34.onnx mini-shared.weights \
    vision70-native34.onnx "$dest/"
adb_cmd shell chmod 755 "$dest/worldseek-server" "$dest/qnn_embed" "$dest/phone-service.sh"
echo "Installed in $dest"
