#!/usr/bin/env bash
# Checks, builds and signs voiceguard.apk with Google's build tools only, no Gradle.
#   ANDROID_JAR   platforms/android-31/android.jar
#   BUILD_TOOLS   build-tools/34.0.0
#   ORT_AAR       the unpacked onnxruntime-android 1.23.2 .aar
#   VG_MODEL      the phone model (ONNX, 4 s of 16 kHz sound in, one score out); not published, see README.md
#   VG_LINES      its lines.json: line_unsure, line_fake, line_call
#   VG_EXAMPLES   a folder with real.wav and ai.wav, the two example voices
#   KEYSTORE, KEYSTORE_PASS   the signing key; without them a test key is made
set -euo pipefail; cd "$(dirname "$0")"
for v in ANDROID_JAR BUILD_TOOLS ORT_AAR VG_MODEL VG_LINES VG_EXAMPLES; do [ -e "${!v:-/nonexistent}" ] || { echo "$v is not set or does not exist"; exit 1; }; done
T="$BUILD_TOOLS"; case "$(uname -s)" in MINGW*|MSYS*) X=.exe; SEP=";";; *) X=; SEP=":";; esac; J=; [ -n "${JAVA_HOME:-}" ] && { J="$JAVA_HOME"; [ -n "$X" ] && J="$(cygpath "$J")"; J="$J/bin/"; }
PY="$(command -v python3 || command -v python)"
"$PY" - "$VG_LINES" <<'P'
import json, re, sys
L = json.load(open(sys.argv[1])); s = open("src/ae/voiceguard/app/Detector.java").read(); u, f = map(float, re.search(r"UNSURE = (-?[\d.]+), FAKE = (-?[\d.]+)", s).groups()); w = float(re.search(r"WARN = ([\d.]+)", open("src/ae/voiceguard/app/Live.java").read()).group(1))
if max(abs(u - L["line_unsure"]), abs(f - L["line_fake"]), abs(w - L["line_call"])) > 1e-3: sys.exit("the lines in Detector.java and Live.java are not those of this model")
P
rm -rf out; mkdir -p out/check out/classes out/lib/arm64-v8a out/assets
"${J}javac" -cp "$ORT_AAR/classes.jar" -d out/check src/ae/voiceguard/app/{Detector,Live,Track,Resampler}.java test/{Bench,LiveCheck}.java; "${J}java" -cp out/check ae.voiceguard.app.LiveCheck
cp "$VG_MODEL" out/assets/model.onnx; cp "$VG_EXAMPLES/real.wav" "$VG_EXAMPLES/ai.wav" out/assets/
"$T/aapt2$X" compile --dir res -o out/res.zip; "$T/aapt2$X" link -I "$ANDROID_JAR" --manifest AndroidManifest.xml -A out/assets -0 onnx -0 wav --java out/gen -o out/raw.apk out/res.zip
"${J}javac" -Xlint:-options -source 11 -target 11 -encoding UTF-8 -cp "$ANDROID_JAR$SEP$ORT_AAR/classes.jar" -d out/classes $(find src out/gen -name '*.java')
(cd out/classes && "${J}jar" cf ../classes.jar .); "${J}java" -cp "$T/lib/d8.jar" com.android.tools.r8.D8 --release --min-api 31 --lib "$ANDROID_JAR" --output out out/classes.jar "$ORT_AAR/classes.jar"
cp "$ORT_AAR"/jni/arm64-v8a/*.so out/lib/arm64-v8a/; (cd out && "${J}jar" uf raw.apk classes.dex lib)
unzip -v out/raw.apk assets/model.onnx | grep -q Stored || { echo "the model got compressed: it could not be read in place"; exit 1; }
"$T/zipalign$X" -f 4 out/raw.apk out/aligned.apk
if [ -z "${KEYSTORE:-}" ]; then KEYSTORE=out/test.jks; KEYSTORE_PASS=testkey; "${J}keytool" -genkeypair -keystore "$KEYSTORE" -storepass "$KEYSTORE_PASS" -alias test -keyalg RSA -keysize 3072 -validity 3650 -dname "CN=VoiceGuard test" 2>/dev/null; fi
"${J}java" -jar "$T/lib/apksigner.jar" sign --ks "$KEYSTORE" --ks-pass "pass:$KEYSTORE_PASS" --out voiceguard.apk out/aligned.apk
P=$("$T/aapt2$X" dump permissions voiceguard.apk | sed -n "s/.*uses-permission: name='\([^']*\)'.*/\1/p" | sort | paste -sd' ' -)
case "$P" in *INTERNET*|*NETWORK*|*STORAGE*) echo "a permission that must not be there: $P"; exit 1;; esac
echo "voiceguard.apk | permissions: $P"
