# VoiceGuard for Android

Listens to a call on speaker, or checks a voice note, and says whether the voice sounds AI-made. Everything happens on the phone: the app has no internet permission, and it never stores or sends sound.

**A research prototype. It can be wrong**, and it cannot tell whether a real person is lying.

## What it does

- Starts by itself when a call begins, in the phone app or in a call app, and shows a badge on top of it.
- When the voice sounds AI-made: the phone vibrates, a dark screen lights up, and a red page says what to do.
- When the call is too quiet to judge, it asks you to turn the volume up.
- Checks voice notes, audio files and videos shared from any app.
- Keeps a history of the results. English and Arabic.

The ring around the ball is the voice itself, a quarter of a second per stroke: round means human, square means AI-made, hollow means not sure. It can be read without colour.

## What it needs

Android 12 or newer, a 64-bit phone, the microphone ("While using the app"), and VoiceGuard's switch under Accessibility. Android hands an app the sound of a call only while such a switch is on. The service asks for no events and no screen content. Leave its shortcut off: one press on it would switch VoiceGuard off during a call. The call has to be on speaker.

## The model

The first 4 of 24 layers of W2V-BERT 2.0 (MIT) with a small head, 98 million weights, stored in 8 bit: 99.8 MB. It was taught by VoiceGuard's large detector. **The model file is not published:** parts of its training data are licensed for research only. The code is complete without it, but `build.sh` needs a model with the same input and output (`sound`: 1 x 64,000 samples; `score`: one number).

How a call is judged, the marks that were written before the tests, and all results: [RULE.md](RULE.md).

## Build

`build.sh` uses Google's build tools directly, no Gradle. The variables it needs are listed at its top. It runs `test/LiveCheck.java` first, and it stops if the decision lines differ from the model's, if the model got compressed, or if a permission for internet or storage appears.

`test/caller` is a staged call for tests: it takes the phone's call state as a call app does and plays clips on speaker. `test/Probe.java` plays clips through the phone's own loudspeaker and scores what its microphone hears.

## Credits

ONNX Runtime (MIT), W2V-BERT 2.0 (MIT). Shouted and distant speech: BERSt (CC BY 4.0). Example voices: LibriSpeech (CC BY 4.0) and Kokoro (Apache 2.0).
