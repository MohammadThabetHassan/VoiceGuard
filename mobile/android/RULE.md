# How the app decides, and how well

## A recording

It is cut into pieces of 4 seconds, one every 2 seconds, at most 30. The model scores each; the mean counts. Above **-0.678** it sounds AI-made, below **-4.602** human, in between the app says "not sure". Both lines were set on development clips: 98% and 90% of the real ones lie below them.

## A call

A call has no end, it has silences, and on speaker the microphone also hears the owner of the phone.

1. Every 2 seconds the app looks at the last 4 seconds.
2. Silence does not count. A piece needs at least 1.5 seconds of voice: 20 ms frames 9 dB above the room (the quietest tenth of the last 30 seconds) and above -62 dB.
3. The last 6 pieces that count decide, at least 3. They say "human", "not sure" or AI-made.
4. The red line is stricter than for a file, **2.706** (99.5% of the real development clips lie below it), because a call is judged again every 2 seconds. It is crossed when the mean and at least two thirds of the pieces are above it.
5. The warning comes when this holds twice in a row, and it stays until the user stops.
6. **Quiet calls** (since 0.3). A fainter piece, at least 1 second of voice 7 dB above the room, is scored too. It can only bring the warning: while one is among the last 6 pieces, the mean has to be 1.5 above the red line. It never decides what the screen says, or a noisy room would fill it with "not sure". The rule of points 2 to 5 runs beside it unchanged, so no warning is lost.
7. After 20 seconds on speaker without three clear pieces, or without any since then, the app says: "I can hardly hear the other person. Turn the call volume up."

If the call is not on speaker, only the owner would be heard. Then the app judges nothing and asks for the speaker.

## Results (31 December 2026)

Every mark was written down before its test. Real people wrongly called AI-made matter as much as missed AI voices, so both are shown.

| Test, with the 8-bit file that runs on the phone | Result | Mark |
|---|---|---|
| ArA-DF contest tests, equal error rate | 2.3% and 2.2% | at most 8% |
| ArFake (Emirati), equal error rate | 9.5% | at most 15% |
| Clones from XTTS and IndexTTS-2 caught | 100 and 99 of 100 | at least 90 |
| Real English readers called fake | 1 of 100 | at most 4 |
| Real clips of Emirati TV called fake | 1 of 627 | at most 20 |
| 150 new Common Voice speakers called fake | 1 of 280 clips | at most 14 |
| **Shouting, 10 people at home, BERSt, called fake** | **0 of 81 stretches** (46 before this version) | at most 16 |
| The same people, normal voice | 0 of 96 (29 before) | at most 10 |
| **Strong anger, 24 other actors, RAVDESS, called fake** | **1 of 96** (57 before) | at most 10 |
| 80 simulated phone calls (8 kHz) | 40 of 40 clones caught, 0 of 40 people called fake | |

**Through the loudspeaker and microphone of a real phone** (one Galaxy S22 Ultra, one room, 62 clips):

| | Over the red line of a call | Called human |
|---|---|---|
| English AI voices | 20 of 20 | 0 |
| Arabic AI voices of kinds it has learned | 9 of 12 (the mark was 11: **missed**) | 1 |
| Arabic AI voices of a system it has not learned (MMS) | 1 of 10 | 2 |
| Real people, English and Arabic | 0 of 20 | 17 (3 "not sure") |

**A call turned down** (0.3, 2 January 2027, the same phone in a quiet room; three AI voices, two of them Arabic, and five real speakers, 30 calls). Both rules judged the same sound:

| Call volume, of 8 | AI calls warned, 0.2 | AI calls warned, 0.3 | Real speakers warned |
|---|---|---|---|
| 8 | 3 of 3 | 3 of 3 | 0 of 5 |
| 5 | 3 of 3 | 3 of 3 | 0 of 5 |
| 3 | 1 of 3 | **2 of 3** | not played |
| 2 | 0 of 3 | **1 of 3** | not played |
| 1 | 0 of 3 | 0 of 3 | 0 of 5 |

The marks for this test were at least as many warnings as 0.2, and no real speaker: held. In simulation the new rule missed its first mark by one (109 of 150 quiet AI calls warned, wanted 110, before 58) and was repaired once more before it went on the phone. Three voices on one phone are a small test.

One piece of 4 seconds takes 0.12 to 0.29 seconds on that phone. Loading takes 0.4 seconds.

## What is weak

- **Music behind a voice.** The model has not been trained with it. In our own check, about a third of real voices with film music were called fake.
- **Arabic AI voices on speaker**, above all from systems it does not know: mostly "not sure" instead of a warning.
- **Music in a call.** In simulated calls 7 of 296 real people with music behind them got the warning.
- **Strong fear** in a real voice: 26 of 96 clips over the line for files. As simulated calls, 1 of 24 actors got the warning and 8 were "not sure".
- **Very quiet calls:** at the lowest volume the microphone hears almost nothing. The app then asks for more volume.
- Older Arabic systems such as MMS and some Fish Audio voices.
- Not tested: other phones, both people talking at once, a long real call.
