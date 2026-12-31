# How the app decides, and how well

## A recording

It is cut into pieces of 4 seconds, one every 2 seconds, at most 30. The model scores each; the mean counts. Above **-0.678** it sounds AI-made, below **-4.602** human, in between the app says "not sure". Both lines were set on development clips: 98% and 90% of the real ones lie below them.

## A call

A call has no end, it has silences, and on speaker the microphone also hears the owner of the phone.

1. Every 2 seconds the app looks at the last 4 seconds.
2. Silence does not count. A piece needs at least 1.5 seconds of voice: 20 ms frames 9 dB above the room (the quietest tenth of the last 30 seconds) and above -62 dB.
3. The last 6 pieces that count decide, at least 3.
4. The red line is stricter than for a file, **2.706** (99.5% of the real development clips lie below it), because a call is judged again every 2 seconds. It is crossed when the mean and at least two thirds of the pieces are above it.
5. The warning comes when this holds twice in a row, and it stays until the user stops.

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

One piece of 4 seconds takes 0.12 to 0.29 seconds on that phone. Loading takes 0.4 seconds.

## What is weak

- **Music behind a voice.** The model has not been trained with it. In our own check, about a third of real voices with film music were called fake.
- **Arabic AI voices on speaker**, above all from systems it does not know: mostly "not sure" instead of a warning.
- **Strong fear** in a real voice: 26 of 96 clips over the line for files.
- Older Arabic systems such as MMS and some Fish Audio voices.
- Not tested: other phones, both people talking at once, a long real call.
