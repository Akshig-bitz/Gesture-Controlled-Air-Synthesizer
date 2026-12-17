# Gesture-Controlled Air Synthesizer

Play a ten-voice synthesizer in the air. A webcam tracks both hands, every raised finger plays its own note, and the sound is generated live in Python.



https://github.com/user-attachments/assets/bafd3814-0d1f-4f3f-864d-d5ad416b0f29



![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Features

- **Two hands, ten voices:** five waveforms per hand, all playable at once
- **Always in tune:** pitch snaps to a pentatonic, major or chromatic scale, or glides freely
- **Synthesized live with NumPy:** no audio files, with smooth pitch changes and an echo you control by hand height
- **On-screen feedback:** the note and waveform appear above each raised finger
- **Built-in recorder:** save a performance as a video with sound
- **Sample mode:** trigger recorded sounds instead of the synth

## Controls

| Gesture | Effect |
|---|---|
| Raise a finger | Plays its note |
| Lower it, or take the hand away | Note fades out |
| Move left or right | Lower or higher pitch (C3 to C6) |
| Move up or down | Less or more echo |
| Press `q` | Quit |

| Finger | Thumb | Index | Middle | Ring | Pinky |
|---|---|---|---|---|---|
| **Sound** | Sine | Square | Triangle | Saw | Sine with harmonics |

## Setup

You need a webcam and **Python 3.11 or 3.12** (MediaPipe 0.10.21 does not support 3.13).

**Windows**

```
git clone https://github.com/Akshig-bitz/Gesture-Controlled-Air-Synthesizer.git
cd Gesture-Controlled-Air-Synthesizer
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

**macOS / Linux**

```
git clone https://github.com/Akshig-bitz/Gesture-Controlled-Air-Synthesizer.git
cd Gesture-Controlled-Air-Synthesizer
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

On Linux, also install PortAudio (`sudo apt install libportaudio2`).

### Options

In the commands below, `python` means the one inside `.venv`, as above.

| Command | What it does |
|---|---|
| `python main.py --scale major` | Choose `pentatonic`, `major`, `chromatic` or `free` |
| `python main.py --record demo.mp4` | Save a video with sound |
| `python main.py --camera 1` | Use a different webcam |
| `python sample_player.py` | Trigger recorded loops |
| `python sample_player.py --bank notes` | Trigger recorded notes |

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe<br>21 points per hand]
    B --> C[Which fingers<br>are raised?]
    C --> D[Position to<br>note and echo]
    D --> E[10-voice synth]
    E --> F[Speakers]
```

- **Finger detection:** a finger is up when its tip is above its middle joint. Thumbs open sideways, so they are checked in opposite directions on the left and right hand.
- **No clicks:** each voice keeps a running phase, so the wave stays continuous when the pitch changes. Short fades smooth the start and end of notes.
- **No clipping:** a soft limiter runs after the echo, so the output never goes past full volume.
- **Two threads:** the sound card asks for audio on its own thread, so a slow video frame does not interrupt the sound.

## Accuracy

I checked finger counting on photos showing 1 to 5 raised fingers from the public [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset). Where MediaPipe found the hand with the expected left/right label (563 of 1,032 small, low-resolution photos), the finger count was right in **97%** (546 of 563).

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Runs the app: camera, controls and display |
| `hand_tracker.py` | Finds hands and raised fingers |
| `synth.py` | Generates the sound |
| `recorder.py` | Saves video with sound |
| `sample_player.py` | Plays recorded sounds instead |
| `tests/` | Automated tests that need no webcam or speakers |

To run the tests: `python -m pip install pytest`, then `python -m pytest`.

## Limitations

- Works best with palms facing the camera, fingers pointing up and good light
- Tucking the thumb across the palm is sometimes read as a raised thumb
- Finger rules are hand-written; a trained gesture classifier would handle more hand angles

## License

Code is under the [MIT License](LICENSE). The recordings in `sounds/` are not covered by it.
