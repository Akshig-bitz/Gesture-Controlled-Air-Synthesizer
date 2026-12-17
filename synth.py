"""Audio engine: ten independent voices (one per finger) plus an echo.

This file knows nothing about cameras or hands, so it can be tested offline.
"""
import numpy as np

SAMPLE_RATE = 44100
VOICES = 10                # 5 fingers x 2 hands
VOICE_GAIN = 0.18          # headroom so that many fingers can play together
ATTACK_SECONDS = 0.01      # short fades stop notes from clicking on and off
RELEASE_SECONDS = 0.12
ECHO_SECONDS = 0.35
MAX_ECHO = 0.6

# One waveform per finger: thumb, index, middle, ring, pinky.
WAVEFORMS = ("sine", "square", "triangle", "saw", "harmonics")

# Square and saw sound louder than a sine of the same height, so turn them down.
LOUDNESS = {"sine": 1.0, "square": 0.45, "triangle": 1.0, "saw": 0.55, "harmonics": 0.8}

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
SCALES = {
    "pentatonic": (0, 2, 4, 7, 9),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "chromatic": tuple(range(12)),
}
LOWEST_NOTE = 48           # MIDI number of C3
OCTAVES = 3


def waveform(kind, cycles):
    """Return a wave between -1 and 1. `cycles` is the phase in whole cycles."""
    p = cycles % 1.0
    if kind == "sine":
        return np.sin(2 * np.pi * p)
    if kind == "square":
        return np.where(p < 0.5, 1.0, -1.0)
    if kind == "triangle":
        return 2 * np.abs(2 * p - 1) - 1
    if kind == "saw":
        return 2 * p - 1
    if kind == "harmonics":
        a = 2 * np.pi * p
        mix = np.sin(a) + 0.5 * np.sin(2 * a) + 0.25 * np.sin(3 * a) + 0.125 * np.sin(4 * a)
        return mix / 1.875
    raise ValueError(f"unknown waveform: {kind}")


def midi_to_freq(note):
    return 440.0 * 2 ** ((note - 69) / 12)


def note_name(freq):
    note = int(round(69 + 12 * np.log2(freq / 440.0)))
    return f"{NOTE_NAMES[note % 12]}{note // 12 - 1}"


def position_to_freq(x, scale="pentatonic"):
    """Map a horizontal position (0 = left, 1 = right) to a frequency.

    With a scale name the pitch snaps to the nearest note; "free" glides.
    """
    x = min(max(float(x), 0.0), 1.0)
    if scale == "free":
        return midi_to_freq(LOWEST_NOTE + 12 * OCTAVES * x)
    steps = SCALES[scale]
    degree = int(round(x * len(steps) * OCTAVES))
    octave, step = divmod(degree, len(steps))
    return midi_to_freq(LOWEST_NOTE + 12 * octave + steps[step])


class Synth:
    """Set voices from the video loop; the sound card pulls audio with render()."""

    def __init__(self, sample_rate=SAMPLE_RATE):
        self.sample_rate = sample_rate
        # Written by the video loop
        self.active = np.zeros(VOICES, dtype=bool)
        self.target_freq = np.full(VOICES, 440.0)
        self.echo = 0.0
        # Owned by the audio thread
        self._freq = np.full(VOICES, 440.0)
        self._amp = np.zeros(VOICES)
        self._phase = np.zeros(VOICES)
        self._echo = 0.0
        self._buffer = np.zeros(int(ECHO_SECONDS * sample_rate))
        self._pos = 0

    def note_on(self, voice, freq):
        self.target_freq[voice] = freq
        self.active[voice] = True

    def note_off(self, voice):
        self.active[voice] = False

    def set_echo(self, amount):
        self.echo = min(max(float(amount), 0.0), MAX_ECHO)

    def render(self, frames):
        """Return the next `frames` samples, always within -1 and 1."""
        dry = np.zeros(frames)
        for voice in range(VOICES):
            dry += self._render_voice(voice, frames)
        # The limiter comes last, so the echo can never push the sound past 1.
        return np.tanh(self._add_echo(dry * VOICE_GAIN)).astype(np.float32)

    def _render_voice(self, voice, frames):
        target_amp = 1.0 if self.active[voice] else 0.0
        amp = self._amp[voice]
        if amp == 0.0 and target_amp == 0.0:
            return 0.0

        target_freq = self.target_freq[voice]
        # A silent voice starts on its note; a sounding one glides to it.
        start_freq = target_freq if amp == 0.0 else self._freq[voice]
        ramp = np.arange(1, frames + 1) / frames
        freq = start_freq + (target_freq - start_freq) * ramp

        # Adding up the phase keeps the wave continuous when the pitch moves.
        phase = self._phase[voice] + np.cumsum(freq) / self.sample_rate

        steps = np.arange(1, frames + 1) / self.sample_rate
        if target_amp > amp:
            envelope = np.minimum(amp + steps / ATTACK_SECONDS, 1.0)
        else:
            envelope = np.maximum(amp - steps / RELEASE_SECONDS, target_amp)

        self._freq[voice] = target_freq
        self._phase[voice] = phase[-1] % 1.0
        self._amp[voice] = envelope[-1]
        kind = WAVEFORMS[voice % len(WAVEFORMS)]
        return waveform(kind, phase) * envelope * LOUDNESS[kind]

    def _add_echo(self, dry):
        wet = np.empty_like(dry)
        amount = np.linspace(self._echo, self.echo, len(dry))
        self._echo = self.echo
        size = len(self._buffer)
        done = 0
        while done < len(dry):
            count = min(len(dry) - done, size - self._pos)
            here = slice(self._pos, self._pos + count)
            part = slice(done, done + count)
            wet[part] = dry[part] + amount[part] * self._buffer[here]
            self._buffer[here] = wet[part]
            self._pos = (self._pos + count) % size
            done += count
        return wet
