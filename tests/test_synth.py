import numpy as np
import pytest

from synth import MAX_ECHO, VOICES, WAVEFORMS, Synth, midi_to_freq, note_name, position_to_freq, waveform


def play(synth, blocks, size=512):
    return np.concatenate([synth.render(size) for _ in range(blocks)])


@pytest.mark.parametrize("kind", WAVEFORMS)
def test_waveforms_stay_in_range(kind):
    wave = waveform(kind, np.linspace(0, 3, 5000))
    assert np.abs(wave).max() <= 1.0
    assert wave.max() > 0.5 and wave.min() < -0.5


def test_note_has_the_right_pitch():
    synth = Synth()
    synth.note_on(0, 440.0)
    audio = play(synth, 100)[4410:]
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    peak = np.fft.rfftfreq(len(audio), 1 / synth.sample_rate)[spectrum.argmax()]
    assert peak == pytest.approx(440, abs=2)


def test_never_clips_with_everything_on():
    synth = Synth()
    synth.set_echo(MAX_ECHO)
    for voice in range(VOICES):
        synth.note_on(voice, 440.0)
    assert np.abs(play(synth, 400)).max() <= 1.0


def test_pitch_change_does_not_click():
    steady, moving = Synth(), Synth()
    steady.note_on(0, 440.0)
    quiet = np.abs(np.diff(play(steady, 80))).max()
    blocks = []
    for i in range(80):
        moving.note_on(0, 440.0 + 5 * (i % 2))
        blocks.append(moving.render(512))
    assert np.abs(np.diff(np.concatenate(blocks))).max() < 1.1 * quiet


def test_note_off_fades_to_silence():
    synth = Synth()
    synth.note_on(0, 440.0)
    play(synth, 20)
    synth.note_off(0)
    tail = play(synth, 40)
    assert np.abs(tail[:200]).max() > 0.01
    assert np.abs(tail[-512:]).max() == 0


def test_positions_snap_to_the_scale():
    assert position_to_freq(0) == pytest.approx(midi_to_freq(48))
    assert position_to_freq(1) == pytest.approx(midi_to_freq(84))
    names = {note_name(position_to_freq(x))[:-1] for x in np.linspace(0, 1, 200)}
    assert names == {"C", "D", "E", "G", "A"}
    assert note_name(440.0) == "A4"
