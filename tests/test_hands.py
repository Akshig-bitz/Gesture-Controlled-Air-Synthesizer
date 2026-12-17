from types import SimpleNamespace

from hand_tracker import FINGER_TIPS, Hand, assign_labels, is_finger_up
from main import play_hands
from synth import Synth


def landmarks(**changes):
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    for name, (x, y) in changes.items():
        points[int(name[1:])] = SimpleNamespace(x=x, y=y)
    return points


def make_hand(label, raised):
    return Hand(label, [i in raised for i in range(5)], [(0.5, 0.5)] * 5)


def test_finger_up_and_down():
    assert is_finger_up(landmarks(p8=(0.5, 0.2)), 8, "Right")
    assert not is_finger_up(landmarks(p8=(0.5, 0.8)), 8, "Right")


def test_thumb_is_mirrored_between_hands():
    thumb_left = landmarks(p4=(0.3, 0.5))
    assert is_finger_up(thumb_left, FINGER_TIPS[0], "Right")
    assert not is_finger_up(thumb_left, FINGER_TIPS[0], "Left")


def test_two_hands_never_share_a_label():
    assert assign_labels(["Right", "Right"]) == ["Right", "Left"]
    assert assign_labels(["Left", "Right"]) == ["Left", "Right"]


def test_each_hand_controls_its_own_voices():
    synth = Synth()
    play_hands(synth, [make_hand("Right", {1}), make_hand("Left", {0, 4})], "pentatonic")
    assert list(synth.active.nonzero()[0]) == [0, 4, 6]


def test_notes_stop_when_hands_leave():
    synth = Synth()
    play_hands(synth, [make_hand("Left", {0, 1, 2})], "pentatonic")
    play_hands(synth, [], "pentatonic")
    assert not synth.active.any()
