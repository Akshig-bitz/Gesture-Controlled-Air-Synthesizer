"""Saves the video window and the synth's own sound together as one MP4."""
import os
import subprocess
import tempfile
import threading
import wave

import cv2
import numpy as np

VIDEO_FPS = 30


class Recorder:
    def __init__(self, path, sample_rate):
        self.path = path
        self.sample_rate = sample_rate
        self._folder = tempfile.TemporaryDirectory()
        self._video_path = os.path.join(self._folder.name, "video.avi")
        self._audio_path = os.path.join(self._folder.name, "audio.wav")
        self._video = None
        self._frames = 0
        self._audio = []
        self._samples = 0
        self._lock = threading.Lock()
        self._recording = False

    def add_audio(self, samples):
        """Called from the audio thread. Starts counting at the first frame."""
        with self._lock:
            if self._recording:
                self._audio.append(samples.copy())
                self._samples += len(samples)

    def add_frame(self, frame):
        """Repeat or skip frames so the video keeps pace with the sound."""
        if self._video is None:
            height, width = frame.shape[:2]
            codec = cv2.VideoWriter_fourcc(*"MJPG")
            self._video = cv2.VideoWriter(self._video_path, codec, VIDEO_FPS, (width, height))
            with self._lock:
                self._recording = True
        with self._lock:
            seconds = self._samples / self.sample_rate
        while self._frames <= seconds * VIDEO_FPS:
            self._video.write(frame)
            self._frames += 1

    def save(self):
        """Join picture and sound. Returns False if nothing was recorded."""
        with self._lock:
            self._recording = False
            audio = np.concatenate(self._audio) if self._audio else np.zeros(0)
        if self._video is None or len(audio) == 0:
            self._folder.cleanup()
            return False
        self._video.release()
        with wave.open(self._audio_path, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(self.sample_rate)
            out.writeframes((audio * 32767).astype("<i2").tobytes())

        import imageio_ffmpeg   # only needed when recording
        subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-i", self._video_path, "-i", self._audio_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
            "-vf", "scale='min(960,iw)':-2",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest",
            self.path,
        ], check=True)
        self._folder.cleanup()
        return True
