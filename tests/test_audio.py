"""Audio conversion tests. Skipped automatically if ffmpeg is unavailable."""

import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from app import audio

ffmpeg_missing = shutil.which("ffmpeg") is None
pytestmark = pytest.mark.skipif(ffmpeg_missing, reason="ffmpeg not installed")


def _make_webm(path: Path) -> None:
    """Generate a 1s tone .webm with ffmpeg's synthetic source."""
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:a", "libopus",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def test_convert_to_wav_is_16k_mono(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.settings, "tmp_dir", str(tmp_path))
    webm = tmp_path / "tone.webm"
    _make_webm(webm)

    wav = audio.convert_to_wav(webm)

    assert wav.exists()
    with wave.open(str(wav), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2  # 16-bit PCM


def test_convert_to_wav_raises_on_bad_input(tmp_path):
    bad = tmp_path / "not_audio.webm"
    bad.write_bytes(b"this is not audio")
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        audio.convert_to_wav(bad)


def test_cleanup_removes_files(tmp_path):
    f = tmp_path / "x.wav"
    f.write_text("data")
    audio.cleanup(f)
    assert not f.exists()
    # No error on a missing file.
    audio.cleanup(f)
