"""Thin wrappers around the ffmpeg / ffprobe command-line tools."""
import json
import subprocess
from pathlib import Path

import numpy as np


class FFmpegError(RuntimeError):
    pass


def run(args: list[str], timeout: int = 1800) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)]
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise FFmpegError(f"ffmpeg failed: {p.stderr.strip()[-800:]}")


def probe(path: str | Path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise FFmpegError(f"ffprobe failed: {p.stderr.strip()[-400:]}")
    return json.loads(p.stdout)


def duration(path: str | Path) -> float:
    return float(probe(path)["format"]["duration"])


def video_size(path: str | Path) -> tuple[int, int]:
    s = next(s for s in probe(path)["streams"] if s["codec_type"] == "video")
    return int(s["width"]), int(s["height"])


def has_audio(path: str | Path) -> bool:
    return any(s["codec_type"] == "audio" for s in probe(path)["streams"])


class FrameWriter:
    """Pipe raw RGB frames (numpy HxWx3 uint8 or PIL images) into an H.264 video file."""

    def __init__(self, path: str | Path, width: int, height: int, fps: int = 30, crf: int = 22):
        """crf: H.264 quality, 18 (big, best) .. 30 (small); 22 is a good default."""
        self.path, self.size = Path(path), (width, height)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", str(crf), "-pix_fmt", "yuv420p", str(self.path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame) -> None:
        arr = np.asarray(frame.convert("RGB") if hasattr(frame, "convert") else frame, dtype=np.uint8)
        if arr.shape[1::-1] != self.size:
            raise ValueError(f"frame size {arr.shape[1::-1]} != {self.size}")
        self.proc.stdin.write(arr.tobytes())

    def close(self) -> Path:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise FFmpegError(f"frame encode failed: {err[-800:]}")
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:
            self.proc.kill()


def mux(video: Path, audio: Path, out: Path) -> Path:
    """Combine a silent video and a WAV/MP3 into an MP4 (AAC audio), length of the video."""
    run(["-i", video, "-i", audio, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
         "-shortest", "-movflags", "+faststart", out])
    return out


def concat(clips: list[Path], out: Path) -> Path:
    """Join MP4 clips that share size/fps/codecs (re-encodes for safety)."""
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(c).resolve()}'\n" for c in clips))
    run(["-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", out])
    lst.unlink(missing_ok=True)
    return out


def thumbnail(video: Path, out: Path, at: float = 0.5) -> Path:
    run(["-ss", f"{at:.2f}", "-i", video, "-frames:v", "1", "-vf", "scale=360:-2", out])
    return out


def burn_subtitles(video: Path, ass_file: Path, out: Path) -> Path:
    esc = str(Path(ass_file).resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    run(["-i", video, "-vf", f"ass='{esc}'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", out])
    return out


def normalize(src: Path, out: Path, width: int = 720, height: int = 1280, fps: int = 24,
              volume: float = 1.0, loudness: bool = True) -> Path:
    """Re-encode any clip (e.g. from an AI model) to exactly width x height at fps, H.264 + AAC 44.1 kHz stereo.
    The picture is scaled to cover the frame and centre-cropped; a silent track is added if the clip has no audio.
    loudness=True evens the sound out to a standard level for social video (about -16 LUFS) before `volume`.
    Clips made this way can be joined with concat()."""
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
          f"fps={fps},setsar=1,format=yuv420p")
    if has_audio(src):
        af = ("loudnorm=I=-16:TP=-1.5:LRA=11," if loudness else "") + f"volume={volume},aresample=44100"
        run(["-i", src, "-vf", vf, "-af", af, "-ac", "2", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out])
    else:
        run(["-i", src, "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-vf", vf, "-map", "0:v", "-map", "1:a",
             "-shortest", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-movflags",
             "+faststart", out])
    return out
