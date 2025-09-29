#!/usr/bin/env python3
import sys
import os
import subprocess
import math
import tempfile
from pathlib import Path
import webrtcvad
import wave
import contextlib
import numpy as np
import soundfile as sf
import whisper
import whisperx
import torch

# ------------ Configurable params ------------
VAD_AGGRESSIVENESS = 2      # 0..3 (0 = less aggressive, 3 = most aggressive)
FRAME_MS = 30               # frame size for VAD (10/20/30 ms typical)
SILENCE_PADDING_MS = 300    # pad each segment by this amount (ms)
MIN_SEGMENT_MS = 300        # drop segments shorter than this (ms)
MAX_SEGMENT_MS = 30_000     # max segment length (ms) before forcing a split
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov"}
# ---------------------------------------------

def get_device_and_type():
    """Return best device and compute_type automatically."""
    if torch.cuda.is_available():
        return "cuda", "float16"   # fast + memory efficient
    elif torch.backends.mps.is_available():
        return "mps", "float16"    # Apple Silicon Metal
    else:
        return "cpu", "float32"    # fallback for CPUs

def extract_audio_to_wav(video_path: Path, out_wav: Path):
    # ensure 16 kHz mono PCM WAV for webrtcvad
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-ar", "16000", "-ac", "1", "-f", "wav", str(out_wav)
    ]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def read_wave(path):
    with contextlib.closing(wave.open(str(path), "rb")) as wf:
        num_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.getnframes()
        pcm_data = wf.readframes(frames)
    return pcm_data, sample_rate, sample_width, num_channels

def frame_generator(frame_ms, audio, sample_rate, sample_width):
    n = int(sample_rate * (frame_ms / 1000.0) * sample_width)
    offset = 0
    timestamp = 0.0
    duration = (float(frame_ms) / 1000.0)
    while offset + n <= len(audio):
        yield audio[offset:offset + n], timestamp
        timestamp += duration
        offset += n

def vad_collector(sample_rate, frame_ms, padding_ms, vad, audio):
    frames = list(frame_generator(frame_ms, audio, sample_rate, 2))
    num_padding_frames = int(padding_ms / frame_ms)
    voiced_frames = []
    triggered = False
    segment_start = None
    results = []

    for i, (frame, ts) in enumerate(frames):
        is_speech = vad.is_speech(frame, sample_rate)
        if is_speech and not triggered:
            triggered = True
            segment_start = ts
            voiced_frames = [frame]
        elif is_speech and triggered:
            voiced_frames.append(frame)
        elif not is_speech and triggered:
            # end of segment
            segment_end = ts + (frame_ms / 1000.0)
            results.append((segment_start, segment_end))
            triggered = False
            voiced_frames = []
        else:
            # silence and not triggered
            pass

    # if still triggered at end
    if triggered and segment_start is not None:
        segment_end = frames[-1][1] + (frame_ms / 1000.0)
        results.append((segment_start, segment_end))

    return results

def ms_round(x_seconds):
    return int(round(x_seconds * 1000.0))

def srt_timestr(seconds_float):
    ms = ms_round(seconds_float)
    if ms < 0:
        ms = 0
    hours = ms // 3_600_000
    minutes = (ms % 3_600_000) // 60_000
    seconds = (ms % 60_000) // 1000
    millis = ms % 1000
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"

def write_srt(segments, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start, end, text = seg
            f.write(f"{i}\n")
            f.write(f"{srt_timestr(start)} --> {srt_timestr(end)}\n")
            f.write(f"{text}\n\n")

def process_video(video_path: Path, model):
    print("Processing:", video_path.name)
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "audio.wav"
        extract_audio_to_wav(video_path, wav_path)

        pcm_data, sample_rate, sample_width, nch = read_wave(wav_path)
        vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        segments = vad_collector(sample_rate, FRAME_MS, SILENCE_PADDING_MS, vad, pcm_data)

        # expand and filter segments
        filtered = []
        for start, end in segments:
            # add padding
            start_p = max(0.0, start - (SILENCE_PADDING_MS / 1000.0))
            end_p = end + (SILENCE_PADDING_MS / 1000.0)
            dur_ms = (end_p - start_p) * 1000.0
            if dur_ms < MIN_SEGMENT_MS:
                continue
            # split overly long segments
            if dur_ms > MAX_SEGMENT_MS:
                # cut into chunks of MAX_SEGMENT_MS with tiny overlap
                cur = start_p
                while cur < end_p:
                    nxt = min(end_p, cur + MAX_SEGMENT_MS / 1000.0)
                    filtered.append((cur, nxt))
                    cur = nxt - 0.2  # 200ms overlap
            else:
                filtered.append((start_p, end_p))

        final_segments = []
        for j, (s, e) in enumerate(filtered):
            seg_wav = Path(td) / f"seg_{j}.wav"
            # create segment file using ffmpeg (accurate, handles boundaries)
            cmd = ["ffmpeg", "-y", "-i", str(wav_path), "-ss", f"{s}", "-to", f"{e}", "-ar", "16000", "-ac", "1", str(seg_wav)]
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # transcribe the segment
            print("transcribing")
            res = model.transcribe(str(seg_wav))
            text = res.get("text", "").strip()
            print(j,s,e,text)
            # If Whisper returns segments with timestamps inside seg_wav, we can use them.
            # But using the whole segment text is fine; timestamps will be the s..e window.
            final_segments.append((s, e, text if text else ""))

        # Optionally merge adjacent segments with small gaps and join text
        # merged = []
        # for seg in final_segments:
        #     if not merged:
        #         merged.append(list(seg))
        #     else:
        #         prev = merged[-1]
        #         # if gap < 0.4s, merge
        #         if seg[0] - prev[1] < 0.4:
        #             prev[1] = seg[1]
        #             prev[2] = (prev[2] + " " + seg[2]).strip()
        #         else:
        #             merged.append(list(seg))

        srt_out = video_path.with_suffix(".en.srt")
        write_srt([(a, b, c) for a,b,c in final_segments], srt_out)
        print("Saved:", srt_out)

def main(folder):
    device, compute_type = get_device_and_type()
    print(f"Using device={device}, compute_type={compute_type}")

    p = Path(folder)
    model = whisper.load_model("small", device=device)  # change to tiny/base/medium if needed
    # model = whisperx.load_model("small", device="cpu", compute_type="float32")

    if device == "cuda":
        model = model.to(torch.float32)

    for f in p.iterdir():
        if f.suffix.lower() in VIDEO_EXTS and f.is_file():
            try:
                process_video(f, model)
            except Exception as e:
                print("Error processing", f.name, ":", e)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: batch_whisper_vad_srt.py /path/to/videos")
        sys.exit(1)
    main(sys.argv[1])

