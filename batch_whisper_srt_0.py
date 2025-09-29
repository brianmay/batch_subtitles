#!/usr/bin/env python3
import whisper
from pathlib import Path

# Folder containing your videos
VIDEO_DIR = Path(".")  # change this
VIDEO_EXTENSIONS = [".mp4", ".mkv", ".avi"]

# Load Whisper model once
print("Loading Whisper model...")
model = whisper.load_model("small")  # choose tiny/base/small/medium/large

# Function to format time for SRT
def format_srt_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

# Process each video in folder
for video_file in VIDEO_DIR.iterdir():
    if video_file.suffix.lower() not in VIDEO_EXTENSIONS:
        continue

    print(f"\nProcessing {video_file.name}...")

    # Transcribe the video
    result = model.transcribe(str(video_file))

    # Output SRT file path
    srt_path = video_file.with_suffix(".srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, segment in enumerate(result["segments"], start=1):
            start = format_srt_time(segment["start"])
            end = format_srt_time(segment["end"])
            text = segment["text"].strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")

    print(f"Saved subtitles to {srt_path}")
