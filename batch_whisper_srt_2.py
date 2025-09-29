#!/usr/bin/env python3
import subprocess
import torch
import whisperx
from pathlib import Path

# -------------------------------
# Load Silero VAD
# -------------------------------
print("Loading Silero VAD...")
silero_model, utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    trust_repo=True
)
(get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils

# -------------------------------
# Device setup
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float32" if device == "cpu" else "float16"
print(f"Using device={device}, compute_type={compute_type}")

# -------------------------------
# Load WhisperX
# -------------------------------
model = whisperx.load_model("small", device=device, compute_type=compute_type)


# -------------------------------
# Utility
# -------------------------------
def run_ffmpeg(cmd):
    """Run ffmpeg safely via subprocess"""
    subprocess.run(["ffmpeg", "-y"] + cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def to_srt_time(t: float) -> str:
    hours = int(t // 3600)
    minutes = int((t % 3600) // 60)
    seconds = int(t % 60)
    millis = int((t * 1000) % 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


# -------------------------------
# Process one file
# -------------------------------
def process_file(video_file: Path, max_segment_length: float = 30.0):
    """
    Process a video: VAD -> split into chunks -> WhisperX -> align -> write SRT
    """
    print(f"\nProcessing {video_file} ...")

    # 1. Extract audio
    wav_path = video_file.with_suffix(".wav")
    run_ffmpeg(["-i", str(video_file), "-ar", "16000", "-ac", "1", "-f", "wav", str(wav_path)])

    # 2. Run VAD
    wav = read_audio(str(wav_path), sampling_rate=16000)
    speech_timestamps = get_speech_timestamps(wav, silero_model, sampling_rate=16000)

    if not speech_timestamps:
        print("⚠️ No speech detected")
        return

    # 3. Split long segments into chunks
    segments = []
    for ts in speech_timestamps:
        start, end = ts["start"] / 16000, ts["end"] / 16000  # samples → seconds
        while end - start > max_segment_length:
            segments.append((start, start + max_segment_length))
            start += max_segment_length
        segments.append((start, end))

    # 4. Transcribe and align each chunk
    all_segments = []
    for (start, end) in segments:
        chunk_path = video_file.with_name(f"{video_file.stem}_{int(start)}_{int(end)}.wav")

        # slice audio to chunk
        run_ffmpeg(["-i", str(wav_path), "-ss", str(start), "-to", str(end), "-ar", "16000", "-ac", "1", str(chunk_path)])

        # transcribe chunk
        result = model.transcribe(str(chunk_path), language="en")

        # align chunk
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"], device=device
        )
        result_aligned = whisperx.align(
            result["segments"], model_a, metadata, str(chunk_path), device
        )

        # shift timestamps back into video time
        for seg in result_aligned["segments"]:
            seg["start"] += start
            seg["end"] += start
            print(seg)
            all_segments.append(seg)

        # cleanup chunk
        chunk_path.unlink()

    # 5. Write SRT
    srt_path = video_file.with_suffix(".en.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(all_segments, start=1):
            text = seg["text"].strip()
            if not text:
                continue
            f.write(f"{i}\n{to_srt_time(seg['start'])} --> {to_srt_time(seg['end'])}\n{text}\n\n")

    print(f"✅ Subtitles written to {srt_path}")


# -------------------------------
# Batch process folder
# -------------------------------
def main(folder):
    for ext in ("*.mp4", "*.mkv", "*.avi", "*.mov"):
        for video_file in Path(folder).glob(ext):
            process_file(video_file)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python batch_whisperx_silero.py <video_folder>")
    else:
        main(sys.argv[1])
