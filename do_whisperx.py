import os
import sys
import whisperx

import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def format_time(seconds: float) -> str:
    """Convert float seconds to SRT timestamp format."""
    milliseconds = int((seconds % 1) * 1000)
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"

def save_srt(segments, filepath: str):
    """Write SRT file from WhisperX segments."""
    with open(filepath, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start, end, text = seg["start"], seg["end"], seg["text"]
            if start is None or end is None:
                continue  # skip broken timestamps
            f.write(f"{i}\n")
            f.write(f"{format_time(start)} --> {format_time(end)}\n")
            f.write(text.strip() + "\n\n")

def generate_subtitles(input_dir: str, device="cuda"):
    """Transcribe all supported media files in a directory to English subtitles."""
    model = whisperx.load_model("small", device)

    for file in os.listdir(input_dir):
        if not file.lower().endswith((".avi", ".mkv", ".mp4", ".wav", ".mp3", ".flac")):
            continue

        filepath = os.path.join(input_dir, file)
        srt_path = os.path.splitext(filepath)[0] + ".en.srt"

        print(f"▶ Transcribing {file} → {os.path.basename(srt_path)}")

        result = model.transcribe(filepath, language="en")
        save_srt(result["segments"], srt_path)

        print(f"✔ Saved: {srt_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python subtitle_gen.py <directory>")
        sys.exit(1)

    input_dir = sys.argv[1]
    generate_subtitles(input_dir, device="cuda")  # change to "cpu" if no GPU

