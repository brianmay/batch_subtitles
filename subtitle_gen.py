import os
import subprocess
import torch
from pathlib import Path
from transformers import pipeline

# --------- Helpers ---------
def extract_audio(video_path: Path, out_dir: Path) -> Path:
    """Extracts audio from MKV/MP4/etc. into WAV using ffmpeg."""
    out_path = out_dir / (video_path.stem + ".wav")
    if not out_path.exists():
        subprocess.run([
            "ffmpeg", "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", "16000",  # mono, 16kHz for Whisper
            str(out_path)
        ], check=True)
    return out_path

def format_time(seconds: float) -> str:
    if seconds is None:
        return "00:00:00,000"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

def save_srt(segments, file_path):
    with open(file_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = seg.get("start")
            end = seg.get("end")

            if start is None:
                continue  # skip if start missing

            # Fill missing end time
            if end is None:
                if i < len(segments):
                    end = segments[i]["start"] or (start + 1.5)
                else:
                    end = start + 1.5

            text = seg.get("text", "").strip()
            if not text:
                continue

            f.write(f"{i}\n")
            f.write(f"{format_time(start)} --> {format_time(end)}\n")
            f.write(f"{text}\n\n")

# --------- Load Whisper ---------
device = 0 if torch.cuda.is_available() else -1
dtype = torch.float16 if device != -1 else torch.float32

pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",   # swap to base/medium/large if needed
    torch_dtype=dtype,
    device=device
)

# --------- Main Function ---------
def generate_subtitles(input_dir: str, output_dir: str):
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for file in in_path.iterdir():
        if not file.suffix.lower() in [".avi", ".mkv", ".mp4"]:
            continue

        print(f"🎬 Processing: {file.name}")

        # Extract audio if video
        if file.suffix.lower() in [".mkv", ".mp4"]:
            audio_file = extract_audio(file, out_path)
        else:
            audio_file = file

        # Transcribe
        result = pipe(
            str(audio_file),
            chunk_length_s=30,
            batch_size=16,
            return_timestamps=True,
            generate_kwargs={"language": "en"},
        )

        segments = []
        if isinstance(result.get("chunks"), list):
            for chunk in result["chunks"]:
                segments.append({
                    "timestamp": (chunk["timestamp"][0], chunk["timestamp"][1]),
                    "text": chunk["text"]
                })
        else:
            segments = [{"timestamp": (0, 0), "text": result["text"]}]

        # Save SRT next to video/audio
        srt_file = out_path / (file.stem + ".srt")
        save_srt(segments, srt_file)

# --------- Run ---------
if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python subtitle_gen.py <input_dir> <output_dir>")
        sys.exit(1)

    generate_subtitles(sys.argv[1], sys.argv[2])

