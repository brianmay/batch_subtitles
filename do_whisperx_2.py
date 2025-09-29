#!/usr/bin/env python3
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
import os
import sys
import whisperx
import srt
import datetime as dt

# -------------------------------
# Config
# -------------------------------
MODEL_NAME = "small"     # whisper model size: tiny, base, small, medium, large
LANGUAGE = "en"           # or set e.g. "en"
MAX_CHARS = 80            # max characters per subtitle line
DEVICE = "cuda"


# -------------------------------
# Helper: regroup words into shorter subtitle segments
# -------------------------------
def regroup_words(segments, max_chars=80):
    new_segments = []
    for seg in segments:
        words = seg.get("words", [])
        if not words:
            new_segments.append(seg)
            continue

        chunk = []
        chunk_start = None

        for w in words:
            if not chunk:
                chunk_start = w["start"]
            chunk.append(w)

            text = " ".join([x["word"] for x in chunk])
            if len(text) > max_chars:
                new_segments.append({
                    "start": chunk_start,
                    "end": chunk[-2]["end"],
                    "text": " ".join(x["word"] for x in chunk[:-1])
                })
                chunk = [w]
                chunk_start = w["start"]

        if chunk:
            new_segments.append({
                "start": chunk_start,
                "end": chunk[-1]["end"],
                "text": " ".join(x["word"] for x in chunk)
            })
    return new_segments


# -------------------------------
# Convert to SRT
# -------------------------------
def write_srt(segments, out_path):
    subs = []
    for i, seg in enumerate(segments, 1):
        subs.append(srt.Subtitle(
            index=i,
            start=dt.timedelta(seconds=seg["start"]),
            end=dt.timedelta(seconds=seg["end"]),
            content=seg["text"]
        ))

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(srt.compose(subs))


# -------------------------------
# Main pipeline
# -------------------------------
def process_file(path):
    print(f"\n[+] Processing {path}")

    # model = whisperx.load_model(MODEL_NAME, DEVICE /* compute_type="float32"*/)
    model = whisperx.load_model(MODEL_NAME, DEVICE, compute_type="int8")
    audio = whisperx.load_audio(path)

    result = model.transcribe(audio, batch_size=16, language=LANGUAGE)

    # Alignment
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=DEVICE)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device=DEVICE)

    # Re-chunk subtitles
    short_segments = regroup_words(result["segments"], max_chars=MAX_CHARS)

    # Write SRT
    out_path = os.path.splitext(path)[0] + ".en.srt"
    write_srt(short_segments, out_path)
    print(f"[✓] Saved subtitles to {out_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python subtitle_gen.py <directory>")
        sys.exit(1)

    in_dir = sys.argv[1]
    for fn in os.listdir(in_dir):
        if fn.lower().endswith(".mp4"):
            process_file(os.path.join(in_dir, fn))


if __name__ == "__main__":
    main()

