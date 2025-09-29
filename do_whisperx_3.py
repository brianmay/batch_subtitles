#!/usr/bin/env python3
import os
import sys
import argparse
import traceback
import whisperx
import torch
import srt
import datetime as dt

# Subtitle limits
MAX_CHARS = 80
MAX_DURATION = 5.0  # seconds per subtitle


def deduplicate_segments(segments, min_gap=4):
    cleaned = []
    prev_text = None
    prev_end = -999
    for seg in segments:
        txt = seg["text"].strip()
        if txt == prev_text and abs(seg["start"] - prev_end) < min_gap:
            # skip duplicate
            continue
        cleaned.append(seg)
        prev_text = txt
        prev_end = seg["end"]
    return cleaned

def safe_regroup_words(segments, max_chars=MAX_CHARS, max_duration=MAX_DURATION):
    """
    Re-chunk WhisperX segments into shorter subtitle segments.
    Uses word-level timestamps when available.
    Falls back to segment-level timestamps otherwise.
    """
    new_segments = []

    for seg in segments:
        print("\n\n")
        print(seg)
        words = seg.get("words", None)

        if words:
            chunk = []
            chunk_start = None
            for w in words:
                if not chunk:
                    chunk_start = w["start"]

                chunk.append(w)

                length = sum(len(c["word"]) for c in chunk)
                duration = w["end"] - chunk_start

                if length >= max_chars or duration >= max_duration:
                    print("-->1", chunk[0]["start"], " ".join(c["word"].strip() for c in chunk))
                    new_segments.append({
                        "start": chunk[0]["start"],
                        "end": chunk[-1]["end"],
                        "text": " ".join(c["word"].strip() for c in chunk)
                    })
                    chunk = []

            if chunk:
                print("-->2", chunk[0]["start"], " ".join(c["word"].strip() for c in chunk))
                new_segments.append({
                    "start": chunk[0]["start"],
                    "end": chunk[-1]["end"],
                    "text": " ".join(c["word"].strip() for c in chunk)
                })
        else:
            # fallback: segment-level only
            text = seg["text"].strip()
            start = seg["start"]
            end = seg["end"]

            if len(text) <= max_chars and (end - start) <= max_duration:
                new_segments.append({"start": start, "end": end, "text": text})
            else:
                words = text.split()
                chunk = []
                chunk_start = start
                for w in words:
                    chunk.append(w)
                    chunk_text = " ".join(chunk)
                    duration = (end - start) * (len(chunk_text) / len(text))
                    if len(chunk_text) >= max_chars or duration >= max_duration:
                        print("-->3", chunk_text)
                        new_segments.append({
                            "start": chunk_start,
                            "end": chunk_start + duration,
                            "text": chunk_text
                        })
                        chunk_start += duration
                        chunk = []
                if chunk:
                    print("-->4", " ".join(chunk))
                    new_segments.append({
                        "start": chunk_start,
                        "end": end,
                        "text": " ".join(chunk)
                    })

    return new_segments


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


def process_file(path, device="cpu", model_name="small"):
    print(f"Processing {path} on {device}")

    try:
        # Try WhisperX
        model = whisperx.load_model(model_name, device)
        audio = whisperx.load_audio(path)
        result = model.transcribe(audio, batch_size=4, language="en")
        lang = result["language"]

        # Align with WhisperX
        model_a, metadata = whisperx.load_align_model(language_code=lang, device=device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, device)

        segments = safe_regroup_words(result["segments"])

    except Exception:
        print("⚠️ WhisperX failed, falling back to plain Whisper")
        traceback.print_exc()

        import whisper
        model = whisper.load_model(model_name, device=device)
        result = model.transcribe(path)
        lang = result["language"]
        segments = safe_regroup_words(result["segments"])

    base, _ = os.path.splitext(path)
    out_path = f"{base}.{lang}.srt"

    # segments = deduplicate_segments(segments)
    write_srt(segments, out_path)
    print(f"✅ Subtitles written to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate SRT subtitles using WhisperX/Whisper")
    parser.add_argument("target", help="Video file or directory")
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode")
    parser.add_argument("--model", default="small",
                        help="Whisper model size: tiny, base, small, medium, large")
    args = parser.parse_args()

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")

    if os.path.isdir(args.target):
        for fn in sorted(os.listdir(args.target)):
            if fn.lower().endswith((".mp4", ".mkv", ".avi")):
            # if fn == "Get Smart - s04e10 - The Laser Blazer.avi":
                process_file(os.path.join(args.target, fn), device, args.model)
    else:
        process_file(args.target, device, args.model)


if __name__ == "__main__":
    main()
