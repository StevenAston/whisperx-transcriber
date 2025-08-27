#!/usr/bin/env ./bin/python
import whisperx
import gc
import sys
import argparse
import os
from pydub import AudioSegment
import json

parser = argparse.ArgumentParser(prog='WhisperX', description='Transcribe and diarize audio files', epilog='Outputs readable transcript with speaker labels')
parser.add_argument('-d', '--directory', help='Output directory')
parser.add_argument('-i', '--input', required=True, help='Input audio file')
parser.add_argument('-t', '--temp', default='.', help='Temporary directory')
parser.add_argument('-hf', '--hftoken', required=True, help='HuggingFace token for diarization')
args = parser.parse_args()

# Convert input to wav if needed
if args.input.endswith('.mp3'):
    audioimport = AudioSegment.from_mp3(args.input)
    audioimport.export("temp.wav", format="wav")
    audio_file = "temp.wav"
else:
    audio_file = args.input

device = "cuda"
batch_size = 8 # reduce if low on GPU mem
compute_type = "float16" # change to "int8" if low on GPU mem (may reduce accuracy)

# 1. Transcribe with original whisper (batched)
model = whisperx.load_model("large-v3", device, compute_type=compute_type)

# save model to local path (optional)
# Create models directory if it doesn't exist
models_dir = os.path.join(os.getcwd(), 'models')
os.makedirs(models_dir, exist_ok=True)
print(f"Models directory: {models_dir}")
model_dir = "models"
model = whisperx.load_model("large-v3", device, compute_type=compute_type, download_root=model_dir)

audio = whisperx.load_audio("temp.wav")
result = model.transcribe(audio, batch_size=batch_size)
print(result["segments"]) # before alignment

# delete model if low on GPU resources
# import gc; import torch; gc.collect(); torch.cuda.empty_cache(); del model

# 2. Align whisper output
model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

print(result["segments"]) # after alignment

# delete model if low on GPU resources
# import gc; import torch; gc.collect(); torch.cuda.empty_cache(); del model_a

# 3. Assign speaker labels
diarize_model = whisperx.diarize.DiarizationPipeline(use_auth_token=args.hftoken, device=device)

# add min/max number of speakers if known
diarize_segments = diarize_model(audio)
diarize_model(audio, min_speakers=1, max_speakers=4)

result = whisperx.assign_word_speakers(diarize_segments, result)

# Convert to readable text format
def format_transcription(segments):
    """Convert whisperx segments to readable text format"""
    output_lines = []
    for segment in segments:
        start_min = int(segment['start'] // 60)
        start_sec = segment['start'] % 60
        end_min = int(segment['end'] // 60)
        end_sec = segment['end'] % 60
        
        timestamp = f"[{start_min:02d}:{start_sec:05.2f} - {end_min:02d}:{end_sec:05.2f}]"
        speaker = segment.get('speaker', 'UNKNOWN')
        text = segment['text'].strip()
        
        output_lines.append(f"{timestamp} {speaker}: {text}")
    
    return "\n\n".join(output_lines)

# Save to text file
output_text = format_transcription(result["segments"])
output_filename = os.path.splitext(args.input)[0] + "_transcript.txt"
with open(output_filename, 'w') as f:
    f.write(output_text)

print(f"Transcription saved to: {output_filename}")
print("\nSample output:")
print(output_text[:500] + "..." if len(output_text) > 500 else output_text)
