# WhisperX Transcription Tool

A Python tool for transcribing and diarizing audio files using WhisperX with speaker identification.

## Features

- Transcribes audio files to text using WhisperX large-v3 model
- Performs speaker diarization to identify different speakers
- Outputs readable transcripts with timestamps and speaker labels
- Supports MP3 and WAV audio formats

## Installation

1. Clone this repository
2. Install dependencies using uv:
   ```bash
   uv sync
   ```

## Usage

```bash
./bin/python whispx.py -i input.mp3 -hf YOUR_HF_TOKEN
```

### Arguments

- `-i, --input`: Input audio file (required)
- `-hf, --hftoken`: HuggingFace token for diarization (required)
- `-d, --directory`: Output directory (optional)
- `-t, --temp`: Temporary directory (optional, defaults to current directory)

## Output

The tool generates a `{input_filename}_transcript.txt` file with formatted output:

```
[00:00.00 - 00:19.07] SPEAKER_01: Transcript text here...
[00:20.75 - 00:29.51] SPEAKER_00: More transcript text...
```

## Requirements

- Python 3.11+
- whisperx
- torch (with CUDA support recommended)
- pydub
- pyannote.audio
- HuggingFace token for speaker diarization

## License

MIT