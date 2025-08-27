# WhisperX Project - Agent Guidelines

## Build/Lint/Test Commands
- **Run transcription**: `./bin/python whispx.py -i input.mp3 -hf YOUR_HF_TOKEN`
- **Install dependencies**: `uv sync` (uses uv package manager)
- **Test single file**: `./bin/python -m pytest tests/ -v -k "test_name"`
- **Run all tests**: `./bin/python -m pytest tests/ -v`
- **Type checking**: `./bin/python -m mypy . --ignore-missing-imports`
- **Format code**: `./bin/python -m black .`
- **Lint code**: `./bin/python -m flake8 . --max-line-length=88`

## Code Style Guidelines
- **Imports**: Standard lib → third-party → local imports, alphabetical within groups
- **Formatting**: Black formatting with 88 char line length
- **Types**: Use type hints for all function signatures and variables
- **Naming**: snake_case for variables/functions, PascalCase for classes
- **Error handling**: Use specific exceptions, avoid bare except clauses
- **Documentation**: Google-style docstrings for public functions/classes
- **File structure**: Keep main logic in `whispx.py`, utilities in separate modules

## Project Structure
- Main script: `whispx.py`
- Output files: `{input_filename}_transcript.txt`
- Models directory: `models/`
- Temporary files: `temp.wav` (auto-cleaned)

## Environment
- Python 3.11.12 via uv
- Virtual environment in `./bin/python`
- Uses whisperx, torch, pydub, and pyannote.audio