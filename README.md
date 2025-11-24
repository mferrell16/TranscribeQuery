# Transcribe and Query

Transcribe and Query is a small Python tool that:

1. Takes an audio file (e.g. your Mandarin/English class recordings)  
2. Transcribes it locally using [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper)  
3. Sends the transcript to a local LLM via [`gpt4all`](https://github.com/nomic-ai/gpt4all)  
4. Saves both the transcript and the LLM’s analysis to text files

The LLM prompt is fully user-defined, so you can use it for:
- Summaries  
- Key takeaways  
- Vocabulary lists  
- Study questions  
- Or any other analysis you like  

This project is designed to run **fully offline** with open-source models so no API keys or cloud services required.

---

## Features

- **Audio Transcription** using `faster-whisper` (local Whisper model)  
-  **Language Auto-Detection** — handles mixed language audio 
-  **Local LLM Analysis** using GPT4All (summaries, vocab extraction, study notes, etc.)  
-  **Automatic Chunking** for long transcripts that exceed LLM context limits  
-  **Chunk Synthesis** — merges chunk-level results into a single unified output  
-  Outputs:  
  - `<audiofile>_transcript.txt`  
  - `<audiofile>_llm_output.txt`  

---

## Installation

### 1. Clone the Repository

```
git clone https://github.com/YOUR_USERNAME/TranscribeAndQuery.git
cd TranscribeAndQuery
```

### 2. Install Python Dependencies

```
pip install faster-whisper
pip install gpt4all
pip install torch  # Only if required by your platform
```

> **Note:** GPT4All will automatically download the selected model the first time it is used.

---

## Usage

Run the tool:

```
python TQ.py
```

You will be prompted to:

1. **Enter the path to the audio file**  
   (e.g., `lesson1.m4a`, `~/Desktop/class.mp3`)

2. **Enter an LLM instruction**, for example:  
   - “Summarize this transcript and list key takeaways.”  
   - “List all the meeting action items.”  
   - “Create a study guide for this class session.”  

The tool will:

- Transcribe the audio  
- Save a transcript file  
- Analyze the transcript  
- Save the LLM output file beside the transcript  

---

## Output Files

- `<audiofile>_transcript.txt` – raw timestamped transcript  
- `<audiofile>_llm_output.txt` – final processed LLM result  

---

