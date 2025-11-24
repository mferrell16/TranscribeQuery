from pathlib import Path

from faster_whisper import WhisperModel
from gpt4all import GPT4All


def transcribe_audio(audio_path: Path) -> Path:
    """
    Transcribe an audio file using faster-whisper.

    :param audio_path: Path to the audio file.
    :return: Path to the transcript text file.
    """
    print("[*] Loading Whisper model...")
    # You can change "medium" to "small" / "large-v2" etc.
    model = WhisperModel("medium", device="auto", compute_type="int8")

    print(f"[*] Transcribing audio: {audio_path}")
    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,
        language=None,  # Let the model auto-detect languages
    )

    lines = []
    for seg in segments:
        # Format timestamp as [HH:MM:SS]
        start = int(seg.start)
        h = start // 3600
        m = (start % 3600) // 60
        s = start % 60
        timestamp = f"{h:02d}:{m:02d}:{s:02d}"
        lines.append(f"[{timestamp}] {seg.text.strip()}")

    transcript = "\n".join(lines)
    print("[+] Transcription complete.")

    # Save transcript next to the audio file: <name>_transcript.txt
    transcript_path = audio_path.with_suffix("") 
    transcript_path = transcript_path.with_name(transcript_path.name + "_transcript.txt")
    transcript_path.write_text(transcript, encoding="utf-8")

    print(f"[+] Transcript saved to: {transcript_path}")
    return transcript_path


def _run_gpt4all(
    prompt: str,
    model_name: str = "Meta-Llama-3-8B-Instruct.Q4_0.gguf",
    max_tokens: int = 1024,
) -> str:
    """
    Run a single GPT4All completion for the given prompt.
    """
    llm = GPT4All(model_name)
    with llm.chat_session():
        response = llm.generate(prompt, max_tokens=max_tokens)
    return response


def _split_into_chunks(text: str, chunk_size: int) -> list[str]:
    """
    Split text into simple fixed-size character chunks.
    """
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def analyze_with_llm(
    transcript_file: Path,
    user_prompt: str,
    chunk_char_limit: int = 2500,
    model_name: str = "Meta-Llama-3-8B-Instruct.Q4_0.gguf",
    max_tokens: int = 1024,
) -> str:
    """
    Use GPT4All to analyze a transcript with a user-provided prompt.

    - If the transcript is short, it sends it in a single prompt.
    - If it's long, it:
        1) Splits into chunks.
        2) Runs the same user_prompt on each chunk.
        3) Asks the LLM again to combine all chunk-level outputs into one result.

    :param transcript_file: Path to the transcript text file.
    :param user_prompt: Instruction for the LLM
                        (e.g., "Summarize and list key vocabulary").
    :param chunk_char_limit: Max characters per chunk (simple heuristic).
    :param model_name: GPT4All model name.
    :param max_tokens: Max tokens for each LLM generation.
    :return: Final LLM response.
    """
    print(f"[*] Loading transcript from: {transcript_file}")
    text = transcript_file.read_text(encoding="utf-8")

    if len(text) <= chunk_char_limit:
        print("[*] Transcript is short enough, running a single LLM call...")
        full_prompt = (
            f"{user_prompt}\n\n"
            f"Here is the transcript you should analyze:\n{text}"
        )
        return _run_gpt4all(
            full_prompt, model_name=model_name, max_tokens=max_tokens
        )

    # Otherwise, process in chunks
    print("[*] Transcript is long, processing in chunks...")
    chunks = _split_into_chunks(text, chunk_char_limit)

    chunk_outputs: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"[*] Analyzing chunk {i}/{len(chunks)}...")
        chunk_prompt = (
            f"{user_prompt}\n\n"
            f"Here is a portion of a larger transcript (chunk {i} of {len(chunks)}):\n"
            f"{chunk}\n\n"
            "Respond fully for THIS CHUNK only."
        )
        summary = _run_gpt4all(
            chunk_prompt, model_name=model_name, max_tokens=max_tokens
        )
        chunk_outputs.append(summary)

    print("[*] Combining chunk-level outputs into a final response...")
    combined_input = ""
    for i, summary in enumerate(chunk_outputs, start=1):
        combined_input += f"Chunk {i} analysis:\n{summary}\n\n"

    final_prompt = (
        "You are combining analyses from multiple chunks of a larger document.\n"
        "The user originally asked:\n"
        f"{user_prompt}\n\n"
        "Here are the analyses for each chunk:\n"
        f"{combined_input}\n"
        "Please produce a single, clear final response that satisfies the user's request."
    )

    final_response = _run_gpt4all(
        final_prompt, model_name=model_name, max_tokens=max_tokens
    )
    return final_response


def main() -> None:
    audio_input = input("Enter the path to the audio file: ").strip()
    audio_path = Path(audio_input).expanduser()

    if not audio_path.exists():
        print(f"[!] Audio file not found: {audio_path}")
        return

    # Step 1: Transcribe audio to text
    transcript_path = Path("class_recording_snippet_transcript.txt").expanduser()
    #transcribe_audio(audio_path)

    # Step 2: Ask user what they want the LLM to do
    print("\nExample prompts:")
    print("- Summarize this transcript and list 10 key takeaways.")
    print("- Extract all questions asked during this meeting")
    print("- Create flashcards based on this content.\n")

    user_prompt = input("Enter the instruction for the LLM: ").strip()
    print()
    if not user_prompt:
        print("[!] No prompt provided, aborting LLM step.")
        return


    # Step 3: Analyze with LLM 
    analysis = analyze_with_llm(transcript_path, user_prompt)

    # Save LLM output next to transcript and output analysis
    llm_output_path = transcript_path.with_name(
        transcript_path.stem + "_llm_output.txt"
    )
    llm_output_path.write_text(analysis, encoding="utf-8")
    print(f"\n[+] LLM analysis saved to: {llm_output_path}")
    print("[+] LLM analysis: \n ", analysis)


if __name__ == "__main__":
    main()

