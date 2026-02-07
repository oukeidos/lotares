import re

def normalize_text(text: str) -> str:
    """Removes punctuation and whitespace for text comparison."""
    text = re.sub(r'[^\w\s]', '', text).lower()
    text = re.sub(r'\s+', '', text)
    text = text.replace("\u3000", "")
    return text

def get_word_pool(transcription_result, offset=0.0):
    """
    Extracts word-level timestamps from ASRTranscription result.
    Expects translation_result to be an ASRTranscription object from qwen-asr.
    offset: time offset in seconds to add to all timestamps.
    """
    word_pool = []
    
    ts = getattr(transcription_result, "time_stamps", None)
    if ts and hasattr(ts, "items"):
        for item in ts.items:
            word_pool.append({
                "word": getattr(item, 'text', ''),
                "start": getattr(item, 'start_time', 0.0) + offset,
                "end": getattr(item, 'end_time', 0.0) + offset
            })
    
    return word_pool

def _build_char_timeline(word_pool):
    """
    Builds a character-level timeline from the word pool.
    Each character gets interpolated start/end times based on the word it belongs to.
    Returns: list of {"char": str, "start": float, "end": float}
    """
    char_timeline = []
    
    for word_info in word_pool:
        word = word_info["word"]
        if not word:
            continue
        
        word_start = word_info["start"]
        word_end = word_info["end"]
        word_duration = word_end - word_start
        
        # Interpolate time for each character
        char_count = len(word)
        for i, char in enumerate(word):
            if char_count > 1:
                char_start = word_start + (word_duration * i / char_count)
                char_end = word_start + (word_duration * (i + 1) / char_count)
            else:
                char_start = word_start
                char_end = word_end
            
            char_timeline.append({
                "char": char,
                "start": char_start,
                "end": char_end
            })
    
    return char_timeline

def map_segments_to_timestamps(llm_lines, word_pool):
    result = map_segments_to_timestamps_with_stats(llm_lines, word_pool)
    return result["segments"]


def map_segments_to_timestamps_with_stats(llm_lines, word_pool):
    """
    Maps LLM-reconstructed lines to timestamps using character-level matching.
    This approach is robust against token boundary mismatches between ASR and LLM.
    """
    # Build character-level timeline
    char_timeline = _build_char_timeline(word_pool)
    if not char_timeline:
        return {
            "segments": [],
            "total_lines": 0,
            "matched_lines": 0,
            "failed_lines": 0,
            "consecutive_fail_max": 0,
        }
    
    # Build normalized character sequence for matching
    char_norm_timeline = []
    for ci in char_timeline:
        norm_char = normalize_text(ci["char"])
        if norm_char:  # Skip empty (punctuation-only) chars
            char_norm_timeline.append({
                "norm": norm_char,
                "start": ci["start"],
                "end": ci["end"]
            })
    
    new_segments = []
    total_lines = 0
    matched_lines = 0
    failed_lines = 0
    consecutive_fail = 0
    consecutive_fail_max = 0
    char_idx = 0
    last_end = 0.0
    
    for line in llm_lines:
        line = line.strip()
        if not line:
            continue
        total_lines += 1
        
        line_norm = normalize_text(line)
        if not line_norm:
            failed_lines += 1
            consecutive_fail += 1
            consecutive_fail_max = max(consecutive_fail_max, consecutive_fail)
            start_t, end_t = _fallback_line_span(char_norm_timeline, char_idx, last_end)
            new_segments.append({
                "start": start_t,
                "end": end_t,
                "text": line,
            })
            last_end = end_t
            continue
        
        # Find matching characters for this line
        matched_chars = []
        
        # Allow some lookahead to find the start of this segment
        max_lookahead = min(len(char_norm_timeline) - char_idx, 100)
        found_start = False
        
        for lookahead in range(max_lookahead):
            test_idx = char_idx + lookahead
            if test_idx >= len(char_norm_timeline):
                break
            
            # Check if we can match the line starting from test_idx
            temp_matched = []
            temp_line_idx = 0
            temp_char_idx = test_idx
            
            while temp_line_idx < len(line_norm) and temp_char_idx < len(char_norm_timeline):
                if line_norm[temp_line_idx] == char_norm_timeline[temp_char_idx]["norm"]:
                    temp_matched.append(char_norm_timeline[temp_char_idx])
                    temp_line_idx += 1
                    temp_char_idx += 1
                else:
                    # Allow skipping a few chars in the timeline (for minor mismatches)
                    # But don't skip too many
                    skip_found = False
                    for skip in range(1, 4):
                        if temp_char_idx + skip < len(char_norm_timeline):
                            if line_norm[temp_line_idx] == char_norm_timeline[temp_char_idx + skip]["norm"]:
                                temp_char_idx += skip
                                skip_found = True
                                break
                    if not skip_found:
                        break
            
            # Check if we matched enough of the line (at least 80%)
            match_ratio = temp_line_idx / len(line_norm) if line_norm else 0
            if match_ratio >= 0.8:
                matched_chars = temp_matched
                char_idx = temp_char_idx
                found_start = True
                break
        
        if not found_start or not matched_chars:
            failed_lines += 1
            consecutive_fail += 1
            consecutive_fail_max = max(consecutive_fail_max, consecutive_fail)
            start_t, end_t = _fallback_line_span(char_norm_timeline, char_idx, last_end)
            new_segments.append({
                "start": start_t,
                "end": end_t,
                "text": line
            })
            last_end = end_t
            continue
        consecutive_fail = 0
        matched_lines += 1
        
        # Calculate segment timestamps from matched characters
        start_t = matched_chars[0]["start"]
        end_t = matched_chars[-1]["end"]
        if start_t < last_end:
            start_t = last_end
            end_t = max(end_t, start_t)
        last_end = end_t
        
        new_segments.append({
            "start": start_t,
            "end": end_t,
            "text": line
        })
    
    return {
        "segments": new_segments,
        "total_lines": total_lines,
        "matched_lines": matched_lines,
        "failed_lines": failed_lines,
        "consecutive_fail_max": consecutive_fail_max,
    }


def _fallback_line_span(char_norm_timeline, char_idx, last_end):
    if not char_norm_timeline:
        return last_end, last_end
    if char_idx < 0:
        char_idx = 0
    if char_idx >= len(char_norm_timeline):
        char_idx = len(char_norm_timeline) - 1
    anchor = char_norm_timeline[char_idx]
    start_t = max(anchor["start"], last_end)
    end_t = max(anchor["end"], start_t)
    return start_t, end_t
