from .segments import Segment


def format_timestamp(seconds):
    """Converts seconds to SRT timestamp format HH:MM:SS,mmm"""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    msecs = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{msecs:03d}"

def _coerce_segment(item):
    if isinstance(item, Segment):
        return item
    if isinstance(item, dict):
        return Segment(
            start=float(item.get("start", 0.0)),
            end=float(item.get("end", 0.0)),
            text=str(item.get("text", "")),
            source=str(item.get("source", "legacy_dict")),
        )
    raise TypeError("generate_srt expects Segment items.")


def generate_srt(segments):
    """
    Converts normalized Segment list to SRT string.
    """
    if not segments or not isinstance(segments, list):
        return ""
    
    srt_content = []
    normalized = [_coerce_segment(item) for item in segments]

    for i, seg in enumerate(normalized, 1):
        start = seg.start
        end = seg.end
        text = seg.text
        
        srt_content.append(str(i))
        srt_content.append(f"{format_timestamp(start)} --> {format_timestamp(end)}")
        srt_content.append(text)
        srt_content.append("")
        
    return "\n".join(srt_content)
