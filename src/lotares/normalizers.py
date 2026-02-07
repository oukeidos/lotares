from .segments import Segment


def chunk_text_from_results(chunk_results):
    return " ".join(
        [getattr(t, "text", "").strip() for t in chunk_results if getattr(t, "text", "").strip()]
    )


def fallback_segment_for_chunk(offset, chunk_results, source="chunk_fallback"):
    text = chunk_text_from_results(chunk_results)
    if not text:
        return None

    chunk_items = []
    for t in chunk_results:
        ts = getattr(t, "time_stamps", None)
        items = getattr(ts, "items", None)
        if items:
            chunk_items.extend(items)

    if chunk_items:
        start_t = getattr(chunk_items[0], "start_time", 0.0) + offset
        end_t = getattr(chunk_items[-1], "end_time", 0.0) + offset
    else:
        start_t = offset
        end_t = offset

    return Segment(start=start_t, end=end_t, text=text, source=source)


def segments_from_asr_results(results_by_chunk, source="asr_chunk"):
    segments = []
    for offset, chunk_results in results_by_chunk:
        seg = fallback_segment_for_chunk(offset, chunk_results, source=source)
        if seg is not None:
            segments.append(seg)
    return sorted(segments, key=lambda s: (s.start, s.end))


def segments_from_llm_mapped_dicts(mapped_dicts, source="llm_mapped"):
    segments = []
    for seg in mapped_dicts:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        segments.append(
            Segment(
                start=float(seg.get("start", 0.0)),
                end=float(seg.get("end", 0.0)),
                text=text,
                source=source,
            )
        )
    return sorted(segments, key=lambda s: (s.start, s.end))


def segments_to_dicts(segments):
    return [
        {
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
            "source": seg.source,
        }
        for seg in segments
    ]
