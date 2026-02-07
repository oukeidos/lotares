from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    source: str = "unknown"

    def __post_init__(self):
        start = float(self.start)
        end = float(self.end)
        text = (self.text or "").strip()
        if end < start:
            raise ValueError(f"Segment end ({end}) must be >= start ({start})")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "text", text)
