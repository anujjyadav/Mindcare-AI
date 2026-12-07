import os
from pptx import Presentation

size = os.path.getsize("Mental health support ppt (1).pptx")
print(f"File size: {size:,} bytes  ({size/1024:.0f} KB)")

prs = Presentation("Mental health support ppt (1).pptx")
print(f"Total slides: {len(prs.slides)}")
print()

for i, slide in enumerate(prs.slides):
    texts = [s.text.strip() for s in slide.shapes if hasattr(s, "text") and s.text.strip()]
    title = texts[0][:72] if texts else "---"
    print(f"  Slide {i+1:2d}: {title}")
