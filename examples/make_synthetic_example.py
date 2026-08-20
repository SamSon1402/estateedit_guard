from pathlib import Path
from PIL import Image, ImageDraw

out = Path(__file__).parent
img = Image.new("RGB", (768, 512), "#e8dfd3")
d = ImageDraw.Draw(img)
d.rectangle((80, 55, 300, 245), fill="#bfe1f8", outline="#f8fafc", width=18)
d.line((0, 365, 767, 365), fill="#7c5b40", width=8)
d.rounded_rectangle((215, 290, 510, 410), radius=24, fill="#74777c")
d.polygon([(545, 300), (650, 290), (635, 405), (565, 405)], fill="#a86f48")
img.save(out / "living_room.png")
mask = Image.new("L", img.size, 0)
ImageDraw.Draw(mask).rectangle((525, 275, 670, 425), fill=255)
mask.save(out / "chair_mask.png")
