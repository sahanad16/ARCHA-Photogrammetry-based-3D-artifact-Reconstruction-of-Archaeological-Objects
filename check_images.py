import struct
from pathlib import Path

root = Path(r"C:\Users\Shiva\OneDrive\Desktop\Archaeology_Heritage\outputs")

for file in root.rglob("images.bin"):
    try:
        with file.open("rb") as f:
            count = struct.unpack("<Q", f.read(8))[0]
        print(f"{count} images → {file}")
    except Exception as e:
        print(f"Could not read {file}: {e}")