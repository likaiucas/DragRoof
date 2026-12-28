"""Offline integrity check for the initial exported ViT-B state dictionary."""

import hashlib
import sys
from pathlib import Path

expected = "666b46d327238d61bacaac4c1e1de7c033c1e01dd848d93637cf3fd6d8a9340e"
path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("checkpoints/dragroof_vit_b.pth")
h = hashlib.sha256()
with path.open("rb") as f:
    for block in iter(lambda: f.read(1024 * 1024), b""):
        h.update(block)
if h.hexdigest() != expected:
    raise SystemExit("Checksum differs from the initial export")
print("SHA256 OK", h.hexdigest())
