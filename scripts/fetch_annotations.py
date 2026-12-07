"""Download the pinned upstream annotations and verify their checksum."""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://raw.githubusercontent.com/visual-rag/visual-rag/a8621e063113a42b54a448ec560e272eeb8622fe/v2_anno.jsonl'
DIGEST = '83e0f5572219c3cb648b7919c6c1cce56ae53ef221acc649da9b1b0bf26fcfe8'
target = ROOT / 'data/v2_anno.jsonl'
if target.exists():
    data = target.read_bytes()
else:
    with urlopen(URL, timeout=120) as response:
        data = response.read()
if sha256(data).hexdigest() != DIGEST:
    raise ValueError('Annotation checksum mismatch; refusing to use different labels.')
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(data)
print('Verified Visual-RAG v2 annotations: 374 questions')
