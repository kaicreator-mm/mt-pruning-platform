"""R38-R7 text utilities shared by the Dataset Factory (A01) and the development panels (A03).

The near-duplicate rule is the one the research pool was grouped with: NFKC and casefold,
punctuation, separators and controls removed, then character trigram Jaccard. Torch-free;
no function here writes anything.
"""
import hashlib
import json
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
ALT_DIR = ROOT / 'r29-alt-pilot-v1'
ALT = {
    'ALT-Parallel-Corpus-20191206.zip':
        '05f7b31b517d4c4e074bb7fb57277758c0e3e15d1ad9cfc5727e9bce79b07bbd',
    'URL-train.txt': 'd57d680eebc9823b65c74c5de95320f17c3a5ead94bfa66a6849f3ed0cdd411a',
    'URL-dev.txt': 'e3d35c2f54e204216011a2509925b359c5712c768c2b17bc74e19b8d4ec7e50d',
    'URL-test.txt': '6d67d6bf5c4e7574116355d71ef927c66aca2f7ab7267b14591ea250f24ec722'}
SPLIT_SENTENCES = {'train': 18088, 'dev': 1000, 'test': 1018}
SPLIT_ARTICLES = {'train': 1698, 'dev': 98, 'test': 97}
NEAR_DUPLICATE_JACCARD = 0.80


def sha(value):
    data = value if isinstance(value, bytes) else value.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def normalize(text):
    """NFKC, casefold, punctuation, separators and controls removed."""
    text = unicodedata.normalize('NFKC', text).casefold()
    text = ''.join(c for c in text if not unicodedata.category(c).startswith(('P', 'Z', 'C')))
    return ' '.join(text.split())


def trigrams(normalized):
    """Character trigrams of an already normalized text; a shorter text is one token."""
    if len(normalized) < 3:
        return {normalized} if normalized else set()
    return {normalized[i:i + 3] for i in range(len(normalized) - 2)}


def jaccard(left, right):
    return len(left & right) / len(left | right) if left | right else 1.0


class NearDuplicates:
    """Exact and near-duplicate lookup over normalized texts, one inverted trigram index."""

    def __init__(self, entries):
        """`entries`: (label, normalized text) pairs; a repeated pair is stored once."""
        self.exact, self.sizes, self.index = {}, {}, {}
        for label, text in sorted(set(entries)):
            grams = trigrams(text)
            self.exact.setdefault(text, []).append(label)
            self.sizes[label] = len(grams)
            for gram in grams:
                self.index.setdefault(gram, []).append(label)

    def matches(self, normalized, threshold=NEAR_DUPLICATE_JACCARD):
        """Labels whose text is the same as or a near-duplicate of the normalized `normalized`."""
        found = set(self.exact.get(normalized, []))
        grams = trigrams(normalized)
        shared = {}
        for gram in grams:
            for label in self.index.get(gram, ()):
                shared[label] = shared.get(label, 0) + 1
        for label, count in shared.items():
            if count / (len(grams) + self.sizes[label] - count) >= threshold:
                found.add(label)
        return sorted(found, key=str)


def load_alt():
    """The pinned ALT sentences (zh, my) keyed by sentence id and each sentence's split."""
    for name, expected in ALT.items():
        if sha256_file(ALT_DIR / name) != expected:
            raise RuntimeError('ALT asset drift: ' + name)
    splits = {}
    for split in ('train', 'dev', 'test'):
        lines = (ALT_DIR / ('URL-%s.txt' % split)).read_text().splitlines()
        splits[split] = {x.split('\t', 1)[0].split('.')[1] for x in lines if x.strip()}
    if {k: len(v) for k, v in splits.items()} != SPLIT_ARTICLES:
        raise RuntimeError('ALT split article counts changed')
    data = {}
    with zipfile.ZipFile(ALT_DIR / 'ALT-Parallel-Corpus-20191206.zip') as archive:
        for lang in ('zh', 'my'):
            rows = archive.read('ALT-Parallel-Corpus-20191206/data_%s.txt' % lang).decode(
                'utf-8-sig').splitlines()
            data[lang] = {k: v.strip() for k, v in (x.split('\t', 1) for x in rows)}
    if set(data['zh']) != set(data['my']):
        raise RuntimeError('ALT alignment changed')
    split_of, counts = {}, {k: 0 for k in splits}
    for key in data['zh']:
        for split, articles in splits.items():
            if key.split('.')[1] in articles:
                split_of[key] = split
                counts[split] += 1
    if counts != SPLIT_SENTENCES:
        raise RuntimeError('ALT split sentence counts changed: %s' % counts)
    return data['zh'], data['my'], split_of
