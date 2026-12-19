import hashlib
import json
from pathlib import Path


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


class Sources:
    def __init__(self, index, root):
        self.index, self.root = index, Path(root).resolve()
        self.cache, self.files = {}, {}

    def read(self, reference):
        key = compact(reference)
        if key in self.cache:
            return self.cache[key]
        try:
            path = (self.root / reference["file"]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("source outside snapshot root")
            if path not in self.files:
                content = path.read_bytes()
                self.files[path] = hashlib.sha256(content).hexdigest(), json.loads(content)
            checksum, value = self.files[path]
            if checksum != reference["sha256"]:
                raise ValueError("source checksum mismatch")
            pointer = reference.get("pointer", "")
            if pointer and not pointer.startswith("/"):
                raise ValueError("invalid JSON pointer")
            for token in pointer.split("/")[1:]:
                token = token.replace("~1", "/").replace("~0", "~")
                value = value[int(token)] if isinstance(value, list) else value[token]
            self.cache[key] = value
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            self.cache[key] = None
        return self.cache[key]

    def bound(self, record, expected, kind):
        for source_id in record.source_ids:
            source = self.index.sources.get(source_id, {})
            if source.get("kind") != kind or source.get("reference") != expected:
                continue
            if any(source.get(field) != getattr(self.index, field) for field in ("scene_id", "graph_version", "evidence_version")):
                continue
            if self.read(expected) is not None:
                return dict(expected)
        return None
