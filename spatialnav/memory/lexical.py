import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Iterable


LEXICAL_SCHEMA = "spatial-memory-bm25/v2"
LEGACY_LEXICAL_SCHEMA = "spatial-memory-bm25/v1"
TOKENIZER_VERSION = "unicode-word-cjk-ngram/v1"
_TEXT_PATTERN = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+", re.IGNORECASE)
_SKIP_KEYS = {
    "depth",
    "file",
    "filename",
    "image",
    "path",
    "position",
    "sha256",
    "source_id",
    "source_ids",
    "timestamp",
    "timestamp_ns",
    "view_direction_world",
}


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("_", " ")
    tokens = []
    for match in _TEXT_PATTERN.finditer(normalized):
        term = match.group(0)
        if term[0].isascii():
            tokens.append(f"en:{term}")
            continue
        if len(term) == 1:
            tokens.append(f"zh1:{term}")
            continue
        tokens.extend(f"zh1:{character}" for character in term)
        tokens.extend(f"zh2:{term[offset:offset + 2]}" for offset in range(len(term) - 1))
        if len(term) >= 3:
            tokens.extend(f"zh3:{term[offset:offset + 3]}" for offset in range(len(term) - 2))
    return tokens


def _collect_text(value: Any, key: str = "") -> list[str]:
    if key.casefold() in _SKIP_KEYS or any(part in key.casefold() for part in ("_id", "_path", "_file")):
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        values = []
        for child_key, child_value in value.items():
            values.extend(_collect_text(child_value, str(child_key)))
        return values
    if isinstance(value, (list, tuple)):
        values = []
        for item in value:
            values.extend(_collect_text(item, key))
        return values
    return []


def record_text(record: Any) -> str:
    values = [record.kind, record.label, record.text, *record.aliases]
    values.extend(_collect_text(record.fields))
    return " ".join(value.strip() for value in values if value and value.strip())


class BM25Index:
    def __init__(
        self,
        documents: dict[tuple[str, str], Counter[str]],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters")
        self.documents = {
            (str(kind), str(record_id)): Counter(tokens)
            for (kind, record_id), tokens in documents.items()
        }
        self.k1 = float(k1)
        self.b = float(b)
        self.lengths = {
            key: sum(token_counts.values()) for key, token_counts in self.documents.items()
        }
        self.average_length = (
            sum(self.lengths.values()) / len(self.lengths) if self.lengths else 0.0
        )
        self.document_frequency: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for key, token_counts in self.documents.items():
            for token in token_counts:
                self.document_frequency[token] += 1
                self.postings[token].append(key)
        for token in self.postings:
            self.postings[token].sort()

    @classmethod
    def from_records(cls, records: Iterable[Any]) -> "BM25Index":
        documents = {}
        for record in records:
            documents[(record.kind, record.id)] = Counter(tokenize(record_text(record)))
        return cls(documents)

    @classmethod
    def from_dict(cls, document: dict[str, Any]) -> "BM25Index":
        if document.get("schema") not in {LEGACY_LEXICAL_SCHEMA, LEXICAL_SCHEMA}:
            raise ValueError("Unsupported lexical retrieval index schema")
        if document.get("tokenizer") != TOKENIZER_VERSION:
            raise ValueError("Unsupported lexical tokenizer version")
        rows = document.get("documents")
        if not isinstance(rows, list):
            raise ValueError("Lexical documents must be a list")
        if document.get("schema") == LEGACY_LEXICAL_SCHEMA:
            documents = {}
            for row in rows:
                key = (str(row["kind"]), str(row["id"]))
                if key in documents:
                    raise ValueError(f"Duplicate lexical document: {key}")
                documents[key] = Counter(
                    {str(token): int(count) for token, count in row["terms"].items()}
                )
        else:
            document_lengths = {}
            for row in rows:
                key = (str(row["kind"]), str(row["id"]))
                if key in document_lengths:
                    raise ValueError(f"Duplicate lexical document: {key}")
                length = row.get("length")
                if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                    raise ValueError(f"Invalid lexical document length: {key}")
                document_lengths[key] = length
            if document.get("document_count") != len(document_lengths):
                raise ValueError("Lexical document_count does not match the document table")
            documents = {key: Counter() for key in document_lengths}
            seen_terms = set()
            postings = document.get("postings")
            if not isinstance(postings, list):
                raise ValueError("Lexical postings must be a list")
            for posting in postings:
                token = str(posting.get("token", ""))
                if not token or token in seen_terms:
                    raise ValueError("Lexical posting terms must be nonempty and unique")
                seen_terms.add(token)
                entries = posting.get("records")
                if not isinstance(entries, list):
                    raise ValueError(f"Posting entries for {token} must be a list")
                seen_documents = set()
                for entry in entries:
                    key = (str(entry["kind"]), str(entry["id"]))
                    frequency = entry.get("term_frequency")
                    if key not in documents:
                        raise ValueError(f"Posting references an unknown document: {key}")
                    if key in seen_documents:
                        raise ValueError(f"Duplicate posting entry for {token}/{key}")
                    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency <= 0:
                        raise ValueError(f"Invalid term frequency for {token}/{key}")
                    seen_documents.add(key)
                    documents[key][token] = frequency
            for key, document_length in document_lengths.items():
                if sum(documents[key].values()) != document_length:
                    raise ValueError(f"Lexical document length mismatch: {key}")
        return cls(documents, k1=document.get("k1", 1.2), b=document.get("b", 0.75))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": LEXICAL_SCHEMA,
            "tokenizer": TOKENIZER_VERSION,
            "k1": self.k1,
            "b": self.b,
            "document_count": len(self.documents),
            "documents": [
                {
                    "kind": kind,
                    "id": record_id,
                    "length": self.lengths[(kind, record_id)],
                }
                for kind, record_id in sorted(self.documents)
            ],
            "postings": [
                {
                    "token": token,
                    "records": [
                        {
                            "kind": kind,
                            "id": record_id,
                            "term_frequency": self.documents[(kind, record_id)][token],
                        }
                        for kind, record_id in self.postings[token]
                    ],
                }
                for token in sorted(self.postings)
            ],
        }

    def search(
        self,
        query: str,
        allowed_kinds: set[str] | None = None,
        top_k: int = 50,
    ) -> list[tuple[str, str, float]]:
        query_terms = set(tokenize(query))
        scores: Counter[tuple[str, str]] = Counter()
        document_count = len(self.documents)
        if not query_terms or not document_count:
            return []
        average_length = max(self.average_length, 1.0)
        for token in sorted(query_terms):
            frequency = self.document_frequency.get(token, 0)
            if not frequency:
                continue
            inverse_frequency = math.log1p(
                (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for key in self.postings[token]:
                if allowed_kinds is not None and key[0] not in allowed_kinds:
                    continue
                token_frequency = self.documents[key][token]
                length_factor = 1 - self.b + self.b * self.lengths[key] / average_length
                denominator = token_frequency + self.k1 * length_factor
                scores[key] += inverse_frequency * (
                    token_frequency * (self.k1 + 1) / denominator
                )
        ranked = [
            (kind, record_id, score)
            for (kind, record_id), score in scores.items()
            if score > 0
        ]
        ranked.sort(key=lambda row: (-row[2], row[0], row[1]))
        return ranked[: max(1, int(top_k))]

    def cosine_search(self, query, kind, top_k):
        def weighted(counts):
            return {term: frequency * (1 + math.log((1 + len(self.documents)) / (1 + self.document_frequency[term])))
                    for term, frequency in sorted(counts.items()) if term in self.postings}

        query_vector = weighted(Counter(tokenize(query)))
        query_norm = math.hypot(*query_vector.values())
        if not query_norm:
            return []
        candidates = {key for term in query_vector for key in self.postings[term] if key[0] == kind}
        scores = []
        for key in candidates:
            vector = weighted(self.documents[key])
            dot = sum(value * vector.get(term, 0) for term, value in query_vector.items())
            scores.append((*key, dot / (query_norm * math.hypot(*vector.values()))))
        return sorted(scores, key=lambda item: (-item[2], item[1]))[:top_k]
