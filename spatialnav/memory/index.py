import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..mapping.graph import RoomQueryIndex
from .lexical import BM25Index


INDEX_SCHEMA = "spatial-memory-index/v2"
SUPPORTED_INDEX_SCHEMAS = {"spatial-memory-index/v1", INDEX_SCHEMA}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _stable_id(prefix: str, value: Any) -> str:
    digest = hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


def _identity(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value):
        raise ValueError("IDs must be nonempty strings or integers")
    return str(value)


@dataclass(frozen=True)
class MemoryRecord:
    namespace: str
    id: str
    kind: str
    label: str = ""
    aliases: tuple[str, ...] = ()
    text: str = ""
    parents: tuple[dict[str, str], ...] = ()
    source_ids: tuple[str, ...] = ()
    fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["aliases"] = list(self.aliases)
        result["parents"] = [dict(parent) for parent in self.parents]
        result["source_ids"] = list(self.source_ids)
        return result


class SpatialMemoryIndex:
    """One scene snapshot in one ID namespace; IDs from other systems stay separate."""

    def __init__(
        self,
        namespace: str,
        scene_id: str,
        graph_version: str,
        evidence_version: str,
        records: list[MemoryRecord],
        sources: dict[str, dict[str, Any]],
        graph_snapshot: dict[str, Any] | None = None,
        lexical_index: BM25Index | None = None,
    ) -> None:
        self.namespace = _identity(namespace)
        self.scene_id = _identity(scene_id)
        self.graph_version = _identity(graph_version)
        self.evidence_version = _identity(evidence_version)
        self.sources = dict(sources)
        self.graph_snapshot = graph_snapshot
        self.records: dict[tuple[str, str], MemoryRecord] = {}
        self.records_by_id: dict[str, MemoryRecord] = {}
        for record in records:
            if record.namespace != self.namespace:
                raise ValueError("Record namespace does not match the snapshot namespace")
            key = (record.kind, _identity(record.id))
            if key in self.records:
                raise ValueError(f"Duplicate record: {key}")
            self.records[key] = record
            self.records_by_id.setdefault(record.id, record)
        for source_id in self.sources:
            _identity(source_id)
            source = self.sources[source_id]
            if source.get("source_id", source_id) != source_id:
                raise ValueError("Source dictionary key does not match source_id")
            for field_name, expected in (
                ("scene_id", self.scene_id),
                ("graph_version", self.graph_version),
                ("evidence_version", self.evidence_version),
            ):
                if field_name in source and source[field_name] != expected:
                    raise ValueError(f"Source {source_id} has a mismatched {field_name}")
        for record in self.records.values():
            if not set(record.source_ids) <= self.sources.keys():
                raise ValueError(f"Record {record.kind}/{record.id} references an unknown source")
            for parent in record.parents:
                if parent.get("namespace") != self.namespace:
                    raise ValueError("Implicit cross-namespace parent links are not allowed")
                if (parent.get("kind"), parent.get("id")) not in self.records:
                    raise ValueError(f"Record {record.kind}/{record.id} has an unknown parent")
        if graph_snapshot is not None:
            if graph_snapshot.get("scene_id") != self.scene_id:
                raise ValueError("Graph snapshot scene_id mismatch")
            if graph_snapshot.get("graph_version") != self.graph_version:
                raise ValueError("Graph snapshot graph_version mismatch")
            if graph_snapshot.get("evidence_version") != self.evidence_version:
                raise ValueError("Graph snapshot evidence_version mismatch")
        self.lexical_index = lexical_index if lexical_index is not None else BM25Index.from_records(self.records.values())
        if set(self.lexical_index.documents) != set(self.records):
            raise ValueError("Retrieval document identities do not match memory records")

    @classmethod
    def from_snapshot(
        cls, snapshot: dict[str, Any], namespace: str | None = None
    ) -> "SpatialMemoryIndex":
        _validate_snapshot(snapshot)
        scene_id = _identity(snapshot["scene_id"])
        memory_namespace = namespace or f"hydra-room-query:{scene_id}"
        sources: dict[str, dict[str, Any]] = {}

        def add_source(reference: dict[str, Any], source_kind: str) -> str:
            source_id = _stable_id(f"source:{memory_namespace}", reference)
            sources[source_id] = {
                "source_id": source_id,
                "kind": source_kind,
                "scene_id": scene_id,
                "graph_version": snapshot["graph_version"],
                "evidence_version": snapshot["evidence_version"],
                "reference": reference,
                "state": "declared",
            }
            return source_id

        native_sources = {}
        for name, reference in snapshot.get("sources", {}).items():
            if isinstance(reference, dict) and reference.get("file") and reference.get("sha256"):
                native_sources[name] = add_source(reference, name)

        scene_record = MemoryRecord(
            namespace=memory_namespace,
            id=scene_id,
            kind="scene",
            label=scene_id,
            text="Observed scene snapshot",
            source_ids=tuple(native_sources.values()),
            fields={
                "graph_version": snapshot["graph_version"],
                "evidence_version": snapshot["evidence_version"],
                "scope": "observed_snapshot_only",
            },
        )
        building_id = "observed-snapshot"
        building_record = MemoryRecord(
            namespace=memory_namespace,
            id=building_id,
            kind="building",
            label="Observed snapshot",
            text="Summary of recorded Rooms and Places in this snapshot",
            parents=({"namespace": memory_namespace, "kind": "scene", "id": scene_id},),
            source_ids=tuple(native_sources.values()),
            fields={
                "scope": "observed_snapshot_only",
                "room_ids": sorted(snapshot.get("rooms", {})),
                "place_count": len(snapshot.get("places", {})),
            },
        )
        records = [scene_record, building_record]
        semantic_source_ids: dict[str, tuple[str, ...]] = {}
        observation_rows: list[MemoryRecord] = []
        semantic_by_room = snapshot.get("semantic_evidence", {})
        for room_id, evidence in semantic_by_room.items():
            room_sources = []
            for source_name in ("prediction_source", "view_source"):
                reference = evidence.get(source_name)
                if isinstance(reference, dict) and reference.get("file") and reference.get("sha256"):
                    room_sources.append(add_source(reference, source_name))
            semantic_source_ids[str(room_id)] = tuple(room_sources)
            for offset, view in enumerate(evidence.get("views", [])):
                view_place = view.get("place_id")
                observation_rows.append(
                    MemoryRecord(
                        namespace=memory_namespace,
                        id=f"{room_id}:view:{offset}",
                        kind="observation",
                        label=f"Observation for Room {room_id}",
                        text="Room semantic evidence view",
                        parents=({"namespace": memory_namespace, "kind": "room", "id": str(room_id)},),
                        source_ids=tuple(
                            source_id
                            for source_id in room_sources
                            if sources[source_id]["kind"] == "view_source"
                        ),
                        fields={
                            "observed_from_place": None if view_place is None else _identity(view_place),
                            "image": view.get("image"),
                            "depth": view.get("depth"),
                            "timestamp_ns": view.get("timestamp_ns"),
                            "view_direction_world": view.get("view_direction_world"),
                            "anchor_distance_m": view.get("anchor_distance_m"),
                            "room_support_fraction": view.get("room_support_fraction"),
                        },
                    )
                )

        for room_id, room_data in sorted(snapshot.get("rooms", {}).items()):
            room_id = _identity(room_id)
            evidence = semantic_by_room.get(room_id, {})
            source_ids = semantic_source_ids.get(room_id, ())
            records.append(
                MemoryRecord(
                    namespace=memory_namespace,
                    id=room_id,
                    kind="room",
                    label=str(evidence.get("primary_type") or f"Room {room_id}"),
                    aliases=tuple(
                        str(value)
                        for value in (
                            evidence.get("centered_type"),
                            evidence.get("voted_type"),
                        )
                        if value
                    ),
                    text=" ".join(
                        str(value)
                        for value in (
                            evidence.get("primary_type"),
                            evidence.get("centered_type"),
                            evidence.get("voted_type"),
                        )
                        if value
                    ),
                    parents=({"namespace": memory_namespace, "kind": "building", "id": building_id},),
                    source_ids=source_ids or tuple(native_sources.values()),
                    fields={
                        "place_ids": list(room_data.get("place_ids", [])),
                        "components": list(room_data.get("components", [])),
                        "semantic_evidence": (
                            {
                                "primary_type": evidence.get("primary_type"),
                                "centered_type": evidence.get("centered_type"),
                                "voted_type": evidence.get("voted_type"),
                                "review_state": evidence.get("review_state"),
                                "triggered": evidence.get("triggered"),
                                "source_ids": list(source_ids),
                            }
                            if evidence
                            else None
                        ),
                    },
                )
            )
        records.extend(observation_rows)
        for place_id, place_data in sorted(snapshot.get("places", {}).items()):
            place_id = _identity(place_id)
            room_id = snapshot.get("place_to_room", {}).get(place_id)
            parent_refs = (
                ({"namespace": memory_namespace, "kind": "room", "id": _identity(room_id)},)
                if room_id is not None
                else ()
            )
            records.append(
                MemoryRecord(
                    namespace=memory_namespace,
                    id=place_id,
                    kind="place",
                    label=f"Place {place_id}",
                    text=f"Place {place_id}",
                    parents=parent_refs,
                    source_ids=tuple(native_sources.values()),
                    fields={
                        "position": place_data.get("position"),
                        "clearance": place_data.get("clearance"),
                        "room_id": None if room_id is None else _identity(room_id),
                        "component_id": snapshot.get("component_by_place", {}).get(place_id),
                    },
                )
            )
        return cls(
            memory_namespace,
            scene_id,
            snapshot["graph_version"],
            snapshot["evidence_version"],
            records,
            sources,
            graph_snapshot=snapshot,
        )

    @classmethod
    def from_document(cls, document: dict[str, Any], validate_retrieval: bool = True) -> "SpatialMemoryIndex":
        if document.get("schema") not in SUPPORTED_INDEX_SCHEMAS:
            raise ValueError(f"Expected one of {sorted(SUPPORTED_INDEX_SCHEMAS)}")
        graph_snapshot = document.get("graph_snapshot")
        if graph_snapshot is not None:
            _validate_snapshot(graph_snapshot)
        records = []
        for row in document.get("records", []):
            records.append(
                MemoryRecord(
                    namespace=_identity(row["namespace"]),
                    id=_identity(row["id"]),
                    kind=_identity(row["kind"]),
                    label=str(row.get("label", "")),
                    aliases=tuple(map(str, row.get("aliases", []))),
                    text=str(row.get("text", "")),
                    parents=tuple(dict(parent) for parent in row.get("parents", [])),
                    source_ids=tuple(map(_identity, row.get("source_ids", []))),
                    fields=dict(row.get("fields", {})),
                )
            )
        serialized_retrieval_index = document.get("retrieval_index")
        loaded = BM25Index.from_dict(serialized_retrieval_index) if serialized_retrieval_index is not None else None
        index = cls(
            document["namespace"],
            document["scene_id"],
            document["graph_version"],
            document["evidence_version"],
            records,
            {row["source_id"]: row for row in document.get("sources", [])},
            graph_snapshot,
            None if validate_retrieval else loaded,
        )
        if loaded is not None and validate_retrieval:
            if loaded.to_dict() != index.lexical_index.to_dict():
                raise ValueError("Serialized retrieval index does not match memory records")
        return index

    def to_document(self) -> dict[str, Any]:
        return {
            "schema": INDEX_SCHEMA,
            "namespace": self.namespace,
            "scene_id": self.scene_id,
            "graph_version": self.graph_version,
            "evidence_version": self.evidence_version,
            "sources": [self.sources[key] for key in sorted(self.sources)],
            "records": [
                record.to_dict()
                for _, record in sorted(self.records.items(), key=lambda item: item[0])
            ],
            "retrieval_index": self.lexical_index.to_dict(),
            "graph_snapshot": self.graph_snapshot,
        }

    def get(self, kind: str, record_id: Any) -> MemoryRecord | None:
        return self.records.get((kind, _identity(record_id)))

    def children(self, kind: str, record_id: str) -> list[MemoryRecord]:
        parent_ref = {"namespace": self.namespace, "kind": kind, "id": record_id}
        return [record for record in self.records.values() if parent_ref in record.parents]

    def search_text(
        self,
        query: str,
        allowed_kinds: set[str] | None = None,
        top_k: int = 50,
    ) -> list[tuple[MemoryRecord, float]]:
        return [
            (record, score)
            for kind, record_id, score in self.lexical_index.search(
                query, allowed_kinds=allowed_kinds, top_k=top_k
            )
            if (record := self.get(kind, record_id)) is not None
        ]


def _validate_snapshot(snapshot: dict[str, Any]) -> None:
    if snapshot.get("schema") != "room-query-index/v1":
        raise ValueError("Unsupported room query snapshot")
    RoomQueryIndex.from_snapshot(snapshot)
