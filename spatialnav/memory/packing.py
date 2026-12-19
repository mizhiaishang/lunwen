import itertools
import math
from copy import deepcopy

from .evidence import compact, digest


class ContextCompiler:
    def __init__(self, scope, request, tokenizer=None):
        self.scope, self.request, self.tokenizer = scope, request, tokenizer
        self.registry, self.cache = {}, {}
        self.exact_options = {}
        self.serializations = 0

    def cost(self, text, unit):
        if unit == "tokens":
            if self.tokenizer is None:
                raise ValueError("tokenizer_unavailable")
            return self.tokenizer(text)
        return len(text.encode("utf-8"))

    def render(self, choices, encoding="shared", unit="bytes"):
        key = (tuple(sorted((key, value["variant_id"]) for key, value in choices.items())), encoding, unit)
        if key in self.cache:
            return self.cache[key]
        payload = {"schema": "spatial-context/v3", "scope": self.scope,
                   "task": {field: self.request[field] for field in ("action", "intent", "delivery")},
                   "encoding": encoding, "results": []}
        for field in ("start_place", "room_sequence"):
            if field in self.request:
                payload["task"][field] = self.request[field]
        sources, source_lookup, prefixes, nodes = [], {}, {}, []
        for identity, original in sorted(choices.items()):
            row = deepcopy(original)
            row.pop("variant_id", None)
            path = row.pop("path", None)
            if path:
                record = {"scope": self.scope, "start": self.request.get("start_place"), "sequence": self.request.get("room_sequence"), "places": path}
                reference = "route:" + digest(record)[:24]
                if reference in self.registry and self.registry[reference] != record:
                    raise ValueError("route reference collision")
                self.registry[reference] = record
                if self.request["delivery"] == "goal_ref":
                    row["path_ref"] = reference
                elif encoding == "flat":
                    row["path"] = path
                else:
                    parent = -1
                    for place in path:
                        edge = (parent, place)
                        if edge not in prefixes:
                            prefixes[edge] = len(nodes)
                            nodes.append([parent, place])
                        parent = prefixes[edge]
                    row["path_leaf"] = parent
            if encoding == "shared":
                for field in ("record", "observation"):
                    if field in row and "source" in row[field]:
                        source = row[field].pop("source")
                        pointer = source.pop("pointer", None)
                        source_key = compact(source)
                        if source_key not in source_lookup:
                            source_lookup[source_key] = len(sources)
                            sources.append(source)
                        row[field]["source_ref"] = source_lookup[source_key]
                        if pointer is not None:
                            row[field]["pointer"] = pointer
            payload["results"].append(row)
        if nodes:
            payload["paths"] = nodes
        if sources:
            payload["sources"] = sources
        text = compact(payload)
        self.serializations += 1
        result = text, self.cost(text, unit)
        if len(self.cache) < 30000:
            self.cache[key] = result
        return result

    def encoded(self, choices, encoding, unit):
        if encoding != "auto":
            return self.render(choices, encoding, unit)
        options = [self.render(choices, mode, unit) for mode in ("flat", "shared")]
        return min(options, key=lambda result: (result[1], result[0]))
