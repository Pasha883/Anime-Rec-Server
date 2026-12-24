"""Standalone catalog, title/LibGroup resolver, and AKANE relation graph store.

Loads ONLY `catalog.jsonl` + `relations.jsonl` (or a compact pre-built binary
`catalog_slim.pkl` cache), stripping bulky `description`/`text`/`tags` fields
so server RAM stays small and subsequent startups finish in < 1 second.
Zero dependency on `akane_d` or Ruby's `seq_dataset.pkl` / `sasrec.pt`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import gc
import json
from math import log1p
import os
from pathlib import Path
import pickle
import re
import unicodedata
import zlib

import numpy as np

CACHE_FORMAT_VERSION = 4
_ZLIB_MAGIC = b"AKSLIM04"
MAX_RELEASED_YEAR = 2026
_JUNK_TITLE_RE = re.compile(r"\b(?:cms?|pvs?|commercials?)\b|рекламн\w*\s+ролик", re.I)

DOMAINS: tuple[str, ...] = ("unknown", "anime", "manga", "ranobe", "oneshot")
ALL_DOMAIN_IDS: tuple[int, ...] = (1, 2, 3, 4)

# Edge relation sets matching AKANE (`STRICT`, `CORE`) and Ruby (`FRANCHISE_RELATIONS`)
STRICT_RELATIONS: frozenset[str] = frozenset({"ADAPTATION", "SOURCE"})
CORE_RELATIONS: frozenset[str] = STRICT_RELATIONS | {"SEQUEL", "PREQUEL"}
FRANCHISE_RELATIONS: frozenset[str] = CORE_RELATIONS | {
    "ALTERNATIVE",
    "PARENT",
    "SIDE_STORY",
    "FULL_STORY",
    "SPIN_OFF",
    "SUMMARY",
}

# Edge kind uint8 codes for compact cache storage:
# 1 = STRICT (ADAPTATION/SOURCE), 2 = CORE\STRICT (SEQUEL/PREQUEL), 3 = FRANCHISE\CORE
_KIND_STRICT = 1
_KIND_CORE_SEQ = 2
_KIND_FRAN_EXTRA = 3

# LibGroup domain -> preferred AniList media_type order
DOMAIN_TYPES: dict[str, tuple[str, ...]] = {
    "anime": ("anime",),
    "manga": ("manga", "oneshot", "ranobe"),
    "ranobe": ("ranobe", "manga", "oneshot"),
    "oneshot": ("oneshot", "manga"),
}

_TITLE_KEYS: tuple[str, ...] = ("title_romaji", "title_english", "title_native", "title_ru")
_CJK = "\u3000-\u9fff\uac00-\ud7af"
_KEEP_RE = re.compile(rf"[^0-9a-z{_CJK}\u0400-\u04ff]+")
_PAREN_NOTE_RE = re.compile(r"\((?:novel|ranobe|новелла|light novel|ln|манга|manga)\)", re.I)
_WS_RE = re.compile(r"\s+")
_MISSING = object()


def norm_title(s: str | None) -> str:
    """Normalize punctuation/accents/format-notes identically to `libgroup_resolve.norm`."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = _PAREN_NOTE_RE.sub(" ", s.lower())
    s = _KEEP_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


@dataclass
class Catalog:
    """Normalized AKANE item catalog aligned with serving bundle arrays."""

    row: dict[int, int]
    ids: np.ndarray
    domain: np.ndarray
    release: np.ndarray
    train_id: np.ndarray
    frequency: np.ndarray

    def domain_of(self, item: int) -> int:
        return int(self.domain[self.row.get(item, 0)])


def normalize_catalog_from_bundle(bundle: dict) -> Catalog:
    """Reconstruct padded Catalog arrays from an `akane_v2_serving` bundle dict."""
    raw_ids = np.asarray(bundle["catalog_ids"], dtype=np.int64)
    i32_max = np.iinfo(np.int32).max
    is_padded = len(raw_ids) >= 2 and raw_ids[0] == 0 and raw_ids[-1] == i32_max
    ids = raw_ids if is_padded else np.r_[0, raw_ids, i32_max]
    n_cat = len(ids)

    def _pad_or_use(arr_raw, fill_head: int, fill_tail: int, dtype) -> np.ndarray:
        arr = np.asarray(arr_raw, dtype=dtype)
        if len(arr) == n_cat:
            return arr
        if len(arr) == n_cat - 2:
            return np.r_[fill_head, arr, fill_tail].astype(dtype, copy=False)
        raise ValueError(f"Array length {len(arr)} incompatible with catalog length {n_cat}")

    domains = (
        _pad_or_use(bundle["domains"], 0, 0, np.int64)
        if "domains" in bundle
        else np.r_[0, np.ones(n_cat - 2, dtype=np.int64), 0]
    )
    releases = (
        _pad_or_use(bundle["release_latest"], 0, np.iinfo(np.int64).max, np.int64)
        if "release_latest" in bundle
        else np.r_[0, np.zeros(n_cat - 2, dtype=np.int64), np.iinfo(np.int64).max]
    )
    freq = (
        _pad_or_use(bundle["frequency"], 0, 0, np.int64)
        if "frequency" in bundle
        else np.zeros(n_cat, dtype=np.int64)
    )

    row_map = {int(ext): idx for idx, ext in enumerate(ids.tolist())}
    if "train_id_array" in bundle and len(bundle["train_id_array"]) == n_cat:
        train_id = np.asarray(bundle["train_id_array"], dtype=np.int64)
    elif "train_id_array" in bundle:
        train_id = _pad_or_use(bundle["train_id_array"], 0, 1, np.int64)
    else:
        id_map = bundle["id_map"]
        if isinstance(id_map, dict):
            train_id = np.ones(n_cat, dtype=np.int64)
            train_id[0] = 0
            for ext, tid in id_map.items():
                r = row_map.get(int(ext))
                if r is not None:
                    train_id[r] = int(tid)
            train_id[-1] = 1
        else:
            train_id = _pad_or_use(id_map, 0, 1, np.int64)

    return Catalog(
        row=row_map,
        ids=ids,
        domain=domains,
        release=releases,
        train_id=train_id,
        frequency=freq,
    )


def infer_through(cat: Catalog, explicit_through: int | None, bundle_through: int | None) -> int:
    if explicit_through is not None:
        return int(explicit_through)
    if bundle_through is not None:
        return int(bundle_through)
    active_mask = cat.train_id > 1
    if active_mask.any():
        return int(cat.release[active_mask].max())
    valid_mask = cat.domain > 0
    if valid_mask.any():
        return int(cat.release[valid_mask].max())
    return 0


@dataclass
class BoundGraph:
    """Bundle-bound AKANE `CORE` + `STRICT` + 1-hop `FRANCHISE` structures."""

    catalog: Catalog
    through: int
    active_aids: set[int]
    resolvable_aids: set[int]
    family: dict[int, int]
    direct: dict[int, tuple[int, ...]]
    members: dict[tuple[int, int], tuple[int, ...]]
    franchise: dict[int, tuple[int, ...]]
    by_genre_active: dict[str, list[int]]


class CatalogStore:
    """Compact in-memory catalog metadata, fuzzy/LibGroup resolver, and relation store.

    Compact metadata tuple layout in `self.meta_compact[aid]`:
      (0: media_type, 1: display_title, 2: title_ru, 3: genres_top3,
       4: year, 5: average_score, 6: popularity)
    """

    def __init__(
        self,
        *,
        meta_compact: dict[int, tuple],
        title_blob: str,
        title_offsets: np.ndarray,
        title_aids: np.ndarray,
        title_pops: np.ndarray,
        newline_titles: list[tuple[str, int, int]],
        norm_blobs: dict[str, tuple[str, np.ndarray, np.ndarray]],
        genre_all_pop_desc: dict[str, np.ndarray],
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        edge_kind: np.ndarray,
        unreleased_aids: set[int] | None = None,
        junk_aids: set[int] | None = None,
        loaded_from_cache: bool = False,
        cache_path: Path | None = None,
    ) -> None:
        self.meta_compact = meta_compact
        self._title_blob = title_blob
        self._title_offsets = title_offsets
        self._title_aids = title_aids
        self._title_pops = title_pops
        self._newline_titles = newline_titles
        self._newline_dict = {t: aid for t, aid, _ in newline_titles}
        self._norm_blobs = norm_blobs
        self._genre_all_pop_desc = genre_all_pop_desc
        self._edge_src = edge_src
        self._edge_dst = edge_dst
        self._edge_kind = edge_kind
        self.unreleased_aids: set[int] = set(unreleased_aids) if unreleased_aids else set()
        self.junk_aids: set[int] = set(junk_aids) if junk_aids else set()
        self.loaded_from_cache = loaded_from_cache
        self.cache_path = cache_path
        self._resolve_cache: dict[tuple[str, str], int | None] = {}

    def materialize_title_index(self) -> dict[str, int]:
        """Materialize lowercase `title -> anilist_id` dict on demand (for diagnostics/tests)."""
        out: dict[str, int] = {}
        if len(self._title_blob) > 2:
            keys = self._title_blob[1:-1].split("\n")
            for k, aid in zip(keys, self._title_aids.tolist()):
                out[k] = int(aid)
        out.update(self._newline_dict)
        return out

    def exact_title_lookup(self, s_low: str) -> int | None:
        """Exact lowercase title lookup in O(1)-amortized C `memmem` with zero dict RAM."""
        if not s_low:
            return None
        if "\n" in s_low:
            return self._newline_dict.get(s_low)
        pos = self._title_blob.find("\n" + s_low + "\n")
        if pos == -1:
            return None
        ent_idx = int(np.searchsorted(self._title_offsets, pos + 1, side="left"))
        return int(self._title_aids[ent_idx])

    def _exact_norm_in_type(self, mt: str, k_norm: str) -> int | None:
        pack = self._norm_blobs.get(mt)
        if pack is None:
            return None
        blob, offsets, aids = pack
        pos = blob.find("\n" + k_norm + "\n")
        if pos == -1:
            return None
        ent_idx = int(np.searchsorted(offsets, pos + 1, side="left"))
        return int(aids[ent_idx])

    # ------------------------------------------------------------------ #
    # Construction & Slim Binary Cache                                   #
    # ------------------------------------------------------------------ #
    @classmethod
    def load(
        cls,
        *,
        catalog_jsonl: str | Path | None = None,
        relations_jsonl: str | Path | None = None,
        cache_path: str | Path | None = None,
        save_cache: bool = True,
        force_rebuild: bool = False,
    ) -> "CatalogStore":
        c_path = Path(catalog_jsonl) if catalog_jsonl is not None else None
        r_path = Path(relations_jsonl) if relations_jsonl is not None else None
        slim_path = Path(cache_path) if cache_path is not None else None

        has_raw = c_path is not None and c_path.is_file() and r_path is not None and r_path.is_file()

        if slim_path is not None and slim_path.is_file() and not force_rebuild:
            try:
                raw_bytes = slim_path.read_bytes()
                if raw_bytes.startswith(_ZLIB_MAGIC):
                    payload = pickle.loads(zlib.decompress(raw_bytes[len(_ZLIB_MAGIC) :]))
                else:
                    payload = pickle.loads(raw_bytes)
                del raw_bytes
                if isinstance(payload, dict) and payload.get("format_version") == CACHE_FORMAT_VERSION:
                    if not has_raw or (
                        payload.get("catalog_bytes") == c_path.stat().st_size
                        and payload.get("relations_bytes") == r_path.stat().st_size
                    ):
                        st = cls._from_cache_payload(payload, slim_path)
                        del payload
                        gc.collect()
                        return st
            except Exception:
                if not has_raw:
                    raise

        if not has_raw:
            raise FileNotFoundError(
                f"Neither valid slim catalog cache ({slim_path}) nor raw JSONLs "
                f"({c_path}, {r_path}) were found."
            )

        store, payload = cls._build_from_jsonl(c_path, r_path, slim_path)
        if save_cache and slim_path is not None:
            slim_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = slim_path.with_suffix(slim_path.suffix + f".{os.getpid()}.tmp")
            comp = _ZLIB_MAGIC + zlib.compress(
                pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), level=1
            )
            tmp_path.write_bytes(comp)
            del comp
            os.replace(tmp_path, slim_path)
            store.cache_path = slim_path
        del payload
        gc.collect()
        return store

    @classmethod
    def _from_cache_payload(cls, payload: dict, slim_path: Path) -> "CatalogStore":
        raw_unrel = payload.get("unreleased_aids")
        unrel_set = (
            {int(x) for x in np.asarray(raw_unrel, dtype=np.int32).tolist()}
            if raw_unrel is not None
            else set()
        )
        raw_junk = payload.get("junk_aids")
        junk_set = (
            {int(x) for x in np.asarray(raw_junk, dtype=np.int32).tolist()}
            if raw_junk is not None
            else set()
        )
        return cls(
            meta_compact=payload["meta_compact"],
            title_blob=payload["title_blob"],
            title_offsets=payload["title_offsets"],
            title_aids=payload["title_aids"],
            title_pops=payload["title_pops"],
            newline_titles=payload["newline_titles"],
            norm_blobs=payload["norm_blobs"],
            genre_all_pop_desc=payload["genre_all_pop_desc"],
            edge_src=payload["edge_src"],
            edge_dst=payload["edge_dst"],
            edge_kind=payload["edge_kind"],
            unreleased_aids=unrel_set,
            junk_aids=junk_set,
            loaded_from_cache=True,
            cache_path=slim_path,
        )

    @classmethod
    def _build_from_jsonl(
        cls, catalog_jsonl: Path, relations_jsonl: Path, slim_path: Path | None
    ) -> tuple["CatalogStore", dict]:
        # Parse only serving + indexing fields; discard bulky description/text/tags immediately
        parsed_rows: list[tuple[int, int, str, str, str | None, tuple[str, ...], tuple[str, ...], int | None, object, tuple[str, ...]]] = []
        unreleased_list: list[int] = []
        junk_list: list[int] = []
        with catalog_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                aid = int(r["anilist_id"])
                status_val = str(r.get("status") or "").strip().upper()
                yr_val = r.get("year")
                if status_val == "NOT_YET_RELEASED" or (
                    isinstance(yr_val, int) and not isinstance(yr_val, bool) and yr_val > MAX_RELEASED_YEAR
                ):
                    unreleased_list.append(aid)
                pop = int(r.get("popularity") or 0)
                mt = str(r.get("media_type") or "unknown")
                fmt_val = str(r.get("anilist_format") or r.get("format") or "").strip().upper()
                t_rom = r.get("title_romaji")
                t_eng = r.get("title_english")
                t_nat = r.get("title_native")
                t_ru = r.get("title_ru")
                disp_title = t_rom or t_eng or t_nat or str(aid)
                raw_genres = tuple(str(g) for g in (r.get("genres") or []) if g)
                raw_titles = tuple(
                    t for t in (t_rom, t_eng, t_nat, t_ru, *(r.get("synonyms") or ())) if t
                )
                if fmt_val == "MUSIC" or any(
                    isinstance(t, str) and _JUNK_TITLE_RE.search(t) for t in raw_titles
                ):
                    junk_list.append(aid)
                parsed_rows.append((
                    -pop,
                    aid,
                    mt,
                    disp_title,
                    t_ru,
                    raw_genres[:3],
                    raw_genres,
                    r.get("year"),
                    r.get("average_score"),
                    raw_titles,
                ))

        # Sort by popularity descending (preserving file order on ties, matching Ruby's sorted(..., key=-pop))
        parsed_rows.sort(key=lambda x: x[0])

        meta_compact: dict[int, tuple] = {}
        seen_titles: set[str] = set()
        blob_parts: list[str] = ["\n"]
        offsets_list: list[int] = []
        aids_list: list[int] = []
        pops_list: list[int] = []
        newline_titles: list[tuple[str, int, int]] = []
        pos = 1

        norm_seen: dict[str, set[str]] = {}
        norm_parts: dict[str, list[str]] = {}
        norm_offs: dict[str, list[int]] = {}
        norm_aids_map: dict[str, list[int]] = {}
        norm_pos: dict[str, int] = {}

        genre_lists: dict[str, list[int]] = defaultdict(list)

        for neg_pop, aid, mt, disp_title, t_ru, genres_top3, full_genres, year, avg, raw_titles in parsed_rows:
            pop = -neg_pop
            meta_compact[aid] = (mt, disp_title, t_ru, genres_top3, year, avg, pop)
            mt_seen = norm_seen.get(mt)
            if mt_seen is None:
                mt_seen = set()
                norm_seen[mt] = mt_seen
                norm_parts[mt] = ["\n"]
                norm_offs[mt] = []
                norm_aids_map[mt] = []
                norm_pos[mt] = 1
            mt_parts = norm_parts[mt]
            mt_offs = norm_offs[mt]
            mt_aids = norm_aids_map[mt]

            for raw_t in raw_titles:
                s_low = raw_t.lower().strip()
                if s_low and s_low not in seen_titles:
                    seen_titles.add(s_low)
                    if "\n" not in s_low:
                        offsets_list.append(pos)
                        aids_list.append(aid)
                        pops_list.append(neg_pop)
                        blob_parts.append(s_low)
                        blob_parts.append("\n")
                        pos += len(s_low) + 1
                    else:
                        newline_titles.append((s_low, aid, neg_pop))

                k_norm = norm_title(raw_t)
                if k_norm and k_norm not in mt_seen:
                    mt_seen.add(k_norm)
                    mt_offs.append(norm_pos[mt])
                    mt_aids.append(aid)
                    mt_parts.append(k_norm)
                    mt_parts.append("\n")
                    norm_pos[mt] += len(k_norm) + 1

            for g in full_genres:
                genre_lists[g].append(aid)

        del parsed_rows, seen_titles, norm_seen

        title_blob = "".join(blob_parts)
        title_offsets = np.asarray(offsets_list, dtype=np.int32)
        title_aids = np.asarray(aids_list, dtype=np.int32)
        title_pops = np.asarray(pops_list, dtype=np.int32)

        norm_blobs: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
        for mt, parts in norm_parts.items():
            norm_blobs[mt] = (
                "".join(parts),
                np.asarray(norm_offs[mt], dtype=np.int32),
                np.asarray(norm_aids_map[mt], dtype=np.int32),
            )
        del blob_parts, offsets_list, aids_list, pops_list, norm_parts, norm_offs, norm_aids_map

        genre_all_pop_desc = {
            g: np.asarray(aids, dtype=np.int32) for g, aids in genre_lists.items()
        }

        # Parse relations.jsonl into compact deduplicated integer edge arrays
        seen_edges: dict[tuple[int, int], int] = {}
        with relations_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel = json.loads(line)
                kind = rel.get("relation")
                if kind not in FRANCHISE_RELATIONS:
                    continue
                a = rel.get("source")
                b = rel.get("target")
                if type(a) is not int or type(b) is not int:
                    continue
                k_code = (
                    _KIND_STRICT
                    if kind in STRICT_RELATIONS
                    else (_KIND_CORE_SEQ if kind in CORE_RELATIONS else _KIND_FRAN_EXTRA)
                )
                pair = (a, b)
                prev = seen_edges.get(pair)
                if prev is None or k_code < prev:
                    seen_edges[pair] = k_code

        n_edges = len(seen_edges)
        edge_src = np.empty(n_edges, dtype=np.int32)
        edge_dst = np.empty(n_edges, dtype=np.int32)
        edge_kind = np.empty(n_edges, dtype=np.uint8)
        for i, ((a, b), kc) in enumerate(seen_edges.items()):
            edge_src[i] = a
            edge_dst[i] = b
            edge_kind[i] = kc

        payload = {
            "format_version": CACHE_FORMAT_VERSION,
            "catalog_bytes": catalog_jsonl.stat().st_size,
            "relations_bytes": relations_jsonl.stat().st_size,
            "meta_compact": meta_compact,
            "title_blob": title_blob,
            "title_offsets": title_offsets,
            "title_aids": title_aids,
            "title_pops": title_pops,
            "newline_titles": newline_titles,
            "norm_blobs": norm_blobs,
            "genre_all_pop_desc": genre_all_pop_desc,
            "edge_src": edge_src,
            "edge_dst": edge_dst,
            "edge_kind": edge_kind,
            "unreleased_aids": np.asarray(sorted(set(unreleased_list)), dtype=np.int32),
            "junk_aids": np.asarray(sorted(set(junk_list)), dtype=np.int32),
        }
        store = cls._from_cache_payload(payload, slim_path or Path(""))
        store.loaded_from_cache = False
        store.cache_path = slim_path
        return store, payload

    # ------------------------------------------------------------------ #
    # Bundle Graph Binding (`CORE`, `STRICT`, 1-hop `FRANCHISE`)         #
    # ------------------------------------------------------------------ #
    def bind_bundle(self, cat: Catalog, through: int) -> BoundGraph:
        """Build exact AKANE `Snapshot` structures + 1-hop `franchise` for `cat` at `through`."""
        universe: dict[int, str] = {
            int(i): DOMAINS[d]
            for i, d, r in zip(cat.ids.tolist(), cat.domain.tolist(), cat.release.tolist())
            if d and r <= through
        }
        active_arr = cat.ids[cat.train_id > 1]
        meta_keys = self.meta_compact.keys()
        active_aids = {int(i) for i in active_arr.tolist() if int(i) in meta_keys}
        resolvable_aids = {
            int(i)
            for i, d in zip(cat.ids[1:-1].tolist(), cat.domain[1:-1].tolist())
            if d > 0 and int(i) in meta_keys
        }

        # 1. 1-hop bidirectional FRANCHISE_RELATIONS (all 10 Ruby relation types)
        fran_sets: dict[int, set[int]] = defaultdict(set)
        src_list = self._edge_src.tolist()
        dst_list = self._edge_dst.tolist()
        kind_list = self._edge_kind.tolist()

        # 2. Union-find for CORE connected components + STRICT cross-domain direct_adaptations
        parent: dict[int, int] = {}

        def _find(item: int) -> int:
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        direct_sets: dict[int, set[int]] = defaultdict(set)

        for a, b, kc in zip(src_list, dst_list, kind_list):
            fran_sets[a].add(b)
            fran_sets[b].add(a)
            if kc <= _KIND_CORE_SEQ and a != b:
                ua = universe.get(a)
                ub = universe.get(b)
                if ua is not None and ub is not None:
                    parent.setdefault(a, a)
                    parent.setdefault(b, b)
                    ra, rb = _find(a), _find(b)
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb
                    if kc == _KIND_STRICT and ua != ub and ua != "unknown" and ub != "unknown":
                        direct_sets[a].add(b)
                        direct_sets[b].add(a)

        family = {item: _find(item) for item in parent}
        direct = {item: tuple(neighbors) for item, neighbors in direct_sets.items()}
        franchise = {item: tuple(neighbors) for item, neighbors in fran_sets.items()}

        members_lists: dict[tuple[int, int], list[int]] = defaultdict(list)
        for item in sorted(active_arr.tolist()):
            item_i = int(item)
            row = cat.row[item_i]
            d = int(cat.domain[row])
            members_lists[(d, family.get(item_i, item_i))].append(item_i)
        members = {k: tuple(v) for k, v in members_lists.items()}

        by_genre_active: dict[str, list[int]] = {}
        for g, arr in self._genre_all_pop_desc.items():
            kept = [int(a) for a in arr.tolist() if int(a) in active_aids]
            if kept:
                by_genre_active[g] = kept

        return BoundGraph(
            catalog=cat,
            through=through,
            active_aids=active_aids,
            resolvable_aids=resolvable_aids,
            family=family,
            direct=direct,
            members=members,
            franchise=franchise,
            by_genre_active=by_genre_active,
        )

    # ------------------------------------------------------------------ #
    # Exact 13-feature AKANE `describe`                                  #
    # ------------------------------------------------------------------ #
    @staticmethod
    def describe_domain(
        history: list[int],
        d: int,
        timestamp: int,
        bound: BoundGraph,
        *,
        crowd: bool = True,
    ) -> dict[int, tuple[float, ...]]:
        """Compute exact 13-feature K_f dictionary matching `akane_d.views.describe`."""
        cat = bound.catalog
        last = {item: j for j, item in enumerate(history)}
        families = Counter(bound.family.get(item, item) for item in last)
        neighbors: dict[int, list[int]] = defaultdict(list)
        for item in last:
            for other in bound.direct.get(item, ()):
                if cat.domain_of(other) == d:
                    neighbors[other].append(item)

        features: dict[int, tuple[float, ...]] = {}
        hist_last_idx = len(history) - 1
        for fam_id, count in families.items():
            c_feat = log1p(min(count, 32))
            for item in bound.members.get((d, fam_id), ()):
                if item in last or cat.release[cat.row[item]] > timestamp:
                    continue
                sources = neighbors.get(item)
                if sources:
                    lag = min(hist_last_idx - last[a] for a in sources)
                    f1 = f2 = f3 = f4 = 0.0
                    for a in sources:
                        da = cat.domain_of(a)
                        if da == 1:
                            f1 = 1.0
                        elif da == 2:
                            f2 = 1.0
                        elif da == 3:
                            f3 = 1.0
                        elif da == 4:
                            f4 = 1.0
                    features[item] = (
                        1.0,
                        0.0,
                        1.0 / (1 + lag),
                        log1p(min(len(sources), 32)),
                        c_feat,
                        f1,
                        f2,
                        f3,
                        f4,
                    )
                else:
                    features[item] = (0.0, 1.0, 0.0, 0.0, c_feat, 0.0, 0.0, 0.0, 0.0)

        if crowd and features:
            n_direct = sum(1 for v in features.values() if v[0] > 0.0)
            n_other = len(features) - n_direct
            n_same = sum(1 for item in last if cat.domain_of(item) == d)
            ld = log1p(min(n_direct, 64))
            lo = log1p(min(n_other, 256))
            ls = log1p(min(n_same, 128))
            features = {
                item: (*v, v[0] * ld, v[1] * lo, v[0] * ls, v[1] * ls)
                for item, v in features.items()
            }
        return features

    # ------------------------------------------------------------------ #
    # Title / AniList ID / `libgroup:<domain>:<slug>` Query Resolution   #
    # ------------------------------------------------------------------ #
    def format_rec(self, aid: int, score_val: float, group: str | None = None) -> dict:
        m = self.meta_compact[aid]
        out = {
            "anilist_id": aid,
            "media_type": m[0],
            "title": m[1],
            "title_ru": m[2],
            "score": round(float(score_val), 3),
            "genres": list(m[3]),
            "year": m[4],
            "avg": m[5],
            "pop": m[6],
        }
        if group is not None:
            out["group"] = group
        return out

    def history_entry(self, aid: int) -> tuple[str | None, str]:
        m = self.meta_compact[aid]
        return (m[0], m[1])

    def _match_libgroup_names(self, names: list[str], domain: str) -> int | None:
        keys = [norm_title(n) for n in names if n]
        if not keys:
            return None
        types = DOMAIN_TYPES.get(domain, (domain,) if domain else ("anime", "manga", "ranobe", "oneshot"))
        for mt in types:
            for k in keys:
                aid = self._exact_norm_in_type(mt, k)
                if aid is not None:
                    return aid

        best: int | None = None
        best_rank: tuple[int, int, int] | None = None
        for rank_type, mt in enumerate(types):
            pack = self._norm_blobs.get(mt)
            if pack is None:
                continue
            blob, offsets, aids = pack
            for k in keys:
                if len(k) < 6:
                    continue
                # 1) C-memmem scan for catalog titles containing `k` (`k in t`)
                idx_pos = blob.find(k)
                while idx_pos != -1:
                    ent_idx = int(np.searchsorted(offsets, idx_pos, side="right")) - 1
                    if ent_idx >= 0:
                        aid = int(aids[ent_idx])
                        rank = (rank_type, 1, -self.meta_compact[aid][6])
                        if best_rank is None or rank < best_rank:
                            best = aid
                            best_rank = rank
                    idx_pos = blob.find(k, idx_pos + 1)

                # 2) Word-span probe for catalog titles contained inside `k` (`t in k`, len(t) >= 6)
                words = k.split(" ")
                n_w = min(len(words), 14)
                for i_w in range(n_w):
                    for j_w in range(i_w + 1, n_w + 1):
                        sub = " ".join(words[i_w:j_w])
                        if len(sub) < 6 or sub == k:
                            continue
                        sub_aid = self._exact_norm_in_type(mt, sub)
                        if sub_aid is not None:
                            rank = (rank_type, 1, -self.meta_compact[sub_aid][6])
                            if best_rank is None or rank < best_rank:
                                best = sub_aid
                                best_rank = rank
        return best

    def resolve(self, query) -> int | None:
        """Resolve an int AniList ID, `al:123`, `libgroup:<dom>:<slug>`, dict, or title string."""
        if query is None or isinstance(query, bool):
            return None
        if isinstance(query, (int, np.integer)):
            aid = int(query)
            return aid if aid in self.meta_compact else None

        if isinstance(query, dict):
            raw_aid = query.get("anilist_id")
            if raw_aid is not None and not isinstance(raw_aid, bool):
                try:
                    aid_i = int(raw_aid)
                    if aid_i in self.meta_compact:
                        return aid_i
                except (TypeError, ValueError):
                    pass
            dom = str(query.get("domain") or query.get("media_type") or "").strip().lower()
            names = [
                query.get("name"),
                query.get("eng_name"),
                query.get("rus_name"),
                query.get("title"),
                *(query.get("otherNames") or ()),
            ]
            str_names = [str(n) for n in names if isinstance(n, str) and n.strip()]
            if dom:
                return self._match_libgroup_names(str_names, dom)
            for n in str_names:
                aid = self.resolve(n)
                if aid is not None:
                    return aid
            return None

        if not isinstance(query, str):
            return None

        s_raw = query.strip()
        if not s_raw:
            return None

        s_low = s_raw.lower()

        # 1) Direct numeric or `al:<id>` string
        if s_low.isdigit():
            aid = int(s_low)
            if aid in self.meta_compact:
                return aid
        elif s_low.startswith("al:") and s_low[3:].strip().isdigit():
            aid = int(s_low[3:].strip())
            if aid in self.meta_compact:
                return aid

        # 2) `libgroup:<domain>:<slug_or_id_or_title>`
        if s_low.startswith("libgroup:"):
            parts = s_raw.split(":", 2)
            if len(parts) == 3:
                dom = parts[1].strip().lower()
                tail = parts[2].strip()
                if not tail:
                    return None
                tail_clean = tail[3:].strip() if tail.lower().startswith("al:") else tail
                if tail_clean.isdigit():
                    aid = int(tail_clean)
                    if aid in self.meta_compact:
                        return aid
                cache_key = ("lg:" + dom, tail.lower())
                cached = self._resolve_cache.get(cache_key, _MISSING)
                if cached is not _MISSING:
                    return cached  # type: ignore[return-value]
                cand_names = [tail]
                spaced = tail.replace("-", " ").replace("_", " ").strip()
                if spaced and spaced != tail:
                    cand_names.append(spaced)
                res_aid = self._match_libgroup_names(cand_names, dom)
                if len(self._resolve_cache) < 16384:
                    self._resolve_cache[cache_key] = res_aid
                return res_aid

        # 3) Exact lowercase title / synonym match via C-memmem blob
        aid = self.exact_title_lookup(s_low)
        if aid is not None:
            return aid

        cache_key = ("str", s_low)
        cached = self._resolve_cache.get(cache_key, _MISSING)
        if cached is not _MISSING:
            return cached  # type: ignore[return-value]

        # 4) Normalized punctuation/accent-insensitive match across all domains (pop-desc winner)
        k_norm = norm_title(s_raw)
        if k_norm:
            best_norm_aid: int | None = None
            best_norm_pop = 1  # neg_pop <= 0
            for mt in self._norm_blobs:
                cand = self._exact_norm_in_type(mt, k_norm)
                if cand is not None:
                    neg_pop = -self.meta_compact[cand][6]
                    if best_norm_aid is None or neg_pop < best_norm_pop:
                        best_norm_aid = cand
                        best_norm_pop = neg_pop
            if best_norm_aid is not None:
                if len(self._resolve_cache) < 16384:
                    self._resolve_cache[cache_key] = best_norm_aid
                return best_norm_aid

        # 5) Fast C-memmem substring scan on `_title_blob` (identical tie-break to Ruby `infer.py`)
        best_aid: int | None = None
        best_key: tuple[int, int, int] | None = None
        if "\n" not in s_low:
            blob = self._title_blob
            offsets = self._title_offsets
            aids_arr = self._title_aids
            pops_arr = self._title_pops
            idx_pos = blob.find(s_low)
            while idx_pos != -1:
                ent_idx = int(np.searchsorted(offsets, idx_pos, side="right")) - 1
                if ent_idx >= 0:
                    is_pref = 0 if idx_pos == int(offsets[ent_idx]) else 1
                    key = (is_pref, int(pops_arr[ent_idx]), ent_idx)
                    if best_key is None or key < best_key:
                        best_aid = int(aids_arr[ent_idx])
                        best_key = key
                idx_pos = blob.find(s_low, idx_pos + 1)

        if self._newline_titles:
            base_ord = len(self._title_aids)
            for extra_idx, (t_nl, nl_aid, nl_neg_pop) in enumerate(self._newline_titles):
                if s_low in t_nl:
                    key = (0 if t_nl.startswith(s_low) else 1, nl_neg_pop, base_ord + extra_idx)
                    if best_key is None or key < best_key:
                        best_aid = nl_aid
                        best_key = key

        if len(self._resolve_cache) < 16384:
            self._resolve_cache[cache_key] = best_aid
        return best_aid
