from __future__ import annotations
import difflib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Sequence
def _default_normalizer() -> Normalizer:
    return Normalizer(norm="l2")


def _clean_creator_value(value: str | float) -> str:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped
    return ""


def _ensure_list(value: Sequence[str] | float | None) -> list[str]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

def _list_identity(tokens: Sequence[str]) -> Sequence[str]:
    """Returns tokens unchanged (vectorizer passthrough)."""
    return tokens


CREATOR_ROLE_KEYWORDS = {
    "original story",
    "original author",
    "story",
    "author",
    "creator",
    "manga",
    "novel",
}


def extract_creator(staff_json: str | float) -> str | None:
    if pd.isna(staff_json) or not staff_json:
        return None
    try:
        entries = json.loads(staff_json)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(entries, list):
        return None

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role", "")).strip().casefold()
        if not role:
            continue
        if any(keyword in role for keyword in CREATOR_ROLE_KEYWORDS):
            name_info = entry.get("name")
            if isinstance(name_info, dict):
                candidate = name_info.get("full") or name_info.get("native")
                if candidate:
                    return str(candidate)
            elif isinstance(name_info, str) and name_info.strip():
                return name_info.strip()

            node_info = entry.get("node")
            if isinstance(node_info, dict):
                node_name = node_info.get("name")
                if isinstance(node_name, dict):
                    candidate = node_name.get("full") or node_name.get("native")
                    if candidate:
                        return str(candidate)
                elif isinstance(node_name, str) and node_name.strip():
                    return node_name.strip()

            staff_info = entry.get("staff")
            if isinstance(staff_info, dict):
                staff_name = staff_info.get("name")
                if isinstance(staff_name, dict):
                    candidate = staff_name.get("full") or staff_name.get("native")
                    if candidate:
                        return str(candidate)
                elif isinstance(staff_name, str) and staff_name.strip():
                    return staff_name.strip()

    return None


def decode_unicode_escapes(text: str | float) -> str | None:
    if pd.isna(text):
        return None
    if not isinstance(text, str):
        return text
    try:
        return bytes(text, "utf-8").decode("unicode_escape")
    except (UnicodeDecodeError, ValueError):
        return text


def _decode_description(text: str | float) -> str:
    decoded = decode_unicode_escapes(text)
    if decoded is None:
        return ""
    if isinstance(decoded, str):
        return decoded
    return str(decoded)


def extract_tag_names(tags_json: str | float) -> list[str]:
    if pd.isna(tags_json) or not tags_json:
        return []
    try:
        tags_payload = json.loads(tags_json)
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(tags_payload, list):
        return []

    tag_names: list[str] = []
    for tag in tags_payload:
        if isinstance(tag, dict):
            name = tag.get("name")
            if isinstance(name, str) and name.strip():
                tag_names.append(name.strip())
        elif isinstance(tag, str) and tag.strip():
            tag_names.append(tag.strip())
    return tag_names


def parse_genre_names(genres_value: str | float | list[str]) -> list[str]:
    if isinstance(genres_value, list):
        return [str(genre) for genre in genres_value if str(genre).strip()]
    if pd.isna(genres_value):
        return []
    if isinstance(genres_value, str):
        trimmed = genres_value.strip()
        if not trimmed:
            return []
        try:
            parsed = json.loads(trimmed)
        except (ValueError, json.JSONDecodeError, TypeError):
            return [item.strip() for item in trimmed.split(",") if item.strip()]
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return []


@lru_cache(maxsize=8192)
def _normalize_title(title: str) -> str:
    if not isinstance(title, str):
        return ""
    base = title.casefold()
    base = re.sub(r"\([^)]*\b(season|part|ova|special|film|movie)\s*\d+[^)]*\)", " ", base)
    base = re.sub(r"\b(season|cour|part|chapter|arc|ova|special|movie|film|episode|ep|remake|final|last)\s*\d*\b", " ", base)
    base = re.sub(r"\b(ii|iii|iv|v|vi|vii|viii|ix|x)\b", " ", base)
    base = re.sub(r"\b\d+\b", " ", base)
    base = re.sub(r"\b(remaster(ed)?|deluxe|director's cut|uncut|uncensored|complete)\b", " ", base)
    base = base.replace("\u3010", " ").replace("\u3011", " ")
    base = re.sub(r"[^a-z0-9\s]", " ", base)
    base = re.sub(r"\s+", " ", base)
    return base.strip()


def _title_tokens(title: str) -> set[str]:
    normalized = _normalize_title(title)
    return {token for token in normalized.split() if token}


_ROMAN_DIGITS = {
    "i": 1,
    "v": 5,
    "x": 10,
    "l": 50,
    "c": 100,
    "d": 500,
    "m": 1000,
}


_NUMBER_WORDS = {
    "one": 1,
    "first": 1,
    "two": 2,
    "second": 2,
    "three": 3,
    "third": 3,
    "four": 4,
    "fourth": 4,
    "five": 5,
    "fifth": 5,
    "six": 6,
    "sixth": 6,
    "seven": 7,
    "seventh": 7,
    "eight": 8,
    "eighth": 8,
    "nine": 9,
    "ninth": 9,
    "ten": 10,
    "tenth": 10,
}


_SECONDARY_MARKERS = re.compile(
    r"\b(cour|chapter|arc|ova|special|movie|film|episode|ep|remake)\b",
    re.IGNORECASE,
)


_SEASON_PART_AFTER = re.compile(
    r"\b(season|part)\s+(?P<number>(\d+)(?:st|nd|rd|th)?|[ivxlcdm]+|" + "|".join(_NUMBER_WORDS.keys()) + r")\b",
    re.IGNORECASE,
)


_SEASON_PART_BEFORE = re.compile(
    r"\b(?P<number>(\d+)(?:st|nd|rd|th)?|[ivxlcdm]+|" + "|".join(_NUMBER_WORDS.keys()) + r")\s+(season|part)\b",
    re.IGNORECASE,
)


def _roman_to_int(value: str) -> int | None:
    total = 0
    prev = 0
    for char in reversed(value):
        digit = _ROMAN_DIGITS.get(char)
        if digit is None:
            return None
        if digit < prev:
            total -= digit
        else:
            total += digit
            prev = digit
    return total


def _parse_ordinal_token(token: str) -> int | None:
    cleaned = re.sub(r"(st|nd|rd|th)$", "", token)
    if cleaned.isdigit():
        return int(cleaned)
    roman = _roman_to_int(cleaned)
    if roman is not None:
        return roman
    return _NUMBER_WORDS.get(cleaned)


def _has_sequel_marker(title: str) -> bool:
    if not isinstance(title, str):
        return False
    lowered = title.casefold()
    if not lowered.strip():
        return False

    for pattern in (_SEASON_PART_AFTER, _SEASON_PART_BEFORE):
        for match in pattern.finditer(lowered):
            number_token = match.group("number")
            if not number_token:
                return True
            number_value = _parse_ordinal_token(number_token.lower())
            if number_value is None:
                return True
            if number_value > 1:
                return True

    if _SECONDARY_MARKERS.search(lowered):
        return True

    return False


def _titles_are_equivalent_for_dataset(first: str, second: str) -> bool:
    if not first or not second:
        return False
    if first == second:
        return True
    norm_first = _normalize_title(first)
    norm_second = _normalize_title(second)
    if not norm_first or not norm_second:
        return False
    if norm_first == norm_second:
        return True
    if norm_first in norm_second or norm_second in norm_first:
        return True
    tokens_first = _title_tokens(first)
    tokens_second = _title_tokens(second)
    if tokens_first and tokens_second:
        overlap = len(tokens_first & tokens_second) / min(len(tokens_first), len(tokens_second))
        if overlap >= 0.75:
            return True
    similarity = difflib.SequenceMatcher(None, norm_first, norm_second).ratio()
    return similarity >= 0.88


def _drop_duplicate_titles(df: pd.DataFrame) -> pd.DataFrame:
    seen: dict[str, str] = {}
    keep_indices: list[int] = []
    for idx, row in df.iterrows():
        title_candidates = [
            value.strip()
            for value in (row.get("title_english"), row.get("title_romaji"))
            if isinstance(value, str) and value.strip()
        ]
        if not title_candidates:
            keep_indices.append(idx)
            continue

        duplicate_detected = False
        normalized_candidates = {_normalize_title(value) for value in title_candidates}
        for normalized in normalized_candidates:
            if not normalized:
                continue
            existing = seen.get(normalized)
            if existing and any(
                _titles_are_equivalent_for_dataset(existing, candidate)
                for candidate in title_candidates
            ):
                duplicate_detected = True
                break

        if duplicate_detected:
            continue

        keep_indices.append(idx)
        for title in title_candidates:
            normalized = _normalize_title(title)
            if normalized:
                seen[normalized] = title

    if not keep_indices:
        return df.iloc[0:0].copy()

    return df.loc[keep_indices].reset_index(drop=True)


def _assign_weights(values: Sequence[str]) -> dict[str, int]:
    weighted: dict[str, int] = {}
    for idx, value in enumerate(values):
        base_weight = 100 - idx * 2
        weight = max(base_weight, 40)
        if isinstance(value, str) and value.strip():
            item = value.strip()
            weighted[item] = max(weighted.get(item, 0), weight)
    return weighted


def _weight_key(weight_pair: tuple[int, str]) -> int:
    return weight_pair[0]


def merge_weighted_lists(
    first: Sequence[str],
    second: Sequence[str],
    *,
    top_k: int = 10,
) -> list[str]:
    first_weights = _assign_weights(first)
    second_weights = _assign_weights(second)
    combined: list[tuple[int, str]] = []
    combined_extend = combined.append

    for item in set(first_weights) & set(second_weights):
        combined_extend((first_weights[item] + second_weights[item], item))

    for item, weight in first_weights.items():
        if item not in second_weights:
            combined_extend((weight, item))

    for item, weight in second_weights.items():
        if item not in first_weights:
            combined_extend((weight, item))

    combined.sort(key=_weight_key, reverse=True)
    top_items = combined[:top_k]
    return [item for _, item in top_items]


def _ranking_score_key(item: dict[str, object]) -> float:
    raw_score = item.get("ranking_score", 0.0)
    return float(raw_score)


@dataclass
class AnimeKnnPipeline:
    top_k: int = 30
    difflib_cutoff: float = 0.7
    min_words_for_substring: int = 2
    popularity_alpha: float = 0.2
    mean_score_beta: float = 0.1
    n_neighbors: int = field(default=31)
    normalizer: Normalizer = field(default_factory=_default_normalizer)

    title_weight: float = 0.1
    description_weight: float = 0.7
    creator_weight: float = 0.3
    genres_weight: float = 1.5
    tags_weight: float = 1.0
    mean_score_weight: float = 0.5
    popularity_weight: float = 1.0
    start_year_weight: float = 0.3

    def __post_init__(self) -> None:
        if self.n_neighbors <= self.top_k:
            self.n_neighbors = self.top_k + max(1, self.top_k // 5)
        self.df: pd.DataFrame | None = None
        self.normalized_features: csr_matrix | None = None
        self.knn_model: NearestNeighbors | None = None
        self.indices: pd.Series | None = None
        self.title_en_vectorizer: TfidfVectorizer | None = None
        self.description_vectorizer: TfidfVectorizer | None = None
        self.creator_vectorizer: TfidfVectorizer | None = None
        self.genres_vectorizer: TfidfVectorizer | None = None
        self.tags_vectorizer: TfidfVectorizer | None = None
        self.start_year_scaler: MinMaxScaler | None = None
        self.mean_score_scaler: StandardScaler | None = None
        self.mean_score_rank_scaler: MinMaxScaler | None = None
        self.popularity_scaler: MinMaxScaler | None = None
        self.popularity_scaled: list[float] | None = None
        self.mean_score_norm: list[float] | None = None

    def fit(self, df: pd.DataFrame) -> "AnimeKnnPipeline":
        if df.empty:
            raise ValueError("Dataset is empty; cannot train pipeline.")
        self.df = df.reset_index(drop=True).copy()

        feature_blocks: list[csr_matrix] = []

        self.title_en_vectorizer = TfidfVectorizer(min_df=2, ngram_range=(1, 2))
        title_en_features = self.title_en_vectorizer.fit_transform(self.df["title_english"].fillna(""))
        feature_blocks.append(self.title_weight * title_en_features)

        self.description_vectorizer = TfidfVectorizer(min_df=3, ngram_range=(1, 2))
        description_features = self.description_vectorizer.fit_transform(self.df["description"].fillna(""))
        feature_blocks.append(self.description_weight * description_features)

        creator_series = self.df["creator"].fillna("").apply(_clean_creator_value)
        if creator_series.str.len().sum() > 0:
            self.creator_vectorizer = TfidfVectorizer()
            creator_features = self.creator_vectorizer.fit_transform(creator_series)
            feature_blocks.append(self.creator_weight * creator_features)
        else:
            self.creator_vectorizer = None

        self.genres_vectorizer = TfidfVectorizer(
            tokenizer=_list_identity,
            preprocessor=_list_identity,
            lowercase=False,
            token_pattern=None,
        )
        genres_features = self.genres_vectorizer.fit_transform(
            self.df["genres"].apply(_ensure_list)
        )
        if genres_features.shape[1] > 0:
            feature_blocks.append(self.genres_weight * genres_features)

        self.tags_vectorizer = TfidfVectorizer(
            tokenizer=_list_identity,
            preprocessor=_list_identity,
            lowercase=False,
            token_pattern=None,
        )
        tags_features = self.tags_vectorizer.fit_transform(
            self.df["tag_names"].apply(_ensure_list)
        )
        if tags_features.shape[1] > 0:
            feature_blocks.append(self.tags_weight * tags_features)

        start_year_series = self.df["startDate_year"].fillna(self.df["startDate_year"].median())
        self.start_year_scaler = MinMaxScaler()
        start_year_scaled = self.start_year_scaler.fit_transform(start_year_series.to_frame())
        start_year_features = csr_matrix(start_year_scaled)
        feature_blocks.append(self.start_year_weight * start_year_features)

        mean_score_series = self.df["meanScore"].fillna(self.df["meanScore"].median())
        self.mean_score_scaler = StandardScaler()
        mean_score_scaled = self.mean_score_scaler.fit_transform(mean_score_series.to_frame())
        mean_score_features = csr_matrix(mean_score_scaled)
        feature_blocks.append(self.mean_score_weight * mean_score_features)
        self.mean_score_rank_scaler = MinMaxScaler()
        mean_score_rank_scaled = self.mean_score_rank_scaler.fit_transform(mean_score_series.to_frame())
        self.mean_score_norm = mean_score_rank_scaled.ravel().tolist()
        self.df["meanScore_norm"] = self.mean_score_norm

        popularity_series = self.df["popularity"].fillna(self.df["popularity"].median())
        self.popularity_scaler = MinMaxScaler()
        popularity_scaled = self.popularity_scaler.fit_transform(popularity_series.to_frame())
        popularity_features = csr_matrix(popularity_scaled)
        feature_blocks.append(self.popularity_weight * popularity_features)
        self.popularity_scaled = popularity_scaled.ravel().tolist()
        self.df["popularity_norm"] = self.popularity_scaled

        combined_features = hstack(feature_blocks).tocsr()

        self.normalizer.fit(combined_features)
        self.normalized_features = self.normalizer.transform(combined_features)

        self.knn_model = NearestNeighbors(n_neighbors=self.n_neighbors, metric="cosine", algorithm="brute")
        self.knn_model.fit(self.normalized_features)

        self.indices = pd.Series(self.df.index, index=self.df["title_english"])
        return self

    def _is_same_franchise(self, base_title: str, candidate_title: str) -> bool:
        base_norm = _normalize_title(base_title)
        candidate_norm = _normalize_title(candidate_title)
        if not base_norm or not candidate_norm:
            return False
        if base_norm == candidate_norm:
            return True

        base_tokens = _title_tokens(base_title)
        candidate_tokens = _title_tokens(candidate_title)
        if not base_tokens or not candidate_tokens:
            return False
        overlap_ratio = len(base_tokens & candidate_tokens) / min(len(base_tokens), len(candidate_tokens))
        if overlap_ratio >= 0.6:
            return True

        if difflib.SequenceMatcher(None, base_norm, candidate_norm).ratio() >= 0.86:
            return True
        return False

    def _is_similar(self, base_title: str, candidate_title: str) -> bool:
        if self._is_same_franchise(base_title, candidate_title):
            return True

        base_clean = base_title.strip()
        candidate_clean = candidate_title.strip()
        if not base_clean or not candidate_clean:
            return False

        base_tokens = base_clean.casefold().split()
        candidate_tokens = candidate_clean.casefold().split()

        if len(base_tokens) >= self.min_words_for_substring and len(candidate_tokens) >= self.min_words_for_substring:
            overlap = len(set(base_tokens) & set(candidate_tokens))
            if overlap >= max(2, min(len(base_tokens), len(candidate_tokens)) // 2):
                return True

        if difflib.get_close_matches(base_clean, [candidate_clean], n=1, cutoff=max(self.difflib_cutoff, 0.82)):
            return True

        return False

    def recommend(
        self,
        title_query: str,
        top_k: int | None = None,
        alpha: float | None = None,
        beta: float | None = None,
    ) -> pd.DataFrame:
        if self.df is None or self.knn_model is None or self.indices is None or self.normalized_features is None:
            raise RuntimeError("Fit the pipeline before requesting recommendations.")
        if not isinstance(title_query, str) or not title_query.strip():
            raise ValueError("Pass a non-empty string title.")

        effective_top_k = top_k if top_k is not None else self.top_k
        alpha_value = self.popularity_alpha if alpha is None else alpha
        beta_value = self.mean_score_beta if beta is None else beta

        title_query_clean = title_query.strip()
        matches = difflib.get_close_matches(
            title_query_clean,
            self.df["title_english"].tolist(),
            n=1,
            cutoff=0.5,
        )
        if not matches:
            raise ValueError("Could not find similar title in the dataset.")
        matched_title = matches[0]
        idx = self.indices[matched_title]

        distances, indices = self.knn_model.kneighbors(
            self.normalized_features[idx],
            n_neighbors=self.n_neighbors,
        )
        candidate_indices = indices[0]
        candidate_distances = distances[0]

        recommendations: list[dict] = []
        for neighbor_idx, distance in zip(candidate_indices, candidate_distances):
            if neighbor_idx == idx:
                continue
            candidate_title = self.df.at[neighbor_idx, "title_english"]
            if self._is_similar(matched_title, candidate_title):
                continue

            pop_norm = 0.0
            if self.popularity_scaled is not None and 0 <= neighbor_idx < len(self.popularity_scaled):
                pop_norm = float(self.popularity_scaled[neighbor_idx])
            mean_norm = 0.0
            if self.mean_score_norm is not None and 0 <= neighbor_idx < len(self.mean_score_norm):
                mean_norm = float(self.mean_score_norm[neighbor_idx])
            pop_penalty = 1.0 - pop_norm
            mean_penalty = 1.0 - mean_norm
            composite_score = float(distance) + alpha_value * pop_penalty + beta_value * mean_penalty
            similarity = 1 - float(distance)

            recommendations.append(
                {
                    "title_english": candidate_title,
                    "creator": self.df.at[neighbor_idx, "creator"],
                    "genres": self.df.at[neighbor_idx, "genres"],
                    "tag_names": self.df.at[neighbor_idx, "tag_names"],
                    "meanScore": self.df.at[neighbor_idx, "meanScore"],
                    "meanScore_norm": mean_norm,
                    "startDate_year": self.df.at[neighbor_idx, "startDate_year"],
                    "popularity": self.df.at[neighbor_idx, "popularity"],
                    "popularity_norm": pop_norm,
                    "similarity": similarity,
                    "ranking_score": composite_score,
                }
            )

        if not recommendations:
            return pd.DataFrame(
                columns=[
                    "title_english",
                    "creator",
                    "genres",
                    "tag_names",
                    "meanScore",
                    "meanScore_norm",
                    "startDate_year",
                    "popularity",
                    "popularity_norm",
                    "similarity",
                    "ranking_score",
                ]
            )

        recommendations.sort(key=_ranking_score_key)
        top_recommendations = recommendations[:effective_top_k]
        return pd.DataFrame(top_recommendations)


def prepare_anime_dataframe(csv_path: str) -> pd.DataFrame:
    """Loads the dataset and prepares features for the recommendation pipeline."""
    base_columns = [
        "title_romaji",
        "title_english",
        "description",
        "startDate_year",
        "genres",
        "tags",
        "meanScore",
        "popularity",
        "staff",
        "recommendations",
    ]
    raw_df = pd.read_csv(csv_path)
    missing_columns = [col for col in base_columns if col not in raw_df.columns]
    if missing_columns:
        raise KeyError(f"Missing columns in the source file: {missing_columns}")
    df = raw_df[base_columns].copy()
    df["description"] = df["description"].apply(_decode_description)
    df["creator"] = df["staff"].apply(extract_creator)
    df["tag_names"] = df["tags"].apply(extract_tag_names)
    df["genres"] = df["genres"].apply(parse_genre_names)
    sequel_mask = (
        df["title_english"].apply(_has_sequel_marker)
        | df["title_romaji"].apply(_has_sequel_marker)
    )
    if sequel_mask.any():
        df = df[~sequel_mask].reset_index(drop=True)
    df = _drop_duplicate_titles(df)
    df["title_base"] = df["title_english"].apply(_normalize_title)
    df.drop(columns=["staff", "recommendations", "tags"], inplace=True)
    df = df[~df["title_english"].isna()].reset_index(drop=True)
    return df


def build_pipeline(
    csv_path: str,
    *,
    top_k: int = 30,
    difflib_cutoff: float = 0.7,
    popularity_alpha: float = 0.2,
    mean_score_beta: float = 0.1,
    n_neighbors: int | None = None,
) -> AnimeKnnPipeline:
    prepared_df = prepare_anime_dataframe(csv_path)
    neighbors = n_neighbors if n_neighbors is not None else top_k + max(1, top_k // 5)
    pipeline = AnimeKnnPipeline(
        top_k=top_k,
        difflib_cutoff=difflib_cutoff,
        popularity_alpha=popularity_alpha,
        mean_score_beta=mean_score_beta,
        n_neighbors=neighbors,
    )
    pipeline.fit(prepared_df)
    return pipeline


__all__ = [
    "AnimeKnnPipeline",
    "CREATOR_ROLE_KEYWORDS",
    "build_pipeline",
    "decode_unicode_escapes",
    "extract_creator",
    "extract_tag_names",
    "merge_weighted_lists",
    "parse_genre_names",
    "prepare_anime_dataframe",
]

# pipeline = build_pipeline(
#     "anilist_anime_data_complete.csv", # Файлик в том же репозитории, что и пайплайн
#     top_k=300, # Это сколько соседей мы рассматриваем. Лучше брать число побольше, т.к. там еще несколько эвристик дальше используется, и они лучше работают при большей выборке
# )
# print(pipeline.recommend("Clannad", top_k=10, alpha=0.1, beta=0)) # Выдача рекомендация для переданного первым аргументом названия, второй аргумент - сколько рекомендаций выводить, третий аргумент отвечает за влияние популярности тайтла при ранжировании, четвертый за влияние средней оценки. Я подбирал разные значения, 0.1 на обоих работает очень неплохо

# print(pipeline.recommend("Steins;Gate", top_k=10, alpha=0.1, beta=0)["title_english"].tolist())