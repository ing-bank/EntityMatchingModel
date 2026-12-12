# Copyright (c) 2023 ING Analytics Wholesale Banking
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import polars as pl
from sklearn.base import TransformerMixin

from emm.indexing.base_indexer import SNBaseIndexer
from emm.loggers import Timer


class PolarsSortedNeighbourhoodIndexer(TransformerMixin, SNBaseIndexer):
    """Polars transformer for sorted-neighbourhood indexing."""

    def __init__(
        self,
        input_col: str = "preprocessed",
        window_length: int = 3,
        mapping_func: Callable[[str], str] | None = None,
        indexer_id: int | None = None,
    ) -> None:
        SNBaseIndexer.__init__(self, window_length=window_length)
        self.input_col = input_col
        self.gt: pl.DataFrame | None = None
        self.mapping: dict[str, int] | None = None
        self.mapping_func = mapping_func

    def _map_names(self, names: list[Any]) -> list[str]:
        values = ["" if name is None else str(name) for name in names]
        if self.mapping_func is not None:
            values = [self.mapping_func(name) for name in values]
        return values

    def fit(self, X: pl.DataFrame, y: Any = None) -> PolarsSortedNeighbourhoodIndexer:
        self.gt = X.select(self.input_col).clone()
        gt_names = self._map_names(self.gt[self.input_col].to_list())
        self.gt = self.gt.with_columns(pl.Series(self.input_col, gt_names))
        self.mapping = None
        return self

    def transform(self, X: pl.DataFrame, multiple_indexers: bool = False) -> pl.DataFrame:
        if self.gt is None:
            msg = "model is not fitted yet"
            raise ValueError(msg)

        with Timer("PolarsSortedNeighbourhoodIndexer.transform") as timer:
            timer.log_param("n", X.height)
            timer.label("index")
            gt_names = self.gt[self.input_col].to_list()
            query_names = self._map_names(X[self.input_col].to_list())

            all_names = sorted(set(gt_names) | set(query_names))
            self.mapping = {name: rank for rank, name in enumerate(all_names)}
            gt_ranks = np.asarray([self.mapping[name] for name in gt_names], dtype=np.int64)
            query_ranks = np.asarray([self.mapping[name] for name in query_names], dtype=np.int64)

            timer.label("other")
            # offsets[r] counts reference rows with rank < r, including when rank r
            # occurs only in the query batch. Stable sorting preserves gt_uid order for ties.
            n_keys = len(all_names)
            order = np.argsort(gt_ranks, kind="stable")
            offsets = np.empty(n_keys + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(np.bincount(gt_ranks, minlength=n_keys), out=offsets[1:])

            # A window shrunk below one during training must emit no pairs.
            half_window = max(-1, min(self.window_length // 2, n_keys))
            starts = offsets[np.maximum(query_ranks - half_window, 0)]
            ends = offsets[np.minimum(query_ranks + half_window + 1, n_keys)]
            counts = np.maximum(ends - starts, 0)

            # Each query contributes order[starts[i]:ends[i]]. Within its output
            # block, position j selects reference position starts[i] + j - output_starts[i].
            uid = np.repeat(np.arange(len(query_names), dtype=np.int64), counts)
            output_starts = counts.cumsum() - counts
            shifts = starts - output_starts
            gt_uid = order[np.arange(len(uid), dtype=np.int64) + shifts[uid]].astype(np.int64, copy=False)
            ranks = gt_ranks[gt_uid] - query_ranks[uid]
            scores = self._score_formula(np.abs(ranks), self.window_length)
            result = pl.DataFrame({"uid": uid, "gt_uid": gt_uid, "rank": ranks, "score": scores})
            timer.log_param("n", X.height)
        return result

    def calc_score(self, name1: pl.Series, name2: pl.Series) -> pl.DataFrame:
        if len(name1) != len(name2):
            msg = "name1 and name2 must have the same length"
            raise ValueError(msg)
        if self.mapping is None:
            msg = "no SNI mapping, calc_score is called before transform"
            raise AssertionError(msg)

        names1 = self._map_names(name1.to_list())
        names2 = self._map_names(name2.to_list())
        missing_names = set(names1 + names2) - self.mapping.keys()
        if missing_names:
            msg = f"names not found in SNI mapping: {sorted(missing_names)!r}"
            raise ValueError(msg)
        distances = [self.mapping[right] - self.mapping[left] for left, right in zip(names1, names2)]
        scores = self._score_formula(np.abs(distances), self.window_length).clip(0, 1)
        return pl.DataFrame(
            {"rank": pl.Series(distances, dtype=pl.Int64), "score": pl.Series(scores, dtype=pl.Float32)}
        )

    @staticmethod
    def _score_formula(sni_distance: Any, window_length: int) -> Any:
        half_window = window_length // 2
        if isinstance(sni_distance, (list, tuple, np.ndarray)):
            # Let NumPy infer the scale's dtype even for windows wider than Int64.
            scale = np.asarray(half_window + 1)
            return ((scale - np.asarray(sni_distance)) / scale).astype(np.float32)
        return np.float32((half_window + 1 - sni_distance) / (half_window + 1))

    def column_prefix(self) -> str:
        return "sni"

    @property
    def store_ground_truth(self) -> bool:
        return self.mapping_func is not None
