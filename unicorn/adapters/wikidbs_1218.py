"""Adapter for `datasets_joint_discovery_integration/wikidbs_1218`.

This dataset stores labels as CSVs under:
  - <root>/label_plus/<task>/(train|validate|test).csv
and raw tables as CSVs under:
  - <root>/datalake_plus/<table_name>.csv

Unicorn expects JSON datasets where each example is:
  [left_text, right_text, label]
"""

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


UNIONABLE_TASK = "unionable_table_search"
JOINABLE_TASK = "joinable_table_search"
SCHEMA_TASK = "schema_matching"
ENTITY_TASK = "entity_matching"

SUPPORTED_TASKS = {
    ENTITY_TASK,
    SCHEMA_TASK,
    UNIONABLE_TASK,
    JOINABLE_TASK,
}


def _is_nan(value) -> bool:
    try:
        return pd.isna(value)
    except Exception:
        return False


def _clean_text(text: str) -> str:
    text = (text or "").replace("\n", " ").replace("\r", " ").replace("\t", " ").strip()
    # Avoid breaking Unicorn's pair-splitting logic.
    return text.replace("[SEP]", " ")


def _cell_to_text(value) -> str:
    if value is None or _is_nan(value):
        return ""
    return _clean_text(str(value))


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


class TableStore(object):
    def __init__(self, datalake_dir: Path, *, cache_tables: bool = True):
        self.datalake_dir = Path(datalake_dir)
        self.cache_tables = bool(cache_tables)
        self._tables: Dict[str, pd.DataFrame] = {}
        self._columns: Dict[str, List[str]] = {}
        self._norm_col_maps: Dict[str, Dict[str, str]] = {}
        self._column_repr_cache: Dict[Tuple[str, str, int, int], str] = {}
        self._row_repr_cache: Dict[Tuple[str, int, int, int], str] = {}
        self._table_repr_cache: Dict[Tuple[str, int, int], str] = {}

    def _table_path(self, table_name: str) -> Path:
        return self.datalake_dir / table_name

    def load_table(self, table_name: str) -> pd.DataFrame:
        if self.cache_tables and table_name in self._tables:
            return self._tables[table_name]
        path = self._table_path(table_name)
        if not path.exists():
            raise FileNotFoundError("Missing table CSV: {}".format(path))
        df = pd.read_csv(path)
        if self.cache_tables:
            self._tables[table_name] = df
        return df

    def get_columns(self, table_name: str) -> List[str]:
        if table_name in self._columns:
            return self._columns[table_name]
        path = self._table_path(table_name)
        if not path.exists():
            raise FileNotFoundError("Missing table CSV: {}".format(path))
        df = pd.read_csv(path, nrows=0)
        cols = [str(c) for c in df.columns.tolist()]
        self._columns[table_name] = cols
        return cols

    def _norm(self, name: str) -> str:
        return _clean_text(str(name)).lower().replace(" ", "").replace("_", "")

    def _get_norm_col_map(self, table_name: str) -> Dict[str, str]:
        if table_name in self._norm_col_maps:
            return self._norm_col_maps[table_name]
        mapping: Dict[str, str] = {}
        for col in self.get_columns(table_name):
            mapping.setdefault(self._norm(col), col)
        self._norm_col_maps[table_name] = mapping
        return mapping

    def resolve_column(self, table_name: str, column_name: str) -> Optional[str]:
        cols = self.get_columns(table_name)
        if column_name in cols:
            return column_name
        norm_map = self._get_norm_col_map(table_name)
        return norm_map.get(self._norm(column_name))

    def serialize_row(
        self,
        table_name: str,
        row_id: int,
        *,
        max_cols: int = 20,
        max_cell_chars: int = 80,
    ) -> str:
        key = (table_name, int(row_id), int(max_cols), int(max_cell_chars))
        if key in self._row_repr_cache:
            return self._row_repr_cache[key]

        df = self.load_table(table_name)
        if row_id < 0 or row_id >= len(df):
            text = "[ROW] {}[{}] <OUT_OF_RANGE>".format(table_name, row_id)
            self._row_repr_cache[key] = text
            return text

        row = df.iloc[int(row_id)]
        cols = df.columns.tolist()
        parts: List[str] = ["[ROW]", table_name]
        used = 0
        for col in cols:
            if max_cols > 0 and used >= max_cols:
                break
            val = _cell_to_text(row[col])
            if not val:
                continue
            parts.append("[COL]")
            parts.append(_truncate(_clean_text(str(col)), max_cell_chars))
            parts.append("[VAL]")
            parts.append(_truncate(val, max_cell_chars))
            used += 1
        text = " ".join(parts).strip()
        self._row_repr_cache[key] = text
        return text

    def serialize_column(
        self,
        table_name: str,
        column_name: str,
        *,
        sample_size: int = 16,
        max_cell_chars: int = 80,
    ) -> str:
        resolved = self.resolve_column(table_name, column_name)
        key = (table_name, str(resolved or column_name), int(sample_size), int(max_cell_chars))
        if key in self._column_repr_cache:
            return self._column_repr_cache[key]

        if resolved is None:
            text = "[ATT] {} [VAL] <MISSING_COLUMN_IN:{}>".format(_clean_text(column_name), table_name)
            self._column_repr_cache[key] = text
            return text

        df = self.load_table(table_name)
        series = df[resolved]
        values = series.dropna().astype(str).map(_clean_text)
        values = values[values != ""]
        if len(values) == 0:
            sampled: List[str] = []
        else:
            uniq = values.drop_duplicates()
            if sample_size > 0 and len(uniq) > sample_size:
                uniq = uniq.sample(n=sample_size, random_state=42)
            sampled = [_truncate(v, max_cell_chars) for v in uniq.tolist()]

        parts: List[str] = ["[ATT]", _clean_text(resolved)]
        for v in sampled:
            parts.append("[VAL]")
            parts.append(v)
        text = " ".join(parts).strip()
        self._column_repr_cache[key] = text
        return text

    def serialize_table_schema(
        self,
        table_name: str,
        *,
        max_cols: int = 30,
        max_col_chars: int = 60,
    ) -> str:
        key = (table_name, int(max_cols), int(max_col_chars))
        if key in self._table_repr_cache:
            return self._table_repr_cache[key]

        cols = self.get_columns(table_name)
        if max_cols > 0:
            cols = cols[:max_cols]
        parts: List[str] = ["[TABLE]", table_name, "[SCHEMA]"]
        for c in cols:
            parts.append(_truncate(_clean_text(c), max_col_chars))
            parts.append("|")
        if parts and parts[-1] == "|":
            parts.pop()
        text = " ".join(parts).strip()
        self._table_repr_cache[key] = text
        return text


def _read_split_csv(dataset_root: Path, task: str, split: str) -> pd.DataFrame:
    if split == "valid":
        split = "validate"
    path = Path(dataset_root) / "label_plus" / task / (split + ".csv")
    if not path.exists():
        raise FileNotFoundError("Missing split CSV: {}".format(path))
    return pd.read_csv(path)


def _ensure_int_label(value) -> int:
    try:
        return int(value)
    except Exception:
        if str(value).strip().lower() in ("true", "yes", "pos", "positive"):
            return 1
        return 0


def convert_entity_matching(
    df: pd.DataFrame,
    tables: TableStore,
    *,
    max_cols: int = 20,
    max_cell_chars: int = 80,
) -> List[List[object]]:
    required = ["ltable_name", "l_id", "rtable_name", "r_id", "label"]
    for col in required:
        if col not in df.columns:
            raise ValueError("entity_matching missing column: {}".format(col))

    out: List[List[object]] = []
    for row in df.itertuples(index=False):
        left = tables.serialize_row(
            str(row.ltable_name),
            int(row.l_id),
            max_cols=max_cols,
            max_cell_chars=max_cell_chars,
        )
        right = tables.serialize_row(
            str(row.rtable_name),
            int(row.r_id),
            max_cols=max_cols,
            max_cell_chars=max_cell_chars,
        )
        out.append([left, right, _ensure_int_label(row.label)])
    return out


def convert_schema_matching(
    df: pd.DataFrame,
    tables: TableStore,
    *,
    sample_size: int = 16,
    max_cell_chars: int = 80,
) -> List[List[object]]:
    required = [
        "table_name_1",
        "renamed_column_name_1",
        "table_name_2",
        "renamed_column_name_2",
        "label",
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError("schema_matching missing column: {}".format(col))

    out: List[List[object]] = []
    for row in df.itertuples(index=False):
        left = tables.serialize_column(
            str(row.table_name_1),
            str(row.renamed_column_name_1),
            sample_size=sample_size,
            max_cell_chars=max_cell_chars,
        )
        right = tables.serialize_column(
            str(row.table_name_2),
            str(row.renamed_column_name_2),
            sample_size=sample_size,
            max_cell_chars=max_cell_chars,
        )
        out.append([left, right, _ensure_int_label(row.label)])
    return out


def convert_joinable_table_search(
    df: pd.DataFrame,
    tables: TableStore,
    *,
    sample_size: int = 16,
    max_cell_chars: int = 80,
) -> List[List[object]]:
    required = [
        "table_name_1",
        "column_name_1",
        "table_name_2",
        "column_name_2",
        "label",
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError("joinable_table_search missing column: {}".format(col))

    out: List[List[object]] = []
    for row in df.itertuples(index=False):
        left = tables.serialize_column(
            str(row.table_name_1),
            str(row.column_name_1),
            sample_size=sample_size,
            max_cell_chars=max_cell_chars,
        )
        right = tables.serialize_column(
            str(row.table_name_2),
            str(row.column_name_2),
            sample_size=sample_size,
            max_cell_chars=max_cell_chars,
        )
        out.append([left, right, _ensure_int_label(row.label)])
    return out


def convert_unionable_table_search(
    df: pd.DataFrame,
    tables: TableStore,
    *,
    max_cols: int = 30,
    max_col_chars: int = 60,
) -> List[List[object]]:
    required = ["table_name_1", "table_name_2", "label"]
    for col in required:
        if col not in df.columns:
            raise ValueError("unionable_table_search missing column: {}".format(col))

    out: List[List[object]] = []
    for row in df.itertuples(index=False):
        left = tables.serialize_table_schema(
            str(row.table_name_1),
            max_cols=max_cols,
            max_col_chars=max_col_chars,
        )
        right = tables.serialize_table_schema(
            str(row.table_name_2),
            max_cols=max_cols,
            max_col_chars=max_col_chars,
        )
        out.append([left, right, _ensure_int_label(row.label)])
    return out


def convert_split(
    dataset_root: Path,
    task: str,
    split: str,
    *,
    datalake_subdir: str = "datalake_plus",
    cache_tables: bool = True,
    row_max_cols: int = 20,
    col_sample_size: int = 16,
    max_cell_chars: int = 80,
    table_max_cols: int = 30,
    table_max_col_chars: int = 60,
) -> List[List[object]]:
    task = str(task)
    if task not in SUPPORTED_TASKS:
        raise ValueError("Unsupported task: {} (supported: {})".format(task, sorted(SUPPORTED_TASKS)))

    df = _read_split_csv(Path(dataset_root), task, split)
    tables = TableStore(Path(dataset_root) / datalake_subdir, cache_tables=cache_tables)

    if task == ENTITY_TASK:
        return convert_entity_matching(
            df,
            tables,
            max_cols=row_max_cols,
            max_cell_chars=max_cell_chars,
        )
    if task == SCHEMA_TASK:
        return convert_schema_matching(
            df,
            tables,
            sample_size=col_sample_size,
            max_cell_chars=max_cell_chars,
        )
    if task == JOINABLE_TASK:
        return convert_joinable_table_search(
            df,
            tables,
            sample_size=col_sample_size,
            max_cell_chars=max_cell_chars,
        )
    if task == UNIONABLE_TASK:
        return convert_unionable_table_search(
            df,
            tables,
            max_cols=table_max_cols,
            max_col_chars=table_max_col_chars,
        )
    raise AssertionError("Unhandled task: {}".format(task))


def write_unicorn_json(examples: List[List[object]], out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False)


def convert_and_write(
    dataset_root: Path,
    out_dir: Path,
    task: str,
    split: str,
    *,
    datalake_subdir: str = "datalake_plus",
    cache_tables: bool = True,
    row_max_cols: int = 20,
    col_sample_size: int = 16,
    max_cell_chars: int = 80,
    table_max_cols: int = 30,
    table_max_col_chars: int = 60,
) -> Path:
    examples = convert_split(
        dataset_root,
        task,
        split,
        datalake_subdir=datalake_subdir,
        cache_tables=cache_tables,
        row_max_cols=row_max_cols,
        col_sample_size=col_sample_size,
        max_cell_chars=max_cell_chars,
        table_max_cols=table_max_cols,
        table_max_col_chars=table_max_col_chars,
    )
    split_name = "valid" if split == "valid" else split
    out_path = Path(out_dir) / task / (split_name + ".json")
    write_unicorn_json(examples, out_path)
    return out_path


def guess_default_wikidbs_1218_root() -> Optional[Path]:
    # Convenience for local dev; no hard dependency on external path.
    candidates = [
        "/home/mengshi/table_quality/datasets_joint_discovery_integration/wikidbs_1218",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return Path(c)
    return None

