from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import glob
import json
import os
from pathlib import Path
import ssl
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import certifi
import duckdb
import pyarrow as pa


from datetime import datetime
from typing import Literal, Union, Callable, Dict
import warnings
from pydantic import BaseModel, Field
import polars as pl


FrameType = Literal["time", "volume", "dollar", "tick"]


class BarQuery(BaseModel):
    start_ts: Union[str, datetime]
    end_ts: Union[str, datetime]
    frame_type: FrameType = Field(
        default="time", description="Type of bars to generate"
    )
    frame_value: float = Field(
        default=60.0,
        description=(
            "Bar width. Interpretation depends on frame_type: "
            "seconds for 'time', volume per bar for 'volume', "
            "currency value per bar for 'dollar', and tick count per bar for 'tick'."
        ),
    )

    frame_type_converter: Dict[str, Callable[[BarQuery], str]] = Field(
        exclude=True,
        default_factory=lambda: {
            "time": lambda self: self.build_time_bars_sql(
                start_ts=self.start_ts, end_ts=self.end_ts, frame_value=self.frame_value
            ),
            "volume": lambda self: self.build_volume_bars_sql(
                start_ts=self.start_ts, end_ts=self.end_ts, frame_value=self.frame_value
            ),
            "dollar": lambda self: self.build_dollar_bars_sql(
                start_ts=self.start_ts, end_ts=self.end_ts, frame_value=self.frame_value
            ),
            "tick": lambda self: self.build_tick_bars_sql(
                start_ts=self.start_ts, end_ts=self.end_ts, frame_value=self.frame_value
            ),
        },
    )

    def get_sql(self) -> str:
        return self.frame_type_converter[self.frame_type](self)

    @classmethod
    def _parse_dt(cls, x) -> datetime:
        if isinstance(x, datetime):
            return x
        s = str(x).strip().replace("Z", "+00:00")
        return datetime.fromisoformat(s)

    @classmethod
    def _sql_ts_literal(cls, ts: str | datetime) -> str:
        return cls._parse_dt(ts).isoformat(sep=" ")

    @classmethod
    def _base_ticks_cte(cls, start_ts: str | datetime, end_ts: str | datetime) -> str:
        start_ts_lit = cls._sql_ts_literal(start_ts)
        end_ts_lit = cls._sql_ts_literal(end_ts)
        return f"""
    base AS (
    SELECT
        ts,
        price,
        size
    FROM ticks
    WHERE ts >= CAST('{start_ts_lit}' AS TIMESTAMP)
        AND ts < CAST('{end_ts_lit}' AS TIMESTAMP)
    ),
    base2 AS (
    SELECT
        *,
        CAST(ts AS DATE) AS d
    FROM base
    )
    """.strip()

    @classmethod
    def _ohlcv_select(cls, group_cols: str, order_col: str) -> str:
        # VWAP = sum(price*size)/sum(size)
        # Note: if you ever have size==0 rows, you can NULLIF(sum(size),0)
        return f"""
    SELECT
    {group_cols},
    min(ts) AS bar_start_ts,
    max(ts) AS bar_end_ts,

    first(price ORDER BY {order_col}) AS open,
    max(price)                        AS high,
    min(price)                        AS low,
    last(price ORDER BY {order_col})  AS close,

    CAST(sum(size) AS BIGINT) AS volume,
    CAST(sum(price * size) AS DOUBLE) / NULLIF(CAST(sum(size) AS DOUBLE), 0.0) AS vwap
    """.strip()

    @classmethod
    def _final_projection(
        cls, frame_type: str, frame_value: float, bar_start_expr: str, bar_end_expr: str
    ) -> str:
        # Enforces the output contract you described
        return f"""
    SELECT
    open, high, low, close, volume, vwap,
    bar_start_ts AS bar_start_time,
    bar_end_ts   AS bar_end_time,
    {bar_start_expr} AS bar_start,
    {bar_end_expr}   AS bar_end,
    '{frame_type}'   AS frame_type,
    {frame_value}    AS frame_value
    FROM bars
    ORDER BY bar_start_ts
    """.strip()

    @classmethod
    def build_time_bars_sql(
        cls,
        *,
        start_ts: str,  # UTC timestamp string
        end_ts: str,  # UTC timestamp string
        frame_value: float = 60.0,  # seconds per bar (default: 60s = 1 minute)
    ) -> str:
        """Build SQL for time bars.

        `frame_value` is the bar width in seconds (e.g. 60.0 for 1-minute bars).

        Notes:
        - Timestamps are assumed to be UTC (your canonical storage).
        - Bucketing is done by flooring epoch seconds to the nearest multiple of `frame_value`.
        """
        if frame_value <= 0:
            raise ValueError("frame_value must be > 0 seconds")

        base = cls._base_ticks_cte(start_ts, end_ts)

        # Bucket by N seconds using epoch seconds (works for arbitrary bar widths)
        bucket_expr = f"to_timestamp(floor(epoch(ts) / {frame_value}) * {frame_value})"

        sql = f"""
    WITH
    {base},
    t AS (
    SELECT
        *,
        {bucket_expr} AS bucket
    FROM base2
    ),
    bars AS (
    {cls._ohlcv_select(group_cols="bucket AS bar_bucket", order_col="ts")}
    FROM t
    GROUP BY bar_bucket
    )
    {cls._final_projection(
        frame_type="time",
        frame_value=frame_value,
        bar_start_expr="bar_start_ts",
        bar_end_expr="bar_end_ts",
    )}
    """.strip()
        return sql

    @classmethod
    def build_volume_bars_sql(
        cls,
        *,
        start_ts: str,
        end_ts: str,
        frame_value: float,
    ) -> str:
        base = cls._base_ticks_cte(start_ts, end_ts)

        sql = f"""
    WITH
    {base},
    t AS (
    SELECT
        *,
        sum(size) OVER (ORDER BY ts) AS cum_vol
    FROM base2
    ),
    b AS (
    SELECT
        *,
        floor((cum_vol - 1) / {int(frame_value)})::BIGINT AS bar_id
    FROM t
    ),
    bars_temp AS (
    {cls._ohlcv_select(group_cols="d, bar_id", order_col="ts")}
    FROM b
    GROUP BY d, bar_id
    ),
    bars AS (
    SELECT
        open, high, low, close, volume, vwap,
        bar_start_ts, bar_end_ts,
        (bar_id * {int(frame_value)} + 1) AS bar_start_vol,
        ((bar_id + 1) * {int(frame_value)}) AS bar_end_vol
    FROM bars_temp
    )
    {cls._final_projection(
        frame_type="volume",
        frame_value=frame_value,
        bar_start_expr="bar_start_vol",
        bar_end_expr="bar_end_vol",
    )}
    """.strip()
        return sql

    @classmethod
    def build_dollar_bars_sql(
        cls,
        *,
        start_ts: str,
        end_ts: str,
        frame_value: float,
    ) -> str:
        base = cls._base_ticks_cte(start_ts, end_ts)

        sql = f"""
    WITH
    {base},
    t AS (
    SELECT
        *,
        sum(price * size) OVER (ORDER BY ts) AS cum_dollars
    FROM base2
    ),
    b AS (
    SELECT
        *,
        floor((cum_dollars - 1e-9) / {int(frame_value)})::BIGINT AS bar_id
    FROM t
    ),
    bars_temp AS (
    {cls._ohlcv_select(group_cols="d, bar_id", order_col="ts")}
    FROM b
    GROUP BY d, bar_id
    ),
    bars AS (
    SELECT
        open, high, low, close, volume, vwap,
        bar_start_ts, bar_end_ts,
        (bar_id * {int(frame_value)}) AS bar_start_dollars,
        ((bar_id + 1) * {int(frame_value)}) AS bar_end_dollars
    FROM bars_temp
    )
    {cls._final_projection(
        frame_type="dollar",
        frame_value=frame_value,
        bar_start_expr="bar_start_dollars",
        bar_end_expr="bar_end_dollars",
    )}
    """.strip()
        return sql

    @classmethod
    def build_tick_bars_sql(
        cls,
        *,
        start_ts: str,
        end_ts: str,
        frame_value: float,
    ) -> str:
        base = cls._base_ticks_cte(start_ts, end_ts)

        sql = f"""
    WITH
    {base},
    t AS (
    SELECT
        *,
        row_number() OVER (ORDER BY ts) AS rn
    FROM base2
    ),
    b AS (
    SELECT
        *,
        floor((rn - 1) / {int(frame_value)})::BIGINT AS bar_id
    FROM t
    ),
    bars_temp AS (
    {cls._ohlcv_select(group_cols="d, bar_id", order_col="ts")}
    FROM b
    GROUP BY d, bar_id
    ),
    bars AS (
    SELECT
        open, high, low, close, volume, vwap,
        bar_start_ts, bar_end_ts,
        (bar_id * {int(frame_value)} + 1) AS bar_start_tick,
        ((bar_id + 1) * {int(frame_value)}) AS bar_end_tick
    FROM bars_temp
    )
    {cls._final_projection(
        frame_type="tick",
        frame_value=frame_value,
        bar_start_expr="bar_start_tick",
        bar_end_expr="bar_end_tick",
    )}
    """.strip()
        return sql


class QueryClient(Protocol):
    def execute_arrow(self, sql: str):
        """Run a read query and return a PyArrow table."""
        ...


@dataclass(frozen=True)
class SnowflakeConfig:
    account: str
    user: str
    pat: str
    warehouse: str
    database: str
    schema: str
    role: str | None = None


class TickClientProviderName(Enum):
    DUCKDB = "duckdb"
    SNOWFLAKE = "snowflake"


@dataclass(frozen=True)
class ProviderCheckResult:
    available: bool
    reason: str
    client: QueryClient | None = None


@dataclass(frozen=True)
class BootstrapResult:
    attempted: bool
    success: bool
    reason: str


def _has_glob_tokens(value: str) -> bool:
    return any(ch in value for ch in ("*", "?", "[", "]"))


def _parquet_scan_target(parquet_path_or_glob: str) -> str:
    if _has_glob_tokens(parquet_path_or_glob) or parquet_path_or_glob.endswith(
        ".parquet"
    ):
        return parquet_path_or_glob
    return f"{parquet_path_or_glob.rstrip('/')}/**/*.parquet"


def _matching_parquet_files(parquet_path_or_glob: str) -> list[str]:
    target = _parquet_scan_target(parquet_path_or_glob)
    return sorted(glob.glob(target, recursive=True))


class TickClientBase(object):
    def get_bars(self, bar_query: BarQuery) -> pl.DataFrame:
        """Execute SQL and return results as Polars."""

        table = self.execute_arrow(bar_query.get_sql())
        if table is None:
            return pl.DataFrame()
        return pl.from_arrow(table)


class DuckDBQueryClient(TickClientBase):
    def __init__(self, *, parquet_glob: str, database: str = ":memory:") -> None:
        self._database = database
        self._parquet_glob = parquet_glob

    def execute_arrow(self, sql: str):
        con = duckdb.connect(database=self._database)
        try:
            escaped = self._parquet_glob.replace("'", "''")
            con.execute(
                f"CREATE OR REPLACE VIEW ticks AS "
                f"SELECT * FROM read_parquet('{escaped}', hive_partitioning=1);"
            )
            return con.execute(sql).arrow()
        finally:
            con.close()


class SnowflakeHttpQueryClient(TickClientBase):
    def __init__(
        self,
        *,
        base_url: str,
        token: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._timeout_seconds = timeout_seconds
        self._ssl_context = ssl.create_default_context(cafile=certifi.where())

    @classmethod
    def from_env(cls) -> SnowflakeHttpQueryClient:
        base_url = os.environ.get(
            "SNOWFLAKE_QUERY_API_BASE_URL",
            "https://y02u8yy3ol.execute-api.us-east-1.amazonaws.com/",
        ).strip()
        if not base_url:
            raise ValueError("SNOWFLAKE_QUERY_API_BASE_URL is not set")

        token = os.environ.get("SNOWFLAKE_QUERY_API_TOKEN")
        timeout_raw = os.environ.get("SNOWFLAKE_QUERY_API_TIMEOUT_SECONDS", "10")
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise ValueError(
                "SNOWFLAKE_QUERY_API_TIMEOUT_SECONDS must be a number"
            ) from exc

        return cls(base_url=base_url, token=token, timeout_seconds=timeout)

    def _get_json(self, query_params: dict[str, str]) -> dict:
        query = urlencode(query_params)
        endpoint = f"{self._base_url}?{query}"
        headers = {}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        request = Request(
            endpoint,
            headers=headers,
            method="GET",
        )

        try:
            with urlopen(
                request,
                timeout=self._timeout_seconds,
                context=self._ssl_context,
            ) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Snowflake query API returned HTTP {exc.code}: {details}"
            ) from exc
        except URLError as exc:
            raise RuntimeError(f"Snowflake query API request failed: {exc}") from exc

        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Snowflake query API returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("Snowflake query API response must be a JSON object")
        return parsed

    @staticmethod
    def _normalize_row_keys(rows: list[dict]) -> list[dict]:
        normalized: list[dict] = []
        for row in rows:
            if not isinstance(row, dict):
                raise RuntimeError("Snowflake query API rows must be objects")
            normalized.append(
                {(k.lower() if isinstance(k, str) else k): v for k, v in row.items()}
            )
        return normalized

    def _rows_from_response(self, response: dict) -> list[dict]:
        payload: dict | None = response
        if "statusCode" in response and "body" in response:
            body = response["body"]
            if isinstance(body, str):
                payload = json.loads(body)
            elif isinstance(body, dict):
                payload = body
            else:
                raise RuntimeError(
                    "Snowflake query API wrapper has unsupported `body` type"
                )

        if not isinstance(payload, dict):
            raise RuntimeError("Snowflake query API response payload must be an object")

        rows = payload.get("rows")
        if rows is None:
            rows = payload.get("data")

        # Support the exact schema {"rows": [], "n": 0}
        if rows is None and payload.get("n") == 0:
            rows = []

        if rows is None:
            raise RuntimeError("Snowflake query API response missing `rows` field")
        if not isinstance(rows, list):
            raise RuntimeError("Snowflake query API `rows` must be a list")
        return self._normalize_row_keys(rows)

    def get_bars(self, bar_query: BarQuery) -> pl.DataFrame:
        params = {
            "start_ts": str(bar_query.start_ts),
            "end_ts": str(bar_query.end_ts),
            "frame_type": bar_query.frame_type,
            "frame_value": str(bar_query.frame_value),
        }
        response = self._get_json(params)
        rows = self._rows_from_response(response)
        if not rows:
            return pl.DataFrame()
        return pl.from_arrow(pa.Table.from_pylist(rows))

    def execute_arrow(self, sql: str):
        raise NotImplementedError(
            "SnowflakeHttpQueryClient.execute_arrow is not supported for the Lambda bars API. "
            "Use get_bars(BarQuery) instead."
        )


class TickClientProvider(ABC):
    name: TickClientProviderName

    @abstractmethod
    def check_availability(self) -> ProviderCheckResult: ...

    def bootstrap(self) -> BootstrapResult:
        return BootstrapResult(
            attempted=False,
            success=False,
            reason=f"{self.name.value} provider has no bootstrap step",
        )


class DuckDBProvider(TickClientProvider):
    name = TickClientProviderName.DUCKDB

    def __init__(
        self,
        *,
        parquet_path_or_glob: str | None = None,
        source_csv_path: str | None = None,
        parquet_root: str | None = None,
    ) -> None:
        self._parquet_path_or_glob = parquet_path_or_glob or os.environ.get(
            "TICK_PARQUET_GLOB"
        )
        self._source_csv_path = source_csv_path or os.environ.get(
            "TICK_SOURCE_CSV", "WDC_tickbidask.txt"
        )
        self._parquet_root = parquet_root or os.environ.get(
            "TICK_PARQUET_ROOT", "data/parquet_cache"
        )

    def check_availability(self) -> ProviderCheckResult:
        candidates: list[str] = []
        if self._parquet_path_or_glob:
            candidates.append(self._parquet_path_or_glob)
        candidates.extend(
            [
                "data/parquet_cache/**/*.parquet",
                "data/*.parquet",
                "data/**/*.parquet",
                "*.parquet",
            ]
        )

        seen: set[str] = set()
        diagnostics: list[str] = []
        for candidate in candidates:
            target = _parquet_scan_target(candidate)
            if target in seen:
                continue
            seen.add(target)

            matches = _matching_parquet_files(target)
            if not matches:
                diagnostics.append(f"{candidate}: no parquet files")
                continue

            client = DuckDBQueryClient(parquet_glob=target)
            try:
                client.execute_arrow("SELECT 1 AS ok FROM ticks LIMIT 1")
            except Exception as exc:  # noqa: BLE001
                diagnostics.append(f"{candidate}: probe query failed ({exc})")
                continue

            self._parquet_path_or_glob = target
            return ProviderCheckResult(
                available=True,
                reason=f"found {len(matches)} parquet file(s) via {candidate}",
                client=client,
            )

        if not diagnostics:
            diagnostics.append("no parquet candidates evaluated")
        return ProviderCheckResult(
            available=False,
            reason="; ".join(diagnostics),
        )

    def bootstrap(self) -> BootstrapResult:
        from tick_server.etl_mini import ensure_parquet_dataset

        source_csv = Path(self._source_csv_path)
        parquet_root = Path(self._parquet_root)

        if not source_csv.exists():
            return BootstrapResult(
                attempted=True,
                success=False,
                reason=f"source CSV not found: {source_csv}. Download from https://api.kibot.com/?action=history&symbol=WDC&interval=tickbidask&bp=1&user=guest",
            )

        try:
            dataset_dir = ensure_parquet_dataset(
                csv_path=source_csv,
                parquet_root=parquet_root,
            )
        except Exception as exc:  # noqa: BLE001
            return BootstrapResult(
                attempted=True,
                success=False,
                reason=f"bootstrap failed while building parquet dataset: {exc}",
            )

        self._parquet_path_or_glob = str(Path(dataset_dir) / "**/*.parquet")
        return BootstrapResult(
            attempted=True,
            success=True,
            reason=f"built parquet dataset at {dataset_dir}",
        )


class SnowflakeHttpProvider(TickClientProvider):
    name = TickClientProviderName.SNOWFLAKE

    def check_availability(self) -> ProviderCheckResult:
        try:
            client = SnowflakeHttpQueryClient.from_env()
        except Exception as exc:  # noqa: BLE001
            return ProviderCheckResult(
                available=False,
                reason=f"snowflake API config unavailable: {exc}",
            )

        probe_start = os.environ.get(
            "SNOWFLAKE_API_HEALTH_START_TS", "2023-01-01T00:00:00Z"
        )
        probe_end = os.environ.get(
            "SNOWFLAKE_API_HEALTH_END_TS", "2023-01-01T01:00:00Z"
        )

        try:
            client.get_bars(
                BarQuery(
                    start_ts=probe_start,
                    end_ts=probe_end,
                    frame_type="time",
                    frame_value=3600.0,
                )
            )
        except Exception as exc:  # noqa: BLE001
            return ProviderCheckResult(
                available=False,
                reason=f"snowflake API probe failed: {exc}",
            )

        return ProviderCheckResult(
            available=True,
            reason="snowflake API probe succeeded",
            client=client,
        )


class TickClient:
    _provider_order = (
        TickClientProviderName.DUCKDB,
        TickClientProviderName.SNOWFLAKE,
    )

    @classmethod
    def _build_provider(cls, name: TickClientProviderName) -> TickClientProvider:
        if name == TickClientProviderName.DUCKDB:
            return DuckDBProvider()
        if name == TickClientProviderName.SNOWFLAKE:
            return SnowflakeHttpProvider()
        raise ValueError(f"Unsupported provider: {name}")

    @classmethod
    def create(cls, provider_name: TickClientProviderName | None = None) -> QueryClient:
        order = [provider_name] if provider_name else list(cls._provider_order)
        providers = [cls._build_provider(name) for name in order]
        diagnostics: list[str] = []

        for provider in providers:
            status = provider.check_availability()
            if status.available and status.client is not None:
                return status.client
            diagnostics.append(
                f"{provider.name.value}: unavailable before bootstrap ({status.reason})"
            )

        for provider in providers:
            bootstrap = provider.bootstrap()
            if not bootstrap.attempted:
                diagnostics.append(
                    f"{provider.name.value}: bootstrap skipped ({bootstrap.reason})"
                )
                continue

            if not bootstrap.success:
                diagnostics.append(
                    f"{provider.name.value}: bootstrap failed ({bootstrap.reason})"
                )
                continue

            diagnostics.append(
                f"{provider.name.value}: bootstrap succeeded ({bootstrap.reason})"
            )

            status = provider.check_availability()
            if status.available and status.client is not None:
                return status.client
            diagnostics.append(
                f"{provider.name.value}: still unavailable after bootstrap ({status.reason})"
            )

        detail = "\n".join(f"- {line}" for line in diagnostics)
        raise RuntimeError(
            "Unable to initialize TickClient. All providers failed.\n" f"{detail}"
        )


__all__ = [
    "BootstrapResult",
    "DuckDBProvider",
    "DuckDBQueryClient",
    "ProviderCheckResult",
    "QueryClient",
    "SnowflakeConfig",
    "SnowflakeHttpProvider",
    "SnowflakeHttpQueryClient",
    "TickClient",
    "TickClientProvider",
    "TickClientProviderName",
]
