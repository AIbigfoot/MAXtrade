"""akshare 数据适配与本地缓存。

合规设计：仅使用 akshare 公开免费接口，串行下载、请求间隔限流、有限重试；
东财限流错误（Push2RateLimitError）不做重试，直接提示稍后使用，优先读缓存。

缓存：%LOCALAPPDATA%/GridOptimizer/cache/ 下的 parquet + json 元数据。
缓存键 = 标的+频率+复权+请求区间+akshare版本+schema版本。
分钟线接口返回全量近期数据，本地按请求区间过滤；缓存覆盖不足时自动重新下载。
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .models import AssetType, BarData, Frequency

SCHEMA_VERSION = "2"  # v2: 修复pandas3.x时间戳单位（旧缓存自动失效）
MIN_REQUEST_GAP = 1.0  # 两次在线请求最小间隔（秒），串行低频率
_last_request_ts = 0.0

_FREQ_PERIOD = {
    Frequency.MIN_1: "1", Frequency.MIN_5: "5", Frequency.MIN_15: "15",
    Frequency.MIN_30: "30", Frequency.MIN_60: "60",
}


class DataFeedError(Exception):
    pass


def app_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    root = Path(base) / "GridOptimizer"
    root.mkdir(parents=True, exist_ok=True)
    return root


def cache_dir() -> Path:
    d = app_data_dir() / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _akshare():
    import akshare as ak  # 延迟导入，引擎与测试不依赖
    return ak


def _throttle():
    global _last_request_ts
    gap = time.time() - _last_request_ts
    if gap < MIN_REQUEST_GAP:
        time.sleep(MIN_REQUEST_GAP - gap)
    _last_request_ts = time.time()


def _is_rate_limit(exc: Exception) -> bool:
    return "限流" in str(exc) or type(exc).__name__ == "Push2RateLimitError"


def _download(fn, desc: str, retries: int = 2) -> pd.DataFrame:
    """串行下载 + 有限重试；限流不重试。"""
    last_exc = None
    for attempt in range(retries + 1):
        try:
            _throttle()
            return fn()
        except Exception as exc:  # noqa: BLE001 - 统一包装为DataFeedError
            last_exc = exc
            if _is_rate_limit(exc):
                raise DataFeedError(
                    f"{desc}失败：东方财富接口临时限流，请约5分钟后再试"
                    "（等待期间请勿重复请求，可先用缓存数据）") from exc
            if attempt < retries:
                time.sleep(2.0)
    raise DataFeedError(f"{desc}失败：{last_exc}") from last_exc


def fetch_symbol_name(symbol: str, asset_type: AssetType) -> str:
    """获取标的名称（用于T+0判定）。失败返回空串，由上层保守处理。"""
    ak = _akshare()
    try:
        if asset_type == AssetType.ETF:
            df = _download(lambda: ak.fund_etf_spot_em(), "ETF列表获取")
            row = df[df["代码"] == symbol]
            return str(row.iloc[0]["名称"]) if len(row) else ""
        info = _download(lambda: ak.stock_individual_info_em(symbol=symbol), "个股信息获取")
        row = info[info["item"] == "股票简称"]
        return str(row.iloc[0]["value"]) if len(row) else ""
    except DataFeedError:
        return ""


def _cache_key(symbol: str, freq: Frequency, adjust: str, start: str, end: str) -> str:
    ak = _akshare()
    return f"{symbol}_{freq.value}_{adjust}_{start}_{end}_ak{ak.__version__}_s{SCHEMA_VERSION}"


def _read_cache(key: str) -> BarData | None:
    pq = cache_dir() / f"{key}.parquet"
    meta = cache_dir() / f"{key}.json"
    if not pq.exists() or not meta.exists():
        return None
    try:
        df = pd.read_parquet(pq)
        metadata = json.loads(meta.read_text(encoding="utf-8"))
        return _df_to_bars(df, metadata)
    except Exception:
        return None  # 缓存损坏则重新下载


def _write_cache(key: str, df: pd.DataFrame, metadata: dict):
    try:
        df.to_parquet(cache_dir() / f"{key}.parquet", index=False)
        (cache_dir() / f"{key}.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass  # 缓存写失败不影响主流程


def _normalize(raw: pd.DataFrame, is_minute: bool, source: str = "eastmoney") -> pd.DataFrame:
    """中文字段（东财）或英文字段（新浪）→ 标准字段，并做数据校验。"""
    if source == "sina":
        time_col = "day" if "day" in raw.columns else "date"
    else:
        time_col = "时间" if is_minute else "日期"
    df = raw.rename(columns={
        time_col: "dt", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
    })[["dt", "open", "high", "low", "close", "volume"]].copy()
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.drop_duplicates(subset="dt").sort_values("dt").reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    # OHLC 一致性：丢弃异常行而不是填充制造假K线
    valid = (df["high"] >= df[["open", "close", "low"]].max(axis=1)) & \
            (df["low"] <= df[["open", "close", "high"]].min(axis=1))
    df = df[valid].reset_index(drop=True)
    if df.empty:
        raise DataFeedError("接口返回数据为空或全部无效")
    # pandas 3.x 的 astype(int64) 可能为微秒，用 total_seconds 保证跨版本一致的 Unix 秒
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    localized = df["dt"].dt.tz_localize("Asia/Shanghai")
    df["timestamp"] = (localized - epoch).dt.total_seconds().astype("int64")
    df["day_id"] = df["dt"].dt.strftime("%Y%m%d").astype(np.int32)
    return df


def _df_to_bars(df: pd.DataFrame, metadata: dict) -> BarData:
    return BarData(
        symbol=metadata["symbol"], frequency=Frequency(metadata["frequency"]),
        adjust=metadata["adjust"],
        timestamps=df["timestamp"].to_numpy(np.int64),
        day_ids=df["day_id"].to_numpy(np.int32),
        open=df["open"].to_numpy(np.float64), high=df["high"].to_numpy(np.float64),
        low=df["low"].to_numpy(np.float64), close=df["close"].to_numpy(np.float64),
        volume=df["volume"].to_numpy(np.float64) if "volume" in df else None,
        source_metadata=metadata,
    )


def get_bars(
    symbol: str,
    asset_type: AssetType,
    frequency: Frequency,
    start: str | None = None,
    end: str | None = None,
    adjust: str = "qfq",
    refresh: bool = False,
    use_cache: bool = True,
) -> BarData:
    """获取标准化K线。start/end 格式 YYYY-MM-DD，日线必填（默认近一年），分钟线为本地过滤。

    返回的 BarData.source_metadata 含 actual_start/actual_end/rows/coverage_ok，
    分钟线实际覆盖不足请求区间时 coverage_ok=False，由UI提示，不隐式补造数据。
    """
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")
    if start is None:
        start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    key = _cache_key(symbol, frequency, adjust, start, end)
    if use_cache and not refresh:
        cached = _read_cache(key)
        if cached is not None:
            return cached

    ak = _akshare()
    is_minute = frequency != Frequency.DAILY
    source = "eastmoney"
    actual_adjust = adjust
    if not is_minute:
        s, e = start.replace("-", ""), end.replace("-", "")

        def _em_daily():
            if asset_type == AssetType.ETF:
                return ak.fund_etf_hist_em(symbol=symbol, period="daily",
                                           start_date=s, end_date=e, adjust=adjust)
            return ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                      start_date=s, end_date=e, adjust=adjust)

        try:
            raw = _download(_em_daily, f"{symbol}日线下载(东财)")
        except DataFeedError as em_err:
            # 东财限流时回退新浪公开日线接口
            prefix = "sh" if symbol.startswith(("5", "6")) else "sz"

            def _sina_daily():
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return ak.stock_zh_a_daily(symbol=f"{prefix}{symbol}",
                                               start_date=s, end_date=e, adjust=adjust)
            try:
                raw = _download(_sina_daily, f"{symbol}日线下载(新浪备用)")
                source = "sina"
                if asset_type == AssetType.ETF:
                    actual_adjust = "none"  # 新浪ETF日线不支持前复权
            except DataFeedError:
                raise em_err
    else:
        period = _FREQ_PERIOD[frequency]

        def _em_minute():
            if asset_type == AssetType.ETF:
                return ak.fund_etf_hist_min_em(symbol=symbol, period=period, adjust=adjust)
            return ak.stock_zh_a_hist_min_em(symbol=symbol, period=period, adjust=adjust)

        try:
            raw = _download(_em_minute, f"{symbol}{period}分钟线下载(东财)")
        except DataFeedError as em_err:
            # 东财不可用（限流等）时回退新浪公开分钟接口，均为合规公开数据
            prefix = "sh" if symbol.startswith(("5", "6")) else "sz"

            def _sina_minute():
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # 新浪ETF无复权数据的警告由元数据统一标注
                    return ak.stock_zh_a_minute(symbol=f"{prefix}{symbol}",
                                                period=period, adjust=adjust)
            try:
                raw = _download(_sina_minute, f"{symbol}{period}分钟线下载(新浪备用)")
                source = "sina"
                if asset_type == AssetType.ETF:
                    actual_adjust = "none"  # 新浪ETF分钟线不支持前复权
            except DataFeedError:
                raise em_err  # 备用源也失败时报告原始东财错误

    df = _normalize(raw, is_minute, source)
    if is_minute:
        start_ts = pd.Timestamp(start).tz_localize("Asia/Shanghai").timestamp()
        end_ts = (pd.Timestamp(end) + timedelta(days=1)).tz_localize("Asia/Shanghai").timestamp()
        df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] < end_ts)].reset_index(drop=True)
        if df.empty:
            raise DataFeedError(
                f"分钟线在请求区间 {start}~{end} 内无数据。"
                "分钟线仅覆盖近期（1分钟约5个交易日，5分钟约数月），请缩短窗口或改用日线")

    actual_start = str(df["dt"].iloc[0])
    actual_end = str(df["dt"].iloc[-1])
    metadata = {
        "symbol": symbol, "frequency": frequency.value, "adjust": actual_adjust,
        "asset_type": asset_type.value, "source": source,
        "requested_start": start, "requested_end": end,
        "actual_start": actual_start, "actual_end": actual_end,
        "rows": int(len(df)),
        "coverage_ok": bool(df["dt"].iloc[0].date() <= pd.Timestamp(start).date()
                            or is_minute is False),
        "download_time": datetime.now().isoformat(timespec="seconds"),
        "akshare_version": ak.__version__, "schema_version": SCHEMA_VERSION,
    }
    # 日线请求起点早于市场数据起点属正常（如上市不足），分钟线覆盖不足必须提示
    if is_minute:
        metadata["coverage_ok"] = bool(
            df["dt"].iloc[0].date() <= pd.Timestamp(start).date() + timedelta(days=5))
    bars = _df_to_bars(df, metadata)
    metadata["data_hash"] = bars.data_hash
    if use_cache:
        _write_cache(key, df, metadata)
    return bars
