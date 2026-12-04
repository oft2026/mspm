"""Inclusive daily OHLCV adapters with isolated, versioned provider caches."""

import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
import pandas as pd


class MarketDataError(RuntimeError):
    """A sanitized data-provider failure; never contains credentials."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OHLCVDownloader:
    """Load daily bars, inclusive at both boundaries.

    Massive adjusted bars are SPLIT ONLY, with no dividend reinvestment.
    Its compatibility column 'Adj Close' aliases the split-adjusted Close.
    Yahoo uses its own split/dividend adjusted OHLC. Metadata distinguishes
    the price bases; callers must not silently mix them in one experiment.
    """

    def __init__(self, cache_dir="data/raw", provider="yfinance",
                 api_key_env="MASSIVE_API_KEY", timeout=30, before_request=None):
        if provider not in {"massive", "yfinance", "local"}:
            raise ValueError("Unknown market data provider")
        self.provider = provider
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.before_request = before_request
        self.cache_dir = Path(cache_dir) / provider / "daily_v2"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._opener = build_opener(_NoRedirect())

    @property
    def price_basis(self):
        if self.provider == "local":
            return "local_adjusted_bars"
        return ("split_adjusted_price_return" if self.provider == "massive"
                else "yahoo_split_dividend_adjusted")

    def download(self, ticker, start, end, force=False):
        start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
        if start_date > end_date:
            raise ValueError("Download start follows end")
        start, end = start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
        safe_ticker = quote(ticker, safe="")
        cache_file = self.cache_dir / f"{safe_ticker}_{start}_{end}.parquet"
        used_superset = False
        if cache_file.exists() and not force:
            frame = pd.read_parquet(cache_file)
        elif not force and (superset := self._find_superset_cache(safe_ticker, start, end)) is not None:
            frame = pd.read_parquet(superset)
            used_superset = True
        elif self.provider == "local":
            raise MarketDataError(
                f"No local parquet file for {ticker} covering {start}..{end} in {self.cache_dir}. "
                f"Expected <TICKER>_<START>_<END>.parquet indexed by Date with columns "
                f"['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'] "
                f"(plus optional ['Sentiment', 'NewsBuzz'])."
            )
        elif self.provider == "massive":
            frame = self._download_massive(ticker, start, end)
        else:
            frame = self._download_yahoo(ticker, start, end)
        frame = self._validate_frame(frame, ticker, start, end)
        frame.attrs.update(provider=self.provider, price_basis=self.price_basis,
                           requested_start=start, requested_end=end)
        if not used_superset and (force or not cache_file.exists()):
            temporary = cache_file.with_suffix(".tmp.parquet")
            frame.to_parquet(temporary)
            temporary.replace(cache_file)
        return frame

    def _find_superset_cache(self, safe_ticker: str, start: str, end: str) -> Path | None:
        prefix = f"{safe_ticker}_"
        for candidate in sorted(self.cache_dir.glob(f"{safe_ticker}_*.parquet")):
            stem = candidate.stem
            if not stem.startswith(prefix):
                continue
            parts = stem[len(prefix) :].split("_")
            if len(parts) == 2 and parts[0] <= start and parts[1] >= end:
                return candidate
        return None

    def _download_yahoo(self, ticker, start, end):
        import yfinance as yf
        # yfinance's end is exclusive; the public adapter contract is inclusive.
        exclusive_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        frame = yf.download(ticker, start=start, end=exclusive_end,
                            auto_adjust=True, progress=False)
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        if not frame.empty:
            frame["Adj Close"] = frame["Close"]
        return frame

    @staticmethod
    def _safe_page_url(url):
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.netloc != "api.massive.com"
                or not parsed.path.startswith("/v2/aggs/ticker/")):
            raise MarketDataError("Massive returned an unexpected pagination URL")
        # Auth travels only in a header, including on paginated requests.
        query = [(k, v) for k, v in parse_qsl(parsed.query) if k.lower() != "apikey"]
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query), ""))

    def _request_json(self, url, key):
        request = Request(self._safe_page_url(url), headers={
            "Authorization": "Bearer " + key,
            "User-Agent": "mspm-research/0.1", "Accept": "application/json",
        })
        for attempt in range(3):
            if self.before_request is not None:
                self.before_request(request.full_url)
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    payload = json.load(response)
                if not isinstance(payload, dict):
                    raise MarketDataError("Massive returned malformed JSON")
                if payload.get("status") not in {"OK", "DELAYED"}:
                    raise MarketDataError("Massive rejected the data request; check key and historical entitlements")
                return payload
            except HTTPError as error:
                code = error.code
                retry_after = error.headers.get("Retry-After", "60") if error.headers else "60"
                error.close()
                if code in {429, 500, 502, 503, 504} and attempt < 2:
                    try:
                        wait = min(60, max(1, float(retry_after))) if code == 429 else 2 ** (attempt + 1)
                    except ValueError:
                        wait = 60
                    time.sleep(wait)
                    continue
                detail = ("check API key and historical-data entitlement" if code in {401, 403}
                          else "rate limit exceeded" if code == 429 else "provider request failed")
                raise MarketDataError(f"Massive HTTP {code}: {detail}") from None
            except (URLError, TimeoutError, OSError):
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise MarketDataError("Massive network request failed") from None
            except (ValueError, TypeError):
                raise MarketDataError("Massive returned malformed JSON") from None

    def _download_massive(self, ticker, start, end):
        # Massive keeps point-in-time symbols rather than stitching renames.
        # Preserve the project's logical META asset across its documented rename.
        if ticker == "META" and start <= "2022-06-08":
            frames = [self._download_massive_symbol("FB", start, min(end, "2022-06-08"))]
            symbols = ["FB"]
            if end >= "2022-06-09":
                frames.append(self._download_massive_symbol("META", "2022-06-09", end))
                symbols.append("META")
            frame = pd.concat(frames).sort_index()
            frame.attrs["provider_symbols"] = symbols
            return frame
        frame = self._download_massive_symbol(ticker, start, end)
        frame.attrs["provider_symbols"] = [ticker]
        return frame

    def _download_massive_symbol(self, ticker, start, end):
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise MarketDataError(f"Set {self.api_key_env} to access Massive")
        url = (f"https://api.massive.com/v2/aggs/ticker/{quote(ticker, safe='')}/range/1/day/"
               f"{start}/{end}?adjusted=true&sort=asc&limit=50000")
        rows, seen_pages = [], set()
        while url:
            url = self._safe_page_url(url)
            if url in seen_pages:
                raise MarketDataError("Massive returned a pagination loop")
            seen_pages.add(url)
            payload = self._request_json(url, key)
            if payload.get("adjusted") is not True:
                raise MarketDataError("Massive did not confirm split-adjusted bars")
            results = payload.get("results", [])
            if not isinstance(results, list):
                raise MarketDataError("Massive returned malformed daily bars")
            rows.extend(results)
            url = payload.get("next_url")
        if not rows:
            raise MarketDataError(f"No Massive bars for {ticker} in {start}..{end}; check history coverage")
        try:
            raw = pd.DataFrame(rows).drop_duplicates(subset="t").sort_values("t")
            dates = (pd.to_datetime(raw["t"], unit="ms", utc=True)
                     .dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize())
            frame = raw.rename(columns={"o": "Open", "h": "High", "l": "Low",
                                        "c": "Close", "v": "Volume"})
            frame.index = pd.DatetimeIndex(dates, name="Date")
            frame["Adj Close"] = frame["Close"]
            return frame[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
        except (KeyError, TypeError, ValueError):
            raise MarketDataError("Massive returned malformed daily bars") from None

    @staticmethod
    def _validate_frame(frame, ticker, start, end):
        columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        if frame.empty or not set(columns).issubset(frame.columns):
            raise MarketDataError(f"No valid OHLCV data for {ticker}")
        has_sentiment = {"Sentiment", "NewsBuzz"}.issubset(frame.columns)
        keep_columns = columns + (["Sentiment", "NewsBuzz"] if has_sentiment else [])
        frame = frame[keep_columns].copy()
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise MarketDataError("Market data needs a trading-date index")
        if frame.index.tz is not None:
            frame.index = frame.index.tz_convert("America/New_York").tz_localize(None)
        frame.index = frame.index.normalize()
        frame = frame.sort_index().loc[start:end]
        if frame.empty or not frame.index.is_unique or frame.index.hasnans:
            raise MarketDataError(f"Invalid or empty trading calendar for {ticker}")
        values = frame.to_numpy(dtype=np.float64)
        if (
            not np.isfinite(values).all()
            or (values[:, :5] <= 0).any()
            or (values[:, 5] < 0).any()
            or (has_sentiment and (values[:, 7] < 0).any())
        ):
            raise MarketDataError(f"Non-finite or invalid OHLCV for {ticker}")
        return frame

    def download_all(self, tickers, start, end, force=False):
        return {ticker: self.download(ticker, start, end, force) for ticker in tickers}
