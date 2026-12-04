import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import pandas as pd

from mspm.data.downloader import MarketDataError, OHLCVDownloader


def bar(day, close):
    return {"t": int(pd.Timestamp(day, tz="America/New_York").timestamp() * 1000),
            "o": close, "h": close + 1, "l": close - 1, "c": close, "v": 100}


class DownloaderTests(unittest.TestCase):
    def test_massive_pagination_local_dates_and_adjustment_label(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"TEST_MASSIVE_KEY": "test-token"}):
            loader = OHLCVDownloader(directory, provider="massive", api_key_env="TEST_MASSIVE_KEY")
            payloads = [
                {"status": "OK", "adjusted": True, "results": [bar("2020-01-02", 100)],
                 "next_url": "https://api.massive.com/v2/aggs/ticker/A/range/1/day/2020-01-02/2020-01-03?cursor=2&apiKey=test-token"},
                {"status": "OK", "adjusted": True, "results": [bar("2020-01-03", 101)]},
            ]
            bodies = [io.BytesIO(json.dumps(p).encode()) for p in payloads]
            with patch.object(loader._opener, "open", side_effect=bodies) as request:
                frame = loader.download("A", "2020-01-02", "2020-01-03")
                self.assertEqual(request.call_count, 2)
                for call in request.call_args_list:
                    req = call.args[0]
                    self.assertNotIn("test-token", req.full_url)
                    self.assertEqual(req.get_header("Authorization"), "Bearer test-token")
            self.assertEqual(frame.index.strftime("%Y-%m-%d").tolist(), ["2020-01-02", "2020-01-03"])
            self.assertEqual(frame["Adj Close"].tolist(), [100, 101])
            self.assertEqual(frame.attrs["price_basis"], "split_adjusted_price_return")
            with patch.object(loader, "_download_massive", side_effect=AssertionError("cache missed")):
                self.assertEqual(len(loader.download("A", "2020-01-02", "2020-01-03")), 2)
            self.assertTrue((Path(directory) / "massive" / "daily_v2").exists())

    def test_cross_host_pages_and_redirects_are_not_followed(self):
        for url in ("https://other.example/v2/aggs/ticker/A", "http://api.massive.com/v2/aggs/ticker/A",
                    "https://api.massive.com@other.example/v2/aggs/ticker/A"):
            with self.assertRaises(MarketDataError):
                OHLCVDownloader._safe_page_url(url)

    def test_auth_errors_are_sanitized_without_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            loader = OHLCVDownloader(directory, provider="massive")
            error = HTTPError("https://api.massive.com", 403, "hidden-token", {}, io.BytesIO(b"hidden-token"))
            with patch.object(loader._opener, "open", side_effect=error):
                with self.assertRaises(MarketDataError) as caught:
                    loader._request_json("https://api.massive.com/v2/aggs/ticker/A", "hidden-token")
            self.assertNotIn("hidden-token", str(caught.exception))
            self.assertIn("403", str(caught.exception))

    def test_missing_key_and_unadjusted_bars_fail(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            loader = OHLCVDownloader(directory, provider="massive")
            with self.assertRaisesRegex(MarketDataError, "MASSIVE_API_KEY"):
                loader.download("A", "2020-01-02", "2020-01-03")
            with patch.dict(os.environ, {"MASSIVE_API_KEY": "test-token"}):
                with patch.object(loader, "_request_json", return_value={"adjusted": False, "results": [bar("2020-01-02", 100)]}):
                    with self.assertRaisesRegex(MarketDataError, "split-adjusted"):
                        loader.download("A", "2020-01-02", "2020-01-03")

    def test_yahoo_inclusive_end_is_translated(self):
        frame = pd.DataFrame({"Open": [100], "High": [101], "Low": [99],
                              "Close": [100], "Volume": [1000]}, index=pd.to_datetime(["2020-12-31"]))
        with tempfile.TemporaryDirectory() as directory:
            loader = OHLCVDownloader(directory, provider="yfinance")
            with patch("yfinance.download", return_value=frame) as request:
                result = loader.download("A", "2020-12-31", "2020-12-31")
            self.assertEqual(request.call_args.kwargs["end"], "2021-01-01")
            self.assertTrue(request.call_args.kwargs["auto_adjust"])
            self.assertEqual(len(result), 1)

    def test_empty_response_does_not_create_cache(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"MASSIVE_API_KEY": "test-token"}):
            loader = OHLCVDownloader(directory, provider="massive")
            with patch.object(loader, "_request_json", return_value={"adjusted": True, "results": []}):
                with self.assertRaises(MarketDataError):
                    loader.download("A", "2009-01-01", "2009-01-05")
            self.assertEqual(list(Path(directory).rglob("*.parquet")), [])

    def test_malformed_json_is_a_sanitized_provider_error(self):
        with tempfile.TemporaryDirectory() as directory:
            loader = OHLCVDownloader(directory, provider="massive")
            with patch.object(loader._opener, "open", return_value=io.BytesIO(b"[]")):
                with self.assertRaisesRegex(MarketDataError, "malformed JSON"):
                    loader._request_json("https://api.massive.com/v2/aggs/ticker/A", "test-token")

    def test_meta_uses_point_in_time_fb_then_meta(self):
        old = pd.DataFrame({"Close": [100]}, index=pd.to_datetime(["2022-06-08"]))
        new = pd.DataFrame({"Close": [101]}, index=pd.to_datetime(["2022-06-09"]))
        with tempfile.TemporaryDirectory() as directory:
            loader = OHLCVDownloader(directory, provider="massive")
            with patch.object(loader, "_download_massive_symbol", side_effect=[old, new]) as request:
                frame = loader._download_massive("META", "2022-06-08", "2022-06-09")
            self.assertEqual(request.call_args_list[0].args, ("FB", "2022-06-08", "2022-06-08"))
            self.assertEqual(request.call_args_list[1].args, ("META", "2022-06-09", "2022-06-09"))
            self.assertEqual(frame["Close"].tolist(), [100, 101])
            self.assertEqual(frame.attrs["provider_symbols"], ["FB", "META"])
            with patch.object(loader, "_download_massive_symbol", return_value=old) as request:
                loader._download_massive("META", "2016-01-01", "2020-12-31")
            request.assert_called_once_with("FB", "2016-01-01", "2020-12-31")

    def test_rate_limit_honors_retry_after(self):
        with tempfile.TemporaryDirectory() as directory:
            loader = OHLCVDownloader(directory,provider='massive')
            error = HTTPError('https://api.massive.com',429,'rate limited',{'Retry-After':'2'},io.BytesIO(b''))
            response = io.BytesIO(b'{"status":"OK"}')
            with patch.object(loader._opener,'open',side_effect=[error,response]), \
                 patch('mspm.data.downloader.time.sleep') as sleep:
                self.assertEqual(loader._request_json('https://api.massive.com/v2/aggs/ticker/A','test-token')['status'],'OK')
            sleep.assert_called_once_with(2.)

    def test_local_provider_preserves_optional_sentiment_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_sub = Path(directory) / "local" / "daily_v2"
            cache_sub.mkdir(parents=True)
            dates = pd.bdate_range("2020-01-02", periods=5)
            frame = pd.DataFrame(
                {
                    "Open": [100.0] * 5,
                    "High": [101.0] * 5,
                    "Low": [99.0] * 5,
                    "Close": [100.5] * 5,
                    "Adj Close": [100.5] * 5,
                    "Volume": [1000.0] * 5,
                    "Sentiment": [-1.5, 0.0, 2.5, -3.0, 1.0],
                    "NewsBuzz": [2.0, 0.0, 6.5, 9.0, 1.5],
                },
                index=dates,
            )
            frame.to_parquet(cache_sub / "AAPL_2020-01-01_2020-01-10.parquet")
            loader = OHLCVDownloader(directory, provider="local")
            loaded = loader.download("AAPL", "2020-01-02", "2020-01-08")
            self.assertIn("Sentiment", loaded.columns)
            self.assertIn("NewsBuzz", loaded.columns)
            self.assertEqual(loaded.attrs["price_basis"], "local_adjusted_bars")
