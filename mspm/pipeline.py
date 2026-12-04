"""End-to-end MSPM pipeline: EAM training, signal composition, SAM ensemble, and backtesting."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mspm.artifacts import ArtifactStore, canonical_json, file_digest
from mspm.data.dataset import PortfolioDataset, align_market_frames
from mspm.data.downloader import OHLCVDownloader
from mspm.data.features import build_sam_dataset
from mspm.eam.agent import EAMAgent
from mspm.sam.agent import SAMAgent, SAMEnsemble
from mspm.utils.config import MSPMConfig
from mspm.utils.device import resolve_device
from mspm.utils.io import write_json
from mspm.utils.metrics import compute_all_metrics
from mspm.utils.portfolio import buy_and_hold, constant_rebalanced_portfolio


def all_configured_tickers(config: MSPMConfig) -> list[str]:
    tickers = {config.eam.foundational_ticker}
    for p in config.portfolios.values():
        tickers.update(p.tickers)
    return sorted(tickers)


def load_market_frame(config: MSPMConfig, ticker: str, end_date: str | None = None) -> pd.DataFrame:
    loader = OHLCVDownloader(
        cache_dir=config.data.cache_dir,
        provider=config.data.provider,
        api_key_env=config.data.api_key_env,
    )
    target_end = end_date or config.data.backtest_end
    return loader.download(ticker, config.data.eam_train_start, target_end)


def register_market_snapshot(
    store: ArtifactStore,
    config: MSPMConfig,
    ticker: str,
    end_date: str | None = None,
    promote: bool = True,
) -> tuple[str, pd.DataFrame]:
    frame = load_market_frame(config, ticker, end_date=end_date)
    meta = {
        "provider": config.data.provider,
        "price_basis": frame.attrs.get("price_basis", config.data.provider),
        "ticker": ticker,
        "actual_start": str(frame.index[0].date()),
        "actual_end": str(frame.index[-1].date()),
        "rows": len(frame),
        "columns": list(frame.columns),
    }
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "market.npz"
        np.savez(
            npz,
            dates=frame.index.to_numpy(dtype="datetime64[D]"),
            values=frame.to_numpy(dtype=np.float64),
            columns=np.asarray(frame.columns, dtype=str),
        )
        mid = store.register("market", ticker, {"market.npz": npz}, meta)
    if promote or store.active("market", ticker, required=False) is None:
        store.promote(mid)
    return mid, frame


def read_registered_market(store: ArtifactStore, market_id: str) -> pd.DataFrame:
    item = store.get(market_id)
    with np.load(store.path(market_id, "market.npz"), allow_pickle=False) as raw:
        df = pd.DataFrame(raw["values"], index=pd.DatetimeIndex(raw["dates"]), columns=raw["columns"])
    df.attrs.update(item["metadata"])
    return df


def _fit_eam_worker(task: tuple) -> dict:
    (
        frame,
        ticker,
        seed,
        eam_kwargs,
        train_end,
        val_start,
        val_end,
        steps,
        ep_len,
        val_every,
        foundation_path,
        out_ckpt,
    ) = task
    torch.set_num_threads(1)
    agent = EAMAgent(**eam_kwargs, seed=seed)
    if foundation_path is not None:
        base_agent = EAMAgent.from_checkpoint(foundation_path)
        agent.load_foundation_from(base_agent)
    stats = agent.fit(
        frame,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        total_steps=steps,
        episode_length=ep_len,
        val_interval_steps=val_every,
    )
    agent.save(out_ckpt, metadata={"ticker": ticker, "seed": seed, "val_selected": stats["selected"]})
    return {"ticker": ticker, "seed": seed, "ckpt": str(out_ckpt), "stats": stats}


def _eam_kwargs_from_config(config: MSPMConfig, has_sentiment: bool = False, is_transfer: bool = False) -> dict:
    # When fine-tuning multimodal EAMs from a foundational checkpoint, a moderate initial
    # exploration rate preserves pre-trained price-volume representations while adapting sentiment gates.
    if is_transfer:
        eps_start = (
            config.eam.transfer_epsilon_start
            if config.eam.transfer_epsilon_start is not None
            else (0.70 if has_sentiment else config.eam.epsilon_start)
        )
        eps_decay = (
            config.eam.transfer_epsilon_decay_steps
            if config.eam.transfer_epsilon_decay_steps is not None
            else (14000 if has_sentiment else config.eam.epsilon_decay_steps)
        )
        warmup = (
            config.eam.transfer_warmup_steps
            if config.eam.transfer_warmup_steps is not None
            else (1200 if has_sentiment else config.eam.warmup_steps)
        )
    else:
        eps_start = config.eam.epsilon_start
        eps_decay = config.eam.epsilon_decay_steps
        warmup = config.eam.warmup_steps
    return {
        "in_channels": 10 if has_sentiment else 8,
        "window": config.eam.window,
        "width": config.eam.width,
        "num_blocks": config.eam.num_blocks,
        "learning_rate": config.eam.learning_rate,
        "gamma": config.eam.gamma,
        "epsilon_start": eps_start,
        "epsilon_end": config.eam.epsilon_end,
        "epsilon_decay_steps": eps_decay,
        "warmup_steps": warmup,
        "update_every": config.eam.update_every,
        "replay_buffer_size": config.eam.replay_buffer_size,
        "batch_size": config.eam.batch_size,
        "target_update_freq": config.eam.target_update_freq,
        "commission": config.eam.commission,
        "downside_penalty": config.eam.downside_penalty,
        "vol_lookback": config.data.vol_lookback,
        "trend_lookback": config.data.trend_lookback,
        "device": config.device,
    }


def train_eam(
    config: MSPMConfig,
    ticker: str,
    foundation_id: str | None = None,
    steps: int | None = None,
    seed: int | None = None,
    activate: bool = True,
    end_date: str | None = None,
    logical_name: str | None = None,
) -> str:
    resolve_device(config.device)
    store = ArtifactStore(config.artifact_dir)
    mid, frame = register_market_snapshot(store, config, ticker, end_date=end_date, promote=activate)
    has_sent = {"Sentiment", "NewsBuzz"}.issubset(frame.columns)
    run_seed = config.seed if seed is None else int(seed)
    is_base = ticker == config.eam.foundational_ticker and foundation_id is None
    total_steps = int(steps or (config.eam.total_steps if is_base else config.eam.transfer_steps))
    foundation_ckpt = store.path(foundation_id, "checkpoint.pt") if foundation_id else None

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "checkpoint.pt"
        res = _fit_eam_worker((
            frame,
            ticker,
            run_seed,
            _eam_kwargs_from_config(config, has_sent, is_transfer=not is_base),
            config.data.eam_train_end,
            config.data.eam_val_start,
            config.data.eam_val_end,
            total_steps,
            config.eam.episode_length,
            config.eam.val_interval_steps,
            foundation_ckpt,
            ckpt,
        ))
        sig_hash = file_digest(ckpt)
        parents = [(mid, "trained_on"), (mid, "validated_on")]
        if foundation_id:
            parents.append((foundation_id, "transfer_from"))
        slot_name = logical_name or ticker
        meta = {
            "ticker": ticker,
            "seed": run_seed,
            "knowledge_cutoff": config.data.eam_val_end,
            "inference_signature": sig_hash,
            "val_selected": res["stats"]["selected"],
            "gradient_updates": res["stats"]["gradient_updates"],
        }
        eam_id = store.register("eam", slot_name, {"checkpoint.pt": ckpt}, meta, parents)
    if activate:
        store.promote(eam_id)
    return eam_id


def train_eams(
    config: MSPMConfig,
    tickers: list[str] | None = None,
    seeds: list[int] | None = None,
    workers: int = 1,
    end_date: str | None = None,
) -> dict[tuple[str, int], str]:
    resolve_device(config.device)
    store = ArtifactStore(config.artifact_dir)
    target_tickers = sorted(set(tickers or all_configured_tickers(config)))
    base_ticker = config.eam.foundational_ticker
    if base_ticker not in target_tickers:
        target_tickers.insert(0, base_ticker)
    run_seeds = list(seeds or config.sam.ensemble_seeds or [config.seed])
    if config.seed not in run_seeds:
        run_seeds.insert(0, config.seed)

    markets = {t: register_market_snapshot(store, config, t, end_date=end_date) for t in target_tickers}
    results: dict[tuple[str, int], str] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # Wave 1: Foundational ticker across seeds
        wave1 = []
        for s in run_seeds:
            _, df_b = markets[base_ticker]
            has_sent = {"Sentiment", "NewsBuzz"}.issubset(df_b.columns)
            wave1.append((
                df_b,
                base_ticker,
                s,
                _eam_kwargs_from_config(config, has_sent),
                config.data.eam_train_end,
                config.data.eam_val_start,
                config.data.eam_val_end,
                config.eam.total_steps,
                config.eam.episode_length,
                config.eam.val_interval_steps,
                None,
                tmp_dir / f"{base_ticker}_s{s}.pt",
            ))
        if workers > 1 and len(wave1) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(wave1))) as ex:
                w1_out = list(ex.map(_fit_eam_worker, wave1))
        else:
            w1_out = [_fit_eam_worker(task) for task in wave1]

        for item in w1_out:
            t, s, ckpt = item["ticker"], item["seed"], Path(item["ckpt"])
            mid, _ = markets[t]
            lname = t if s == config.seed else f"{t}/seed_{s}"
            eid = store.register(
                "eam",
                lname,
                {"checkpoint.pt": ckpt},
                {
                    "ticker": t,
                    "seed": s,
                    "knowledge_cutoff": config.data.eam_val_end,
                    "inference_signature": file_digest(ckpt),
                    "val_selected": item["stats"]["selected"],
                    "gradient_updates": item["stats"]["gradient_updates"],
                },
                [(mid, "trained_on"), (mid, "validated_on")],
            )
            store.promote(eid)
            results[(t, s)] = eid

        # Wave 2: Transfer fine-tuning for remaining tickers
        others = [t for t in target_tickers if t != base_ticker]
        wave2 = []
        for s in run_seeds:
            base_ckpt = tmp_dir / f"{base_ticker}_s{s}.pt"
            for t in others:
                _, df_t = markets[t]
                has_sent = {"Sentiment", "NewsBuzz"}.issubset(df_t.columns)
                wave2.append((
                    df_t,
                    t,
                    s,
                    _eam_kwargs_from_config(config, has_sent, is_transfer=True),
                    config.data.eam_train_end,
                    config.data.eam_val_start,
                    config.data.eam_val_end,
                    config.eam.transfer_steps,
                    config.eam.episode_length,
                    config.eam.val_interval_steps,
                    base_ckpt,
                    tmp_dir / f"{t}_s{s}.pt",
                ))
        if wave2:
            if workers > 1 and len(wave2) > 1:
                with ProcessPoolExecutor(max_workers=min(workers, len(wave2))) as ex:
                    w2_out = list(ex.map(_fit_eam_worker, wave2))
            else:
                w2_out = [_fit_eam_worker(task) for task in wave2]

            for item in w2_out:
                t, s, ckpt = item["ticker"], item["seed"], Path(item["ckpt"])
                mid, _ = markets[t]
                lname = t if s == config.seed else f"{t}/seed_{s}"
                base_id = results[(base_ticker, s)]
                eid = store.register(
                    "eam",
                    lname,
                    {"checkpoint.pt": ckpt},
                    {
                        "ticker": t,
                        "seed": s,
                        "knowledge_cutoff": config.data.eam_val_end,
                        "inference_signature": file_digest(ckpt),
                        "val_selected": item["stats"]["selected"],
                        "gradient_updates": item["stats"]["gradient_updates"],
                    },
                    [(mid, "trained_on"), (mid, "validated_on"), (base_id, "transfer_from")],
                )
                store.promote(eid)
                results[(t, s)] = eid
    return results


def generate_signals(
    config: MSPMConfig,
    portfolios: list[str] | None = None,
    seeds: list[int] | None = None,
    end_date: str | None = None,
) -> dict[str, dict]:
    resolve_device(config.device)
    store = ArtifactStore(config.artifact_dir)
    target_ports = portfolios or list(config.portfolios.keys())
    run_seeds = list(seeds or config.sam.ensemble_seeds or [config.seed])
    if config.seed not in run_seeds:
        run_seeds.insert(0, config.seed)

    needed_tickers = sorted({t for p in target_ports for t in config.portfolios[p].tickers})
    markets = {t: register_market_snapshot(store, config, t, end_date=end_date) for t in needed_tickers}

    signal_tables: dict[tuple[str, int], tuple[str, pd.DataFrame]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for s in run_seeds:
            for t in needed_tickers:
                lname = t if s == config.seed else f"{t}/seed_{s}"
                eam_id = store.active("eam", lname, required=False) or store.active("eam", t)
                agent = EAMAgent.from_checkpoint(store.path(eam_id, "checkpoint.pt"), device=config.device)
                mid, frame = markets[t]
                sig_df = agent.generate_signals(frame)
                csv_path = tmp_dir / f"sig_{t}_s{s}.csv"
                sig_df.to_csv(csv_path)
                sig_id = store.register(
                    "signal",
                    lname,
                    {"signals.csv": csv_path},
                    {
                        "ticker": t,
                        "seed": s,
                        "eam_id": eam_id,
                        "market_id": mid,
                        "inference_signature": store.get(eam_id)["metadata"]["inference_signature"],
                        "rows": len(sig_df),
                    },
                    [(eam_id, "generated_with"), (mid, "constructed_from")],
                )
                store.promote(sig_id)
                signal_tables[(t, s)] = (sig_id, sig_df)

        published = {}
        for port_name in target_ports:
            tickers = config.portfolios[port_name].tickers
            win = config.portfolio_window(port_name)
            frames = {t: markets[t][1] for t in tickers}
            has_sent = any({"Sentiment", "NewsBuzz"}.issubset(frames[t].columns) for t in tickers)
            port_end = end_date or config.data.backtest_end
            seed_datasets = {}

            for s in run_seeds:
                sigs = {t: signal_tables[(t, s)][1] for t in tickers}
                sig_ids = {t: signal_tables[(t, s)][0] for t in tickers}
                ds = build_sam_dataset(
                    frames,
                    sigs,
                    tickers,
                    window=win,
                    start=config.data.sam_train_start,
                    end=port_end,
                    signal_mode="state",
                    vol_lookback=config.data.vol_lookback,
                    risk_window=config.sam.risk_window,
                    metadata={
                        "provider": config.data.provider,
                        "price_basis": frames[tickers[0]].attrs.get("price_basis", config.data.provider),
                        "portfolio": port_name,
                        "seed": s,
                        "has_sentiment": has_sent,
                        "signal_ids": sig_ids,
                    },
                )
                ds_file = tmp_dir / f"{port_name}_s{s}.npz"
                ds.save(ds_file)
                lname = port_name if s == config.seed else f"{port_name}/seed_{s}"
                deps = [(markets[t][0], "constructed_from") for t in tickers] + [
                    (sig_ids[t], "constructed_from") for t in tickers
                ]
                ds_id = store.register("dataset", lname, {"dataset.npz": ds_file}, ds.metadata, deps)
                store.promote(ds_id)
                seed_datasets[s] = ds_id

                if s == config.seed:
                    out_proc = Path("data/processed") / f"{port_name}_dataset.npz"
                    ds.save(out_proc)

            # Also register zero-signal control dataset for clean ablation comparisons
            zero_ds = build_sam_dataset(
                frames,
                None,
                tickers,
                window=win,
                start=config.data.sam_train_start,
                end=port_end,
                signal_mode="zero",
                vol_lookback=config.data.vol_lookback,
                risk_window=config.sam.risk_window,
                metadata={
                    "provider": config.data.provider,
                    "price_basis": frames[tickers[0]].attrs.get("price_basis", config.data.provider),
                    "portfolio": port_name,
                    "signal_mode": "zero",
                    "has_sentiment": has_sent,
                },
            )
            zero_file = tmp_dir / f"{port_name}_zero.npz"
            zero_ds.save(zero_file)
            zero_id = store.register(
                "dataset",
                f"{port_name}/no_eam",
                {"dataset.npz": zero_file},
                zero_ds.metadata,
                [(markets[t][0], "constructed_from") for t in tickers],
            )
            store.promote(zero_id)
            published[port_name] = {"seed_datasets": seed_datasets, "no_eam_dataset": zero_id}
    return published


def _fit_sam_worker(task: tuple) -> dict:
    train_ds, val_ds, sam_kwargs, episodes, sub_len, sweep_every, val_int, out_ckpt = task
    torch.set_num_threads(1)
    agent = SAMAgent(**sam_kwargs)
    stats = agent.fit(
        train_ds,
        val_ds,
        episodes=episodes,
        sub_episode_length=sub_len,
        full_sweep_every=sweep_every,
        val_interval=val_int,
    )
    agent.save(out_ckpt, metadata={"val_selected": stats["selected"]})
    return {"seed": sam_kwargs["seed"], "ckpt": str(out_ckpt), "stats": stats}


def train_sam(
    config: MSPMConfig,
    portfolio_name: str,
    use_signals: bool = True,
    use_anchor: bool | None = None,
    episodes: int | None = None,
    seeds: list[int] | None = None,
    workers: int = 1,
) -> str:
    resolve_device(config.device)
    store = ArtifactStore(config.artifact_dir)
    tickers = config.portfolios[portfolio_name].tickers
    win = config.portfolio_window(portfolio_name)
    run_seeds = list(seeds or config.sam.ensemble_seeds or [config.seed])
    if config.seed not in run_seeds:
        run_seeds.insert(0, config.seed)
    anchor_flag = config.sam.use_anchor if use_anchor is None else bool(use_anchor)
    ep_count = int(episodes or config.sam.episodes)

    tasks = []
    ds_ids = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for s in run_seeds:
            if use_signals:
                d_name = portfolio_name if s == config.seed else f"{portfolio_name}/seed_{s}"
                ds_id = store.active("dataset", d_name, required=False) or store.active("dataset", portfolio_name)
            else:
                ds_id = store.active("dataset", f"{portfolio_name}/no_eam")
            ds_ids.append(ds_id)
            full_ds = PortfolioDataset.load(store.path(ds_id, "dataset.npz"))
            train_ds = full_ds.select_period(config.data.sam_train_start, config.data.sam_train_end)
            val_ds = full_ds.select_period(config.data.sam_val_start, config.data.sam_val_end)
            logit_cap = (
                config.sam.logit_cap
                if config.sam.logit_cap is not None
                else 3.5
            )
            sep_cash_gate = (
                config.sam.separate_cash_gate
                if config.sam.separate_cash_gate is not None
                else True
            )
            hhi_cap = (
                config.sam.max_concentration_hhi
                if config.sam.max_concentration_hhi is not None
                else 0.68
            )
            to_cap = (
                config.sam.max_annual_turnover
                if config.sam.max_annual_turnover is not None
                else 9.0
            )
            sam_kwargs = {
                "in_channels": int(full_ds.states.shape[1]),
                "num_assets": len(tickers),
                "window": win,
                "use_signals": use_signals,
                "use_anchor": anchor_flag,
                "anchor_max": config.sam.anchor_max,
                "logit_cap": logit_cap,
                "separate_cash_gate": sep_cash_gate,
                "signal_innov_scale": config.sam.signal_innov_scale,
                "rebalance_threshold": config.sam.rebalance_threshold,
                "max_concentration_hhi": hhi_cap,
                "max_annual_turnover": to_cap,
                "learning_rate": config.sam.learning_rate,
                "min_learning_rate": config.sam.min_learning_rate,
                "gamma": config.sam.gamma,
                "gae_lambda": config.sam.gae_lambda,
                "clip_epsilon": config.sam.clip_epsilon,
                "entropy_coeff": config.sam.entropy_coeff,
                "value_loss_coeff": config.sam.value_loss_coeff,
                "max_grad_norm": config.sam.max_grad_norm,
                "ppo_epochs": config.sam.ppo_epochs,
                "mini_batch_size": config.sam.mini_batch_size,
                "log_std_init": config.sam.log_std_init,
                "log_std_min": config.sam.log_std_min,
                "log_std_max": config.sam.log_std_max,
                "commission": config.sam.commission,
                "risk_window": config.sam.risk_window,
                "risk_downside_coeff": config.sam.risk_downside_coeff,
                "initial_capital": config.initial_capital,
                "seed": s,
                "device": config.device,
            }
            tasks.append((
                train_ds,
                val_ds,
                sam_kwargs,
                ep_count,
                config.sam.sub_episode_length,
                config.sam.full_sweep_every,
                config.sam.val_interval,
                tmp_dir / f"sam_s{s}.pt",
            ))

        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
                outputs = list(ex.map(_fit_sam_worker, tasks))
        else:
            outputs = [_fit_sam_worker(t) for t in tasks]

        members = [SAMAgent.from_checkpoint(item["ckpt"]) for item in outputs]
        slot_name = portfolio_name if use_signals else f"{portfolio_name}/no_eam"
        ens_meta = {
            "portfolio": portfolio_name,
            "tickers": list(tickers),
            "window": win,
            "use_signals": use_signals,
            "use_anchor": anchor_flag,
            "seeds": run_seeds,
            "dataset_id": ds_ids[0],
            "seed_dataset_ids": {str(s): d for s, d in zip(run_seeds, ds_ids)},
            "member_validation": {str(item["seed"]): item["stats"]["selected"] for item in outputs},
        }
        ensemble = SAMEnsemble(members, metadata=ens_meta)
        ens_ckpt = tmp_dir / "ensemble.pt"
        ensemble.save(ens_ckpt)
        deps = []
        for d in sorted(set(ds_ids)):
            deps.append((d, "trained_on"))
            deps.append((d, "validated_on"))
        sam_id = store.register("sam", slot_name, {"checkpoint.pt": ens_ckpt}, ens_meta, deps)
        store.promote(sam_id)
    return sam_id


def backtest_portfolio(
    config: MSPMConfig,
    portfolio_name: str,
    start_date: str | None = None,
    end_date: str | None = None,
    model_id: str | None = None,
    output_dir: str | Path = "results",
    include_no_eam: bool = True,
) -> dict:
    resolve_device(config.device)
    store = ArtifactStore(config.artifact_dir)
    sam_id = model_id or store.active("sam", portfolio_name)
    sam_item = store.get(sam_id)
    ensemble = SAMEnsemble.from_checkpoint(store.path(sam_id, "checkpoint.pt"), device=config.device)

    bt_start = start_date or config.data.backtest_start
    bt_end = end_date or config.data.backtest_end
    seeds = sam_item["metadata"].get("seeds", [config.seed])
    seed_ds_map = sam_item["metadata"].get("seed_dataset_ids", {})

    member_test_ds = []
    for s in seeds:
        d_id = seed_ds_map.get(str(s)) or sam_item["metadata"]["dataset_id"]
        ds = PortfolioDataset.load(store.path(d_id, "dataset.npz")).select_period(bt_start, bt_end)
        member_test_ds.append(ds)

    eval_res = ensemble.evaluate_datasets(
        member_test_ds,
        commission=config.sam.commission,
        initial_capital=config.initial_capital,
    )
    ref_ds = member_test_ds[0]
    close_dict = {t: ref_ds.close_prices[:, i] for i, t in enumerate(ref_ds.tickers)}

    bah_4 = buy_and_hold(close_dict, config.initial_capital, config.sam.commission, include_cash=True)
    crp_4 = constant_rebalanced_portfolio(close_dict, config.initial_capital, config.sam.commission, include_cash=True)

    no_eam_res = None
    if include_no_eam:
        no_eam_id = store.active("sam", f"{portfolio_name}/no_eam", required=False)
        if no_eam_id is not None:
            no_ens = SAMEnsemble.from_checkpoint(store.path(no_eam_id, "checkpoint.pt"), device=config.device)
            zero_ds_id = store.active("dataset", f"{portfolio_name}/no_eam")
            zero_ds = PortfolioDataset.load(store.path(zero_ds_id, "dataset.npz")).select_period(bt_start, bt_end)
            no_eam_res = no_ens.evaluate_datasets(
                [zero_ds] * len(no_ens.members),
                commission=config.sam.commission,
                initial_capital=config.initial_capital,
            )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tag = f"{portfolio_name}_{bt_start}_{bt_end}"
    png_file = out_path / f"{tag}_backtest.png"
    npz_file = out_path / f"{tag}_equity.npz"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.5), dpi=150)
    plot_dates = pd.to_datetime(ref_ds.dates)
    ax1.plot(plot_dates, eval_res["equity"], label="MSPM (EAM + SAM)", linewidth=2.2, color="#1f8a70")
    if no_eam_res is not None:
        ax1.plot(plot_dates, no_eam_res["equity"], label="SAM (No-EAM Ablation)", linewidth=1.6, color="#5b8def", linestyle="-.")
    ax1.plot(plot_dates, bah_4, label="BAH", linewidth=1.5, color="#7c3aed", linestyle="--")
    ax1.plot(plot_dates, crp_4, label="CRP", linewidth=1.4, color="#d97706", linestyle=":")
    ax1.set_title(f"{portfolio_name} ({', '.join(ref_ds.tickers)}) | {bt_start} to {bt_end}")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend(loc="best", fontsize=9)
    ax1.grid(True, alpha=0.3)

    alloc = eval_res["allocations"]
    ax2.stackplot(
        plot_dates[:-1],
        *[alloc[:, i] for i in range(alloc.shape[1])],
        labels=["Cash"] + ref_ds.tickers,
        alpha=0.85,
    )
    ax2.set_title(f"MSPM Portfolio Allocation — {portfolio_name}")
    ax2.set_ylabel("Weight")
    ax2.set_ylim(0, 1)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_file)
    plt.close(fig)

    save_kwargs = {
        "dates": ref_ds.dates,
        "mspm": eval_res["equity"],
        "allocations": alloc,
        "bah": bah_4,
        "crp": crp_4,
        "bah_4asset": bah_4,
        "crp_4asset": crp_4,
        "tickers": np.asarray(ref_ds.tickers, dtype=str),
    }
    if no_eam_res is not None:
        save_kwargs["no_eam"] = no_eam_res["equity"]
    np.savez_compressed(npz_file, **save_kwargs)

    summary = {
        "portfolio": portfolio_name,
        "tickers": ref_ds.tickers,
        "start": str(ref_ds.dates[1]),
        "end": str(ref_ds.dates[-1]),
        "intervals": eval_res["intervals"],
        "mspm": eval_res["metrics"],
        "no_eam": no_eam_res["metrics"] if no_eam_res is not None else None,
        "bah": compute_all_metrics(bah_4),
        "crp": compute_all_metrics(crp_4),
        "bah_4asset": compute_all_metrics(bah_4),
        "crp_4asset": compute_all_metrics(crp_4),
        "plot": str(png_file),
        "ledger": str(npz_file),
    }
    bt_id = store.register(
        "backtest",
        portfolio_name,
        {"equity.npz": npz_file, "backtest.png": png_file},
        {"model_id": sam_id, "dataset_id": sam_item["metadata"]["dataset_id"], "summary": summary},
        [(sam_id, "evaluated_with"), (sam_item["metadata"]["dataset_id"], "evaluated_on")],
    )
    store.promote(bt_id)
    summary["artifact_id"] = bt_id
    return summary
