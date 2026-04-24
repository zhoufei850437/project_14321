import argparse
import os
from typing import Optional, Tuple

import h5py
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np

from detect_peaks import detect_peaks
from read_write_sgy import read_sgy2

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimSun"]
plt.rcParams["axes.unicode_minus"] = False


def _load_prediction_array(prob_path: str, dataset: Optional[str] = None) -> Tuple[np.ndarray, str]:
    ext = os.path.splitext(prob_path)[1].lower()
    if ext == ".npz":
        with np.load(prob_path) as data:
            if "prob" in data:
                return data["prob"], os.path.basename(prob_path)
            first_key = list(data.keys())[0]
            return data[first_key], os.path.basename(prob_path)

    if ext in {".h5", ".hdf5"}:
        with h5py.File(prob_path, "r") as h5f:
            if dataset is None:
                keys = list(h5f.keys())
                if not keys:
                    raise ValueError(f"No dataset found in probability file: {prob_path}")
                dataset = keys[0]
            if dataset not in h5f:
                raise ValueError(f"Dataset '{dataset}' not found in {prob_path}")
            return h5f[dataset][...], dataset

    raise ValueError(f"Unsupported probability file type: {prob_path}")


def _resample_trace(trace: np.ndarray, target_length: int) -> np.ndarray:
    if len(trace) == target_length:
        return trace.astype(np.float64)
    x_old = np.linspace(0.0, 1.0, num=len(trace), endpoint=True)
    x_new = np.linspace(0.0, 1.0, num=target_length, endpoint=True)
    return np.interp(x_new, x_old, trace).astype(np.float64)


def _load_waveform_trace(waveform_path: str, channel_index: int, target_length: int) -> np.ndarray:
    seismic = read_sgy2(waveform_path)
    if channel_index < 0 or channel_index >= seismic.wave_data.shape[0]:
        raise IndexError(
            f"Channel index {channel_index} out of range for waveform with "
            f"{seismic.wave_data.shape[0]} channels"
        )
    trace = seismic.wave_data[channel_index]
    return _resample_trace(trace, target_length)


def _normalize_waveform(trace: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(trace))
    if peak <= 0:
        return trace.astype(np.float64)
    return (trace / peak).astype(np.float64)


def _extract_candidate_peaks(
    pred: np.ndarray,
    channel_index: int,
    min_p_prob: float,
    min_s_prob: float,
    mpd: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if pred.ndim != 3 or pred.shape[-1] < 3:
        raise ValueError(
            "Prediction array must have shape [time, channel, class] and include "
            "background/P/S probabilities."
        )
    if channel_index < 0 or channel_index >= pred.shape[1]:
        raise IndexError(
            f"Channel index {channel_index} out of range for prediction with "
            f"{pred.shape[1]} channels"
        )

    p_curve = pred[:, channel_index, 1]
    s_curve = pred[:, channel_index, 2]
    p_idx, p_prob = detect_peaks(p_curve, mph=min_p_prob, mpd=mpd, show=False)
    s_idx, s_prob = detect_peaks(s_curve, mph=min_s_prob, mpd=mpd, show=False)
    return p_curve, s_curve, np.asarray(p_idx), np.asarray(s_idx)


def _build_demo_prediction(length: int = 3200) -> Tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, num=length, endpoint=True)

    def gaussian(center: float, width: float, height: float) -> np.ndarray:
        return height * np.exp(-0.5 * ((t - center) / width) ** 2)

    waveform = (
        0.18 * np.sin(2 * np.pi * 13 * t)
        + 0.10 * np.sin(2 * np.pi * 31 * t + 0.8)
        + gaussian(0.28, 0.008, 1.0) * np.sin(2 * np.pi * 90 * t)
        + gaussian(0.64, 0.012, 0.85) * np.sin(2 * np.pi * 70 * t + 0.5)
        + 0.03 * np.sin(2 * np.pi * 3 * t)
    )

    p_curve = (
        gaussian(0.18, 0.010, 0.35)
        + gaussian(0.29, 0.007, 0.92)
        + gaussian(0.74, 0.012, 0.48)
    )
    s_curve = (
        gaussian(0.23, 0.012, 0.32)
        + gaussian(0.41, 0.009, 0.55)
        + gaussian(0.66, 0.010, 0.88)
    )
    background = np.clip(1.0 - 0.55 * p_curve - 0.55 * s_curve, 0.0, 1.0)

    pred = np.zeros((length, 1, 3), dtype=np.float32)
    pred[:, 0, 0] = background
    pred[:, 0, 1] = np.clip(p_curve, 0.0, 1.0)
    pred[:, 0, 2] = np.clip(s_curve, 0.0, 1.0)
    return waveform.astype(np.float64), pred


def _format_candidate_times(indices: np.ndarray, dt: float) -> str:
    if len(indices) == 0:
        return "无"
    return "、".join([f"{idx * dt:.3f}s" for idx in indices[:4]])


def _format_candidate_probs(indices: np.ndarray, curve: np.ndarray) -> str:
    if len(indices) == 0:
        return "无"
    return "、".join([f"{curve[idx]:.2f}" for idx in indices[:4]])


def plot_phase_probability_figure(
    waveform: np.ndarray,
    pred: np.ndarray,
    output_path: str,
    channel_index: int = 0,
    dt: float = 0.01,
    min_p_prob: float = 0.3,
    min_s_prob: float = 0.3,
    mpd: int = 50,
    figure_title: Optional[str] = None,
) -> str:
    waveform = _normalize_waveform(waveform)
    p_curve, s_curve, p_idx, s_idx = _extract_candidate_peaks(
        pred,
        channel_index=channel_index,
        min_p_prob=min_p_prob,
        min_s_prob=min_s_prob,
        mpd=mpd,
    )
    t = np.arange(pred.shape[0], dtype=np.float64) * dt

    fig = plt.figure(figsize=(11.8, 7.4))
    gs = fig.add_gridspec(3, 1, hspace=0.10)
    ax_wave = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_wave)
    ax_s = fig.add_subplot(gs[2, 0], sharex=ax_wave)

    if figure_title:
        fig.suptitle(figure_title, fontsize=12)

    fig.subplots_adjust(right=0.78, left=0.10, top=0.96, bottom=0.09)

    ax_wave.plot(t, waveform, color="black", linewidth=0.8)
    ax_wave.set_ylabel("幅值", fontsize=11)
    ax_wave.text(0.01, 0.88, "单通道微震波形", transform=ax_wave.transAxes, fontsize=11)
    ax_wave.grid(False)

    ax_p.plot(t, p_curve, color="black", linewidth=1.0)
    ax_p.axhline(min_p_prob, color="black", linestyle="--", linewidth=0.8)
    if len(p_idx):
        ax_p.scatter(t[p_idx], p_curve[p_idx], s=20, color="black", zorder=3)
        for n, idx in enumerate(p_idx[:4], start=1):
            ax_p.annotate(
                f"P{n}",
                xy=(t[idx], p_curve[idx]),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
            ax_p.axvline(t[idx], color="0.45", linestyle=":", linewidth=0.7)
    ax_p.set_ylim(-0.02, 1.05)
    ax_p.set_ylabel("P波概率", fontsize=11)
    ax_p.text(0.01, 0.88, "P波概率序列", transform=ax_p.transAxes, fontsize=11)
    ax_p.text(
        0.82,
        min(0.96, min_p_prob + 0.04),
        "P波候选阈值",
        transform=ax_p.transAxes,
        fontsize=9,
    )

    ax_s.plot(t, s_curve, color="black", linewidth=1.0)
    ax_s.axhline(min_s_prob, color="black", linestyle="--", linewidth=0.8)
    if len(s_idx):
        ax_s.scatter(t[s_idx], s_curve[s_idx], s=20, color="black", zorder=3)
        for n, idx in enumerate(s_idx[:4], start=1):
            ax_s.annotate(
                f"S{n}",
                xy=(t[idx], s_curve[idx]),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
            ax_s.axvline(t[idx], color="0.45", linestyle=":", linewidth=0.7)
    ax_s.set_ylim(-0.02, 1.05)
    ax_s.set_ylabel("S波概率", fontsize=11)
    ax_s.set_xlabel("时间 / s", fontsize=11)
    ax_s.text(0.01, 0.88, "S波概率序列", transform=ax_s.transAxes, fontsize=11)
    ax_s.text(
        0.82,
        min(0.96, min_s_prob + 0.04),
        "S波候选阈值",
        transform=ax_s.transAxes,
        fontsize=9,
    )

    result_text = "\n".join(
        [
            "候选峰值提取结果",
            f"P波候选到时：{_format_candidate_times(p_idx, dt)}",
            f"P波候选概率：{_format_candidate_probs(p_idx, p_curve)}",
            f"S波候选到时：{_format_candidate_times(s_idx, dt)}",
            f"S波候选概率：{_format_candidate_probs(s_idx, s_curve)}",
        ]
    )

    fig.text(
        0.81,
        0.27,
        result_text,
        fontsize=10,
        va="center",
        ha="left",
        linespacing=1.5,
        bbox=dict(boxstyle="square,pad=0.45", facecolor="white", edgecolor="black", linewidth=1.0),
    )

    for ax in (ax_wave, ax_p):
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in (ax_wave, ax_p, ax_s):
        ax.margins(x=0.01)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a patent-style figure for phase probability sequences and candidate peak extraction."
    )
    parser.add_argument("--prediction", help="Path to a saved probability file (.npz/.h5).")
    parser.add_argument("--dataset", help="Dataset name inside an h5 probability file.")
    parser.add_argument("--waveform", help="Path to the SGY waveform file used for display.")
    parser.add_argument("--channel", type=int, default=0, help="Zero-based channel index for plotting.")
    parser.add_argument("--dt", type=float, default=0.01, help="Sampling interval for the probability sequence.")
    parser.add_argument("--min-p-prob", type=float, default=0.3, help="P-phase candidate threshold.")
    parser.add_argument("--min-s-prob", type=float, default=0.3, help="S-phase candidate threshold.")
    parser.add_argument("--mpd", type=int, default=50, help="Minimum peak distance used in candidate extraction.")
    parser.add_argument(
        "--output",
        default=os.path.join("results", "phase_probability_candidate_peaks.png"),
        help="Output figure path.",
    )
    parser.add_argument("--title", default="")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate a self-contained demo figure when no real probability file is available.",
    )
    args = parser.parse_args()

    if args.demo:
        waveform, pred = _build_demo_prediction()
    else:
        if not args.prediction:
            raise ValueError("Provide --prediction or use --demo.")
        pred, dataset_name = _load_prediction_array(args.prediction, dataset=args.dataset)
        if pred.ndim != 3:
            raise ValueError(f"Loaded prediction array must have 3 dimensions, got shape {pred.shape}")
        if args.waveform:
            waveform = _load_waveform_trace(args.waveform, args.channel, pred.shape[0])
        else:
            waveform = np.zeros(pred.shape[0], dtype=np.float64)
        if not args.title:
            args.title = ""

    output_path = plot_phase_probability_figure(
        waveform=waveform,
        pred=pred,
        output_path=args.output,
        channel_index=args.channel,
        dt=args.dt,
        min_p_prob=args.min_p_prob,
        min_s_prob=args.min_s_prob,
        mpd=args.mpd,
        figure_title=args.title,
    )
    print(output_path)


if __name__ == "__main__":
    main()
