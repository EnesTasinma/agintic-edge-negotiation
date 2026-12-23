"""Conversion between per-slot decoded bits and Mahimahi delivery traces.

Standard library only, so it is unit-tested in CI without Sionna installed.

A Mahimahi trace has one line per 1500-byte delivery opportunity, holding the
millisecond at which that opportunity occurs; the trace repeats with a period
equal to its last timestamp. agentnet/link.py replays these files.
"""

import json
import statistics

MTU = 1500
MTU_BITS = MTU * 8


def bits_to_mahimahi(bits_per_ms):
    """Turn delivered bits per millisecond into Mahimahi timestamps.

    Bits that do not fill a whole packet carry over to the next millisecond,
    so the total number of packets is floor(sum(bits) / 12000).
    """
    stamps, carry = [], 0
    for ms, bits in enumerate(bits_per_ms, start=1):
        if bits < 0:
            raise ValueError("negative bit count")
        carry += int(bits)
        packets, carry = divmod(carry, MTU_BITS)
        stamps.extend([ms] * packets)
    if not stamps:
        raise ValueError("link delivered less than one packet: empty trace")
    return stamps


def write_trace(path, stamps):
    with open(path, "w") as f:
        f.write("\n".join(str(s) for s in stamps))
        f.write("\n")


def throughput_series(bits_per_ms, window_ms=100):
    """Mean throughput in Mbit/s over consecutive windows."""
    out = []
    for i in range(0, len(bits_per_ms) - window_ms + 1, window_ms):
        out.append(sum(bits_per_ms[i:i + window_ms]) / (window_ms / 1000) / 1e6)
    return out


def summarize(bits_per_ms, mcs, tbler, harq, snr_db):
    """Per-link statistics stored next to the generated trace."""
    n = len(bits_per_ms)
    acks = sum(1 for h in harq if h == 1)
    series = throughput_series(bits_per_ms)
    return {
        "slots": n,
        "mean_mbps": sum(bits_per_ms) / (n / 1000) / 1e6,
        "p10_mbps_100ms": _quantile(series, 0.10),
        "p50_mbps_100ms": _quantile(series, 0.50),
        "zero_rate_100ms_windows": sum(1 for s in series if s == 0) / max(len(series), 1),
        "mean_snr_db": statistics.fmean(snr_db),
        "p10_snr_db": _quantile(snr_db, 0.10),
        "mean_mcs": statistics.fmean(mcs),
        "mean_tbler": statistics.fmean(tbler),
        "nack_rate": 1 - acks / n,
        "throughput_100ms_mbps": [round(s, 3) for s in series],
    }


def _quantile(values, q):
    s = sorted(values)
    if not s:
        return 0.0
    return s[min(len(s) - 1, int(q * len(s)))]


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
