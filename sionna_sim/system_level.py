"""Radio-link traces from an NVIDIA Sionna 5G NR system-level simulation.

For each scenario, one phone (UT) is connected to one 3GPP TR 38.901 Urban
Micro (UMi) base station. Every 1 ms slot:

  1. Channel: Sionna's UMi model gives the time-varying multipath channel
     (path loss, shadow fading, LoS/NLoS, Doppler from the phone's speed)
     between the phone and the 4 BS antennas. It is converted to a frequency
     response on each of the 52 resource blocks of a 10 MHz carrier.
  2. SINR: per resource block, with maximum-ratio combining (uplink) or
     transmission (downlink) over the 4 BS antennas, transmit power, thermal
     noise, receiver noise figure and an interference margin. The phone is
     scheduled on 13 of the 52 resource blocks (a cell shared by 4 users).
  3. Link adaptation: Sionna's outer-loop link adaptation (OLLA) picks the
     5G NR MCS from a delayed, wideband SINR report and the HARQ feedback,
     targeting 10 % block error rate.
  4. PHY abstraction: Sionna's PHYAbstraction maps the effective SINR (EESM)
     to the transport-block error rate of that MCS and draws ACK/NACK. On an
     ACK, the transport block's bits are delivered in that millisecond.

The delivered bits per millisecond are written as Mahimahi traces, which the
agentnet link emulator replays unchanged (`--up-trace`, `--down-trace`).

Run:  python -m sionna_sim traces --out traces
"""

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from sionna.phy import config
from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.channel.tr38901 import UMi, PanelArray
from sionna.sys import EESM, OuterLoopLinkAdaptation, PHYAbstraction

from .trace_format import bits_to_mahimahi, save_json, summarize, write_trace

# 5G NR numerology: 10 MHz carrier, 15 kHz subcarriers, 52 resource blocks,
# 1 ms slots of 14 OFDM symbols (12 for data, 2 for DMRS).
CARRIER_HZ = 3.5e9
SCS_HZ = 15e3
NUM_PRB = 52
NUM_SC = 12 * NUM_PRB
DATA_SYMBOLS = 12
SLOT_S = 1e-3
# The cell is shared: each phone is scheduled on a fixed block of resource
# blocks (13 of 52 = a quarter of the carrier, as with three other active
# users). The phone puts all its power into these blocks; the BS spreads its
# power over the whole carrier.
PHONE_PRB = 13
NUM_RE = 12 * PHONE_PRB * DATA_SYMBOLS

BS_HEIGHT_M = 10.0          # TR 38.901 UMi
UT_HEIGHT_M = 1.5
KMH = 1 / 3.6


@dataclass
class Direction:
    name: str               # "up" or "down"
    tx_power_dbm: float
    noise_figure_db: float
    interference_db: float  # interference over thermal from other cells
    mcs_category: int       # Sionna: 0 = PUSCH, 1 = PDSCH


UPLINK = Direction("up", tx_power_dbm=23.0, noise_figure_db=5.0,
                   interference_db=3.0, mcs_category=0)
DOWNLINK = Direction("down", tx_power_dbm=41.0, noise_figure_db=9.0,
                     interference_db=3.0, mcs_category=1)


@dataclass
class Scenario:
    name: str
    start_m: float          # distance from the BS at t = 0
    speed_kmh: float        # moving straight away from the BS
    los: object             # True, False or None (3GPP LoS probability)
    indoor: bool            # outdoor-to-indoor penetration loss (O2I)
    segment_s: float        # large-scale parameters are redrawn per segment
    description: str


SCENARIOS = {
    "near": Scenario("near", 60.0, 3.0, True, False, 10.0,
                     "pedestrian 60 m from the BS, line of sight"),
    "edge": Scenario("edge", 100.0, 3.0, False, True, 10.0,
                     "indoor user, 100 m from the BS, no line of sight"),
    "drive": Scenario("drive", 40.0, 30.0, None, False, 1.0,
                      "car driving away from the BS at 30 km/h, 40 m -> 540 m in 60 s"),
}


def make_channel_model():
    bs_array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=2,
                          polarization="dual", polarization_type="cross",
                          antenna_pattern="38.901", carrier_frequency=CARRIER_HZ)
    ut_array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1,
                          polarization="single", polarization_type="V",
                          antenna_pattern="omni", carrier_frequency=CARRIER_HZ)
    # The channel is generated once in the uplink direction; the downlink uses
    # the same gains (TDD reciprocity).
    return UMi(carrier_frequency=CARRIER_HZ, o2i_model="low", ut_array=ut_array,
               bs_array=bs_array, direction="uplink")


def channel_gain(model, scenario, seconds):
    """Return array [slots, PHONE_PRB] of the MRC channel power gain (linear)."""
    slots = int(round(seconds / SLOT_S))
    seg_slots = min(slots, int(round(scenario.segment_s / SLOT_S)))
    speed = scenario.speed_kmh * KMH
    freqs = subcarrier_frequencies(NUM_SC, SCS_HZ)[6::12][:PHONE_PRB]  # one per PRB
    out = []
    for first in range(0, slots, seg_slots):
        n = min(seg_slots, slots - first)
        x = scenario.start_m + speed * first * SLOT_S
        kwargs = dict(
            ut_loc=torch.tensor([[[x, 0.0, UT_HEIGHT_M]]]),
            bs_loc=torch.tensor([[[0.0, 0.0, BS_HEIGHT_M]]]),
            ut_orientations=torch.tensor([[[math.pi, 0.0, 0.0]]]),  # faces the BS
            bs_orientations=torch.zeros(1, 1, 3),                   # boresight +x
            ut_velocities=torch.tensor([[[speed, 0.0, 0.0]]]),
            in_state=torch.full((1, 1), scenario.indoor, dtype=torch.bool),
        )
        if scenario.los is not None:
            kwargs["los"] = scenario.los
        model.set_topology(**kwargs)
        a, tau = model(n, 1 / SLOT_S)
        h = cir_to_ofdm_channel(freqs, a, tau, normalize=False)
        # h: [1, rx, rx_ant, tx, tx_ant, time, prb] -> MRC gain per slot and PRB
        g = (h.abs() ** 2).sum(dim=(2, 4))[0, 0, 0]
        out.append(g.cpu().numpy())
    return np.concatenate(out, axis=0)


def sinr_from_gain(gain, direction):
    used_sc = 12 * PHONE_PRB if direction.name == "up" else NUM_SC
    tx_per_sc_dbm = direction.tx_power_dbm - 10 * math.log10(used_sc)
    noise_dbm = (-174 + 10 * math.log10(SCS_HZ) + direction.noise_figure_db
                 + direction.interference_db)
    return gain * 10 ** ((tx_per_sc_dbm - noise_dbm) / 10)


def run_link_adaptation(sinr, mcs_category, csi_delay_slots=5, bler_target=0.1):
    """Slot-by-slot OLLA + PHY abstraction for a batch of links.

    sinr: array [links, slots, PHONE_PRB] of linear SINR per resource block.
    Returns dict of arrays [links, slots]: bits, mcs, tbler, harq.
    """
    links, slots, _ = sinr.shape
    phy = PHYAbstraction()
    olla = OuterLoopLinkAdaptation(phy, num_ut=1, batch_size=links,
                                   bler_target=bler_target)
    eesm = EESM()
    sinr_t = torch.as_tensor(sinr, dtype=torch.float32)
    wideband = sinr_t.mean(dim=2)                       # what the phone reports
    category = torch.tensor(mcs_category, dtype=torch.int32).view(links, 1)
    num_re = torch.full((links, 1), NUM_RE, dtype=torch.int32)
    harq = torch.full((links, 1), -1, dtype=torch.int32)
    out = {k: np.zeros((links, slots), dtype=np.float64)
           for k in ("bits", "mcs", "tbler", "harq")}
    for t in range(slots):
        report = wideband[:, max(0, t - csi_delay_slots)].view(links, 1)
        mcs = olla(num_re, harq, sinr_eff=report, mcs_category=category)
        per_re = sinr_t[:, t].view(links, 1, PHONE_PRB, 1, 1)
        sinr_eff = eesm(per_re, mcs, mcs_category=category)
        bits, harq, _, tbler, _ = phy(mcs, sinr_eff=sinr_eff, num_allocated_re=num_re,
                                      mcs_category=category)
        out["bits"][:, t] = bits[:, 0].numpy()
        out["mcs"][:, t] = mcs[:, 0].numpy()
        out["tbler"][:, t] = tbler[:, 0].numpy()
        out["harq"][:, t] = harq[:, 0].numpy()
    return out


def generate(out_dir, scenarios=("near", "edge", "drive"), seconds=60.0, seed=7,
             prefix="Sionna-UMi"):
    config.seed = seed
    model = make_channel_model()
    sinr, cats, keys = [], [], []
    for name in scenarios:
        t0 = time.time()
        gain = channel_gain(model, SCENARIOS[name], seconds)
        print(f"channel {name}: {gain.shape[0]} slots in {time.time() - t0:.1f} s")
        for d in (UPLINK, DOWNLINK):
            sinr.append(sinr_from_gain(gain, d))
            cats.append(d.mcs_category)
            keys.append((name, d.name))
    t0 = time.time()
    res = run_link_adaptation(np.stack(sinr), cats)
    print(f"link adaptation: {len(keys)} links in {time.time() - t0:.1f} s")
    summary = {"seed": seed, "seconds": seconds, "carrier_hz": CARRIER_HZ,
               "bandwidth_prb": NUM_PRB, "phone_prb": PHONE_PRB, "scs_hz": SCS_HZ,
               "uplink": UPLINK.__dict__, "downlink": DOWNLINK.__dict__,
               "links": {}}
    for i, (name, d) in enumerate(keys):
        bits = [int(b) for b in res["bits"][i]]
        path = f"{out_dir}/{prefix}-{name}.{d}"
        write_trace(path, bits_to_mahimahi(bits))
        snr_db = (10 * np.log10(sinr[i].mean(axis=1))).tolist()
        s = summarize(bits, res["mcs"][i].tolist(), res["tbler"][i].tolist(),
                      res["harq"][i].tolist(), snr_db)
        s["scenario"] = SCENARIOS[name].description
        s["trace"] = path
        summary["links"][f"{name}.{d}"] = s
        print(f"{path}: mean {s['mean_mbps']:.1f} Mbit/s, SNR {s['mean_snr_db']:.1f} dB, "
              f"MCS {s['mean_mcs']:.1f}, NACK {s['nack_rate']:.1%}")
    return summary


def main(args):
    summary = generate(args.out, args.scenarios, args.seconds, args.seed)
    save_json(args.summary, summary)
    print("summary:", args.summary)
