"""Link-level simulation of the phone's 5G NR uplink (PUSCH) with Sionna.

Bit-true chain, per transport block:

  CRC + LDPC encoding + rate matching -> QAM mapping -> OFDM resource grid with
  DMRS pilots -> channel (AWGN, or 3GPP TDL-C fading to 4 BS antennas) ->
  LS channel estimation -> LMMSE detection -> LDPC decoding -> CRC check.

It measures the transport-block error rate (TBLER) against the SNR per
resource element, for several MCS indices, on the phone's 13 resource
blocks. Over AWGN the curves are compared with Sionna's PHY abstraction, which
system_level.py uses to make the link traces: if they agree, the traces rest
on a validated physical layer.

Run:  python -m sionna_sim bler                 (AWGN, about 5 minutes on a CPU)
      python -m sionna_sim bler --channel tdl --out results/sionna/bler-tdl.json
"""

import time

import numpy as np
import torch

from sionna.phy import config
from sionna.phy.channel import AWGN, OFDMChannel
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter
from sionna.sys import PHYAbstraction

from .system_level import CARRIER_HZ, PHONE_PRB
from .trace_format import save_json


def make_link(mcs, channel, perfect_csi=False):
    cfg = PUSCHConfig()
    cfg.carrier.subcarrier_spacing = 15
    cfg.carrier.n_size_grid = PHONE_PRB
    cfg.tb.mcs_table = 1
    cfg.tb.mcs_index = mcs
    tx = PUSCHTransmitter(cfg)
    rx = PUSCHReceiver(tx, return_tb_crc_status=True,
                       channel_estimator="perfect" if perfect_csi else None)
    if channel == "awgn":
        ch = AWGN()
        if perfect_csi:
            def apply(x, no):
                h = torch.ones(x.shape[0], 1, 1, 1, 1, *x.shape[-2:], dtype=x.dtype)
                return ch(x, no), h
        else:
            apply = lambda x, no: ch(x, no)
    else:
        tdl = TDL("C", delay_spread=100e-9, carrier_frequency=CARRIER_HZ,
                  min_speed=3 / 3.6, max_speed=3 / 3.6, num_rx_ant=4, num_tx_ant=1)
        ofdm = OFDMChannel(tdl, tx.resource_grid, add_awgn=True,
                           normalize_channel=True, return_channel=perfect_csi)
        if perfect_csi:
            def apply(x, no):
                y, h = ofdm(x, no)
                return y, h
        else:
            apply = lambda x, no: ofdm(x, no)
    return cfg, tx, rx, apply


def simulate_point(tx, rx, apply, snr_db, batch_size, max_batches, target_errors):
    no = torch.tensor(10 ** (-snr_db / 10), dtype=torch.float32)
    blocks = errors = 0
    for _ in range(max_batches):
        x, b = tx(batch_size)
        y = apply(x, no)
        if isinstance(y, tuple):            # perfect CSI: (y, h)
            b_hat, crc_ok = rx(y[0], no, y[1])
        else:
            b_hat, crc_ok = rx(y, no)
        errors += int((~crc_ok.bool()).sum())
        blocks += crc_ok.numel()
        if errors >= target_errors:
            break
    return errors, blocks


def abstraction_curve(phy, mcs, num_re, snr_db):
    snr = torch.tensor(10 ** (np.asarray(snr_db) / 10), dtype=torch.float32).view(-1, 1)
    n = snr.shape[0]
    mcs_t = torch.full((n, 1), mcs, dtype=torch.int32)
    re = torch.full((n, 1), num_re, dtype=torch.int32)
    _, _, _, tbler, _ = phy(mcs_t, sinr_eff=snr, num_allocated_re=re,
                            mcs_table_index=1, mcs_category=0)
    return tbler[:, 0].numpy()


def main(args):
    config.seed = args.seed
    phy = PHYAbstraction()
    out = {"channel": args.channel, "perfect_csi": args.perfect_csi,
           "phone_prb": PHONE_PRB, "seed": args.seed, "mcs": {}}
    for mcs in args.mcs:
        cfg, tx, rx, apply = make_link(mcs, args.channel, args.perfect_csi)
        num_re = int(cfg.num_coded_bits) // int(cfg.tb.num_bits_per_symbol)
        # Sweep around the SNR where the abstraction predicts 50 % TBLER.
        grid = np.arange(-10, 35, 0.1)
        ref = abstraction_curve(phy, mcs, num_re, grid)
        center = float(grid[np.argmin(np.abs(ref - 0.5))])
        lo = center - 2.0 if args.channel == "awgn" else center - 1.0
        hi = center + 2.0 if args.channel == "awgn" else center + 12.0
        step = 0.5 if args.channel == "awgn" else 1.5
        points = []
        t0 = time.time()
        for snr_db in np.arange(lo, hi + 1e-9, step):
            e, n = simulate_point(tx, rx, apply, float(snr_db), args.batch_size,
                                  args.max_batches, args.target_errors)
            points.append({"snr_db": round(float(snr_db), 2), "errors": e, "blocks": n,
                           "tbler": e / n})
            if e == 0:
                break
        fine = np.arange(lo - 1, hi + 1, 0.1)
        out["mcs"][str(mcs)] = {
            "tb_size": int(cfg.tb_size), "num_data_re": num_re,
            "modulation_bits": int(cfg.tb.num_bits_per_symbol),
            "coderate": float(cfg.tb.target_coderate),
            "simulated": points,
            "abstraction": {"snr_db": [round(float(s), 2) for s in fine],
                            "tbler": [float(v) for v in abstraction_curve(phy, mcs, num_re, fine)]},
        }
        print(f"MCS {mcs:2d}: TB {cfg.tb_size} bit, {len(points)} SNR points "
              f"in {time.time() - t0:.0f} s; 50% TBLER at ~{center:.1f} dB (abstraction)")
    save_json(args.out, out)
    print("written:", args.out)
