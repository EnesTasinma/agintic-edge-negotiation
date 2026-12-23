"""Trace conversion used by the Sionna simulation (runs without Sionna)."""

import os
import tempfile
import unittest

from agentnet.link import Direction, load_mahimahi_trace, trace_mean_mbps
from sionna_sim.trace_format import (MTU_BITS, bits_to_mahimahi, summarize,
                                     throughput_series, write_trace)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TraceFormatTest(unittest.TestCase):
    def test_whole_packets_and_carry(self):
        # 1.5 packets per ms: one packet in ms 1, two in ms 2, one in ms 3 ...
        stamps = bits_to_mahimahi([MTU_BITS * 1.5] * 4)
        self.assertEqual(stamps, [1, 2, 2, 3, 4, 4])

    def test_outage_leaves_gap(self):
        stamps = bits_to_mahimahi([MTU_BITS, 0, 0, MTU_BITS])
        self.assertEqual(stamps, [1, 4])

    def test_bits_are_conserved(self):
        bits = [0, 5000, 17000, 0, 40000, 123, 9999]
        self.assertEqual(len(bits_to_mahimahi(bits)), sum(bits) // MTU_BITS)

    def test_empty_and_negative_rejected(self):
        with self.assertRaises(ValueError):
            bits_to_mahimahi([100, 200])
        with self.assertRaises(ValueError):
            bits_to_mahimahi([-1, MTU_BITS])

    def test_rate_round_trip_through_link_emulator(self):
        # 10 Mbit/s for 2 s must replay as 10 Mbit/s in agentnet's emulator.
        bits = [10_000] * 2000
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.up")
            write_trace(path, bits_to_mahimahi(bits))
            stamps = load_mahimahi_trace(path)
        self.assertAlmostEqual(trace_mean_mbps(stamps), 10.0, delta=0.05)
        Direction(trace=stamps).send(40_000)       # usable by the emulator

    def test_summary(self):
        bits = [12_000] * 200 + [0] * 100
        s = summarize(bits, mcs=[10] * 300, tbler=[0.1] * 300,
                      harq=[1] * 200 + [0] * 100, snr_db=[5.0] * 300)
        self.assertAlmostEqual(s["mean_mbps"], 8.0)
        self.assertAlmostEqual(s["nack_rate"], 1 / 3)
        self.assertEqual(throughput_series(bits)[:3], [12.0, 12.0, 0.0])

    def test_committed_sionna_traces_load(self):
        for name in ("near", "edge", "drive"):
            for d in ("up", "down"):
                path = os.path.join(ROOT, "traces", f"Sionna-UMi-{name}.{d}")
                stamps = load_mahimahi_trace(path)
                self.assertEqual(stamps, sorted(stamps))
                self.assertGreater(trace_mean_mbps(stamps), 0.5)


if __name__ == "__main__":
    unittest.main()
