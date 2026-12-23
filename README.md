# agentnet: negotiation between AI agents at the mobile edge

> A deadline-aware coordination protocol for AI agents at the mobile edge, evaluated over
> real LTE traces and over 5G NR links simulated with **NVIDIA Sionna**.

![Deadline misses and p95 latency vs. number of agents](figures/fig_contention.png)

**When does it pay for agents to negotiate instead of just submitting work?** This repo
implements an application-layer protocol (capability ads, expiring offers, atomic
validate-and-reserve commit, cancel, local fallback) and compares it with direct submission
under the *same* placement policy, over emulated cellular links that replay real Mahimahi
LTE traces and 5G NR traces generated with NVIDIA Sionna.

Main results (16 agents sharing one edge, 3 seeds, 40 ms RTT / 12 Mbit/s uplink):

| | queue-aware direct | direct + learned predictor | negotiation + learned predictor |
|---|---|---|---|
| deadline miss rate | 19.4 % | **13.5 %** | 15.0 % |
| p95 latency | 1,329 ms | 1,213 ms | **889 ms** |
| late (wasted) edge results | | 41 | **2** |
| protocol traffic per task | 1.7 kB | 1.7 kB | 3.1 kB |

Negotiation is **not** always better: with a congested LTE uplink (held-out Verizon trace),
a weak 5G cell-edge link (Sionna), tight deadlines (300-400 ms) or an inaccurate predictor,
the extra round trip costs more than it saves. The conditions under which it pays off are
the actual finding.

**Scope and limitations.** Compute is emulated with service-time models (no real classifier),
everything runs on one machine, there is one edge and one cloud, and all agents follow the
same policy. The radio link is simulated with Sionna and replayed as a trace (no live
coupling between the protocol and the PHY; one cell, interference as a fixed margin).
Each configuration uses 3 seeds. Treat the numbers as a study of protocol behaviour,
not as measurements of a deployed system.

Independent mobile agents own image-classification tasks with deadlines. Edge and cloud
agents own limited compute capacity. Instead of simply submitting work, agents negotiate
through an application-layer protocol:

```
mobile                         edge / cloud
  |  GET /capability  ------->  |   CAPABILITY: tasks, capacity, queue, est. wait
  |  TASK_REQUEST     ------->  |   (task_id, budget_ms, payload size)
  |  <-------  OFFER / REJECT   |   OFFER: predicted completion, expires in valid_for_ms
  |  COMMIT + input   ------->  |   atomic: offer still valid? queue room? still fits budget?
  |  <-------  RESULT / REJECT  |   admitted work is reserved in the queue
  |  CANCEL           ------->  |   on timeout; late results are counted
```

Task offloading is the test application; the contribution is the coordination protocol.

## Requirements

Python 3.10+ and nothing else for the protocol and the experiments.
`pip3 install scikit-learn matplotlib` for the ML predictor (`+ml` policies) and plots.
`pip install -r requirements-sionna.txt` (Python 3.11+) only to regenerate the NVIDIA Sionna
radio-link traces; they are committed.

## Quick start

Everything in one terminal (edge + cloud + 3 mobile agents, verbose message log):

```bash
python3 -m agentnet demo --policy negotiate --clients 3 --tasks 3
```

Separate processes, e.g. for the live demo in the presentation:

```bash
# terminal 1
python3 -m agentnet edge                    # http://127.0.0.1:8765
# terminal 2
python3 -m agentnet cloud                   # http://127.0.0.1:8766
# terminal 3
python3 -m agentnet mobile --policy negotiate --cloud http://127.0.0.1:8766 --tasks 3
python3 -m agentnet mobile --policy negotiate --rtt-ms 300 --tasks 3   # slow network
```

Stop the edge with `Ctrl+C` while a mobile agent runs to see the local fallback.

### Interactive simulation

Open [`demo/agentnet-simulasyon.html`](demo/agentnet-simulasyon.html) in a browser (page in
Turkish, no install, works offline). Change the number of phones, deadline, network and
server settings and compare all seven policies. It is a JavaScript re-implementation of the
protocol, so its numbers are close to, but not the same as, the measured results below.

## Experiments

```bash
python3 -m agentnet experiment --clients-list 4 8 12 16 --seeds 1 2 3 \
        --tasks-per-client 20 --arrival bursty --tag bursty
python3 -m agentnet analyze results/bursty-*.csv
```

Every scenario parameter is a flag (`python3 -m agentnet experiment -h`), e.g.
`--rtt-ms`, `--up-mbps`, `--loss`, `--deadline-ms`, `--edge-capacity`, `--cap-interval-ms`,
`--up-trace traces/Verizon-LTE-short.up --down-trace traces/Verizon-LTE-short.down`.

Each run writes `results/<tag>-<time>.csv` (one row per task), a `.json` file with the
scenario and the edge/cloud counters (offers, rejects, expired offers, late results, ...),
a markdown summary and plots.

### Reproducing the paper

```bash
# 1. training data for the ML predictor (T-Mobile LTE trace, seed 101) and training
python3 -m agentnet experiment --policies edge heuristic negotiate --clients-list 6 12 16 \
   --seeds 101 --tasks-per-client 20 --interval-ms 500 --arrival bursty \
   --up-trace traces/TMobile-LTE-short.up --down-trace traces/TMobile-LTE-short.down \
   --out results/train --tag train
python3 -m agentnet train results/train/*-samples.csv        # -> models/edge_predictor.pkl

# 2. experiments (C = common options)
C="--tasks-per-client 15 --interval-ms 500 --arrival bursty --seeds 1 2 3"
P="local edge cloud heuristic heuristic+ml negotiate negotiate+ml"
python3 -m agentnet experiment --policies $P --clients-list 4 8 12 16 $C --out results/e1 --tag contention
python3 -m agentnet experiment --policies $P --clients-list 8 16 $C --out results/e3 --tag lte-verizon \
   --up-trace traces/Verizon-LTE-short.up --down-trace traces/Verizon-LTE-short.down
for d in 300 400; do python3 -m agentnet experiment --policies edge cloud heuristic heuristic+ml negotiate negotiate+ml \
   --clients-list 12 $C --deadline-ms $d --out results/e2 --tag deadline$d; done
python3 -m agentnet experiment --policies heuristic+adaptive negotiate+adaptive --clients-list 12 $C \
   --out results/e4 --tag adaptive

# 3. figures and summary.json for the paper
python3 scripts/make_figures.py results figures
```

### Validation with Linux tc-netem (Docker)

```bash
docker build -t agentnet .
docker run --rm --cap-add NET_ADMIN -v "$PWD/results:/app/results" agentnet
```

Runs the same single-client scenario with the application-level emulator and with the
kernel's tc-netem (delay, rate, 1 % loss) and prints both summaries.

### Policies

| policy | placement | how remote work is admitted |
|---|---|---|
| `local` | always on the device | — |
| `edge`, `cloud` | always remote | direct submission (`TASK_SUBMIT`) |
| `heuristic` | lowest predicted completion among local/edge/cloud, using the last `CAPABILITY` | direct submission |
| `negotiate` | same rule, using fresh `OFFER`s | `TASK_REQUEST → OFFER → COMMIT` |

`heuristic` vs `negotiate` is the main comparison: same placement policy, with and
without the negotiation protocol. Together with `+ml` this gives a 2×2 ablation
(direct or negotiated × analytic or learned estimator). Suffixes: `+ml` makes the edge use the learned
completion-time predictor (`models/edge_predictor.pkl`); `+adaptive` makes the mobile
agents adapt their `CAPABILITY` polling interval.

### Metrics

End-to-end latency (p50/p95, including negotiation and fallback), deadline miss rate,
fallback rate, where tasks ran, control bytes per task (protocol messages incl. HTTP
headers, plus each agent's share of `CAPABILITY` polling), total bytes per task.

## Network emulation

`agentnet/link.py` emulates each client's cellular link at the application level:
serialization at a constant rate or replayed from a Mahimahi trace, one-way delay,
jitter, and packet loss with retransmission timeouts. The cloud path adds a backhaul
delay. This runs on macOS. The `traces/` folder contains public Mahimahi LTE traces
(github.com/ravinet/mahimahi, see `traces/MAHIMAHI-COPYING`).

## 5G radio link with NVIDIA Sionna

The LTE traces above are real but fixed: they cannot tell *why* a phone's link is slow.
`sionna_sim/` simulates the phone's 5G NR radio link with
[NVIDIA Sionna](https://github.com/NVlabs/sionna) (v2.2, open source, runs on a CPU) and
turns it into traces that the agentnet emulator replays, so the protocol is evaluated
over links whose rate comes from a physical-layer model.

```bash
pip install -r requirements-sionna.txt         # Python 3.11+, separate venv recommended
python -m sionna_sim traces                    # ~2 min: traces/Sionna-UMi-{near,edge,drive}.{up,down}
python -m sionna_sim bler                      # ~10 min: 5G NR PUSCH BLER, real channel estimation
python -m sionna_sim bler --perfect-csi --out results/sionna/bler-awgn-perfect.json
sh scripts/run_sionna_experiments.sh           # ~45 min: experiment E5 + figures
```

The generated traces and results are committed, so only the last command is needed to
rerun E5, and it needs no Sionna.

**System level** (`sionna_sim/system_level.py`). One phone, one 3GPP TR 38.901 Urban Micro
base station at 3.5 GHz (10 MHz, 15 kHz subcarriers, 52 resource blocks, 1 ms slots). The
cell is shared: the phone is scheduled on 13 resource blocks. Every slot:

1. Sionna's `UMi` channel model gives the multipath channel to the 4 BS antennas (path
   loss, shadow fading, LoS/NLoS, outdoor-to-indoor loss, Doppler), converted to a
   frequency response per resource block.
2. SINR per resource block with maximum-ratio combining; 23 dBm phone, 41 dBm BS,
   5/9 dB noise figure, 3 dB interference margin.
3. Sionna's `OuterLoopLinkAdaptation` picks the MCS from a 5 ms old SINR report and the
   HARQ feedback (10 % BLER target).
4. Sionna's `PHYAbstraction` (EESM effective SINR + BLER tables) decides ACK/NACK; an ACK
   delivers the transport block. Delivered bits per ms become a Mahimahi trace.

| scenario (60 s) | uplink mean | downlink mean | uplink SNR | uplink NACK |
|---|---|---|---|---|
| `near`: pedestrian, 60 m, line of sight | 9.9 Mbit/s | 10.4 Mbit/s | 52.7 dB | 0.7 % |
| `edge`: indoor, 100 m, no line of sight | 1.9 Mbit/s | 4.8 Mbit/s | 2.1 dB | 13.1 % |
| `drive`: car at 30 km/h, 40 m → 540 m | 5.5 Mbit/s (10 → 2) | 8.0 Mbit/s | 16.3 dB | 11.3 % |

![Sionna link traces](figures/fig_sionna_links.png)

**Link level** (`sionna_sim/link_level.py`). To check that the abstraction is credible,
the full 5G NR uplink is simulated bit by bit with Sionna's `PUSCHTransmitter` /
`PUSCHReceiver`: CRC, LDPC coding and rate matching, QAM, OFDM with DMRS pilots,
LS channel estimation, LMMSE detection, LDPC decoding. At 10 % block error rate the
simulated curves with perfect channel knowledge lie within 1 dB of the abstraction for
MCS 4 to 24; real channel estimation costs about another 0.8 dB, which the 3 dB margin
covers.

![PUSCH BLER vs PHY abstraction](figures/fig_sionna_bler.png)

**Experiment E5: the protocol over Sionna links** (16 phones, 3 seeds, 500 ms deadline):

| scenario | queue-aware direct + ML | negotiation + ML | what limits |
|---|---|---|---|
| near (9.9 Mbit/s) | 12.5 % miss, p95 1,058 ms | 19.2 % miss, **p95 1,032 ms**, fallbacks 6.9 % vs 10.6 % | edge compute |
| cell edge (1.9 Mbit/s) | **47.6 % miss** | 56.5 % miss, but **16 kB vs 32 kB** sent per task | uplink |
| driving (10 → 2 Mbit/s) | **27.5 % miss** | 35.8 % miss | uplink, varying |

![E5 results](figures/fig_sionna_results.png)

With a good 5G link the edge is the bottleneck. Among the edge-using policies, negotiation
gives the shortest tail and the fewest fallbacks, but direct submission with the predictor
misses fewer deadlines (12.5 % vs 19.2 %), and always-cloud has a much shorter tail. When the radio link is weak or
changing, a 40 kB image alone needs about 170 ms of uplink, the extra round trip of
negotiation no longer fits, and direct submission misses fewer deadlines. Negotiation
still halves the bytes the phone sends at the cell edge, because a phone that receives
no useful offer never uploads its image. Over these links negotiation brings no clear
gain, which is consistent with the paper's first condition: coordination can pay off only
when the edge, not the uplink, is the bottleneck.

## Code map

| file | content |
|---|---|
| `agentnet/protocol.py` | message types and fields, encoding, byte accounting |
| `agentnet/server.py` | edge/cloud coordinator: queue, offers, atomic commit, cancel, status |
| `agentnet/mobile.py` | mobile agent: monitor / predict / execute, all policies |
| `agentnet/link.py` | cellular link emulator (rate or trace, delay, jitter, loss) |
| `agentnet/predictor.py` | scikit-learn completion-time predictor: training, error metrics |
| `scripts/netem_validate.sh`, `Dockerfile` | tc-netem validation in a Linux container |
| `scripts/make_figures.py` | paper figures and `figures/summary.json` |
| `agentnet/experiment.py` | multi-client trials and sweeps |
| `agentnet/analyze.py` | summary tables and plots |
| `tests/test_protocol.py` | protocol tests |
| `sionna_sim/system_level.py` | NVIDIA Sionna 5G NR system-level link simulation -> Mahimahi traces |
| `sionna_sim/link_level.py` | NVIDIA Sionna 5G NR PUSCH link-level BLER simulation |
| `sionna_sim/trace_format.py` | bits per ms -> Mahimahi trace (stdlib, unit-tested) |
| `scripts/run_sionna_experiments.sh`, `scripts/make_sionna_figures.py` | experiment E5 and its figures |
| `tests/test_sionna_traces.py` | trace conversion tests |
| `paper/sec_sionna.tex`, `paper/refs_sionna.bib` | optional IEEE paper section on the Sionna study |
| `legacy/prototype.py` | first single-client prototype (kept for reference) |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

Code: MIT (see `LICENSE`). The LTE traces in `traces/` come from the
[Mahimahi](https://github.com/ravinet/mahimahi) project and keep their own GPL-3.0 licence
(`traces/MAHIMAHI-COPYING`). The `Sionna-UMi-*` traces are generated by this repo.
NVIDIA Sionna is Apache-2.0 licensed and is not bundled.
