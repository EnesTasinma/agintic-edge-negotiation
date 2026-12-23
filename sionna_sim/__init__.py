"""NVIDIA Sionna simulations of the phone's 5G NR radio link.

system_level.py  UMi channel + link adaptation + PHY abstraction -> link traces
link_level.py    full 5G NR PUSCH transmitter/receiver chain (LDPC, OFDM, DMRS
                 channel estimation) -> BLER curves that validate the abstraction
trace_format.py  bits per ms -> Mahimahi trace (stdlib only, unit-tested)
"""
