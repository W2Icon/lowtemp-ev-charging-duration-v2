"""Preprocessing pipeline.

Steps in dependency order:
  clean     data_cleaning.py        data1/*_charge.csv -> data1/*_charge_clean.csv
  tier      tier_classification.py  -> tier_classification.csv
  capacity  capacity_estimation.py  -> segment_temperature.csv, capacity_*.csv

    python main.py --steps clean,tier,capacity
"""
from __future__ import annotations

import argparse
import time

import data_cleaning
import tier_classification
import capacity_estimation

STEPS = {
    'clean':    lambda a: data_cleaning.main(),
    'tier':     lambda a: tier_classification.main(),
    'capacity': lambda a: capacity_estimation.main(),
}


def main():
    ap = argparse.ArgumentParser(description='Preprocessing pipeline')
    ap.add_argument('--steps', default='clean,tier,capacity',
                    help='comma-separated steps (clean,tier,capacity), run in dependency order')
    a = ap.parse_args()
    for name in [s.strip() for s in a.steps.split(',')]:
        if name not in STEPS:
            raise SystemExit(f'unknown step: {name} (choose from {", ".join(STEPS)})')
        print(f'\n{"═"*24} step {name} {"═"*24}')
        t0 = time.time()
        STEPS[name](a)
        print(f'── step {name} done ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
