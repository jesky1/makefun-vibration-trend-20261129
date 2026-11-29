# makefun-vibration-trend-20261129

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/jesky1/makefun-vibration-trend-20261129/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/jesky1/makefun-vibration-trend-20261129/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation: given a sensor's amplitude readings over time (irregular sampling, inactive periods logging low floor readings, restart transients, isolated glitches, daily/weekly cycles and heavy-tail correlated noise), classify each series as a sustained rise, a stable step, a spike with recovery, no change, or insufficient data, and estimate the onset time of any change to within 4 days. Pure Python 3 stdlib, no network, deterministic.

Method: work in log10 amplitude; split off low floor readings logged while the sensor is inactive (largest log-gap, guarded so a real low plateau or a sampling gap inside a rise is not mistaken for floor); drop isolated glitches; then work on time-binned medians of the clean active readings. A changepoint scan plus a peak/recovery test separates spikes from steps and rises; a step is a concentrated jump that stays flat, a rise is fitted by a constant-then-rising model (log-linear and value-linear post-fits, better model wins) with the onset refined by extrapolating the post trend back to the pre-rise level. The brief's rules A, B and C decide insufficient data.

On the kit's 8 public dev examples it scores 8/8 (labels and onsets within tolerance).

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=ffhnz5an&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
