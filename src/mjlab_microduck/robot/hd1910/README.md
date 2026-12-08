# HD-1910 BAM M6 Parameters

Two public Apache-2.0 BAM M6 parameter sets for Feetech HD-1910 (7.4 V, `P = 5`, no D):

| File | Source | License | Original SHA-256 |
|---|---|---|---|
| `feetech_hd1910_m6_raw.json` | [ftservo/ftservo-bam](https://gitee.com/ftservo/ftservo-bam) `bam/params/feetech_hd1910_7_4V/m6.json` | Apache-2.0 | `81a441fb921130bcc9bcfbd9ee0c77e3c38d9ab758bc7e0559fb029c436355ba` |
| `feetech_hd1910_m6.json` | Adapted from `feetech_hd1910_m6_raw.json` for Rhoban BAM `sts3215` (see below) | Apache-2.0 | derived from above |
| `luwu_1910_m6.json` | [LuwuDynamics/xgoduck_rl](https://github.com/LuwuDynamics/xgoduck_rl) (`326d77a1122870bdefa2c36403937502c958e69c`) `src/mjlab_microduck/robot/xgoduck/params/1910_m6.json` | Apache-2.0 | `ef2d51adfb1cc0831b9b02ca19aa9176fceecdf725148d084378d7d9a64afceb` |

## Rhoban BAM Adaptation for `feetech_hd1910_m6.json`

The locked upstream [Rhoban/BAM](https://github.com/Rhoban/bam) package implements the Feetech controller under `sts3215` (`error_gain = 0.166`, default `max_velocity ≈ 5.2 rad/s`), whereas Feetech's `HD1910Actuator` uses pure P control (`0.163 * P * error`, no velocity ramp). Per `fanhao375/microduck-replica` (`docs/HD-1910-M6参数来源.md`), `feetech_hd1910_m6.json` applies three fields on top of `feetech_hd1910_m6_raw.json` while keeping all fitted motor/friction values identical:

- `"actuator": "sts3215"` (matches Rhoban BAM's registered Feetech actuator)
- `"error_gain_ratio": 0.163 / 0.166` (`0.9819277108433735`, exact `0.163` duty/rad/P conversion)
- `"max_velocity": 100.0` (relaxes the STS3215 target-slew clamp)
