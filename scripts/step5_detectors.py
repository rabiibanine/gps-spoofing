"""Step 5: D1 (NIS) vs D2 (CUSUM) at the SAME false-alarm rate."""

from dataclasses import replace

from gps_spoofing.config import Config, ExperimentConfig
from gps_spoofing.detectors import score_cusum, score_nis
from gps_spoofing.metrics import calibrate_threshold, evaluate
from gps_spoofing.simulation import run_simulation

exp = ExperimentConfig()
base = Config(control_from_estimate=True)
detectors = {"D1 NIS": score_nis, "D2 CUSUM": lambda o: score_cusum(o, exp.kappa)}

# 1. calibrate each threshold on clean runs (seeds never used for testing)
clean = [
    run_simulation(replace(base, attack_type="none", seed=exp.calib_seed_start + s))
    for s in range(exp.n_calib)
]
thr = {
    name: calibrate_threshold([f(o) for o in clean], exp.target_fa, exp.alarm_k)
    for name, f in detectors.items()
}
print(f"thresholds for {exp.target_fa:.0%} false alarms per clean run:")
for name, t in thr.items():
    print(f"  {name:<9} {t:.2f}")

# 2. evaluate on attacked runs
print(
    f"\n{'ramp':>6} {'detector':<10}{'detected':>10}{'median delay':>14}{'true dev. at alarm':>20}"
)
for rate in exp.ramp_rates:
    runs = [
        run_simulation(
            replace(
                base, attack_type="ramp", ramp_rate=rate, seed=exp.test_seed_start + s
            )
        )
        for s in range(exp.n_test)
    ]
    for name, f in detectors.items():
        res = evaluate(
            runs,
            [f(o) for o in runs],
            thr[name],
            base.attack_start,
            base.dt,
            exp.alarm_k,
        )
        print(
            f"{rate:>5} {name:<10}{res['rate']:>9.0%}{res['median_delay']:>12.1f} s{res['mean_dev']:>17.1f} m"
        )
