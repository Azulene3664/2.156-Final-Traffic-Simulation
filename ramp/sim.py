"""Open single-lane highway with an on-ramp, IDM human drivers and a share of controlled AVs.

The scenario is modelled on the merge network of Kreidieh et al. (ITSC 2018): a main road with a
high inflow and an on-ramp with a small inflow. A merging vehicle forces the vehicle behind it to
brake; in dense traffic this perturbation grows into stop-and-go waves that travel upstream.

Geometry: main road from x = 0 to LENGTH, vehicles merge at MERGE_X. Human drivers use the same
IDM parameters and acceleration noise as on the ring (ring/sim.py). Vehicles are stored front first.
"""
import numpy as np

LENGTH, MERGE_X = 800.0, 600.0
VEH_LEN = 5.0
DT = 0.1
V0, T_HW, A_MAX, B_COMF, S0, DELTA = 30.0, 1.0, 1.0, 1.5, 2.0, 4
NOISE_STD = 0.2
V_RAMP = 20.0                          # speed of a vehicle when it merges (at most)
B_MERGE = 3.0                          # a vehicle merges if the vehicle behind needs to brake at most this hard
AV_ACC_MIN, AV_ACC_MAX = -1.5, 1.0
AV_BRAKE_MAX = 5.0
MEMORY_S = 30.0
FREE_GAP = 200.0                       # gap reported when there is no vehicle ahead
# Realism settings, as on the ring (ring/sim.py); delay_s and obs_noise are applied in ramp/rollout.py
REAL_DEFAULT = dict(delay_s=0.0, obs_noise=0.0, driver_spread=0.0, weak_av=False)


class RampSim:
    def __init__(self, seed, q_main=2000.0, q_ramp=100.0, av_every=0, noise_std=NOISE_STD, real=None):
        """q_main, q_ramp: demand in vehicles/hour. av_every = 10: every 10th main-road vehicle is an AV."""
        self.rng_arr = np.random.default_rng([seed, 1])      # arrivals: identical for every controller
        self.rng = np.random.default_rng([seed, 2])          # driver noise
        self.q_main, self.q_ramp, self.av_every, self.noise_std = q_main / 3600.0, q_ramp / 3600.0, av_every, noise_std
        self.x, self.v = np.zeros(0), np.zeros(0)
        self.av = np.zeros(0, dtype=bool)
        self.avg_v, self.avg_h = np.zeros(0), np.zeros(0)
        self.t_in = np.zeros(0)
        self.t = 0.0
        self.queue_main = self.queue_ramp = 0
        self.n_entered = self.n_merged = self.n_exited = self.n_collisions = 0
        self.travel_times = []
        self.n_cmd = self.n_filtered = self.n_hard_brake = 0
        self.real = dict(REAL_DEFAULT, **(real or {}))
        self.rng_drv = np.random.default_rng([seed, 3])      # driver types: identical for every controller
        self.T_hw, self.a_max = np.zeros(0), np.zeros(0)
        self.av_acc_max, self.av_brake_max = (0.5, 3.0) if self.real["weak_av"] else (AV_ACC_MAX, AV_BRAKE_MAX)

    # ------------------------------------------------------------------ helpers
    def gaps(self):
        g = np.full(len(self.x), FREE_GAP)
        g[1:] = self.x[:-1] - self.x[1:] - VEH_LEN
        return g

    def lead_speeds(self):
        vl = self.v.copy()
        vl[1:] = self.v[:-1]
        return vl

    def _insert(self, j, x, v, av):
        self.x, self.v = np.insert(self.x, j, x), np.insert(self.v, j, v)
        self.av = np.insert(self.av, j, av)
        self.avg_v, self.avg_h = np.insert(self.avg_v, j, v), np.insert(self.avg_h, j, 20.0)
        self.t_in = np.insert(self.t_in, j, self.t)
        sp = self.real["driver_spread"]
        f_T, f_a = (1 + sp * self.rng_drv.uniform(-1, 1, 2)) if sp > 0 else (1.0, 1.0)
        self.T_hw, self.a_max = np.insert(self.T_hw, j, T_HW * f_T), np.insert(self.a_max, j, A_MAX * f_a)

    # ------------------------------------------------------------------ one time step
    def step(self, av_cmd=None, tau=DT):
        """av_cmd: array with one acceleration command per vehicle (used for AVs only), or None."""
        n = len(self.x)
        if n:
            h, vl = self.gaps(), self.lead_speeds()
            s_star = S0 + np.maximum(0.0, self.v * self.T_hw + self.v * (self.v - vl) / (2 * np.sqrt(self.a_max * B_COMF)))
            acc = self.a_max * (1 - (self.v / V0) ** DELTA - (s_star / np.maximum(h, 0.01)) ** 2)
            acc = np.clip(acc + self.rng.normal(0.0, self.noise_std, n), -6.0, self.a_max + 0.5)
            if av_cmd is not None and self.av.any():
                i = np.nonzero(self.av)[0]
                b = self.av_brake_max
                v_safe = -b * tau + np.sqrt((b * tau) ** 2 + vl[i] ** 2 + 2 * b * np.maximum(h[i] - 1.0, 0.0))
                a = np.clip(np.minimum(av_cmd[i], (v_safe - self.v[i]) / tau), -b, self.av_acc_max)
                self.n_cmd += len(i)
                self.n_filtered += int((a < av_cmd[i] - 1e-6).sum())
                self.n_hard_brake += int((a < AV_ACC_MIN - 1e-6).sum())
                acc[i] = a
            self.v = np.maximum(self.v + acc * DT, 0.0)
            self.x = self.x + self.v * DT
            g = self.gaps()
            self.n_collisions += int((g <= 0.0).sum())
            k = DT / MEMORY_S
            self.avg_v += k * (self.v - self.avg_v)
            self.avg_h += k * (np.minimum(g, FREE_GAP) - self.avg_h)
            out = self.x > LENGTH
            if out.any():
                self.n_exited += int(out.sum())
                self.travel_times.extend((self.t - self.t_in[out]).tolist())
                keep = ~out
                self.x, self.v, self.av = self.x[keep], self.v[keep], self.av[keep]
                self.avg_v, self.avg_h, self.t_in = self.avg_v[keep], self.avg_h[keep], self.t_in[keep]
                self.T_hw, self.a_max = self.T_hw[keep], self.a_max[keep]
        self.t += DT

        # main-road inflow: a waiting vehicle enters as soon as there is room, at a speed it can keep
        self.queue_main += self.rng_arr.poisson(self.q_main * DT)
        if self.queue_main:
            gap = self.x[-1] - VEH_LEN if len(self.x) else FREE_GAP
            v_in = min(V0, self.v[-1]) if len(self.x) else V0      # enter at the speed of the vehicle ahead ...
            if gap >= S0 + v_in * T_HW:                             # ... once the gap is a safe following distance
                self.n_entered += 1
                is_av = self.av_every > 0 and self.n_entered % self.av_every == 0
                self._insert(len(self.x), 0.0, v_in, is_av)
                self.queue_main -= 1

        # on-ramp: a waiting vehicle merges when the gap in front and behind is large enough
        self.queue_ramp += self.rng_arr.poisson(self.q_ramp * DT)
        if self.queue_ramp:
            j = int((self.x > MERGE_X).sum())
            front = self.x[j - 1] - VEH_LEN - MERGE_X if j > 0 else FREE_GAP
            if front >= S0:
                v_r = min(V_RAMP, np.sqrt(self.v[j - 1] ** 2 + 2 * B_MERGE * (front - S0))) if j > 0 else V_RAMP
                back = MERGE_X - VEH_LEN - self.x[j] if j < len(self.x) else FREE_GAP
                need = S0 + (max(self.v[j] ** 2 - v_r ** 2, 0.0) / (2 * B_MERGE) if j < len(self.x) else 0.0)
                if back >= need:
                    self._insert(j, MERGE_X, v_r, False)
                    self.n_merged += 1
                    self.queue_ramp -= 1
