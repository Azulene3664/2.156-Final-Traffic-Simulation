"""Two-lane highway with an on-ramp: IDM human drivers, optional lane changing, and a share of AVs.

Extension of ramp/sim.py. Geometry: main road from x = 0 to LENGTH with two lanes,
lane 0 = right lane (the on-ramp merges into it at MERGE_X), lane 1 = left lane.
Vehicles are stored in plain arrays in no particular order (use neighbours() to find leaders / followers).

Human drivers: IDM car following (same parameters and noise as ramp/ and ring/).
Lane changing of humans: MOBIL (confirmed) - switch it off with lane_change=None.
AVs never change lane in this version (av_lane_change=False); they only control their acceleration.
"""
import math

import numpy as np

LENGTH, MERGE_X = 800.0, 600.0
N_LANES = 2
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

# MOBIL lane change (Treiber & Kesting)
LC_EVERY = 5                           # a lane change is considered every 0.5 s
LC_COOLDOWN = 5.0                      # s between two lane changes of the same vehicle
MOBIL_P = 0.2                          # politeness: weight of the advantage / disadvantage of the other drivers
MOBIL_B_SAFE = 4.0                     # the new follower must not have to brake harder than this
MOBIL_A_TH = 0.2                       # m/s^2, minimum advantage that triggers a change
MOBIL_BIAS = 0.0                       # m/s^2, > 0 favours the right lane


def idm(v, v_lead, gap):
    s_star = S0 + np.maximum(0.0, v * T_HW + v * (v - v_lead) / (2 * np.sqrt(A_MAX * B_COMF)))
    return A_MAX * (1 - (v / V0) ** DELTA - (s_star / np.maximum(gap, 0.01)) ** 2)


_TWO_SQRT_AB = 2 * math.sqrt(A_MAX * B_COMF)


def idm_scalar(v, v_lead, gap):
    """Same formula as idm() for plain Python floats (much faster than numpy on single numbers)."""
    s_star = S0 + max(0.0, v * T_HW + v * (v - v_lead) / _TWO_SQRT_AB)
    return A_MAX * (1 - (v / V0) ** DELTA - (s_star / max(gap, 0.01)) ** 2)


class TwoLaneSim:
    def __init__(self, seed, q_main=2000.0, q_ramp=600.0, av_every=0, lane_change="mobil", av_lane_change=False,
                 noise_std=NOISE_STD):
        """q_main: demand per main-road lane, q_ramp: demand of the on-ramp (veh/h).
        av_every = 10: every 10th vehicle entering the main road (either lane) is an AV."""
        self.rng_arr = np.random.default_rng([seed, 1])      # arrivals: identical for every controller
        self.rng = np.random.default_rng([seed, 2])          # driver noise
        self.rng_lc = np.random.default_rng([seed, 3])       # order in which lane changes are considered
        self.q_main, self.q_ramp, self.av_every, self.noise_std = q_main / 3600.0, q_ramp / 3600.0, av_every, noise_std
        self.lane_change, self.av_lane_change = lane_change, av_lane_change
        self.x, self.v = np.zeros(0), np.zeros(0)
        self.lane = np.zeros(0, dtype=int)
        self.av = np.zeros(0, dtype=bool)
        self.id = np.zeros(0, dtype=int)                      # unique, never reused
        self.avg_v, self.avg_h = np.zeros(0), np.zeros(0)
        self.t_in, self.cool = np.zeros(0), np.zeros(0)
        self.t, self.k, self.next_id = 0.0, 0, 0
        self.queue_main = [0] * N_LANES
        self.queue_ramp = 0
        self.n_entered = self.n_merged = self.n_exited = self.n_collisions = self.n_lane_changes = 0
        self.travel_times = []
        self.n_cmd = self.n_filtered = self.n_hard_brake = 0

    # ------------------------------------------------------------------ neighbours
    def neighbours(self):
        """Index (or -1) of the leader / follower of every vehicle in its own lane ('lead', 'foll') and in the
        other lane ('lead_o', 'foll_o': the vehicles it would have in front of / behind it after a lane change)."""
        n = len(self.x)
        out = {k: np.full(n, -1, dtype=int) for k in ("lead", "foll", "lead_o", "foll_o")}
        by_lane = []
        for l in range(N_LANES):
            idx = np.nonzero(self.lane == l)[0]
            idx = idx[np.argsort(self.x[idx])]               # rear to front
            by_lane.append(idx)
            if len(idx) > 1:
                out["lead"][idx[:-1]] = idx[1:]
                out["foll"][idx[1:]] = idx[:-1]
        for l in range(N_LANES):
            idx, oth = np.nonzero(self.lane == l)[0], by_lane[1 - l]
            if len(idx) and len(oth):
                pos = np.searchsorted(self.x[oth], self.x[idx], side="right")
                ok = pos < len(oth)
                out["lead_o"][idx[ok]] = oth[pos[ok]]
                ok = pos > 0
                out["foll_o"][idx[ok]] = oth[pos[ok] - 1]
        return out

    def leaders(self):
        """Only the leader in the own lane (what step() needs); same result as neighbours()["lead"], but cheaper."""
        lead = np.full(len(self.x), -1, dtype=int)
        for l in range(N_LANES):
            idx = np.nonzero(self.lane == l)[0]
            idx = idx[np.argsort(self.x[idx])]
            if len(idx) > 1:
                lead[idx[:-1]] = idx[1:]
        return lead

    def gap_ahead(self, rear, front):
        """Bumper-to-bumper gap between vehicle rear and the vehicle front (arrays; front = -1: nobody there)."""
        rear, front = np.asarray(rear), np.asarray(front)
        f = np.maximum(front, 0)
        return np.where(front >= 0, self.x[f] - self.x[rear] - VEH_LEN, FREE_GAP)

    def neighbour_table(self):
        """Raw information every vehicle could broadcast or observe about its surroundings (one row per vehicle).
        For the four neighbours lead / foll (own lane) and lead_o / foll_o (other lane):
        gap [m], relative speed (neighbour minus own) [m/s] and whether the neighbour is an AV. Missing neighbour:
        gap = FREE_GAP, relative speed = 0, is_av = False. Rows of other AVs can be looked up by index."""
        nb = self.neighbours()
        n = len(self.x)
        tab = dict(x=self.x.copy(), v=self.v.copy(), lane=self.lane.copy(), is_av=self.av.copy(), id=self.id.copy())
        idx = np.arange(n)
        for name in ("lead", "foll", "lead_o", "foll_o"):
            j, has = nb[name], nb[name] >= 0
            jj = np.maximum(j, 0)
            if name.startswith("lead"):
                gap = self.gap_ahead(idx, j)
            else:
                gap = np.where(has, self.x - self.x[jj] - VEH_LEN, FREE_GAP)
            tab[f"{name}_gap"] = gap
            tab[f"{name}_dv"] = np.where(has, self.v[jj] - self.v, 0.0)
            tab[f"{name}_is_av"] = has & self.av[jj]
        return tab

    # ------------------------------------------------------------------ helpers
    def _add(self, x, v, lane, av):
        self.x, self.v = np.append(self.x, x), np.append(self.v, v)
        self.lane, self.av = np.append(self.lane, lane), np.append(self.av, av)
        self.id = np.append(self.id, self.next_id)
        self.next_id += 1
        self.avg_v, self.avg_h = np.append(self.avg_v, v), np.append(self.avg_h, 20.0)
        self.t_in, self.cool = np.append(self.t_in, self.t), np.append(self.cool, 0.0)

    def _remove(self, keep):
        for name in ("x", "v", "lane", "av", "id", "avg_v", "avg_h", "t_in", "cool"):
            setattr(self, name, getattr(self, name)[keep])

    @staticmethod
    def _acc_with_leader(xs, vs, f, lead):
        """IDM acceleration vehicle f would have behind vehicle lead (-1: free road). Without noise. xs, vs: Python lists."""
        if f < 0:
            return 0.0
        if lead < 0:
            return idm_scalar(vs[f], vs[f], FREE_GAP)
        return idm_scalar(vs[f], vs[lead], xs[lead] - xs[f] - VEH_LEN)

    # ------------------------------------------------------------------ lane change (MOBIL)
    def _mobil(self):
        n = len(self.x)
        if n < 2:
            return
        nb = self.neighbours()
        xs, vs, cool, av, lane = self.x.tolist(), self.v.tolist(), self.cool.tolist(), self.av.tolist(), self.lane.tolist()
        acc = self._acc_with_leader
        for i in self.rng_lc.permutation(n).tolist():        # x, v do not change here; every vehicle is visited once
            if cool[i] > 0 or (av[i] and not self.av_lane_change):
                continue
            li, fi, ln, fn = int(nb["lead"][i]), int(nb["foll"][i]), int(nb["lead_o"][i]), int(nb["foll_o"][i])
            gap_f = xs[ln] - xs[i] - VEH_LEN if ln >= 0 else FREE_GAP
            gap_b = xs[i] - xs[fn] - VEH_LEN if fn >= 0 else FREE_GAP
            if gap_f <= 0.0 or gap_b <= 0.0:                 # no room next to the vehicle
                continue
            a_c, a_c_new = acc(xs, vs, i, li), acc(xs, vs, i, ln)
            a_n, a_n_new = acc(xs, vs, fn, ln), acc(xs, vs, fn, i)
            a_o, a_o_new = acc(xs, vs, fi, i), acc(xs, vs, fi, li)
            if a_n_new < -MOBIL_B_SAFE or a_c_new < -MOBIL_B_SAFE:
                continue
            target = 1 - lane[i]
            gain = a_c_new - a_c + MOBIL_P * ((a_n_new - a_n) + (a_o_new - a_o)) + (MOBIL_BIAS if target == 0 else -MOBIL_BIAS)
            if gain > MOBIL_A_TH:
                self.lane[i] = target
                lane[i] = target
                self.cool[i] = LC_COOLDOWN
                cool[i] = LC_COOLDOWN
                self.n_lane_changes += 1
                nb = self.neighbours()

    # ------------------------------------------------------------------ one time step
    def step(self, av_cmd=None, tau=DT):
        """av_cmd: array with one acceleration command per vehicle (used for AVs only), or None."""
        n = len(self.x)
        if n:
            lead = self.leaders()
            vl = np.where(lead >= 0, self.v[np.maximum(lead, 0)], self.v)
            h = self.gap_ahead(np.arange(n), lead)
            acc = idm(self.v, vl, h)
            acc = np.clip(acc + self.rng.normal(0.0, self.noise_std, n), -6.0, A_MAX + 0.5)
            if av_cmd is not None and self.av.any():
                i = np.nonzero(self.av)[0]
                b = AV_BRAKE_MAX
                v_safe = -b * tau + np.sqrt((b * tau) ** 2 + vl[i] ** 2 + 2 * b * np.maximum(h[i] - 1.0, 0.0))
                a = np.clip(np.minimum(av_cmd[i], (v_safe - self.v[i]) / tau), -b, AV_ACC_MAX)
                self.n_cmd += len(i)
                self.n_filtered += int((a < av_cmd[i] - 1e-6).sum())
                self.n_hard_brake += int((a < AV_ACC_MIN - 1e-6).sum())
                acc[i] = a
            self.v = np.maximum(self.v + acc * DT, 0.0)
            self.x = self.x + self.v * DT
            self.cool = np.maximum(self.cool - DT, 0.0)
            lead = self.leaders()
            g = self.gap_ahead(np.arange(n), lead)
            self.n_collisions += int(((g <= 0.0) & (lead >= 0)).sum())
            k = DT / MEMORY_S
            self.avg_v += k * (self.v - self.avg_v)
            self.avg_h += k * (np.minimum(g, FREE_GAP) - self.avg_h)
            out = self.x > LENGTH
            if out.any():
                self.n_exited += int(out.sum())
                self.travel_times.extend((self.t - self.t_in[out]).tolist())
                self._remove(~out)
            if self.lane_change == "mobil" and self.k % LC_EVERY == 0:
                self._mobil()
        self.t += DT
        self.k += 1

        # main-road inflow, per lane: a waiting vehicle enters as soon as there is room, at a speed it can keep
        for l in range(N_LANES):
            self.queue_main[l] += self.rng_arr.poisson(self.q_main * DT)
            if self.queue_main[l]:
                idx = np.nonzero(self.lane == l)[0]
                if len(idx):
                    j = idx[np.argmin(self.x[idx])]
                    gap, v_in = self.x[j] - VEH_LEN, min(V0, self.v[j])
                else:
                    gap, v_in = FREE_GAP, V0
                if gap >= S0 + v_in * T_HW:
                    self.n_entered += 1
                    self._add(0.0, v_in, l, self.av_every > 0 and self.n_entered % self.av_every == 0)
                    self.queue_main[l] -= 1

        # on-ramp: a waiting vehicle merges into lane 0 when the gap in front and behind is large enough
        self.queue_ramp += self.rng_arr.poisson(self.q_ramp * DT)
        if self.queue_ramp:
            l0 = np.nonzero(self.lane == 0)[0]
            ahead, behind = l0[self.x[l0] > MERGE_X], l0[self.x[l0] <= MERGE_X]
            f = ahead[np.argmin(self.x[ahead])] if len(ahead) else -1
            b = behind[np.argmax(self.x[behind])] if len(behind) else -1
            front = self.x[f] - VEH_LEN - MERGE_X if f >= 0 else FREE_GAP
            if front >= S0:
                v_r = min(V_RAMP, np.sqrt(self.v[f] ** 2 + 2 * B_MERGE * (front - S0))) if f >= 0 else V_RAMP
                back = MERGE_X - VEH_LEN - self.x[b] if b >= 0 else FREE_GAP
                need = S0 + (max(self.v[b] ** 2 - v_r ** 2, 0.0) / (2 * B_MERGE) if b >= 0 else 0.0)
                if back >= need:
                    self._add(MERGE_X, v_r, 0, False)
                    self.n_merged += 1
                    self.queue_ramp -= 1
