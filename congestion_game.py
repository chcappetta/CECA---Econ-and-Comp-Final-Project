"""Two-player congestion-control game: TCP Reno vs. TCP Vegas under three router mechanisms.

Two senders share one bottleneck link. Each sender (player) picks a congestion-control
algorithm, Reno or Vegas. The router applies one of three mechanisms:

  fifo     No mechanism. One shared drop-tail queue: whoever pushes hardest gets the most.
  fq       Fair queuing. Each sender gets its own queue, served in turn; when the buffer is
           full the router drops from the longest queue.
  auction  Second-price bandwidth auction. Every round trip the router sells the link's
           slots. Each sender bids its value for that round and asks for its window;
           the higher bid is served first. The winner pays the value it displaced
           from the other sender, and only for slots it actually used.

Loss and delay are caused by congestion: packets queue when the senders send faster
than the link drains, and they are dropped when the buffer is full.

Running the script plays every pairing under every mechanism over many seeds, prints
the payoff matrices and their Nash equilibria, and writes the results into
congestion_report.html (between the DATA markers) so the page shows this exact run.
"""

import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from datetime import datetime
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from statistics import mean, stdev


ALGORITHMS = ("reno", "vegas")
MECHANISMS = ("fifo", "fq", "auction")
PAIRINGS = (("reno", "reno"), ("reno", "vegas"), ("vegas", "vegas"))
DELAY_WEIGHT = 0.25  # default kappa: how much a player dislikes queueing delay
BUFFER_SWEEP = (5, 10, 20, 40, 80, 120)


@dataclass(frozen=True)
class Config:
    ticks: int = 20000        # simulated time; the link sends one packet per tick
    warmup: int = 2000        # ticks ignored before measuring (start-up behaviour)
    base_rtt: int = 40        # propagation round trip in ticks, with an empty queue
    buffer: int = 40          # router buffer in packets (here = one round trip of data)
    jitter: int = 2           # random extra one-way delay, 0..jitter ticks
    value_low: float = 0.5    # each sender's value per delivered packet is redrawn
    value_high: float = 1.5   #   every round trip, uniformly between these bounds
    vegas_alpha: float = 2.0  # Vegas grows while fewer than alpha of its packets queue
    vegas_beta: float = 4.0   # Vegas shrinks while more than beta of its packets queue
    vegas_gamma: float = 1.0  # Vegas leaves slow start once gamma packets queue
    max_burst: int = 2        # most packets one sender can emit in one tick


class Flow:
    """One sender's congestion-control state."""

    def __init__(self, algorithm):
        self.algorithm = algorithm
        self.cwnd = 2.0           # congestion window: packets allowed in flight
        self.ssthresh = math.inf  # Reno: slow-start threshold
        self.slow_start = True    # Vegas: still doubling its window each round trip
        self.inflight = 0
        self.recover = -1         # losses of packets sent at or before this tick are ignored
        self.base_rtt = math.inf  # Vegas: smallest round trip seen (no queueing)
        self.round_rtt = math.inf  # Vegas: smallest round trip in the current round
        self.round_start = 0

    def on_ack(self, now, sent_at, cfg):
        self.inflight -= 1
        if self.algorithm == "reno":
            # Additive increase: +1 per ack in slow start, +1 per window afterwards.
            self.cwnd += 1.0 if self.cwnd < self.ssthresh else 1.0 / self.cwnd
            return

        rtt = now - sent_at
        self.base_rtt = min(self.base_rtt, rtt)
        self.round_rtt = min(self.round_rtt, rtt)
        if self.slow_start:
            self.cwnd += 1.0
        if sent_at < self.round_start:
            return
        # Once per round trip: estimate how many of our packets sit in the queue.
        queued = self.cwnd * (1.0 - self.base_rtt / self.round_rtt)
        if self.slow_start:
            if queued > cfg.vegas_gamma:
                self.cwnd = self.cwnd * self.base_rtt / self.round_rtt + cfg.vegas_alpha
                self.slow_start = False
        elif queued < cfg.vegas_alpha:
            self.cwnd += 1.0
        elif queued > cfg.vegas_beta:
            self.cwnd -= 1.0
        self.cwnd = max(2.0, self.cwnd)
        self.round_start = now
        self.round_rtt = math.inf

    def on_loss(self, now, sent_at):
        self.inflight -= 1
        if sent_at <= self.recover:
            return  # this window was already cut
        if self.algorithm == "reno":
            self.ssthresh = max(self.cwnd / 2.0, 2.0)  # multiplicative decrease
            self.cwnd = self.ssthresh
        else:
            self.cwnd = max(2.0, self.cwnd * 0.75)
            self.slow_start = False
        self.recover = now


class Router:
    """The bottleneck. Admits arriving packets, then sends one packet per tick."""

    def __init__(self, mechanism, cfg):
        self.mechanism = mechanism
        self.cfg = cfg
        self.fifo = deque()
        self.queues = (deque(), deque())
        self.turn = 0
        self.allowance = [0, 0]
        self.spare = 0
        self.used = [0, 0]

    def length(self, flow=None):
        if self.mechanism == "fq":
            return len(self.queues[flow]) if flow is not None else sum(map(len, self.queues))
        if flow is None:
            return len(self.fifo)
        return sum(1 for packet in self.fifo if packet[0] == flow)

    def admit(self, packet):
        """Returns the packets dropped (possibly the arriving one)."""
        flow = packet[0]
        if self.mechanism == "fq":
            if self.length() < self.cfg.buffer:
                self.queues[flow].append(packet)
                return []
            longest = max((0, 1), key=lambda f: (len(self.queues[f]), f == flow))
            if longest == flow:
                return [packet]
            self.queues[flow].append(packet)
            return [self.queues[longest].pop()]  # push out the hog's newest packet

        if self.mechanism == "auction":
            if self.allowance[flow] > 0:
                self.allowance[flow] -= 1
                self.used[flow] += 1
            elif self.spare > 0:
                self.spare -= 1
            else:
                return [packet]  # beyond what it bought and nothing spare: policed
        if len(self.fifo) >= self.cfg.buffer:
            return [packet]
        self.fifo.append(packet)
        return []

    def serve(self):
        if self.mechanism != "fq":
            return self.fifo.popleft() if self.fifo else None
        for _ in range(2):
            queue = self.queues[self.turn]
            self.turn ^= 1
            if queue:
                return queue.popleft()
        return None

    def queue_picture(self):
        if self.mechanism == "fq":
            return [len(self.queues[0]), len(self.queues[1])]
        return "".join(str(packet[0]) for packet in self.fifo)


def run(pairing, mechanism, cfg, seed, trace_every=0):
    """Simulates one match. Returns per-sender results, and a trace if asked."""
    noise = Random(f"{seed}:noise:{mechanism}:{pairing}")
    values = Random(f"{seed}:values")  # same value draws under every mechanism
    flows = [Flow(algorithm) for algorithm in pairing]
    router = Router(mechanism, cfg)
    one_way = cfg.base_rtt // 2
    horizon = cfg.ticks + cfg.base_rtt + cfg.jitter + 2
    arrivals = [[] for _ in range(horizon)]
    acks = [[] for _ in range(horizon)]
    losses = [[] for _ in range(horizon)]
    start = [noise.randrange(0, cfg.base_rtt * 5) for _ in flows]

    stats = [dict(sent=0, delivered=0, dropped=0, value=0.0, paid=0.0, wait=0) for _ in flows]
    epoch_value = [1.0, 1.0]
    demand = [0, 0]
    allocation = [0, 0]
    trace = None
    if trace_every:
        trace = dict(every=trace_every, cwnd=[], queue=[], sent=[], delivered=[], dropped=[],
                     winner=[], allocation=[], price=[])
        since = dict(sent=[0, 0], delivered=[0, 0], dropped=[0, 0])

    def drop(packet, now):
        flow = packet[0]
        losses[min(now + one_way, horizon - 1)].append(packet)
        if now >= cfg.warmup:
            stats[flow]["dropped"] += 1
        if trace:
            since["dropped"][flow] += 1

    for now in range(cfg.ticks):
        measuring = now >= cfg.warmup

        if now % cfg.base_rtt == 0:
            # A new round trip: values change; the auction settles and reruns.
            if mechanism == "auction" and now:
                for me in (0, 1):
                    other = 1 - me
                    displaced = min(demand[other], cfg.base_rtt) - allocation[other]
                    bill = epoch_value[other] * max(0, min(displaced, router.used[me]))
                    if measuring:
                        stats[me]["paid"] += bill
            epoch_value = [values.uniform(cfg.value_low, cfg.value_high) for _ in flows]
            if mechanism == "auction":
                demand = [max(1, int(flow.cwnd)) for flow in flows]
                order = sorted((0, 1), key=lambda f: (-epoch_value[f], noise.random()))
                left = cfg.base_rtt
                for f in order:
                    allocation[f] = min(demand[f], left)
                    left -= allocation[f]
                router.allowance = allocation[:]
                router.spare = left
                router.used = [0, 0]
                if trace:
                    trace["winner"].append(order[0])
                    trace["allocation"].append(allocation[:])

        for packet in arrivals[now]:
            for lost in router.admit(packet):
                drop(lost, now)

        packet = router.serve()
        if packet is not None:
            flow, sent_at, arrived_at = packet
            acks[min(now + one_way, horizon - 1)].append((flow, sent_at))
            if measuring:
                stats[flow]["delivered"] += 1
                stats[flow]["value"] += epoch_value[flow]
                stats[flow]["wait"] += now - arrived_at
            if trace:
                since["delivered"][flow] += 1

        for flow, sent_at in acks[now]:
            flows[flow].on_ack(now, sent_at, cfg)
        for flow, sent_at, _ in losses[now]:
            flows[flow].on_loss(now, sent_at)

        for index, sender in enumerate(flows):
            if now < start[index]:
                continue
            burst = 0
            while sender.inflight < int(sender.cwnd) and burst < cfg.max_burst:
                arrive = now + one_way + noise.randint(0, cfg.jitter)
                if arrive < horizon:
                    arrivals[arrive].append((index, now, arrive))
                sender.inflight += 1
                burst += 1
                if measuring:
                    stats[index]["sent"] += 1
                if trace:
                    since["sent"][index] += 1

        if trace and now % trace_every == trace_every - 1:
            trace["cwnd"].append([round(f.cwnd, 1) for f in flows])
            trace["queue"].append(router.queue_picture())
            for key in ("sent", "delivered", "dropped"):
                trace[key].append(since[key])
                since[key] = [0, 0]

    span = cfg.ticks - cfg.warmup
    results = []
    for flow, s in zip(flows, stats):
        results.append(dict(
            algorithm=flow.algorithm,
            throughput=s["delivered"] / span,               # share of the link's capacity
            value=s["value"] / span,                        # value received per tick
            paid=s["paid"] / span,                          # auction payments per tick
            delay=(s["wait"] / s["delivered"] / cfg.base_rtt) if s["delivered"] else 0.0,
            loss=s["dropped"] / s["sent"] if s["sent"] else 0.0,
        ))
    return results, trace


def payoff(result, delay_weight=DELAY_WEIGHT):
    """A sender's payoff: value received, minus payments, minus a cost for waiting."""
    return result["value"] - result["paid"] - delay_weight * result["delay"]


def jain(a, b):
    """Jain's fairness index for two throughputs: 1 is an even split, 0.5 is all-or-nothing."""
    return (a + b) ** 2 / (2 * (a * a + b * b)) if a + b else 1.0


def summarize_cell(samples):
    """Mean and standard error of each measured quantity across seeds."""
    keys = samples[0].keys()
    out = {}
    for key in keys:
        column = [sample[key] for sample in samples]
        out[key] = mean(column)
        out[key + "_se"] = stdev(column) / math.sqrt(len(column)) if len(column) > 1 else 0.0
    return out


def _play(job):
    """One match, in a worker process. Top-level so it can be sent to other processes."""
    pairing, mechanism, cfg, seed, trace_every = job
    return run(pairing, mechanism, cfg, seed, trace_every)


def play_all(cfg, seeds, keep_seeds=False, pool=None):
    """Every mechanism x pairing x seed. Returns per-pairing results for each sender.

    Matches are independent, so with a process pool they run in parallel. Each match
    seeds its own random numbers, so the results are identical either way.

    With keep_seeds, each cell also lists, per seed, the two senders' net value and
    delay, so the page can recompute every seed's equilibrium for any delay weight.
    """
    jobs = [(pairing, mechanism, cfg, seed, 0)
            for mechanism in MECHANISMS for pairing in PAIRINGS for seed in seeds]
    outputs = iter(pool.map(_play, jobs, chunksize=2) if pool else map(_play, jobs))
    table = {}
    for mechanism in MECHANISMS:
        table[mechanism] = {}
        for pairing in PAIRINGS:
            per_seed = []
            for seed in seeds:
                results, _ = next(outputs)
                a, b = results
                per_seed.append(dict(
                    a_value=a["value"], a_paid=a["paid"], a_delay=a["delay"],
                    a_throughput=a["throughput"], a_loss=a["loss"],
                    b_value=b["value"], b_paid=b["paid"], b_delay=b["delay"],
                    b_throughput=b["throughput"], b_loss=b["loss"],
                    utilization=a["throughput"] + b["throughput"],
                    fairness=jain(a["throughput"], b["throughput"]),
                    mean_delay=(a["delay"] * a["throughput"] + b["delay"] * b["throughput"])
                    / max(a["throughput"] + b["throughput"], 1e-9),
                    total_value=a["value"] + b["value"],
                    revenue=a["paid"] + b["paid"],
                ))
            cell = summarize_cell(per_seed)
            if keep_seeds:
                cell["per_seed"] = [
                    [round(s["a_value"] - s["a_paid"], 5), round(s["a_delay"], 5),
                     round(s["b_value"] - s["b_paid"], 5), round(s["b_delay"], 5)]
                    for s in per_seed]
            table[mechanism]["-".join(pairing)] = cell
    return table


def payoff_matrix(cells, delay_weight=DELAY_WEIGHT):
    """matrix[row][col]: payoff to a player using `row` against an opponent using `col`."""
    def side(cell, who):
        return cell[f"{who}_value"] - cell[f"{who}_paid"] - delay_weight * cell[f"{who}_delay"]

    rr, rv, vv = cells["reno-reno"], cells["reno-vegas"], cells["vegas-vegas"]
    return {
        "reno": {"reno": (side(rr, "a") + side(rr, "b")) / 2, "vegas": side(rv, "a")},
        "vegas": {"reno": side(rv, "b"), "vegas": (side(vv, "a") + side(vv, "b")) / 2},
    }


def nash_equilibria(matrix):
    """Pure-strategy equilibria of the symmetric 2x2 game: (row choice, column choice)."""
    found = []
    for row in ALGORITHMS:
        for col in ALGORITHMS:
            row_ok = all(matrix[row][col] >= matrix[alt][col] - 1e-12 for alt in ALGORITHMS)
            col_ok = all(matrix[col][row] >= matrix[alt][row] - 1e-12 for alt in ALGORITHMS)
            if row_ok and col_ok:
                found.append((row, col))
    return found


def print_report(table):
    names = {"fifo": "No mechanism (drop-tail FIFO)", "fq": "Fair queuing",
             "auction": "Second-price auction"}
    for mechanism in MECHANISMS:
        matrix = payoff_matrix(table[mechanism])
        print(f"\n{names[mechanism]}  (payoff = value - payments - {DELAY_WEIGHT} x delay)")
        print(f"{'':10}{'vs Reno':>16}{'vs Vegas':>16}")
        for row in ALGORITHMS:
            cells = "".join(
                f"{matrix[row][col]:>8.3f},{matrix[col][row]:>7.3f}" for col in ALGORITHMS)
            print(f"{row.title():10}{cells}")
        equilibria = ", ".join(f"({r.title()}, {c.title()})" for r, c in nash_equilibria(matrix))
        print(f"Nash equilibrium: {equilibria or 'none in pure strategies'}")
        rv = table[mechanism]["reno-vegas"]
        print(f"Reno vs Vegas throughput: {rv['a_throughput']:.2f} / {rv['b_throughput']:.2f}"
              f"   fairness {rv['fairness']:.2f}")


def write_report(path, data):
    html = path.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"))
    pattern = re.compile(r"(/\*DATA-START\*/).*?(/\*DATA-END\*/)", re.S)
    if not pattern.search(html):
        raise SystemExit(f"{path} has no /*DATA-START*/ ... /*DATA-END*/ markers")
    path.write_text(pattern.sub(lambda m: m.group(1) + payload + m.group(2), html, count=1),
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, default=30, help="Random seeds per match.")
    parser.add_argument("--sweep-seeds", type=int, default=8, help="Seeds per buffer size.")
    parser.add_argument("--buffer", type=int, default=Config.buffer, help="Buffer in packets.")
    parser.add_argument("--ticks", type=int, default=Config.ticks)
    parser.add_argument("--report", type=Path, default=Path(__file__).with_name(
        "congestion_report.html"), help="Page to write the results into.")
    parser.add_argument("--no-report", action="store_true", help="Only print the results.")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                        help="Matches to run at once (default: one per CPU core; 1 = no parallelism).")
    args = parser.parse_args()
    if args.seeds < 2 or args.sweep_seeds < 2:
        parser.error("use at least 2 seeds so error bars can be computed")
    if args.buffer < 1 or args.ticks <= Config.warmup:
        parser.error(f"buffer must be positive and ticks above {Config.warmup}")
    if args.jobs < 1:
        parser.error("jobs must be at least 1")

    started = time.perf_counter()
    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
    try:
        cfg = Config(ticks=args.ticks, buffer=args.buffer)
        seeds = range(args.seeds)
        print(f"Playing {len(MECHANISMS) * len(PAIRINGS) * args.seeds} matches "
              f"on {args.jobs} {'core' if args.jobs == 1 else 'cores'}...")
        table = play_all(cfg, seeds, keep_seeds=not args.no_report, pool=pool)
        print_report(table)
        if args.no_report:
            print(f"\nDone in {time.perf_counter() - started:.1f} s")
            return

        print(f"\nSweeping buffer sizes {BUFFER_SWEEP}...")
        sweep_cfg = replace(cfg, ticks=12000)
        sweep = {str(size): play_all(replace(sweep_cfg, buffer=size), range(args.sweep_seeds),
                                     pool=pool)
                 for size in BUFFER_SWEEP}

        trace_jobs = [(pairing, mechanism, replace(cfg, ticks=4000, warmup=0), 1, 4)
                      for mechanism in MECHANISMS for pairing in PAIRINGS]
        trace_out = pool.map(_play, trace_jobs) if pool else map(_play, trace_jobs)
        traces = {f"{mechanism}:{'-'.join(pairing)}": trace
                  for (pairing, mechanism, *_), (_, trace) in zip(trace_jobs, trace_out)}
    finally:
        if pool:
            pool.shutdown()

    write_report(args.report, dict(config=asdict(cfg), seeds=args.seeds,
                                   generated=datetime.now().strftime("%Y-%m-%d %H:%M"),
                                   sweep_seeds=args.sweep_seeds, delay_weight=DELAY_WEIGHT,
                                   table=table, sweep=sweep, traces=traces))
    print(f"Results written into {args.report} in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
