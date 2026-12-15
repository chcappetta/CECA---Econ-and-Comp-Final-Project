"""Repeated pay-as-bid bandwidth auction with a stylized packet model."""

import argparse
import csv
import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import mean


BIDS = (0, 1, 2, 3, 4, 5)
PROTOCOLS = ("TCP", "UDP")
CLIENTS = ("cost", "speed", "efficiency", "balanced")
COST_TARGET = 0.85
EXPLORATION = 0.12
LEARNING_RATE = 0.18
COMPETING_BUDGET = 240
SLOT_MS = 1.0  # Time to send one packet. Fixed, so winning more slots doesn't mean sending faster.


@dataclass(frozen=True)
class Settings:
    rounds: int
    capacity: int
    packets: int
    loss: float
    seed: int
    deadline_ms: int = 100


@dataclass(frozen=True)
class Action:
    protocol: str
    bid: int


@dataclass(frozen=True)
class Outcome:
    allocated: int
    attempts: int
    delivered: int
    elapsed_ms: float
    payment: int
    delivery_rate: float
    efficiency: float
    speed: float


ACTIONS = tuple(Action(protocol, bid) for protocol in PROTOCOLS for bid in BIDS)


def requested_slots(client, action, settings):
    if action.bid == 0:
        return 0
    if client == "malicious":
        return min(2 * settings.packets, COMPETING_BUDGET // action.bid)
    if action.protocol == "TCP":
        return 2 * settings.packets
    return settings.packets


def auction(actions, settings, round_number):
    # Random tie-breaking is reproducible and independent of input order.
    order = sorted(
        actions,
        key=lambda client: (
            -actions[client].bid,
            Random(f"{settings.seed}:tie:{round_number}:{client}").random(),
        ),
    )
    allocations = {}
    remaining = settings.capacity
    for client in order:
        allocation = min(remaining, requested_slots(client, actions[client], settings))
        allocations[client] = allocation
        remaining -= allocation
    return allocations


def transmit(client, action, allocation, settings, round_number):
    arrivals = []
    pending_retries = deque()
    original_packets = (
        2 * settings.packets if client == "malicious" else settings.packets
    )
    unsent = original_packets
    attempts = 0
    tcp = client != "malicious" and action.protocol == "TCP"
    latency_ms = 4 if tcp else 1
    next_loss = Random(f"{settings.seed}:loss:{round_number}:{client}").random

    # Each booked slot is a send opportunity lasting SLOT_MS, back to back from
    # the start of the round. A failed TCP attempt can be retried once its
    # modeled feedback delay has elapsed, using another slot.
    for slot in range(allocation):
        time_ms = (slot + 0.5) * SLOT_MS
        if unsent:
            unsent -= 1
            first_attempt = True
        elif pending_retries and pending_retries[0] <= time_ms:
            pending_retries.popleft()
            first_attempt = False
        else:
            continue

        attempts += 1
        arrival = time_ms + latency_ms
        if next_loss() >= settings.loss:
            if arrival <= settings.deadline_ms:
                arrivals.append(arrival)
        elif tcp and first_attempt:
            pending_retries.append(time_ms + 2 * latency_ms)

    delivered = len(arrivals)
    # For an incomplete batch, measure delivered goodput over the full deadline.
    elapsed = max(arrivals) if delivered == original_packets else settings.deadline_ms
    return Outcome(
        allocation,
        attempts,
        delivered,
        elapsed,
        action.bid * allocation,
        delivered / original_packets,
        delivered / attempts if attempts else 0.0,
        delivered / elapsed,
    )


def payoff(client, result, settings):
    # Normalize cost and goodput to keep utility weights easy to interpret.
    cost = result.payment / (max(BIDS) * 2 * settings.packets)
    speed = result.speed / (2 * settings.packets / settings.deadline_ms)
    delivery = result.delivery_rate

    if client == "cost":
        if delivery >= COST_TARGET:
            return 1.0 - cost
        return delivery - COST_TARGET - 0.05 * cost
    if client == "speed":
        return 0.85 * speed + 0.15 * delivery - 0.20 * cost
    if client == "efficiency":
        return 0.55 * result.efficiency + 0.45 * delivery - 0.15 * cost
    if client == "balanced":
        return 0.35 * speed + 0.35 * delivery + 0.30 * result.efficiency - 0.40 * cost
    # The competing client only uses its own allocation and auction payment.
    return result.allocated / settings.capacity - 0.20 * result.payment / COMPETING_BUDGET


class Client:
    def __init__(self, name, seed):
        self.name = name
        self.random = Random(f"{seed}:strategy:{name}")
        self.estimates = {}
        self.udp_attempt_efficiency = None
        self.udp_delivery = None

    def choose(self):
        actions = ACTIONS
        if self.name == "malicious":
            actions = tuple(action for action in ACTIONS if action.protocol == "UDP")

        if self.random.random() < EXPLORATION:
            return self.random.choice(actions)

        preferred = None
        if self.name == "speed":
            preferred = "UDP"
            if (
                self.udp_attempt_efficiency is not None
                and self.udp_attempt_efficiency < 0.85
            ):
                preferred = "TCP"
        elif self.name == "efficiency":
            preferred = "TCP"
            if self.udp_delivery is not None and self.udp_delivery > 0.98:
                preferred = "UDP"

        candidates = [action for action in actions if preferred in (None, action.protocol)]
        untried = [action for action in candidates if action not in self.estimates]
        if untried:
            return self.random.choice(untried)
        return max(candidates, key=self.estimates.__getitem__)

    def observe(self, action, result, utility):
        previous = self.estimates.get(action, utility)
        self.estimates[action] = previous + LEARNING_RATE * (utility - previous)
        if action.protocol == "UDP" and result.attempts:
            self.udp_attempt_efficiency = result.efficiency
            self.udp_delivery = result.delivery_rate


def simulate(settings, include_malicious=False):
    names = (*CLIENTS, "malicious") if include_malicious else CLIENTS
    clients = [Client(name, settings.seed) for name in names]
    scenario = "with_malicious" if include_malicious else "baseline"
    for round_number in range(1, settings.rounds + 1):
        actions = {client.name: client.choose() for client in clients}
        allocations = auction(actions, settings, round_number)
        for client in clients:
            name = client.name
            action = actions[name]
            result = transmit(name, action, allocations[name], settings, round_number)
            utility = payoff(name, result, settings)
            client.observe(action, result, utility)
            yield {
                "scenario": scenario,
                "round": round_number,
                "client": name,
                **asdict(action),
                **asdict(result),
                "payoff": utility,
            }


def summarize(rows, settings):
    print(f"\n{rows[0]['scenario']} — seed {settings.seed}, capacity {settings.capacity}")
    print(f"{'client':12} {'UDP%':>6} {'bid':>6} {'delivery%':>10} {'eff.%':>7} "
          f"{'pkt/ms':>7} {'paid':>8}")
    for name in dict.fromkeys(row["client"] for row in rows):
        group = [row for row in rows if row["client"] == name]
        print(
            f"{name:12} {100 * mean(row['protocol'] == 'UDP' for row in group):6.1f}"
            f" {mean(row['bid'] for row in group):6.2f}"
            f" {100 * mean(row['delivery_rate'] for row in group):10.1f}"
            f" {100 * mean(row['efficiency'] for row in group):7.1f}"
            f" {mean(row['speed'] for row in group):7.3f}"
            f" {mean(row['payment'] for row in group):8.2f}"
        )
        if name == "cost":
            target_met = mean(row["delivery_rate"] >= COST_TARGET for row in group)
            print(f"  Cost client met the {COST_TARGET:.0%} target in {target_met:.1%} of rounds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=600)
    parser.add_argument("--capacity", type=int, default=108, help="Packet slots per round.")
    parser.add_argument("--packets", type=int, default=24, help="New packets per ordinary client.")
    parser.add_argument("--loss", type=float, default=0.08, help="Per-attempt loss probability.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", choices=("baseline", "malicious", "both"), default="both")
    parser.add_argument("--csv", type=Path, default=Path("rounds.csv"), help="Path for round results.")
    args = parser.parse_args()

    if min(args.rounds, args.capacity, args.packets) < 1:
        parser.error("rounds, capacity, and packets must all be positive")
    if not math.isfinite(args.loss) or not 0 <= args.loss <= 1:
        parser.error("loss must be between 0 and 1")

    settings = Settings(args.rounds, args.capacity, args.packets, args.loss, args.seed)
    scenarios = (False, True) if args.scenario == "both" else (args.scenario == "malicious",)
    with args.csv.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for include_malicious in scenarios:
            rows = list(simulate(settings, include_malicious))
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            summarize(rows, settings)
    print(f"\nRound data written to {args.csv}")


if __name__ == "__main__":
    main()
