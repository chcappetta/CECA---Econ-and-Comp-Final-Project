# TCP vs. UDP bandwidth auction

Each round, clients choose a protocol and submit sealed bids for one shared pool of bandwidth. Each client learns from its own outcomes. The simulator records every client’s results so the group can compare bidding, protocol choice, delivery, and spending over time.

## Run the model

Use Python 3.9 or later. The simulation uses the standard library.

```bash
python3 simulate.py
python3 simulate.py --rounds 1000 --capacity 80 --loss 0.20 --seed 7 --csv congested.csv
python3 simulate.py --help
```

The default run compares the four ordinary clients alone and the same four clients with one competing client. Both scenarios use the same seed and settings. The terminal prints per-client averages and the fraction of rounds where the cost client reached its target. The CSV records each bid, allocation, number of attempts, delivery, time, payment, and payoff. Run different seeds and compare later rounds separately if you want to study what the clients do after learning.

## Auction and network rules

- Each round starts with a fresh batch of 24 equal-sized packets per ordinary client and a 100 ms deadline by default. Bandwidth is measured in packet transmission slots per round.
- Bids are 0 to 5 credits per slot. A zero bid sits out. The server fills requests in descending bid order, randomly breaks ties, and may partially fill the last winning request. Winners pay their own bid for every slot reserved, including any slots they leave unused.
- UDP asks for one slot per original packet. TCP asks for two, allowing one retry per original packet. Both draw from the same pool. Winning slots are spread across the round. TCP and UDP have modeled one-way latencies of 4 ms and 1 ms, respectively. Every attempt faces the same configurable loss probability. TCP can retry after a feedback delay if enough time and allocated slots remain. UDP sends each packet at most once.
- Delivery rate is unique packets delivered by the deadline divided by original packets. Transmission efficiency divides those deliveries by all attempts, including retries. Speed is unique packets delivered per millisecond, measured through completion for a fully delivered batch and through the deadline otherwise.
- The competing client bids for capacity within a per-round budget of 240 credits. Its payoff rewards winning a large share of the pool and penalizes spending. All traffic exists only inside the simulation.

## Client strategies

| Client | How it chooses |
|---|---|
| Cost | Receives a higher payoff when delivery reaches **85%** for the round. Among outcomes that meet the target, it prefers lower spending. Below the target, it prefers outcomes closer to the target and slightly penalizes spending. |
| Speed | Favors UDP unless more than 15% of its most recently attempted UDP packets missed delivery. Its payoff emphasizes delivered packets per millisecond. |
| Efficiency | Favors TCP unless its most recent UDP round delivered more than 98% of the original packets. Its payoff rewards transmission efficiency and delivery. |
| Balanced | Uses a weighted payoff for speed, delivery, efficiency, and spending. |
| Competing | Bids for UDP capacity and learns from its own allocation and spending. |

Each client tries new actions and uses its own history to estimate their payoffs. It explores a random action in 12% of rounds. Outside exploration it applies any protocol preference, tries unobserved actions within that preference, and then chooses the bid and protocol with the highest estimated payoff. Scores give more weight to recent outcomes. Choices are made before the auction reveals any results.

The protocol timing, retry cap, bid levels, and payoff weights are modeling assumptions. Vary capacity and loss independently to distinguish scarcity of auction slots from loss after transmission. A stable bid pattern alone does not establish Nash equilibrium. That would require comparing each client’s payoff against unilateral changes in bid, protocol, or both while holding the others fixed.
