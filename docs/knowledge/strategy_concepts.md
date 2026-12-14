# Race strategy concepts: undercut, overcut, pit windows

*Project-authored primer. It explains concepts only; numbers quoted by the Race Engineer come from data and
simulation tools, not from this document.*

## Pit stop cost
A pit stop costs the time spent driving through the pit lane at the limited speed plus the stationary time,
minus the time the car would have spent on the racing line over the same distance. The platform estimates
this "pit loss" per race from timing data as (in-lap time + out-lap time) - 2 x the driver's typical clean
lap. Cold tyres on the out-lap are therefore already included in the estimate.

## Undercut
The undercut is an attempt to pass a rival through the pits. The attacking car stops first and uses the
grip of fresh tyres while the rival continues on worn tyres. If the time gained on the out-lap and the next
laps exceeds the gap between the cars, the attacker emerges ahead when the rival stops. The undercut is
strongest when tyre degradation is high, when the fresh tyre warms up quickly and when the attacker has
clear track after the stop. It is weak when degradation is low or when the attacker rejoins in traffic.

## Overcut
The overcut is the opposite: the car that stays out longer gains if its worn tyres are still competitive
and the fresh-tyre car is slow to warm its tyres or is held up in traffic. Overcuts are more likely with
low degradation, cold conditions (slow tyre warm-up) or when a Safety Car arrives after the rival stopped.

## Pit window
A pit window is the range of laps in which stopping gives a race time close to the optimum. Under a linear
degradation model, the extra time lost per lap on an old tyre grows each lap; once the accumulated loss
compared with a fresh tyre exceeds the pit loss, stopping becomes worthwhile. Real windows are also shaped
by traffic, rivals' choices, the two-compound rule and Safety Car risk.

## Two-compound rule
In a dry race each car must use at least two different dry compounds, which forces at least one stop. The
rule does not apply when intermediate or wet tyres are used.

## Strategy under uncertainty
Because Safety Cars, weather and incidents are random, a good strategy is evaluated over many simulated
races, not one deterministic race. The platform compares strategies with common random numbers (every
strategy faces the same simulated Safety Cars and noise), and its dynamic-programming optimiser produces a
policy that can react to a Safety Car - optimal only within the stated simulator assumptions.
