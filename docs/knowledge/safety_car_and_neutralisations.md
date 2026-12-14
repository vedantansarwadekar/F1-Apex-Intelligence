# Safety Car, Virtual Safety Car and red flags

*Project-authored primer (concepts only).*

## Safety Car (SC)
Race control deploys the Safety Car when the track must be neutralised, typically for a crashed or stopped
car, debris, or marshals working near the track. The field queues behind the Safety Car and gaps between
cars shrink. Because every car laps slowly, a pit stop under a Safety Car costs much less race time than a
green-flag stop - teams often pit opportunistically when a Safety Car appears.

## Virtual Safety Car (VSC)
Under a VSC drivers must respect a minimum time (delta) per marshalling sector instead of following a
physical car. Gaps are broadly preserved, but pit stops are still cheaper than under green-flag racing.

## Red flag
A red flag suspends the session. Cars return to the pit lane; rules about tyre changes during the
suspension mean a red flag can reshuffle strategies.

## Why Safety Cars are hard to predict
Many deployments follow sudden crashes with no warning in the preceding laps. Predictive signals are
weak: circuit history (street circuits with walls tend to produce more neutralisations), the start and
first lap, rain onset, and close racing. Yellow-flag messages can precede a deployment by only seconds,
so models that use them are close to reactive rather than predictive. The platform evaluates Safety Car
models with precision-recall metrics and event-based recall against a circuit base-rate baseline.

## Modelling Safety Cars in simulation
In the strategy and race simulators a Safety Car is a two-state Markov process: each green lap has a
deployment probability (calibrated to the circuit's historical rate) and each Safety Car lap has a
probability of ending (calibrated to the historical mean duration).
