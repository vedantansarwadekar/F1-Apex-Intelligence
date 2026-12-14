# Tyres: compounds, degradation and confounders

*Project-authored primer (concepts only).*

## Compounds
Dry-weather slick tyres come in several compounds. For each race weekend three are nominated and labelled
SOFT, MEDIUM and HARD. Softer compounds give more grip (faster laps) but degrade faster; harder compounds
are slower initially but last longer. INTERMEDIATE tyres are for damp tracks and WET tyres for heavy rain.

## Degradation
Tyre degradation is the loss of lap time as a set of tyres ages. It comes from wear, thermal degradation
(overheating) and surface effects such as graining. A "cliff" is a sudden drop in performance at the end
of a tyre's life.

## Why degradation is hard to measure from lap times
Lap times change for many reasons besides tyre age:
* **Fuel load** - cars burn fuel during the race and get lighter, so they get faster each lap. This hides
  part of the degradation if lap time is regressed on tyre age alone.
* **Track evolution** - rubber laid on the racing line usually improves grip during a race.
* **Traffic and dirty air** - following another car reduces downforce and overheats tyres.
* **Driver management** - drivers deliberately slow down to save tyres or fuel.
* **Weather** - track temperature, wind and rain change tyre behaviour.

The platform separates tyre age from the race-lap trend with a pooled regression across stints (pit stops
reset tyre age while race laps keep counting). The lap-trend coefficient captures fuel burn plus track
evolution together; it is not a pure fuel measurement. Degradation estimates are associations under this
model, not physical tyre measurements.
