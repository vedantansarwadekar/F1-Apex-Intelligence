# Telemetry basics and what the public data can (not) tell us

*Project-authored primer (concepts only).*

## Channels available in the public timing feeds
* Speed, engine RPM, gear, throttle position and DRS state are sampled a few times per second.
* Brake is published as an on/off flag - there is no brake pressure.
* Car position (X/Y/Z coordinates) comes from a separate positioning feed.

## Derived quantities
The platform derives distance travelled (integrating speed over time), the time delta between two laps
along the lap distance, longitudinal acceleration, braking points (first brake application before a
corner), apex (minimum) speeds, exit speeds and throttle re-application points. These are calculated, not
measured.

## Reading a lap comparison
* A time delta that grows in a braking zone usually means later or harder braking by the faster driver.
* A higher apex speed indicates more speed carried through the corner.
* Earlier full throttle on exit often matters more on corners followed by long straights.

## Limitations
There are no tyre-force, suspension, steering-angle, ride-height or aerodynamic-load channels in the public
data, and the sampling rate is low compared with team telemetry. Analyses therefore describe *what* the car
did (speed, gear, throttle, braking points), not a full vehicle-dynamics explanation of *why*.
