# Problem identification

**Background.** India is among the world's fastest-growing domestic aviation markets. A small set of metro airports and a few carriers handle most traffic, so disruption in one place can ripple through the network.

**Why punctuality matters.** Delays cost passengers time and missed connections, raise airline costs (crew duty limits, aircraft rotations, compensation) and add congestion at already capacity-constrained airports. Weather (monsoon rain, winter fog) and ATC/airport constraints are recurring causes.

**Butterfly Effect.** A delay to an early-morning departure can push back the aircraft's later rotations (reactionary delay) and, at congested airports, affect other airlines' slots. This project studies that idea at *network level*: reactionary-delay shares (annual, airline-level) and persistence of airport-level OTP from one month to the next. Flight-to-flight causal propagation is **not** claimed, because flight-sequence data is not used. Associations found here are not proof of causation.

**Research gap.** Public Indian aviation statistics are mostly PDFs of aggregated tables; few studies combine OTP, traffic, schedules and weather in a statistical-modelling framework with proper diagnostics and time-aware validation.

**Problem statement.** How do airline operations, airport activity, weather, schedule patterns and operational disruptions relate to punctuality across Indian airports, and can statistical and ML models predict airport-level OTP out-of-sample?

**Objectives / questions / scope / limitations.** See section 1 of the project brief; limitations are in `LIMITATIONS.md`.
