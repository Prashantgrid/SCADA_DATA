# What accounts for the change in expected loss?

These are additional calculations for policy year eight of the simulated plant. They separate the component that fails from the condition information that changes the estimate. The two questions give different answers.

## Gross losses and service changes

Under the reference load law, battery failures account for the largest share of gross expected loss in each steady duty. Controls and other balance-of-system failures account for the remaining amount after the battery and converter shares.

| Service | Annual loss before deductible | Battery | Converter |
| --- | ---: | ---: | ---: |
| Frequency reserve | €38,242 | 68.0% | 7.5% |
| Trading | €63,406 | 52.8% | 28.4% |
| Combined | €37,433 | 63.5% | 12.4% |

In the comparison between continuous trading and four years of reserve followed by trading, the gross difference is €16,819. Converter claims account for €9,086 or 54.0%. Battery claims account for €5,560 or 33.1%. Controls and other equipment account for the remaining 12.9%. With the €25,000 deductible, the original grid model gives a €4,892 difference in insurer payments. Battery claims account for 90.0% of that difference.

Across six switches, the mean absolute gap in the current-service estimate is 29.47% before the deductible. Converter failures contribute 17.31 percentage points, battery failures 9.17, controls 1.74 and other equipment 1.26. The converter contribution is 58.7% of the gap under the load law, 11.4% under the thermal law and 61.1% under the cycling law. This ranking depends on the assumed wear mechanism. With a dated service log, the mean absolute gap under the load law is 4.67%.

The underlying model shares some risk factors across causes. For the four-year switch, an additional calculation assigns €13,675 of the €16,819 difference to the change in converter condition. This includes changes in other types of claims. It should not be added to the €9,086 associated with failures of the converter itself.

## Reactive service and the deductible

The model applies the worse of battery and converter condition to the severity tier of every cause. Thus converter stress can raise assumed battery claim amounts even if battery condition is unchanged. For the 0.9 per-unit request with four converter modules, the original model gives an additional €13,003 in gross annual losses and €2,492 in insurer payments at a €25,000 deductible. Battery claims account for €2,093 of that increase in payments.

A sensitivity check changes only the severity of battery claims to depend on battery condition and peak temperature. Converter condition still affects converter failures, other hazards and other claim sizes. Rates and policy terms remain fixed. The following percentages divide the increase in insurer payments by the increase in gross loss under the same assumptions.

| Severity and layout | Original grid | Continuous severity |
| --- | ---: | ---: |
| Shared severity, four modules | 19.16% | 18.68% |
| Battery severity based on its own condition, four modules | 3.47% | 2.89% |
| Shared severity, one converter | 36.04% | 35.76% |

The insurer share is sensitive to the assumed link between converter wear and battery claim sizes. Field records linking faults to damage would help assess this link. The alternative calculation is a sensitivity test. It does not determine the true mechanism.

## Deductible computation

The grid spacing is about €5,090 and the modeled converter module is worth €24,325. The grid preserves the pre-deductible mean but the payment has a kink at €25,000. For the example section at age seven, the released grid gives €29.69 per converter event including zero payments. Integration of the continuous severity distribution gives €1.85. For battery events the corresponding values are €26,815 and €26,782. With a fitted level and coefficient, the simulated load-law recovery rate for paid claims at the nominal 1,000 plant-year setting changes from 65% to 67% in 300 simulated fleets. The rates have Monte Carlo variation. The original allocation uses 42 plant-years per cell over 24 cells, or 1,008 actual plant-years. The event-level differences matter for small claims near the deductible.

## Calculation details

- [Cause totals](code/audit/year8_by_cause.csv) sum the expected count of claims for each cause and severity tier times its conditional mean amount across units and both half-years. The common shock enters through its mean. A check confirms the probability cap never binds on the finite shock nodes.
- [Tariff differences](code/audit/year8_gaps_by_cause.csv) use the section model minus the simpler tariff, in euros. For the [six-switch averages](code/audit/switch_gap_points.csv), multiply each cause difference by the sign of the total difference, divide by the section total for that switch, then average the resulting percentage points. Offsetting contributions can be negative.
- [Condition contributions](code/audit/year8_state_drivers.csv) use a three-group Shapley calculation over the battery index, converter index and remaining inputs. The comparison is between two section-model scenarios. It holds fleet calibration fixed and averages marginal differences across six orders. Intermediate combinations are accounting devices. They need not describe feasible equipment histories.
- [Severity sensitivity](code/audit/battery_severity_check.csv) and [cost sharing](code/audit/reactive_cost_sharing.csv) compare each scenario to its own baseline. The continuous check integrates the beta damage fraction and total-loss atom over lognormal outage duration conditional on each tier. It changes payment means and probabilities only. Premium, quantile and tail comparisons would require rerunning the aggregate distribution.
- CSV amounts are in euros. Source model JSON amounts are in thousands of euros. The basis labels are gross before the deductible, grid25 for the original discrete payment and continuous25 for the independent continuous calculation. Both payment methods use €25,000 per claim.
