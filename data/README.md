# Dataset Documentation & Provenance

## CII RT-153 Field Rework Dataset (Appendix F & Appendix D)

- **Source:** Construction Industry Institute (CII), Research Team 153, *Field Rework Index: Early Warning for Field Rework and Cost Growth* (July 2001).
- **Sample Size:** $N = 80$ completed industrial construction projects after pruning 4 single-observation sectors (`Silicon Refining`, `Water Distribution`, `Plastics`, `Auto Research & Dev`) and normalizing split sector labels so every retained sector has $n \ge 2$ observations.
- **Inflation Escalation:** Original July 2001 project costs (`cost_2001`, in $M) are escalated to 2026 dollars (`cost_2026`) using a 25-year compound annual rate of 3.0%:
  $$C_{2026} = C_{2001} \times (1.03)^{25} \approx 2.0938 \times C_{2001}$$
- **Features & Targets:**
  - `sector`: Facility sector (`Chemical Plant`, `Oil/Gas`, `Steel/Alum`, `Mfg Facility`, `Power Plant`, `Food Processing`, `Paper Plant`, `Transportation`).
  - `sector_risk`: Domain risk multiplier (`1.25` process/chemical/oil-gas, `1.00` heavy industrial, `0.80` transportation).
  - `cost_2026`: Escalated project budget in millions of 2026 USD.
  - `engr_val`: Engineering completion fraction at construction start ($0.00$ to $0.98$).
  - `rework_pct` (Continuous Target): Total field rework as a percentage of total construction cost.
  - `high_rework` (Binary Target): `1` if `rework_pct >= 5.0%`, else `0`.
