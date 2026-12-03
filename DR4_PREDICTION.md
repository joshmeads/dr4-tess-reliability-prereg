# Sealed prediction for Gaia DR4: Gaia DR3 3139169816871390976

- **Object:** Gaia DR3 3139169816871390976 = 2MASS J07210456+0315143 = TIC 317701811. EA eclipsing binary, P = 0.6764865 d, G = 14.48. RA 07 21 04.568, Dec +03 15 14.30 (J2000).
- **Author:** Josh Meads. The analysis was done with AI assistance (Anthropic Claude).
- **Written:** 2026-11-11 (UTC), before Gaia Data Release 4 (expected December 2026).
- **Sealing:** the SHA-256 of this file is in `DR4_PREDICTION.sha256`. The code and data behind every number are hashed in `INPUTS.sha256`. Both are to be deposited on Zenodo and committed to git before DR4 is public.

## Hypothesis under test

The eclipse times of the 0.6765 d binary vary by ±15–20 min. The cause is light-travel time across an outer orbit around a third star. That third star is the luminous, cool, evolved star that dominates the system's light: M_G ≈ 2.0–2.1, about 11 L☉, about 5,200 K, at least 62% of the G-band light.

Evidence:

- **Model comparison.** On 13 times of minimum (TESS sectors 7, 33 and 87, primary and secondary; seven ZTF seasons 2018–2025), a circular light-travel-time orbit gives χ² = 9.9 for 7 dof. A linear ephemeris gives χ² = 132 (10 dof) and a quadratic gives 45 (9 dof). ΔBIC is 115 against linear and 30 against quadratic.
- **Primary and secondary move together** (common mode χ² 25 for 3 dof, differential mode 1.0 for 3 dof). This rules out apsidal motion.
- **Spots and the Applegate mechanism are ruled out.** Spots allow at most 1 min of shift in the most offset sector. The Applegate mechanism needs 30–1,300 times the available energy.

The timing alone bounds the outer period only from below: P3 ≥ 4.0 yr (Δχ² = 4). The upper bound below comes from requiring a luminous tertiary of at most 3 M☉, which caps the mass function at f(m) ≤ 1.33 M☉. **These predictions are conditional on that physical prior.**

## Predictions

Intervals are from the posterior of the circular light-travel-time fit, propagated over the following, with 20,000 draws per case:

- inner pair mass 1.4–2.2 M☉;
- tertiary G-band light fraction 0.75–0.92;
- parallax 0.387 ± 0.032 mas (DR3 0.360 ± 0.030 with a −0.027 mas zero point);
- isotropic outer inclination.

The eccentric fit (e unconstrained, 0.33 with 68% range 0.09–0.63) gives the same numbers within 0.05 mas, and the coplanar case is listed in brackets.

| # | Quantity in DR4 | Prediction: median, 68%, 95% | Null expectation (no wide companion) |
|---|---|---|---|
| P1 | RUWE of the single-star (5-parameter) solution | **1.79**; 68% [1.45, 2.26]; 95% [1.23, 2.76] (coplanar 1.74 [1.41, 2.19]). P(RUWE > 1.4) = 0.85–0.88 | 1.0–1.2 (DR3 gave 1.146) |
| P2 | A non-single-star astrometric solution (orbital, or acceleration if the orbit is not solved) | **Present** | Absent |
| P3 | Photocentre semi-major axis a0 of an orbital solution | **0.60 mas**; 68% [0.43, 0.79]; 95% [0.30, 1.00] (coplanar 0.64 [0.47, 0.83]) | n/a |
| P4 | Orbital period of that solution | **5.6 yr**; 68% [4.4, 8.1]; 95% [4.1, 9.4] (the DR4 baseline is 5.5 yr) | n/a |
| P5 | Single-star astrometric residual over the DR4 window | 0.23 mas; 68% [0.16, 0.31] | about 0 |
| P6 | Radial-velocity semi-amplitude of the light-dominant star (if DR4 epoch RVs resolve it) | **11 km/s**; 68% [8.7, 13.6]; 95% [6.7, 15.6] (coplanar 12.5 [10.0, 14.6]) | constant velocity, apart from noise |
| P7 | DR4 G-band epoch photometry | Eclipses at P = 0.67649 d, primary about 4% deep in G, secondary at phase 0.50 | Same: this checks the eclipses are on this source, not the triple |

**Phase consistency (P8).** If DR4 publishes an orbital solution, fix its P, T_peri and e in the light-travel-time model of the timing table (`paper/timing_table.csv`). Use ω of the inner pair = ω of the photocentre orbit + 180°, which holds while the tertiary dominates the light. Fit only the amplitude and the linear ephemeris. We predict χ² ≤ 21.7, the 99th percentile for 9 dof.

## Consistency with DR3, checked before sealing

Over the DR3 window (2014.56–2017.40), the same draws leave a single-star residual of 0.072 mas (68% 0.03–0.12) and a predicted RUWE of 1.11 (68% 1.02–1.28). DR3 measured RUWE = 1.146 and astrometric excess noise = 0.089 mas (significance 2.5), with no NSS solution. So DR3 is consistent with the orbit: it saw only about half of one.

## Falsification

The hypothesis as stated fails if any of the following hold.

- DR4 RUWE < 1.2 and there is no NSS solution. Under this model, RUWE < 1.23 has probability 0.025.
- An orbital solution has a0 > 1.2 mas or P > 12 yr.
- An orbital solution fails P8.

A solution with P > 9.4 yr and a0 < 1.2 mas would not falsify the hypothesis. It would mean a massive (> 3 M☉) or dark companion, which this file treats as outside the prior.

## Bonus: timing prediction for the next seasons

These predictions are relative to the timing-table ephemeris BJD_TDB 2458504.38648 + 0.6764915 E. They come from the same posterior and are bimodal: short outer period against long outer period.

- 2026–27 (E = 4263): primary minimum O−C is −40 min (median), 68% interval [−84, +11]. The P3 ≈ 4.4 yr mode predicts +10 to +20 min. Periods longer than 8 yr predict −40 to −90 min.
- 2027–28 (E = 4803): −30 min (median), 68% interval [−110, +6].

One well-sampled season of minima with ±5 min precision separates the two modes.

## Assumptions and limits

- **Gaia scanning is simulated, not computed.** The residuals use 25 (DR3) and 48 (DR4) visits at random epochs and scan angles, with a 4-parameter (offset plus proper motion) fit. The per-CCD noise (0.152 mas) is calibrated on this source's own DR3 χ². The real scanning law, and DR4's choice of solution type, can shift P1 and P5 by about 20%.
- **No ZTF−TESS timing offset is fitted.** Allowing one changes χ² by less than 1.5.
- **No pre-2018 timings.** ATLAS forced photometry needs an account, the ASAS-SN Sky Patrol API host did not resolve, and the field has no CRTS or SuperWASP coverage.

## Code and data

All code and data are in `research/item_2342/` (scripts in `scripts/`, derived products in `results/`). The light curves are TESScut FFI cutouts for sectors 7, 33 and 87, and the ZTF light curve from the IRSA exact-source API (downloaded 2026-11-10). Their hashes are in `INPUTS.sha256`.
