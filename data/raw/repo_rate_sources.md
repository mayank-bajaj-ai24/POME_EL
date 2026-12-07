# Repo rate: verification of `repo_rate_decisions.csv`

Checked on 7 Dec 2026. Every effective date and rate in the CSV matches the Reserve Bank of
India's own sources:

| Period | Source used for the check |
|---|---|
| Jan 2013 – Oct 2019 | RBI *Handbook of Statistics on the Indian Economy*, Table 43/44 "Major monetary policy rates and reserve requirements" (rbi.org.in, Publications) |
| 2019 – Feb 2023 | Same RBI table; Reuters/Business Standard timeline of repo-rate changes (cross-check) |
| Feb, Apr, Jun 2025 | RBI MPC resolutions of 7 Feb, 9 Apr and 6 Jun 2025 |
| 5 Dec 2025 (5.25%) | RBI press release "Monetary Policy Statement, 2025-26: Resolution of the MPC, December 3 to 5, 2025" (prid=61749) |

Notes
- The rate on 17 Apr 2012 (8.00%) is the rate in force at the start of the sample.
- Rates did not change between 8 Feb 2023 (6.50%) and 7 Feb 2025 (6.25%).
- The dataset uses the rate in force at the end of each month.
