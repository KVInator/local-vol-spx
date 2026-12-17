# Market Data and Preparation

The project uses monthly SPX end-of-day option files for 2013–2023. Each raw row
contains a strike and expiry, call and put bid-ask quotes, an index mark and
quote timestamps. The preparation stage converts these files into a dated
option panel for calibration and historical hedging.

## Dataset Coverage

| Metric | Value |
| --- | ---: |
| Study period | 2013-01-01 to 2023-12-31 |
| Monthly files | 132 |
| Raw rows | 14,750,241 |
| Reference trading sessions | 2,768 |
| Reference sessions with observations | 2,744 |
| Missing reference observations | 24 |
| Observed early-close dates requiring clock review | 21 |

Raw rows are not the number of selected hedge trades. Call and put observations
are separated during preparation, then filtered and selected for different
parts of the experiment.

## Quote and Timestamp Checks

Headers and dates are standardized before prices are used. The audit compares
the Unix quote timestamp with the vendor's readable timestamp in New York time.
It also checks the stated quote date, positive index marks, strike and expiry
fields, duplicate contract keys and consistency of the daily index mark.

Bid-ask checks distinguish crossed or invalid quotes, locked quotes and zero
bids. These conditions are recorded explicitly. Entry selection requires usable
two-sided quotes; eligible zero-bid observations can be retained separately for
endpoint bounds.

The standard observation clock is 16:00 New York. Early-close dates need
separate review because that clock does not describe every reference session.
The session policy carries those distinctions into the historical study.

## Contract Identity and Missing Sessions

The files do not establish a verified SPX/SPXW root for each contract. The
prepared data therefore uses `UNKNOWN`. A contract is tracked by root, expiry,
strike and option kind, with settlement treated under the assumption recorded
in [Assumptions and Limitations](assumptions.md).

Holding periods follow the reference trading calendar. A missing observation
is not replaced by the next available date or a carried-forward option mark.
Affected hedge paths retain an incomplete status and a reason in coverage.

## Calibration Quotes

Put-call pairs near the money are used to estimate an expiry forward under the
chosen discount factor. The preparation records parity-band inconsistencies
and whether the fitted forward lies outside those bands.

An out-of-the-money quote is selected at each calibration strike and converted
to an equivalent call using parity. Its original bid-ask spread is retained for
calibration weighting and residual checks. The calibration and hedge-entry
panels serve different purposes and need not contain the same contracts.

## Hedge-Entry Selection

The default entry basket targets 21, 35 and 45 calendar days to expiry and
log spot-moneyness values of -0.02, 0 and +0.02, for both calls and puts.
Eligible contracts lie within 14–45 days and the selection window. The nearest
available expiry and strike are chosen using current-date information, with
deterministic tie-breaking.

Different target buckets can select the same contract. Those selections are
deduplicated by entry identity rather than counted as additional trades.
Once entered, the historical path follows that fixed contract.

## Saved Inputs

The study records the configuration, source and input hashes when it is frozen.
Monthly preparation and daily decisions are cached separately. The notebooks
resolve relocated outputs from their study folder and verify
producer pins before consumption. The frozen source and original configuration
are retained separately; migration does not alter the study identity.

The [methodology](methods.md) describes how these inputs become hedge decisions;
[validation](validation.md) describes the checks on those calculations.

## Acquisition and file identity

I downloaded [SPX Option Chains](https://www.optionsdx.com/product/spx-option-chain/)
from OptionsDX. Select End of Day for 2013 through 2023. Extract the monthly
CSV-formatted text files to `scratch/data/raw/spx_eod_YYYYMM.txt` without
resaving them. Keep the order receipt, download date and original archives
privately. Store revised downloads separately. The [input manifest](tables/input_manifest.csv)
lists byte counts, SHA-256 digests, rows and date ranges. All 132 files
(5,251,618,045 bytes) matched the frozen study. That check establishes which
edition I used, not whether a new order delivers identical bytes.

The repository licence covers code. The [public terms](https://www.optionsdx.com/terms/)
do not establish redistribution rights for these quotes. Keep chains and
daily extracts private unless your licence expressly permits sharing.

The 33 [fields](https://www.optionsdx.com/option-chain-field-definitions/)
have the same order in every month. Strip brackets and surrounding whitespace
from headers. Read QUOTE_UNIXTIME and EXPIRE_UNIX as integer seconds since the
Unix epoch, QUOTE_DATE and EXPIRE_DATE as ISO dates, QUOTE_READTIME as New York
wall time and C_SIZE/P_SIZE as text. Other fields are nullable numbers.
Each row pairs calls and puts at one expiry and strike. Preserve nulls and
the source row when reshaping. No date/expiry/strike key repeated.

## Independent checks

Of 29,500,482 call and put sides, 4,481 lacked finite bid–ask pairs, 352
were crossed and 22,326 were locked. July through October 2022 accounted for
22,320 locked sides. A further 1,900,374 had a zero bid and positive ask.
These counts precede selection. No date contained multiple index marks.

All quote and expiry epochs correspond to 16:00 New York. For 4,372,310
rows the UTC interval differed from whole calendar days by an hour.
Vendor DTE agreed with elapsed days within 0.0051 day. Neither clock
identifies a series. [Cboe specifications](https://www.cboe.com/tradable-products/sp-500/spx-options/spx-specifications/)
distinguish standard AM contracts, which generally stop trading on the
preceding business day and settle from constituent opening trades, from
PM SPXW contracts that generally trade until the expiry close. Historical
identification needs dated series records, including the [2017 conversion](https://cdn.cboe.com/resources/regulation/circulars/regulatory/RG17-054.pdf).
The files lack last trading times and official settlement values.

I compared UNDERLYING_LAST with the [Cboe SPX close](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv)
using 10,000 × (mark / close − 1). Ten observed dates fell outside the
reference calendar. Across 2,744 matched sessions the median absolute gap
was 0.788 bp, the 95th percentile 3.190 bp and the maximum 33.610 bp.
The four gaps over 10 bp occurred on 29 January 2016, 28 February 2019,
18 March 2020 and 30 September 2022. A close and a snapshot can differ;
neither series establishes the cause. The [report](report.md) measures
sensitivity to omitting exposed cohorts.

On 28 February 2019, substituting the Cboe close for spot changed membership
of 36 raw rows in the calibration window and 27 in the entry window before
quality filters. These counts are not changes in executed positions.
