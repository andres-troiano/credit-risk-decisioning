# M1.2 independent fixture freeze

This directory holds the independent M1.2 synthetic acceptance fixture.

Expectations in `cases.json` were written from the pasted M1.2 endpoint, frozen interface, field definitions, and case categories. They were **not** produced by running the classifier, importing production code, or calling production helpers.

The fixture is frozen before any classifier run.

- Interface version: `m1.2-outcome-fn-v1`
- Frozen: true
- Case count: 40
- Undecided count: 8
- Adversarial case: `SYN-IND-0025`

Undecided cases have `expected = null` because the specification does not fully decide them.

## Case ids

- SYN-IND-0001
- SYN-IND-0002
- SYN-IND-0003
- SYN-IND-0004
- SYN-IND-0005
- SYN-IND-0006
- SYN-IND-0007
- SYN-IND-0008
- SYN-IND-0009
- SYN-IND-0010
- SYN-IND-0011
- SYN-IND-0012
- SYN-IND-0013
- SYN-IND-0014
- SYN-IND-0015
- SYN-IND-0016
- SYN-IND-0017
- SYN-IND-0018
- SYN-IND-0019
- SYN-IND-0020
- SYN-IND-0021
- SYN-IND-0022
- SYN-IND-0023
- SYN-IND-0024
- SYN-IND-0025
- SYN-IND-0026
- SYN-IND-0027
- SYN-IND-0028
- SYN-IND-0029
- SYN-IND-0030
- SYN-IND-0031
- SYN-IND-0032
- SYN-IND-0033
- SYN-IND-0034
- SYN-IND-0035
- SYN-IND-0036
- SYN-IND-0037
- SYN-IND-0038
- SYN-IND-0039
- SYN-IND-0040

## Undecided case ids

- SYN-IND-0015 identical duplicates
- SYN-IND-0016 conflicting duplicates where one row shows 03-99
- SYN-IND-0030 status 01 as event-free evidence
- SYN-IND-0031 unpadded status token `3`
- SYN-IND-0032 RA after an already confirmed event
- SYN-IND-0033 post-exit servicing rows after verified 01
- SYN-IND-0034 claimed `months_since_entry` disagrees with the calendar
- SYN-IND-0038 status 02 as event-free evidence
