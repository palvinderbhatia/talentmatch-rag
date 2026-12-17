# Source data

Everything in `data/source/` is input: copied once, never edited. Generated files go to
`data/processed/`.

## `talentmatch/`

Copied on 2026-12-16 from the TalentMatch project (commit `c0db6d3`):

| Path here | Copied from (in TalentMatch) |
|---|---|
| `small-seed42/`, `tiny-seed42/` | `data/processed/synthetic/<dataset>/`: `public/`, `documents/`, `oracle/`, `manifest.json`, `simulation.json` |
| `taxonomy/skills.json` | `data/taxonomy/skills.json` (version 1.0.0, 283 skills) |

Left out: `pii/` (names and emails of candidates; not needed here), `reports/`, and the
`laptop-seed42` dataset (100K candidates, 103 MB).

`CHECKSUMS.sha256` holds the SHA-256 of every copied file. Check with:

    cd data/source/talentmatch && shasum -a 256 -c CHECKSUMS.sha256

The files listed in each `manifest.json` also match the hashes the generator recorded.

What the folders hold:
- `public/`: what a job platform would see (jobs, companies, recruiters, candidates,
  applications, events). Used to build the index and as queries.
- `documents/resumes.parquet`: resume text for every candidate (queries for retrieval).
- `oracle/`: the generator's hidden ground truth (true skills, fit, impressions). Never
  indexed or used as input; only for evaluation.

The data is synthetic and contains no real people: names come from Faker (en_IN), emails
use the reserved `example.com` domain.

## Attribution

`taxonomy/skills.json` is a derived work that includes information from the O*NET 31.0
Database by the U.S. Department of Labor, Employment and Training Administration
(USDOL/ETA), used under the CC BY 4.0 license. O*NET is a trademark of USDOL/ETA.
USDOL/ETA has not approved, endorsed, or tested these modifications.

The synthetic datasets were generated with market statistics derived from the Stack
Overflow Developer Survey 2026 (Stack Exchange Inc.), published under the Open Database
License (ODbL) 1.0.
