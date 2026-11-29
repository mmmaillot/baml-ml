# Adaptive and shadow on a 4,096-row batch

Intel(R) Xeon(R) 6985P-C CPU @ 2.30GHz, 5.92267 GiB RAM, Linux Debian GNU/Linux 13 (trixie) (6.18.35), x86_64. baml-cli 0.26.0, Python 3.12.14.

UTC run time 2026-11-28T22:49:25.132818+00:00. Native executable 40,910,520 bytes. Tool and runtime source hashes are in [metadata.json](metadata.json).

Packed Iris multinomial predict-proba. Seeded rows around one Iris input give 0 anomalies (healthy), 52 missing values (sparse, 1.27%), or a large feature shift in all 4,096 rows (shifted). Adaptive and shadow use the default cap of 64. Shadow uses two handles for the same artifact to hold prediction and trigger rates constant.

Medians across 7 fresh processes per case after one warmup, with shuffled case order. Wall time includes process startup, input/output and native recording flush. Peak RSS is measured for each child. BTEL and CAS are logical file bytes in a fresh home before querying. Full captures the whole main batch. Replayed rows count additional single-row passes. [Raw samples](samples.jsonl).

| Batch | Mode | Replayed rows | BTEL bytes | CAS bytes | Peak RSS MiB | Wall ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| healthy | semantic | 0 | 45,844 | 1,526 | 50.97 | 195.65 |
| healthy | adaptive | 0 | 54,203 | 1,526 | 51.22 | 207.15 |
| healthy | full | 0 | 46,674 | 2,254,404 | 69.80 | 273.67 |
| healthy | shadow | 0 | 60,704 | 5,054 | 57.44 | 290.91 |
| sparse | semantic | 0 | 45,841 | 1,526 | 50.98 | 199.35 |
| sparse | adaptive | 52 | 87,309 | 212,970 | 53.64 | 606.42 |
| sparse | full | 0 | 46,673 | 2,479,637 | 69.60 | 271.85 |
| sparse | shadow | 52 | 129,971 | 421,336 | 63.07 | 804.46 |
| shifted | semantic | 0 | 45,844 | 1,526 | 50.98 | 200.56 |
| shifted | adaptive | 64 | 93,855 | 260,190 | 53.99 | 699.53 |
| shifted | full | 0 | 46,676 | 2,254,404 | 69.67 | 275.93 |
| shifted | shadow | 64 | 144,423 | 515,996 | 64.62 | 919.33 |

The harness checked exact champion prediction parity, expected replay indices and [SQL stage pairs and failure evidence](sql-evidence.json) on separate small fixtures.
