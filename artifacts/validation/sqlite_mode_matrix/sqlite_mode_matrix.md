# SQLite Mode Matrix

- Overall pass: `true`
- Repetitions per row: `5`
- Transactions per repetition: `96`
- Scope: single-process SQLite on mounted AEGIS-Q; not shared mmap/WAL or broad DBMS certification.

| Mode | Size | Runs | p99 ms median | txn/s median |
|---|---:|---:|---:|---:|
| DELETE/FULL | large | 5/5 | 10.370 | 112.4 |
| DELETE/FULL | small | 5/5 | 10.595 | 112.7 |
| DELETE/NORMAL | large | 5/5 | 8.263 | 134.5 |
| DELETE/NORMAL | small | 5/5 | 8.076 | 138.6 |
| WAL/FULL | large | 5/5 | 5.667 | 232.0 |
| WAL/FULL | small | 5/5 | 4.165 | 269.9 |
| WAL/NORMAL | large | 5/5 | 6.048 | 400.5 |
| WAL/NORMAL | small | 5/5 | 4.618 | 485.9 |
