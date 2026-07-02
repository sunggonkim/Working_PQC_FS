# Epoch Publication Comparison

- Generated: `2026-07-02T00:24:28Z`
- Overall pass: `true`
- Workload contract: `{'repetitions': 5, 'warmup': 1, 'payload_bytes': 16384, 'operation': 'unique-file write + fdatasync + readback', 'mount_options': '-f foreground FUSE via helper', 'cache_state': 'not dropped; same mounted-path contract for both modes', 'modes': ['strict', 'epoch-redo-log'], 'group_clients': 4, 'group_wait_ns': 100000}`

## strict
- Pass: `true`
- Throughput MiB/s: `6.374501146839052`
- Client p99 ns: `2697598.56`
- Client p99.9 ns: `2707151.556`
- Commit p99 ns: `747466.6799999999`
- Sync count total: `10`
- Lock hold events: `243`
- Lock-order violations: `0`
- fd_lock hold p99 <= ns: `65536`
- commit_lock hold p99 <= ns: `524288`
- epoch_barrier_lock hold p99 <= ns: `0`
- parallel_runtime_lock hold p99 <= ns: `256`

## epoch_redo_log
- Pass: `true`
- Throughput MiB/s: `5.277280296773303`
- Client p99 ns: `3437606.2`
- Client p99.9 ns: `3446352.2199999997`
- Commit p99 ns: `2545760.4`
- Sync count total: `10`
- Lock hold events: `254`
- Lock-order violations: `0`
- fd_lock hold p99 <= ns: `16384`
- commit_lock hold p99 <= ns: `1048576`
- epoch_barrier_lock hold p99 <= ns: `0`
- parallel_runtime_lock hold p99 <= ns: `512`

## strict_grouped
- Pass: `true`
- Throughput MiB/s: `0.5429756967292559`
- Client p99 ns: `110723517.06`
- Client p99.9 ns: `110739957.306`
- Commit p99 ns: `1457711.07`
- Sync count total: `8`
- Lock hold events: `144`
- Lock-order violations: `0`
- Workload kind: `concurrent_unique_file_fdatasync`
- Client count: `4`
- Max epoch append group size: `0`
- Epoch sync primitives: `[]`

## epoch_redo_log_grouped
- Pass: `true`
- Throughput MiB/s: `0.5150465238228672`
- Client p99 ns: `116623074.22`
- Client p99.9 ns: `116651692.222`
- Commit p99 ns: `114981496.66`
- Sync count total: `2`
- Lock hold events: `168`
- Lock-order violations: `0`
- Workload kind: `concurrent_unique_file_fdatasync`
- Client count: `4`
- Max epoch append group size: `2`
- Epoch sync primitives: `['none', 'syncfs']`

## Verdict

Grouped epoch redo-log amortized the metadata barrier in the concurrent mounted workload: total traced sync count is lower than strict while journal fsync remains off the foreground epoch path. Throughput is lower_or_equal and client p99 is higher_or_equal versus strict in this run, so claims must be scoped to the metrics that actually improve.

## Negative Claim Guard

This artifact is a narrow mounted-path comparison. It does not support any claim that epoch mode reduces total sync count, improves throughput, improves p99 latency, or is SOSP-ready unless the reported metrics show that result under the stated workload. A zero journal-fsync count only supports the narrower claim that strict journal publication has moved out of the foreground epoch-mode write path.
