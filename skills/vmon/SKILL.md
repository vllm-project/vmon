---
name: vmon
description: Collect and read vLLM serving metrics with vmon - windowed throughput, latency percentiles, queueing, cache and speculative-decoding rates per node, as a JSON time series plus a compact summary. Use when you need to measure or diagnose a running vLLM (or Dynamo) endpoint over a period, attach metrics collection to a benchmark, or read a vmon report. Not for one-off raw counter lookups (curl /metrics) or for driving load.
---

# vmon

`vmon collect` scrapes the `/metrics` endpoint of one or more vLLM servers on
an interval and writes a JSON report. It does the arithmetic that is easy to
get wrong by hand: counters become per-second rates, histograms become
percentiles of the last interval, engine labels of a data-parallel server are
combined, and upstream changes in what a counter means are already accounted
for. Use it instead of writing a scrape loop.

The interactive commands (`vmon watch`, `vmon replay`) need a terminal and a
person. Do not run them from an agent session.

## Collect

```bash
vmon collect <host> [<host> ...] -p 8000 -d 5m -i 2s \
  -o metrics.json --summary summary.json
```

- `-o` must end in `.json`; any other extension produces an HTML report for
  people.
- `--summary` writes the compact summary described below. Read it first.
- Hosts can be omitted inside a Slurm job (`SLURM_JOB_NODELIST`), or taken
  from `-j <job id>`.
- vmon also tries a GPU agent on port 9400 and node_exporter on 9100. When
  neither runs on the hosts, pass `--gpu-port 0 --ib-port 0`.
- Start vmon and the load together and let vmon run slightly longer than the
  load, so the report covers ramp-up and drain. vmon does not generate load.
- `vmon summary metrics.json` prints the summary of an existing report.
- `vmon collect --list-metrics` lists the field names; `--metrics a,b,c` keeps
  only those fields in the report.

Inside a benchmark script or a job's post-serve hook, run the load in the
background and vmon in the foreground, so a failed collection fails the step:

```bash
set -euo pipefail
mkdir -p "$OUT"
<load command> > "$OUT/load.log" 2>&1 &
vmon collect "$HOST" -p 8000 -d 240s -i 2s --gpu-port 0 --ib-port 0 \
  -o "$OUT/metrics.json" --summary "$OUT/summary.json"
wait
```

## Read the summary first

`summary.json` has one entry per node under `nodes`:

| Key | Content |
|---|---|
| `samples`, `missing_samples`, `vllm_unhealthy_samples` | How many ticks the node appeared in, was absent from, or appeared in with vLLM not answering. The first tick or two are normally missing. Ticks without vLLM count toward the GPU and InfiniBand statistics only. |
| `alerts` | Conditions that mean something went wrong, each from a counter of bad events or from the node going away. Empty on a clean run. See below. |
| `statistics_cover`, `phases` | Whether the statistics cover the `steady` phase or `all` samples, and the phase's bounds. See below. |
| `metrics` | For each windowed or instantaneous series: `n`, `mean`, `min`, `p50`, `p95`, `max`, `max_at_secs`, `last`. |
| `totals` | Cumulative counters (`*_total`): `last`, `increase` over the collection, and `resets`. A counter that went down means the server restarted: `resets` counts those, and `increase` adds up the growth before and after, so it can exceed `last`. |
| `breakdowns` | Latest value of labeled counters: finish reasons, prompt-token sources, cache tiers, HTTP status classes. |
| `extra` | The same statistics for every passthrough series (see below). |
| `always_zero` | Series that never left zero. A metric listed here was scraped and stayed zero, or the server does not export it. |
| `absent_features` | Optional features the server does not have (`dynamo`, `nixl`, `kv_fetch`, `kv_block_metrics`). Their fields are left out of `always_zero`. |
| `outliers` | Peaks at least four standard deviations above their series' mean, strongest first, with the time they occurred. |

### Alerts

Check `alerts` before reading any number. An entry is a fact, not a guess:

| `alert` | Raised when | Fields |
|---|---|---|
| `corrupted_requests` | vLLM counted requests with NaN in their logits, during the collection or before it | `total`, `increase`, `first_increase_at_secs` (null if all of it predates the collection) |
| `admission_rejections` | A queue limit rejected requests during the collection | same |
| `preemptions` | The scheduler preempted requests during the collection | same |
| `http_errors` | Any interval had non-2xx responses | `max_error_rate`, `first_at_secs` |
| `vllm_unhealthy` | The node was present but vLLM did not answer | `samples` |
| `node_missing` | The node disappeared after it had first appeared | `samples` |

After a server restart `total` is the counter's current value and can be
smaller than `increase`, which keeps the events from before the restart.

`corrupted_requests` needs the server to run with
`VLLM_COMPUTE_NANS_IN_LOGITS=1`; without it the counter does not exist and
its absence proves nothing. A server producing NaN logits keeps answering 200
and emits one token until `max_tokens`, so throughput and latency look
healthy. When a benchmark should also vouch that the output was not
degenerate, set that variable in the engine's environment and require
`alerts` to carry no `corrupted_requests` entry. If it does, the numbers of
that run describe a broken server; stop and debug the NaN instead, using
`first_increase_at_secs` to find the first bad request.

### Steady phase

A collection normally starts before the load ramps up and ends after it
drains. Averaging over those edges understates the load, so when a steady
phase is found, `metrics`, `extra` statistics and `outliers` cover only it.
`phases` reports how it was found:

- `load_signal`: the series used: `generation_tps`, else `prompt_tps`, else
  `running`. Token rates follow the load in time. The `avg_requests_*`
  fields do not, see below, so they are not used to find the phase.
- `plateau`: the median of that series while it was non-zero. The phase runs
  from the first to the last sample at or above 90% of it.
- `load_variation`: standard deviation of the load inside the phase over its
  mean. Near 0 means one flat level. A large value means the phase spans
  different load levels (a sweep, or bursts); then split the run yourself
  from `metrics.json` instead of citing one mean.

With fewer than 5 steady samples `statistics_cover` is `all` and `phases` is
null. `totals`, `alerts` and `always_zero` always describe the whole
collection.

A node's first sample has no earlier scrape to difference against, so it
counts toward `totals` but not toward the statistics; in `metrics.json` that
sample's rates are zero and its histograms cover everything since server
start.

`metrics.json` carries `meta.schema_version`. vmon refuses a report whose
version is newer than it understands; a report without one is version 1.

Go to `metrics.json` only for the time course around something the summary
points at: `samples[i].elapsed_secs` and `samples[i].nodes["<host:port>"]`.

## What the numbers mean

- **Rates and percentiles are per scrape interval**, not since server start.
  `generation_tps`, `requests_per_sec`, `ttft_p50_ms` and the rest describe
  the last `-i` seconds.
- **`running` and `waiting` are what the server reported at the instant of
  the scrape.** When requests are shorter than the scrape interval they are
  often 0 or 1 even under heavy traffic. Use `avg_requests_running`,
  `avg_requests_waiting` and `avg_requests_in_flight` for load: they are the
  request-seconds finished in the interval divided by its length, so they
  count requests that came and went between scrapes. A request's whole
  duration lands in the interval it finished in, so with requests much longer
  than the interval read these over several intervals, not one.
- **A latency of exactly 0 means no request finished in that interval**, not
  a fast request. The summary leaves those intervals out of latency
  statistics (`n` shows how many remain); do the same when reading samples.
- **Hit rates and acceptance rates hold their previous value** through
  intervals with no new queries, so they do not drop to zero when load stops.
- **`waiting` = `waiting_capacity` + `waiting_deferred`** when
  `has_waiting_by_reason` is true. Capacity means the scheduler is full;
  deferred means a transient constraint (LoRA budget, KV transfer).
- **`spec_decode_acceptance_rate`** is accepted tokens over draft tokens the
  target model verified. Newer vLLM also counts skipped and grammar-rejected
  tokens as drafted, so dividing by `spec_decode_draft_tokens_total` yourself
  understates it. Servers that do not export a verified count fall back to
  the draft count; `spec_decode_verified_tokens_total` is 0 there.
- **`prompt_tokens_cached_by_source`** splits prefix-cache hits by the tier
  that supplied them: `device`, `host`, `disk`, `p2p`,
  `external_unspecified`.
- **`*_total` fields are cumulative since the server started.** Use the
  summary's `increase`, or subtract the first sample, for the collection
  window.
- **A data-parallel server is one node.** Engine labels are summed (counts,
  counters, histograms) or averaged (`kv_cache`). `engine_metrics`, when
  present, holds the same fields per engine.

## Passthrough: `extra`

Every `vllm:` metric family without a dedicated field appears under `extra`,
keyed `name{label="value",...}` (the `engine` and `model_name` labels are
folded away). Nothing metric-specific is known about these, so each is reduced
by its Prometheus type:

| Type | Fields | Reading |
|---|---|---|
| `gauge` | `sum`, `mean` | Across engines. Counts add, so use `sum`; ratios and percentages average, so use `mean`. |
| `counter` | `total`, `per_sec` | Cumulative value and its rate over the last interval. |
| `histogram` | `count`, `mean`, `p50`, `p90`, `p99` | Observations in the last interval, in the metric's own unit (seconds stay seconds). `count` 0 means no observation. |

`*_info` families are left out. At most 256 series are kept per scrape;
`extra_dropped` counts the rest. For those, or for exact raw samples, add a
raw capture (`--raw-capture-config`, see the README) or scrape `/metrics`
once.

## Checking a collection before reporting from it

1. `alerts` is empty, or each entry is explained. A `node_missing` or
   `vllm_unhealthy` alert means the means cover only part of the run.
2. The load's own request count matches `totals.request_success_total.increase`
   (if the server was idle before the run, `last`). A mismatch means vmon and
   the load did not cover the same period or the same server.
3. A metric you intend to cite is not in `always_zero` for a reason you have
   not explained: feature off, flag missing, or a server too old to export it.
4. State the scrape interval with any percentile: a p99 of 2-second windows
   and a p99 of the whole run are different numbers.
