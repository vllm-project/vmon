// SPDX-License-Identifier: Apache-2.0

//! Compact statistical summary of a collection, for readers that want the
//! shape of a run without walking every sample.
//!
//! The summary is derived from the serialized [`NodeSample`], so every scalar
//! field of the report is covered without a per-field list here.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::collector::{NodeSample, TimeSample};

/// Minimum number of observations before a series is checked for outliers.
const OUTLIER_MIN_SAMPLES: usize = 10;
/// A peak this many standard deviations above the mean is reported.
const OUTLIER_SIGMA: f64 = 4.0;
/// Outliers reported per node, strongest first.
const MAX_OUTLIERS: usize = 8;

/// Field groups that exist only with an optional feature, as (field prefix,
/// name reported under `absent_features`). Their fields are zero on every
/// server without the feature, which says nothing about the run.
const FEATURE_GROUPS: &[(&str, &str)] = &[
    ("dynamo_", "dynamo"),
    ("nixl_", "nixl"),
    ("kv_fetch_", "kv_fetch"),
    ("kv_block_", "kv_block_metrics"),
];

/// Passthrough key of vLLM's NaN-logits counter. The server exports it only
/// when started with `VLLM_COMPUTE_NANS_IN_LOGITS=1`.
const CORRUPTED_REQUESTS: &str = "vllm:corrupted_requests";

/// Prefixes of the fields measured on the host (GPU and InfiniBand
/// exporters). They stay valid while vLLM itself does not answer.
const HOST_PREFIXES: &[&str] = &["gpu_", "ib_"];

/// Series that show how loaded the node was, in order of preference. Token
/// rates come first because tokens are counted as they are processed, so
/// they follow the load in time whatever the request length. The
/// time-averaged concurrency cannot be used: it books a request's whole
/// duration to the interval the request finished in, which for requests
/// longer than the scrape interval lands in the drain. The sampled `running`
/// gauge misses requests shorter than the interval and is the last resort.
const LOAD_SIGNALS: &[&str] = &["generation_tps", "prompt_tps", "running"];
/// The steady phase spans the samples at or above this share of the plateau.
const STEADY_FRACTION: f64 = 0.9;
/// A steady phase shorter than this is not trusted; statistics then cover the
/// whole collection.
const MIN_STEADY_SAMPLES: usize = 5;

/// Observations of one series: (elapsed seconds, value).
type Series = Vec<(f64, f64)>;

#[derive(Default)]
struct NodeSeries {
    present: usize,
    /// Index of the first collection sample the node appeared in.
    first_index: usize,
    vllm_unhealthy: usize,
    /// Whether a sample with vLLM answering has been recorded yet.
    vllm_seen: bool,
    /// Optional features seen on any sample, by `FEATURE_GROUPS` name.
    features: Vec<&'static str>,
    model_name: String,
    /// Windowed and instantaneous scalars.
    metrics: BTreeMap<String, Series>,
    /// Cumulative scalars (`*_total`).
    totals: BTreeMap<String, Series>,
    /// Latest value of each labeled counter map, such as finish reasons.
    breakdowns: BTreeMap<String, Value>,
    /// Passthrough series: key → field → observations.
    extra: BTreeMap<String, BTreeMap<String, Series>>,
}

/// Summarize a collection as a JSON document.
///
/// Per node it reports, for each scalar series, the mean, extremes, median,
/// 95th percentile and last value; for cumulative counters the last value and
/// the increase over the collection; the series that never left zero; and the
/// peaks that stand far above their series' mean; and `alerts`, the conditions
/// that mean something went wrong rather than merely varied.
///
/// A collection usually brackets the load: it starts before the load ramps up
/// and ends after it drains. Averaging over those edges understates the load
/// level, so the statistics cover only the steady phase when one is found
/// (`statistics_cover` says which, `phases` gives its bounds). Totals, alerts
/// and `always_zero` always describe the whole collection. Latency fields (`*_ms`) are
/// zero whenever no request finished in a window, so their statistics cover
/// only the windows that had observations. A node's first sample has no
/// earlier scrape to difference against, so its rates are zero and its
/// histograms cover everything since server start; it counts toward totals
/// but not toward the statistics. While vLLM does not answer, a node still
/// reports host metrics and its vLLM fields hold placeholders; those samples
/// count toward `vllm_unhealthy_samples` and the host statistics only.
pub fn summarize(samples: &[TimeSample]) -> Value {
    let mut nodes: BTreeMap<String, NodeSeries> = BTreeMap::new();
    for (index, sample) in samples.iter().enumerate() {
        for (addr, node) in &sample.nodes {
            nodes.entry(addr.clone()).or_default().record(index, sample.elapsed_secs, node);
        }
    }

    let duration = samples.last().map(|s| s.elapsed_secs).unwrap_or(0.0);
    let mut gaps: Vec<f64> =
        samples.windows(2).map(|w| w[1].elapsed_secs - w[0].elapsed_secs).collect();
    gaps.sort_by(f64::total_cmp);
    let interval = gaps.get(gaps.len() / 2).copied().unwrap_or(0.0);

    let nodes: Map<String, Value> = nodes
        .into_iter()
        .map(|(addr, series)| (addr, series.finish(samples.len())))
        .collect();
    json!({
        "duration_secs": round(duration),
        "sample_count": samples.len(),
        "interval_secs": round(interval),
        "nodes": nodes,
    })
}

impl NodeSeries {
    fn record(&mut self, index: usize, elapsed: f64, node: &NodeSample) {
        let first_host = self.present == 0;
        if first_host {
            self.first_index = index;
        }
        self.present += 1;
        let vllm = node.vllm_healthy;
        let first_vllm = vllm && !self.vllm_seen;
        if vllm {
            self.vllm_seen = true;
        } else {
            self.vllm_unhealthy += 1;
        }
        for (present, name) in [
            (node.has_dynamo_config, "dynamo"),
            (node.has_nixl, "nixl"),
            (node.has_kv_fetch, "kv_fetch"),
            (node.has_kv_block_metrics, "kv_block_metrics"),
        ] {
            if present && !self.features.contains(&name) {
                self.features.push(name);
            }
        }
        if !node.model_name.is_empty() {
            self.model_name.clone_from(&node.model_name);
        }
        let mut sanitized = node.clone();
        sanitized.sanitize();
        let Ok(Value::Object(fields)) = serde_json::to_value(&sanitized) else {
            return;
        };
        for (key, value) in fields {
            let host = HOST_PREFIXES.iter().any(|prefix| key.starts_with(prefix));
            if !host && !vllm {
                continue;
            }
            let first = if host { first_host } else { first_vllm };
            match value {
                Value::Number(n) => {
                    let Some(v) = n.as_f64() else { continue };
                    if key.ends_with("_total") {
                        self.totals.entry(key).or_default().push((elapsed, v));
                    } else if !first {
                        self.metrics.entry(key).or_default().push((elapsed, v));
                    }
                }
                Value::Object(map) if key == "extra" => {
                    for (series_key, metric) in map {
                        let Value::Object(metric) = metric else {
                            continue;
                        };
                        // A histogram window without observations reports
                        // zeros; leave it out instead of averaging it in.
                        if metric.get("count").and_then(Value::as_u64) == Some(0) {
                            continue;
                        }
                        let fields = self.extra.entry(series_key).or_default();
                        for (field, v) in metric {
                            if first && field != "total" {
                                continue;
                            }
                            if let Some(v) = v.as_f64() {
                                fields.entry(field).or_default().push((elapsed, v));
                            }
                        }
                    }
                }
                // Labeled counter maps: the latest value is the useful one.
                Value::Object(map) if map.values().all(Value::is_number) => {
                    self.breakdowns.insert(key, Value::Object(map));
                }
                _ => {}
            }
        }
    }

    /// Conditions that indicate a problem, each from a signal that needs no
    /// interpretation: a counter of bad events moved, or the node went away.
    fn alerts(&self, total_samples: usize) -> Vec<Value> {
        let mut alerts = Vec::new();
        // Requests whose logits contained NaN. Earlier ones matter too: on
        // stateful models the corrupted state outlives the request.
        let corrupted = self.extra.get(CORRUPTED_REQUESTS).and_then(|f| f.get("total"));
        alerts.extend(corrupted.and_then(|s| counter_alert("corrupted_requests", s, true)));
        for (name, field) in [
            ("admission_rejections", "admission_rejections_total"),
            ("preemptions", "preemptions_total"),
        ] {
            let series = self.totals.get(field);
            alerts.extend(series.and_then(|s| counter_alert(name, s, false)));
        }
        if let Some(errors) = self.metrics.get("http_error_rate") {
            if let Some(&(first_at, _)) = errors.iter().find(|&&(_, v)| v > 0.0) {
                let max = errors.iter().map(|&(_, v)| v).fold(0.0, f64::max);
                alerts.push(json!({
                    "alert": "http_errors",
                    "max_error_rate": round(max),
                    "first_at_secs": round(first_at),
                }));
            }
        }
        if self.vllm_unhealthy > 0 {
            alerts.push(json!({ "alert": "vllm_unhealthy", "samples": self.vllm_unhealthy }));
        }
        // Absence before the first appearance is start-up; after it, the node
        // dropped out of the collection.
        let expected = total_samples.saturating_sub(self.first_index);
        if expected > self.present {
            alerts.push(json!({ "alert": "node_missing", "samples": expected - self.present }));
        }
        alerts
    }

    fn finish(self, total_samples: usize) -> Value {
        let alerts = self.alerts(total_samples);
        let phase = steady_phase(&self.metrics);
        let in_phase = |series: &mut Series| {
            if let Some(phase) = &phase {
                series.retain(|&(at, _)| at >= phase.start && at <= phase.end);
            }
        };
        let mut always_zero: Vec<String> = Vec::new();
        let mut outliers: Vec<(f64, Value)> = Vec::new();
        let mut metrics = Map::new();
        for (name, mut series) in self.metrics {
            if series.iter().all(|&(_, v)| v == 0.0) {
                always_zero.push(name);
                continue;
            }
            in_phase(&mut series);
            if name.ends_with("_ms") {
                series.retain(|&(_, v)| v != 0.0);
            }
            // A series active only outside the steady phase has no statistics.
            if let Some(stats) = stats(&series) {
                outliers.extend(stats.outlier(&name));
                metrics.insert(name, stats.to_json());
            }
        }

        let mut totals = Map::new();
        for (name, series) in self.totals {
            if series.is_empty() {
                continue;
            }
            if series.iter().all(|&(_, v)| v == 0.0) {
                always_zero.push(name);
                continue;
            }
            totals.insert(name, counter_json(&series));
        }

        let mut extra = Map::new();
        for (key, fields) in self.extra {
            let mut entry = Map::new();
            let mut observed = false;
            for (field, mut series) in fields {
                observed |= series.iter().any(|&(_, v)| v != 0.0);
                if field != "total" {
                    in_phase(&mut series);
                }
                if field == "total" {
                    if !series.is_empty() {
                        entry.insert(field, counter_json(&series));
                    }
                } else if let Some(stats) = stats(&series) {
                    outliers.extend(stats.outlier(&format!("{key}.{field}")));
                    entry.insert(field, stats.to_json());
                }
            }
            if !observed {
                always_zero.push(key);
            } else if !entry.is_empty() {
                extra.insert(key, Value::Object(entry));
            }
        }

        // Fields of features the server does not have are absent, not zero.
        let absent_features: Vec<&str> = FEATURE_GROUPS
            .iter()
            .filter(|(_, name)| !self.features.contains(name))
            .map(|&(_, name)| name)
            .collect();
        always_zero.retain(|field| {
            !FEATURE_GROUPS
                .iter()
                .any(|(prefix, name)| field.starts_with(prefix) && absent_features.contains(name))
        });

        outliers.sort_by(|a, b| b.0.total_cmp(&a.0));
        outliers.truncate(MAX_OUTLIERS);
        always_zero.sort();

        json!({
            "model_name": self.model_name,
            "samples": self.present,
            "missing_samples": total_samples.saturating_sub(self.present),
            "vllm_unhealthy_samples": self.vllm_unhealthy,
            "alerts": alerts,
            "statistics_cover": if phase.is_some() { "steady" } else { "all" },
            "phases": phase.map(|p| json!({
                "load_signal": p.signal,
                "plateau": round(p.plateau),
                "steady_start_secs": round(p.start),
                "steady_end_secs": round(p.end),
                "steady_samples": p.samples,
                "load_variation": round(p.variation),
            })),
            "metrics": metrics,
            "totals": totals,
            "breakdowns": self.breakdowns,
            "extra": extra,
            "always_zero": always_zero,
            "absent_features": absent_features,
            "outliers": outliers.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
        })
    }
}

/// Growth of a cumulative counter over a series of observations.
struct CounterGrowth {
    /// Sum of the increases between consecutive observations. After a reset
    /// the counter restarted from zero, so its new value is all increase.
    increase: f64,
    /// Times the counter went down, which is a server restart.
    resets: u32,
    /// When the first increase was observed.
    first_increase_at: Option<f64>,
}

fn counter_growth(series: &[(f64, f64)]) -> CounterGrowth {
    let mut growth = CounterGrowth {
        increase: 0.0,
        resets: 0,
        first_increase_at: None,
    };
    for pair in series.windows(2) {
        let (before, (at, after)) = (pair[0].1, pair[1]);
        let step = if after >= before {
            after - before
        } else {
            growth.resets += 1;
            after
        };
        if step > 0.0 {
            growth.increase += step;
            growth.first_increase_at.get_or_insert(at);
        }
    }
    growth
}

/// `last`, `increase` and `resets` of a cumulative counter.
fn counter_json(series: &[(f64, f64)]) -> Value {
    let growth = counter_growth(series);
    let last = series.last().map_or(0.0, |&(_, v)| v);
    json!({ "last": last, "increase": growth.increase, "resets": growth.resets })
}

/// The part of a collection during which the load held its level.
struct SteadyPhase {
    signal: &'static str,
    /// Typical load while active: the median of the non-zero samples.
    plateau: f64,
    start: f64,
    end: f64,
    samples: usize,
    /// Standard deviation of the load within the phase, relative to its mean.
    /// Near zero for one flat level; large when the phase spans several.
    variation: f64,
}

/// Find the steady phase from the first load signal that was ever non-zero:
/// from the first to the last sample at or above `STEADY_FRACTION` of the
/// plateau. Ramp-up before it and drain after it are left out.
fn steady_phase(metrics: &BTreeMap<String, Series>) -> Option<SteadyPhase> {
    let (signal, series) = LOAD_SIGNALS.iter().find_map(|&signal| {
        let series = metrics.get(signal)?;
        series.iter().any(|&(_, v)| v > 0.0).then_some((signal, series))
    })?;
    let mut active: Vec<f64> = series.iter().map(|&(_, v)| v).filter(|&v| v > 0.0).collect();
    active.sort_by(f64::total_cmp);
    let plateau = active[active.len() / 2];
    let threshold = STEADY_FRACTION * plateau;
    let start = series.iter().find(|&&(_, v)| v >= threshold)?.0;
    let end = series.iter().rev().find(|&&(_, v)| v >= threshold)?.0;
    let inside: Vec<f64> = series
        .iter()
        .filter(|&&(at, _)| at >= start && at <= end)
        .map(|&(_, v)| v)
        .collect();
    if inside.len() < MIN_STEADY_SAMPLES {
        return None;
    }
    let mean = inside.iter().sum::<f64>() / inside.len() as f64;
    let variance = inside.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / inside.len() as f64;
    Some(SteadyPhase {
        signal,
        plateau,
        start,
        end,
        samples: inside.len(),
        variation: variance.sqrt() / mean,
    })
}

/// Alert on a cumulative counter of bad events that increased during the
/// collection. With `include_earlier`, a counter that was already non-zero
/// when the collection started is reported as well.
fn counter_alert(name: &str, series: &[(f64, f64)], include_earlier: bool) -> Option<Value> {
    let last = series.last()?.1;
    let growth = counter_growth(series);
    let seen_earlier = include_earlier && series.iter().any(|&(_, v)| v > 0.0);
    if growth.increase <= 0.0 && !seen_earlier {
        return None;
    }
    Some(json!({
        "alert": name,
        "total": last,
        "increase": growth.increase,
        "first_increase_at_secs": growth.first_increase_at.map(round),
    }))
}

struct Stats {
    n: usize,
    mean: f64,
    stddev: f64,
    min: f64,
    max: f64,
    max_at_secs: f64,
    p50: f64,
    p95: f64,
    last: f64,
}

/// Statistics of a series, or `None` when it is empty or never left zero.
fn stats(series: &[(f64, f64)]) -> Option<Stats> {
    let last = series.last()?.1;
    if series.iter().all(|&(_, v)| v == 0.0) {
        return None;
    }
    let n = series.len();
    let mean = series.iter().map(|&(_, v)| v).sum::<f64>() / n as f64;
    let variance = series.iter().map(|&(_, v)| (v - mean).powi(2)).sum::<f64>() / n as f64;
    let (max_at_secs, max) = series.iter().copied().fold((0.0, f64::NEG_INFINITY), |best, cur| {
        if cur.1 > best.1 { cur } else { best }
    });
    let mut sorted: Vec<f64> = series.iter().map(|&(_, v)| v).collect();
    sorted.sort_by(f64::total_cmp);
    // Nearest-rank percentile.
    let pct = |q: f64| sorted[((q * n as f64).ceil() as usize).clamp(1, n) - 1];
    Some(Stats {
        n,
        mean,
        stddev: variance.sqrt(),
        min: sorted[0],
        max,
        max_at_secs,
        p50: pct(0.5),
        p95: pct(0.95),
        last,
    })
}

impl Stats {
    fn to_json(&self) -> Value {
        json!({
            "n": self.n,
            "mean": round(self.mean),
            "min": round(self.min),
            "p50": round(self.p50),
            "p95": round(self.p95),
            "max": round(self.max),
            "max_at_secs": round(self.max_at_secs),
            "last": round(self.last),
        })
    }

    /// The series' peak, when it stands far above the mean, with its score.
    fn outlier(&self, name: &str) -> Option<(f64, Value)> {
        if self.n < OUTLIER_MIN_SAMPLES || self.stddev <= 0.0 {
            return None;
        }
        let sigma = (self.max - self.mean) / self.stddev;
        (sigma >= OUTLIER_SIGMA).then(|| {
            (
                sigma,
                json!({
                    "metric": name,
                    "at_secs": round(self.max_at_secs),
                    "value": round(self.max),
                    "mean": round(self.mean),
                    "sigma": round(sigma),
                }),
            )
        })
    }
}

/// Round a statistic to six significant digits; the summary is for reading,
/// not replay. Cumulative totals are reported exactly.
fn round(v: f64) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return 0.0;
    }
    let scale = 10f64.powi(5 - v.abs().log10().floor() as i32);
    (v * scale).round() / scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use vmon_core::extra::ExtraMetric;

    const NODE: &str = "192.0.2.1:8000";

    fn sample(elapsed: f64, node: Option<NodeSample>) -> TimeSample {
        TimeSample {
            elapsed_secs: elapsed,
            timestamp_ms: 0,
            nodes: node.map(|n| (NODE.to_string(), n)).into_iter().collect::<HashMap<_, _>>(),
            mooncake: None,
            mooncakes: Vec::new(),
        }
    }

    fn node(i: u64) -> NodeSample {
        let mut n = NodeSample {
            vllm_healthy: true,
            model_name: "example-model".to_string(),
            running: 8.0,
            // One window without finished requests, and one latency spike.
            ttft_p50_ms: match i {
                3 => 0.0,
                15 => 5000.0,
                _ => 100.0,
            },
            generation_tps: if i == 15 { 9000.0 } else { 1000.0 + i as f64 },
            generation_tokens_total: 1_000 + 500 * i,
            ..NodeSample::default()
        };
        n.success_by_reason.insert("stop".to_string(), 10 * i);
        n.extra.insert(
            "vllm:example_bytes{tier=\"cpu\"}".to_string(),
            ExtraMetric::Counter {
                total: 100.0 * i as f64,
                per_sec: 50.0,
            },
        );
        n.extra.insert(
            "vllm:example_seconds".to_string(),
            ExtraMetric::Histogram {
                count: if i.is_multiple_of(2) { 4 } else { 0 },
                mean: if i.is_multiple_of(2) { 2.0 } else { 0.0 },
                p50: if i.is_multiple_of(2) { 2.0 } else { 0.0 },
                p90: 0.0,
                p99: 0.0,
            },
        );
        n
    }

    fn summary() -> Value {
        let mut samples: Vec<TimeSample> =
            (0..20).map(|i| sample(2.0 * i as f64, Some(node(i)))).collect();
        samples.push(sample(40.0, None));
        summarize(&samples)
    }

    #[test]
    fn reports_run_shape_and_node_presence() {
        let s = summary();
        assert_eq!(s["sample_count"], 21);
        assert_eq!(s["duration_secs"], 40.0);
        assert_eq!(s["interval_secs"], 2.0);
        let n = &s["nodes"][NODE];
        assert_eq!(n["model_name"], "example-model");
        assert_eq!(n["samples"], 20);
        assert_eq!(n["missing_samples"], 1);
        assert_eq!(n["vllm_unhealthy_samples"], 0);
    }

    #[test]
    fn separates_windowed_metrics_totals_and_zero_series() {
        let n = &summary()["nodes"][NODE];
        assert_eq!(n["metrics"]["running"]["mean"], 8.0);
        assert_eq!(n["metrics"]["generation_tps"]["max"], 9000.0);
        assert_eq!(n["metrics"]["generation_tps"]["max_at_secs"], 30.0);
        assert_eq!(n["totals"]["generation_tokens_total"]["last"], 10_500.0);
        assert_eq!(n["totals"]["generation_tokens_total"]["increase"], 9_500.0);
        assert_eq!(n["breakdowns"]["success_by_reason"]["stop"], 190);
        let zero: Vec<&str> = n["always_zero"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(zero.contains(&"waiting") && zero.contains(&"prompt_tokens_total"));
        assert!(!zero.iter().any(|f| f.starts_with("nixl_") || f.starts_with("dynamo_")));
        assert_eq!(
            n["absent_features"],
            json!(["dynamo", "nixl", "kv_fetch", "kv_block_metrics"])
        );
        assert!(n["metrics"].get("waiting").is_none());
    }

    #[test]
    fn latency_statistics_skip_windows_without_observations() {
        let n = &summary()["nodes"][NODE];
        let ttft = &n["metrics"]["ttft_p50_ms"];
        // 20 samples, minus the first one and the idle window.
        assert_eq!(ttft["n"], 18);
        assert_eq!(ttft["min"], 100.0);
        // The idle histogram windows of the passthrough series are skipped too.
        assert_eq!(n["extra"]["vllm:example_seconds"]["mean"]["n"], 9);
        assert_eq!(n["extra"]["vllm:example_seconds"]["mean"]["mean"], 2.0);
    }

    #[test]
    fn reports_passthrough_counters_and_outliers() {
        let n = &summary()["nodes"][NODE];
        let bytes = &n["extra"]["vllm:example_bytes{tier=\"cpu\"}"];
        assert_eq!(bytes["per_sec"]["mean"], 50.0);
        assert_eq!(bytes["total"]["increase"], 1900.0);
        let outliers: Vec<&str> = n["outliers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["metric"].as_str().unwrap())
            .collect();
        assert!(outliers.contains(&"ttft_p50_ms") && outliers.contains(&"generation_tps"));
        assert_eq!(n["outliers"][0]["at_secs"], 30.0);
    }

    /// Idle, ramp-up, a flat level of 16, drain, idle.
    fn bracketed_load(i: u64) -> f64 {
        match i {
            0..=2 => 0.0,
            3 => 4.0,
            4 => 8.0,
            5..=24 => 16.0,
            25 => 6.0,
            _ => 0.0,
        }
    }

    #[test]
    fn statistics_cover_the_steady_phase_only() {
        let samples: Vec<TimeSample> = (0..30)
            .map(|i| {
                let load = bracketed_load(i);
                let n = NodeSample {
                    vllm_healthy: true,
                    avg_requests_in_flight: load,
                    generation_tps: 100.0 * load,
                    // Errors during the drain: outside the statistics, but
                    // still an alert and not "always zero".
                    http_error_rate: if i == 26 { 0.5 } else { 0.0 },
                    generation_tokens_total: 1000 * i,
                    ..NodeSample::default()
                };
                sample(2.0 * i as f64, Some(n))
            })
            .collect();
        let n = &summarize(&samples)["nodes"][NODE];

        assert_eq!(n["statistics_cover"], "steady");
        assert_eq!(
            n["phases"],
            json!({
                "load_signal": "generation_tps",
                "plateau": 1600.0,
                "steady_start_secs": 10.0,
                "steady_end_secs": 48.0,
                "steady_samples": 20,
                "load_variation": 0.0,
            })
        );
        let tps = &n["metrics"]["generation_tps"];
        assert_eq!(
            (&tps["n"], &tps["mean"], &tps["min"]),
            (&json!(20), &json!(1600.0), &json!(1600.0))
        );
        // Whole-collection facts are unaffected by the phase.
        assert_eq!(n["totals"]["generation_tokens_total"]["increase"], 29_000.0);
        assert_eq!(n["alerts"][0]["alert"], "http_errors");
        assert!(n["metrics"].get("http_error_rate").is_none());
        let zero = n["always_zero"].as_array().unwrap();
        assert!(!zero.contains(&json!("http_error_rate")));
    }

    #[test]
    fn statistics_cover_everything_without_a_usable_steady_phase() {
        // Too short for a steady phase to be trusted.
        let samples: Vec<TimeSample> = (0..4)
            .map(|i| {
                let n = NodeSample {
                    generation_tps: 800.0,
                    vllm_healthy: true,
                    ..NodeSample::default()
                };
                sample(2.0 * i as f64, Some(n))
            })
            .collect();
        let n = &summarize(&samples)["nodes"][NODE];
        assert_eq!(n["statistics_cover"], "all");
        assert_eq!(n["phases"], Value::Null);
        assert_eq!(n["metrics"]["generation_tps"]["n"], 3);
    }

    #[test]
    fn long_requests_do_not_move_the_steady_phase_into_the_drain() {
        // Ten 100-second requests start one second apart and are scraped
        // every second. Tokens flow from the start, but each request's
        // duration is booked when it finishes, at seconds 100..=109.
        let samples: Vec<TimeSample> = (0..=115)
            .map(|i| {
                let active = (0..10).filter(|start| (*start..start + 100).contains(&i)).count();
                let n = NodeSample {
                    vllm_healthy: true,
                    generation_tps: 50.0 * active as f64,
                    running: active as f64,
                    avg_requests_in_flight: if (100..=109).contains(&i) { 100.0 } else { 0.0 },
                    ..NodeSample::default()
                };
                sample(i as f64, Some(n))
            })
            .collect();
        let n = &summarize(&samples)["nodes"][NODE];
        assert_eq!(n["phases"]["load_signal"], "generation_tps");
        assert_eq!(n["phases"]["steady_start_secs"], 8.0);
        assert_eq!(n["phases"]["steady_end_secs"], 100.0);
        // Averaged over the busy period, the booked durations give the real
        // concurrency rather than the burst of 100.
        let in_flight = n["metrics"]["avg_requests_in_flight"]["mean"].as_f64().unwrap();
        assert!(in_flight < 10.0, "{in_flight}");
    }

    fn alerts_of(samples: &[TimeSample]) -> Value {
        summarize(samples)["nodes"][NODE]["alerts"].clone()
    }

    fn corrupted(total: f64) -> ExtraMetric {
        ExtraMetric::Counter {
            total,
            per_sec: 0.0,
        }
    }

    #[test]
    fn a_clean_run_has_no_alerts() {
        // Preemptions from before the collection are not this run's problem.
        let samples: Vec<TimeSample> = (0..12)
            .map(|i| {
                let mut n = node(i);
                n.preemptions_total = 7;
                // The node appears two ticks into the collection.
                sample(2.0 * i as f64, (i >= 2).then_some(n))
            })
            .collect();
        assert_eq!(alerts_of(&samples), json!([]));
    }

    #[test]
    fn alerts_report_bad_event_counters_with_their_onset() {
        let samples: Vec<TimeSample> = (0..12)
            .map(|i| {
                let mut n = node(i);
                n.extra.insert(
                    CORRUPTED_REQUESTS.to_string(),
                    corrupted(if i >= 8 { 2.0 } else { 0.0 }),
                );
                n.admission_rejections_total = if i >= 5 { 10 * i } else { 0 };
                n.http_error_rate = if i == 9 { 0.25 } else { 0.0 };
                sample(2.0 * i as f64, Some(n))
            })
            .collect();
        assert_eq!(
            alerts_of(&samples),
            json!([
                {
                    "alert": "corrupted_requests",
                    "total": 2.0,
                    "increase": 2.0,
                    "first_increase_at_secs": 16.0,
                },
                {
                    "alert": "admission_rejections",
                    "total": 110.0,
                    "increase": 110.0,
                    "first_increase_at_secs": 10.0,
                },
                { "alert": "http_errors", "max_error_rate": 0.25, "first_at_secs": 18.0 },
            ])
        );
    }

    #[test]
    fn alerts_report_earlier_corruption_and_node_dropout() {
        let samples: Vec<TimeSample> = (0..12)
            .map(|i| {
                let mut n = node(i);
                n.extra.insert(CORRUPTED_REQUESTS.to_string(), corrupted(3.0));
                n.vllm_healthy = i != 4;
                // The node drops out for the last two ticks.
                sample(2.0 * i as f64, (i < 10).then_some(n))
            })
            .collect();
        assert_eq!(
            alerts_of(&samples),
            json!([
                {
                    "alert": "corrupted_requests",
                    "total": 3.0,
                    "increase": 0.0,
                    "first_increase_at_secs": null,
                },
                { "alert": "vllm_unhealthy", "samples": 1 },
                { "alert": "node_missing", "samples": 2 },
            ])
        );
    }

    #[test]
    fn bad_events_before_a_restart_still_alert() {
        let samples: Vec<TimeSample> = (0..12)
            .map(|i| {
                let mut n = node(i);
                // Five corrupted requests, then the server restarts.
                let total = if (4..8).contains(&i) { 5.0 } else { 0.0 };
                n.extra.insert(CORRUPTED_REQUESTS.to_string(), corrupted(total));
                n.preemptions_total = match i {
                    0..=2 => 0,
                    3..=7 => 4,
                    _ => 1,
                };
                sample(2.0 * i as f64, Some(n))
            })
            .collect();
        assert_eq!(
            alerts_of(&samples),
            json!([
                {
                    "alert": "corrupted_requests",
                    "total": 0.0,
                    "increase": 5.0,
                    "first_increase_at_secs": 8.0,
                },
                {
                    "alert": "preemptions",
                    "total": 1.0,
                    "increase": 5.0,
                    "first_increase_at_secs": 6.0,
                },
            ])
        );
        let totals = &summarize(&samples)["nodes"][NODE]["totals"];
        assert_eq!(
            totals["preemptions_total"],
            json!({ "last": 1.0, "increase": 5.0, "resets": 1 })
        );
    }

    #[test]
    fn samples_without_vllm_keep_host_metrics_only() {
        // vLLM answers from the third tick and is down for the last four,
        // while the GPU exporter answers throughout.
        let samples: Vec<TimeSample> = (0..12)
            .map(|i| {
                let healthy = (2..8).contains(&i);
                let mut n = if healthy {
                    node(i)
                } else {
                    NodeSample::default()
                };
                n.gpu_utilization = Some(50.0);
                sample(2.0 * i as f64, Some(n))
            })
            .collect();
        let s = summarize(&samples);
        let n = &s["nodes"][NODE];
        assert_eq!(n["vllm_unhealthy_samples"], 6);
        // Ticks 3..=7: the first answering tick has no baseline. They are
        // also the steady phase, which bounds the host statistics too.
        assert_eq!(n["statistics_cover"], "steady");
        assert_eq!(n["metrics"]["gpu_utilization"]["n"], 5);
        assert_eq!(n["metrics"]["generation_tps"]["n"], 5);
        assert_eq!(n["metrics"]["generation_tps"]["min"], 1003.0);
        assert_eq!(
            n["totals"]["generation_tokens_total"],
            json!({ "last": 4500.0, "increase": 2500.0, "resets": 0 })
        );
        assert_eq!(n["breakdowns"]["success_by_reason"]["stop"], 70);
        assert!(!n["always_zero"].as_array().unwrap().contains(&json!("generation_tokens_total")));
    }

    #[test]
    fn empty_collection_summarizes_to_no_nodes() {
        let s = summarize(&[]);
        assert_eq!(s["sample_count"], 0);
        assert!(s["nodes"].as_object().unwrap().is_empty());
    }
}
