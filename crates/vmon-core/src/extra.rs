// SPDX-License-Identifier: Apache-2.0

//! Generic passthrough for `vllm:` metric families without dedicated support.
//!
//! vLLM adds metric families faster than dedicated fields can follow. Families
//! that no dedicated extractor consumes are reduced here by Prometheus type
//! alone, without knowing their meaning: gauges keep their value, counters
//! gain a per-second rate, and histograms gain windowed percentiles. Report
//! consumers get every family the server exports, and dedicated fields remain
//! the place for derived quantities that need metric-specific knowledge.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::histogram::HistogramSnapshot;
use crate::parser::{MetricFamily, MetricType, Sample};

/// Upper bound on passthrough series kept from one scrape. Metric names and
/// label values come from the remote endpoint, so the count is capped.
pub const MAX_EXTRA_SERIES: usize = 256;

/// Upper bound on one series key (`name{label="value",...}`) in bytes.
const MAX_KEY_LEN: usize = 256;

/// Labels folded away before grouping: series that differ only in these are
/// combined into one.
const AGGREGATED_LABELS: &[&str] = &["engine", "model_name", "le"];

/// One passthrough series as scraped, before windowing against the previous
/// scrape.
#[derive(Debug, Clone)]
pub enum RawExtra {
    /// Per-engine gauge values combined: their sum and how many there were.
    Gauge { sum: f64, series: u32 },
    /// Cumulative counter value, summed across engines.
    Counter(f64),
    /// Cumulative histogram, merged across engines.
    Histogram(HistogramSnapshot),
}

/// Passthrough series of one scrape, keyed by `name{label="value",...}`.
#[derive(Debug, Clone, Default)]
pub struct RawExtras {
    pub series: BTreeMap<String, RawExtra>,
    /// Series dropped because of [`MAX_EXTRA_SERIES`] or the key length bound.
    pub dropped: usize,
}

impl RawExtras {
    /// Add every series of `family`, combining samples across engine labels.
    ///
    /// `*_info` families are skipped: they carry configuration in label values
    /// rather than a measurement. Summaries are skipped because their
    /// quantiles cannot be combined across engines.
    pub fn collect_family(&mut self, family: &MetricFamily) {
        if family.name.ends_with("_info") || family.metric_type == MetricType::Summary {
            return;
        }
        let mut groups: BTreeMap<String, Vec<&Sample>> = BTreeMap::new();
        for sample in &family.samples {
            if sample.name.ends_with("_created") {
                continue;
            }
            groups.entry(series_key(&family.name, sample)).or_default().push(sample);
        }
        for (key, samples) in groups {
            if key.len() > MAX_KEY_LEN
                || (self.series.len() >= MAX_EXTRA_SERIES && !self.series.contains_key(&key))
            {
                self.dropped += 1;
                continue;
            }
            let value = match family.metric_type {
                MetricType::Histogram => {
                    let owned: Vec<Sample> = samples.into_iter().cloned().collect();
                    RawExtra::Histogram(crate::metrics::extract_histogram(&owned))
                }
                MetricType::Counter => RawExtra::Counter(samples.iter().map(|s| s.value).sum()),
                MetricType::Gauge | MetricType::Untyped | MetricType::Summary => RawExtra::Gauge {
                    sum: samples.iter().map(|s| s.value).sum(),
                    series: samples.len() as u32,
                },
            };
            self.series.insert(key, value);
        }
    }
}

/// Build `name{label="value",...}` from the labels that identify a series.
/// Labels are sorted so the key does not depend on exposition order.
fn series_key(family_name: &str, sample: &Sample) -> String {
    let mut labels: Vec<&(String, String)> = sample
        .labels
        .iter()
        .filter(|(k, _)| !AGGREGATED_LABELS.contains(&k.as_str()))
        .collect();
    if labels.is_empty() {
        return family_name.to_string();
    }
    labels.sort();
    let body: Vec<String> = labels
        .iter()
        .map(|(k, v)| format!("{k}=\"{}\"", escape_label_value(v)))
        .collect();
    format!("{family_name}{{{}}}", body.join(","))
}

/// Escape a label value the way the Prometheus text format does. The parser
/// hands over decoded values, and writing them back unescaped would let a
/// value containing `",other="` produce the key of a different label set.
fn escape_label_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

/// One passthrough series reduced for reporting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExtraMetric {
    /// `sum` adds the gauge across engines and `mean` averages it. Which one
    /// is meaningful depends on the metric: counts add, ratios average.
    Gauge { sum: f64, mean: f64 },
    /// Cumulative `total` and its rate since the previous scrape.
    Counter { total: f64, per_sec: f64 },
    /// Observations since the previous scrape, in the metric's own unit.
    Histogram {
        count: u64,
        mean: f64,
        p50: f64,
        p90: f64,
        p99: f64,
    },
}

impl ExtraMetric {
    /// Replace non-finite numbers with zero so the value serializes as JSON.
    pub fn sanitize(&mut self) {
        let fix = |v: &mut f64| {
            if !v.is_finite() {
                *v = 0.0;
            }
        };
        match self {
            Self::Gauge { sum, mean } => {
                fix(sum);
                fix(mean);
            }
            Self::Counter { total, per_sec } => {
                fix(total);
                fix(per_sec);
            }
            Self::Histogram {
                mean,
                p50,
                p90,
                p99,
                ..
            } => {
                fix(mean);
                fix(p50);
                fix(p90);
                fix(p99);
            }
        }
    }
}

/// Reduce the current scrape's passthrough series against the previous one.
/// `elapsed_secs` is the time between the two scrapes; without a previous
/// scrape, rates are zero and histograms cover everything observed so far.
pub fn reduce(
    current: &RawExtras,
    previous: Option<(&RawExtras, f64)>,
) -> BTreeMap<String, ExtraMetric> {
    current
        .series
        .iter()
        .map(|(key, raw)| {
            let prev = previous.and_then(|(p, dt)| p.series.get(key).map(|v| (v, dt)));
            let metric = match raw {
                RawExtra::Gauge { sum, series } => ExtraMetric::Gauge {
                    sum: *sum,
                    mean: sum / f64::from((*series).max(1)),
                },
                RawExtra::Counter(total) => {
                    let per_sec = match prev {
                        Some((RawExtra::Counter(before), dt)) if dt >= 0.01 => {
                            // A smaller value means the server restarted.
                            let delta = if total >= before {
                                total - before
                            } else {
                                *total
                            };
                            delta / dt
                        }
                        _ => 0.0,
                    };
                    ExtraMetric::Counter {
                        total: *total,
                        per_sec,
                    }
                }
                RawExtra::Histogram(hist) => {
                    let window = match prev {
                        Some((RawExtra::Histogram(before), _)) => hist.delta(before),
                        _ => hist.clone(),
                    };
                    ExtraMetric::Histogram {
                        count: window.count,
                        mean: window.mean(),
                        p50: window.percentile(0.5),
                        p90: window.percentile(0.9),
                        p99: window.percentile(0.99),
                    }
                }
            };
            (key.clone(), metric)
        })
        .collect()
}

/// Combine the passthrough series of several endpoints on one host.
///
/// Gauge sums and counters add. Histogram counts add and means are weighted by
/// count; percentiles cannot be merged, so the largest one is kept.
pub fn merge<'a>(
    parts: impl Iterator<Item = &'a BTreeMap<String, ExtraMetric>>,
) -> BTreeMap<String, ExtraMetric> {
    let mut merged: BTreeMap<String, ExtraMetric> = BTreeMap::new();
    let mut gauge_parts: BTreeMap<String, u32> = BTreeMap::new();
    for part in parts {
        for (key, metric) in part {
            match (merged.get_mut(key), metric) {
                (None, _) => {
                    merged.insert(key.clone(), metric.clone());
                    gauge_parts.insert(key.clone(), 1);
                }
                (
                    Some(ExtraMetric::Gauge { sum, mean }),
                    ExtraMetric::Gauge {
                        sum: other_sum,
                        mean: other_mean,
                    },
                ) => {
                    let n = gauge_parts.entry(key.clone()).or_insert(1);
                    *mean = (*mean * f64::from(*n) + other_mean) / f64::from(*n + 1);
                    *n += 1;
                    *sum += other_sum;
                }
                (
                    Some(ExtraMetric::Counter { total, per_sec }),
                    ExtraMetric::Counter {
                        total: other_total,
                        per_sec: other_rate,
                    },
                ) => {
                    *total += other_total;
                    *per_sec += other_rate;
                }
                (
                    Some(ExtraMetric::Histogram {
                        count,
                        mean,
                        p50,
                        p90,
                        p99,
                    }),
                    ExtraMetric::Histogram {
                        count: other_count,
                        mean: other_mean,
                        p50: other_p50,
                        p90: other_p90,
                        p99: other_p99,
                    },
                ) => {
                    let total = *count + other_count;
                    if total > 0 {
                        *mean = (*mean * *count as f64 + other_mean * *other_count as f64)
                            / total as f64;
                    }
                    *count = total;
                    *p50 = p50.max(*other_p50);
                    *p90 = p90.max(*other_p90);
                    *p99 = p99.max(*other_p99);
                }
                // The same key with a different type on another endpoint:
                // keep the first one seen.
                (Some(_), _) => {}
            }
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_prometheus_text;

    fn collect(input: &str) -> RawExtras {
        let mut extras = RawExtras::default();
        for family in parse_prometheus_text(input).unwrap() {
            extras.collect_family(&family);
        }
        extras
    }

    const FIRST: &str = r#"# TYPE vllm:example_usage_perc gauge
vllm:example_usage_perc{engine="0",model_name="example-model"} 0.2
vllm:example_usage_perc{engine="1",model_name="example-model"} 0.4
# TYPE vllm:example_bytes_total counter
vllm:example_bytes_total{engine="0",model_name="example-model",tier="cpu"} 100.0
vllm:example_bytes_total{engine="1",model_name="example-model",tier="cpu"} 50.0
vllm:example_bytes_total{engine="0",model_name="example-model",tier="disk"} 7.0
vllm:example_bytes_created{engine="0",model_name="example-model",tier="cpu"} 1.7e+09
# TYPE vllm:example_seconds histogram
vllm:example_seconds_bucket{engine="0",le="1.0"} 10.0
vllm:example_seconds_bucket{engine="0",le="2.0"} 10.0
vllm:example_seconds_bucket{engine="0",le="+Inf"} 10.0
vllm:example_seconds_count{engine="0"} 10.0
vllm:example_seconds_sum{engine="0"} 5.0
# TYPE vllm:example_config_info gauge
vllm:example_config_info{setting="value"} 1.0
"#;

    const SECOND: &str = r#"# TYPE vllm:example_bytes_total counter
vllm:example_bytes_total{engine="0",model_name="example-model",tier="cpu"} 160.0
vllm:example_bytes_total{engine="1",model_name="example-model",tier="cpu"} 90.0
# TYPE vllm:example_seconds histogram
vllm:example_seconds_bucket{engine="0",le="1.0"} 10.0
vllm:example_seconds_bucket{engine="0",le="2.0"} 30.0
vllm:example_seconds_bucket{engine="0",le="+Inf"} 30.0
vllm:example_seconds_count{engine="0"} 30.0
vllm:example_seconds_sum{engine="0"} 35.0
"#;

    #[test]
    fn groups_series_across_engines_and_skips_info_families() {
        let extras = collect(FIRST);
        let keys: Vec<&str> = extras.series.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                "vllm:example_bytes{tier=\"cpu\"}",
                "vllm:example_bytes{tier=\"disk\"}",
                "vllm:example_seconds",
                "vllm:example_usage_perc",
            ]
        );
        assert_eq!(extras.dropped, 0);
    }

    #[test]
    fn reduces_each_type_against_the_previous_scrape() {
        let first = collect(FIRST);
        let second = collect(SECOND);

        let initial = reduce(&first, None);
        let ExtraMetric::Gauge { sum, mean } = &initial["vllm:example_usage_perc"] else {
            panic!("expected a gauge");
        };
        assert!((sum - 0.6).abs() < 1e-9 && (mean - 0.3).abs() < 1e-9);
        assert_eq!(
            initial["vllm:example_bytes{tier=\"cpu\"}"],
            ExtraMetric::Counter {
                total: 150.0,
                per_sec: 0.0
            }
        );

        let windowed = reduce(&second, Some((&first, 2.0)));
        assert_eq!(
            windowed["vllm:example_bytes{tier=\"cpu\"}"],
            ExtraMetric::Counter {
                total: 250.0,
                per_sec: 50.0
            }
        );
        // The window holds the 20 new observations, all in the (1, 2] bucket.
        let ExtraMetric::Histogram {
            count, mean, p50, ..
        } = &windowed["vllm:example_seconds"]
        else {
            panic!("expected a histogram");
        };
        assert_eq!(*count, 20);
        assert!((mean - 1.5).abs() < 1e-9);
        assert!((p50 - 1.5).abs() < 1e-9);
    }

    #[test]
    fn bounds_series_count_and_key_length() {
        let mut input = String::from("# TYPE vllm:example_many gauge\n");
        for i in 0..(MAX_EXTRA_SERIES + 5) {
            input.push_str(&format!("vllm:example_many{{slot=\"{i}\"}} 1.0\n"));
        }
        input.push_str("# TYPE vllm:example_long gauge\n");
        input.push_str(&format!(
            "vllm:example_long{{slot=\"{}\"}} 1.0\n",
            "x".repeat(MAX_KEY_LEN)
        ));
        let extras = collect(&input);
        assert_eq!(extras.series.len(), MAX_EXTRA_SERIES);
        assert_eq!(extras.dropped, 6);
    }

    #[test]
    fn merges_endpoints_of_one_host() {
        let a = reduce(&collect(FIRST), None);
        let b = reduce(&collect(FIRST), None);
        let merged = merge([&a, &b].into_iter());
        assert_eq!(
            merged["vllm:example_bytes{tier=\"disk\"}"],
            ExtraMetric::Counter {
                total: 14.0,
                per_sec: 0.0
            }
        );
        let ExtraMetric::Gauge { sum, mean } = &merged["vllm:example_usage_perc"] else {
            panic!("expected a gauge");
        };
        assert!((sum - 1.2).abs() < 1e-9 && (mean - 0.3).abs() < 1e-9);
        let ExtraMetric::Histogram { count, .. } = &merged["vllm:example_seconds"] else {
            panic!("expected a histogram");
        };
        assert_eq!(*count, 20);
    }
    #[test]
    fn label_values_are_escaped_so_distinct_series_keep_distinct_keys() {
        let extras = collect(
            r#"# TYPE vllm:example_events_total counter
vllm:example_events_total{a="x\",b=\"y"} 1.0
vllm:example_events_total{a="x",b="y"} 2.0
vllm:example_events_total{a="line\nbreak\\"} 4.0
"#,
        );
        let keys: Vec<&str> = extras.series.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                r#"vllm:example_events{a="line\nbreak\\"}"#,
                r#"vllm:example_events{a="x",b="y"}"#,
                r#"vllm:example_events{a="x\",b=\"y"}"#,
            ]
        );
    }
}
