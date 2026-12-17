//! Development-only stock adapter. Build with the hash-checked app functions in rank_replay.
use std::io::{self, BufRead};
mod alpha {
    include!(env!("APP_ALPHA_FUNCTIONS"));
}

fn mean(a: &[f64]) -> f64 {
    a.iter().sum::<f64>() / a.len() as f64
}

fn main() {
    // Header per session: session, decision, known, next open, next close, SPY return, rows.
    // Rows are in stable issuer order. Realized returns never participate in ranking.
    let input = io::stdin();
    let mut lines = input.lock().lines().map(Result::unwrap);
    let mut portfolio = Vec::new();
    let mut market = Vec::new();
    let (mut nav, mut peak, mut drawdown, mut stress) = (1.0_f64, 1.0_f64, 0.0_f64, 1.0_f64);
    let mut last_exit = 0;
    while let Some(header) = lines.next() {
        let h: Vec<_> = header.split_whitespace().collect();
        let time: Vec<i64> = h[..5].iter().map(|s| s.parse().unwrap()).collect();
        let spy: f64 = h[5].parse().unwrap();
        let n: usize = h[6].parse().unwrap();
        assert!(
            n >= 10
                && spy.is_finite()
                && time[2] <= time[1]
                && time[1] < time[3]
                && time[3] < time[4]
                && last_exit < time[1]
        );
        last_exit = time[4];
        let mut scores = Vec::new();
        let mut outcomes = Vec::new();
        for _ in 0..n {
            let row = lines.next().unwrap();
            let (score, outcome) = row.split_once(' ').unwrap();
            let s: f64 = score.parse().unwrap();
            assert!(s.is_finite());
            scores.push(s);
            outcomes.push(outcome.to_string());
        }
        let ranks = alpha::rank_map_signed(&scores);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| ranks[b].total_cmp(&ranks[a]));
        let k = n / 5;
        let (mut active, mut sum) = (0, 0.);
        for &i in &order[..k] {
            if outcomes[i] != "cash" {
                let ret: f64 = outcomes[i].parse().unwrap();
                assert!(ret.is_finite() && ret > -1.);
                sum += ret;
                active += 1;
            }
        }
        assert!(active > 0);
        let gross = sum / k as f64;
        let fee = 0.001 * active as f64 / k as f64;
        let r = gross - fee;
        portfolio.push(r);
        market.push(spy);
        nav *= 1. + r;
        stress *= 1. + r - fee;
        assert!(nav > 0. && stress > 0.);
        peak = peak.max(nav);
        drawdown = drawdown.max(1. - nav / peak);
        println!(
            "{} {k} {active} {gross} {fee} {r} {spy} {nav} {stress}",
            time[0]
        );
    }
    let n = portfolio.len();
    assert!(
        n >= 5
            && market
                .iter()
                .map(|v| (v - mean(&market)).powi(2))
                .sum::<f64>()
                > 1e-14
    );
    let beta = alpha::compute_market_beta(&portfolio, &market);
    let mu = mean(&portfolio);
    let sd = (portfolio.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
    assert!(sd > 0. && beta.abs() < 5.);
    println!(
        "{} {} {} {} {}",
        252_f64.sqrt() * mu / sd,
        25200. * (mu - beta * mean(&market)),
        100. * drawdown,
        100. * (nav - 1.),
        100. * (stress - 1.)
    );
}
