//! Three staggered stock books. Returns are computed from marks, never options fills.
//! Each cohort is normalized by its initial gross including the SPY overlay.
use std::io::{self, BufRead};
mod alpha {
    include!(env!("APP_ALPHA_FUNCTIONS"));
}

#[derive(Default, Clone, Copy)]
struct Day {
    pnl: f64,
    traded: f64,
    short: f64,
    stale: f64,
    beta: f64,
    gross: f64,
    hedge: f64,
    market: f64,
    sleeves: usize,
}
fn parse(s: String) -> Vec<f64> {
    s.split_ascii_whitespace()
        .map(|x| x.parse().unwrap())
        .collect()
}

fn main() {
    let mut input = io::stdin().lock().lines().map(|s| parse(s.unwrap()));
    let mut book: Vec<Day> = vec![];
    let mut cohorts = Vec::new();
    let mut last = 0;
    let mut previous_spy = 0.;
    while let Some(h) = input.next() {
        // Decision index, known, decision time, rows, then open/close timestamps and prices.
        assert_eq!(h.len(), 16);
        let t = h[0] as usize;
        assert!(last == 0 || t == last + 1);
        last = t;
        let n = h[3] as usize;
        assert!(h[1] <= h[2] && h[2] < h[4] && n >= 10);
        let i = book.len().saturating_sub(2);
        book.resize(i + 3, Day::default());
        let mut scores = Vec::new();
        let mut rows = Vec::new();
        for _ in 0..n {
            let r = input.next().unwrap();
            assert!(r.len() == 10 && r[0].is_finite() && r[1].is_finite());
            scores.push(r[0]);
            rows.push(r);
        }
        let ranks = alpha::rank_map_signed(&scores);
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&a, &b| ranks[a].total_cmp(&ranks[b]));
        let k = n / 5;
        let mut legs = Vec::new();
        let mut entry_beta = 0.;
        let mut counts = [0; 2];
        for side in 0..2 {
            for j in 0..k {
                let idx = if side == 0 {
                    order[n - k + j]
                } else {
                    order[j]
                };
                let r = &rows[idx];
                if r[2].is_nan() {
                    continue;
                }
                assert!(r[2] > 0.);
                let dollar = if side == 0 { 1. } else { -1. };
                entry_beta += dollar * r[1];
                legs.push((r, dollar / r[2], r[2], r[1]));
                counts[side] += 1;
            }
        }
        assert!(counts.iter().all(|c| *c > 0));
        let unit = 1. / (legs.len() as f64 + entry_beta.abs());
        let mut hedge = 0_f64;
        let mut missing = 0;
        let mut expired = 0;
        let mut cohort = [Day::default(); 3];
        for u in 0..3 {
            let off = 4 + 4 * u;
            let (open, close) = (h[off + 2], h[off + 3]);
            assert!(open > 0. && close > 0. && h[off] < h[off + 1]);
            if u > 0 {
                assert!(h[off - 3] < h[off]);
            }
            let d = &mut cohort[u];
            book[i + u].sleeves += 1;
            let mut risk = 0.;
            let mut start_gross = 0.;
            for (r, shares, prev, beta) in legs.iter_mut() {
                let p = 1 + u * 3;
                let (mut a, mut z) = (r[p + 1], r[p + 2]);
                if a.is_nan() || z.is_nan() {
                    missing += 1;
                    a = *prev;
                    z = *prev;
                    if u == 2 {
                        expired += 1;
                        d.stale += (*shares * z).abs() * unit;
                    }
                }
                assert!(a > 0. && z > 0.);
                if r[p].is_finite() {
                    *beta = r[p];
                }
                let exposure = *shares * a * unit;
                risk += exposure * *beta;
                start_gross += exposure.abs();
                d.short += (-exposure).max(0.);
                d.pnl += *shares * (z - *prev) * unit;
                if u == 0 {
                    d.traded += exposure.abs();
                }
                if u == 2 {
                    d.traded += (*shares * z).abs() * unit;
                }
                *prev = z;
            }
            if u > 0 {
                d.pnl += hedge * (open - h[off - 1]);
            }
            let new_hedge = -risk / open;
            d.beta += risk + new_hedge * open;
            d.hedge += new_hedge * open;
            d.gross += start_gross + risk.abs();
            if u == 0 {
                assert!((start_gross + risk.abs() - 1.).abs() < 1e-8);
            }
            d.traded += (new_hedge - hedge).abs() * open;
            d.short += risk.max(0.);
            d.pnl += new_hedge * (close - open);
            if u == 2 {
                d.traded += new_hedge.abs() * close;
            }
            hedge = new_hedge;
            let market = close
                / if i + u == 0 {
                    open
                } else if u == 0 {
                    previous_spy
                } else {
                    h[off - 1]
                }
                - 1.;
            if book[i + u].sleeves > 1 {
                assert!((book[i + u].market - market).abs() < 1e-10);
            }
            book[i + u].market = market;
            if u == 0 {
                previous_spy = close;
            }
        }
        cohorts.push(cohort);
        println!("C {t} {k} {} {} {missing} {expired}", counts[0], counts[1]);
    }
    let (mut nav, mut peak, mut dd, mut stress, mut stale_nav) =
        (1_f64, 1_f64, 0_f64, 1_f64, 1_f64);
    let mut returns = Vec::new();
    let mut market = Vec::new();
    // Each new sleeve is sized in units of that day's beginning equity. Revalue original
    // notionals by replaying the separately normalized sleeve contributions.
    let (mut gross_nav, mut seats) = (1_f64, Vec::new());
    for (i, d) in book.iter().enumerate() {
        let mut a = Day::default();
        if i + 2 < book.len() {
            seats.push(nav / 3.);
        }
        for origin in i.saturating_sub(2)..=i.min(seats.len() - 1) {
            let z = cohorts[origin][i - origin];
            let f = seats[origin] / nav;
            a.pnl += z.pnl * f;
            a.traded += z.traded * f;
            a.short += z.short * f;
            a.stale += z.stale * f;
            a.beta += z.beta * f;
            a.gross += z.gross * f;
            a.hedge += z.hedge * f;
        }
        let fee = a.traded * 0.0005;
        let borrow = a.short * 0.03 / 252.;
        let ret = a.pnl - fee - borrow;
        nav *= 1. + ret;
        gross_nav *= 1. + a.pnl;
        stress *= 1. + ret - fee;
        stale_nav *= 1. + ret - a.stale;
        peak = peak.max(nav);
        dd = dd.max(1. - nav / peak);
        assert!(nav > 0. && a.beta.abs() < 1e-8);
        returns.push(ret);
        market.push(d.market);
        println!(
            "D {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
            d.sleeves,
            a.pnl,
            fee,
            borrow,
            ret,
            d.market,
            nav,
            gross_nav,
            stress,
            stale_nav,
            a.beta,
            a.gross,
            a.hedge,
            a.traded,
            a.stale
        );
    }
    let n = returns.len() as f64;
    let mu = returns.iter().sum::<f64>() / n;
    let sd = (returns.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (n - 1.)).sqrt();
    let beta = alpha::compute_market_beta(&returns, &market);
    let alpha = 25200. * (mu - beta * market.iter().sum::<f64>() / n);
    assert!(sd > 0. && beta.abs() < 5.);
    println!(
        "S {} {} {} {} {}",
        252_f64.sqrt() * mu / sd,
        alpha,
        100. * dd,
        100. * (nav - 1.),
        beta
    );
}
