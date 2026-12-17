//! Standalone stdin worker. The build step copies only pinned inference and calendar modules.
#![allow(dead_code)]
mod calendar;
mod chronos;
mod engine;
mod kronos;
mod safetensors;
mod store {
    pub fn err(e: impl std::fmt::Display) -> String {
        e.to_string()
    }
}
use engine::R;
use std::{
    io::{self, BufRead},
    path::Path,
};

fn main() -> R<()> {
    let p = Path::new("Models");
    let arm = std::env::args().nth(1).unwrap();
    let c = (arm == "Chronos")
        .then(|| {
            chronos::ChronosBoltModel::load(
                &p.join("chronos-bolt-small.config.json"),
                &p.join("chronos-bolt-small.safetensors"),
            )
        })
        .transpose()?;
    let k = (arm == "Kronos")
        .then(|| {
            kronos::KronosModel::load(
                &p.join("Kronos-Tokenizer-base/config.json"),
                &p.join("Kronos-Tokenizer-base/model.safetensors"),
                &p.join("Kronos-small.config.json"),
                &p.join("Kronos-small.safetensors"),
            )
        })
        .transpose()?;
    for line in io::stdin().lock().lines() {
        let (seed, bars): (u64, Vec<kronos::OhlcvBar>) =
            serde_json::from_str(&line.unwrap()).map_err(store::err)?;
        let close: Vec<_> = bars.iter().map(|b| b.close).collect();
        let mut out = Vec::new();
        for h in 1..=3 {
            if let Some(model) = &c {
                let v = model.predict_log_close(&close, h)?;
                out.push([v.pred_close, v.q10_close, v.q90_close]);
            } else {
                let v = k.as_ref().unwrap().predict_bars(&bars, h, 4, seed)?;
                out.push([v.pred_close, v.q_low_close, v.q_high_close]);
            }
        }
        println!("{}", serde_json::to_string(&out).unwrap());
    }
    Ok(())
}
