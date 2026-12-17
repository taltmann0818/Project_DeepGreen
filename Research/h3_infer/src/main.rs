//! Persistent CPU session for the frozen graph. Match dc529b2 models/tft.rs
//! input types, 256-row batches, two threads, sector Unknown and output order.
use ort::{session::Session, value::Tensor};
use std::io::{self, Read, Write};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    ort::init_from(&args[1]).unwrap().commit();
    let mut session = Session::builder()
        .unwrap()
        .with_intra_threads(2)
        .unwrap()
        .commit_from_memory(&std::fs::read(&args[2]).unwrap())
        .unwrap();
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    loop {
        let mut size = [0u8; 4];
        stdin.read_exact(&mut size).unwrap();
        let n = u32::from_le_bytes(size) as usize;
        if n == 0 {
            break;
        }
        assert!(n <= 256);
        let mut read = |count: usize| {
            let mut b = vec![0u8; count * 4];
            stdin.read_exact(&mut b).unwrap();
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let enc = read(n * 30 * 27);
        let dec = read(n * 3 * 27);
        let scale = read(n * 2);
        let result = session
            .run(ort::inputs! {
                "enc_cont"=>Tensor::from_array(([n,30,27],enc)).unwrap(),
                "enc_cat"=>Tensor::from_array(([n,30,1],vec![11_i64;n*30])).unwrap(),
                "dec_cont"=>Tensor::from_array(([n,3,27],dec)).unwrap(),
                "dec_cat"=>Tensor::from_array(([n,3,1],vec![11_i64;n*3])).unwrap(),
                "enc_len"=>Tensor::from_array(([n],vec![30_i64;n])).unwrap(),
                "dec_len"=>Tensor::from_array(([n],vec![3_i64;n])).unwrap(),
                "target_scale"=>Tensor::from_array(([n,2],scale)).unwrap()
            })
            .unwrap();
        let (shape, v) = result["output"].try_extract_tensor::<f32>().unwrap();
        assert_eq!(**shape, [n as i64, 3, 7]);
        assert!(v.iter().all(|z| z.is_finite() && *z > 0.));
        for r in v.chunks_exact(21) {
            assert!(r[14] <= r[17] && r[17] <= r[20]);
        }
        stdout
            .write_all(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        stdout.flush().unwrap();
    }
}
