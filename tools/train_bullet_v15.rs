//! AegisChess v15 Bullet CUDA Trainer
//! Architecture: AEGISNN6 — (16x768 -> 1024)x2 Pairwise -> L1(16) SCReLU -> 8 + Direct Skip + 8-Bucket PSQT
//!
//! Designed for fast, resumable Colab T4/L4/A100 sessions on bulletformat (.data) shards.
//!
//! Environment variables:
//!   AEGIS_DATA_FILES   Comma-separated list of .data shard paths (required)
//!   AEGIS_OUT_DIR      Checkpoint output directory (default: "checkpoints")
//!   AEGIS_NET_ID       Run identifier (default: "aegis-v15-1024pw-l16-psqt")
//!   AEGIS_SUPERBATCHES Total superbatches to train (default: 240 = 24.0B pos)
//!   AEGIS_START_SB     Starting superbatch, 1-indexed (default: 1)
//!   AEGIS_RESUME_CKPT  Optional checkpoint directory to resume optimiser state from
//!   AEGIS_SAVE_RATE    Save checkpoint every N superbatches (default: 10)
//!   AEGIS_THREADS      CPU dataloader threads (default: 2)
//!   AEGIS_WDL          WDL blend weight in [0.0, 1.0] (default: 0.35)
//!   AEGIS_LR_START     Initial learning rate (default: 0.001)
//!   AEGIS_LR_END       Final cosine learning rate (default: 0.00002)

use std::env;

use bullet_lib::{
    game::{
        inputs::{ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

const HIDDEN_SIZE: usize = 1024;
const L1_SIZE: usize = 16;
const NUM_OUTPUT_BUCKETS: usize = 8;

// Exact mapping to AegisChess's king_bucket_16() in include/nnue.hpp.
// Bullet indexes mirrored files as [a/h, b/g, c/f, d/e] per rank (0..7).
// AegisChess assigns e/d -> 0, f/c -> 1, g/b -> 2, h/a -> 3 on rank 0, etc.
#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
     3,  2,  1,  0, // rank 1 (a1/h1=3, b1/g1=2, c1/f1=1, d1/e1=0)
     7,  6,  5,  4, // rank 2
     9,  9,  8,  8, // rank 3
    11, 11, 10, 10, // rank 4
    13, 13, 12, 12, // rank 5
    13, 13, 12, 12, // rank 6
    15, 15, 14, 14, // rank 7
    15, 15, 14, 14, // rank 8
];

const NUM_INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let data_csv = env::var("AEGIS_DATA_FILES")
        .expect("Set AEGIS_DATA_FILES to a comma-separated list of .data shard paths");
    let data_files: Vec<String> = data_csv
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    assert!(!data_files.is_empty(), "AEGIS_DATA_FILES must not be empty");
    let data_refs: Vec<&str> = data_files.iter().map(String::as_str).collect();

    let out_dir = env::var("AEGIS_OUT_DIR").unwrap_or_else(|_| "checkpoints".to_string());
    let net_id = env::var("AEGIS_NET_ID").unwrap_or_else(|_| "aegis-v15-1024pw-l16-psqt".to_string());
    let superbatches: usize = env_parse("AEGIS_SUPERBATCHES", 240);
    let start_sb: usize = env_parse("AEGIS_START_SB", 1);
    let save_rate: usize = env_parse("AEGIS_SAVE_RATE", 10);
    let threads: usize = env_parse("AEGIS_THREADS", 2);
    let wdl_prop: f32 = env_parse("AEGIS_WDL", 0.35);
    let initial_lr: f32 = env_parse("AEGIS_LR_START", 0.001);
    let final_lr: f32 = env_parse("AEGIS_LR_END", 0.00002);
    let resume_ckpt = env::var("AEGIS_RESUME_CKPT").ok().filter(|s| !s.is_empty());

    println!(
        "AegisChess v15 Bullet Trainer | arch=AEGISNN6 (16x768 -> {HIDDEN_SIZE})x2 Pairwise -> \
         L1({L1_SIZE}) SCReLU -> {NUM_OUTPUT_BUCKETS} + Skip + PSQT | \
         shards={} | sb={start_sb}..={superbatches} | wdl={wdl_prop} | lr={initial_lr}->{final_lr}",
        data_refs.len()
    );

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        // Save merged float32 weights into quantised.bin so convert_bullet_to_aegis.py
        // can perform SWA checkpoint averaging, Aegis horizontal-mirror alignment,
        // and arbitrary --eval-scale calibration without retraining.
        .save_format(&[
            SavedFormat::id("l0w").transform(|store, weights| {
                let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
            }),
            SavedFormat::id("l0b"),
            SavedFormat::id("psqtw").transform(|store, weights| {
                let factoriser = store.get("psqt_f").values.f32().repeat(NUM_INPUT_BUCKETS);
                weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
            }),
            SavedFormat::id("l1w").transpose(),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("skipw").transpose(),
            SavedFormat::id("skipb"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            // 1. Shared 768->H factoriser + 16-bucket Feature Transformer
            let l0f = builder.new_weights("l0f", Shape::new(HIDDEN_SIZE, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, HIDDEN_SIZE);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(NUM_INPUT_BUCKETS);

            // 2. 8-bucket PSQT dual head with shared 768->8 factoriser
            // psqt.forward(stm) - psqt.forward(ntm) cancels psqt.bias identically.
            let psqt_f = builder.new_weights("psqt_f", Shape::new(NUM_OUTPUT_BUCKETS, 768), InitSettings::Zeroed);
            let mut psqt = builder.new_affine("psqt", 768 * NUM_INPUT_BUCKETS, NUM_OUTPUT_BUCKETS);
            psqt.weights = psqt.weights + psqt_f.repeat(NUM_INPUT_BUCKETS);

            // 3. Bucketed 2-layer head: Pairwise(1024) -> L1(16) SCReLU -> L2(1) + Direct Skip(1024 -> 1)
            let l1 = builder.new_affine("l1", HIDDEN_SIZE, L1_SIZE * NUM_OUTPUT_BUCKETS);
            let l2 = builder.new_affine("l2", L1_SIZE, NUM_OUTPUT_BUCKETS);
            let skip = builder.new_affine("skip", HIDDEN_SIZE, NUM_OUTPUT_BUCKETS);

            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft(stm_inputs, 0, HIDDEN_SIZE / 2) * ft(stm_inputs, HIDDEN_SIZE / 2, HIDDEN_SIZE);
            let ntm_hidden = ft(ntm_inputs, 0, HIDDEN_SIZE / 2) * ft(ntm_inputs, HIDDEN_SIZE / 2, HIDDEN_SIZE);
            let hidden_layer = stm_hidden.concat(ntm_hidden);

            let l1_out = l1.forward(hidden_layer).select(output_buckets).screlu();
            let l2_out = l2.forward(l1_out).select(output_buckets);
            let skip_out = skip.forward(hidden_layer).select(output_buckets);
            let psqt_out = psqt.forward(stm_inputs).select(output_buckets)
                - psqt.forward(ntm_inputs).select(output_buckets);

            l2_out + skip_out + psqt_out
        });

    // Clip FT weights for factoriser stability and L1 weights to [-1.98, 1.98]
    // so quantized int8_t (QB=64) L1 weights stay strictly within [-127, 127].
    let ft_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    let l1_clip = AdamWParams { max_weight: 1.98, min_weight: -1.98, ..Default::default() };
    let psqt_clip = AdamWParams { max_weight: 4.0, min_weight: -4.0, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", ft_clip);
    trainer.optimiser.set_params_for_weight("l0f", ft_clip);
    trainer.optimiser.set_params_for_weight("l1w", l1_clip);
    trainer.optimiser.set_params_for_weight("psqtw", psqt_clip);
    trainer.optimiser.set_params_for_weight("psqt_f", psqt_clip);

    if let Some(ref ckpt) = resume_ckpt {
        println!("Resuming optimiser & weights from checkpoint: {ckpt}");
        trainer.load_from_checkpoint(ckpt);
    }

    let schedule = TrainingSchedule {
        net_id,
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104, // ~100M positions per superbatch
            start_superbatch: start_sb,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_prop },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: superbatches,
        },
        save_rate,
    };

    let settings = LocalSettings {
        threads,
        test_set: None,
        output_directory: &out_dir,
        batch_queue_size: 32,
    };

    let dataloader = DirectSequentialDataLoader::new(&data_refs);
    trainer.run(&schedule, &settings, &dataloader);
}
