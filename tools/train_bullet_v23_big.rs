//! AegisChess v23 Dual-Net BigNet Bullet CUDA Trainer (SF17 Master Binpacks, 16 King Buckets, 2048 Pairwise)
//! Architecture: AEGISNN4 (16x768 -> 2048)x2 Pairwise -> 8 output buckets (48.04 MB)
//! Designed to pair with v23 SmallNet (16x768 -> 128 Pairwise, 3.01 MB) via Stockfish-style Dual-Net routing
//! so BigNet's +65-80 Elo/node evaluation accuracy is unlocked while SmallNet handles ~45-55% of decided nodes.
//!
//! Reuses the ~33.44 GB interleaved mix from official-stockfish/master-binpacks (ODbL) already staged on Drive:
//!   - training_data_pylon.binpack (14.4 GB)
//!   - wrongIsRight_nodes5000pv2.binpack (7.32 GB)
//!   - farseerT76.binpack (6.14 GB)
//!   - fishpack32.binpack (5.58 GB)
//! Streams .binpack natively via Bullet's SfBinpackLoader with Stockfish-standard quiet/non-check filtering.
//!
//! Environment variables:
//!   AEGIS_BINPACK_FILE Path to concatenated .binpack file (required)
//!   AEGIS_OUT_DIR      Checkpoint output directory (default: "checkpoints")
//!   AEGIS_NET_ID       Run identifier (default: "aegis-v23-big-16kb-2048pw-sfmaster")
//!   AEGIS_SUPERBATCHES Total superbatches to train (default: 500 = 50.0B samples)
//!   AEGIS_START_SB     Starting superbatch, 1-indexed (default: 1)
//!   AEGIS_RESUME_CKPT  Optional checkpoint directory to resume optimiser state from
//!   AEGIS_SAVE_RATE    Save checkpoint every N superbatches (default: 10)
//!   AEGIS_THREADS      CPU dataloader/decompression threads (default: 4)
//!   AEGIS_BUFFER_MB    Binpack shuffle buffer in MiB (default: 2048)
//!   AEGIS_WDL          WDL blend weight in [0.0, 1.0] (default: 0.25)
//!   AEGIS_LR_START     Initial learning rate (default: 0.001)
//!   AEGIS_LR_END       Final cosine learning rate (default: 0.00001)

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
    value::{
        ValueTrainerBuilder,
        loader::sfbinpack::{MoveType, PieceType, SfBinpackLoader, TrainingDataEntry},
    },
};

const HIDDEN_SIZE: usize = 2048;
const NUM_OUTPUT_BUCKETS: usize = 8;

// Exact mapping to AegisChess's king_bucket_16() in include/nnue.hpp.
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
    let binpack_file = env::var("AEGIS_BINPACK_FILE")
        .expect("Set AEGIS_BINPACK_FILE to the concatenated Stockfish .binpack path");
    assert!(!binpack_file.is_empty(), "AEGIS_BINPACK_FILE must not be empty");

    let out_dir = env::var("AEGIS_OUT_DIR").unwrap_or_else(|_| "checkpoints".to_string());
    let net_id = env::var("AEGIS_NET_ID")
        .unwrap_or_else(|_| "aegis-v23-big-16kb-2048pw-sfmaster".to_string());
    let superbatches: usize = env_parse("AEGIS_SUPERBATCHES", 500);
    let start_sb: usize = env_parse("AEGIS_START_SB", 1);
    let save_rate: usize = env_parse("AEGIS_SAVE_RATE", 10);
    let threads: usize = env_parse("AEGIS_THREADS", 4);
    let buffer_mb: usize = env_parse("AEGIS_BUFFER_MB", 2048);
    let wdl_prop: f32 = env_parse("AEGIS_WDL", 0.25);
    let initial_lr: f32 = env_parse("AEGIS_LR_START", 0.001);
    let final_lr: f32 = env_parse("AEGIS_LR_END", 0.00001);
    let resume_ckpt = env::var("AEGIS_RESUME_CKPT").ok().filter(|s| !s.is_empty());

    println!(
        "AegisChess v23 BigNet Bullet Trainer (SF17 Master Binpacks) | arch=AEGISNN4 ({NUM_INPUT_BUCKETS}x768 -> {HIDDEN_SIZE})x2 Pairwise -> {NUM_OUTPUT_BUCKETS} | \
         binpack={binpack_file} (buf={buffer_mb}MiB, threads={threads}) | sb={start_sb}..={superbatches} | wdl={wdl_prop} | lr={initial_lr}->{final_lr}"
    );

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w").transform(|store, weights| {
                let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
            }),
            SavedFormat::id("l0b"),
            SavedFormat::id("l1w").transpose(),
            SavedFormat::id("l1b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(HIDDEN_SIZE, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, HIDDEN_SIZE);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(NUM_INPUT_BUCKETS);

            let l1 = builder.new_affine("l1", HIDDEN_SIZE, NUM_OUTPUT_BUCKETS);

            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft(stm_inputs, 0, HIDDEN_SIZE / 2) * ft(stm_inputs, HIDDEN_SIZE / 2, HIDDEN_SIZE);
            let ntm_hidden = ft(ntm_inputs, 0, HIDDEN_SIZE / 2) * ft(ntm_inputs, HIDDEN_SIZE / 2, HIDDEN_SIZE);

            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });

    let ft_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    let out_clip = AdamWParams { max_weight: 1.98, min_weight: -1.98, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", ft_clip);
    trainer.optimiser.set_params_for_weight("l0f", ft_clip);
    trainer.optimiser.set_params_for_weight("l1w", out_clip);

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

    // Standard Stockfish quiet-position filter:
    // - skip opening book plies (< 16)
    // - skip in-check positions
    // - skip mate / extreme / VALUE_NONE (32002) scores (> 10000 cp)
    // - keep only quiet non-capturing normal moves
    let filter = |entry: &TrainingDataEntry| {
        entry.ply >= 16
            && !entry.pos.is_checked(entry.pos.side_to_move())
            && entry.score.unsigned_abs() <= 10000
            && entry.mv.mtype() == MoveType::Normal
            && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
    };

    let dataloader = SfBinpackLoader::new(&binpack_file, buffer_mb, threads, filter);
    trainer.run(&schedule, &settings, &dataloader);
}
