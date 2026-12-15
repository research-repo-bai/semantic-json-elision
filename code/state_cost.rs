use std::{collections::hash_map::DefaultHasher, hash::{Hash, Hasher}, hint::black_box, sync::Arc, time::Instant};
use maskforge_core::{build_vocabulary, CompiledVocabulary, Compiler, CompilerOptions, TokenId};
use maskforge_core::index::VocabularyHandle;
use rustc_hash::FxHashMap;
use serde_json::{json, Value};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let round: usize = a[2].parse().unwrap();
    let mode: u8 = a[3].parse().unwrap();
    assert!([0, 2, 3].contains(&mode));
    let d: Value = serde_json::from_slice(&std::fs::read(&a[1]).unwrap()).unwrap();
    let c = d["cases"].as_array().unwrap().iter().find(|c| c["name"] == "p01").unwrap();
    let mut mapping = FxHashMap::<Vec<u8>, Vec<u32>>::default();
    for r in d["tokens"].as_array().unwrap() {
        mapping.entry(serde_json::from_value(r[1].clone()).unwrap()).or_default().push(r[0].as_u64().unwrap() as u32);
    }
    let h = VocabularyHandle::new_with_logits_vocab_size(Arc::new(build_vocabulary(d["eos"].as_u64().unwrap() as u32, mapping).unwrap()), Some(d["width"].as_u64().unwrap() as usize)).unwrap();
    black_box(h.token_slice_retained_bytes());
    let vocab = CompiledVocabulary::from_handle(h);
    let compiler = Compiler::new(CompilerOptions::default());
    let program = compiler.compile_json_schema(&c["schema"].to_string()).unwrap();
    let bound = program.bind(&vocab).unwrap();
    let mut tokens: Vec<u32> = serde_json::from_value(c["tokens"].clone()).unwrap();
    tokens.push(bound.eos_token_id().0);
    let mut mask = vec![0u8; bound.mask_word_count() * 4];
    // Same cold first + fresh warm session preparation as the formal driver.
    let mut cold = bound.start_session().unwrap(); cold.elision_set_mode(mode);
    for &id in &tokens {
        cold.write_mask_le_bytes(&mut mask).unwrap(); black_box(&mask);
        cold.advance(TokenId(id)).unwrap();
    }
    assert!(cold.is_stopped()); drop(cold);
    let mut s = bound.start_session().unwrap(); s.elision_set_mode(mode);
    let mut rows = Vec::new();
    for (step, &id) in tokens.iter().enumerate() {
        let before = s.elision_info();
        let start = Instant::now();
        s.write_mask_le_bytes(&mut mask).unwrap();
        let mask_ns = start.elapsed().as_nanos() as u64;
        black_box(&mask);
        let after = s.elision_info();
        assert!(after.0 == before.0 || after.0 == before.0 + 1);
        let mut hash = DefaultHasher::new(); mask.hash(&mut hash);
        assert!(mask[id as usize / 8] & (1 << (id % 8)) != 0);
        let start = Instant::now(); s.advance(TokenId(id)).unwrap();
        let advance_ns = start.elapsed().as_nanos() as u64;
        rows.push(json!({"step":step,"next_token":id,"mask_ns":mask_ns,"advance_ns":advance_ns,
            "selected":after.0 > before.0,"mask_hash":format!("{:016x}",hash.finish()),
            "retained_before_mask":before.1,"retained_after_mask":after.1}));
    }
    assert!(s.is_stopped());
    let result = json!({"round":round,"mode":mode,"case":"p01","tokenizer":"qwen",
        "source_tokens":tokens.len()-1,"selected_masks":s.elision_info().0,"states":rows,
        "scope":"Post hoc diagnostic; only write_mask_le_bytes is timed in mask_ns; independent production RandomStates; no hash-control feature."});
    std::fs::write(&a[4], serde_json::to_vec_pretty(&result).unwrap()).unwrap();
    println!("round={round} mode={mode} states={} selected={}", tokens.len(),s.elision_info().0);
}
