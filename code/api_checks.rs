//! Small-vocabulary exact API differential checks.
use std::sync::Arc;
use oc_sidememory::{compile_schema, CompileOptions, CompiledSchema, Vocabulary};
use oc_sidememory::json_schema::extensions::ExtensionPlanV1;
use oc_sidememory::sidememory::{Guide, GuideOptions, ImportedMemory};
use serde_json::{json, Value};

fn observation(g: &Guide) -> (u32, usize, usize) {
    (g.state_id(), g.rollback_available(), g.retained_rollback_bytes())
}
fn check(a: &mut Guide, b: &mut Guide, label: &str, checks: &mut usize) {
    let before_a = observation(a); let before_b = observation(b);
    assert_eq!(before_a, before_b, "pre {label}");
    #[cfg(debug_assertions)]
    let snapshots = (a.debug_snapshot(), b.debug_snapshot());
    let left = format!("{:?}", a.allowed_tokens());
    let right = if std::env::args().any(|a| a == "--adaptive") {
        format!("{:?}", b.allowed_tokens_event_free_adaptive())
    } else if std::env::args().any(|a| a == "--event-free") {
        format!("{:?}", b.allowed_tokens_event_free())
    } else if std::env::args().any(|a| a == "--radix") {
        format!("{:?}", b.allowed_tokens_radix())
    } else { format!("{:?}", b.allowed_tokens_shared_prefixes()) };
    assert_eq!(left, right, "allowed/error/order {label}");
    assert_eq!(observation(a), before_a, "stock purity {label}");
    assert_eq!(observation(b), before_b, "batch purity {label}");
    #[cfg(debug_assertions)]
    {
        assert_eq!(a.debug_snapshot(), snapshots.0, "stock logical purity {label}");
        assert_eq!(b.debug_snapshot(), snapshots.1, "batch logical purity {label}");
    }
    *checks += 1;
}
fn make(compiled: Arc<CompiledSchema>, options: GuideOptions, imports: Option<Arc<ImportedMemory>>) -> Guide {
    match imports {
        Some(memory) => Guide::new_with_imports(compiled, options, memory).unwrap(),
        None => Guide::new(compiled, options).unwrap(),
    }
}
fn run_case(root: &Value, case: &Value, budget: &str, checks: &mut usize) {
    let eos = root["eos"].as_u64().unwrap() as u32;
    let mut vocabulary = Vocabulary::new(eos);
    for entry in root["tokens"].as_array().unwrap() {
        let id = u32::try_from(entry[0].as_u64().unwrap()).unwrap();
        if id == eos { continue; }
        let bytes: Vec<u8> = entry[1].as_array().unwrap().iter().map(|v| u8::try_from(v.as_u64().unwrap()).unwrap()).collect();
        vocabulary.try_insert(bytes, id).unwrap();
    }
    let mut compile = CompileOptions::default();
    if let Some(n) = case["max_value_bytes"].as_u64() {
        compile.runtime_limits.max_value_bytes = usize::try_from(n).unwrap();
    }
    if !case["extensions"].is_null() {
        compile.extension_plan = Some(ExtensionPlanV1::from_json(&case["extensions"].to_string()).unwrap());
    }
    let compiled = Arc::new(compile_schema(case["schema"].to_string().as_bytes(), &vocabulary,
        root["width"].as_u64().unwrap() as usize, &compile).unwrap());
    let imports = if case["imports"].is_null() { None } else {
        let value = &case["imports"];
        Some(Arc::new(ImportedMemory::from_json(value["identity"].as_str().unwrap(),
            value["version"].as_str().unwrap(), &value["data"].to_string()).unwrap()))
    };
    let mut options = GuideOptions::default();
    options.max_rollback_tokens = 4096;
    match budget {
        "eq0" => options.limits.max_equality_checks_per_mask = 0,
        "bytes0" => options.limits.max_candidate_bytes_per_mask = 0,
        "candidates0" => options.limits.max_candidates_per_mask = 0,
        "journal1" => options.limits.max_journal_records = 1,
        "default" => (), _ => panic!("unknown budget"),
    }
    let mut a = make(compiled.clone(), options.clone(), imports.clone());
    let mut b = make(compiled, options, imports);
    let label = format!("{}:{budget}", case["name"].as_str().unwrap());
    check(&mut a, &mut b, &label, checks);
    let mut committed = Vec::new();
    for (i, token) in case["prefix_tokens"].as_array().unwrap().iter().enumerate() {
        let token = u32::try_from(token.as_u64().unwrap()).unwrap();
        let left = a.advance(token); let right = b.advance(token);
        assert_eq!(format!("{left:?}"), format!("{right:?}"), "advance {label}:{i}");
        check(&mut a, &mut b, &format!("{label}:{i}"), checks);
        if left.is_err() { break; }
        committed.push(token);
    }
    // Repeated masks and probes must not leak a successful/denied branch.
    check(&mut a, &mut b, &format!("{label}:repeat"), checks);
    assert_eq!(format!("{:?}", a.probe(eos)), format!("{:?}", b.probe(eos)), "EOS {label}");
    check(&mut a, &mut b, &format!("{label}:after_eos_probe"), checks);
    let rewind = committed.len().min(3);
    assert_eq!(format!("{:?}", a.rollback(rewind)), format!("{:?}", b.rollback(rewind)), "rollback {label}");
    check(&mut a, &mut b, &format!("{label}:rewound"), checks);
    for &token in &committed[committed.len()-rewind..] {
        assert_eq!(format!("{:?}", a.advance(token)), format!("{:?}", b.advance(token)), "replay {label}");
    }
    check(&mut a, &mut b, &format!("{label}:continued"), checks);
    assert_eq!(format!("{:?}", a.reset()), format!("{:?}", b.reset()), "reset {label}");
    check(&mut a, &mut b, &format!("{label}:reset"), checks);
}
fn tiny() -> Value {
    let mut tokens: Vec<Value> = (0_u16..=255).map(|b| json!([b, [b]])).collect();
    let extra: &[&[u8]] = &[
        b"1", b"1,", b"1.0", b"1.0,", b"1.0]", b"1e0]", b"1.0}",
        br#""a""#, br#""a",2]"#, br#""\u0061""#, br#""\u0061",2]"#,
        br#"7"}"#, br#"\u0037"}"#, br#"{"b":2.0,"a":1e0}]"#,
        br#""\uD83D\uDE00""#, br#""\u0061""#,
        b"\xc3\xa9", b"\xf0\x9f\x98\x80", b"\xc3", b"\xa9", b"\xc3\xa9\"",
        b"abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz",
    ];
    for (i, bytes) in extra.iter().enumerate() { tokens.push(json!([256+i, bytes])); }
    let ext = json!({"version":1,"objects":[{"schemaPath":"$","propertyOrder":["id","confirmation"],
        "captures":[{"name":"rid","sourceProperty":"id"}],
        "relations":[{"targetProperty":"confirmation","operator":"equal","capture":"rid"}]}]});
    let member = json!({"version":1,"objects":[{"schemaPath":"$","propertyOrder":["customer"],
        "relations":[{"targetProperty":"customer","operator":"memberOf","import":"valid"}]}]});
    let descriptions = vec![
        ("adaptive_mode_switch_roundtrip", json!({"type":"array","items":{"type":"string"},"uniqueItems":true}), "[\"é\\u0061\",\"b\"]", Value::Null, Value::Null),
        ("number_prefix", json!({"type":"array","items":{"type":"number"},"uniqueItems":true}), "[1,", Value::Null, Value::Null),
        ("escaped_equality", json!({"type":"array","items":{"type":"string"},"uniqueItems":true}), "[\"a\",", Value::Null, Value::Null),
        ("unicode_body", json!({"type":"array","items":{"type":"string"},"uniqueItems":true}), "[\"", Value::Null, Value::Null),
        ("pending_json_escape", json!({"type":"array","items":{"type":"string"},"uniqueItems":true}), "[\"\\u00", Value::Null, Value::Null),
        ("pending_low_surrogate", json!({"type":"array","items":{"type":"string"},"uniqueItems":true}), "[\"\\uD83D\\u", Value::Null, Value::Null),
        ("counted", json!({"type":"array","items":{"type":"number"},"contains":{"const":1},"minContains":1,"maxContains":1}), "[1,", Value::Null, Value::Null),
        ("capture", json!({"type":"object","properties":{"id":{"type":"number"},"confirmation":{"type":"number"}},"required":["id","confirmation"],"additionalProperties":false}), "{\"id\":1,\"confirmation\":", ext.clone(), Value::Null),
        ("capture_complete_eos", json!({"type":"object","properties":{"id":{"type":"number"},"confirmation":{"type":"number"}},"required":["id","confirmation"],"additionalProperties":false}), "{\"id\":1,\"confirmation\":1.0}", ext, Value::Null),
        ("member_escaped", json!({"type":"object","properties":{"customer":{"type":"string"}},"required":["customer"],"additionalProperties":false}), "{\"customer\":\"cust_", member, json!({"identity":"fixture","version":"v1","data":{"valid":["cust_7"]}})),
        ("object_canonical", json!({"type":"array","items":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"],"additionalProperties":false},"uniqueItems":true}), "[{\"a\":1,\"b\":2},", Value::Null, Value::Null),
    ];
    let mut cases: Vec<Value> = descriptions.into_iter().map(|(name,schema,prefix,extensions,imports)|
        json!({"name":name,"schema":schema,"extensions":extensions,"imports":imports,"prefix_tokens":prefix.bytes().map(u32::from).collect::<Vec<_>>()})).collect();
    cases.push(json!({"name":"pending_utf8", "schema":{"type":"array","items":{"type":"string"},"uniqueItems":true},
        "extensions":null,"imports":null,"prefix_tokens":[91,34,195]}));
    cases.push(json!({"name":"value_byte_cap2", "schema":{"type":"array","items":{"type":"string"},"uniqueItems":true},
        "extensions":null,"imports":null,"prefix_tokens":[91,34,97],"max_value_bytes":2}));
    json!({"width":513,"eos":512,"tokens":tokens,"cases":cases})
}
fn retained_capacity_boundary(root: &Value, checks: &mut usize) {
    let eos = root["eos"].as_u64().unwrap() as u32;
    let mut vocabulary = Vocabulary::new(eos);
    let mut open = None; let mut quote = None;
    for entry in root["tokens"].as_array().unwrap() {
        let id = u32::try_from(entry[0].as_u64().unwrap()).unwrap();
        if id == eos { continue; }
        let bytes: Vec<u8> = entry[1].as_array().unwrap().iter().map(|v| u8::try_from(v.as_u64().unwrap()).unwrap()).collect();
        if bytes == b"[" { open = Some(id); }
        if bytes == b"\"" { quote = Some(id); }
        vocabulary.try_insert(bytes, id).unwrap();
    }
    let (open, quote) = (open.expect("single [ token"), quote.expect("single quote token"));
    let schema = br#"{"type":"array","items":{"type":"string"},"uniqueItems":true}"#;
    let compiled = Arc::new(compile_schema(schema, &vocabulary, root["width"].as_u64().unwrap() as usize,
        &CompileOptions::default()).unwrap());
    let mut reference = Guide::new(compiled.clone(), GuideOptions::default()).unwrap();
    reference.advance(open).unwrap(); reference.advance(quote).unwrap();
    reference.allowed_tokens().unwrap();
    reference.advance(quote).unwrap(); // sealing transfers pending Vec into undo
    let boundary = reference.retained_rollback_bytes();
    assert!(boundary > 0);
    for cap in [boundary - 1, boundary, boundary + 1] {
        let mut options = GuideOptions::default();
        options.limits.max_retained_rollback_bytes = cap;
        let mut a = Guide::new(compiled.clone(), options.clone()).unwrap();
        let mut b = Guide::new(compiled.clone(), options).unwrap();
        for token in [open, quote] {
            a.advance(token).expect("post-seal boundary must permit prefix");
            b.advance(token).expect("post-seal boundary must permit prefix");
        }
        check(&mut a, &mut b, &format!("retained_before_seal:{cap}"), checks);
        let left = a.advance(quote); let right = b.advance(quote);
        assert_eq!(format!("{left:?}"), format!("{right:?}"), "retained boundary cap={cap}");
        assert_eq!(observation(&a), observation(&b));
        assert_eq!(left.is_ok(), cap >= boundary, "real native boundary {cap}");
        check(&mut a, &mut b, &format!("retained_after_seal:{cap}"), checks);
    }
}
fn main() {
    assert!(cfg!(feature="paired"), "Build with --features paired before API checks");
    #[cfg(feature="paired")]
    Guide::elision_reset_paired_hashers();
    let argument = std::env::args().nth(1).expect("input JSON path or --tiny");
    let root: Value = if argument == "--tiny" { tiny() } else {
        serde_json::from_slice(&std::fs::read(argument).unwrap()).unwrap()
    };
    let mut checks = 0;
    let budgets: &[&str] = if std::env::args().any(|a| a == "--all-budgets") {
        &["default", "eq0", "bytes0", "candidates0", "journal1"]
    } else { &["default"] };
    for case in root["cases"].as_array().unwrap() {
        for budget in budgets { run_case(&root, case, budget, &mut checks); }
    }
    if std::env::args().any(|a| a == "--retained-boundary") {
        retained_capacity_boundary(&root, &mut checks);
    }
    println!("{}", json!({"status":"PASS","native_differential_checks":checks,"cases":root["cases"].as_array().unwrap().len(),"scope":"exact API checks; timing not measured by this driver"}));
}
