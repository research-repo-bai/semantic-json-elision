use std::{hint::black_box,sync::Arc,time::Instant};
use maskforge_core::{build_vocabulary,BoundSchema,CompiledVocabulary,Compiler,CompilerOptions,Session,TokenId};
use maskforge_core::index::VocabularyHandle;
use rustc_hash::FxHashMap;
use serde_json::{json,Value};
const ARMS:[&str;4]=["upstream_off","exact_trie","unchecked_elision","compatible_on"];
fn make(b:&BoundSchema,m:usize)->Session{let mut s=b.start_session().unwrap();s.elision_set_mode(m as u8);s}
fn obs(s:&Session)->(bool,bool,bool,usize){(s.is_accepting(),s.is_dead(),s.is_stopped(),s.elision_info().1)}
fn check(b:&BoundSchema,tokens:&[u32],name:&str)->Value{
 let mut ss=[make(b,0),make(b,1),make(b,3)];let mut masks=vec![vec![0u8;b.mask_word_count()*4];3];let mut checks=0;
 for pass in 0..2{
  for (step,&t) in tokens.iter().chain(std::iter::once(&b.eos_token_id().0)).enumerate(){
   for repeat in 0..2{
    for i in 0..3{masks[i].fill(0x55);ss[i].write_mask_le_bytes(&mut masks[i]).unwrap();}
    for i in 1..3{assert_eq!(masks[0],masks[i],"mask {name}:{pass}:{step}:{repeat}");assert_eq!(obs(&ss[0]),obs(&ss[i]),"state {name}:{step}");}checks+=2;
   }
   assert!(masks[0][t as usize/8]&(1<<(t%8))!=0,"source token {name}:{step}");
   // A denied unknown-token branch must remain atomic before the real advance.
   let before=obs(&ss[0]);let errors:Vec<_>=ss.iter_mut().map(|s|format!("{:?}",s.advance(TokenId(b.mask_vocab_size() as u32+7)))).collect();
   assert!(errors[0].starts_with("Err"));assert_eq!(errors[0],errors[1]);assert_eq!(errors[0],errors[2]);
   for s in &ss{assert_eq!(obs(s),before);}
   for s in &mut ss{s.advance(TokenId(t)).unwrap();}
  }
  assert!(ss.iter().all(Session::is_stopped));
  for i in 0..3{ss[i].write_mask_le_bytes(&mut masks[i]).unwrap();}
  assert_eq!(masks[0],masks[1]);assert_eq!(masks[0],masks[2]);checks+=2;
  if pass==0{for s in &mut ss{s.reset().unwrap();}}
 }
 json!({"kind":"correctness","engine":"maskforge","case":name,"status":"PASS","full_mask_comparisons":checks,"selected_masks":ss[2].elision_info().0,"retained_bytes":ss[2].elision_info().1,"scope":"three qualified arms; repeated masks, rejected advance atomicity, actual EOS/Stopped and reset replay"})
}
fn audit(b:&BoundSchema,tokens:&[u32],name:&str)->Value{
 let mut ss=[make(b,0),make(b,1),make(b,3)];let mut masks=vec![vec![0u8;b.mask_word_count()*4];3];let(mut checks,mut first_exact)=(0,None);
 for pass in 0..2{
  for (step,&t) in tokens.iter().chain(std::iter::once(&b.eos_token_id().0)).enumerate(){
   for _ in 0..2{
    for i in 0..3{ss[i].write_mask_le_bytes(&mut masks[i]).unwrap();}
    assert_eq!(masks[0],masks[1],"native/exact mask {name}:{step}");assert_eq!(masks[0],masks[2],"off/on mask {name}:{step}");
    assert_eq!(obs(&ss[0]),obs(&ss[2]),"off/on observations {name}:{step}");
    assert_eq!((ss[0].is_accepting(),ss[0].is_dead(),ss[0].is_stopped()),(ss[1].is_accepting(),ss[1].is_dead(),ss[1].is_stopped()));
    if ss[0].elision_info().1!=ss[1].elision_info().1 && first_exact.is_none(){first_exact=Some(json!({"step":step,"pass":pass,"off_retained":ss[0].elision_info().1,"exact_retained":ss[1].elision_info().1,"on_retained":ss[2].elision_info().1}));}checks+=2;
   }
   let before:Vec<_>=ss.iter().map(obs).collect();let errors:Vec<_>=ss.iter_mut().map(|s|format!("{:?}",s.advance(TokenId(b.mask_vocab_size() as u32+7)))).collect();assert!(errors[0].starts_with("Err"));assert_eq!(errors[0],errors[1]);assert_eq!(errors[0],errors[2]);
   for i in 0..3{assert_eq!(obs(&ss[i]),before[i]);}
   for s in &mut ss{s.advance(TokenId(t)).unwrap();}
   assert_eq!(obs(&ss[0]),obs(&ss[2]));
  }
  assert!(ss.iter().all(Session::is_stopped));if pass==0{for s in &mut ss{s.reset().unwrap();}}
 }
 json!({"kind":"qualified_pair_audit","case":name,"status":"PASS","full_mask_comparisons":checks,"off_on_retained_equal":true,"exact_control_first_retained_difference":first_exact,"selected_masks":ss[2].elision_info().0,"scope":"off/on full observation parity; exact baseline mask/lifecycle parity only; no performance measurement"})
}
fn replay(b:&BoundSchema,t:&[u32],m:usize,loops:usize)->Value{
 let mut mask=vec![0;b.mask_word_count()*4];let start=Instant::now();let(mut selected,mut peak,mut retained)=(0,0,0);
 for _ in 0..loops{let mut s=make(b,m);for &id in t.iter().chain(std::iter::once(&b.eos_token_id().0)){s.write_mask_le_bytes(&mut mask).unwrap();black_box(&mask);s.advance(TokenId(id)).unwrap();}assert!(s.is_stopped());let i=s.elision_info();selected+=i.0;peak=peak.max(i.2);retained=retained.max(i.1);}
 json!({"ns":start.elapsed().as_nanos()/loops as u128,"selected_masks":selected/loops,"peak_session_bytes":peak,"retained_session_bytes":retained})
}
fn main(){
 let args:Vec<_>=std::env::args().collect();let d:Value=serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();let sel=&args[2];let action=&args[3];let round:usize=args.get(4).map(|s|s.parse().unwrap()).unwrap_or(0);
 let start=Instant::now();let mut mapping=FxHashMap::<Vec<u8>,Vec<u32>>::default();for r in d["tokens"].as_array().unwrap(){mapping.entry(serde_json::from_value(r[1].clone()).unwrap()).or_default().push(r[0].as_u64().unwrap() as u32);}
 let h=VocabularyHandle::new_with_logits_vocab_size(Arc::new(build_vocabulary(d["eos"].as_u64().unwrap() as u32,mapping).unwrap()),Some(d["width"].as_u64().unwrap() as usize)).unwrap();let static_bytes=h.token_slice_retained_bytes();let vocab=CompiledVocabulary::from_handle(h);let setup_ns=start.elapsed().as_nanos();let compiler=Compiler::new(CompilerOptions::default());
 println!("{}",json!({"kind":"setup","engine":"maskforge","vocabulary_ns":setup_ns,"static_slice_retained_bytes":static_bytes}));
 for c in d["cases"].as_array().unwrap(){let name=c["name"].as_str().unwrap();if sel!="all"&&sel!=name{continue;}let start=Instant::now();let program=match compiler.compile_json_schema(&c["schema"].to_string()){Ok(p)=>p,Err(e)=>{println!("{}",json!({"kind":"unsupported","case":name,"engine":"maskforge","error":format!("{e:?}")}));continue;}};let compile_ns=start.elapsed().as_nanos();let start=Instant::now();let b=program.bind(&vocab).unwrap();let bind_ns=start.elapsed().as_nanos();let tokens:Vec<u32>=serde_json::from_value(c["tokens"].clone()).unwrap();
 if action=="check"{println!("{}",check(&b,&tokens,name));continue;}if action=="audit"{println!("{}",audit(&b,&tokens,name));continue;}
 assert!(action=="time"||action=="cold");let loops=if tokens.len()<=2{32}else{1};
 for k in 0..4{let m=(round+k)%4;if let Some(only)=args.get(5){if m!=only.parse::<usize>().unwrap(){continue;}}let cold=replay(&b,&tokens,m,1);let warm=if action=="time"{replay(&b,&tokens,m,loops)}else{cold.clone()};println!("{}",json!({"kind":"timing","engine":"maskforge","case":name,"repo":c["repo"],"projection":c["projection"],"round":round,"arm":ARMS[m],"qualified":m!=2,"warm":warm,"first":cold,"compile_ns":compile_ns,"bind_ns":bind_ns,"vocabulary_ns":setup_ns,"static_retained_bytes":static_bytes,"tokens":tokens.len(),"loops":loops,"cold_process":action=="cold"}));}
 }
}
