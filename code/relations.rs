use std::{hint::black_box,sync::Arc,time::Instant};
use oc_sidememory::{compile_schema,CompileOptions,CompiledSchema,Guide,GuideOptions,Vocabulary};
use oc_sidememory::sidememory::{ImportedMemory,SequenceDecision};
use oc_sidememory::json_schema::extensions::ExtensionPlanV1;
use serde_json::{json,Value};
const ARMS:[&str;4]=["stock","cached_LCP","cached_branch_radix","compatible_on"];
fn make(c:Arc<CompiledSchema>,imports:Option<Arc<ImportedMemory>>,o:GuideOptions)->Guide{match imports{Some(i)=>Guide::new_with_imports(c,o,i),None=>Guide::new(c,o)}.unwrap()}
fn options()->GuideOptions{GuideOptions{max_rollback_tokens:32,..GuideOptions::default()}}
fn mask(g:&mut Guide,m:usize)->Result<Vec<u32>,oc_sidememory::sidememory::GuideError>{match m{0=>g.allowed_tokens(),1=>g.allowed_tokens_shared_prefixes(),2=>g.allowed_tokens_radix(),_=>g.allowed_tokens_event_free_adaptive()}}
fn obs(g:&Guide)->(u32,usize,usize,bool){(g.state_id(),g.rollback_available(),g.retained_rollback_bytes(),g.is_terminated())}
fn replay(c:Arc<CompiledSchema>,imports:Option<Arc<ImportedMemory>>,t:&[u32],eos:u32,m:usize)->Value{
 let start=Instant::now();let mut g=make(c,imports,options());for &id in t.iter().chain(std::iter::once(&eos)){black_box(mask(&mut g,m).unwrap());g.advance(id).unwrap();}assert!(g.is_terminated());let retained=g.retained_rollback_bytes();drop(g);json!({"ns":start.elapsed().as_nanos(),"retained_rollback_bytes":retained})
}
fn event(c:Arc<CompiledSchema>,imports:Option<Arc<ImportedMemory>>,t:&[u32],eos:u32,m:usize,o:GuideOptions)->Value{
 let mut g=make(c,imports,o);for (step,id) in t.iter().copied().chain(std::iter::once(eos)).enumerate(){
  match mask(&mut g,m){Err(e)=>return json!({"stage":"mask","step":step,"error":format!("{e:?}"),"obs":obs(&g)}),Ok(ids)=>if !ids.contains(&id){return json!({"stage":"disallowed","step":step,"obs":obs(&g)});}}
  if let Err(e)=g.advance(id){return json!({"stage":"advance","step":step,"error":format!("{e:?}"),"obs":obs(&g)});}
 }json!({"stage":"complete","obs":obs(&g)})
}
fn negative(c:Arc<CompiledSchema>,imports:Option<Arc<ImportedMemory>>,case:&Value,t:&[u32],eos:u32)->Value{
 #[cfg(feature="paired")] Guide::elision_reset_paired_hashers();
 let mut checks=0;let mut denials=0;
 for bad in case["invalid_tokens"].as_array().unwrap(){let tokens:Vec<u32>=serde_json::from_value(bad.clone()).unwrap();let mut a=make(c.clone(),imports.clone(),options());let mut b=make(c.clone(),imports.clone(),options());let mut denied=false;
  for id in tokens.into_iter().chain(std::iter::once(eos)){let expected=mask(&mut a,0).unwrap();assert_eq!(mask(&mut b,3).unwrap(),expected);assert_eq!(obs(&a),obs(&b));checks+=1;
   if !expected.contains(&id){let before=obs(&a);let x=format!("{:?}",a.advance(id));let y=format!("{:?}",b.advance(id));assert!(x.starts_with("Err"));assert_eq!(x,y);assert_eq!(obs(&a),before);assert_eq!(obs(&b),before);denied=true;denials+=1;break;}
   a.advance(id).unwrap();b.advance(id).unwrap();assert_eq!(obs(&a),obs(&b));
  }assert!(denied,"bad trajectory reached EOS");
 }
 for cap in [0,1,2]{let mut o=options();o.limits.max_equality_checks_per_mask=cap;assert_eq!(event(c.clone(),imports.clone(),t,eos,0,o.clone()),event(c.clone(),imports.clone(),t,eos,3,o),"equality budget {}",cap);}
 json!({"kind":"negative","case":case["name"],"status":"PASS","full_mask_comparisons":checks,"denied_trajectories":denials,"equality_budget_pairs":3})
}
fn check(c:Arc<CompiledSchema>,imports:Option<Arc<ImportedMemory>>,case:&Value,t:&[u32],eos:u32,width:usize)->Value{
 #[cfg(feature="paired")] Guide::elision_reset_paired_hashers();
 let mut gs:Vec<_>=(0..4).map(|_|make(c.clone(),imports.clone(),options())).collect();let mut comparisons=0;let mut peak=0;
 let trace:Vec<_>=t.iter().copied().chain(std::iter::once(eos)).collect();
 for &id in &trace{
  for _ in 0..2{
   let expected=mask(&mut gs[0],0).unwrap();assert!(expected.contains(&id),"source token disallowed {}",case["name"]);
   for m in 1..4{assert_eq!(mask(&mut gs[m],m).unwrap(),expected,"mask {} arm{}",case["name"],m);comparisons+=1;}
   assert_eq!(obs(&gs[0]),obs(&gs[3]),"native/on observation");
  }
  let before=obs(&gs[0]);let a=format!("{:?}",gs[0].advance(width as u32+7));let b=format!("{:?}",gs[3].advance(width as u32+7));assert_eq!(a,b);assert!(a.starts_with("Err"));assert_eq!(obs(&gs[0]),before);assert_eq!(obs(&gs[3]),before);
  for g in &mut gs{g.advance(id).unwrap();}assert_eq!(obs(&gs[0]),obs(&gs[3]));peak=peak.max(gs[0].retained_rollback_bytes());
 }
 for g in &mut gs{assert!(mask(g,0).unwrap().is_empty());}
 let n=trace.len().min(3);for g in &mut gs{g.rollback(n).unwrap();}
 for &id in &trace[trace.len()-n..]{let e=mask(&mut gs[0],0).unwrap();for m in 1..4{assert_eq!(mask(&mut gs[m],m).unwrap(),e);comparisons+=1;}for g in &mut gs{g.advance(id).unwrap();}assert_eq!(obs(&gs[0]),obs(&gs[3]));}
 let mut denied=0;if let Some(bads)=case["invalid_tokens"].as_array(){for bad in bads{let bad:Vec<u32>=serde_json::from_value(bad.clone()).unwrap();for m in [0,3]{let mut g=make(c.clone(),imports.clone(),options());let before=obs(&g);let result=g.probe_sequence(&bad,true).unwrap();assert_ne!(result,SequenceDecision::Allow,"semantic negative incorrectly accepted");assert_eq!(obs(&g),before);let _=m;denied+=1;}}}
 let mut caps=vec![peak.saturating_sub(1),peak,peak+1];caps.sort_unstable();caps.dedup();let mut boundaries=0;
 for cap in caps{let mut o=options();o.limits.max_retained_rollback_bytes=cap;assert_eq!(event(c.clone(),imports.clone(),t,eos,0,o.clone()),event(c.clone(),imports.clone(),t,eos,3,o),"retained cap {}",cap);boundaries+=1;}
 for cap in [0,16,17,32,64]{let mut o=options();o.limits.max_journal_records=cap;assert_eq!(event(c.clone(),imports.clone(),t,eos,0,o.clone()),event(c.clone(),imports.clone(),t,eos,3,o),"journal cap {}",cap);boundaries+=1;}
 for cap in [0,1,1024]{let mut o=options();o.limits.max_candidate_bytes_per_mask=cap;assert_eq!(event(c.clone(),imports.clone(),t,eos,0,o.clone()),event(c.clone(),imports.clone(),t,eos,3,o),"candidate cap {}",cap);boundaries+=1;}
 json!({"kind":"check","case":case["name"],"status":"PASS","full_mask_comparisons":comparisons,"semantic_negative_checks":denied,"initial_budget_pairs":boundaries,"peak_retained":peak,"ordinary_contract":"mask-equivalent only; native/on also observations, errors, initial budgets and rollback/replay"})
}
#[cfg(feature="diagnostics")]
fn profile(c:Arc<CompiledSchema>,imports:Option<Arc<ImportedMemory>>,t:&[u32],eos:u32,m:usize)->Value{
 use oc_sidememory::sidememory::diagnostics as d;
 let mut g=make(c,imports,options());let mut steps=Vec::new();
 for (step,id) in t.iter().copied().chain(std::iter::once(eos)).enumerate(){let context=g.elision_diagnostic_context();d::reset();let ids=mask(&mut g,m).unwrap();let stats=serde_json::to_value(d::snapshot()).unwrap();assert!(ids.contains(&id));steps.push(json!({"step":step,"context":context,"allowed":ids.len(),"stats":stats}));g.advance(id).unwrap();}
 json!({"kind":"profile","arm":ARMS[m],"steps":steps,"scope":"Counter feature build only; reset immediately before each mask, sampled before real advance. reserve_observed_ns includes diagnostic clock overhead; excluded from headline timings."})
}
fn main(){
 let a:Vec<_>=std::env::args().collect();let data:Value=serde_json::from_slice(&std::fs::read(&a[1]).unwrap()).unwrap();let sel=&a[2];let action=&a[3];let round:usize=a.get(4).map(|s|s.parse().unwrap()).unwrap_or(0);
 let width=data["width"].as_u64().unwrap() as usize;let eos=data["eos"].as_u64().unwrap() as u32;let start=Instant::now();let mut v=Vocabulary::new(eos);
 for row in data["tokens"].as_array().unwrap(){v.try_insert(serde_json::from_value::<Vec<u8>>(row[1].clone()).unwrap(),row[0].as_u64().unwrap() as u32).unwrap();}let vocab_ns=start.elapsed().as_nanos();
 for case in data["cases"].as_array().unwrap(){if sel!="all"&&case["name"].as_str()!=Some(sel){continue;}
  let ext=case.get("extension").map(|e|ExtensionPlanV1::from_json(&e.to_string()).unwrap());let options=CompileOptions{extension_plan:ext,..CompileOptions::default()};
  let start=Instant::now();let c=Arc::new(compile_schema(case["schema"].to_string().as_bytes(),&v,width,&options).unwrap());let compile_ns=start.elapsed().as_nanos();
  let start=Instant::now();let imports=case["imports"].as_object().filter(|x|!x.is_empty()).map(|_|Arc::new(ImportedMemory::from_json("source-snapshot","1",&case["imports"].to_string()).unwrap()));let import_ns=start.elapsed().as_nanos();
  let tokens:Vec<u32>=serde_json::from_value(case["tokens"].clone()).unwrap();
  if action=="check"{println!("{}",check(c,imports,case,&tokens,eos,width));continue;}
  if action=="negative"{println!("{}",negative(c,imports,case,&tokens,eos));continue;}
  if action=="profile"{
   #[cfg(feature="diagnostics")] {let m=round;let mut row=profile(c,imports,&tokens,eos,m);row["case"]=case["name"].clone();println!("{}",row);continue;}
   #[cfg(not(feature="diagnostics"))] panic!("diagnostic feature required");
  }
  if action=="functional"{let start=Instant::now();let s=compile_schema(case["specialized_schema"].to_string().as_bytes(),&v,width,&CompileOptions::default()).unwrap();let specialized_compile_ns=start.elapsed().as_nanos();let sc=Arc::new(s);let first=replay(sc.clone(),None,&tokens,eos,0);let warm=replay(sc,None,&tokens,eos,0);println!("{}",json!({"kind":"functional","case":case["name"],"round":round,"compile_ns":specialized_compile_ns,"first":first,"warm":warm,"scope":"Known-input const/enum specialization; stronger eager prefix pruning, no claim of native mask/resource equivalence; common vocabulary outside"}));continue;}
  assert_eq!(action,"time");for k in 0..4{let m=(round+k)%4;c.clear_mask_row_caches();let first=replay(c.clone(),imports.clone(),&tokens,eos,m);let warm=replay(c.clone(),imports.clone(),&tokens,eos,m);println!("{}",json!({"kind":"timing","case":case["name"],"round":round,"arm":ARMS[m],"first":first,"warm":warm,"vocab_ns":vocab_ns,"compile_ns":compile_ns,"import_ns":import_ns,"static_cache_payload":c.mask_row_cache_payload()}));}
 }
}
