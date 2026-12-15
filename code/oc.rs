use std::{hint::black_box,sync::Arc,time::Instant};
use oc_sidememory::{compile_schema,CompileOptions,CompiledSchema,Guide,GuideOptions,Vocabulary};
use serde_json::{json,Value};
const ARMS:[&str;5]=["stock","cached_LCP","cached_branch_radix","compatible_on","compatible_without_dispatch"];
fn make(c:Arc<CompiledSchema>)->Guide{Guide::new(c,GuideOptions{max_rollback_tokens:32,..GuideOptions::default()}).unwrap()}
fn mask(g:&mut Guide,m:usize)->Vec<u32>{match m{0=>g.allowed_tokens(),1=>g.allowed_tokens_shared_prefixes(),2=>g.allowed_tokens_radix(),3=>g.allowed_tokens_event_free_adaptive(),_=>g.allowed_tokens_event_free()}.unwrap()}
fn obs(g:&Guide)->(u32,usize,usize){(g.state_id(),g.rollback_available(),g.retained_rollback_bytes())}
fn compare(ss:&mut[Guide],name:&str)->Vec<u32>{let expected=mask(&mut ss[0],0);for i in 1..ss.len(){assert_eq!(mask(&mut ss[i],i),expected,"mask {name}:{i}");if i>=3{assert_eq!(obs(&ss[0]),obs(&ss[i]),"observations {name}:{i}");}}expected}
fn check(c:Arc<CompiledSchema>,t:&[u32],eos:u32,width:usize,name:&str)->Value{
 #[cfg(feature="paired")] Guide::elision_reset_paired_hashers();
 let mut ss:Vec<_>=(0..5).map(|_|make(c.clone())).collect();let mut checks=0;
 let trace:Vec<_>=t.iter().copied().chain(std::iter::once(eos)).collect();
 for &id in &trace{for _ in 0..2{let ids=compare(&mut ss,name);assert!(ids.contains(&id),"source token {name}");checks+=4;}
  let before:Vec<_>=ss.iter().map(obs).collect();let errors:Vec<_>=ss.iter_mut().map(|g|format!("{:?}",g.advance(width as u32+7))).collect();assert!(errors[0].starts_with("Err"));assert!(errors.iter().all(|e|e==&errors[0]));for (i,g) in ss.iter().enumerate(){assert_eq!(obs(g),before[i]);}
  for g in &mut ss{g.advance(id).unwrap();}}
 assert!(compare(&mut ss,name).is_empty());checks+=4;
 let n=trace.len().min(3);for g in &mut ss{g.rollback(n).unwrap();}
 for &id in &trace[trace.len()-n..]{compare(&mut ss,name);checks+=4;for g in &mut ss{g.advance(id).unwrap();}}
 json!({"kind":"correctness","engine":"oc","case":name,"status":"PASS","full_mask_comparisons":checks,"retained_rollback_bytes":ss[3].retained_rollback_bytes(),"scope":"all five arms: full masks and rejected advance atomicity; native/compatible arms also retained observations, actual EOS and committed rewind/replay"})
}
fn audit(c:Arc<CompiledSchema>,t:&[u32],eos:u32,name:&str)->Value{
 let mut ss:Vec<_>=(0..5).map(|_|make(c.clone())).collect();let mut first=vec![None;5];let mut mask_mismatches=Vec::new();
 for (step,id) in t.iter().copied().chain(std::iter::once(eos)).enumerate(){
  let before:Vec<_>=ss.iter().map(obs).collect();let masks:Vec<_>=ss.iter_mut().enumerate().map(|(m,g)|mask(g,m)).collect();let after:Vec<_>=ss.iter().map(obs).collect();
  for i in 1..5{
   if masks[i]!=masks[0]{mask_mismatches.push(json!({"step":step,"arm":ARMS[i]}));}
   if after[i]!=after[0] && first[i].is_none(){let row=json!({"step":step,"arm":ARMS[i],"stock_before":before[0],"arm_before":before[i],"stock_after_mask":after[0],"arm_after_mask":after[i],"next_token":id,"prefix_tokens":&t[..step.min(t.len())]});println!("{}",json!({"kind":"first_observation_divergence","detail":row}));first[i]=Some(row);}
  }
  if first[1..].iter().all(Option::is_some){break;}
  let results:Vec<_>=ss.iter_mut().map(|g|format!("{:?}",g.advance(id))).collect();assert!(results.iter().all(|r|r==&results[0]),"actual advance divergence {name}:{step}");
 }
 json!({"kind":"observation_audit","case":name,"first_divergences":first,"mask_mismatches":mask_mismatches,"timing_performed":false})
}
fn budget(c:Arc<CompiledSchema>,t:&[u32],eos:u32,name:&str,cap:usize)->Value{
 let mut rows=Vec::new();
 for m in 0..5{
  let mut options=GuideOptions{max_rollback_tokens:32,..GuideOptions::default()};options.limits.max_retained_rollback_bytes=cap;
  let mut g=Guide::new(c.clone(),options).unwrap();let mut event=json!({"stage":"complete"});let mut max_retained=0;
  for (step,id) in t.iter().copied().chain(std::iter::once(eos)).enumerate(){
   let r=match m{0=>g.allowed_tokens(),1=>g.allowed_tokens_shared_prefixes(),2=>g.allowed_tokens_radix(),3=>g.allowed_tokens_event_free_adaptive(),_=>g.allowed_tokens_event_free()};
   match r{Err(e)=>{event=json!({"stage":"mask_error","step":step,"error":format!("{e:?}")});break;},Ok(ids)=>{if !ids.contains(&id){event=json!({"stage":"source_token_disallowed","step":step,"token":id});break;}}}
   if let Err(e)=g.advance(id){event=json!({"stage":"advance_error","step":step,"error":format!("{e:?}")});break;}
   max_retained=max_retained.max(g.retained_rollback_bytes());
  }
  rows.push(json!({"arm":ARMS[m],"cap_set_at_initial_session":cap,"event":event,"final_observation":obs(&g),"max_retained_observed":max_retained}));
 }
 json!({"kind":"initial_budget_audit","case":name,"cap":cap,"arms":rows,"timing_performed":false})
}
fn replay(c:Arc<CompiledSchema>,t:&[u32],m:usize,eos:u32,loops:usize)->Value{let start=Instant::now();let mut retained=0;for _ in 0..loops{let mut g=make(c.clone());for &id in t.iter().chain(std::iter::once(&eos)){black_box(mask(&mut g,m));g.advance(id).unwrap();}retained=retained.max(g.retained_rollback_bytes());}json!({"ns":start.elapsed().as_nanos()/loops as u128,"retained_rollback_bytes":retained})}
fn main(){
 let args:Vec<_>=std::env::args().collect();let d:Value=serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();let sel=&args[2];let action=&args[3];let round:usize=args.get(4).map(|s|s.parse().unwrap()).unwrap_or(0);let width=d["width"].as_u64().unwrap() as usize;let eos=d["eos"].as_u64().unwrap() as u32;
 let start=Instant::now();let mut v=Vocabulary::new(eos);for row in d["tokens"].as_array().unwrap(){v.try_insert(serde_json::from_value::<Vec<u8>>(row[1].clone()).unwrap(),row[0].as_u64().unwrap() as u32).unwrap();}let setup_ns=start.elapsed().as_nanos();println!("{}",json!({"kind":"setup","engine":"oc","vocabulary_ns":setup_ns}));
 for c in d["cases"].as_array().unwrap(){let name=c["name"].as_str().unwrap();if sel!="all"&&sel!=name{continue;}let start=Instant::now();let compiled=match compile_schema(c["schema"].to_string().as_bytes(),&v,width,&CompileOptions::default()){Ok(p)=>Arc::new(p),Err(e)=>{println!("{}",json!({"kind":"unsupported","case":name,"engine":"oc","error":format!("{e:?}")}));continue;}};let compile_ns=start.elapsed().as_nanos();let tokens:Vec<u32>=serde_json::from_value(c["tokens"].clone()).unwrap();if action=="check"{println!("{}",check(compiled,&tokens,eos,width,name));continue;}if action=="audit"{println!("{}",audit(compiled,&tokens,eos,name));continue;}
 if action=="budget"{println!("{}",budget(compiled,&tokens,eos,name,round));continue;}
 assert!(action=="time"||action=="cold");let loops=if tokens.len()<=2{32}else{1};
 // Fair prewarm of every accessed ordinary static plan before primary timing.
 
 for k in 0..5{let m=(round+k)%5;if let Some(only)=args.get(5){if m!=only.parse::<usize>().unwrap(){continue;}}compiled.clear_mask_row_caches();let first=replay(compiled.clone(),&tokens,m,eos,1);let warm=if action=="time"{replay(compiled.clone(),&tokens,m,eos,loops)}else{first.clone()};println!("{}",json!({"kind":"timing","engine":"oc","case":name,"repo":c["repo"],"projection":c["projection"],"round":round,"arm":ARMS[m],"qualified":true,"warm":warm,"first":first,"compile_ns":compile_ns,"vocabulary_ns":setup_ns,"static_cache_payload":compiled.mask_row_cache_payload(),"tokens":tokens.len(),"loops":loops,"cold_process":action=="cold"}));}
 }
}
