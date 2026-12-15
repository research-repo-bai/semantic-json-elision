mod maskforge {
use std::{cell::RefCell, ffi::{c_char, CString}, panic::{catch_unwind, AssertUnwindSafe}, slice, sync::Arc};
use maskforge_core::{build_vocabulary, BoundSchema, CompiledVocabulary, Compiler, CompilerOptions, Session, TokenId};
use maskforge_core::index::VocabularyHandle;
use rustc_hash::FxHashMap;
use serde_json::Value;

pub struct Engine { compiler: Compiler, vocabulary: CompiledVocabulary }
thread_local! { static ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap()); }
fn capture<T>(fallback:T, f:impl FnOnce()->Result<T,String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value))=>value,
        failure=> {
            let message=match failure {Ok(Err(error))=>error,_=>"Rust panic in local FFI".to_string()};
            ERROR.with(|error|*error.borrow_mut()=CString::new(message.replace('\0',"?")).unwrap());
            fallback
        }
    }
}
unsafe fn bytes<'a>(data:*const u8,len:usize)->Result<&'a [u8],String> {
    if data.is_null(){Err("null input".into())}else{Ok(slice::from_raw_parts(data,len))}
}

#[no_mangle]
pub extern "C" fn mf_last_error()->*const c_char {ERROR.with(|error|error.borrow().as_ptr())}

#[no_mangle]
pub unsafe extern "C" fn mf_engine_new(data:*const u8,len:usize)->*mut Engine {
    capture(std::ptr::null_mut(),||{
        let root:Value=serde_json::from_slice(bytes(data,len)?).map_err(|e|e.to_string())?;
        let mut mapping=FxHashMap::<Vec<u8>,Vec<u32>>::default();
        for row in root["tokens"].as_array().ok_or("missing token rows")? {
            let token=row[0].as_u64().ok_or("bad token id")? as u32;
            let value:Vec<u8>=serde_json::from_value(row[1].clone()).map_err(|e|e.to_string())?;
            mapping.entry(value).or_default().push(token);
        }
        let vocab=build_vocabulary(root["eos"].as_u64().ok_or("bad eos")? as u32,mapping).map_err(|e|format!("{e:?}"))?;
        let handle=VocabularyHandle::new_with_logits_vocab_size(Arc::new(vocab),Some(root["width"].as_u64().ok_or("bad width")? as usize)).map_err(|e|format!("{e:?}"))?;
        // Common static catalogue available to both arms before generation timing.
        let _ = handle.token_slice_retained_bytes();
        Ok(Box::into_raw(Box::new(Engine{compiler:Compiler::new(CompilerOptions::default()),vocabulary:CompiledVocabulary::from_handle(handle)})))
    })
}

#[no_mangle]
pub unsafe extern "C" fn mf_bound_new(engine:*mut Engine,schema:*const u8,len:usize)->*mut BoundSchema {
    capture(std::ptr::null_mut(),||{
        let engine=engine.as_ref().ok_or("null engine")?;
        let schema=std::str::from_utf8(bytes(schema,len)?).map_err(|e|e.to_string())?;
        let program=engine.compiler.compile_json_schema(schema).map_err(|e|format!("{e:?}"))?;
        let bound=program.bind(&engine.vocabulary).map_err(|e|format!("{e:?}"))?;
        Ok(Box::into_raw(Box::new(bound)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn mf_session_new(bound:*mut BoundSchema,mode:u8)->*mut Session {
    capture(std::ptr::null_mut(),||{
        if mode!=0 && mode!=3{return Err("only compatible off/on modes supported".into());}
        let mut session=bound.as_ref().ok_or("null bound")?.start_session().map_err(|e|format!("{e:?}"))?;
        session.elision_set_mode(mode);Ok(Box::into_raw(Box::new(session)))
    })
}

#[no_mangle]
pub unsafe extern "C" fn mf_mask(session:*mut Session,out:*mut u8,len:usize)->i32 {
    capture(-1,||{
        let session=session.as_mut().ok_or("null session")?;
        if out.is_null(){return Err("null mask".into());}
        session.write_mask_le_bytes(slice::from_raw_parts_mut(out,len)).map_err(|e|format!("{e:?}"))?;Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mf_advance(session:*mut Session,token:u32)->i32 {
    capture(-1,||{session.as_mut().ok_or("null session")?.advance(TokenId(token)).map_err(|e|format!("{e:?}"))?;Ok(0)})
}

#[no_mangle]
pub unsafe extern "C" fn mf_info(session:*mut Session,out:*mut u64)->i32 {
    capture(-1,||{
        let session=session.as_ref().ok_or("null session")?;
        if out.is_null(){return Err("null info".into());}
        let i=session.elision_info();
        slice::from_raw_parts_mut(out,6).copy_from_slice(&[i.0 as u64,i.1 as u64,i.2 as u64,i.3 as u64,session.is_stopped() as u64,session.is_accepting() as u64]);Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mf_session_free(session:*mut Session){if !session.is_null(){drop(Box::from_raw(session));}}
#[no_mangle]
pub unsafe extern "C" fn mf_bound_free(bound:*mut BoundSchema){if !bound.is_null(){drop(Box::from_raw(bound));}}
#[no_mangle]
pub unsafe extern "C" fn mf_engine_free(engine:*mut Engine){if !engine.is_null(){drop(Box::from_raw(engine));}}

}
mod oc {
use std::{ffi::{c_char,CStr,CString},sync::Arc,cell::RefCell};
use oc_sidememory::{compile_schema,CompileOptions,CompiledSchema,Guide,GuideOptions,Vocabulary};
use oc_sidememory::sidememory::ImportedMemory;
use oc_sidememory::json_schema::extensions::ExtensionPlanV1;
use serde_json::Value;
struct Bound{c:Arc<CompiledSchema>,imports:Option<Arc<ImportedMemory>>,width:usize}
struct Session{g:Guide,mode:u8,width:usize}
thread_local!{static ERROR:RefCell<CString>=RefCell::new(CString::new("").unwrap());}
fn error(s:impl ToString){ERROR.with(|x|*x.borrow_mut()=CString::new(s.to_string().replace('\0'," ")).unwrap());}
#[no_mangle] pub extern "C" fn oc_last_error()->*const c_char{ERROR.with(|x|x.borrow().as_ptr())}
#[no_mangle] pub unsafe extern "C" fn oc_bound_new(path:*const c_char,name:*const c_char)->*mut Bound{
 let r=(||->Result<Bound,String>{let path=CStr::from_ptr(path).to_str().map_err(|e|e.to_string())?;let name=CStr::from_ptr(name).to_str().map_err(|e|e.to_string())?;let d:Value=serde_json::from_slice(&std::fs::read(path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
 let width=d["width"].as_u64().unwrap() as usize;let eos=d["eos"].as_u64().unwrap() as u32;let mut v=Vocabulary::new(eos);for r in d["tokens"].as_array().unwrap(){v.try_insert(serde_json::from_value::<Vec<u8>>(r[1].clone()).unwrap(),r[0].as_u64().unwrap() as u32).map_err(|e|format!("{e:?}"))?;}
 let c=d["cases"].as_array().unwrap().iter().find(|c|c["name"].as_str()==Some(name)).ok_or("case missing")?;
 let ext=c.get("extension").map(|e|ExtensionPlanV1::from_json(&e.to_string()).unwrap());let compiled=compile_schema(c["schema"].to_string().as_bytes(),&v,width,&CompileOptions{extension_plan:ext,..CompileOptions::default()}).map_err(|e|format!("{e:?}"))?;
 let imports=c["imports"].as_object().filter(|x|!x.is_empty()).map(|_|Arc::new(ImportedMemory::from_json("source-snapshot","1",&c["imports"].to_string()).unwrap()));Ok(Bound{c:Arc::new(compiled),imports,width})})();match r{Ok(b)=>Box::into_raw(Box::new(b)),Err(e)=>{error(e);std::ptr::null_mut()}}
}
#[no_mangle]pub unsafe extern "C" fn oc_session_new(b:*const Bound,mode:u8)->*mut Session{let b=&*b;let o=GuideOptions{max_rollback_tokens:32,..GuideOptions::default()};let r=match &b.imports{Some(i)=>Guide::new_with_imports(b.c.clone(),o,i.clone()),None=>Guide::new(b.c.clone(),o)};match r{Ok(g)=>Box::into_raw(Box::new(Session{g,mode,width:b.width})),Err(e)=>{error(format!("{e:?}"));std::ptr::null_mut()}}}
#[no_mangle]pub unsafe extern "C" fn oc_mask(s:*mut Session,out:*mut u8,n:usize)->i32{let s=&mut *s;let r=if s.mode==0{s.g.allowed_tokens()}else{s.g.allowed_tokens_event_free_adaptive()};match r{Ok(ids)=>{if n<(s.width+7)/8{error("mask buffer too short");return -1;}let out=std::slice::from_raw_parts_mut(out,n);out.fill(0);for id in ids{out[id as usize/8]|=1<<(id%8);}0},Err(e)=>{error(format!("{e:?}"));-1}}}
#[no_mangle]pub unsafe extern "C" fn oc_advance(s:*mut Session,id:u32)->i32{match (&mut *s).g.advance(id){Ok(_)=>0,Err(e)=>{error(format!("{e:?}"));-1}}}
#[no_mangle]pub unsafe extern "C" fn oc_info(s:*mut Session,out:*mut u64)->i32{let g=&(*s).g;let out=std::slice::from_raw_parts_mut(out,4);out.copy_from_slice(&[g.state_id() as u64,g.retained_rollback_bytes() as u64,g.rollback_available() as u64,g.is_terminated() as u64]);0}
#[no_mangle]pub unsafe extern "C" fn oc_session_free(s:*mut Session){if !s.is_null(){drop(Box::from_raw(s));}}
#[no_mangle]pub unsafe extern "C" fn oc_bound_free(b:*mut Bound){if !b.is_null(){drop(Box::from_raw(b));}}

}
