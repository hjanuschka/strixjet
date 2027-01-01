use anyhow::{anyhow, Result};
use libloading::Library;
use std::ffi::{c_char, c_float, c_int, c_void, CString};
use std::path::Path;

type FnCreateEx = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, c_int) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnReset = unsafe extern "C" fn(*mut c_void);
type FnForwardEx = unsafe extern "C" fn(*mut c_void, *const i32, c_int, *mut c_float, c_int) -> i32;
type FnVocabSize = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnHasMtp = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnMtpDraft = unsafe extern "C" fn(*mut c_void, i32, c_int, *mut i32) -> c_int;
type FnMtpDraftAdaptiveV =
    unsafe extern "C" fn(*mut c_void, i32, c_int, c_int, c_float, c_int, *mut i32) -> c_int;
type FnVerifyGreedy =
    unsafe extern "C" fn(*mut c_void, *const i32, c_int, *mut i32, *mut c_float) -> c_int;
type FnMtpDraftStepTopk =
    unsafe extern "C" fn(*mut c_void, i32, c_int, c_int, *mut i32, *mut c_float) -> c_int;
type FnVerifyTopk =
    unsafe extern "C" fn(*mut c_void, *const i32, c_int, *mut i32, *mut c_float) -> c_int;
type FnVerifyCommit =
    unsafe extern "C" fn(*mut c_void, *const i32, c_int, c_int, i32);
type FnSnapshotSave = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnSnapshotRestore = unsafe extern "C" fn(*mut c_void, c_int, *mut c_float) -> i32;
type FnSnapshotFree = unsafe extern "C" fn(*mut c_void, c_int);
type FnSnapshotBytesArg = unsafe extern "C" fn(*mut c_void, c_int) -> u64;
type FnCStr = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnEosIds = unsafe extern "C" fn(*mut c_void, *mut i32, c_int) -> c_int;
type FnSetCancelPtr = unsafe extern "C" fn(*mut c_void, *const i32);

pub struct HipEngineFfi {
    _lib: Library,
    handle: *mut c_void,
    fn_destroy: FnDestroy,
    fn_reset: FnReset,
    fn_forward_ex: FnForwardEx,
    fn_mtp_draft: FnMtpDraft,
    fn_mtp_draft_adaptive_v: FnMtpDraftAdaptiveV,
    fn_verify_greedy: FnVerifyGreedy,
    fn_mtp_draft_step_topk: Option<FnMtpDraftStepTopk>,
    fn_verify_topk: Option<FnVerifyTopk>,
    fn_verify_commit: Option<FnVerifyCommit>,
    fn_snapshot_save: FnSnapshotSave,
    fn_snapshot_restore: FnSnapshotRestore,
    fn_snapshot_free: FnSnapshotFree,
    fn_snapshot_bytes: FnSnapshotBytesArg,
    fn_set_cancel_ptr: Option<FnSetCancelPtr>,
    pub vocab_size: usize,
    pub has_mtp: bool,
    pub arch: String,
    pub auto_tokenizer_path: String,
    pub eos_ids: Vec<i32>,
}

unsafe impl Send for HipEngineFfi {}

fn locate_library(explicit: Option<&str>) -> Result<String> {
    if let Some(p) = explicit {
        if Path::new(p).exists() {
            return Ok(p.to_string());
        }
    }
    let candidates = [
        "/app/libstrixjet_engine.so",
        "./csrc/libstrixjet_engine.so",
        "./libstrixjet_engine.so",
        "../csrc/libstrixjet_engine.so",
    ];
    for c in candidates {
        if Path::new(c).exists() {
            return Ok(c.to_string());
        }
    }
    Err(anyhow!("libstrixjet_engine.so not found; set STRIXJET_LIB_PATH"))
}

impl HipEngineFfi {
    pub fn new(
        lib_path: Option<&str>,
        ckpt: &str,
        ngram: &str,
        drafter: &str,
        max_ctx: usize,
    ) -> Result<Self> {
        // Ensure ROCm device-side kernarg pool is enabled before initializing HIP graphs
        if std::env::var_os("HIP_FORCE_DEV_KERNARG").is_none() {
            std::env::set_var("HIP_FORCE_DEV_KERNARG", "1");
        }
        let path = locate_library(lib_path)?;
        unsafe {
            let lib = Library::new(&path)
                .map_err(|e| anyhow!("failed to load {}: {}", path, e))?;

            let fn_create_ex: FnCreateEx = *lib.get(b"sj_engine_create_ex\0")?;
            let fn_destroy: FnDestroy = *lib.get(b"sj_engine_destroy\0")?;
            let fn_reset: FnReset = *lib.get(b"sj_engine_reset\0")?;
            let fn_forward_ex: FnForwardEx = *lib.get(b"sj_engine_forward_ex\0")?;
            let fn_vocab_size: FnVocabSize = *lib.get(b"sj_engine_vocab_size\0")?;
            let fn_has_mtp: FnHasMtp = *lib.get(b"sj_engine_has_mtp\0")?;
            let fn_mtp_draft: FnMtpDraft = *lib.get(b"sj_engine_mtp_draft\0")?;
            let fn_mtp_draft_adaptive_v: FnMtpDraftAdaptiveV =
                *lib.get(b"sj_engine_mtp_draft_adaptive_v\0")?;
            let fn_verify_greedy: FnVerifyGreedy = *lib.get(b"sj_engine_verify_greedy\0")?;
            let fn_mtp_draft_step_topk: Option<FnMtpDraftStepTopk> =
                lib.get::<FnMtpDraftStepTopk>(b"sj_engine_mtp_draft_step_topk\0").ok().map(|s| *s);
            let fn_verify_topk: Option<FnVerifyTopk> =
                lib.get::<FnVerifyTopk>(b"sj_engine_verify_topk\0").ok().map(|s| *s);
            let fn_verify_commit: Option<FnVerifyCommit> =
                lib.get::<FnVerifyCommit>(b"sj_engine_verify_commit\0").ok().map(|s| *s);
            let fn_snapshot_save: FnSnapshotSave = *lib.get(b"sj_engine_snapshot_save\0")?;
            let fn_snapshot_restore: FnSnapshotRestore = *lib.get(b"sj_engine_snapshot_restore\0")?;
            let fn_snapshot_free: FnSnapshotFree = *lib.get(b"sj_engine_snapshot_free\0")?;
            let fn_snapshot_bytes: FnSnapshotBytesArg = *lib.get(b"sj_engine_snapshot_bytes\0")?;
            let fn_tok_path: Option<FnCStr> = lib.get::<FnCStr>(b"sj_engine_tokenizer_path\0").ok().map(|s| *s);
            let fn_arch: Option<FnCStr> = lib.get::<FnCStr>(b"sj_engine_arch\0").ok().map(|s| *s);
            let fn_eos: Option<FnEosIds> = lib.get::<FnEosIds>(b"sj_engine_eos_ids\0").ok().map(|s| *s);
            let fn_set_cancel_ptr: Option<FnSetCancelPtr> =
                lib.get::<FnSetCancelPtr>(b"sj_engine_set_cancel_ptr\0").ok().map(|s| *s);

            let c_ckpt = CString::new(ckpt)?;
            let c_ngram = CString::new(ngram)?;
            let c_drafter = CString::new(drafter)?;
            let handle = fn_create_ex(
                c_ckpt.as_ptr(),
                c_ngram.as_ptr(),
                c_drafter.as_ptr(),
                max_ctx as c_int,
            );
            if handle.is_null() {
                return Err(anyhow!("sj_engine_create_ex failed for {}", ckpt));
            }
            let vocab_size = fn_vocab_size(handle) as usize;
            let has_mtp = fn_has_mtp(handle) != 0;
            let auto_tokenizer_path = fn_tok_path
                .map(|f| std::ffi::CStr::from_ptr(f(handle)).to_string_lossy().into_owned())
                .unwrap_or_default();
            let arch = fn_arch
                .map(|f| std::ffi::CStr::from_ptr(f(handle)).to_string_lossy().into_owned())
                .unwrap_or_else(|| "transformer".to_string());
            let mut eos_ids = Vec::new();
            if let Some(f) = fn_eos {
                let mut buf = [0i32; 16];
                let n = f(handle, buf.as_mut_ptr(), 16).max(0) as usize;
                eos_ids.extend_from_slice(&buf[..n]);
            }

            Ok(Self {
                _lib: lib,
                handle,
                fn_destroy,
                fn_reset,
                fn_forward_ex,
                fn_mtp_draft,
                fn_mtp_draft_adaptive_v,
                fn_verify_greedy,
                fn_mtp_draft_step_topk,
                fn_verify_topk,
                fn_verify_commit,
                fn_snapshot_save,
                fn_snapshot_restore,
                fn_snapshot_free,
                fn_snapshot_bytes,
                fn_set_cancel_ptr,
                vocab_size,
                has_mtp,
                arch,
                auto_tokenizer_path,
                eos_ids,
            })
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        unsafe { (self.fn_reset)(self.handle) }
    }

    #[inline]
    pub fn set_cancel_ptr(&mut self, ptr: *const i32) {
        if let Some(f) = self.fn_set_cancel_ptr {
            unsafe { f(self.handle, ptr) }
        }
    }

    #[inline]
    pub fn forward(&mut self, ids: &[i32], logits: Option<&mut [f32]>, populate_mtp: bool) -> i32 {
        let ptr = match logits {
            Some(buf) => buf.as_mut_ptr(),
            None => std::ptr::null_mut(),
        };
        unsafe {
            (self.fn_forward_ex)(
                self.handle,
                ids.as_ptr(),
                ids.len() as c_int,
                ptr,
                if populate_mtp { 1 } else { 0 },
            )
        }
    }

    #[inline]
    pub fn mtp_draft(&mut self, tok_id: i32, k: usize, out: &mut [i32]) -> usize {
        unsafe { (self.fn_mtp_draft)(self.handle, tok_id, k as c_int, out.as_mut_ptr()) as usize }
    }

    #[inline]
    pub fn mtp_draft_adaptive_v(
        &mut self,
        tok_id: i32,
        min_k: usize,
        max_k: usize,
        min_margin: f32,
        v_draft: usize,
        out: &mut [i32],
    ) -> usize {
        unsafe {
            (self.fn_mtp_draft_adaptive_v)(
                self.handle,
                tok_id,
                min_k as c_int,
                max_k as c_int,
                min_margin,
                v_draft as c_int,
                out.as_mut_ptr(),
            ) as usize
        }
    }

    #[inline]
    pub fn verify_greedy(&mut self, ids: &[i32], out_next: &mut [i32]) -> usize {
        unsafe {
            (self.fn_verify_greedy)(
                self.handle,
                ids.as_ptr(),
                ids.len() as c_int,
                out_next.as_mut_ptr(),
                std::ptr::null_mut(),
            ) as usize
        }
    }

    #[inline]
    pub fn has_spec_sample(&self) -> bool {
        self.fn_mtp_draft_step_topk.is_some()
            && self.fn_verify_topk.is_some()
            && self.fn_verify_commit.is_some()
    }

    #[inline]
    pub fn mtp_draft_step_topk(
        &mut self,
        cur_tok: i32,
        step: usize,
        v_draft: usize,
        out_ids64: &mut [i32; 64],
        out_vals64: &mut [f32; 64],
    ) -> usize {
        if let Some(f) = self.fn_mtp_draft_step_topk {
            unsafe {
                f(
                    self.handle,
                    cur_tok,
                    step as c_int,
                    v_draft as c_int,
                    out_ids64.as_mut_ptr(),
                    out_vals64.as_mut_ptr(),
                ) as usize
            }
        } else {
            0
        }
    }

    #[inline]
    pub fn verify_topk(
        &mut self,
        ids: &[i32],
        out_ids64: &mut [i32],
        out_vals64: &mut [f32],
    ) -> usize {
        if let Some(f) = self.fn_verify_topk {
            unsafe {
                f(
                    self.handle,
                    ids.as_ptr(),
                    ids.len() as c_int,
                    out_ids64.as_mut_ptr(),
                    out_vals64.as_mut_ptr(),
                ) as usize
            }
        } else {
            0
        }
    }

    #[inline]
    pub fn verify_commit(&mut self, ids: &[i32], n_keep: usize, last_tok: i32) {
        if let Some(f) = self.fn_verify_commit {
            unsafe { f(self.handle, ids.as_ptr(), ids.len() as c_int, n_keep as c_int, last_tok) }
        }
    }

    #[inline]
    pub fn snapshot_save(&mut self, include_logits: bool) -> i32 {
        unsafe { (self.fn_snapshot_save)(self.handle, if include_logits { 1 } else { 0 }) }
    }

    #[inline]
    pub fn snapshot_restore(&mut self, snap_id: i32, logits: Option<&mut [f32]>) -> i32 {
        let ptr = match logits {
            Some(buf) => buf.as_mut_ptr(),
            None => std::ptr::null_mut(),
        };
        unsafe { (self.fn_snapshot_restore)(self.handle, snap_id, ptr) }
    }

    #[inline]
    pub fn snapshot_free(&mut self, snap_id: i32) {
        unsafe { (self.fn_snapshot_free)(self.handle, snap_id) }
    }

    #[inline]
    pub fn snapshot_bytes(&mut self, snap_id: i32) -> u64 {
        unsafe { (self.fn_snapshot_bytes)(self.handle, snap_id) }
    }
}

impl Drop for HipEngineFfi {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
