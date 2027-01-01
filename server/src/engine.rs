use crate::config::Config;
use crate::ffi::HipEngineFfi;
use anyhow::{anyhow, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc::UnboundedSender;
use toktrie_hf_tokenizers::ByteTokenizer;

#[derive(Clone, Debug)]
pub struct GenRequest {
    pub prompt_ids: Vec<i32>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: Option<u64>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub logit_bias: Option<HashMap<i32, f32>>,
    pub stop: Vec<String>,
    pub response_format: Option<Value>,
    pub thinking_budget: Option<usize>,
    pub thinking_enabled: bool,
    pub thinking_answer_room: Option<usize>,
    pub is_user_anchor: bool,
}

#[derive(Clone, Debug)]
pub enum GenEvent {
    Token {
        #[allow(dead_code)]
        token_id: i32,
        text: String,
        thinking: bool,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        reasoning_details: Value,
        timings: Value,
    },
}

struct CacheEntry {
    key: Vec<i32>,
    snap_id: i32,
    bytes: u64,
    has_logits: bool,
    is_anchor: bool,
    last_used: u64,
}

pub struct EngineState {
    ffi: HipEngineFfi,
    logits_buf: Vec<f32>,
    cache: Vec<CacheEntry>,
    cache_tick: u64,
    cache_bytes: u64,
    cache_max_bytes: u64,
    cache_max_entries: usize,
    cache_hits: u64,
    cache_full_hits: u64,
    cache_misses: u64,
    cache_stores: u64,
    cache_evicted: u64,
    cache_tokens_saved: u64,
    cache_prompt_tokens_total: u64,
    cache_store_ms_total: f64,
    cache_restore_ms_total: f64,
    total_requests: u64,
    total_prompt_tokens: u64,
    total_completion_tokens: u64,
}

pub struct StrixJetEngine {
    pub cfg: Config,
    pub tok: Tokenizer,
    pub vocab_size: usize,
    pub has_mtp: bool,
    pub ckpt_path: String,
    pub arch: String,
    #[allow(dead_code)]
    pub tok_path: String,
    parser_factory: Option<ParserFactory>,
    eos_ids: HashSet<i32>,
    think_end_id: i32,
    closure_ids: Vec<i32>,
    post_think_ids: Vec<i32>,
    strip_special_strs: Vec<String>,
    state: Mutex<EngineState>,
}

fn resolve_open_model_paths(checkpoint: &str, tokenizer_dir: &str) -> Result<(String, Option<String>)> {
    let ckpt_p = Path::new(checkpoint);
    let ckpt_target: PathBuf = if ckpt_p.is_dir() {
        // Priority: SafeTensors directory (config.json) -> .strix -> .gguf
        if ckpt_p.join("config.json").is_file() {
            ckpt_p.to_path_buf()
        } else {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(ckpt_p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .collect();
            entries.sort();
            if let Some(sx) = entries.iter().find(|p| p.extension().and_then(|s| s.to_str()) == Some("strix")) {
                sx.clone()
            } else if let Some(gg) = entries.iter().find(|p| {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                p.extension().and_then(|s| s.to_str()) == Some("gguf")
                    && !n.starts_with("mmproj")
                    && !n.starts_with("dflash")
                    && !n.starts_with("mtp-")
            }) {
                gg.clone()
            } else {
                // Also check 1-level subdirectories (e.g. Q8_0/, UD-Q4_K_M/ from hf download)
                let mut found = None;
                for sub in &entries {
                    if sub.is_dir() {
                        if let Ok(rd) = std::fs::read_dir(sub) {
                            let mut sub_entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
                            sub_entries.sort();
                            if let Some(gg) = sub_entries.iter().find(|p| {
                                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                                p.extension().and_then(|s| s.to_str()) == Some("gguf")
                                    && !n.starts_with("mmproj")
                                    && !n.starts_with("dflash")
                                    && !n.starts_with("mtp-")
                            }) {
                                found = Some(gg.clone());
                                break;
                            }
                        }
                    }
                }
                match found {
                    Some(p) => p,
                    None => return Err(anyhow!("no .strix, .gguf, or config.json+.safetensors found in {}", checkpoint)),
                }
            }
        }
    } else {
        ckpt_p.to_path_buf()
    };

    let base_dir = if ckpt_target.is_dir() {
        ckpt_target.as_path()
    } else {
        ckpt_target.parent().unwrap_or_else(|| Path::new("."))
    };

    let tok_p = Path::new(tokenizer_dir);
    let tok_opt = if !tokenizer_dir.is_empty() && tok_p.is_file() {
        Some(tok_p.display().to_string())
    } else if !tokenizer_dir.is_empty() && tok_p.join("tokenizer.json").is_file() {
        Some(tok_p.join("tokenizer.json").display().to_string())
    } else if base_dir.join("tokenizer.json").is_file() {
        Some(base_dir.join("tokenizer.json").display().to_string())
    } else if base_dir.join("tokenizer/tokenizer.json").is_file() {
        Some(base_dir.join("tokenizer/tokenizer.json").display().to_string())
    } else {
        None // Will fall back to GGUF embedded tokenizer exported by engine!
    };

    Ok((ckpt_target.display().to_string(), tok_opt))
}

impl StrixJetEngine {
    pub fn new(cfg: Config) -> Result<Self> {
        let (ckpt_path, tok_opt) = resolve_open_model_paths(&cfg.checkpoint, &cfg.tokenizer)?;

        eprintln!("[strixjet] loading checkpoint={} max_ctx={}", ckpt_path, cfg.ctx);

        let ffi = HipEngineFfi::new(
            cfg.lib_path.as_deref(),
            &ckpt_path,
            "",
            cfg.drafter_path.as_deref().unwrap_or(""),
            cfg.ctx,
        )?;
        let vocab_size = ffi.vocab_size;
        let has_mtp = ffi.has_mtp;
        let arch = ffi.arch.clone();

        let tok_path = if let Some(tp) = tok_opt {
            tp
        } else if !ffi.auto_tokenizer_path.is_empty() && Path::new(&ffi.auto_tokenizer_path).is_file() {
            ffi.auto_tokenizer_path.clone()
        } else {
            return Err(anyhow!("tokenizer.json not found (and none exported from checkpoint)"));
        };

        let tok = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("failed to load tokenizer {}: {}", tok_path, e))?;

        let parser_factory = if cfg.grammar_enabled {
            match ByteTokenizer::from_file(&tok_path)
                .and_then(|bt| bt.into_tok_env(Some(vocab_size)))
                .and_then(|env| {
                    let mut pf = ParserFactory::new_simple(&env)?;
                    pf.quiet();
                    Ok(pf)
                }) {
                Ok(pf) => Some(pf),
                Err(e) => {
                    eprintln!("[strixjet] warning: llguidance init failed: {}", e);
                    None
                }
            }
        } else {
            None
        };

        let mut eos_ids: HashSet<i32> = ffi.eos_ids.iter().copied().collect();
        for s in ["<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>", "<|eot|>", "<|eom|>", "<[end\u{2581}of\u{2581}sentence]>", "</s>"] {
            if let Some(id) = tok.token_to_id(s) {
                eos_ids.insert(id as i32);
            }
        }
        if eos_ids.is_empty() {
            eos_ids.insert(151645);
            eos_ids.insert(151643);
        }

        let think_end_id = tok.token_to_id("</think>").map(|id| id as i32).unwrap_or(-1);
        let closure_text = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";
        let closure_ids: Vec<i32> = tok
            .encode(closure_text, false)
            .map(|e| e.get_ids().iter().map(|&x| x as i32).collect())
            .unwrap_or_default();
        let post_think_ids: Vec<i32> = Vec::new();

        let strip_special_strs = vec![
            "<|im_end|>".to_string(),
            "<|endoftext|>".to_string(),
            "<|im_start|>".to_string(),
            "<|eot_id|>".to_string(),
            "<|eom|>".to_string(),
            "<[end\u{2581}of\u{2581}sentence]>".to_string(),
            "<think>".to_string(),
            "</think>".to_string(),
        ];

        let cache_max_bytes = (cfg.prompt_cache_mb as u64) * 1024 * 1024;
        let state = EngineState {
            ffi,
            logits_buf: vec![0.0f32; vocab_size],
            cache: Vec::new(),
            cache_tick: 0,
            cache_bytes: 0,
            cache_max_bytes,
            cache_max_entries: 32,
            cache_hits: 0,
            cache_full_hits: 0,
            cache_misses: 0,
            cache_stores: 0,
            cache_evicted: 0,
            cache_tokens_saved: 0,
            cache_prompt_tokens_total: 0,
            cache_store_ms_total: 0.0,
            cache_restore_ms_total: 0.0,
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
        };

        eprintln!(
            "[strixjet] ready: vocab={} mtp={} ctx={} v_draft={} cache={}MB",
            vocab_size, has_mtp, cfg.ctx, cfg.mtp_v_draft, cfg.prompt_cache_mb
        );

        Ok(Self {
            cfg,
            tok,
            vocab_size,
            has_mtp,
            ckpt_path,
            arch,
            tok_path,
            parser_factory,
            eos_ids,
            think_end_id,
            closure_ids,
            post_think_ids,
            strip_special_strs,
            state: Mutex::new(state),
        })
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Vec<i32> {
        self.tok
            .encode(text, add_special)
            .map(|e| e.get_ids().iter().map(|&x| x as i32).collect())
            .unwrap_or_default()
    }

    pub fn detokenize(&self, ids: &[i32]) -> String {
        let u: Vec<u32> = ids.iter().filter(|&&x| x >= 0).map(|&x| x as u32).collect();
        self.tok.decode(&u, false).unwrap_or_default()
    }

    pub fn cache_report(&self) -> Value {
        let Ok(st) = self.state.try_lock() else {
            return json!({
                "enabled": self.cfg.prompt_cache_enabled,
                "busy": true,
            });
        };
        let hit_rate = if st.cache_hits + st.cache_misses > 0 {
            st.cache_hits as f64 / (st.cache_hits + st.cache_misses) as f64
        } else {
            0.0
        };
        json!({
            "enabled": self.cfg.prompt_cache_enabled,
            "entries": st.cache.len(),
            "max_entries": st.cache_max_entries,
            "bytes": st.cache_bytes,
            "max_bytes": st.cache_max_bytes,
            "hits": st.cache_hits,
            "full_hits": st.cache_full_hits,
            "misses": st.cache_misses,
            "hit_rate": (hit_rate * 10000.0).round() / 10000.0,
            "stores": st.cache_stores,
            "evicted": st.cache_evicted,
            "tokens_saved": st.cache_tokens_saved,
            "prompt_tokens_total": st.cache_prompt_tokens_total,
            "store_ms_total": (st.cache_store_ms_total * 10.0).round() / 10.0,
            "restore_ms_total": (st.cache_restore_ms_total * 10.0).round() / 10.0,
        })
    }

    pub fn metrics_prometheus(&self) -> String {
        let Ok(st) = self.state.try_lock() else {
            return "# strixjet engine busy\nstrixjet_engine_busy 1\n".to_string();
        };
        format!(
            "# HELP strixjet_requests_total Total inference requests\n\
             # TYPE strixjet_requests_total counter\n\
             strixjet_requests_total {}\n\
             # HELP strixjet_prompt_tokens_total Total prompt tokens processed\n\
             # TYPE strixjet_prompt_tokens_total counter\n\
             strixjet_prompt_tokens_total {}\n\
             # HELP strixjet_completion_tokens_total Total completion tokens generated\n\
             # TYPE strixjet_completion_tokens_total counter\n\
             strixjet_completion_tokens_total {}\n\
             # HELP strixjet_prompt_cache_hits_total Prompt cache prefix hits\n\
             # TYPE strixjet_prompt_cache_hits_total counter\n\
             strixjet_prompt_cache_hits_total {}\n\
             # HELP strixjet_prompt_cache_bytes Current prompt cache bytes\n\
             # TYPE strixjet_prompt_cache_bytes gauge\n\
             strixjet_prompt_cache_bytes {}\n",
            st.total_requests,
            st.total_prompt_tokens,
            st.total_completion_tokens,
            st.cache_hits,
            st.cache_bytes
        )
    }

    fn build_matcher(&self, rf: Option<&Value>) -> Option<Matcher> {
        let rf = rf?;
        let pf = self.parser_factory.as_ref()?;
        let ty = rf.get("type").and_then(|v| v.as_str())?;
        let schema = match ty {
            "json_object" => json!({"type": "object"}),
            "json_schema" => {
                let js = rf.get("json_schema")?;
                js.get("schema").cloned().unwrap_or_else(|| js.clone())
            }
            _ => return None,
        };
        let grammar = TopLevelGrammar::from_json_schema(schema);
        Some(Matcher::new(pf.create_parser(grammar)))
    }

    fn clean_special(&self, s: &str) -> String {
        let mut out = s.to_string();
        for sp in &self.strip_special_strs {
            if out.contains(sp.as_str()) {
                out = out.replace(sp.as_str(), "");
            }
        }
        out
    }

    fn pl_lookup(&self, history: &[i32], k_max: usize) -> Vec<i32> {
        let base_ng = self.cfg.pld_ngram;
        if base_ng < 2 || k_max == 0 {
            return Vec::new();
        }
        // When MTP neural drafter is active, require >=5-gram matches so common 3-grams
        // never steal rounds from the much higher-accuracy MTP drafter!
        let ng = if self.has_mtp && self.cfg.mtp_enabled {
            base_ng.max(5)
        } else {
            base_ng
        };
        if history.len() <= ng {
            return Vec::new();
        }
        let n = history.len();
        let needle = &history[n - ng..];
        let limit = n - ng;
        // Search backwards from most recent match (bounded to last 8192 tokens for O(1) latency)
        let start_lo = limit.saturating_sub(8192);
        for i in (start_lo..limit).rev() {
            if &history[i..i + ng] == needle {
                let avail = (n - ng).saturating_sub(i);
                let take = k_max.min(avail);
                if take >= 1 {
                    return history[i + ng..i + ng + take].to_vec();
                }
            }
        }
        Vec::new()
    }

    pub fn generate(&self, req: &GenRequest, tx: &UnboundedSender<GenEvent>) {
        self.generate_cancellable(req, tx, None);
    }

    pub fn generate_cancellable(
        &self,
        req: &GenRequest,
        tx: &UnboundedSender<GenEvent>,
        cancel: Option<&Arc<AtomicI32>>,
    ) {
        let is_cancelled = || -> bool {
            tx.is_closed() || cancel.map(|c| c.load(Ordering::Relaxed) != 0).unwrap_or(false)
        };
        if is_cancelled() {
            return;
        }
        let mut st_guard = self.state.lock().unwrap();
        let st = &mut *st_guard;
        if is_cancelled() {
            return;
        }
        let t_start = Instant::now();
        let prompt_n = req.prompt_ids.len();
        st.total_requests += 1;
        st.total_prompt_tokens += prompt_n as u64;

        let eff_think_pp = if req.presence_penalty == 0.0 && req.temperature > 0.0 {
            self.cfg.think_presence_penalty
        } else {
            0.0
        };
        let mut matcher = self.build_matcher(req.response_format.as_ref());
        let base_need_logits = req.temperature > 0.0
            || req.presence_penalty != 0.0
            || eff_think_pp != 0.0
            || req.frequency_penalty != 0.0
            || (req.repetition_penalty - 1.0).abs() > 1e-6
            || req.logit_bias.as_ref().map(|m| !m.is_empty()).unwrap_or(false);

        let mut in_thinking = req.thinking_enabled;
        let need_l_init = base_need_logits || (matcher.is_some() && !in_thinking);

        if let Some(c) = cancel {
            st.ffi.set_cancel_ptr(c.as_ptr());
        }
        // Prefill with LRU prefix prompt cache
        let (arg_id, cached_tokens) = self.prefill_with_cache(st, &req.prompt_ids, need_l_init, req.is_user_anchor);
        st.ffi.set_cancel_ptr(std::ptr::null());
        if arg_id < 0 || is_cancelled() {
            return;
        }
        let t_prefill = Instant::now();

        let max_tokens = req.max_tokens.min(self.cfg.max_tokens_cap).max(1);
        let think_limit_room = req
            .thinking_answer_room
            .unwrap_or_else(|| 1024usize.max(max_tokens * 15 / 100));
        let (think_limit, think_limit_reason) = if let Some(b) = req.thinking_budget {
            (b, "thinking_budget")
        } else {
            (max_tokens.saturating_sub(think_limit_room), "answer_room")
        };

        let mut rng = match req.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_entropy(),
        };

        let prompt_set: HashSet<i32> = if (req.repetition_penalty - 1.0).abs() > 1e-6 {
            req.prompt_ids.iter().copied().collect()
        } else {
            HashSet::new()
        };
        let mut gen_counts: HashMap<i32, usize> = HashMap::new();

        let mut completion_tokens: usize = 0;
        let mut reasoning_tokens: usize = 0;
        let mut gen_think_count: usize = 0;
        let mut think_toks: Vec<i32> = Vec::with_capacity(512);
        let mut think_loop_reason: Option<&'static str> = None;
        let mut closed_at: Option<usize> = None;
        let mut closed_by: Option<&'static str> = None;
        let mut finish_reason = "length".to_string();

        // Speculative decoding state
        let mut spec_head_rounds: usize = 0;
        let mut spec_head_drafted: usize = 0;
        let mut spec_head_accepted: usize = 0;
        let mut spec_pld_rounds: usize = 0;
        let mut spec_pld_drafted: usize = 0;
        let mut spec_pld_accepted: usize = 0;
        let mut cur_mtp_k = self.cfg.mtp_k;
        let mut cur_v_draft = self.cfg.mtp_v_draft.min(self.vocab_size);
        let mut v_draft_misses: usize = 0;
        let mut ema_acc: f32 = 0.68;
        let mut ema_rounds: usize = 0;
        let mut drafts_buf = [0i32; 10];
        let mut ver_in = [0i32; 10];
        let mut ver_out = [0i32; 10];

        let mut all_toks: Vec<i32> = Vec::with_capacity(prompt_n + max_tokens);
        all_toks.extend_from_slice(&req.prompt_ids);

        // O(1) incremental UTF-8-safe rolling window decoders (never drops split multi-byte UTF-8 chars)
        struct IncrDec {
            think_win_ids: Vec<u32>,
            think_emitted: usize,
            ans_win_ids: Vec<u32>,
            ans_emitted: usize,
            ans_str_emitted: String,
            strip_leading_nl: bool,
        }
        impl IncrDec {
            fn push(&mut self, eng: &StrixJetEngine, tid: i32, is_think: bool, track_stop: bool) -> String {
                if tid < 0 {
                    return String::new();
                }
                if is_think {
                    self.think_win_ids.push(tid as u32);
                    let raw = eng.tok.decode(&self.think_win_ids, false).unwrap_or_default();
                    let full = eng.clean_special(&raw);
                    let valid_end = full.trim_end_matches('\u{FFFD}').len();
                    let delta = if valid_end > self.think_emitted && full.is_char_boundary(self.think_emitted) {
                        let d = full[self.think_emitted..valid_end].to_string();
                        self.think_emitted = valid_end;
                        d
                    } else {
                        String::new()
                    };
                    if self.think_win_ids.len() >= 24 && valid_end == full.len() {
                        let keep = self.think_win_ids[self.think_win_ids.len() - 4..].to_vec();
                        self.think_win_ids = keep;
                        let r2 = eng.tok.decode(&self.think_win_ids, false).unwrap_or_default();
                        self.think_emitted = eng.clean_special(&r2).len();
                    }
                    delta
                } else {
                    self.ans_win_ids.push(tid as u32);
                    let raw = eng.tok.decode(&self.ans_win_ids, false).unwrap_or_default();
                    let full = eng.clean_special(&raw);
                    let valid_end = full.trim_end_matches('\u{FFFD}').len();
                    let mut delta = if valid_end > self.ans_emitted && full.is_char_boundary(self.ans_emitted) {
                        let d = full[self.ans_emitted..valid_end].to_string();
                        self.ans_emitted = valid_end;
                        d
                    } else {
                        String::new()
                    };
                    if self.ans_win_ids.len() >= 24 && valid_end == full.len() {
                        let keep = self.ans_win_ids[self.ans_win_ids.len() - 4..].to_vec();
                        self.ans_win_ids = keep;
                        let r2 = eng.tok.decode(&self.ans_win_ids, false).unwrap_or_default();
                        self.ans_emitted = eng.clean_special(&r2).len();
                    }
                    if self.strip_leading_nl {
                        let trimmed = delta.trim_start_matches('\n').to_string();
                        if !trimmed.is_empty() {
                            self.strip_leading_nl = false;
                        }
                        delta = trimmed;
                    }
                    if track_stop && !delta.is_empty() {
                        self.ans_str_emitted.push_str(&delta);
                    }
                    delta
                }
            }
        }
        let mut dec = IncrDec {
            think_win_ids: Vec::with_capacity(32),
            think_emitted: 0,
            ans_win_ids: Vec::with_capacity(32),
            ans_emitted: 0,
            ans_str_emitted: String::new(),
            strip_leading_nl: false,
        };
        let track_stop = !req.stop.is_empty();

        let first_tok = Self::select_token(
            arg_id,
            need_l_init,
            &mut st.logits_buf,
            req,
            if in_thinking { eff_think_pp } else { 0.0 },
            if in_thinking { None } else { matcher.as_mut() },
            &prompt_set,
            &gen_counts,
            &mut rng,
        );

        let mut pending: Vec<i32> = Vec::with_capacity(10);
        pending.push(first_tok);
        let mut pend_idx: usize = 0;

        while completion_tokens < max_tokens && pend_idx < pending.len() {
            if is_cancelled() {
                return;
            }
            let tok_id = pending[pend_idx];
            pend_idx += 1;
            all_toks.push(tok_id);

            if self.eos_ids.contains(&tok_id) {
                completion_tokens += 1;
                finish_reason = "stop".to_string();
                break;
            }

            if in_thinking && tok_id == self.think_end_id {
                reasoning_tokens += 1;
                completion_tokens += 1;
                in_thinking = false;
                dec.strip_leading_nl = true;
                if completion_tokens >= max_tokens {
                    finish_reason = "length".to_string();
                    break;
                }
                if pend_idx >= pending.len() {
                    let need_l = base_need_logits || matcher.is_some();
                    let a = st.ffi.forward(
                        &[tok_id],
                        if need_l { Some(&mut st.logits_buf) } else { None },
                        true,
                    );
                    let nxt = Self::select_token(
                        a,
                        need_l,
                        &mut st.logits_buf,
                        req,
                        0.0,
                        matcher.as_mut(),
                        &prompt_set,
                        &gen_counts,
                        &mut rng,
                    );
                    pending.clear();
                    pend_idx = 0;
                    pending.push(nxt);
                }
                continue;
            }

            if base_need_logits {
                *gen_counts.entry(tok_id).or_insert(0) += 1;
            }
            completion_tokens += 1;
            if in_thinking {
                reasoning_tokens += 1;
                gen_think_count += 1;
                if self.cfg.think_loop_guard && self.think_end_id >= 0 {
                    think_toks.push(tok_id);
                    if think_loop_reason.is_none() && gen_think_count >= 96 && (gen_think_count & 15) == 0 {
                        think_loop_reason = Self::detect_thinking_loop(&think_toks);
                    }
                }
            } else if let Some(m) = matcher.as_mut() {
                let _ = m.consume_token(tok_id as u32);
            }

            let delta = dec.push(self, tok_id, in_thinking, track_stop);
            if !delta.is_empty() {
                if !in_thinking && track_stop {
                    let mut hit_stop = false;
                    for stop_s in &req.stop {
                        if let Some(pos) = dec.ans_str_emitted.find(stop_s.as_str()) {
                            let prev_len = dec.ans_str_emitted.len() - delta.len();
                            if pos > prev_len {
                                let keep = pos - prev_len;
                                let piece = delta[..keep.min(delta.len())].to_string();
                                if !piece.is_empty() {
                                    let _ = tx.send(GenEvent::Token {
                                        token_id: tok_id,
                                        text: piece,
                                        thinking: false,
                                    });
                                }
                            }
                            finish_reason = "stop".to_string();
                            hit_stop = true;
                            break;
                        }
                    }
                    if hit_stop {
                        break;
                    }
                }
                let _ = tx.send(GenEvent::Token {
                    token_id: tok_id,
                    text: delta,
                    thinking: in_thinking,
                });
            }

            if !in_thinking {
                if let Some(m) = matcher.as_ref() {
                    if m.is_stopped() {
                        if completion_tokens < max_tokens {
                            completion_tokens += 1;
                        }
                        finish_reason = "stop".to_string();
                        break;
                    }
                }
            }

            if completion_tokens >= max_tokens {
                finish_reason = "length".to_string();
                break;
            }

            // Thinking budget / answer-room / thinking-loop forced closure
            // Only close at the boundary of `pending` (pend_idx >= pending.len()) so tok_id is
            // guaranteed to be the exact next un-fed token in st.ffi's KV cache!
            let close_reason = if in_thinking && self.think_end_id >= 0 && pend_idx >= pending.len() {
                if gen_think_count >= think_limit {
                    Some(think_limit_reason)
                } else {
                    think_loop_reason
                }
            } else {
                None
            };
            if let Some(reason) = close_reason {
                closed_at = Some(gen_think_count);
                closed_by = Some(reason);
                eprintln!(
                    "[strixjet] closing </think> early: reason={} think_tokens={}",
                    reason, gen_think_count
                );
                pending.clear();
                pend_idx = 0;

                for &cid in &self.closure_ids {
                    if completion_tokens >= max_tokens {
                        break;
                    }
                    completion_tokens += 1;
                    reasoning_tokens += 1;
                    let cdelta = dec.push(self, cid, true, false);
                    if !cdelta.is_empty() {
                        let _ = tx.send(GenEvent::Token {
                            token_id: cid,
                            text: cdelta,
                            thinking: true,
                        });
                    }
                }
                if completion_tokens >= max_tokens {
                    finish_reason = "length".to_string();
                    break;
                }
                completion_tokens += 1;
                reasoning_tokens += 1;
                in_thinking = false;
                dec.strip_leading_nl = true;
                if completion_tokens >= max_tokens {
                    finish_reason = "length".to_string();
                    break;
                }

                let mut feed = Vec::with_capacity(2 + self.closure_ids.len() + self.post_think_ids.len());
                feed.push(tok_id);
                feed.extend_from_slice(&self.closure_ids);
                feed.push(self.think_end_id);
                feed.extend_from_slice(&self.post_think_ids);
                all_toks.extend_from_slice(&self.closure_ids);
                all_toks.push(self.think_end_id);
                all_toks.extend_from_slice(&self.post_think_ids);

                let need_l = base_need_logits || matcher.is_some();
                let a = st.ffi.forward(
                    &feed,
                    if need_l { Some(&mut st.logits_buf) } else { None },
                    true,
                );
                let nxt = Self::select_token(
                    a,
                    need_l,
                    &mut st.logits_buf,
                    req,
                    0.0,
                    matcher.as_mut(),
                    &prompt_set,
                    &gen_counts,
                    &mut rng,
                );
                pending.push(nxt);
                continue;
            }

            if pend_idx < pending.len() {
                continue;
            }

            // Advance engine from tok_id: speculative decoding for BOTH greedy AND stochastic sampling!
            let active_think_pp = if in_thinking { eff_think_pp } else { 0.0 };
            let eff_spec_pp = req.presence_penalty + active_think_pp;
            let need_l = base_need_logits || (matcher.is_some() && !in_thinking);
            let can_spec_greedy =
                !need_l && ((self.has_mtp && self.cfg.mtp_enabled) || self.cfg.pld_ngram > 0);
            let can_spec_penalties = req.frequency_penalty == 0.0
                && (req.repetition_penalty - 1.0).abs() <= 1e-6
                && req.logit_bias.as_ref().map(|m| m.is_empty()).unwrap_or(true);
            let can_spec_sample = req.temperature > 0.0
                && can_spec_penalties
                && (matcher.is_none() || in_thinking)
                && (req.top_k == 0 || req.top_k <= 64)
                && self.has_mtp
                && self.cfg.mtp_enabled
                && st.ffi.has_spec_sample();

            if can_spec_sample {
                let rem_budget = max_tokens - completion_tokens;
                let mut k_cap = self.cfg.mtp_max_k.min(rem_budget.saturating_sub(1)).min(6);
                if in_thinking {
                    k_cap = k_cap.min(think_limit.saturating_sub(gen_think_count + 1));
                }
                if all_toks.len() + k_cap + 1 >= self.cfg.ctx {
                    k_cap = 0;
                }
                if k_cap >= 1 {
                    let k_lo = self.cfg.mtp_min_k.max(2).min(k_cap);
                    let max_eff = if ema_rounds >= 3 && ema_acc < 0.72 { 3 } else { 6 };
                    let k_want = cur_mtp_k.max(k_lo).min(k_cap).min(max_eff);
                    let mut s_drafts: Vec<i32> = Vec::with_capacity(k_want);
                    let mut s_qs: Vec<Vec<(i32, f32)>> = Vec::with_capacity(k_want);
                    let mut d_ids = [0i32; 64];
                    let mut d_vals = [0.0f32; 64];
                    let mut cur_d = tok_id;
                    for s in 0..k_want {
                        let got = st.ffi.mtp_draft_step_topk(cur_d, s, cur_v_draft, &mut d_ids, &mut d_vals);
                        if got == 0 {
                            break;
                        }
                        let q_s = Self::dist_from_topk64(&d_ids, &d_vals, req, eff_spec_pp, &gen_counts, &s_drafts);
                        if q_s.is_empty() {
                            break;
                        }
                        let next_d = Self::sample_dist(&q_s, &mut rng);
                        if self.eos_ids.contains(&next_d)
                            || (in_thinking
                                && next_d == self.think_end_id
                                && (matcher.is_some() || active_think_pp != 0.0))
                        {
                            break;
                        }
                        s_drafts.push(next_d);
                        s_qs.push(q_s);
                        cur_d = next_d;
                    }

                    if !s_drafts.is_empty() {
                        let nd = s_drafts.len().min(8);
                        ver_in[0] = tok_id;
                        ver_in[1..1 + nd].copy_from_slice(&s_drafts[..nd]);
                        let mut v_ids = [0i32; 10 * 64];
                        let mut v_vals = [0.0f32; 10 * 64];
                        let got_t = st.ffi.verify_topk(&ver_in[..1 + nd], &mut v_ids, &mut v_vals);
                        if got_t == 1 + nd {
                            pending.clear();
                            pend_idx = 0;
                            let mut n_keep = 0usize;
                            let mut all_accepted = true;
                            for i in 0..nd {
                                let p_i = Self::dist_from_topk64(
                                    &v_ids[i * 64..(i + 1) * 64],
                                    &v_vals[i * 64..(i + 1) * 64],
                                    req,
                                    eff_spec_pp,
                                    &gen_counts,
                                    &s_drafts[..i],
                                );
                                let d = s_drafts[i];
                                let pd = p_i.iter().find(|&&(id, _)| id == d).map(|&(_, p)| p).unwrap_or(0.0);
                                let qd = s_qs[i].iter().find(|&&(id, _)| id == d).map(|&(_, q)| q).unwrap_or(0.0);
                                let accept = if qd <= 0.0 {
                                    false
                                } else if pd >= qd {
                                    true
                                } else {
                                    rng.gen::<f32>() * qd < pd
                                };
                                if accept {
                                    pending.push(d);
                                    n_keep += 1;
                                } else {
                                    let bonus = Self::sample_residual(&p_i, &s_qs[i], &mut rng);
                                    pending.push(bonus);
                                    n_keep += 1;
                                    all_accepted = false;
                                    break;
                                }
                            }
                            if all_accepted {
                                let p_last = Self::dist_from_topk64(
                                    &v_ids[nd * 64..(nd + 1) * 64],
                                    &v_vals[nd * 64..(nd + 1) * 64],
                                    req,
                                    eff_spec_pp,
                                    &gen_counts,
                                    &s_drafts[..nd],
                                );
                                let bonus = Self::sample_dist(&p_last, &mut rng);
                                pending.push(bonus);
                                n_keep = nd + 1;
                            }
                            let last_tok = *pending.last().unwrap_or(&tok_id);
                            st.ffi.verify_commit(&ver_in[..1 + nd], n_keep, last_tok);

                            let n_acc = n_keep.saturating_sub(1);
                            spec_head_rounds += 1;
                            spec_head_drafted += nd;
                            spec_head_accepted += n_acc;
                            ema_acc = 0.80 * ema_acc + 0.20 * (n_acc as f32 / nd.max(1) as f32);
                            ema_rounds += 1;
                            if n_acc == nd && nd >= cur_mtp_k {
                                cur_mtp_k = (nd + 1).min(self.cfg.mtp_max_k.min(6));
                            } else if n_acc == 0 || (nd >= 3 && n_acc + 2 <= nd) {
                                cur_mtp_k = nd.saturating_sub(1).max(k_lo);
                            }
                            for &vt in &pending {
                                if cur_v_draft < self.vocab_size && vt >= cur_v_draft as i32 && vt < 151643 {
                                    v_draft_misses += 1;
                                    if v_draft_misses >= 2 {
                                        v_draft_misses = 0;
                                        if cur_v_draft < 98304 && vt < 98304 {
                                            cur_v_draft = 98304;
                                        } else {
                                            cur_v_draft = self.vocab_size;
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                    }
                }
            }

            if can_spec_greedy {
                let rem_budget = max_tokens - completion_tokens;
                let max_k = if self.has_mtp && self.cfg.mtp_enabled {
                    self.cfg.mtp_max_k
                } else {
                    self.cfg.pld_chain
                };
                let mut k_cap = max_k.min(rem_budget.saturating_sub(1));
                if in_thinking {
                    k_cap = k_cap.min(think_limit.saturating_sub(gen_think_count + 1));
                }
                if all_toks.len() + k_cap + 1 >= self.cfg.ctx {
                    k_cap = 0;
                }

                if k_cap >= 1 {
                    let k_pld = self.cfg.pld_chain.min(k_cap);
                    let mut drafts = if k_pld >= 1 {
                        self.pl_lookup(&all_toks, k_pld)
                    } else {
                        Vec::new()
                    };
                    let used_pld = !drafts.is_empty();

                    if !used_pld && self.has_mtp && self.cfg.mtp_enabled {
                        let eff_margin = if self.cfg.mtp_min_margin > 0.0 {
                            if ema_rounds >= 3 {
                                let t_acc = ((ema_acc - 0.58) / 0.18).clamp(0.0, 1.0);
                                1.65 - t_acc * 0.75
                            } else {
                                self.cfg.mtp_min_margin
                            }
                        } else {
                            0.0
                        };
                        let nd = if eff_margin > 0.0 {
                            let k_lo = self.cfg.mtp_min_k.min(k_cap);
                            st.ffi.mtp_draft_adaptive_v(
                                tok_id,
                                k_lo,
                                k_cap,
                                eff_margin,
                                cur_v_draft,
                                &mut drafts_buf,
                            )
                        } else {
                            let k_use = cur_mtp_k.min(k_cap);
                            st.ffi.mtp_draft(tok_id, k_use, &mut drafts_buf)
                        };
                        drafts.extend_from_slice(&drafts_buf[..nd]);
                    }

                    if !drafts.is_empty() && in_thinking && matcher.is_some() {
                        if let Some(pos) = drafts.iter().position(|&d| d == self.think_end_id) {
                            drafts.truncate(pos);
                        }
                    }
                    if !drafts.is_empty() {
                        if let Some(pos) = drafts.iter().position(|d| self.eos_ids.contains(d)) {
                            drafts.truncate(pos);
                        }
                    }

                    if !drafts.is_empty() {
                        let nd = drafts.len().min(8);
                        ver_in[0] = tok_id;
                        ver_in[1..1 + nd].copy_from_slice(&drafts[..nd]);
                        let n_keep = st.ffi.verify_greedy(&ver_in[..1 + nd], &mut ver_out);
                        let n_acc = n_keep.saturating_sub(1);
                        if used_pld {
                            spec_pld_rounds += 1;
                            spec_pld_drafted += nd;
                            spec_pld_accepted += n_acc;
                        } else {
                            spec_head_rounds += 1;
                            spec_head_drafted += nd;
                            spec_head_accepted += n_acc;
                            ema_acc = 0.80 * ema_acc + 0.20 * (n_acc as f32 / nd.max(1) as f32);
                            ema_rounds += 1;
                            if n_acc == nd && nd == cur_mtp_k {
                                cur_mtp_k = (cur_mtp_k + 1).min(self.cfg.mtp_max_k);
                            } else if n_acc == 0 || (cur_mtp_k >= 3 && n_acc + 2 <= cur_mtp_k) {
                                cur_mtp_k = cur_mtp_k.saturating_sub(1).max(self.cfg.mtp_min_k);
                            }
                        }

                        pending.clear();
                        pend_idx = 0;
                        for &vt in &ver_out[..n_keep] {
                            pending.push(vt);
                            if cur_v_draft < self.vocab_size && vt >= cur_v_draft as i32 && vt < 151643 {
                                v_draft_misses += 1;
                                if v_draft_misses >= 2 {
                                    v_draft_misses = 0;
                                    if cur_v_draft < 65536 && vt < 65536 {
                                        cur_v_draft = 65536;
                                    } else if cur_v_draft < 98304 && vt < 98304 {
                                        cur_v_draft = 98304;
                                    } else {
                                        cur_v_draft = self.vocab_size;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
            }

            // Regular serial T=1 step
            let a = st.ffi.forward(
                &[tok_id],
                if need_l { Some(&mut st.logits_buf) } else { None },
                true,
            );
            let nxt = Self::select_token(
                a,
                need_l,
                &mut st.logits_buf,
                req,
                active_think_pp,
                if in_thinking { None } else { matcher.as_mut() },
                &prompt_set,
                &gen_counts,
                &mut rng,
            );
            pending.clear();
            pend_idx = 0;
            pending.push(nxt);
        }

        let t_end = Instant::now();
        st.total_completion_tokens += completion_tokens as u64;

        let prompt_s = (t_prefill - t_start).as_secs_f64().max(1e-6);
        let pred_s = (t_end - t_prefill).as_secs_f64().max(1e-6);
        let prompt_ms = (prompt_s * 10000.0).round() / 10.0;
        let pred_ms = (pred_s * 10000.0).round() / 10.0;
        let uncached_n = prompt_n.saturating_sub(cached_tokens);
        let prompt_tps = if uncached_n > 0 {
            ((uncached_n as f64 / prompt_s) * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        let pred_tps = ((completion_tokens as f64 / pred_s) * 1000.0).round() / 1000.0;

        let mut details = json!({ "reasoning_tokens": reasoning_tokens });
        if let (Some(ca), Some(cb)) = (closed_at, closed_by) {
            details["reasoning_closed_at"] = json!(ca);
            details["reasoning_closed_by"] = json!(cb);
        }

        let total_rounds = spec_head_rounds + spec_pld_rounds;
        let mut timings = json!({
            "prompt_n": prompt_n,
            "prompt_ms": prompt_ms,
            "prompt_per_token_ms": if prompt_n > 0 { (prompt_ms / prompt_n as f64 * 1000.0).round() / 1000.0 } else { 0.0 },
            "prompt_per_second": prompt_tps,
            "predicted_n": completion_tokens,
            "predicted_ms": pred_ms,
            "predicted_per_token_ms": if completion_tokens > 0 { (pred_ms / completion_tokens as f64 * 1000.0).round() / 1000.0 } else { 0.0 },
            "predicted_per_second": pred_tps,
            "cache_n": cached_tokens,
        });
        if total_rounds > 0 {
            timings["speculative"] = json!({
                "drafter": if self.has_mtp && self.cfg.mtp_enabled { "mtp" } else { "lookup" },
                "rounds": total_rounds,
                "head": {
                    "rounds": spec_head_rounds,
                    "drafted": spec_head_drafted,
                    "accepted": spec_head_accepted,
                },
                "lookup": {
                    "rounds": spec_pld_rounds,
                    "drafted": spec_pld_drafted,
                    "accepted": spec_pld_accepted,
                },
            });
        }

        let _ = tx.send(GenEvent::Done {
            finish_reason,
            prompt_tokens: prompt_n,
            completion_tokens,
            cached_tokens,
            reasoning_details: details,
            timings,
        });
    }

    fn cache_store(&self, st: &mut EngineState, key: &[i32], include_logits: bool, is_anchor: bool) {
        if !self.cfg.prompt_cache_enabled || key.len() < 4 {
            return;
        }
        // OOM guard for 512k context: ~65MB DeltaNet/PLE state + ~11,456 B/tok INT8 KV cache
        let est_bytes = 65u64 * 1024 * 1024 + (key.len() as u64) * 11600;
        if est_bytes > st.cache_max_bytes {
            return;
        }

        if let Some(pos) = st.cache.iter().position(|e| e.key.as_slice() == key) {
            if st.cache[pos].has_logits || !include_logits {
                st.cache_tick += 1;
                st.cache[pos].last_used = st.cache_tick;
                if is_anchor {
                    st.cache[pos].is_anchor = true;
                }
                return;
            }
            let keep_anchor = st.cache[pos].is_anchor || is_anchor;
            let old = st.cache.remove(pos);
            st.ffi.snapshot_free(old.snap_id);
            st.cache_bytes = st.cache_bytes.saturating_sub(old.bytes);
            let _ = keep_anchor;
        }

        // Replace obsolete strict-prefix parent snapshots of THIS same conversation BEFORE
        // allocating the new snapshot or running LRU eviction so sibling conversations are NEVER
        // evicted when one conversation advances!
        // IMPORTANT: When storing a rolling tool-loop tip (is_anchor == false), PRESERVE the
        // conversation's last_user anchor snapshot (is_anchor == true) so if a subsequent user
        // turn strips prior assistant thinking, we hit ~98% of the prompt instead of 0%!
        let mut i = 0;
        while i < st.cache.len() {
            let e_len = st.cache[i].key.len();
            let same_conv_parent = e_len < key.len() && key[..e_len] == st.cache[i].key[..];
            if same_conv_parent && (is_anchor || !st.cache[i].is_anchor) {
                let old = st.cache.remove(i);
                st.ffi.snapshot_free(old.snap_id);
                st.cache_bytes = st.cache_bytes.saturating_sub(old.bytes);
            } else {
                i += 1;
            }
        }

        // Evict LRU entries BEFORE allocating the new snapshot to keep peak host RAM bounded
        while !st.cache.is_empty()
            && (st.cache_bytes + est_bytes > st.cache_max_bytes || st.cache.len() >= st.cache_max_entries)
        {
            if let Some((lru_idx, _)) = st.cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
                let ev = st.cache.remove(lru_idx);
                st.ffi.snapshot_free(ev.snap_id);
                st.cache_bytes = st.cache_bytes.saturating_sub(ev.bytes);
                st.cache_evicted += 1;
            } else {
                break;
            }
        }

        let t0 = Instant::now();
        let snap_id = st.ffi.snapshot_save(include_logits);
        if snap_id < 0 {
            return;
        }
        let nbytes = st.ffi.snapshot_bytes(snap_id);
        st.cache_store_ms_total += t0.elapsed().as_secs_f64() * 1000.0;

        if nbytes > st.cache_max_bytes {
            st.ffi.snapshot_free(snap_id);
            return;
        }

        while !st.cache.is_empty()
            && (st.cache_bytes + nbytes > st.cache_max_bytes || st.cache.len() >= st.cache_max_entries)
        {
            if let Some((lru_idx, _)) = st.cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
                let ev = st.cache.remove(lru_idx);
                st.ffi.snapshot_free(ev.snap_id);
                st.cache_bytes = st.cache_bytes.saturating_sub(ev.bytes);
                st.cache_evicted += 1;
            } else {
                break;
            }
        }

        st.cache_tick += 1;
        let tick = st.cache_tick;
        st.cache.push(CacheEntry {
            key: key.to_vec(),
            snap_id,
            bytes: nbytes,
            has_logits: include_logits,
            is_anchor,
            last_used: tick,
        });
        st.cache_bytes += nbytes;
        st.cache_stores += 1;
    }

    fn prefill_with_cache(&self, st: &mut EngineState, prompt_ids: &[i32], need_logits: bool, is_anchor: bool) -> (i32, usize) {
        st.cache_prompt_tokens_total += prompt_ids.len() as u64;
        if !self.cfg.prompt_cache_enabled || prompt_ids.len() < 4 || st.cache.is_empty() {
            st.ffi.reset();
            st.cache_misses += 1;
            let arg = st.ffi.forward(
                prompt_ids,
                if need_logits { Some(&mut st.logits_buf) } else { None },
                true,
            );
            if arg >= 0 {
                self.cache_store(st, prompt_ids, need_logits, is_anchor);
            }
            return (arg, 0);
        }

        // Exact hit?
        if let Some(pos) = st.cache.iter().position(|e| e.key.as_slice() == prompt_ids) {
            if !need_logits || st.cache[pos].has_logits {
                st.cache_tick += 1;
                st.cache[pos].last_used = st.cache_tick;
                if is_anchor {
                    st.cache[pos].is_anchor = true;
                }
                let snap_id = st.cache[pos].snap_id;
                let t0 = Instant::now();
                let arg = st.ffi.snapshot_restore(
                    snap_id,
                    if need_logits { Some(&mut st.logits_buf) } else { None },
                );
                let restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
                st.cache_restore_ms_total += restore_ms;
                st.cache_hits += 1;
                st.cache_full_hits += 1;
                st.cache_tokens_saved += prompt_ids.len() as u64;
                if prompt_ids.len() >= 1024 {
                    eprintln!(
                        "[strixjet] cache EXACT HIT prompt={} restore={:.1}ms",
                        prompt_ids.len(),
                        restore_ms
                    );
                }
                return (arg, prompt_ids.len());
            }
        }

        // Longest strict prefix match
        let mut best_idx: Option<usize> = None;
        let mut best_len: usize = 0;
        for (i, e) in st.cache.iter().enumerate() {
            let klen = e.key.len();
            if klen < prompt_ids.len() && klen > best_len && prompt_ids[..klen] == e.key[..] {
                best_len = klen;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            st.cache_tick += 1;
            st.cache[idx].last_used = st.cache_tick;
            let snap_id = st.cache[idx].snap_id;
            let hit_anchor = st.cache[idx].is_anchor;
            let t0 = Instant::now();
            st.ffi.snapshot_restore(snap_id, None);
            let restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
            st.cache_restore_ms_total += restore_ms;
            let suffix = &prompt_ids[best_len..];
            if prompt_ids.len() >= 1024 {
                eprintln!(
                    "[strixjet] cache HIT prompt={} cached={} suffix={} from_anchor={} restore={:.1}ms",
                    prompt_ids.len(),
                    best_len,
                    suffix.len(),
                    hit_anchor,
                    restore_ms
                );
            }
            let arg = st.ffi.forward(
                suffix,
                if need_logits { Some(&mut st.logits_buf) } else { None },
                true,
            );
            if arg >= 0 {
                st.cache_hits += 1;
                st.cache_tokens_saved += best_len as u64;
                self.cache_store(st, prompt_ids, need_logits, is_anchor);
            }
            return (arg, best_len);
        }

        if prompt_ids.len() >= 1024 {
            let mut best_lcp = 0usize;
            let mut best_key_len = 0usize;
            for e in &st.cache {
                let lim = prompt_ids.len().min(e.key.len());
                let mut lcp = 0usize;
                while lcp < lim && prompt_ids[lcp] == e.key[lcp] {
                    lcp += 1;
                }
                if lcp > best_lcp {
                    best_lcp = lcp;
                    best_key_len = e.key.len();
                }
            }
            eprintln!(
                "[strixjet] cache MISS prompt={} best_lcp={}/{} entries={} used={}MB",
                prompt_ids.len(),
                best_lcp,
                best_key_len,
                st.cache.len(),
                st.cache_bytes / (1024 * 1024)
            );
        }

        st.ffi.reset();
        st.cache_misses += 1;
        let arg = st.ffi.forward(
            prompt_ids,
            if need_logits { Some(&mut st.logits_buf) } else { None },
            true,
        );
        if arg >= 0 {
            self.cache_store(st, prompt_ids, need_logits, is_anchor);
        }
        (arg, 0)
    }

    fn detect_thinking_loop(think_toks: &[i32]) -> Option<&'static str> {
        let n = think_toks.len();
        // 1. Exact periodic cycle at tail:
        //    - L in 16..=320 repeating 3x verbatim
        //    - L in 4..16 repeating 5x verbatim
        if n >= 96 {
            let max_l = 320.min(n / 3);
            for l in 4..=max_l {
                let reps = if l >= 16 { 3 } else { 5 };
                if n < l * reps {
                    continue;
                }
                let start = n - l * reps;
                let base = &think_toks[start..start + l];
                let mut all_match = true;
                for r in 1..reps {
                    if &think_toks[start + r * l..start + (r + 1) * l] != base {
                        all_match = false;
                        break;
                    }
                }
                if all_match {
                    return Some("thinking_loop_cycle");
                }
            }
        }

        // 2. Multi-scale paraphrase / hesitation oscillation attractor:
        //    - Short cycle  (W=320, prev=160, tail=160): seen4 >= 0.85, uniq4 <= 0.38, new_toks <= 0.035
        //    - Medium/long  (W=640, prev=448, tail=192): catches 160-400 tok loops like rotating 4-5 paragraphs
        //      where >= 85% of tail 4-grams already occurred verbatim in prev and <= 3% of tail tokens are new.
        //    Zero false positives on repetitive boilerplate code (new_toks ~0.10-0.20, seen4 ~0.60-0.78).
        let check_window = |w_len: usize, t_len: usize, min_seen4: f32, max_uniq4: f32, max_new: f32| -> bool {
            if n < w_len {
                return false;
            }
            let win = &think_toks[n - w_len..];
            let prev = &win[..w_len - t_len];
            let tail = &win[w_len - t_len..];

            let mut prev_toks: HashSet<i32> = HashSet::with_capacity(prev.len());
            for &id in prev {
                prev_toks.insert(id);
            }
            let new_cnt = tail.iter().filter(|id| !prev_toks.contains(id)).count();
            if (new_cnt as f32) / (tail.len() as f32) > max_new {
                return false;
            }

            let mut prev4: HashSet<[i32; 4]> = HashSet::with_capacity(prev.len());
            for w in prev.windows(4) {
                prev4.insert([w[0], w[1], w[2], w[3]]);
            }
            let mut all4: HashSet<[i32; 4]> = prev4.clone();
            let mut seen4_cnt = 0usize;
            let tail_4_total = tail.len().saturating_sub(3).max(1);
            for w in tail.windows(4) {
                let k = [w[0], w[1], w[2], w[3]];
                if prev4.contains(&k) {
                    seen4_cnt += 1;
                }
                all4.insert(k);
            }
            for i in (w_len - t_len).saturating_sub(3)..(w_len - t_len) {
                if i + 4 <= w_len {
                    all4.insert([win[i], win[i + 1], win[i + 2], win[i + 3]]);
                }
            }
            let seen4 = (seen4_cnt as f32) / (tail_4_total as f32);
            let uniq4 = (all4.len() as f32) / ((w_len - 3) as f32);
            seen4 >= min_seen4 && uniq4 <= max_uniq4
        };

        if check_window(320, 160, 0.85, 0.38, 0.035) {
            return Some("thinking_loop");
        }
        if check_window(640, 192, 0.85, 0.55, 0.030) {
            return Some("thinking_loop_long");
        }
        None
    }

    fn select_token(
        arg_id: i32,
        need_logits: bool,
        logits: &mut [f32],
        req: &GenRequest,
        extra_presence_penalty: f32,
        matcher: Option<&mut Matcher>,
        prompt_set: &HashSet<i32>,
        gen_counts: &HashMap<i32, usize>,
        rng: &mut StdRng,
    ) -> i32 {
        if !need_logits && matcher.is_none() {
            return arg_id;
        }

        let vlen = logits.len();
        if let Some(m) = matcher {
            if let Ok(mask) = m.compute_mask() {
                for (i, val) in logits.iter_mut().enumerate() {
                    if !mask.is_allowed(i as u32) {
                        *val = f32::NEG_INFINITY;
                    }
                }
            }
        }

        if let Some(bias) = req.logit_bias.as_ref() {
            for (&tid, &b) in bias {
                if tid >= 0 && (tid as usize) < vlen {
                    logits[tid as usize] += b;
                }
            }
        }

        if (req.repetition_penalty - 1.0).abs() > 1e-6 {
            let rp = req.repetition_penalty;
            for &tid in prompt_set {
                if tid >= 0 && (tid as usize) < vlen {
                    let v = &mut logits[tid as usize];
                    if *v > 0.0 { *v /= rp; } else { *v *= rp; }
                }
            }
            for &tid in gen_counts.keys() {
                if !prompt_set.contains(&tid) && tid >= 0 && (tid as usize) < vlen {
                    let v = &mut logits[tid as usize];
                    if *v > 0.0 { *v /= rp; } else { *v *= rp; }
                }
            }
        }

        let eff_pp = req.presence_penalty + extra_presence_penalty;
        if eff_pp != 0.0 || req.frequency_penalty != 0.0 {
            for (&tid, &cnt) in gen_counts {
                if tid >= 0 && (tid as usize) < vlen {
                    logits[tid as usize] -= eff_pp + req.frequency_penalty * (cnt as f32);
                }
            }
        }

        if req.temperature <= 0.0 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as i32;
        }

        let inv_t = 1.0 / req.temperature;
        let k = if req.top_k > 0 && req.top_k < vlen { req.top_k } else { 64.min(vlen) };
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
        let mut min_top = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            if top.len() < k {
                top.push((i, v));
                if top.len() == k {
                    top.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    min_top = top.last().unwrap().1;
                }
            } else if v > min_top {
                top[k - 1] = (i, v);
                top.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                min_top = top.last().unwrap().1;
            }
        }
        if top.is_empty() {
            return arg_id;
        }
        top.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let max_v = top[0].1;
        let mut probs: Vec<(usize, f32)> = top
            .into_iter()
            .map(|(i, v)| (i, ((v - max_v) * inv_t).exp()))
            .collect();
        let sum_p: f32 = probs.iter().map(|(_, p)| *p).sum();
        if sum_p <= 0.0 || !sum_p.is_finite() {
            return probs[0].0 as i32;
        }
        for (_, p) in &mut probs {
            *p /= sum_p;
        }
        if req.min_p > 0.0 {
            let thresh = probs[0].1 * req.min_p;
            probs.retain(|(_, p)| *p >= thresh);
        }
        if req.top_p < 1.0 && probs.len() > 1 {
            let mut cum = 0.0f32;
            let mut cut = probs.len();
            for (idx, (_, p)) in probs.iter().enumerate() {
                cum += *p;
                if cum >= req.top_p {
                    cut = idx + 1;
                    break;
                }
            }
            probs.truncate(cut.max(1));
        }
        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        let r: f32 = rng.gen::<f32>() * renorm;
        let mut acc = 0.0f32;
        for &(i, p) in &probs {
            acc += p;
            if r <= acc {
                return i as i32;
            }
        }
        probs.last().map(|&(i, _)| i as i32).unwrap_or(arg_id)
    }

    fn dist_from_topk64(
        ids64: &[i32],
        vals64: &[f32],
        req: &GenRequest,
        presence_penalty: f32,
        gen_counts: &HashMap<i32, usize>,
        extra_seen: &[i32],
    ) -> Vec<(i32, f32)> {
        let k = if req.top_k > 0 && req.top_k < 64 {
            req.top_k
        } else {
            64
        };
        let inv_t = 1.0 / req.temperature.max(1e-5);
        let lim = ids64.len().min(vals64.len()).min(64);
        let mut cands: Vec<(i32, f32)> = Vec::with_capacity(lim);
        for i in 0..lim {
            let id = ids64[i];
            let mut v = vals64[i];
            if id < 0 || !v.is_finite() {
                break;
            }
            if presence_penalty != 0.0
                && (gen_counts.contains_key(&id) || extra_seen.contains(&id))
            {
                v -= presence_penalty;
            }
            cands.push((id, v));
        }
        if cands.is_empty() {
            return Vec::new();
        }
        if presence_penalty != 0.0 {
            cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
        cands.truncate(k);
        let max_v = cands[0].1;
        let mut probs: Vec<(i32, f32)> = Vec::with_capacity(cands.len());
        let mut sum_p = 0.0f32;
        for &(id, v) in &cands {
            let p = ((v - max_v) * inv_t).exp();
            probs.push((id, p));
            sum_p += p;
        }
        if sum_p <= 0.0 || !sum_p.is_finite() {
            return vec![(cands[0].0, 1.0)];
        }
        for (_, p) in &mut probs {
            *p /= sum_p;
        }
        if req.min_p > 0.0 {
            let thresh = probs[0].1 * req.min_p;
            probs.retain(|(_, p)| *p >= thresh);
        }
        if req.top_p < 1.0 && probs.len() > 1 {
            let mut cum = 0.0f32;
            let mut cut = probs.len();
            for (idx, (_, p)) in probs.iter().enumerate() {
                cum += *p;
                if cum >= req.top_p {
                    cut = idx + 1;
                    break;
                }
            }
            probs.truncate(cut.max(1));
        }
        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        if renorm > 0.0 {
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }
        probs
    }

    fn sample_dist(probs: &[(i32, f32)], rng: &mut StdRng) -> i32 {
        if probs.is_empty() {
            return 0;
        }
        let r: f32 = rng.gen::<f32>();
        let mut acc = 0.0f32;
        for &(id, p) in probs {
            acc += p;
            if r <= acc {
                return id;
            }
        }
        probs.last().map(|&(id, _)| id).unwrap_or(0)
    }

    fn sample_residual(p: &[(i32, f32)], q: &[(i32, f32)], rng: &mut StdRng) -> i32 {
        if p.is_empty() {
            return 0;
        }
        let mut res: Vec<(i32, f32)> = Vec::with_capacity(p.len());
        let mut sum_r = 0.0f32;
        for &(id, pv) in p {
            let qv = q.iter().find(|&&(qid, _)| qid == id).map(|&(_, v)| v).unwrap_or(0.0);
            let diff = (pv - qv).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                sum_r += diff;
            }
        }
        if sum_r <= 1e-12 {
            return Self::sample_dist(p, rng);
        }
        let r: f32 = rng.gen::<f32>() * sum_r;
        let mut acc = 0.0f32;
        for &(id, rv) in &res {
            acc += rv;
            if r <= acc {
                return id;
            }
        }
        res.last().map(|&(id, _)| id).unwrap_or(p[0].0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thinking_loop_exact_cycle() {
        let mut toks = Vec::new();
        for i in 0..80 {
            toks.push(1000 + i);
        }
        assert_eq!(StrixJetEngine::detect_thinking_loop(&toks), None);
        // Append 3x exact 24-token cycle
        let pat: Vec<i32> = (10..34).collect();
        for _ in 0..3 {
            toks.extend_from_slice(&pat);
        }
        assert_eq!(
            StrixJetEngine::detect_thinking_loop(&toks),
            Some("thinking_loop_cycle")
        );
    }

    #[test]
    fn test_thinking_loop_paraphrase_oscillation() {
        // Simulate rotating among 4 short phrases ("OK. Let me do it." / "Alright. Making the calls." ...)
        let p1 = [1, 2, 3, 4, 5, 6, 7, 8];
        let p2 = [1, 2, 9, 10, 5, 6, 11, 12];
        let p3 = [13, 2, 3, 4, 14, 6, 7, 8];
        let p4 = [1, 2, 15, 16, 17, 6, 11, 12];
        let seq = [&p1[..], &p2[..], &p3[..], &p4[..]];
        let mut toks = Vec::new();
        // Non-periodic permutation order across 45 phrases (360 tokens)
        let order = [
            0, 1, 2, 3, 0, 2, 1, 3, 1, 0, 3, 2, 0, 1, 3, 2,
            2, 0, 1, 3, 0, 3, 1, 2, 1, 2, 0, 3, 3, 1, 0, 2,
            0, 2, 3, 1, 1, 3, 2, 0, 2, 1, 3, 0, 0,
        ];
        for &idx in &order {
            toks.extend_from_slice(seq[idx]);
        }
        assert_eq!(
            StrixJetEngine::detect_thinking_loop(&toks),
            Some("thinking_loop")
        );
    }

    #[test]
    fn test_thinking_loop_long_period_oscillation() {
        // Simulate a ~220-token rotating paragraph loop (exceeds W=320 prev=160, caught by W=640 prev=448!)
        let p1: Vec<i32> = (10..85).collect();
        let p2: Vec<i32> = (85..155).collect();
        let p3: Vec<i32> = (155..230).collect();
        let mut toks = Vec::new();
        for _ in 0..3 {
            toks.extend_from_slice(&p1);
            toks.extend_from_slice(&p2);
            toks.extend_from_slice(&p3);
        }
        // Perturb the last occurrence slightly so it's not an exact cycle, testing the n-gram detector!
        let n = toks.len();
        toks.splice(n - 75..n, p2.iter().copied().chain(p1.iter().copied().take(40)));
        assert_eq!(
            StrixJetEngine::detect_thinking_loop(&toks),
            Some("thinking_loop_long")
        );
    }

    #[test]
    fn test_thinking_loop_no_false_positive_on_boilerplate_code() {
        // Simulate 6 repetitive test cases that each share 40 tokens of boilerplate + 25 unique tokens
        let boiler: Vec<i32> = (100..140).collect();
        let mut toks = Vec::new();
        for case_id in 0..8 {
            toks.extend_from_slice(&boiler);
            for j in 0..25 {
                toks.push(2000 + case_id * 100 + j);
            }
        }
        assert_eq!(StrixJetEngine::detect_thinking_loop(&toks), None);
    }

    #[test]
    fn test_dist_from_topk64_speculative_presence_penalty() {
        let req = GenRequest {
            prompt_ids: vec![],
            max_tokens: 128,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 2,
            min_p: 0.0,
            seed: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            logit_bias: None,
            stop: vec![],
            response_format: None,
            thinking_budget: None,
            thinking_enabled: true,
            thinking_answer_room: None,
            is_user_anchor: false,
        };
        let ids = [10, 20, 30];
        let vals = [5.0f32, 4.6, 4.2];
        let mut gc = HashMap::new();
        gc.insert(10, 1); // already generated -> penalized by 1.0 -> 4.0
        let extra = [20]; // in-flight speculative draft -> penalized by 1.0 -> 3.6
        let probs = StrixJetEngine::dist_from_topk64(&ids, &vals, &req, 1.0, &gc, &extra);
        // After -1.0 penalty on 10 and 20: 30=4.2, 10=4.0, 20=3.6 -> top_k=2 picks [30, 10]!
        assert_eq!(probs.len(), 2);
        assert_eq!(probs[0].0, 30);
        assert_eq!(probs[1].0, 10);
        assert!(probs[0].1 > probs[1].1);
    }
}
