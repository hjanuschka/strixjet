use clap::{Parser, Subcommand};
use std::env;

#[derive(Parser, Debug)]
#[command(name = "strixjet-server", about = "StrixJet HIP/Rust LLM inference server for AMD Strix Halo")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Run the HTTP inference server
    Serve {
        /// Directory containing model weights and tokenizer
        #[arg(long)]
        models: Option<String>,
        /// Port to listen on
        #[arg(long)]
        port: Option<u16>,
        /// Explicit path to .gguf, .strix, or HuggingFace SafeTensors directory
        #[arg(long)]
        checkpoint: Option<String>,
        /// Explicit path to tokenizer directory or tokenizer.json
        #[arg(long)]
        tokenizer: Option<String>,
        /// Served model ID
        #[arg(long)]
        model_id: Option<String>,
    },
}

#[derive(Clone, Debug)]
pub struct Config {
    pub api_port: u16,
    pub api_key: Option<String>,
    pub cors_allow_origins: Option<String>,
    pub checkpoint: String,
    pub tokenizer: String,
    pub drafter_path: Option<String>,
    pub lib_path: Option<String>,
    pub model_id: String,
    pub ctx: usize,
    pub kv_pool_positions: usize,
    pub max_tokens_cap: usize,
    pub max_tokens_default: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub think_presence_penalty: f32,
    pub think_loop_guard: bool,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    pub max_thinking_tokens: Option<usize>,
    pub thinking_answer_room: Option<usize>,
    pub grammar_enabled: bool,
    pub mtp_enabled: bool,
    pub mtp_k: usize,
    pub mtp_min_k: usize,
    pub mtp_max_k: usize,
    pub mtp_min_margin: f32,
    pub mtp_v_draft: usize,
    pub pld_ngram: usize,
    pub pld_chain: usize,
    pub prompt_cache_enabled: bool,
    pub prompt_cache_mb: usize,
}

fn env_str(key: &str) -> Option<String> {
    env::var(key).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn env_usize(key: &str, default: usize) -> usize {
    env_str(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_f32(key: &str, default: f32) -> f32 {
    env_str(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_bool(key: &str, default: bool) -> bool {
    match env_str(key).map(|v| v.to_lowercase()).as_deref() {
        Some("1" | "true" | "yes" | "on") => true,
        Some("0" | "false" | "no" | "off") => false,
        _ => default,
    }
}

impl Config {
    pub fn load(cli: &Cli) -> anyhow::Result<Self> {
        let mut models_arg = None;
        let mut port_arg = None;
        let mut ckpt_arg = None;
        let mut tok_arg = None;
        let mut model_id_arg = None;

        if let Some(Commands::Serve {
            models,
            port,
            checkpoint,
            tokenizer,
            model_id,
        }) = &cli.command
        {
            models_arg = models.clone();
            port_arg = *port;
            ckpt_arg = checkpoint.clone();
            tok_arg = tokenizer.clone();
            model_id_arg = model_id.clone();
        }

        let api_port = port_arg.unwrap_or_else(|| env_usize("STRIXJET_API_PORT", 8731) as u16);

        let api_key = if let Some(k) = env_str("STRIXJET_API_KEY") {
            Some(k)
        } else if let Some(kf) = env_str("STRIXJET_API_KEY_FILE") {
            Some(std::fs::read_to_string(kf)?.trim().to_string())
        } else {
            None
        };

        let checkpoint = ckpt_arg
            .or_else(|| env_str("STRIXJET_CHECKPOINT"))
            .or_else(|| models_arg.clone())
            .unwrap_or_else(|| "/models".to_string());

        let tokenizer = tok_arg
            .or_else(|| env_str("STRIXJET_TOKENIZER"))
            .unwrap_or_default();

        let model_id = model_id_arg
            .or_else(|| env_str("STRIXJET_MODEL_ID"))
            .unwrap_or_else(|| "qwen4-35b-a3b".to_string());

        let ctx = env_usize("STRIXJET_CTX", 524288).max(1);
        let kv_pool_positions = env_usize("STRIXJET_KV_POOL_POSITIONS", ctx).max(ctx);
        let max_tokens_cap = env_usize("STRIXJET_MAX_TOKENS_CAP", 65536).max(1);
        let max_tokens_default = env_str("STRIXJET_MAX_TOKENS_DEFAULT")
            .or_else(|| env_str("STRIXJET_MAX_TOK"))
            .and_then(|v| v.parse::<usize>().ok());

        let enable_thinking = env_str("STRIXJET_ENABLE_THINKING").map(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let max_thinking_tokens = env_str("STRIXJET_MAX_THINKING_TOKENS").and_then(|v| v.parse().ok());
        let thinking_answer_room = env_str("STRIXJET_THINKING_ANSWER_ROOM").and_then(|v| v.parse().ok());

        let mtp_enabled = env_bool("STRIXJET_MTP", true);
        let mtp_k = env_usize("STRIXJET_MTP_K", 3).clamp(1, 8);
        let mtp_min_k = env_usize("STRIXJET_MTP_MIN_K", 1).clamp(1, mtp_k);
        let mtp_max_k = env_usize("STRIXJET_MTP_MAX_K", 8).clamp(mtp_k, 8);
        let mtp_min_margin = env_f32("STRIXJET_MTP_MIN_MARGIN", 1.6);
        let mtp_v_draft = env_usize("STRIXJET_MTP_VDRAFT", 65536);

        let (pld_ngram, pld_chain) = match env_str("STRIXJET_PLD").as_deref() {
            Some("0" | "false" | "off" | "no") => (0, 0),
            Some(s) => {
                let parts: Vec<&str> = s.split(',').collect();
                let ng = parts.first().and_then(|p| p.parse().ok()).unwrap_or(5).max(2);
                let ch = parts.get(1).and_then(|p| p.parse().ok()).unwrap_or(6).clamp(1, 8);
                (ng, ch)
            }
            None => (5, 6),
        };

        Ok(Self {
            api_port,
            api_key,
            cors_allow_origins: env_str("STRIXJET_CORS_ALLOW_ORIGINS"),
            checkpoint,
            tokenizer,
            drafter_path: env_str("STRIXJET_DRAFTER_PATH"),
            lib_path: env_str("STRIXJET_LIB_PATH"),
            model_id,
            ctx,
            kv_pool_positions,
            max_tokens_cap,
            max_tokens_default,
            temperature: env_f32("STRIXJET_TEMPERATURE", 1.0),
            top_p: env_f32("STRIXJET_TOP_P", 0.95),
            top_k: env_usize("STRIXJET_TOP_K", 20),
            min_p: env_f32("STRIXJET_MIN_P", 0.0),
            presence_penalty: env_f32("STRIXJET_PRESENCE_PENALTY", 0.0),
            think_presence_penalty: env_f32("STRIXJET_THINK_PRESENCE_PENALTY", 0.0),
            think_loop_guard: env_bool("STRIXJET_THINK_LOOP_GUARD", true),
            frequency_penalty: env_f32("STRIXJET_FREQUENCY_PENALTY", 0.0),
            repetition_penalty: env_f32("STRIXJET_REPETITION_PENALTY", 1.0),
            reasoning_effort: env_str("STRIXJET_REASONING_EFFORT"),
            enable_thinking,
            max_thinking_tokens,
            thinking_answer_room,
            grammar_enabled: env_bool("STRIXJET_GRAMMAR", true),
            mtp_enabled,
            mtp_k,
            mtp_min_k,
            mtp_max_k,
            mtp_min_margin,
            mtp_v_draft,
            pld_ngram,
            pld_chain,
            prompt_cache_enabled: env_bool("STRIXJET_PROMPT_CACHE", true),
            prompt_cache_mb: env_usize("STRIXJET_PROMPT_CACHE_MB", 12288).max(128),
        })
    }
}
