mod chat;
mod config;
mod engine;
mod ffi;

use crate::chat::{parse_tool_calls, render_chat_for_arch};
use crate::config::{Cli, Config};
use crate::engine::{StrixJetEngine, GenEvent, GenRequest};
use axum::extract::{Path as AxumPath, Request, State};
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use clap::Parser;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tower_http::cors::{Any, CorsLayer};
use uuid::Uuid;

struct AppState {
    eng: Arc<StrixJetEngine>,
    cfg: Config,
    started_at: u64,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn short_id(prefix: &str) -> String {
    let u = Uuid::new_v4().simple().to_string();
    format!("{}-{}", prefix, &u[..24])
}

fn oai_error(status: StatusCode, msg: impl Into<String>, ty: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": msg.into(),
                "type": ty,
                "param": Value::Null,
                "code": Value::Null,
            }
        })),
    )
        .into_response()
}

async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(expected) = state.cfg.api_key.as_deref() {
        let path = req.uri().path();
        if path != "/health" && path != "/metrics" {
            let auth = req
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let x_api_key = req
                .headers()
                .get("x-api-key")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let bearer = auth.strip_prefix("Bearer ").unwrap_or("");
            if bearer != expected && x_api_key != expected {
                return oai_error(StatusCode::UNAUTHORIZED, "invalid API key", "authentication_error");
            }
        }
    }
    next.run(req).await
}

async fn get_health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "engine": "strixjet",
        "arch": state.eng.arch,
        "runtime": "rust+hip",
        "model": state.cfg.model_id,
        "context_length": state.cfg.ctx,
        "kv_pool_positions": state.cfg.kv_pool_positions,
        "vocab_size": state.eng.vocab_size,
        "mtp": state.eng.has_mtp && state.cfg.mtp_enabled,
        "mtp_v_draft": state.cfg.mtp_v_draft,
        "pld": format!("{},{}", state.cfg.pld_ngram, state.cfg.pld_chain),
        "max_tokens_default": state.cfg.max_tokens_default,
        "think_presence_penalty": state.cfg.think_presence_penalty,
        "reasoning_effort_default": state.cfg.reasoning_effort,
        "cache": state.eng.cache_report(),
        "uptime_s": unix_now().saturating_sub(state.started_at),
    }))
}

async fn get_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.cfg.model_id,
            "object": "model",
            "created": state.started_at,
            "owned_by": "strixjet",
            "context_length": state.cfg.ctx,
            "max_model_len": state.cfg.ctx,
            "capabilities": {
                "chat": true,
                "reasoning": true,
                "tools": true,
                "structured_outputs": true,
            }
        }]
    }))
}

async fn get_props(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "default_generation_settings": {
            "n_ctx": state.cfg.ctx,
            "model": state.cfg.model_id,
            "params": {
                "temperature": state.cfg.temperature,
                "top_p": state.cfg.top_p,
                "top_k": state.cfg.top_k,
            }
        },
        "total_slots": 1,
        "model_path": state.eng.ckpt_path,
        "modalities": { "vision": false, "audio": false },
    }))
}

async fn get_slots(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!([{
        "id": 0,
        "n_ctx": state.cfg.ctx,
        "is_processing": false,
        "model": state.cfg.model_id,
    }]))
}

async fn get_cache(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.eng.cache_report())
}

async fn get_metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        state.eng.metrics_prometheus(),
    )
}

async fn get_handles() -> Json<Value> {
    Json(json!({ "handles": [] }))
}

async fn delete_handle(AxumPath(name): AxumPath<String>) -> Json<Value> {
    Json(json!({ "deleted": name, "ok": true }))
}

async fn post_tokenize(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let content = body
        .get("content")
        .or_else(|| body.get("text"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let add_special = body.get("add_special").and_then(|v| v.as_bool()).unwrap_or(false);
    let tokens = state.eng.tokenize(content, add_special);
    Json(json!({ "tokens": tokens, "count": tokens.len() })).into_response()
}

async fn post_detokenize(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let tokens: Vec<i32> = body
        .get("tokens")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect())
        .unwrap_or_default();
    let content = state.eng.detokenize(&tokens);
    Json(json!({ "content": content })).into_response()
}

fn parse_thinking_settings(body: &Value, cfg: &Config) -> (bool, Option<String>, Option<usize>, Option<usize>) {
    let ctk = body.get("chat_template_kwargs").and_then(|v| v.as_object());
    let reasoning_obj = body.get("reasoning").and_then(|v| v.as_object());
    let raw_effort = body
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| ctk.and_then(|m| m.get("reasoning_effort")).and_then(|v| v.as_str()))
        .or_else(|| reasoning_obj.and_then(|m| m.get("effort")).and_then(|v| v.as_str()))
        .map(|s| s.to_string())
        .or_else(|| cfg.reasoning_effort.clone());

    let explicit_enable = body
        .get("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| ctk.and_then(|m| m.get("enable_thinking")).and_then(|v| v.as_bool()))
        .or_else(|| {
            body.get("thinking")
                .and_then(|v| v.get("type"))
                .and_then(|v| v.as_str())
                .map(|t| t == "enabled")
        });

    let enabled = if let Some(e) = explicit_enable {
        e
    } else if matches!(raw_effort.as_deref(), Some("none" | "off")) {
        false
    } else {
        cfg.enable_thinking.unwrap_or(true)
    };

    let mut budget: Option<usize> = None;
    for alias in [
        "max_thinking_tokens",
        "thinking_budget_tokens",
        "thinking_budget",
        "thinking_token_budget",
    ] {
        if let Some(b) = body.get(alias).and_then(|v| v.as_u64()) {
            budget = Some(b as usize);
            break;
        }
    }
    if budget.is_none() {
        budget = reasoning_obj
            .and_then(|m| m.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .map(|b| b as usize)
            .or_else(|| {
                body.get("thinking")
                    .and_then(|v| v.get("budget_tokens"))
                    .and_then(|v| v.as_u64())
                    .map(|b| b as usize)
            })
            .or(cfg.max_thinking_tokens);
    }

    let answer_room = body
        .get("thinking_answer_room")
        .and_then(|v| v.as_u64())
        .map(|r| r as usize)
        .or(cfg.thinking_answer_room);

    (enabled, raw_effort, budget, answer_room)
}

fn make_gen_request(
    ids: Vec<i32>,
    body: &Value,
    cfg: &Config,
    thinking_enabled: bool,
    thinking_budget: Option<usize>,
    thinking_answer_room: Option<usize>,
    is_user_anchor: bool,
) -> Result<GenRequest, Response> {
    let raw_max = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .or_else(|| body.get("max_output_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let max_tokens = match raw_max {
        Some(m) => {
            if m > cfg.max_tokens_cap {
                return Err(oai_error(
                    StatusCode::BAD_REQUEST,
                    format!("max_tokens {} exceeds cap {}", m, cfg.max_tokens_cap),
                    "invalid_request_error",
                ));
            }
            m.max(1)
        }
        None => cfg.max_tokens_default.unwrap_or(cfg.max_tokens_cap).min(cfg.max_tokens_cap),
    };

    let temp = body
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(cfg.temperature);

    let (top_p, top_k, min_p) = if temp > 0.0 {
        (
            body.get("top_p").and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(cfg.top_p),
            body.get("top_k").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(cfg.top_k),
            body.get("min_p").and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(cfg.min_p),
        )
    } else {
        (1.0, 0, 0.0)
    };

    let stop = match body.get("stop").or_else(|| body.get("stop_sequences")) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    };

    let logit_bias = body.get("logit_bias").and_then(|v| v.as_object()).map(|m| {
        let mut out = HashMap::new();
        for (k, v) in m {
            if let (Ok(id), Some(b)) = (k.parse::<i32>(), v.as_f64()) {
                out.insert(id, b as f32);
            }
        }
        out
    });

    Ok(GenRequest {
        prompt_ids: ids,
        max_tokens,
        temperature: temp,
        top_p,
        top_k,
        min_p,
        seed: body.get("seed").and_then(|v| v.as_u64()),
        presence_penalty: body
            .get("presence_penalty")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(cfg.presence_penalty),
        frequency_penalty: body
            .get("frequency_penalty")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(cfg.frequency_penalty),
        repetition_penalty: body
            .get("repetition_penalty")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(cfg.repetition_penalty),
        logit_bias,
        stop,
        response_format: body.get("response_format").cloned(),
        thinking_budget,
        thinking_enabled,
        thinking_answer_room,
        is_user_anchor,
    })
}

async fn post_chat_completions(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let messages = match body.get("messages").and_then(|v| v.as_array()) {
        Some(m) if !m.is_empty() => m,
        _ => return oai_error(StatusCode::BAD_REQUEST, "messages must be a non-empty array", "invalid_request_error"),
    };

    let (enabled, raw_effort, budget, answer_room) = parse_thinking_settings(&body, &state.cfg);
    let tools = body.get("tools").and_then(|v| v.as_array()).map(|v| v.as_slice());
    let preserve_thinking = body
        .get("chat_template_kwargs")
        .and_then(|v| v.get("preserve_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let has_seed_bos = state.eng.tok.token_to_id("<[begin\u{2581}of\u{2581}sentence]>").is_some();
    let prompt_str = render_chat_for_arch(&state.eng.arch, has_seed_bos, messages, tools, enabled, raw_effort.as_deref(), preserve_thinking);
    let ids = state.eng.tokenize(&prompt_str, false);
    if ids.len() >= state.cfg.ctx {
        return oai_error(
            StatusCode::BAD_REQUEST,
            format!("prompt length {} exceeds context {}", ids.len(), state.cfg.ctx),
            "invalid_request_error",
        );
    }

    let is_user_anchor = messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|v| v.as_str())
        == Some("user");
    let gen_req = match make_gen_request(ids, &body, &state.cfg, enabled, budget, answer_room, is_user_anchor) {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicI32::new(0));
    let cancel_gen = cancel.clone();
    let eng = state.eng.clone();
    tokio::task::spawn_blocking(move || {
        eng.generate_cancellable(&gen_req, &tx, Some(&cancel_gen));
    });

    if stream {
        let rid = short_id("chatcmpl");
        let created = unix_now();
        let model = state.cfg.model_id.clone();
        let tools_owned: Option<Vec<Value>> = tools.map(|t| t.to_vec());
        let has_tools = tools_owned.as_ref().map(|t| !t.is_empty()).unwrap_or(false);

        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let init = json!({
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null}],
            });
            if sse_tx.send(Ok(Event::default().data(init.to_string()))).is_err() {
                cancel.store(1, Ordering::Relaxed);
                return;
            }

            let mut content_buf = String::new();
            let mut in_tool_call = false;
            const TC_OPEN: &str = "<tool_call>";

            loop {
                let maybe_ev = tokio::select! {
                    _ = sse_tx.closed() => {
                        cancel.store(1, Ordering::Relaxed);
                        break;
                    }
                    ev = rx.recv() => ev,
                };
                let Some(ev) = maybe_ev else { break };
                match ev {
                    GenEvent::Token { text, thinking, .. } => {
                        if thinking {
                            let chunk = json!({
                                "id": rid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": Value::Null}],
                            });
                            if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                cancel.store(1, Ordering::Relaxed);
                                break;
                            }
                        } else if !has_tools {
                            let chunk = json!({
                                "id": rid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": Value::Null}],
                            });
                            if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                cancel.store(1, Ordering::Relaxed);
                                break;
                            }
                        } else {
                            content_buf.push_str(&text);
                            if !in_tool_call {
                                if let Some(idx) = content_buf.find(TC_OPEN) {
                                    let prefix = content_buf[..idx].to_string();
                                    content_buf = content_buf[idx..].to_string();
                                    in_tool_call = true;
                                    if !prefix.is_empty() {
                                        let chunk = json!({
                                            "id": rid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model,
                                            "choices": [{"index": 0, "delta": {"content": prefix}, "finish_reason": Value::Null}],
                                        });
                                        if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                            cancel.store(1, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                } else {
                                    // Hold back only a trailing partial prefix of "<tool_call>"
                                    let mut hold = 0usize;
                                    let max_h = (TC_OPEN.len() - 1).min(content_buf.len());
                                    for h in (1..=max_h).rev() {
                                        let start = content_buf.len() - h;
                                        if content_buf.is_char_boundary(start) && TC_OPEN.starts_with(&content_buf[start..]) {
                                            hold = h;
                                            break;
                                        }
                                    }
                                    let flush_end = content_buf.len() - hold;
                                    if flush_end > 0 {
                                        let emit = content_buf[..flush_end].to_string();
                                        content_buf.drain(..flush_end);
                                        let chunk = json!({
                                            "id": rid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model,
                                            "choices": [{"index": 0, "delta": {"content": emit}, "finish_reason": Value::Null}],
                                        });
                                        if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                                            cancel.store(1, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    GenEvent::Done {
                        mut finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        reasoning_details,
                        timings,
                    } => {
                        if has_tools && !content_buf.is_empty() {
                            let (rem_content, tool_calls) = parse_tool_calls(&content_buf, tools_owned.as_deref());
                            if let Some(rem) = rem_content {
                                if !rem.is_empty() {
                                    let chunk = json!({
                                        "id": rid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model,
                                        "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": Value::Null}],
                                    });
                                    let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                                }
                            }
                            if !tool_calls.is_empty() {
                                for (i, tc) in tool_calls.iter().enumerate() {
                                    // Standard OpenAI 2-chunk SSE tool_calls sequence (header then arguments)
                                    let head_chunk = json!({
                                        "id": rid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model,
                                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                                            "index": i,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": {
                                                "name": tc["function"]["name"],
                                                "arguments": "",
                                            }
                                        }]}, "finish_reason": Value::Null}],
                                    });
                                    let _ = sse_tx.send(Ok(Event::default().data(head_chunk.to_string())));
                                    let args_chunk = json!({
                                        "id": rid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model,
                                        "choices": [{"index": 0, "delta": {"tool_calls": [{
                                            "index": i,
                                            "function": {
                                                "arguments": tc["function"]["arguments"],
                                            }
                                        }]}, "finish_reason": Value::Null}],
                                    });
                                    let _ = sse_tx.send(Ok(Event::default().data(args_chunk.to_string())));
                                }
                                if finish_reason == "stop" {
                                    finish_reason = "tool_calls".to_string();
                                }
                            }
                        }
                        let mut end = json!({
                            "id": rid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "timings": timings,
                        });
                        if include_usage {
                            let mut usage = json!({
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "completion_tokens_details": reasoning_details,
                            });
                            if cached_tokens > 0 {
                                usage["prompt_tokens_details"] = json!({"cached_tokens": cached_tokens});
                            }
                            end["usage"] = usage;
                        }
                        let _ = sse_tx.send(Ok(Event::default().data(end.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            }
        });

        let stream = UnboundedReceiverStream::new(sse_rx);
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(10)).text("keepalive"))
            .into_response();
    }

    let mut content_text = String::new();
    let mut reasoning_text = String::new();
    let mut done_event = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { text, thinking, .. } => {
                if thinking {
                    reasoning_text.push_str(&text);
                } else {
                    content_text.push_str(&text);
                }
            }
            d @ GenEvent::Done { .. } => {
                done_event = Some(d);
                break;
            }
        }
    }

    let GenEvent::Done {
        mut finish_reason,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        reasoning_details,
        timings,
    } = done_event.unwrap_or(GenEvent::Done {
        finish_reason: "stop".to_string(),
        prompt_tokens: 0,
        completion_tokens: 0,
        cached_tokens: 0,
        reasoning_details: json!({"reasoning_tokens": 0}),
        timings: json!({}),
    }) else {
        unreachable!()
    };

    let (parsed_content, tool_calls) = parse_tool_calls(&content_text, tools);
    let mut msg = json!({
        "role": "assistant",
        "content": parsed_content,
    });
    if !reasoning_text.is_empty() {
        msg["reasoning_content"] = json!(reasoning_text);
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = json!(tool_calls);
        if finish_reason == "stop" {
            finish_reason = "tool_calls".to_string();
        }
    }

    let mut usage = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "completion_tokens_details": reasoning_details,
    });
    if cached_tokens > 0 {
        usage["prompt_tokens_details"] = json!({"cached_tokens": cached_tokens});
    }

    Json(json!({
        "id": short_id("chatcmpl"),
        "object": "chat.completion",
        "created": unix_now(),
        "model": state.cfg.model_id,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason,
        }],
        "usage": usage,
        "timings": timings,
    }))
    .into_response()
}

async fn post_completions(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let prompt_str = match body.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .first()
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        _ => return oai_error(StatusCode::BAD_REQUEST, "prompt is required", "invalid_request_error"),
    };
    let ids = state.eng.tokenize(&prompt_str, false);
    let gen_req = match make_gen_request(ids, &body, &state.cfg, false, None, None, false) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let (tx, mut rx) = mpsc::unbounded_channel();
    let eng = state.eng.clone();
    tokio::task::spawn_blocking(move || {
        eng.generate(&gen_req, &tx);
    });

    if stream {
        let rid = short_id("cmpl");
        let created = unix_now();
        let model = state.cfg.model_id.clone();
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    GenEvent::Token { text, .. } => {
                        let chunk = json!({
                            "id": rid,
                            "object": "text_completion",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "text": text, "finish_reason": Value::Null}],
                        });
                        if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                            break;
                        }
                    }
                    GenEvent::Done { finish_reason, timings, .. } => {
                        let end = json!({
                            "id": rid,
                            "object": "text_completion",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                            "timings": timings,
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(end.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            }
        });
        return Sse::new(UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let mut text = String::new();
    let mut done = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { text: t, .. } => text.push_str(&t),
            d @ GenEvent::Done { .. } => {
                done = Some(d);
                break;
            }
        }
    }
    let GenEvent::Done {
        finish_reason,
        prompt_tokens,
        completion_tokens,
        timings,
        ..
    } = done.unwrap() else {
        unreachable!()
    };

    Json(json!({
        "id": short_id("cmpl"),
        "object": "text_completion",
        "created": unix_now(),
        "model": state.cfg.model_id,
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "timings": timings,
    }))
    .into_response()
}

fn anthropic_to_oai_messages(body: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    if let Some(sys) = body.get("system") {
        let s = match sys {
            Value::String(s) => s.clone(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !s.is_empty() {
            out.push(json!({"role": "system", "content": s}));
        }
    }
    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for m in msgs {
            out.push(m.clone());
        }
    }
    out
}

async fn post_messages(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let msgs = anthropic_to_oai_messages(&body);
    let (enabled, raw_effort, budget, answer_room) = parse_thinking_settings(&body, &state.cfg);
    let tools = body.get("tools").and_then(|v| v.as_array()).map(|v| v.as_slice());
    let has_seed_bos = state.eng.tok.token_to_id("<[begin\u{2581}of\u{2581}sentence]>").is_some();
    let prompt_str = render_chat_for_arch(&state.eng.arch, has_seed_bos, &msgs, tools, enabled, raw_effort.as_deref(), true);
    let ids = state.eng.tokenize(&prompt_str, false);
    let is_user_anchor = msgs
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|v| v.as_str())
        == Some("user");
    let gen_req = match make_gen_request(ids, &body, &state.cfg, enabled, budget, answer_room, is_user_anchor) {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    let eng = state.eng.clone();
    tokio::task::spawn_blocking(move || {
        eng.generate(&gen_req, &tx);
    });

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut done = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { text, thinking, .. } => {
                if thinking { reasoning.push_str(&text); } else { content.push_str(&text); }
            }
            d @ GenEvent::Done { .. } => { done = Some(d); break; }
        }
    }
    let GenEvent::Done { finish_reason, prompt_tokens, completion_tokens, .. } = done.unwrap() else { unreachable!() };
    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({"type": "thinking", "thinking": reasoning}));
    }
    blocks.push(json!({"type": "text", "text": content}));

    Json(json!({
        "id": short_id("msg"),
        "type": "message",
        "role": "assistant",
        "model": state.cfg.model_id,
        "content": blocks,
        "stop_reason": if finish_reason == "stop" { "end_turn" } else { "max_tokens" },
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
        }
    }))
    .into_response()
}

async fn post_messages_count_tokens(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let msgs = anthropic_to_oai_messages(&body);
    let tools = body.get("tools").and_then(|v| v.as_array()).map(|v| v.as_slice());
    let has_seed_bos = state.eng.tok.token_to_id("<[begin\u{2581}of\u{2581}sentence]>").is_some();
    let prompt_str = render_chat_for_arch(&state.eng.arch, has_seed_bos, &msgs, tools, true, None, true);
    let ids = state.eng.tokenize(&prompt_str, false);
    Json(json!({ "input_tokens": ids.len() }))
}

async fn post_responses(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let mut msgs = Vec::new();
    if let Some(inst) = body.get("instructions").and_then(|v| v.as_str()) {
        msgs.push(json!({"role": "system", "content": inst}));
    }
    match body.get("input") {
        Some(Value::String(s)) => msgs.push(json!({"role": "user", "content": s})),
        Some(Value::Array(arr)) => msgs.extend(arr.iter().cloned()),
        _ => {}
    }
    let (enabled, raw_effort, budget, answer_room) = parse_thinking_settings(&body, &state.cfg);
    let tools = body.get("tools").and_then(|v| v.as_array()).map(|v| v.as_slice());
    let has_seed_bos = state.eng.tok.token_to_id("<[begin\u{2581}of\u{2581}sentence]>").is_some();
    let prompt_str = render_chat_for_arch(&state.eng.arch, has_seed_bos, &msgs, tools, enabled, raw_effort.as_deref(), true);
    let ids = state.eng.tokenize(&prompt_str, false);
    let is_user_anchor = msgs
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|v| v.as_str())
        == Some("user");
    let gen_req = match make_gen_request(ids, &body, &state.cfg, enabled, budget, answer_room, is_user_anchor) {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    let eng = state.eng.clone();
    tokio::task::spawn_blocking(move || {
        eng.generate(&gen_req, &tx);
    });

    let mut content = String::new();
    let mut done = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { text, thinking, .. } => {
                if !thinking { content.push_str(&text); }
            }
            d @ GenEvent::Done { .. } => { done = Some(d); break; }
        }
    }
    let GenEvent::Done { prompt_tokens, completion_tokens, timings, .. } = done.unwrap() else { unreachable!() };

    Json(json!({
        "id": short_id("resp"),
        "object": "response",
        "created_at": unix_now(),
        "status": "completed",
        "model": state.cfg.model_id,
        "output": [{
            "id": short_id("msg"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content, "annotations": []}],
        }],
        "output_text": content,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "timings": timings,
    }))
    .into_response()
}

async fn fallback_404(req: Request) -> Response {
    oai_error(
        StatusCode::NOT_FOUND,
        format!("no such route: {}", req.uri().path()),
        "not_found_error",
    )
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let cfg = Config::load(&cli)?;
    let port = cfg.api_port;
    let cors_origins = cfg.cors_allow_origins.clone();

    let eng = Arc::new(StrixJetEngine::new(cfg.clone())?);
    let state = Arc::new(AppState {
        eng,
        cfg,
        started_at: unix_now(),
    });

    let mut app = Router::new()
        .route("/health", get(get_health))
        .route("/v1/models", get(get_models))
        .route("/props", get(get_props))
        .route("/slots", get(get_slots))
        .route("/cache", get(get_cache))
        .route("/metrics", get(get_metrics))
        .route("/strixjet/handles", get(get_handles))
        .route("/strixjet/handles/{name}", delete(delete_handle))
        .route("/v1/chat/completions", post(post_chat_completions))
        .route("/v1/completions", post(post_completions))
        .route("/v1/messages", post(post_messages))
        .route("/v1/messages/count_tokens", post(post_messages_count_tokens))
        .route("/v1/responses", post(post_responses))
        .route("/tokenize", post(post_tokenize))
        .route("/detokenize", post(post_detokenize))
        .fallback(fallback_404)
        .layer(middleware::from_fn_with_state(state.clone(), auth_middleware))
        .with_state(state);

    if let Some(origins) = cors_origins {
        let cors = if origins == "*" {
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
                .allow_headers(Any)
        } else {
            let vals: Vec<HeaderValue> = origins
                .split(',')
                .filter_map(|s| HeaderValue::from_str(s.trim()).ok())
                .collect();
            CorsLayer::new()
                .allow_origin(vals)
                .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
                .allow_headers(Any)
        };
        app = app.layer(cors);
    }

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    eprintln!("[strixjet] listening on http://{}", addr);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
