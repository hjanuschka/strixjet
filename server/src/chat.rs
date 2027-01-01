use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::OnceLock;
use uuid::Uuid;

fn render_content(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                match item {
                    Value::String(s) => out.push_str(s),
                    Value::Object(map) => match map.get("type").and_then(|v| v.as_str()) {
                        Some("text") => {
                            if let Some(t) = map.get("text").and_then(|v| v.as_str()) {
                                out.push_str(t);
                            }
                        }
                        Some("image" | "image_url") => {
                            out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                        }
                        Some("video" | "video_url") => {
                            out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                        }
                        Some("audio" | "audio_url") => {
                            out.push_str("<|audio_start|><|audio_pad|><|audio_end|>");
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            out
        }
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn render_reasoning(reasoning: Option<&Value>) -> String {
    match reasoning {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                match item {
                    Value::String(s) => out.push_str(s),
                    Value::Object(map) => {
                        let ty = map.get("type").and_then(|v| v.as_str());
                        if ty.is_none() || ty == Some("text") {
                            if let Some(t) = map.get("text").and_then(|v| v.as_str()) {
                                out.push_str(t);
                            }
                        } else {
                            out.push_str(&serde_json::to_string(item).unwrap_or_default());
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn render_tools(tools: &[Value]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        if let Some(obj) = tool.as_object() {
            if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function") {
                out.push_str(&serde_json::to_string(tool).unwrap_or_default());
            } else if let Some(fn_obj) = obj.get("function") {
                out.push_str(&serde_json::to_string(&json!({"type": "function", "function": fn_obj})).unwrap_or_default());
            } else {
                out.push_str(&serde_json::to_string(&json!({"type": "function", "function": tool})).unwrap_or_default());
            }
            out.push('\n');
        }
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    out
}

fn render_tool_calls(tool_calls: &[Value]) -> String {
    let mut out = String::new();
    for tc in tool_calls {
        let (name, args_val) = if let Some(fn_obj) = tc.get("function").and_then(|v| v.as_object()) {
            (
                fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                fn_obj.get("arguments"),
            )
        } else {
            (
                tc.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                tc.get("arguments"),
            )
        };
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        let parsed_args: Option<Value> = match args_val {
            Some(Value::Object(m)) => Some(Value::Object(m.clone())),
            Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str(s).ok(),
            _ => None,
        };
        if let Some(Value::Object(map)) = parsed_args {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    Value::String(s) => out.push_str(&s),
                    other => out.push_str(&serde_json::to_string(&other).unwrap_or_default()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

pub fn map_reasoning_effort(raw: Option<&str>, enabled: bool) -> &'static str {
    if !enabled {
        return "off";
    }
    match raw.unwrap_or("high") {
        "minimal" | "low" => "low",
        "xhigh" | "max" => "xhigh",
        "none" | "off" => "off",
        _ => "high",
    }
}

/// Architecture-aware chat prompt renderer (Qwen ChatML, Muse-Glimmer, Llama / Seed-Coder)
pub fn render_chat_for_arch(
    arch: &str,
    has_seed_bos: bool,
    messages: &[Value],
    tools: Option<&[Value]>,
    enabled: bool,
    raw_effort: Option<&str>,
    preserve_thinking: bool,
) -> String {
    if arch == "muse-glimmer" {
        let mut out = String::from("<|begin_of_text|>");
        for msg in messages {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = render_content(msg.get("content"));
            out.push_str("<|header_start|>");
            out.push_str(role);
            out.push_str("<|header_end|>\n\n");
            out.push_str(&content);
            out.push_str("<|eot|>");
        }
        out.push_str("<|header_start|>assistant<|header_end|>\n\n");
        return out;
    }
    if arch == "llama" && has_seed_bos {
        let mut out = String::new();
        for msg in messages {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = render_content(msg.get("content"));
            out.push_str("<[begin\u{2581}of\u{2581}sentence]>");
            out.push_str(role);
            out.push('\n');
            out.push_str(&content);
            out.push_str("<[end\u{2581}of\u{2581}sentence]>\n");
        }
        out.push_str("<[begin\u{2581}of\u{2581}sentence]>assistant\n");
        return out;
    }
    render_qwen4_chat(messages, tools, enabled, raw_effort, preserve_thinking)
}

/// Exact native Rust implementation of Qwen ChatML template.
pub fn render_qwen4_chat(
    messages: &[Value],
    tools: Option<&[Value]>,
    enabled: bool,
    raw_effort: Option<&str>,
    preserve_thinking: bool,
) -> String {
    let effort = map_reasoning_effort(raw_effort, enabled);
    let mut out = String::with_capacity(512);
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if let Some(ts) = tools {
        if !ts.is_empty() {
            out.push_str("\n\n");
            out.push_str(&render_tools(ts));
        }
    }
    out.push_str("<|im_end|>\n");

    // Reorder text-only tool-result runs when all tool_call_ids resolve cleanly
    let mut ordered: Vec<&Value> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, &Value)> = Vec::new();
    let mut unresolved = false;

    fn flush_pending<'a>(
        ordered: &mut Vec<&'a Value>,
        pending: &mut Vec<(Option<usize>, &'a Value)>,
        unresolved: &mut bool,
    ) {
        if !*unresolved {
            pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
        }
        for (_, m) in pending.drain(..) {
            ordered.push(m);
        }
        *unresolved = false;
    }

    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role != "tool" {
            flush_pending(&mut ordered, &mut pending, &mut unresolved);
            if role == "assistant" {
                call_ids.clear();
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                            call_ids.push(id.to_string());
                        }
                    }
                }
            }
            ordered.push(m);
        } else {
            let cid = m.get("tool_call_id").and_then(|v| v.as_str());
            let pos = cid.and_then(|c| call_ids.iter().position(|id| id == c));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, m));
        }
    }
    flush_pending(&mut ordered, &mut pending, &mut unresolved);

    let last_user = if !preserve_thinking {
        ordered
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.get("role").and_then(|v| v.as_str()) == Some("user"))
            .map(|(i, _)| i)
            .unwrap_or(0)
    } else {
        0
    };

    for (idx, msg) in ordered.iter().enumerate() {
        let raw_role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" { "system" } else { raw_role };
        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&render_content(msg.get("content")));
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if !preserve_thinking && idx < last_user {
                    String::new()
                } else if msg.get("reasoning_content").is_some() {
                    render_reasoning(msg.get("reasoning_content")).trim().to_string()
                } else if msg.get("reasoning").is_some() {
                    render_reasoning(msg.get("reasoning")).trim().to_string()
                } else {
                    String::new()
                };
                let content = render_content(msg.get("content")).trim().to_string();
                out.push_str("<|im_start|>assistant\n<think>");
                if effort == "off" && reasoning.is_empty() {
                    out.push_str("</think>");
                } else {
                    out.push_str(&reasoning);
                    out.push_str("</think>");
                }
                out.push_str(&content);
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    if !tcs.is_empty() {
                        out.push_str(&render_tool_calls(tcs));
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&render_content(msg.get("content")));
                out.push_str("\n<|im_end|>\n");
            }
            _ => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&render_content(msg.get("content")));
                out.push_str("<|im_end|>\n");
            }
        }
    }

    out.push_str("<|im_start|>assistant\n<think>");
    if effort == "off" {
        out.push_str("</think>");
    }
    out
}

fn coerce_param(val: &str, schema: Option<&Value>) -> Value {
    let ty = schema.and_then(|s| s.get("type")).and_then(|t| match t {
        Value::String(s) => Some(s.as_str()),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .find(|&s| s != "null"),
        _ => None,
    });
    let s = val.trim();
    match ty {
        Some("integer") => s.parse::<i64>().map(Value::from).unwrap_or_else(|_| Value::String(val.to_string())),
        Some("number") => s.parse::<f64>().ok().and_then(serde_json::Number::from_f64).map(Value::Number).unwrap_or_else(|| Value::String(val.to_string())),
        Some("boolean") => match s.to_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(val.to_string()),
        },
        Some("array" | "object") => serde_json::from_str(s).unwrap_or_else(|_| Value::String(val.to_string())),
        _ => Value::String(val.to_string()),
    }
}

pub fn parse_tool_calls(text: &str, tools: Option<&[Value]>) -> (Option<String>, Vec<Value>) {
    if !text.contains("<tool_call>") {
        return (Some(text.to_string()), Vec::new());
    }
    static TC_RE: OnceLock<Regex> = OnceLock::new();
    static FN_RE: OnceLock<Regex> = OnceLock::new();
    static FN_OPEN_RE: OnceLock<Regex> = OnceLock::new();
    static PM_RE: OnceLock<Regex> = OnceLock::new();
    let tc_re = TC_RE.get_or_init(|| Regex::new(r"(?s)<tool_call>\s*(.*?)\s*(?:</tool_call>|$)").unwrap());
    let fn_re = FN_RE.get_or_init(|| Regex::new(r"(?s)<function=([^>\s]+)>\s*(.*?)\s*(?:</function>|$)").unwrap());
    let fn_open_re = FN_OPEN_RE.get_or_init(|| Regex::new(r"(?s)<parameter=([^>\s]+)>\n?(.*)").unwrap());
    let pm_re = PM_RE.get_or_init(|| Regex::new(r"(?s)<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>").unwrap());

    let mut tool_schemas: HashMap<String, Map<String, Value>> = HashMap::new();
    if let Some(ts) = tools {
        for t in ts {
            let fn_obj = if t.get("type").and_then(|v| v.as_str()) == Some("function") {
                t.get("function")
            } else {
                Some(t)
            };
            if let Some(f) = fn_obj.and_then(|v| v.as_object()) {
                if let Some(name) = f.get("name").and_then(|v| v.as_str()) {
                    let props = f
                        .get("parameters")
                        .or_else(|| f.get("input_schema"))
                        .and_then(|p| p.get("properties"))
                        .and_then(|p| p.as_object())
                        .cloned()
                        .unwrap_or_default();
                    tool_schemas.insert(name.to_string(), props);
                }
            }
        }
    }

    let mut calls = Vec::new();
    for cap in tc_re.captures_iter(text) {
        let block = cap[1].trim();
        if let Some(fcap) = fn_re.captures(block) {
            let name = fcap[1].trim();
            let body = &fcap[2];
            let props = tool_schemas.get(name);
            let mut args = Map::new();
            let mut matched_end = 0usize;
            for pcap in pm_re.captures_iter(body) {
                let k = pcap[1].trim().to_string();
                let v = &pcap[2];
                let schema = props.and_then(|p| p.get(&k));
                args.insert(k, coerce_param(v, schema));
                if let Some(m) = pcap.get(0) {
                    matched_end = m.end();
                }
            }
            // Recover an unclosed trailing <parameter=k>v if the model omitted </parameter>
            let tail = &body[matched_end..];
            if let Some(ocap) = fn_open_re.captures(tail) {
                let k = ocap[1].trim().to_string();
                let v = ocap[2].trim_end_matches('\n');
                if !args.contains_key(&k) {
                    let schema = props.and_then(|p| p.get(&k));
                    args.insert(k, coerce_param(v, schema));
                }
            }
            let uid = Uuid::new_v4().simple().to_string();
            calls.push(json!({
                "id": format!("call_{}", &uid[..24]),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string()),
                }
            }));
        } else if block.starts_with('{') {
            // Fallback for JSON-formatted <tool_call>{"name": "...", "arguments": {...}}</tool_call>
            if let Ok(jv) = serde_json::from_str::<Value>(block) {
                if let Some(name) = jv.get("name").and_then(|v| v.as_str()) {
                    let args_str = match jv.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()),
                        None => "{}".to_string(),
                    };
                    let uid = Uuid::new_v4().simple().to_string();
                    calls.push(json!({
                        "id": format!("call_{}", &uid[..24]),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args_str,
                        }
                    }));
                }
            }
        }
    }

    if calls.is_empty() {
        return (Some(text.to_string()), Vec::new());
    }
    let rem = tc_re.replace_all(text, "").trim().to_string();
    let content = if rem.is_empty() { None } else { Some(rem) };
    (content, calls)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolStreamDelta {
    Content(String),
    ToolCallHead {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        arguments: String,
    },
}

/// Incremental SSE parser for `<tool_call>` blocks.
///
/// Emits `ToolCallHead` as soon as the function name tag (`<function=NAME>` or
/// JSON `"name": "NAME"`) completes — rather than buffering silently until
/// end-of-stream — and emits `ToolCallArgs` as soon as `</tool_call>` closes
/// (or on `finish()` for an unclosed trailing tool call).
#[derive(Default)]
pub struct ToolCallStreamParser {
    buf: String,
    in_tool_call: bool,
    emitted_header: bool,
    next_index: usize,
    emitted_any_tool_call: bool,
}

impl ToolCallStreamParser {
    const TC_OPEN: &'static str = "<tool_call>";
    const TC_CLOSE: &'static str = "</tool_call>";

    pub fn new() -> Self {
        Self::default()
    }

    pub fn has_tool_calls(&self) -> bool {
        self.emitted_any_tool_call
    }

    fn detect_tool_name(inner: &str) -> Option<String> {
        static XML_NAME_RE: OnceLock<Regex> = OnceLock::new();
        static JSON_NAME_RE: OnceLock<Regex> = OnceLock::new();
        let xml_re = XML_NAME_RE.get_or_init(|| Regex::new(r"<function=([^>\s]+)>").unwrap());
        if let Some(cap) = xml_re.captures(inner) {
            return Some(cap[1].trim().to_string());
        }
        let json_re = JSON_NAME_RE
            .get_or_init(|| Regex::new(r#"^\s*\{\s*"name"\s*:\s*"([^"\\]+)""#).unwrap());
        if let Some(cap) = json_re.captures(inner) {
            return Some(cap[1].trim().to_string());
        }
        None
    }

    fn new_call_id() -> String {
        let uid = Uuid::new_v4().simple().to_string();
        format!("call_{}", &uid[..24])
    }

    fn emit_parsed_calls(&mut self, calls: &[Value], out: &mut Vec<ToolStreamDelta>) {
        for (k, tc) in calls.iter().enumerate() {
            let need_head = k > 0 || !self.emitted_header;
            if need_head {
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(Self::new_call_id);
                let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                out.push(ToolStreamDelta::ToolCallHead {
                    index: self.next_index,
                    id,
                    name,
                });
                self.emitted_any_tool_call = true;
            }
            let arguments = tc["function"]["arguments"]
                .as_str()
                .unwrap_or("{}")
                .to_string();
            out.push(ToolStreamDelta::ToolCallArgs {
                index: self.next_index,
                arguments,
            });
            self.next_index += 1;
        }
    }

    pub fn push(&mut self, text: &str, tools: Option<&[Value]>) -> Vec<ToolStreamDelta> {
        let mut out = Vec::new();
        self.buf.push_str(text);

        loop {
            if !self.in_tool_call {
                if let Some(idx) = self.buf.find(Self::TC_OPEN) {
                    let prefix = self.buf[..idx].to_string();
                    self.buf.drain(..idx);
                    self.in_tool_call = true;
                    self.emitted_header = false;
                    if !prefix.is_empty() && !(self.emitted_any_tool_call && prefix.trim().is_empty()) {
                        out.push(ToolStreamDelta::Content(prefix));
                    }
                    continue;
                }
                if self.emitted_any_tool_call && self.buf.trim().is_empty() {
                    break;
                }
                let mut hold = 0usize;
                let max_h = (Self::TC_OPEN.len() - 1).min(self.buf.len());
                for h in (1..=max_h).rev() {
                    let start = self.buf.len() - h;
                    if self.buf.is_char_boundary(start) && Self::TC_OPEN.starts_with(&self.buf[start..]) {
                        hold = h;
                        break;
                    }
                }
                let flush_end = self.buf.len() - hold;
                if flush_end > 0 {
                    let emit = self.buf[..flush_end].to_string();
                    self.buf.drain(..flush_end);
                    out.push(ToolStreamDelta::Content(emit));
                }
                break;
            }

            if !self.emitted_header {
                let inner = &self.buf[Self::TC_OPEN.len()..];
                if let Some(name) = Self::detect_tool_name(inner) {
                    out.push(ToolStreamDelta::ToolCallHead {
                        index: self.next_index,
                        id: Self::new_call_id(),
                        name,
                    });
                    self.emitted_header = true;
                    self.emitted_any_tool_call = true;
                }
            }

            if let Some(close_idx) = self.buf.find(Self::TC_CLOSE) {
                let end = close_idx + Self::TC_CLOSE.len();
                let block = self.buf[..end].to_string();
                self.buf.drain(..end);
                let (_rem, calls) = parse_tool_calls(&block, tools);
                if !calls.is_empty() {
                    self.emit_parsed_calls(&calls, &mut out);
                } else if self.emitted_header {
                    out.push(ToolStreamDelta::ToolCallArgs {
                        index: self.next_index,
                        arguments: "{}".to_string(),
                    });
                    self.next_index += 1;
                } else {
                    out.push(ToolStreamDelta::Content(block));
                }
                self.in_tool_call = false;
                self.emitted_header = false;
                continue;
            }

            break;
        }

        out
    }

    pub fn finish(&mut self, tools: Option<&[Value]>) -> Vec<ToolStreamDelta> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            return out;
        }
        let rem_buf = std::mem::take(&mut self.buf);
        if !self.in_tool_call {
            if !(self.emitted_any_tool_call && rem_buf.trim().is_empty()) {
                out.push(ToolStreamDelta::Content(rem_buf));
            }
            return out;
        }

        let (rem_content, calls) = parse_tool_calls(&rem_buf, tools);
        if !calls.is_empty() {
            self.emit_parsed_calls(&calls, &mut out);
        } else if self.emitted_header {
            out.push(ToolStreamDelta::ToolCallArgs {
                index: self.next_index,
                arguments: "{}".to_string(),
            });
            self.next_index += 1;
        } else if let Some(rem) = rem_content {
            if !rem.is_empty() {
                out.push(ToolStreamDelta::Content(rem));
            }
        }
        self.in_tool_call = false;
        self.emitted_header = false;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_xml_tool_call_header_before_arguments_finish() {
        let mut parser = ToolCallStreamParser::new();
        let tokens = [
            "<tool",
            "_call>",
            "\n<function=",
            "bash",
            ">",
            "\n<parameter=command>",
            "echo hi",
            "</parameter>",
            "\n</function>",
            "\n</tool_call>",
        ];

        let mut head_step = None;
        let mut args_step = None;
        let mut collected = Vec::new();
        for (step, tok) in tokens.iter().enumerate() {
            for d in parser.push(tok, None) {
                match &d {
                    ToolStreamDelta::ToolCallHead { .. } => head_step = Some(step),
                    ToolStreamDelta::ToolCallArgs { .. } => args_step = Some(step),
                    _ => {}
                }
                collected.push(d);
            }
        }
        collected.extend(parser.finish(None));

        assert_eq!(head_step, Some(4), "ToolCallHead must emit immediately on `>`");
        assert_eq!(args_step, Some(9), "ToolCallArgs must emit on `</tool_call>`");
        assert!(parser.has_tool_calls());
        assert_eq!(collected.len(), 2);
        match &collected[0] {
            ToolStreamDelta::ToolCallHead { index, id, name } => {
                assert_eq!(*index, 0);
                assert!(id.starts_with("call_"));
                assert_eq!(name, "bash");
            }
            other => panic!("expected head, got {:?}", other),
        }
        assert_eq!(
            collected[1],
            ToolStreamDelta::ToolCallArgs {
                index: 0,
                arguments: r#"{"command":"echo hi"}"#.to_string(),
            }
        );
    }

    #[test]
    fn streams_multiple_tool_calls_and_prefix_text_without_stray_newlines() {
        let mut parser = ToolCallStreamParser::new();
        let schema = vec![json!({
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "properties": {
                        "line": {"type": "integer"}
                    }
                }
            }
        })];
        let mut out = Vec::new();
        for chunk in [
            "Checking ",
            "files.<tool_call><function=read><parameter=line>42</parameter></function></tool_call>",
            "\n",
            "<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>",
            "\n",
        ] {
            out.extend(parser.push(chunk, Some(&schema)));
        }
        out.extend(parser.finish(Some(&schema)));

        let contents: String = out
            .iter()
            .filter_map(|d| match d {
                ToolStreamDelta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(contents, "Checking files.");

        let heads: Vec<(usize, &str)> = out
            .iter()
            .filter_map(|d| match d {
                ToolStreamDelta::ToolCallHead { index, name, .. } => Some((*index, name.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(heads, vec![(0, "read"), (1, "bash")]);

        let args: Vec<(usize, &str)> = out
            .iter()
            .filter_map(|d| match d {
                ToolStreamDelta::ToolCallArgs { index, arguments } => Some((*index, arguments.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(args, vec![(0, r#"{"line":42}"#), (1, r#"{"cmd":"ls"}"#)]);
    }

    #[test]
    fn handles_unclosed_tool_call_on_finish_without_duplicate_header() {
        let mut parser = ToolCallStreamParser::new();
        let mut out = parser.push("<tool_call><function=bash><parameter=command>ls -la", None);
        assert_eq!(out.len(), 1);
        assert!(matches!(out[0], ToolStreamDelta::ToolCallHead { index: 0, .. }));
        out.extend(parser.finish(None));
        assert_eq!(out.len(), 2);
        assert_eq!(
            out[1],
            ToolStreamDelta::ToolCallArgs {
                index: 0,
                arguments: r#"{"command":"ls -la"}"#.to_string(),
            }
        );
    }
}
