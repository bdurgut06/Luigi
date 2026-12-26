//! A minimal QEMU Machine Protocol client, with just enough JSON to read its replies.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use crate::Result;

/// `savevm` and `loadvm` answer only when they are done.
const REPLY_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(members) => members.iter().find(|(name, _)| name == key).map(|(_, value)| value),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn parse(text: &str) -> Option<Json> {
        let mut rest = text;
        let value = value(&mut rest)?;
        rest.trim().is_empty().then_some(value)
    }
}

/// `s` as a JSON string literal.
pub fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' | '\\' => out.extend(['\\', ch]),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn eat(rest: &mut &str, token: char) -> bool {
    match rest.trim_start().strip_prefix(token) {
        Some(after) => {
            *rest = after;
            true
        }
        None => false,
    }
}

fn value(rest: &mut &str) -> Option<Json> {
    *rest = rest.trim_start();
    if eat(rest, '{') {
        let mut members = Vec::new();
        while !eat(rest, '}') {
            if !members.is_empty() && !eat(rest, ',') {
                return None;
            }
            if !eat(rest, '"') {
                return None;
            }
            let name = string(rest)?;
            if !eat(rest, ':') {
                return None;
            }
            members.push((name, value(rest)?));
        }
        Some(Json::Object(members))
    } else if eat(rest, '[') {
        let mut items = Vec::new();
        while !eat(rest, ']') {
            if !items.is_empty() && !eat(rest, ',') {
                return None;
            }
            items.push(value(rest)?);
        }
        Some(Json::Array(items))
    } else if eat(rest, '"') {
        string(rest).map(Json::String)
    } else {
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || "+-.".contains(c)))
            .unwrap_or(rest.len());
        let (word, after) = rest.split_at(end);
        *rest = after;
        match word {
            "null" => Some(Json::Null),
            "true" => Some(Json::Bool(true)),
            "false" => Some(Json::Bool(false)),
            _ => word.parse().ok().map(Json::Number),
        }
    }
}

/// The rest of a string literal whose opening quote has been consumed.
fn string(rest: &mut &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = rest.chars();
    loop {
        match chars.next()? {
            '"' => break,
            '\\' => out.push(match chars.next()? {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'b' => '\u{8}',
                'f' => '\u{c}',
                'u' => {
                    let hex: String = chars.by_ref().take(4).collect();
                    // Surrogate pairs do not occur in the replies that are read here.
                    char::from_u32(u32::from_str_radix(&hex, 16).ok()?).unwrap_or('\u{fffd}')
                }
                other => other,
            }),
            other => out.push(other),
        }
    }
    *rest = chars.as_str();
    Some(out)
}

pub struct Qmp {
    reader: BufReader<UnixStream>,
}

impl Qmp {
    /// Negotiates capabilities on a freshly connected monitor socket.
    pub fn new(stream: UnixStream) -> Result<Self> {
        stream
            .set_read_timeout(Some(REPLY_TIMEOUT))
            .and_then(|()| stream.set_write_timeout(Some(REPLY_TIMEOUT)))
            .map_err(|e| format!("cannot set QMP socket timeouts: {e}"))?;
        let mut qmp = Self {
            reader: BufReader::new(stream),
        };
        let greeting = qmp.read()?;
        if greeting.get("QMP").is_none() {
            return Err(format!("unexpected QMP greeting: {greeting:?}"));
        }
        qmp.execute("qmp_capabilities", "{}")?;
        Ok(qmp)
    }

    fn read(&mut self) -> Result<Json> {
        let mut line = String::new();
        match self.reader.read_line(&mut line) {
            Ok(0) => Err("QEMU closed the QMP socket".into()),
            Ok(_) => Json::parse(&line).ok_or_else(|| format!("bad QMP message: {line}")),
            Err(e) => Err(format!("no QMP message within {REPLY_TIMEOUT:?}: {e}")),
        }
    }

    /// Runs `command` with the JSON object `arguments` and returns its result.
    pub fn execute(&mut self, command: &str, arguments: &str) -> Result<Json> {
        let request = format!("{{\"execute\":{},\"arguments\":{arguments}}}\n", quote(command));
        self.reader
            .get_mut()
            .write_all(request.as_bytes())
            .map_err(|e| format!("cannot send QMP `{command}`: {e}"))?;
        loop {
            // Events may arrive before the reply.
            match self.read().map_err(|e| format!("QMP `{command}`: {e}"))? {
                Json::Object(members) => {
                    for (name, value) in members {
                        match name.as_str() {
                            "return" => return Ok(value),
                            "error" => return Err(format!("QMP `{command}` failed: {value:?}")),
                            _ => {}
                        }
                    }
                }
                other => return Err(format!("QMP `{command}`: unexpected message {other:?}")),
            }
        }
    }

    /// Runs a monitor command that prints nothing when it succeeds, as `savevm` and `loadvm` do.
    pub fn quiet_hmp(&mut self, line: &str) -> Result {
        let arguments = format!("{{\"command-line\":{}}}", quote(line));
        let reply = self.execute("human-monitor-command", &arguments)?;
        match reply.as_str() {
            Some("") => Ok(()),
            _ => Err(format!(
                "`{line}` failed: {}",
                reply.as_str().unwrap_or("no output text").trim()
            )),
        }
    }

    /// The `status` member of the reply to a `query-*` command, if it has one yet.
    pub fn status(&mut self, query: &str) -> Result<(String, Json)> {
        let reply = self.execute(query, "{}")?;
        let status = reply.get("status").and_then(Json::as_str).unwrap_or("").to_owned();
        Ok((status, reply))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_replies() {
        let reply = Json::parse(
            "{\"return\": {\"ram\": {\"status\": \"inner\", \"total\": 5}, \"status\": \"completed\", \
             \"list\": [1, -2.5e3, true, false, null, []]}}\r\n",
        )
        .unwrap();
        let result = reply.get("return").unwrap();
        assert_eq!(result.get("status").and_then(Json::as_str), Some("completed"));
        assert_eq!(result.get("ram").unwrap().get("total"), Some(&Json::Number(5.0)));
        let Some(Json::Array(list)) = result.get("list") else {
            panic!("no list");
        };
        assert_eq!(list.len(), 6);
        assert_eq!(
            Json::parse(r#""a\"b\\c\r\n\u0041""#),
            Some(Json::String("a\"b\\c\r\nA".into()))
        );
    }

    #[test]
    fn rejects_bad_json() {
        for bad in ["", "{", "{\"a\" 1}", "[1 2]", "\"open", "{} x", "nul"] {
            assert_eq!(Json::parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn quotes_strings() {
        assert_eq!(quote("a \"b\" \\ \n"), r#""a \"b\" \\ \u000a""#);
    }
}
