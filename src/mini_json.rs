//! A small JSON parser for the voice's files: `symmap.json` and the `.espresso.net` graphs.

// ============================================================================
// Minimal zero-dependency JSON parser (for symmap.json and the .espresso.net graphs)
// ============================================================================

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum JsonVal {
    Null,
    #[allow(dead_code)] // accepted and stored, but no reader needs the value
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            JsonVal::Obj(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|n| n as usize)
    }
    pub fn as_i32(&self) -> Option<i32> {
        self.as_f64().map(|n| n as i32)
    }
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?.get(key)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }
    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.get(key)?.as_usize()
    }
    pub fn get_i32(&self, key: &str) -> Option<i32> {
        self.get(key)?.as_i32()
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }
}

struct Parser<'a> {
    b: &'a [u8],
    s: &'a str,
    i: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("Unexpected EOF in JSON".to_string());
        }
        match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JsonVal::Str(self.parse_string()?)),
            b't' => {
                if self.s[self.i..].starts_with("true") {
                    self.i += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err(format!("Invalid token at {}", self.i))
                }
            }
            b'f' => {
                if self.s[self.i..].starts_with("false") {
                    self.i += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err(format!("Invalid token at {}", self.i))
                }
            }
            b'n' => {
                if self.s[self.i..].starts_with("null") {
                    self.i += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err(format!("Invalid token at {}", self.i))
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("Unexpected byte '{}' at {} in JSON", c as char, self.i)),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.b[self.i] != b'"' {
            return Err(format!("Expected '\"' at {}", self.i));
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if c == b'\\' {
                self.i += 1;
                if self.i >= self.b.len() {
                    return Err("Unterminated escape in JSON string".to_string());
                }
                match self.b[self.i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.i + 4 >= self.b.len() {
                            return Err("Bad \\u escape".to_string());
                        }
                        let hex = &self.s[self.i + 1..self.i + 5];
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| format!("Bad \\u escape '{}'", hex))?;
                        if let Some(ch) = std::char::from_u32(code) {
                            out.push(ch);
                        }
                        self.i += 4;
                    }
                    other => out.push(other as char),
                }
                self.i += 1;
            } else {
                let ch = self.s[self.i..].chars().next().unwrap();
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len()
            && matches!(self.b[self.i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
        {
            self.i += 1;
        }
        let num: f64 = self.s[start..self.i]
            .parse()
            .map_err(|_| format!("Bad JSON number '{}'", &self.s[start..self.i]))?;
        Ok(JsonVal::Num(num))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.i += 1; // '['
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.i >= self.b.len() {
                return Err("Unterminated JSON array".to_string());
            }
            if self.b[self.i] == b']' {
                self.i += 1;
                return Ok(JsonVal::Arr(out));
            }
            out.push(self.parse_val()?);
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b',' {
                self.i += 1;
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.i += 1; // '{'
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.i >= self.b.len() {
                return Err("Unterminated JSON object".to_string());
            }
            if self.b[self.i] == b'}' {
                self.i += 1;
                return Ok(JsonVal::Obj(map));
            }
            let k = self.parse_string()?;
            self.skip_ws();
            if self.i >= self.b.len() || self.b[self.i] != b':' {
                return Err(format!("Expected ':' after key '{}' at {}", k, self.i));
            }
            self.i += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b',' {
                self.i += 1;
            }
        }
    }
}

pub fn parse(text: &str) -> Result<JsonVal, String> {
    let mut p = Parser { b: text.as_bytes(), s: text, i: 0 };
    p.parse_val()
}

/// The voice's phone map, `symmap.json`: `{ "sym": id, ... }`.
pub fn parse_phone_map(text: &str) -> Result<HashMap<String, i32>, String> {
    let mut map = HashMap::new();
    for (k, v) in parse(text)?.as_obj().ok_or("symmap.json is not a JSON object")? {
        if let Some(id) = v.as_i32() {
            map.insert(k.clone(), id);
        }
    }
    if map.is_empty() {
        return Err("symmap.json holds no phoneme symbol".to_string());
    }
    Ok(map)
}
