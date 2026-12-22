use std::io::Read;

use serde::de::{value::MapAccessDeserializer, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::config::MAX_CONFIG_STRING_BYTES;
use crate::error::ShardError;
use crate::manifest::MAX_MANIFEST_STRING_BYTES;
use crate::path_safety::MAX_REL_PATH_BYTES;
use crate::safetensors_io::MAX_TENSOR_NAME_BYTES;

/// Maximum permitted JSON container nesting depth (`INV-7`, `S2`).
pub const MAX_JSON_DEPTH: usize = 64;

/// Maximum permitted byte length of a non-string JSON primitive token (number, bool, null).
pub const MAX_JSON_PRIMITIVE_TOKEN_BYTES: usize = 1_024;

/// Maximum permitted byte length of a single metadata key in `manifest.json` (`INV-7`, `S2`).
pub const MAX_METADATA_KEY_BYTES: usize = MAX_MANIFEST_STRING_BYTES;

/// Maximum permitted byte length of a single metadata value in `manifest.json` (`INV-7`, `S2`).
///
/// Kept strictly bounded (`4 MiB`) so `serde_json` decoder scratch stays well under `RLIMIT_AS = 64 MiB`
/// while preserving multi-entry metadata budgets up to `MAX_METADATA_EXPANDED_BYTES`.
pub const MAX_METADATA_VALUE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum permitted byte length of an unknown/ignored string value in `config.json` (`INV-7`, `S2`).
const MAX_CONFIG_IGNORED_STRING_BYTES: usize = 256 * 1024;

/// Maximum permitted byte length of an unknown/ignored string token in `model.safetensors.index.json`.
const MAX_INDEX_IGNORED_STRING_BYTES: usize = 64 * 1024;

/// JSON schema profile controlling per-token string limits before `serde_json` allocates scratch space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JsonPolicy {
    Manifest,
    HfConfig,
    HfIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyTag {
    None,
    // Manifest fields
    SourceMetadata,
    RelPath,
    TensorName,
    ManifestString,
    // Config fields
    TextConfig,
    ConfigString,
    ConfigArchitectures,
    // HF index fields
    WeightMap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjState {
    ExpectKeyOrEnd,
    ExpectColon,
    ExpectVal,
    AfterVal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Object { state: ObjState, active_key: KeyTag },
    Array { parent_key: KeyTag },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenErrorKind {
    UnsafePath,
    ManifestField(&'static str),
    ConfigField(&'static str),
    IndexField(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EscapeState {
    None,
    AfterBackslash,
    UnicodeHex { rem: u8, val: u16 },
    AfterHighSurrogate,
    AfterHighSurrogateBackslash,
    LowSurrogateHex { rem: u8, val: u16 },
}

#[derive(Debug, Clone, Copy)]
struct StringScan {
    is_key: bool,
    max_decoded: usize,
    max_raw: usize,
    decoded_bytes: usize,
    raw_bytes: usize,
    escape: EscapeState,
    preview: [u8; 64],
    preview_len: usize,
    err_kind: TokenErrorKind,
}

#[derive(Debug, Clone, Copy)]
enum LexState {
    Idle,
    InPrimitive { len: usize },
    InString(StringScan),
}

/// Serde's derived struct decoder also accepts positional arrays. JSON records
/// in the HF and shard schemas must instead have named fields. Delegate directly
/// to the derived decoder without materializing a map or losing duplicate keys.
pub(crate) struct JsonObject<T>(pub T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for JsonObject<T> {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = JsonObject<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(JsonObject)
            }
        }

        de.deserialize_map(ObjectVisitor(std::marker::PhantomData))
    }
}

/// `IgnoredAny` skips strings without checking their encoding. Validate whole
/// reads, carrying only the incomplete final code point across read boundaries.
#[derive(Default)]
struct Utf8Tail {
    bytes: [u8; 4],
    len: usize,
}

impl Utf8Tail {
    fn validate(&mut self, mut bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return self.len == 0; // EOF
        }
        while self.len != 0 {
            let Some((&next, rest)) = bytes.split_first() else {
                return true;
            };
            bytes = rest;
            self.bytes[self.len] = next;
            self.len += 1;
            match std::str::from_utf8(&self.bytes[..self.len]) {
                Ok(_) => self.len = 0,
                Err(e) if e.error_len().is_none() => continue,
                Err(_) => return false,
            }
        }
        if let Err(e) = std::str::from_utf8(bytes) {
            if e.error_len().is_some() {
                return false;
            }
            let tail = &bytes[e.valid_up_to()..];
            self.bytes[..tail.len()].copy_from_slice(tail);
            self.len = tail.len();
        }
        true
    }
}

/// Streaming RFC-8259 lexical guard wrapping `R: Read` underneath `serde_json::Deserializer`.
///
/// Bounds single-token string growth (including escaped strings, JSON object keys, relative paths,
/// identifiers, and index entries), primitive token lengths, and container nesting depth BEFORE
/// `serde_json` grows its internal scratch buffer (`INV-7`, `S2`).
pub(crate) struct BoundedJsonReader<R> {
    inner: R,
    policy: JsonPolicy,
    containers: [Container; MAX_JSON_DEPTH],
    depth: usize,
    lex: LexState,
    utf8: Utf8Tail,
    error: Option<ShardError>,
}

impl<R> BoundedJsonReader<R> {
    pub(crate) fn new(inner: R, policy: JsonPolicy) -> Self {
        Self {
            inner,
            policy,
            containers: [Container::Array {
                parent_key: KeyTag::None,
            }; MAX_JSON_DEPTH],
            depth: 0,
            lex: LexState::Idle,
            utf8: Utf8Tail::default(),
            error: None,
        }
    }

    pub(crate) fn take_error(&mut self) -> Option<ShardError> {
        self.error.take()
    }

    pub(crate) fn into_inner(self) -> R {
        self.inner
    }

    fn record_err(&mut self, err: ShardError) -> std::io::Error {
        let msg = err.to_string();
        if self.error.is_none() {
            self.error = Some(err);
        }
        std::io::Error::other(msg)
    }

    fn policy_err(&mut self, msg: String) -> std::io::Error {
        let err = match self.policy {
            JsonPolicy::Manifest => ShardError::ManifestValidation(msg),
            JsonPolicy::HfConfig | JsonPolicy::HfIndex => ShardError::InvalidConfig(msg),
        };
        self.record_err(err)
    }

    fn in_source_metadata(&self) -> bool {
        self.policy == JsonPolicy::Manifest
            && self.depth == 2
            && matches!(
                self.containers[0],
                Container::Object {
                    active_key: KeyTag::SourceMetadata,
                    ..
                }
            )
            && matches!(self.containers[1], Container::Object { .. })
    }

    fn in_weight_map(&self) -> bool {
        self.policy == JsonPolicy::HfIndex
            && self.depth == 2
            && matches!(
                self.containers[0],
                Container::Object {
                    active_key: KeyTag::WeightMap,
                    ..
                }
            )
            && matches!(self.containers[1], Container::Object { .. })
    }

    fn string_limits(&self, is_key: bool) -> (usize, TokenErrorKind) {
        match self.policy {
            JsonPolicy::Manifest => {
                if is_key {
                    if self.in_source_metadata() {
                        (
                            MAX_METADATA_KEY_BYTES,
                            TokenErrorKind::ManifestField("source_metadata key"),
                        )
                    } else {
                        (
                            MAX_MANIFEST_STRING_BYTES,
                            TokenErrorKind::ManifestField("JSON key"),
                        )
                    }
                } else if self.in_source_metadata() {
                    (
                        MAX_METADATA_VALUE_BYTES,
                        TokenErrorKind::ManifestField("source_metadata value"),
                    )
                } else {
                    let key_tag = self.current_value_key_tag();
                    match key_tag {
                        KeyTag::RelPath => (MAX_REL_PATH_BYTES, TokenErrorKind::UnsafePath),
                        KeyTag::TensorName => (
                            MAX_TENSOR_NAME_BYTES,
                            TokenErrorKind::ManifestField("tensor name"),
                        ),
                        _ => (
                            MAX_MANIFEST_STRING_BYTES,
                            TokenErrorKind::ManifestField("manifest string"),
                        ),
                    }
                }
            }
            JsonPolicy::HfConfig => {
                if is_key {
                    (
                        MAX_CONFIG_STRING_BYTES,
                        TokenErrorKind::ConfigField("config.json key"),
                    )
                } else {
                    match self.current_value_key_tag() {
                        KeyTag::ConfigString | KeyTag::ConfigArchitectures => (
                            MAX_CONFIG_STRING_BYTES,
                            TokenErrorKind::ConfigField("config.json string"),
                        ),
                        _ => (
                            MAX_CONFIG_IGNORED_STRING_BYTES,
                            TokenErrorKind::ConfigField("config.json string"),
                        ),
                    }
                }
            }
            JsonPolicy::HfIndex => {
                if self.in_weight_map() {
                    if is_key {
                        (
                            MAX_TENSOR_NAME_BYTES,
                            TokenErrorKind::IndexField("weight_map tensor name"),
                        )
                    } else {
                        (MAX_REL_PATH_BYTES, TokenErrorKind::UnsafePath)
                    }
                } else {
                    (
                        MAX_INDEX_IGNORED_STRING_BYTES,
                        TokenErrorKind::IndexField("index.json string"),
                    )
                }
            }
        }
    }

    fn current_value_key_tag(&self) -> KeyTag {
        if self.depth == 0 {
            return KeyTag::None;
        }
        match self.containers[self.depth - 1] {
            Container::Object { active_key, .. } => active_key,
            Container::Array { parent_key } => parent_key,
        }
    }

    fn classify_key(&self, key: &[u8]) -> KeyTag {
        match self.policy {
            JsonPolicy::Manifest => match key {
                b"source_metadata" if self.depth == 1 => KeyTag::SourceMetadata,
                b"relative_path" | b"chunks_index_path" => KeyTag::RelPath,
                b"name" => KeyTag::TensorName,
                b"model_id" | b"architecture" | b"dtype" | b"config_digest" | b"shard_id"
                | b"chunk_root" => KeyTag::ManifestString,
                _ => KeyTag::None,
            },
            JsonPolicy::HfConfig => {
                let in_text_config = self.depth == 2
                    && matches!(
                        self.containers[0],
                        Container::Object {
                            active_key: KeyTag::TextConfig,
                            ..
                        }
                    );
                match key {
                    b"text_config" if self.depth == 1 => KeyTag::TextConfig,
                    _ if self.depth != 1 && !in_text_config => KeyTag::None,
                    b"model_type" | b"torch_dtype" | b"dtype" => KeyTag::ConfigString,
                    b"architectures" | b"layer_types" => KeyTag::ConfigArchitectures,
                    _ => KeyTag::None,
                }
            }
            JsonPolicy::HfIndex => match key {
                b"weight_map" if self.depth == 1 => KeyTag::WeightMap,
                _ => KeyTag::None,
            },
        }
    }

    fn finish_parent_value(&mut self) {
        if self.depth > 0 {
            if let Container::Object {
                state: ObjState::ExpectVal,
                ..
            } = self.containers[self.depth - 1]
            {
                if let Container::Object { ref mut state, .. } = self.containers[self.depth - 1] {
                    *state = ObjState::AfterVal;
                }
            }
        }
    }

    fn push_container(&mut self, container: Container) -> std::io::Result<()> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(self.policy_err(format!(
                "JSON nesting depth exceeds maximum allowed {MAX_JSON_DEPTH}"
            )));
        }
        self.containers[self.depth] = container;
        self.depth += 1;
        Ok(())
    }

    fn pop_container(&mut self) {
        if self.depth > 0 {
            self.depth -= 1;
        }
        self.finish_parent_value();
    }

    fn make_string_limit_error(&mut self, scan: &StringScan, reason: String) -> std::io::Error {
        let err = match scan.err_kind {
            TokenErrorKind::UnsafePath => {
                let preview = String::from_utf8_lossy(&scan.preview[..scan.preview_len]);
                ShardError::UnsafePath {
                    path: format!("{preview}... (>{} bytes)", scan.max_decoded),
                    reason,
                }
            }
            TokenErrorKind::ManifestField(label) => {
                ShardError::ManifestValidation(format!("{label}: {reason}"))
            }
            TokenErrorKind::ConfigField(label) | TokenErrorKind::IndexField(label) => {
                ShardError::InvalidConfig(format!("{label}: {reason}"))
            }
        };
        self.record_err(err)
    }

    fn push_decoded_bytes(scan: &mut StringScan, bytes: &[u8]) -> bool {
        for &b in bytes {
            if scan.preview_len < scan.preview.len() {
                scan.preview[scan.preview_len] = b;
                scan.preview_len += 1;
            }
        }
        scan.decoded_bytes = scan.decoded_bytes.saturating_add(bytes.len());
        scan.decoded_bytes <= scan.max_decoded
    }

    fn push_decoded_codepoint(scan: &mut StringScan, cp: u32) -> bool {
        if let Some(ch) = char::from_u32(cp) {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            Self::push_decoded_bytes(scan, s.as_bytes())
        } else {
            // Unpaired surrogate (serde_json will reject if within limit); count 3 bytes conservatively.
            scan.decoded_bytes = scan.decoded_bytes.saturating_add(3);
            scan.decoded_bytes <= scan.max_decoded
        }
    }

    fn scan_byte(&mut self, b: u8) -> std::io::Result<()> {
        match self.lex {
            LexState::Idle => self.scan_idle_byte(b),
            LexState::InPrimitive { mut len } => {
                if matches!(
                    b,
                    b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']' | b':' | b'{' | b'[' | b'"'
                ) {
                    self.lex = LexState::Idle;
                    self.finish_parent_value();
                    self.scan_idle_byte(b)
                } else {
                    len = len.saturating_add(1);
                    if len > MAX_JSON_PRIMITIVE_TOKEN_BYTES {
                        return Err(self.policy_err(format!(
                            "JSON primitive token length exceeds maximum allowed {MAX_JSON_PRIMITIVE_TOKEN_BYTES} bytes"
                        )));
                    }
                    self.lex = LexState::InPrimitive { len };
                    Ok(())
                }
            }
            LexState::InString(mut scan) => {
                // Closing quote when not inside an active escape sequence.
                if b == b'"'
                    && matches!(
                        scan.escape,
                        EscapeState::None | EscapeState::AfterHighSurrogate
                    )
                {
                    if scan.escape == EscapeState::AfterHighSurrogate
                        && !Self::push_decoded_codepoint(&mut scan, 0xFFFD)
                    {
                        return Err(self.make_string_limit_error(
                            &scan,
                            format!(
                                "string length exceeds maximum allowed {} bytes",
                                scan.max_decoded
                            ),
                        ));
                    }
                    self.lex = LexState::Idle;
                    if scan.is_key {
                        let key_tag = if scan.decoded_bytes <= scan.preview.len() {
                            self.classify_key(&scan.preview[..scan.preview_len])
                        } else {
                            KeyTag::None
                        };
                        if self.depth > 0 {
                            if let Container::Object {
                                ref mut state,
                                ref mut active_key,
                            } = self.containers[self.depth - 1]
                            {
                                *active_key = key_tag;
                                *state = ObjState::ExpectColon;
                            }
                        }
                    } else {
                        self.finish_parent_value();
                    }
                    return Ok(());
                }

                scan.raw_bytes = scan.raw_bytes.saturating_add(1);
                if scan.raw_bytes > scan.max_raw {
                    return Err(self.make_string_limit_error(
                        &scan,
                        format!(
                            "raw JSON string token length exceeds maximum allowed {} bytes",
                            scan.max_raw
                        ),
                    ));
                }

                let ok = match scan.escape {
                    EscapeState::None => {
                        if b == b'\\' {
                            scan.escape = EscapeState::AfterBackslash;
                            true
                        } else {
                            Self::push_decoded_bytes(&mut scan, &[b])
                        }
                    }
                    EscapeState::AfterBackslash => match b {
                        b'"' => {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, b"\"")
                        }
                        b'\\' => {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, b"\\")
                        }
                        b'/' => {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, b"/")
                        }
                        b'b' => {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, &[0x08])
                        }
                        b'f' => {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, &[0x0C])
                        }
                        b'n' => {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, b"\n")
                        }
                        b'r' => {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, b"\r")
                        }
                        b't' => {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, b"\t")
                        }
                        b'u' => {
                            scan.escape = EscapeState::UnicodeHex { rem: 4, val: 0 };
                            true
                        }
                        _ => {
                            // Invalid escape: serde_json will reject; stay bounded.
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, &[b])
                        }
                    },
                    EscapeState::UnicodeHex { rem, val } => {
                        if let Some(digit) = hex_val(b) {
                            let next_val = (val << 4) | u16::from(digit);
                            if rem > 1 {
                                scan.escape = EscapeState::UnicodeHex {
                                    rem: rem - 1,
                                    val: next_val,
                                };
                                true
                            } else if (0xD800..=0xDBFF).contains(&next_val) {
                                scan.escape = EscapeState::AfterHighSurrogate;
                                true
                            } else {
                                scan.escape = EscapeState::None;
                                Self::push_decoded_codepoint(&mut scan, u32::from(next_val))
                            }
                        } else {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_bytes(&mut scan, &[b])
                        }
                    }
                    EscapeState::AfterHighSurrogate => {
                        if b == b'\\' {
                            scan.escape = EscapeState::AfterHighSurrogateBackslash;
                            true
                        } else {
                            // Unpaired surrogate followed by regular char.
                            scan.escape = EscapeState::None;
                            Self::push_decoded_codepoint(&mut scan, 0xFFFD)
                                && Self::push_decoded_bytes(&mut scan, &[b])
                        }
                    }
                    EscapeState::AfterHighSurrogateBackslash => {
                        if b == b'u' {
                            scan.escape = EscapeState::LowSurrogateHex { rem: 4, val: 0 };
                            true
                        } else {
                            // Unpaired high surrogate followed by non-\u escape.
                            let ok1 = Self::push_decoded_codepoint(&mut scan, 0xFFFD);
                            scan.escape = EscapeState::None;
                            let ok2 = Self::push_decoded_bytes(&mut scan, &[b]);
                            ok1 && ok2
                        }
                    }
                    EscapeState::LowSurrogateHex { rem, val } => {
                        if let Some(digit) = hex_val(b) {
                            let next_val = (val << 4) | u16::from(digit);
                            if rem > 1 {
                                scan.escape = EscapeState::LowSurrogateHex {
                                    rem: rem - 1,
                                    val: next_val,
                                };
                                true
                            } else {
                                scan.escape = EscapeState::None;
                                // Valid surrogate pair encodes to 4 UTF-8 bytes.
                                if (0xDC00..=0xDFFF).contains(&next_val) {
                                    Self::push_decoded_codepoint(&mut scan, 0x10000)
                                } else {
                                    Self::push_decoded_codepoint(&mut scan, 0xFFFD)
                                        && Self::push_decoded_codepoint(
                                            &mut scan,
                                            u32::from(next_val),
                                        )
                                }
                            }
                        } else {
                            scan.escape = EscapeState::None;
                            Self::push_decoded_codepoint(&mut scan, 0xFFFD)
                                && Self::push_decoded_bytes(&mut scan, &[b])
                        }
                    }
                };

                if !ok {
                    return Err(self.make_string_limit_error(
                        &scan,
                        format!(
                            "string length exceeds maximum allowed {} bytes",
                            scan.max_decoded
                        ),
                    ));
                }

                self.lex = LexState::InString(scan);
                Ok(())
            }
        }
    }

    fn scan_idle_byte(&mut self, b: u8) -> std::io::Result<()> {
        match b {
            b' ' | b'\t' | b'\r' | b'\n' => Ok(()),
            b'{' => self.push_container(Container::Object {
                state: ObjState::ExpectKeyOrEnd,
                active_key: KeyTag::None,
            }),
            b'}' | b']' => {
                self.pop_container();
                Ok(())
            }
            b'[' => {
                let parent_key = self.current_value_key_tag();
                self.push_container(Container::Array { parent_key })
            }
            b':' => {
                if self.depth > 0 {
                    if let Container::Object { ref mut state, .. } = self.containers[self.depth - 1]
                    {
                        if *state == ObjState::ExpectColon {
                            *state = ObjState::ExpectVal;
                        }
                    }
                }
                Ok(())
            }
            b',' => {
                if self.depth > 0 {
                    if let Container::Object {
                        ref mut state,
                        ref mut active_key,
                    } = self.containers[self.depth - 1]
                    {
                        *state = ObjState::ExpectKeyOrEnd;
                        *active_key = KeyTag::None;
                    }
                }
                Ok(())
            }
            b'"' => {
                let is_key = self.depth > 0
                    && matches!(
                        self.containers[self.depth - 1],
                        Container::Object {
                            state: ObjState::ExpectKeyOrEnd,
                            ..
                        }
                    );
                let (max_decoded, err_kind) = self.string_limits(is_key);
                // Worst-case valid JSON escape expansion is 6x (`\u0000` -> 1 UTF-8 byte).
                let max_raw = max_decoded.saturating_mul(6).saturating_add(16);
                self.lex = LexState::InString(StringScan {
                    is_key,
                    max_decoded,
                    max_raw,
                    decoded_bytes: 0,
                    raw_bytes: 0,
                    escape: EscapeState::None,
                    preview: [0u8; 64],
                    preview_len: 0,
                    err_kind,
                });
                Ok(())
            }
            _ => {
                self.lex = LexState::InPrimitive { len: 1 };
                Ok(())
            }
        }
    }
}

impl<R: Read> Read for BoundedJsonReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if let Some(ref err) = self.error {
            return Err(std::io::Error::other(err.to_string()));
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let n = self.inner.read(buf)?;
        let slice = &buf[..n];
        if !self.utf8.validate(slice) {
            return Err(self.policy_err("invalid UTF-8 in JSON".into()));
        }
        let mut i = 0;
        while i < slice.len() {
            // Fast path: scan contiguous unescaped string bytes in-place without copying
            // `StringScan` per byte.
            if let LexState::InString(ref mut scan) = self.lex {
                if scan.escape == EscapeState::None {
                    let start = i;
                    while i < slice.len() {
                        let b = slice[i];
                        if b == b'"' || b == b'\\' {
                            break;
                        }
                        i += 1;
                    }
                    let run_len = i - start;
                    if run_len > 0 {
                        let run = &slice[start..i];
                        if scan.preview_len < scan.preview.len() {
                            let copy_len = (scan.preview.len() - scan.preview_len).min(run_len);
                            scan.preview[scan.preview_len..scan.preview_len + copy_len]
                                .copy_from_slice(&run[..copy_len]);
                            scan.preview_len += copy_len;
                        }
                        scan.raw_bytes = scan.raw_bytes.saturating_add(run_len);
                        scan.decoded_bytes = scan.decoded_bytes.saturating_add(run_len);
                        if scan.decoded_bytes > scan.max_decoded {
                            let snapshot = *scan;
                            return Err(self.make_string_limit_error(
                                &snapshot,
                                format!(
                                    "string length exceeds maximum allowed {} bytes",
                                    snapshot.max_decoded
                                ),
                            ));
                        }
                        if scan.raw_bytes > scan.max_raw {
                            let snapshot = *scan;
                            return Err(self.make_string_limit_error(
                                &snapshot,
                                format!(
                                    "raw JSON string token length exceeds maximum allowed {} bytes",
                                    snapshot.max_raw
                                ),
                            ));
                        }
                        if i == slice.len() {
                            break;
                        }
                    }
                }
            }
            self.scan_byte(slice[i])?;
            i += 1;
        }
        Ok(n)
    }
}

const fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn utf8_validation_spans_reads_and_rejects_incomplete_eof() {
        for policy in [
            JsonPolicy::Manifest,
            JsonPolicy::HfConfig,
            JsonPolicy::HfIndex,
        ] {
            let valid = r#"{"extra":"π水🦀"}"#.as_bytes();
            for split in 1..valid.len() {
                let mut reader = BoundedJsonReader::new(valid, policy);
                let mut buf = [0; 64];
                assert_eq!(reader.read(&mut buf[..split]).unwrap(), split);
                assert_eq!(reader.read(&mut []).unwrap(), 0);
                assert_eq!(reader.read(&mut buf).unwrap(), valid.len() - split);
                assert_eq!(reader.read(&mut buf).unwrap(), 0);
            }
            for invalid in [
                &b"\xff"[..],
                b"\xc0\x80",
                b"\x80",
                b"\xed\xa0\x80",
                b"\xf4\x90\x80\x80",
                b"\xe2\x82\"",
                b"\xf0\x9f\xa6",
            ] {
                let mut reader = BoundedJsonReader::new(invalid, policy);
                let mut byte = [0];
                while let Ok(n) = reader.read(&mut byte) {
                    assert_eq!(n, 1, "accepted invalid UTF-8: {invalid:?}");
                }
                assert!(reader
                    .take_error()
                    .unwrap()
                    .to_string()
                    .contains("invalid UTF-8"));
            }
        }
    }

    #[test]
    fn rejects_oversized_escaped_and_unescaped_tokens_before_full_read() {
        // 1. Unescaped relative_path > 4096 -> UnsafePath immediately.
        let payload = format!(
            r#"{{"shards":[{{"relative_path":"{}"}}]}}"#,
            "a".repeat(MAX_REL_PATH_BYTES + 100)
        );
        let mut reader =
            BoundedJsonReader::new(Cursor::new(payload.as_bytes()), JsonPolicy::Manifest);
        let mut sink = Vec::new();
        assert!(reader.read_to_end(&mut sink).is_err());
        assert!(matches!(
            reader.take_error(),
            Some(ShardError::UnsafePath { .. })
        ));

        // 2. Escaped key + escaped relative_path (`\u0061` * 4097) -> UnsafePath immediately.
        let escaped_payload = format!(
            r#"{{"shards":[{{"\u0072elative_path":"{}"}}]}}"#,
            "\\u0061".repeat(MAX_REL_PATH_BYTES + 1)
        );
        let mut reader = BoundedJsonReader::new(
            Cursor::new(escaped_payload.as_bytes()),
            JsonPolicy::Manifest,
        );
        sink.clear();
        assert!(reader.read_to_end(&mut sink).is_err());
        assert!(matches!(
            reader.take_error(),
            Some(ShardError::UnsafePath { .. })
        ));

        // 3. Exact 4096 escaped bytes passes lexical bound.
        let exact_payload = format!(
            r#"{{"shards":[{{"relative_path":"{}"}}]}}"#,
            "\\u0061".repeat(MAX_REL_PATH_BYTES)
        );
        let mut reader =
            BoundedJsonReader::new(Cursor::new(exact_payload.as_bytes()), JsonPolicy::Manifest);
        sink.clear();
        assert!(reader.read_to_end(&mut sink).is_ok());
        assert!(reader.take_error().is_none());

        // 4. Oversized JSON object key -> ManifestValidation immediately.
        let big_key = format!(r#"{{"{}":1}}"#, "k".repeat(MAX_MANIFEST_STRING_BYTES + 1));
        let mut reader =
            BoundedJsonReader::new(Cursor::new(big_key.as_bytes()), JsonPolicy::Manifest);
        sink.clear();
        assert!(reader.read_to_end(&mut sink).is_err());
        assert!(matches!(
            reader.take_error(),
            Some(ShardError::ManifestValidation(_))
        ));

        // 5. Oversized weight_map value in HfIndex -> UnsafePath immediately.
        let big_idx = format!(
            r#"{{"weight_map":{{"t":"{}"}}}}"#,
            "f".repeat(MAX_REL_PATH_BYTES + 1)
        );
        let mut reader =
            BoundedJsonReader::new(Cursor::new(big_idx.as_bytes()), JsonPolicy::HfIndex);
        sink.clear();
        assert!(reader.read_to_end(&mut sink).is_err());
        assert!(matches!(
            reader.take_error(),
            Some(ShardError::UnsafePath { .. })
        ));
    }
}
