//! Compiled PyO3 binding for parsanol-python (`parsanol._native`, abi3-py39).
//!
//! The hot paths of the Python runtime move out of ctypes and the Python
//! JSON flatten (parsanol-py#177):
//!
//! * [`parse_shaped`] — the engine's prepared-grammar parse (the same
//!   engine functions behind `parsanol_parg_grammar_prepare` /
//!   `parsanol_parg_parse_prepared` / `parsanol_parg_parse`), with the
//!   shaped-tree JSON wire deserialized straight into Python objects
//!   (dict/list/str/int/float/bool/None) — never a Python `json` decode.
//! * [`MaskSession`] — the engine's constrained-decoding mask session
//!   (`parsanol_mask_open` / `parsanol_mask_step_into` /
//!   `parsanol_mask_free`), stepped straight into the Python `bytes`
//!   buffer: no ctypes, no per-call argtypes, no intermediate buffer.
//!
//! All engine calls go through the `parsanol` rlib linked into this
//! extension. The ctypes cdylib path in `parsanol._ffi` remains the
//! fallback (pure sdist, unsupported platform, an engine version other
//! than the linked one, or an explicit `NativeContext` pinned to another
//! library).

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyString};

// ---------------------------------------------------------------------------
// The engine C ABI, linked from the `parsanol` rlib.
// ---------------------------------------------------------------------------
unsafe extern "C" {
    fn parsanol_parg_grammar_prepare(grammar_json: *const c_char) -> *mut c_void;
    fn parsanol_parg_grammar_free(prepared: *mut c_void);
    fn parsanol_parg_parse(grammar_json: *const c_char, input: *const c_char) -> *mut c_char;
    fn parsanol_parg_parse_prepared(prepared: *const c_void, input: *const c_char)
        -> *mut c_char;
    fn parsanol_parg_parse_binary(
        grammar_json: *const c_char,
        input: *const c_char,
        out_len: *mut usize,
    ) -> *mut u8;
    fn parsanol_parg_parse_prepared_binary(
        prepared: *const c_void,
        input: *const c_char,
        out_len: *mut usize,
    ) -> *mut u8;
    fn parsanol_parg_binary_free(bytes: *mut u8, len: usize);
    fn parsanol_parg_free(pointer: *mut c_char);
    fn parsanol_parg_artifact_load(bytes: *const u8, len: usize) -> *mut c_void;
    fn parsanol_parg_artifact_prepare(artifact: *const c_void, entry: *const c_char) -> *mut c_void;
    fn parsanol_parg_artifact_free(artifact: *mut c_void);
    fn parsanol_mask_open(
        artifact_json: *const c_char,
        entry: *const c_char,
        vocab_json: *const c_char,
    ) -> *mut c_void;
    fn parsanol_mask_step_into(
        mask: *const c_void,
        text: *const c_char,
        len: usize,
        out_buf: *mut u8,
        out_cap: usize,
        out_len: *mut usize,
    ) -> c_int;
    fn parsanol_mask_advance_into(
        mask: *const c_void,
        text: *const c_char,
        len: usize,
        out_buf: *mut u8,
        out_cap: usize,
        out_len: *mut usize,
    ) -> c_int;
    fn parsanol_mask_free(mask: *mut c_void);
    fn parsanol_c_last_error() -> *const c_char;
    fn parsanol_version() -> *const c_char;
}

create_exception!(_native, NativeError, PyException);

/// The runtime's public error class: every engine refusal surfaces as
/// `parsanol._ffi.ParsanolError`, exactly like the ctypes binding's.
/// Fallback to the module-private `NativeError` only if the import fails.
fn raise_parsanol(py: Python<'_>, message: String) -> PyErr {
    if let Ok(module) = py.import("parsanol._ffi") {
        if let Ok(class) = module.getattr("ParsanolError") {
            if let Ok(instance) = class.call1((message.as_str(),)) {
                return PyErr::from_value(instance);
            }
        }
    }
    NativeError::new_err(message)
}

/// `PARSANOL_ERROR_BUFFER_TOO_SMALL` (parsanol/src/ffi/c.rs).
const BUFFER_TOO_SMALL: c_int = -6;

/// Upper bound on cached prepared grammars. A runtime parses a handful of
/// artifacts at most; the bound keeps one-off grammars from pinning handles
/// forever.
const MAX_CACHED_GRAMMARS: usize = 32;

type PyPtr = *mut ffi::PyObject;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// The engine's last error text (thread-local in the linked engine copy).
unsafe fn engine_last_error() -> String {
    let pointer = unsafe { parsanol_c_last_error() };
    if pointer.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    }
}

/// A Python `str` as its UTF-8 `bytes` object (`PyUnicode_AsUTF8String`):
/// the one encoding copy the abi3-py39 limited API allows. The buffer is
/// NUL-terminated and immutable for as long as the returned object lives.
/// A lone surrogate raises the same `UnicodeEncodeError` as
/// `str.encode("utf-8")`.
fn utf8_bytes<'py>(py: Python<'py>, text: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyBytes>> {
    let pointer = unsafe { ffi::PyUnicode_AsUTF8String(text.as_ptr()) };
    if pointer.is_null() {
        return Err(PyErr::fetch(py));
    }
    // SAFETY: PyUnicode_AsUTF8String returns a new reference to a bytes
    // object.
    let any: Bound<'py, PyAny> = unsafe { Bound::from_owned_ptr(py, pointer) };
    Ok(unsafe { any.cast_into_unchecked::<PyBytes>() })
}

/// `PyBytes` pointer + length without a copy.
fn bytes_view<'py>(py: Python<'py>, bytes: &Bound<'py, PyBytes>) -> PyResult<(*mut c_char, usize)> {
    let mut pointer: *mut c_char = ptr::null_mut();
    let mut length: ffi::Py_ssize_t = 0;
    let status =
        unsafe { ffi::PyBytes_AsStringAndSize(bytes.as_ptr(), &mut pointer, &mut length) };
    if status != 0 {
        return Err(PyErr::fetch(py));
    }
    Ok((pointer, length as usize))
}

/// A Python `str` as a C string the C ABI can read: the UTF-8 encoding,
/// truncated at the first NUL exactly as a `ctypes.c_char_p` argument would
/// be read by the engine.
fn cstring_from_str<'py>(py: Python<'py>, text: &Bound<'py, PyString>) -> PyResult<CString> {
    let bytes = utf8_bytes(py, text)?;
    let (pointer, length) = bytes_view(py, &bytes)?;
    let raw = unsafe { std::slice::from_raw_parts(pointer as *const u8, length) };
    let end = raw.iter().position(|&byte| byte == 0).unwrap_or(raw.len());
    CString::new(&raw[..end]).map_err(|_| NativeError::new_err("interior NUL in argument"))
}

/// Owned engine string (`parsanol_parg_free` on drop).
struct EngineString(*mut c_char);

impl Drop for EngineString {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { parsanol_parg_free(self.0) };
        }
    }
}

// ---------------------------------------------------------------------------
// Shaped-tree parse: prepared-grammar cache + JSON wire -> Python objects
// ---------------------------------------------------------------------------

/// One cached grammar: a prepared engine handle, or — for a grammar the
/// prepared entry refuses (an artifact envelope, or invalid text) — the
/// one-shot grammar wire so `parsanol_parg_parse` answers exactly what the
/// ctypes path's one-shot fallback answers.
struct PreparedGrammar {
    handle: usize,
    one_shot: Option<CString>,
}

// SAFETY: the engine's prepared-grammar handle is immutable after
// preparation (`parsanol_parg_parse_prepared` takes it by shared
// reference); the engine's own error channel is thread-local. Sharing the
// Arc across Python threads mirrors the ctypes binding's handle reuse.
unsafe impl Send for PreparedGrammar {}
unsafe impl Sync for PreparedGrammar {}

impl Drop for PreparedGrammar {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe { parsanol_parg_grammar_free(self.handle as *mut c_void) };
        }
    }
}

struct CacheEntry {
    key: Py<PyString>,
    prepared: Arc<PreparedGrammar>,
}

struct GrammarCache {
    buckets: HashMap<isize, Vec<CacheEntry>>,
    len: usize,
}

static GRAMMAR_CACHE: OnceLock<Mutex<GrammarCache>> = OnceLock::new();

fn grammar_cache() -> &'static Mutex<GrammarCache> {
    GRAMMAR_CACHE.get_or_init(|| {
        Mutex::new(GrammarCache {
            buckets: HashMap::new(),
            len: 0,
        })
    })
}

fn evict_one(cache: &mut GrammarCache) {
    let victim = cache
        .buckets
        .iter()
        .find(|(_, entries)| !entries.is_empty())
        .map(|(hash, _)| *hash);
    if let Some(hash) = victim {
        let removed = {
            let entries = cache.buckets.get_mut(&hash).expect("bucket exists");
            let removed = entries.pop();
            if entries.is_empty() {
                cache.buckets.remove(&hash);
            }
            removed
        };
        drop(removed);
        cache.len = cache.len.saturating_sub(1);
    }
}

/// The prepared grammar for a grammar wire, cached by Python string
/// identity/hash (the runtime holds one string per entry's grammar). A
/// miss prepares once through the engine's `parsanol_parg_grammar_prepare`;
/// a grammar it refuses keeps the one-shot entry.
/// `left == right` for two Python strings (`PyObject_RichCompareBool`
/// short-circuits identical objects without comparing contents).
fn py_string_eq(py: Python<'_>, left: &Py<PyString>, right: &Bound<'_, PyString>) -> PyResult<bool> {
    let result = unsafe { ffi::PyObject_RichCompareBool(left.as_ptr(), right.as_ptr(), ffi::Py_EQ) };
    if result < 0 {
        Err(PyErr::fetch(py))
    } else {
        Ok(result == 1)
    }
}

fn prepared_grammar<'py>(
    py: Python<'py>,
    grammar_json: &Bound<'py, PyString>,
) -> PyResult<Arc<PreparedGrammar>> {
    let hash = grammar_json.hash()? as isize;
    let cache = grammar_cache();
    {
        let guard = cache.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(bucket) = guard.buckets.get(&hash) {
            for entry in bucket {
                if entry.key.as_ptr() == grammar_json.as_ptr()
                    || py_string_eq(py, &entry.key, grammar_json)?
                {
                    return Ok(entry.prepared.clone());
                }
            }
        }
    }

    let bytes = utf8_bytes(py, grammar_json)?;
    let (pointer, length) = bytes_view(py, &bytes)?;
    let raw = unsafe { std::slice::from_raw_parts(pointer as *const u8, length) };
    let end = raw.iter().position(|&byte| byte == 0).unwrap_or(raw.len());
    let c_text = CString::new(&raw[..end]).expect("truncated at NUL");

    let text_address = c_text.as_ptr() as usize;
    let handle_address = py.detach(move || unsafe {
        parsanol_parg_grammar_prepare(text_address as *const c_char) as usize
    });
    let prepared = Arc::new(if handle_address != 0 {
        PreparedGrammar {
            handle: handle_address,
            one_shot: None,
        }
    } else {
        PreparedGrammar {
            handle: 0,
            one_shot: Some(c_text),
        }
    });

    let mut guard = cache.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(bucket) = guard.buckets.get(&hash) {
        for entry in bucket {
            if entry.key.as_ptr() == grammar_json.as_ptr()
                || py_string_eq(py, &entry.key, grammar_json)?
            {
                return Ok(entry.prepared.clone());
            }
        }
    }
    if guard.len >= MAX_CACHED_GRAMMARS {
        evict_one(&mut guard);
    }
    guard.buckets.entry(hash).or_default().push(CacheEntry {
        key: grammar_json.clone().unbind(),
        prepared: prepared.clone(),
    });
    guard.len += 1;
    Ok(prepared)
}

/// Parse `input_text` against the grammar wire `grammar_json` and return
/// the shaped tree as Python objects (None on rejection, exactly as
/// `parsanol._ffi.parse_shaped`).
///
/// The engine call releases the GIL (like a ctypes call does); the wire is
/// the engine's binary shaped-tree wire (rs#1172), deserialized straight
/// into Python objects by this extension.
#[pyfunction]
fn parse_shaped<'py>(
    py: Python<'py>,
    grammar_json: &Bound<'py, PyString>,
    input_text: &Bound<'py, PyString>,
) -> PyResult<Py<PyAny>> {
    let prepared = prepared_grammar(py, grammar_json)?;
    let input_bytes = utf8_bytes(py, input_text)?;
    let (input_pointer, _) = bytes_view(py, &input_bytes)?;
    let value = parse_prepared_binary(py, &prepared, input_pointer)?;
    drop(input_bytes);
    Ok(value.unwrap_or_else(|| py.None()))
}

/// The JSON-wire twin of [`parse_shaped`] (the 1.8.36 path, kept for the
/// wire A/B and as the reference the binary decoder is checked against):
/// the same parse through `parsanol_parg_parse_prepared`'s JSON wire.
#[pyfunction]
fn parse_shaped_json<'py>(
    py: Python<'py>,
    grammar_json: &Bound<'py, PyString>,
    input_text: &Bound<'py, PyString>,
) -> PyResult<Py<PyAny>> {
    let prepared = prepared_grammar(py, grammar_json)?;
    let input_bytes = utf8_bytes(py, input_text)?;
    let (input_pointer, _) = bytes_view(py, &input_bytes)?;
    let input_address = input_pointer as usize;
    let engine = prepared.clone();
    let output_address = py.detach(move || unsafe {
        let input = input_address as *const c_char;
        let output = if engine.handle != 0 {
            parsanol_parg_parse_prepared(engine.handle as *const c_void, input)
        } else {
            let grammar = engine
                .one_shot
                .as_ref()
                .expect("one-shot grammar text")
                .as_ptr();
            parsanol_parg_parse(grammar, input)
        };
        output as usize
    });
    drop(input_bytes);
    if output_address == 0 {
        return Ok(py.None());
    }
    let owned = EngineString(output_address as *mut c_char);
    // SAFETY: the engine returned an owned NUL-terminated JSON string.
    let wire = unsafe { CStr::from_ptr(owned.0) }.to_bytes();
    let value = json_wire_to_py(py, wire)?;
    Ok(value.unbind())
}

/// The engine version linked into this extension.
#[pyfunction]
fn engine_version() -> String {
    let pointer = unsafe { parsanol_version() };
    if pointer.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Join the calling thread's reusable engine parser worker at interpreter
/// finalization (the Windows DLL-unload race the Ruby binding guards with
/// its end proc, parsanol-rs#1106).
extern "C" fn shutdown_worker_at_exit() {
    parsanol::shutdown_parser_worker();
}

/// Join the calling thread's engine parser worker explicitly.
#[pyfunction]
fn shutdown_parser_worker() {
    parsanol::shutdown_parser_worker();
}

// ---------------------------------------------------------------------------
// JSON wire -> Python objects
// ---------------------------------------------------------------------------

/// A tiny direct-mapped cache for the Python strings of object keys.
/// Shaped trees repeat a handful of keys (`value`, `line`, `column`,
/// `offset`, `length`, ...) hundreds of times: a cheap hash and byte
/// compare hit the slot almost always, at a few nanoseconds where a
/// general map lookup costs tens. Every created key string is recorded
/// in `owned` and released when the conversion ends.
const KEY_CACHE_SLOTS: usize = 64;

#[derive(Clone, Copy)]
struct KeySlot {
    hash: u64,
    bytes: *const u8,
    length: usize,
    python: PyPtr,
}

struct KeyCache {
    slots: [Option<KeySlot>; KEY_CACHE_SLOTS],
    owned: Vec<PyPtr>,
}

impl KeyCache {
    fn new() -> Self {
        KeyCache {
            slots: [None; KEY_CACHE_SLOTS],
            owned: Vec::new(),
        }
    }

    #[inline]
    fn hash(bytes: &[u8]) -> u64 {
        // Keys are short schema names (`value`, `line`, `offset`, ...):
        // the length, the first two bytes and the last byte separate them
        // in a few loads, where the serial byte loop dominated a lookup.
        // The multiply-shift spreads those bits into the 6-bit slot index.
        let len = bytes.len();
        if len == 0 {
            return 0;
        }
        let first = u64::from(bytes[0]);
        let second = if len > 1 { u64::from(bytes[1]) } else { 0 };
        let last = u64::from(bytes[len - 1]);
        let raw = (len as u64) | (first << 8) | (second << 16) | (last << 24);
        raw.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58
    }

    /// The Python string for `key`, created on first use. `bytes` must stay
    /// alive for as long as this cache (every cached key is borrowed from
    /// the wire being converted).
    fn intern_bytes(&mut self, py: Python<'_>, bytes: &[u8]) -> PyResult<PyPtr> {
        let hash = Self::hash(bytes);
        let slot_index = (hash as usize) & (KEY_CACHE_SLOTS - 1);
        if let Some(slot) = self.slots[slot_index] {
            if slot.hash == hash && slot.length == bytes.len() {
                let same = slot.bytes == bytes.as_ptr()
                    || unsafe { std::slice::from_raw_parts(slot.bytes, slot.length) } == bytes;
                if same {
                    return Ok(slot.python);
                }
            }
        }
        let pointer = unicode_new(py, bytes)?;
        self.owned.push(pointer);
        self.slots[slot_index] = Some(KeySlot {
            hash,
            bytes: bytes.as_ptr(),
            length: bytes.len(),
            python: pointer,
        });
        Ok(pointer)
    }

    /// A key owned by the current frame (an escaped key): created and
    /// released with the rest, never cached.
    fn scratch_bytes(&mut self, py: Python<'_>, bytes: &[u8]) -> PyResult<PyPtr> {
        let pointer = unicode_new(py, bytes)?;
        self.owned.push(pointer);
        Ok(pointer)
    }

    fn release(&mut self) {
        for pointer in self.owned.drain(..) {
            unsafe { ffi::Py_DecRef(pointer) };
        }
    }
}

#[inline]
fn unicode_new(py: Python<'_>, bytes: &[u8]) -> PyResult<PyPtr> {
    let pointer = unsafe {
        ffi::PyUnicode_FromStringAndSize(
            bytes.as_ptr().cast::<c_char>(),
            bytes.len() as ffi::Py_ssize_t,
        )
    };
    if pointer.is_null() {
        Err(PyErr::fetch(py))
    } else {
        Ok(pointer)
    }
}

fn owned_pointer(py: Python<'_>, pointer: PyPtr) -> PyResult<PyPtr> {
    if pointer.is_null() {
        Err(PyErr::fetch(py))
    } else {
        Ok(pointer)
    }
}

fn wire_error(py: Python<'_>, message: &str) -> PyErr {
    raise_parsanol(py, format!("invalid shaped-tree wire: {message}"))
}

/// A JSON string token found by [`JsonReader::scan_string`]: either a
/// slice of the wire (keys and most values) or the reader's unescaped
/// scratch buffer.
enum StringToken {
    Wire(*const u8, usize),
    Scratch,
}

/// Nesting bound for the recursive-descent scan (a shaped tree is deeper
/// than its input document by a small factor; 1000 keeps the Rust stack
/// bounded on malformed wire).
const MAX_WIRE_DEPTH: usize = 1000;

/// Bytes that end or invalidate a JSON string's plain scan.
const fn special_table() -> [bool; 256] {
    let mut table = [false; 256];
    let mut index = 0;
    while index < 256 {
        table[index] = index < 0x20 || index == b'"' as usize || index == b'\\' as usize;
        index += 1;
    }
    table
}

static STRING_SPECIAL: [bool; 256] = special_table();

/// The engine's shaped-tree JSON wire decoded straight into Python
/// objects: one recursive-descent pass over the wire bytes building
/// dicts/lists/str/int/float/bool/None through the limited-API C
/// functions. The wire is compact serde_json output, so the scanner is a
/// tight byte loop with no DOM in between; object keys are interned
/// through [`KeyCache`]. Anything malformed raises `ParsanolError`,
/// exactly as the previous serde decoder did.
struct JsonReader<'a, 'py> {
    py: Python<'py>,
    bytes: &'a [u8],
    pos: usize,
    none: PyPtr,
    keys: KeyCache,
    scratch: Vec<u8>,
}

impl<'a, 'py> JsonReader<'a, 'py> {
    #[inline]
    fn skip_ws(&mut self) {
        // The engine's shaped-tree wire is compact serde_json output: the
        // common answer is "the next byte is not whitespace".
        let pos = self.pos;
        if pos < self.bytes.len() && self.bytes[pos] <= b' ' {
            self.skip_ws_slow();
        }
    }

    #[cold]
    fn skip_ws_slow(&mut self) {
        let bytes = self.bytes;
        let mut pos = self.pos;
        while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\n' | b'\r' | b'\t') {
            pos += 1;
        }
        self.pos = pos;
    }

    fn expect_literal(&mut self, literal: &[u8]) -> PyResult<()> {
        if self.bytes[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(wire_error(self.py, "invalid literal"))
        }
    }

    fn read_hex4(&mut self) -> PyResult<u32> {
        if self.pos + 4 > self.bytes.len() {
            return Err(wire_error(self.py, "truncated unicode escape"));
        }
        let mut value = 0u32;
        for _ in 0..4 {
            let byte = self.bytes[self.pos];
            self.pos += 1;
            let digit = match byte {
                b'0'..=b'9' => u32::from(byte - b'0'),
                b'a'..=b'f' => u32::from(byte - b'a') + 10,
                b'A'..=b'F' => u32::from(byte - b'A') + 10,
                _ => return Err(wire_error(self.py, "invalid unicode escape")),
            };
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn push_code_point(&mut self, code: u32) -> PyResult<()> {
        let character = char::from_u32(code)
            .ok_or_else(|| wire_error(self.py, "invalid unicode code point"))?;
        let mut buffer = [0u8; 4];
        self.scratch
            .extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
        Ok(())
    }

    /// Scan a JSON string at `self.pos` (which must be its opening `"`).
    /// Plain strings answer a borrowed slice of the wire; a string with
    /// escapes is unescaped into `self.scratch`.
    fn scan_string(&mut self) -> PyResult<StringToken> {
        let bytes = self.bytes;
        let start = self.pos + 1;
        let mut i = start;
        while i < bytes.len() {
            let byte = bytes[i];
            if STRING_SPECIAL[byte as usize] {
                if byte == b'"' {
                    self.pos = i + 1;
                    return Ok(StringToken::Wire(bytes[start..i].as_ptr(), i - start));
                }
                if byte == b'\\' {
                    break;
                }
                return Err(wire_error(self.py, "control character in string"));
            }
            i += 1;
        }
        if i >= bytes.len() {
            return Err(wire_error(self.py, "unterminated string"));
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(&bytes[start..i]);
        self.pos = i;
        loop {
            // self.bytes[self.pos] == b'\\'
            self.pos += 1;
            if self.pos >= bytes.len() {
                return Err(wire_error(self.py, "unterminated escape"));
            }
            let escape = bytes[self.pos];
            self.pos += 1;
            match escape {
                b'"' => self.scratch.push(b'"'),
                b'\\' => self.scratch.push(b'\\'),
                b'/' => self.scratch.push(b'/'),
                b'b' => self.scratch.push(0x08),
                b'f' => self.scratch.push(0x0c),
                b'n' => self.scratch.push(b'\n'),
                b'r' => self.scratch.push(b'\r'),
                b't' => self.scratch.push(b'\t'),
                b'u' => {
                    let code = self.read_hex4()?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        if self.pos + 6 > bytes.len()
                            || bytes[self.pos] != b'\\'
                            || bytes[self.pos + 1] != b'u'
                        {
                            return Err(wire_error(self.py, "unpaired surrogate escape"));
                        }
                        self.pos += 2;
                        let low = self.read_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(wire_error(self.py, "invalid low surrogate escape"));
                        }
                        let combined = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                        self.push_code_point(combined)?;
                    } else if (0xDC00..=0xDFFF).contains(&code) {
                        return Err(wire_error(self.py, "unpaired surrogate escape"));
                    } else {
                        self.push_code_point(code)?;
                    }
                }
                _ => return Err(wire_error(self.py, "invalid escape")),
            }
            let chunk_start = self.pos;
            let mut j = chunk_start;
            while j < bytes.len() {
                let byte = bytes[j];
                if byte == b'"' {
                    self.scratch.extend_from_slice(&bytes[chunk_start..j]);
                    self.pos = j + 1;
                    return Ok(StringToken::Scratch);
                }
                if byte == b'\\' {
                    self.scratch.extend_from_slice(&bytes[chunk_start..j]);
                    self.pos = j;
                    break;
                }
                if byte < 0x20 {
                    return Err(wire_error(self.py, "control character in string"));
                }
                j += 1;
            }
            if j >= bytes.len() {
                return Err(wire_error(self.py, "unterminated string"));
            }
        }
    }

    fn parse_string(&mut self) -> PyResult<PyPtr> {
        match self.scan_string()? {
            StringToken::Wire(pointer, length) => {
                let bytes = unsafe { std::slice::from_raw_parts(pointer, length) };
                unicode_new(self.py, bytes)
            }
            StringToken::Scratch => {
                let scratch = &self.scratch;
                unicode_new(self.py, scratch)
            }
        }
    }

    fn parse_key(&mut self) -> PyResult<PyPtr> {
        match self.scan_string()? {
            StringToken::Wire(pointer, length) => {
                let bytes = unsafe { std::slice::from_raw_parts(pointer, length) };
                self.keys.intern_bytes(self.py, bytes)
            }
            StringToken::Scratch => {
                let scratch = &self.scratch;
                self.keys.scratch_bytes(self.py, scratch)
            }
        }
    }

    fn parse_number(&mut self) -> PyResult<PyPtr> {
        let bytes = self.bytes;
        let start = self.pos;
        let mut i = start;
        let negative = bytes[i] == b'-';
        if negative {
            i += 1;
        }
        let digits_start = i;
        let mut magnitude: u64 = 0;
        let mut overflow = false;
        while i < bytes.len() {
            let digit = bytes[i].wrapping_sub(b'0');
            if digit > 9 {
                break;
            }
            if !overflow {
                match magnitude
                    .checked_mul(10)
                    .and_then(|value| value.checked_add(u64::from(digit)))
                {
                    Some(value) => magnitude = value,
                    None => overflow = true,
                }
            }
            i += 1;
        }
        let digits_end = i;
        if digits_end == digits_start {
            return Err(wire_error(self.py, "invalid number"));
        }
        if i < bytes.len() && matches!(bytes[i], b'.' | b'e' | b'E') {
            let mut j = i;
            if bytes[j] == b'.' {
                j += 1;
                let fraction_start = j;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j == fraction_start {
                    return Err(wire_error(self.py, "invalid number"));
                }
            }
            if j < bytes.len() && matches!(bytes[j], b'e' | b'E') {
                j += 1;
                if j < bytes.len() && matches!(bytes[j], b'+' | b'-') {
                    j += 1;
                }
                let exponent_start = j;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j == exponent_start {
                    return Err(wire_error(self.py, "invalid number"));
                }
            }
            self.pos = j;
            let text = unsafe { std::str::from_utf8_unchecked(&bytes[start..j]) };
            let value: f64 = text
                .parse()
                .map_err(|_| wire_error(self.py, "invalid number"))?;
            return owned_pointer(self.py, unsafe { ffi::PyFloat_FromDouble(value) });
        }
        self.pos = i;
        if !overflow {
            if negative {
                if magnitude <= (i64::MAX as u64) + 1 {
                    let signed = if magnitude == (i64::MAX as u64) + 1 {
                        i64::MIN
                    } else {
                        -(magnitude as i64)
                    };
                    return owned_pointer(self.py, unsafe {
                        ffi::PyLong_FromLongLong(signed)
                    });
                }
            } else if magnitude <= i64::MAX as u64 {
                return owned_pointer(self.py, unsafe {
                    ffi::PyLong_FromLongLong(magnitude as i64)
                });
            } else {
                return owned_pointer(self.py, unsafe {
                    ffi::PyLong_FromUnsignedLongLong(magnitude)
                });
            }
        }
        // Out-of-range digits: the arbitrary-precision parser (the same
        // answer Python's json gives).
        let slice = &bytes[start..digits_end];
        let text = unsafe { std::str::from_utf8_unchecked(slice) };
        if !negative {
            if let Ok(value) = text.parse::<u64>() {
                return owned_pointer(self.py, unsafe {
                    ffi::PyLong_FromUnsignedLongLong(value)
                });
            }
        } else if let Ok(value) = text.parse::<i64>() {
            return owned_pointer(self.py, unsafe { ffi::PyLong_FromLongLong(value) });
        }
        let c_text = CString::new(slice).map_err(|_| wire_error(self.py, "invalid number"))?;
        let mut end: *mut c_char = ptr::null_mut();
        let pointer = unsafe { ffi::PyLong_FromString(c_text.as_ptr(), &mut end, 10) };
        owned_pointer(self.py, pointer)
    }

    fn parse_value(&mut self, depth: usize) -> PyResult<PyPtr> {
        if depth > MAX_WIRE_DEPTH {
            return Err(wire_error(self.py, "nesting too deep"));
        }
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(wire_error(self.py, "unexpected end of input"));
        }
        let byte = self.bytes[self.pos];
        match byte {
            b'{' => self.parse_object(depth),
            b'[' => self.parse_array(depth),
            b'"' => self.parse_string(),
            b't' => {
                self.expect_literal(b"true")?;
                owned_pointer(self.py, unsafe { ffi::PyBool_FromLong(1) })
            }
            b'f' => {
                self.expect_literal(b"false")?;
                owned_pointer(self.py, unsafe { ffi::PyBool_FromLong(0) })
            }
            b'n' => {
                self.expect_literal(b"null")?;
                unsafe { ffi::Py_IncRef(self.none) };
                Ok(self.none)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(wire_error(self.py, "unexpected character")),
        }
    }

    fn parse_object(&mut self, depth: usize) -> PyResult<PyPtr> {
        let py = self.py;
        let dict = unsafe { ffi::PyDict_New() };
        if dict.is_null() {
            return Err(PyErr::fetch(py));
        }
        self.pos += 1; // '{'
        self.skip_ws();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
            self.pos += 1;
            return Ok(dict);
        }
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
                unsafe { ffi::Py_DecRef(dict) };
                return Err(wire_error(py, "expected object key"));
            }
            let key = match self.parse_key() {
                Ok(key) => key,
                Err(error) => {
                    unsafe { ffi::Py_DecRef(dict) };
                    return Err(error);
                }
            };
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b':' {
                unsafe { ffi::Py_DecRef(dict) };
                return Err(wire_error(py, "expected ':'"));
            }
            self.pos += 1;
            let value = match self.parse_value(depth + 1) {
                Ok(value) => value,
                Err(error) => {
                    unsafe { ffi::Py_DecRef(dict) };
                    return Err(error);
                }
            };
            let status = unsafe { ffi::PyDict_SetItem(dict, key, value) };
            unsafe { ffi::Py_DecRef(value) };
            if status != 0 {
                let error = PyErr::fetch(py);
                unsafe { ffi::Py_DecRef(dict) };
                return Err(error);
            }
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                unsafe { ffi::Py_DecRef(dict) };
                return Err(wire_error(py, "unterminated object"));
            }
            let byte = self.bytes[self.pos];
            match byte {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Ok(dict);
                }
                _ => {
                    unsafe { ffi::Py_DecRef(dict) };
                    return Err(wire_error(py, "expected ',' or '}'"));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> PyResult<PyPtr> {
        let py = self.py;
        self.pos += 1; // '['
        self.skip_ws();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
            self.pos += 1;
            let list = unsafe { ffi::PyList_New(0) };
            return owned_pointer(py, list);
        }
        let mut items: Vec<PyPtr> = Vec::with_capacity(4);
        loop {
            match self.parse_value(depth + 1) {
                Ok(item) => items.push(item),
                Err(error) => {
                    for pointer in items {
                        unsafe { ffi::Py_DecRef(pointer) };
                    }
                    return Err(error);
                }
            }
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                for pointer in items {
                    unsafe { ffi::Py_DecRef(pointer) };
                }
                return Err(wire_error(py, "unterminated array"));
            }
            let byte = self.bytes[self.pos];
            match byte {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    for pointer in items {
                        unsafe { ffi::Py_DecRef(pointer) };
                    }
                    return Err(wire_error(py, "expected ',' or ']'"));
                }
            }
        }
        let list = unsafe { ffi::PyList_New(items.len() as ffi::Py_ssize_t) };
        if list.is_null() {
            for pointer in items {
                unsafe { ffi::Py_DecRef(pointer) };
            }
            return Err(PyErr::fetch(py));
        }
        for (index, pointer) in items.into_iter().enumerate() {
            // PyList_SetItem steals the reference.
            unsafe { ffi::PyList_SetItem(list, index as ffi::Py_ssize_t, pointer) };
        }
        Ok(list)
    }
}

/// Deserialize the engine's shaped-tree JSON wire straight into Python
/// objects, skipping any intermediate JSON DOM or Python-side decode.
fn json_wire_to_py<'py>(py: Python<'py>, wire: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    let none_object: Py<PyAny> = py.None();
    let none_pointer = none_object.as_ptr();
    let mut reader = JsonReader {
        py,
        bytes: wire,
        pos: 0,
        none: none_pointer,
        keys: KeyCache::new(),
        scratch: Vec::new(),
    };
    match reader.parse_value(0) {
        Ok(pointer) => {
            reader.skip_ws();
            if reader.pos != wire.len() {
                unsafe { ffi::Py_DecRef(pointer) };
                reader.keys.release();
                return Err(wire_error(py, "trailing characters after the value"));
            }
            reader.keys.release();
            // SAFETY: a non-null pointer returned by the ffi constructors
            // is an owned Python reference.
            Ok(unsafe { Bound::from_owned_ptr(py, pointer) })
        }
        Err(error) => {
            reader.keys.release();
            Err(error)
        }
    }
}

// ---------------------------------------------------------------------------
// Binary shaped-tree wire (PSW1) -> Python objects (parsanol-rs#1172)
// ---------------------------------------------------------------------------
//
// The engine's `parsanol_parg_parse*_binary` doors return the shaped tree
// as typed tokens with per-wire key/string/shape tables
// (`parsanol/src/parg/binary_wire.rs` is the format's reference). One
// pass over the bytes builds the Python objects: no JSON scan, no escape
// handling, no number spelling; the table strings are interned in a
// bounded cross-call cache (Python `str`s are immutable, so the same
// object for the same bytes is transparent to callers) and each key
// string's hash is computed once for the process.

/// The wire's magic (`parsanol/src/parg/binary_wire.rs::MAGIC`).
const BINARY_WIRE_MAGIC: &[u8; 4] = b"PSW1";

const WIRE_NULL: u8 = 0x00;
const WIRE_FALSE: u8 = 0x01;
const WIRE_TRUE: u8 = 0x02;
const WIRE_INT: u8 = 0x03;
const WIRE_UINT: u8 = 0x04;
const WIRE_FLOAT: u8 = 0x05;
const WIRE_STRING: u8 = 0x06;
const WIRE_ARRAY: u8 = 0x07;
const WIRE_OBJECT: u8 = 0x08;

/// Slots of the cross-call string intern cache (a direct-mapped cache;
/// the shaped tree repeats a small key vocabulary and, on a repeated
/// input, its span strings hit too).
const STRING_CACHE_SLOTS: usize = 1024;

struct StringSlot {
    text: Box<[u8]>,
    python: PyPtr,
}

/// A bounded, direct-mapped cache of interned Python `str` objects by
/// their UTF-8 bytes. Every entry holds one owned reference; eviction
/// releases it (the decode holds the GIL). The cache is only touched from
/// decode calls (which hold the GIL), so its mutex is uncontended.
struct StringCache {
    slots: Vec<Option<StringSlot>>,
}

impl StringCache {
    fn new() -> Self {
        let mut slots = Vec::with_capacity(STRING_CACHE_SLOTS);
        slots.resize_with(STRING_CACHE_SLOTS, || None);
        StringCache { slots }
    }

    #[inline]
    fn slot(text: &[u8]) -> usize {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &byte in text {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (hash as usize) & (STRING_CACHE_SLOTS - 1)
    }

    /// The cached `str` for `text` as a NEW reference. A miss creates the
    /// object and caches a reference to it.
    fn intern(&mut self, py: Python<'_>, text: &[u8]) -> PyResult<PyPtr> {
        let slot_index = Self::slot(text);
        if let Some(slot) = &self.slots[slot_index] {
            if slot.text.as_ref() == text {
                let pointer = slot.python;
                unsafe { ffi::Py_IncRef(pointer) };
                return Ok(pointer);
            }
        }
        let pointer = unicode_new(py, text)?;
        unsafe { ffi::Py_IncRef(pointer) };
        let replaced = self.slots[slot_index].replace(StringSlot {
            text: text.to_vec().into_boxed_slice(),
            python: pointer,
        });
        if let Some(old) = replaced {
            unsafe { ffi::Py_DecRef(old.python) };
        }
        Ok(pointer)
    }
}

// SAFETY: every Python reference in the cache is only touched while the
// GIL is held (the decode calls and the eviction paths), and the cache is
// guarded by its mutex.
unsafe impl Send for StringCache {}

static STRING_CACHE: OnceLock<Mutex<StringCache>> = OnceLock::new();

fn string_cache() -> &'static Mutex<StringCache> {
    STRING_CACHE.get_or_init(|| Mutex::new(StringCache::new()))
}

/// The process's cached Python small integers 0..=256 (the objects
/// `PyLong_FromLongLong` would return anyway, held once so the decoder
/// can answer with an incref instead of a libpython call per number).
const SMALL_INT_LIMIT: usize = 256;

struct SmallInts {
    values: [PyPtr; SMALL_INT_LIMIT + 1],
}

// SAFETY: the cached ints are CPython's own small-int objects (immortal
// for the interpreter's life); the table is read-only after init, under
// the GIL.
unsafe impl Send for SmallInts {}
unsafe impl Sync for SmallInts {}

static SMALL_INTS: OnceLock<SmallInts> = OnceLock::new();

fn small_ints(py: Python<'_>) -> PyResult<&'static SmallInts> {
    if let Some(ints) = SMALL_INTS.get() {
        return Ok(ints);
    }
    let mut values = [ptr::null_mut(); SMALL_INT_LIMIT + 1];
    for (value, slot) in values.iter_mut().enumerate() {
        let pointer = unsafe { ffi::PyLong_FromLongLong(value as i64) };
        if pointer.is_null() {
            for &created in values.iter().take(value) {
                unsafe { ffi::Py_DecRef(created) };
            }
            return Err(PyErr::fetch(py));
        }
        *slot = pointer;
    }
    Ok(SMALL_INTS.get_or_init(|| SmallInts { values }))
}

/// One object shape: the slice of wire key indices in the shared
/// `shape_keys` array.
#[derive(Clone, Copy)]
struct Shape {
    offset: u32,
    arity: u32,
}

/// The decoded wire tables: the Python key and string objects, the
/// shapes, and the shared `shape_keys` pointers. A `WirePlan` owns one
/// reference to every key and string; the decode borrows them for its
/// duration while its `Arc` keeps the plan alive.
struct WirePlan {
    header: Box<[u8]>,
    keys: Vec<PyPtr>,
    strings: Vec<PyPtr>,
    shapes: Vec<Shape>,
    shape_keys: Vec<PyPtr>,
}

// SAFETY: the Python references are only touched (and released) while the
// GIL is held; the plan itself is immutable after construction.
unsafe impl Send for WirePlan {}
unsafe impl Sync for WirePlan {}

impl Drop for WirePlan {
    fn drop(&mut self) {
        for &pointer in self.strings.iter().chain(self.keys.iter()) {
            unsafe { ffi::Py_DecRef(pointer) };
        }
    }
}

/// The bounded cross-call cache of decoded wire tables: the same grammar
/// and document repeat the same key/string/shape table bytes, and the
/// decode reuses the plan (and its already-interned Python strings)
/// instead of re-reading and re-interning every table entry.
const PLAN_CACHE_ENTRIES: usize = 8;

struct PlanCache {
    plans: Vec<Arc<WirePlan>>,
}

static PLAN_CACHE: OnceLock<Mutex<PlanCache>> = OnceLock::new();

fn plan_cache() -> &'static Mutex<PlanCache> {
    PLAN_CACHE.get_or_init(|| Mutex::new(PlanCache { plans: Vec::new() }))
}

#[inline]
fn read_uvarint(bytes: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    let mut value: u64 = 0;
    let mut shift = 0u32;
    loop {
        let byte = *bytes.get(*pos).ok_or("truncated binary wire")?;
        *pos += 1;
        if shift == 63 && byte > 1 {
            return Err("varint overflow");
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
        if shift > 63 {
            return Err("varint overflow");
        }
    }
}

/// Skip over the three wire tables, returning the offset at which the
/// root value encoding starts (the header's end). Validates lengths so a
/// malformed wire is refused before the cache is consulted.
fn scan_tables(bytes: &[u8]) -> Result<usize, &'static str> {
    let mut pos = 0usize;
    for _ in 0..2 {
        let count = read_uvarint(bytes, &mut pos)?;
        if count > (bytes.len() - pos) as u64 {
            return Err("table count exceeds the wire");
        }
        for _ in 0..count {
            let length = read_uvarint(bytes, &mut pos)?;
            if length > (bytes.len() - pos) as u64 {
                return Err("truncated binary wire");
            }
            pos += length as usize;
        }
    }
    let shape_count = read_uvarint(bytes, &mut pos)?;
    if shape_count > (bytes.len() - pos) as u64 {
        return Err("shape table count exceeds the wire");
    }
    for _ in 0..shape_count {
        let arity = read_uvarint(bytes, &mut pos)?;
        if arity > (bytes.len() - pos) as u64 {
            return Err("shape arity exceeds the wire");
        }
        for _ in 0..arity {
            read_uvarint(bytes, &mut pos)?;
        }
    }
    Ok(pos)
}

/// Decode the header bytes into a plan: every key and value string
/// interned through the cross-call string cache (owned references land in
/// the plan), the shapes flattened. Errors drop the partial plan, which
/// releases everything created so far.
fn build_plan(py: Python<'_>, header: &[u8]) -> PyResult<WirePlan> {
    let mut plan = WirePlan {
        header: header.to_vec().into_boxed_slice(),
        keys: Vec::new(),
        strings: Vec::new(),
        shapes: Vec::new(),
        shape_keys: Vec::new(),
    };
    let mut pos = 0usize;
    let map = |message: &'static str| wire_error(py, message);
    let mut cache = string_cache()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for table in 0..2 {
        let count = read_uvarint(header, &mut pos).map_err(map)?;
        if count > (header.len() - pos) as u64 {
            return Err(wire_error(py, "table count exceeds the wire"));
        }
        let count = count as usize;
        if table == 0 {
            plan.keys.reserve(count);
        } else {
            plan.strings.reserve(count);
        }
        for _ in 0..count {
            let length = read_uvarint(header, &mut pos).map_err(map)?;
            if length > (header.len() - pos) as u64 {
                return Err(wire_error(py, "truncated binary wire"));
            }
            let length = length as usize;
            let slice = &header[pos..pos + length];
            pos += length;
            let pointer = cache.intern(py, slice)?;
            if table == 0 {
                plan.keys.push(pointer);
            } else {
                plan.strings.push(pointer);
            }
        }
    }
    drop(cache);
    let shape_count = read_uvarint(header, &mut pos).map_err(map)?;
    if shape_count > (header.len() - pos) as u64 {
        return Err(wire_error(py, "shape table count exceeds the wire"));
    }
    plan.shapes.reserve(shape_count as usize);
    for _ in 0..shape_count {
        let arity = read_uvarint(header, &mut pos).map_err(map)?;
        if arity > (header.len() - pos) as u64 {
            return Err(wire_error(py, "shape arity exceeds the wire"));
        }
        let offset = plan.shape_keys.len();
        if offset + arity as usize > u32::MAX as usize {
            return Err(wire_error(py, "shape table too large"));
        }
        plan.shape_keys.reserve(arity as usize);
        for _ in 0..arity {
            let key_index = read_uvarint(header, &mut pos).map_err(map)?;
            let key = match plan.keys.get(key_index as usize) {
                Some(&pointer) => pointer,
                None => return Err(wire_error(py, "key index out of range")),
            };
            plan.shape_keys.push(key);
        }
        plan.shapes.push(Shape {
            offset: offset as u32,
            arity: arity as u32,
        });
    }
    if pos != header.len() {
        return Err(wire_error(py, "trailing bytes after the tables"));
    }
    Ok(plan)
}

/// The plan for `header`: a cache hit (same table bytes) reuses the
/// decoded tables; a miss builds, caches (bounded) and returns it.
fn lookup_plan(py: Python<'_>, header: &[u8]) -> PyResult<Arc<WirePlan>> {
    {
        let guard = plan_cache()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(plan) = guard
            .plans
            .iter()
            .find(|plan| plan.header.as_ref() == header)
        {
            return Ok(Arc::clone(plan));
        }
    }
    let plan = Arc::new(build_plan(py, header)?);
    let mut guard = plan_cache()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if guard.plans.len() >= PLAN_CACHE_ENTRIES {
        guard.plans.remove(0);
    }
    guard.plans.push(Arc::clone(&plan));
    Ok(plan)
}

/// The engine's binary shaped-tree wire decoded straight into Python
/// objects: one pass over the typed value tokens against the cached
/// tables. Anything malformed raises `ParsanolError`, exactly as the
/// JSON reader does.
struct BinaryReader<'a, 'py> {
    py: Python<'py>,
    bytes: &'a [u8],
    pos: usize,
    none: PyPtr,
    small: &'static SmallInts,
    plan: Arc<WirePlan>,
}

impl<'a, 'py> BinaryReader<'a, 'py> {
    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    #[inline]
    fn byte(&mut self) -> PyResult<u8> {
        match self.bytes.get(self.pos) {
            Some(&byte) => {
                self.pos += 1;
                Ok(byte)
            }
            None => Err(wire_error(self.py, "truncated binary wire")),
        }
    }

    #[inline]
    fn uvarint(&mut self) -> PyResult<u64> {
        match read_uvarint(self.bytes, &mut self.pos) {
            Ok(value) => Ok(value),
            Err(message) => Err(wire_error(self.py, message)),
        }
    }

    #[inline]
    fn index(&mut self, what: &str) -> PyResult<usize> {
        let value = self.uvarint()?;
        usize::try_from(value).map_err(|_| wire_error(self.py, &format!("invalid {what} index")))
    }

    #[inline]
    fn take(&mut self, length: usize) -> PyResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(length)
            .ok_or_else(|| wire_error(self.py, "truncated binary wire"))?;
        if end > self.bytes.len() {
            return Err(wire_error(self.py, "truncated binary wire"));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn value(&mut self, depth: usize) -> PyResult<PyPtr> {
        if depth > MAX_WIRE_DEPTH {
            return Err(wire_error(self.py, "nesting too deep"));
        }
        let py = self.py;
        let tag = self.byte()?;
        match tag {
            WIRE_NULL => {
                unsafe { ffi::Py_IncRef(self.none) };
                Ok(self.none)
            }
            WIRE_FALSE => owned_pointer(py, unsafe { ffi::PyBool_FromLong(0) }),
            WIRE_TRUE => owned_pointer(py, unsafe { ffi::PyBool_FromLong(1) }),
            WIRE_INT => {
                let raw = self.uvarint()?;
                let signed = ((raw >> 1) as i64) ^ -((raw & 1) as i64);
                if (0..=SMALL_INT_LIMIT as i64).contains(&signed) {
                    let pointer = self.small.values[signed as usize];
                    unsafe { ffi::Py_IncRef(pointer) };
                    return Ok(pointer);
                }
                owned_pointer(py, unsafe { ffi::PyLong_FromLongLong(signed) })
            }
            WIRE_UINT => {
                let raw = self.uvarint()?;
                owned_pointer(py, unsafe { ffi::PyLong_FromUnsignedLongLong(raw) })
            }
            WIRE_FLOAT => {
                let slice = self.take(8)?;
                let mut word = [0u8; 8];
                word.copy_from_slice(slice);
                owned_pointer(py, unsafe {
                    ffi::PyFloat_FromDouble(f64::from_le_bytes(word))
                })
            }
            WIRE_STRING => {
                let index = self.index("string")?;
                match self.plan.strings.get(index) {
                    Some(&pointer) => {
                        unsafe { ffi::Py_IncRef(pointer) };
                        Ok(pointer)
                    }
                    None => Err(wire_error(py, "string index out of range")),
                }
            }
            WIRE_ARRAY => self.array(depth),
            WIRE_OBJECT => self.object(depth),
            _ => Err(wire_error(py, "unknown value tag")),
        }
    }

    fn array(&mut self, depth: usize) -> PyResult<PyPtr> {
        let py = self.py;
        let length = self.index("array")?;
        if length > self.remaining() {
            return Err(wire_error(py, "array length exceeds the wire"));
        }
        let list = owned_pointer(py, unsafe { ffi::PyList_New(length as ffi::Py_ssize_t) })?;
        for position in 0..length {
            let value = match self.value(depth + 1) {
                Ok(value) => value,
                Err(error) => {
                    unsafe { ffi::Py_DecRef(list) };
                    return Err(error);
                }
            };
            // PyList_SetItem steals the reference.
            unsafe { ffi::PyList_SetItem(list, position as ffi::Py_ssize_t, value) };
        }
        Ok(list)
    }

    fn object(&mut self, depth: usize) -> PyResult<PyPtr> {
        let py = self.py;
        let shape_id = self.index("shape")?;
        let shape = match self.plan.shapes.get(shape_id) {
            Some(shape) => *shape,
            None => return Err(wire_error(py, "shape index out of range")),
        };
        let dict = owned_pointer(py, unsafe { ffi::PyDict_New() })?;
        let start = shape.offset as usize;
        for position in 0..shape.arity as usize {
            let value = match self.value(depth + 1) {
                Ok(value) => value,
                Err(error) => {
                    unsafe { ffi::Py_DecRef(dict) };
                    return Err(error);
                }
            };
            let key = self.plan.shape_keys[start + position];
            let status = unsafe { ffi::PyDict_SetItem(dict, key, value) };
            unsafe { ffi::Py_DecRef(value) };
            if status != 0 {
                let error = PyErr::fetch(py);
                unsafe { ffi::Py_DecRef(dict) };
                return Err(error);
            }
        }
        Ok(dict)
    }
}

/// Deserialize the engine's binary shaped-tree wire straight into Python
/// objects.
fn binary_wire_to_py<'py>(py: Python<'py>, wire: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    if wire.len() < BINARY_WIRE_MAGIC.len()
        || &wire[..BINARY_WIRE_MAGIC.len()] != BINARY_WIRE_MAGIC
    {
        return Err(wire_error(py, "not a PSW1 wire"));
    }
    let body = &wire[BINARY_WIRE_MAGIC.len()..];
    let value_start = scan_tables(body).map_err(|message| wire_error(py, message))?;
    let plan = lookup_plan(py, &body[..value_start])?;
    let small = small_ints(py)?;
    let none_object: Py<PyAny> = py.None();
    let mut reader = BinaryReader {
        py,
        bytes: &body[value_start..],
        pos: 0,
        none: none_object.as_ptr(),
        small,
        plan,
    };
    let pointer = reader.value(0)?;
    if reader.pos != reader.bytes.len() {
        unsafe { ffi::Py_DecRef(pointer) };
        return Err(wire_error(py, "trailing bytes after the value"));
    }
    // SAFETY: a non-null pointer from the ffi constructors is an owned
    // Python reference; the plan outlives the returned tree's references
    // (the dicts hold their own references to the key strings).
    Ok(unsafe { Bound::from_owned_ptr(py, pointer) })
}

/// Owned engine binary buffer (`parsanol_parg_binary_free` on drop).
struct EngineBytes {
    pointer: *mut u8,
    length: usize,
}

impl Drop for EngineBytes {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe { parsanol_parg_binary_free(self.pointer, self.length) };
        }
    }
}

/// The prepared parse through the engine's binary shaped-tree door
/// (`parsanol_parg_parse_prepared_binary`, or the one-shot
/// `parsanol_parg_parse_binary` for a grammar the prepared entry refused):
/// None on rejection, the shaped tree as Python objects on success.
fn parse_prepared_binary<'py>(
    py: Python<'py>,
    prepared: &Arc<PreparedGrammar>,
    input_pointer: *const c_char,
) -> PyResult<Option<Py<PyAny>>> {
    let engine = prepared.clone();
    let input_address = input_pointer as usize;
    let (output_address, length) = py.detach(move || unsafe {
        let input = input_address as *const c_char;
        let mut length: usize = 0;
        let pointer = if engine.handle != 0 {
            parsanol_parg_parse_prepared_binary(
                engine.handle as *const c_void,
                input,
                &mut length,
            )
        } else {
            let grammar = engine
                .one_shot
                .as_ref()
                .expect("one-shot grammar text")
                .as_ptr();
            parsanol_parg_parse_binary(grammar, input, &mut length)
        };
        (pointer as usize, length)
    });
    if output_address == 0 {
        return Ok(None);
    }
    let owned = EngineBytes {
        pointer: output_address as *mut u8,
        length,
    };
    let wire = unsafe { std::slice::from_raw_parts(owned.pointer, owned.length) };
    let value = binary_wire_to_py(py, wire)?;
    Ok(Some(value.unbind()))
}

// ---------------------------------------------------------------------------
// Packed artifacts (format v2): the engine's own packed-artifact handles
// ---------------------------------------------------------------------------

/// An owned engine `PargArtifact` handle (`parsanol_parg_artifact_load`),
/// kept alive by reference count across detached engine calls.
struct ArtifactHandle(usize);

// SAFETY: the engine's artifact handle is immutable after load and may be
// shared across threads (the engine's error channel is thread-local).
unsafe impl Send for ArtifactHandle {}
unsafe impl Sync for ArtifactHandle {}

impl Drop for ArtifactHandle {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe { parsanol_parg_artifact_free(self.0 as *mut c_void) };
        }
    }
}

/// An owned prepared entry of a packed artifact
/// (`parsanol_parg_artifact_prepare`).
struct EntryHandle(usize);

// SAFETY: like `PreparedGrammar`, immutable after preparation.
unsafe impl Send for EntryHandle {}
unsafe impl Sync for EntryHandle {}

impl Drop for EntryHandle {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe { parsanol_parg_grammar_free(self.0 as *mut c_void) };
        }
    }
}

struct PackedState {
    artifact: Arc<ArtifactHandle>,
    entries: Mutex<HashMap<String, Arc<EntryHandle>>>,
}

/// A loaded packed artifact (format v2) in the extension's own engine
/// copy. Entry grammars decode once on first use (the engine's own
/// `parsanol_parg_artifact_prepare`) and each parse answers the same
/// shaped-tree wire the ctypes path answers.
#[pyclass(module = "parsanol._native")]
struct PackedArtifact {
    state: Mutex<Option<Arc<PackedState>>>,
}

#[pymethods]
impl PackedArtifact {
    /// Load a packed artifact from its bytes (the engine verifies the
    /// digest and the envelope checks; the Python load already did).
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &Bound<'_, PyBytes>) -> PyResult<Self> {
        let (pointer, length) = bytes_view(py, data)?;
        let address = pointer as usize;
        let loaded = py.detach(move || unsafe {
            parsanol_parg_artifact_load(address as *const u8, length) as usize
        });
        if loaded == 0 {
            let message = unsafe { engine_last_error() };
            let message = if message.is_empty() {
                "the engine refused the packed artifact".to_string()
            } else {
                message
            };
            return Err(raise_parsanol(py, message));
        }
        Ok(PackedArtifact {
            state: Mutex::new(Some(Arc::new(PackedState {
                artifact: Arc::new(ArtifactHandle(loaded)),
                entries: Mutex::new(HashMap::new()),
            }))),
        })
    }

    /// Parse `entry` over `input_text`: the shaped tree as Python objects,
    /// or None on a rejection (the caller reads the failure wire through
    /// the ctypes path, exactly like the JSON path).
    fn parse_shape<'py>(
        &self,
        py: Python<'py>,
        entry: &Bound<'py, PyString>,
        input_text: &Bound<'py, PyString>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let state = {
            let guard = self.state.lock().unwrap_or_else(|error| error.into_inner());
            match guard.as_ref() {
                Some(state) => state.clone(),
                None => return Err(raise_parsanol(py, "packed artifact closed".into())),
            }
        };
        let entry_cstring = cstring_from_str(py, entry)?;
        let input_cstring = cstring_from_str(py, input_text)?;
        let entry_name = entry_cstring
            .to_str()
            .map_err(|_| raise_parsanol(py, "entry name is not valid UTF-8".into()))?
            .to_string();
        let prepared = {
            let existing = {
                let entries = state
                    .entries
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                entries.get(&entry_name).cloned()
            };
            match existing {
                Some(handle) => handle,
                None => {
                    let artifact_address = state.artifact.0;
                    let entry_address = entry_cstring.as_ptr() as usize;
                    let raw = py.detach(move || unsafe {
                        parsanol_parg_artifact_prepare(
                            artifact_address as *const c_void,
                            entry_address as *const c_char,
                        ) as usize
                    });
                    if raw == 0 {
                        let message = unsafe { engine_last_error() };
                        let message = if message.is_empty() {
                            format!("unknown entry {entry_name:?}")
                        } else {
                            message
                        };
                        return Err(raise_parsanol(py, message));
                    }
                    let handle = Arc::new(EntryHandle(raw));
                    let mut entries = state
                        .entries
                        .lock()
                        .unwrap_or_else(|error| error.into_inner());
                    entries.entry(entry_name).or_insert(handle).clone()
                }
            }
        };
        // `prepared` and `state` keep the entry handle and the artifact
        // alive across the detached engine call even if close() runs on
        // another thread meanwhile.
        let prepared_address = prepared.0;
        let input_address = input_cstring.as_ptr() as usize;
        let (output_address, length) = py.detach(move || unsafe {
            let mut length: usize = 0;
            let pointer = parsanol_parg_parse_prepared_binary(
                prepared_address as *const c_void,
                input_address as *const c_char,
                &mut length,
            );
            (pointer as usize, length)
        });
        if output_address == 0 {
            return Ok(None);
        }
        let owned = EngineBytes {
            pointer: output_address as *mut u8,
            length,
        };
        let wire = unsafe { std::slice::from_raw_parts(owned.pointer, owned.length) };
        let value = binary_wire_to_py(py, wire)?;
        Ok(Some(value.unbind()))
    }

    /// Release the loaded artifact and its prepared entry handles.
    fn close(&self, py: Python<'_>) {
        let taken = {
            let mut guard = self.state.lock().unwrap_or_else(|error| error.into_inner());
            guard.take()
        };
        if let Some(state) = taken {
            py.detach(move || drop(state));
        }
    }
}

// ---------------------------------------------------------------------------
// Mask session
// ---------------------------------------------------------------------------

struct MaskInner {
    raw: usize,
    wire_len: usize,
}

/// A constrained-decoding mask session over one artifact entry and
/// vocabulary. Holds the engine handle; stepped with [`step`].
#[pyclass(module = "parsanol._native")]
struct MaskSession {
    inner: Mutex<MaskInner>,
}

fn open_mask_session<'py>(
    py: Python<'py>,
    artifact_json: &Bound<'py, PyString>,
    entry: Option<&Bound<'py, PyString>>,
    vocab_json: Option<&Bound<'py, PyString>>,
    wire_len: Option<usize>,
) -> PyResult<MaskSession> {
    let artifact = cstring_from_str(py, artifact_json)?;
    let entry = match entry {
        Some(text) => Some(cstring_from_str(py, text)?),
        None => None,
    };
    let vocab = match vocab_json {
        Some(text) => Some(cstring_from_str(py, text)?),
        None => None,
    };
    // Opening decodes the artifact and builds the token trie: seconds at
    // 128k tokens, so the GIL is released for the whole call (ctypes did
    // the same).
    let raw = py.detach(move || {
        let entry_pointer = entry.as_ref().map_or(ptr::null(), |text| text.as_ptr());
        let vocab_pointer = vocab.as_ref().map_or(ptr::null(), |text| text.as_ptr());
        unsafe { parsanol_mask_open(artifact.as_ptr(), entry_pointer, vocab_pointer) as usize }
    });
    if raw == 0 {
        let message = unsafe { engine_last_error() };
        let message = if message.is_empty() {
            "mask handle unavailable".to_string()
        } else {
            message
        };
        return Err(raise_parsanol(py, message));
    }
    Ok(MaskSession {
        inner: Mutex::new(MaskInner {
            raw,
            wire_len: wire_len.unwrap_or(0),
        }),
    })
}

fn mask_step_error(py: Python<'_>, rc: c_int) -> PyErr {
    let message = unsafe { engine_last_error() };
    let message = if message.is_empty() {
        format!("mask step failed (rc={rc})")
    } else {
        message
    };
    raise_parsanol(py, message)
}

impl MaskSession {
    fn step_with_hint<'py>(
        &self,
        py: Python<'py>,
        prefix: &Bound<'py, PyAny>,
        wire_len: Option<usize>,
        advance: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        // The prefix (or, on the advance path, the chosen token) as bytes: a
        // str is UTF-8 encoded (the same strict encode the ctypes path
        // does), bytes are borrowed in place.
        let mut _encoded: Option<Bound<'py, PyBytes>> = None;
        let (text_pointer, text_length): (*const c_char, usize) =
            if let Ok(text) = prefix.cast::<PyString>() {
                let bytes = utf8_bytes(py, text)?;
                let (pointer, length) = bytes_view(py, &bytes)?;
                _encoded = Some(bytes);
                (pointer as *const c_char, length)
            } else if let Ok(bytes) = prefix.cast::<PyBytes>() {
                let (pointer, length) = bytes_view(py, bytes)?;
                (pointer as *const c_char, length)
            } else {
                return Err(PyTypeError::new_err(if advance {
                    "token must be str or bytes"
                } else {
                    "prefix must be str or bytes"
                }));
            };

        let mut guard = self.inner.lock().unwrap_or_else(|error| error.into_inner());
        if guard.raw == 0 {
            return Err(raise_parsanol(py, "null mask handle or out pointer".into()));
        }
        if let Some(hint) = wire_len {
            guard.wire_len = hint;
        }
        let raw = guard.raw;
        let mut out_len: usize = 0;
        if guard.wire_len == 0 {
            // Size the wire once (the wire length is fixed per session: the
            // session's trie word count); a wrong hint retries below. On the
            // advance path a zero-capacity call only reports the length and
            // does not move the prefix (rs#1168).
            let rc = unsafe {
                mask_call(
                    advance,
                    raw as *const c_void,
                    text_pointer,
                    text_length,
                    ptr::null_mut(),
                    0,
                    &mut out_len,
                )
            };
            if rc != 0 && rc != BUFFER_TOO_SMALL {
                return Err(mask_step_error(py, rc));
            }
            guard.wire_len = out_len;
        }
        let mut capacity = guard.wire_len;
        for _ in 0..3 {
            let mut written: usize = 0;
            // The wire buffer is `PyBytes_FromStringAndSize(NULL, n)`: the C
            // API leaves those bytes uninitialised and the engine zeroes and
            // fills the wire in place — no second zero-fill of the buffer
            // (rs#1168; `PyBytes::new_with` zeroed it before the engine did).
            let pointer =
                unsafe { ffi::PyBytes_FromStringAndSize(ptr::null(), capacity as ffi::Py_ssize_t) };
            if pointer.is_null() {
                return Err(PyErr::fetch(py));
            }
            // SAFETY: a fresh owned reference to a bytes object of `capacity`
            // bytes; the engine writes the whole wire (or the iteration is
            // dropped on a short/unstable answer, never exposed to Python).
            let bytes: Bound<'py, PyBytes> =
                unsafe { Bound::from_owned_ptr(py, pointer).cast_into_unchecked::<PyBytes>() };
            let buffer = unsafe { ffi::PyBytes_AsString(pointer) } as *mut u8;
            let rc = unsafe {
                mask_call(
                    advance,
                    raw as *const c_void,
                    text_pointer,
                    text_length,
                    buffer,
                    capacity,
                    &mut written,
                )
            };
            if rc == 0 && written == capacity {
                guard.wire_len = capacity;
                return Ok(bytes);
            }
            if rc == 0 || rc == BUFFER_TOO_SMALL {
                if written == capacity {
                    break;
                }
                capacity = written;
                guard.wire_len = written;
                drop(bytes);
                continue;
            }
            return Err(mask_step_error(py, rc));
        }
        Err(raise_parsanol(py, "mask step failed: unstable wire length".into()))
    }
}

/// One engine call: the whole-prefix step (`step_into`), or the incremental
/// token advance (`advance_into`, rs#1168).
#[inline]
unsafe fn mask_call(
    advance: bool,
    mask: *const c_void,
    text: *const c_char,
    len: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> c_int {
    if advance {
        unsafe { parsanol_mask_advance_into(mask, text, len, out_buf, out_cap, out_len) }
    } else {
        unsafe { parsanol_mask_step_into(mask, text, len, out_buf, out_cap, out_len) }
    }
}

#[pymethods]
impl MaskSession {
    /// Open a mask session over an artifact entry and vocabulary wire.
    /// (`_ffi.mask_open` passes a wire-length hint through the module
    /// function below; this entry sizes the wire on the first step.)
    #[staticmethod]
    #[pyo3(signature = (artifact_json, entry=None, vocab_json=None))]
    fn open<'py>(
        py: Python<'py>,
        artifact_json: &Bound<'py, PyString>,
        entry: Option<&Bound<'py, PyString>>,
        vocab_json: Option<&Bound<'py, PyString>>,
    ) -> PyResult<MaskSession> {
        open_mask_session(py, artifact_json, entry, vocab_json, None)
    }

    /// The next-step token bitmask at `prefix` (str or UTF-8 bytes), in the
    /// llguidance wire format, as Python `bytes`.
    fn step<'py>(
        &self,
        py: Python<'py>,
        prefix: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.step_with_hint(py, prefix, None, false)
    }

    /// Append the chosen token's text to the session's own prefix and return
    /// the next-step mask at the extended prefix — the same wire as
    /// `step(previous_prefix + token)`, with only the token touched per step
    /// (rs#1168: flat in the prefix length).
    fn advance<'py>(
        &self,
        py: Python<'py>,
        token: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.step_with_hint(py, token, None, true)
    }

    /// Release the engine session. Idempotent.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let raw = {
            let mut guard = self.inner.lock().unwrap_or_else(|error| error.into_inner());
            std::mem::replace(&mut guard.raw, 0)
        };
        if raw != 0 {
            py.detach(move || unsafe { parsanol_mask_free(raw as *mut c_void) });
        }
        Ok(())
    }
}

impl Drop for MaskSession {
    fn drop(&mut self) {
        let raw = {
            let mut guard = self.inner.lock().unwrap_or_else(|error| error.into_inner());
            std::mem::replace(&mut guard.raw, 0)
        };
        if raw != 0 {
            unsafe { parsanol_mask_free(raw as *mut c_void) };
        }
    }
}

/// Open a mask session: thin wrapper over [`MaskSession::open`].
#[pyfunction]
#[pyo3(signature = (artifact_json, entry=None, vocab_json=None, wire_len=None))]
fn mask_open<'py>(
    py: Python<'py>,
    artifact_json: &Bound<'py, PyString>,
    entry: Option<&Bound<'py, PyString>>,
    vocab_json: Option<&Bound<'py, PyString>>,
    wire_len: Option<usize>,
) -> PyResult<MaskSession> {
    open_mask_session(py, artifact_json, entry, vocab_json, wire_len)
}

/// Step a mask session: thin wrapper over [`MaskSession::step`].
#[pyfunction]
fn mask_step<'py>(
    py: Python<'py>,
    session: &Bound<'py, MaskSession>,
    prefix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    session.borrow().step_with_hint(py, prefix, None, false)
}

/// Advance a mask session by one chosen token: thin wrapper over
/// [`MaskSession::advance`] (rs#1168).
#[pyfunction]
fn mask_advance<'py>(
    py: Python<'py>,
    session: &Bound<'py, MaskSession>,
    token: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    session.borrow().step_with_hint(py, token, None, true)
}

/// Hand a handle the extension does not own (the cdylib's opaque pointer
/// integer, on the ctypes path) back to the Python fallback
/// `parsanol._ffi.<name>` — the slow path only.
fn call_ctypes_fallback<'py>(
    py: Python<'py>,
    name: &str,
    handle: &Bound<'py, PyAny>,
    text: &Bound<'py, PyAny>,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let module = py.import("parsanol._ffi")?;
    let fallback = module.getattr(name)?;
    let kwargs = pyo3::types::PyDict::new(py);
    if let Some(ctx) = context {
        kwargs.set_item("context", ctx)?;
    }
    let out = fallback.call((handle, text), Some(&kwargs))?;
    Ok(out.unbind())
}

/// `_ffi.mask_step` as the official callers see it (rs#1168): a compiled
/// `MaskSession` steps here in one vectorcall — no Python wrapper frame and
/// no per-step handle-type lookup in Python — and any other handle is handed
/// to `parsanol._ffi._mask_step_ctypes` unchanged.
///
/// The next-step token bitmask at `prefix` (the consumed text so far), in
/// the llguidance wire format: bit i of word i/32 (packed little-endian u32
/// words) = token i allowed, as Python `bytes`.
#[pyfunction]
#[pyo3(signature = (handle, prefix, *, context=None))]
fn mask_step_dispatch<'py>(
    py: Python<'py>,
    handle: &Bound<'py, PyAny>,
    prefix: &Bound<'py, PyAny>,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(session) = handle.cast::<MaskSession>() {
        let out = session.borrow().step_with_hint(py, prefix, None, false)?;
        return Ok(out.into_any().unbind());
    }
    call_ctypes_fallback(py, "_mask_step_ctypes", handle, prefix, context)
}

/// `_ffi.mask_advance` as the official callers see it (rs#1168) — the
/// [`mask_step_dispatch`] shape for the incremental token step.
///
/// Append the chosen token's text to the session's own prefix and return the
/// next-step token bitmask at the extended prefix, as Python `bytes`.
#[pyfunction]
#[pyo3(signature = (handle, token, *, context=None))]
fn mask_advance_dispatch<'py>(
    py: Python<'py>,
    handle: &Bound<'py, PyAny>,
    token: &Bound<'py, PyAny>,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(session) = handle.cast::<MaskSession>() {
        let out = session.borrow().step_with_hint(py, token, None, true)?;
        return Ok(out.into_any().unbind());
    }
    call_ctypes_fallback(py, "_mask_advance_ctypes", handle, token, context)
}

/// Release a mask session: thin wrapper over [`MaskSession::close`].
#[pyfunction]
fn mask_free<'py>(py: Python<'py>, session: &Bound<'py, MaskSession>) -> PyResult<()> {
    session.borrow().close(py)
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("NativeError", py.get_type::<NativeError>())?;
    module.add_class::<MaskSession>()?;
    module.add_class::<PackedArtifact>()?;
    module.add_function(wrap_pyfunction!(parse_shaped, module)?)?;
    module.add_function(wrap_pyfunction!(parse_shaped_json, module)?)?;
    module.add_function(wrap_pyfunction!(mask_open, module)?)?;
    module.add_function(wrap_pyfunction!(mask_step, module)?)?;
    module.add_function(wrap_pyfunction!(mask_advance, module)?)?;
    module.add_function(wrap_pyfunction!(mask_step_dispatch, module)?)?;
    module.add_function(wrap_pyfunction!(mask_advance_dispatch, module)?)?;
    module.add_function(wrap_pyfunction!(mask_free, module)?)?;
    module.add_function(wrap_pyfunction!(engine_version, module)?)?;
    module.add_function(wrap_pyfunction!(shutdown_parser_worker, module)?)?;
    // Join the engine's reusable parser worker at finalization, while the
    // extension image is still mapped (the Windows DLL-unload guard).
    unsafe {
        ffi::Py_AtExit(Some(shutdown_worker_at_exit));
    }
    Ok(())
}
