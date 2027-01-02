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
//! * [`MaskSession`] — the engine's constrained-decoding mask session,
//!   owning the engine's `SessionOracle` and calling its Rust step entries
//!   directly into the Python `bytes` buffer: no ctypes, no per-call
//!   argtypes, no intermediate buffer, no C ABI wrapper or engine mutex in
//!   the step path.
//! * [`VmSession`] — the engine's edit-aware bytecode-VM parse session
//!   (`parsanol::VmSession`, rs#1155): edits re-parse only the changed
//!   region and return the shaped tree a fresh parse produces, with the
//!   shape pass through the engine's own incremental `VmSession::normalize`
//!   (`NormalizeCache`, rs#1169; canonical key interning and last-wins
//!   sibling merge, rs#1188) incremental over the changed containers.
//!
//! All engine calls go through the `parsanol` rlib linked into this
//! extension. The ctypes cdylib path in `parsanol._ffi` remains the
//! fallback (pure sdist, unsupported platform, an engine version other
//! than the linked one, or an explicit `NativeContext` pinned to another
//! library).
//!
//! # Free-threaded CPython (py#183)
//!
//! The module declares `gil_used = false` (PyO3's default since 0.28,
//! stated explicitly) and is built for the free-threaded ABI when the
//! interpreter is a free-threaded one (PyO3 ignores the `abi3` feature
//! there): CPython 3.14t imports it without re-enabling the GIL. The
//! extension's own `unsafe` code was audited for that mode: the shared
//! caches are locked, every blocking lock acquisition detaches from the
//! interpreter (`MutexExt::lock_py_attached`), and the engine calls that
//! do the real work run detached (`Python::detach`) — so separate parse
//! and mask sessions run in parallel; concurrent calls on ONE session
//! serialize on its lock (the engine's mask oracle and VM session are
//! stateful; per-thread sessions are the scaling unit).

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use parking_lot::Mutex;
use parsanol::constrain::{MaskWireUpdate, SessionOracle, Token};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyAny, PyBytes, PyDict, PyString};

use parsanol::portable::{compile_bytecode, Edit, Grammar, Program};
use parsanol::{AstArena, AstNode, VmSession as EngineVmSession};
use pyo3::Borrowed;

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
    fn parsanol_c_last_error() -> *const c_char;
    fn parsanol_version() -> *const c_char;
}

create_exception!(_native, NativeError, PyException);

// Raised by the mask-open vocabulary fast path when the list is outside
// its shape (an item that is not a 2-tuple, a non-`str` text, a string the
// running interpreter cannot hand out as UTF-8): `_ffi.mask_open` catches
// it and re-runs the wire path, whose behavior is unchanged for every
// other input (rs#1206).
create_exception!(_native, VocabFallback, PyException);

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

/// `PyUnicode_AsUTF8AndSize` joined the stable ABI in CPython 3.10, so an
/// abi3-py39 wheel cannot link it directly. It is resolved once at runtime
/// (dlsym on Unix, `python3.dll` on Windows) and, when the running
/// interpreter exports it, yields the string's UTF-8 bytes without the
/// per-call `PyUnicode_AsUTF8String` allocation; Python 3.9 (or any
/// runtime without the export) takes the copy path.
type Utf8AndSize =
    unsafe extern "C" fn(unicode: *mut ffi::PyObject, size: *mut ffi::Py_ssize_t) -> *const c_char;

#[cfg(unix)]
fn resolve_utf8_and_size() -> Option<Utf8AndSize> {
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    // RTLD_DEFAULT: the process-global symbol scope (-2 on macOS, NULL on
    // ELF platforms).
    #[cfg(target_os = "macos")]
    let default_scope: *mut c_void = -2isize as *mut c_void;
    #[cfg(not(target_os = "macos"))]
    let default_scope: *mut c_void = ptr::null_mut();
    let symbol = unsafe { dlsym(default_scope, c"PyUnicode_AsUTF8AndSize".as_ptr()) };
    if symbol.is_null() {
        return None;
    }
    // SAFETY: the symbol CPython exports under that name is the documented
    // `const char *PyUnicode_AsUTF8AndSize(PyObject *, Py_ssize_t *)`.
    Some(unsafe { std::mem::transmute::<*mut c_void, Utf8AndSize>(symbol) })
}

#[cfg(windows)]
fn resolve_utf8_and_size() -> Option<Utf8AndSize> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    let module_name: Vec<u16> = "python3.dll\0".encode_utf16().collect();
    let module = unsafe { GetModuleHandleW(module_name.as_ptr()) };
    if module.is_null() {
        return None;
    }
    let symbol = unsafe { GetProcAddress(module, c"PyUnicode_AsUTF8AndSize".as_ptr()) };
    if symbol.is_null() {
        return None;
    }
    // SAFETY: see the Unix resolver.
    Some(unsafe { std::mem::transmute::<*mut c_void, Utf8AndSize>(symbol) })
}

#[cfg(not(any(unix, windows)))]
fn resolve_utf8_and_size() -> Option<Utf8AndSize> {
    None
}

/// The resolved `PyUnicode_AsUTF8AndSize` (resolved once per process).
fn utf8_and_size() -> Option<Utf8AndSize> {
    static RESOLVED: OnceLock<Option<Utf8AndSize>> = OnceLock::new();
    *RESOLVED.get_or_init(resolve_utf8_and_size)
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
        let guard = cache.lock_py_attached(py);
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

    let mut guard = cache.lock_py_attached(py);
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
    let mut cache = string_cache().lock_py_attached(py);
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
        let guard = plan_cache().lock_py_attached(py);
        if let Some(plan) = guard
            .plans
            .iter()
            .find(|plan| plan.header.as_ref() == header)
        {
            return Ok(Arc::clone(plan));
        }
    }
    let plan = Arc::new(build_plan(py, header)?);
    let mut guard = plan_cache().lock_py_attached(py);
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
            let guard = self.state.lock_py_attached(py);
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
                let entries = state.entries.lock_py_attached(py);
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
                    let mut entries = state.entries.lock_py_attached(py);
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
            let mut guard = self.state.lock_py_attached(py);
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

/// An owned CPython reference to the cached wire `bytes` (rs#1207).
///
/// Kept as a raw pointer rather than a `Py<PyBytes>`: the fastcall step
/// entry holds the GIL without a PyO3 attach guard, so dropping a `Py<T>`
/// there would be deferred to PyO3's reference pool — which only drains on
/// an attach, and the fastcall path never attaches. The fastcall path
/// therefore replaces the reference with a direct `Py_INCREF`/`Py_DECREF`
/// pair under the GIL; `MaskSession::close` and the session's `Drop` do the
/// same under a proper attach.
struct CachedBytes(*mut ffi::PyObject);

// SAFETY: the pointer is an owned CPython reference, only reached through
// the session's `Mutex<MaskInner>` (so never concurrently), and every
// release happens on a thread holding the GIL (`MaskSession::close` and
// `Drop` through `Python::try_attach`).
unsafe impl Send for CachedBytes {}

struct MaskInner {
    /// The engine session (rs#1168 floor): the compiled binding owns the
    /// `SessionOracle` itself and calls the engine's Rust step entries
    /// directly — no C ABI wrapper, no per-step UTF-8 re-validation and
    /// no engine-side mutex in the step path. `None` once closed.
    oracle: Option<SessionOracle>,
    wire_len: usize,
    /// The bytes object of the last wire handed out on the tracked path
    /// (rs#1207): an unchanged mask returns this same immutable object
    /// instead of allocating and zero-filling a fresh vocabulary-sized
    /// buffer. Cleared by any direct-path step.
    last_wire: Option<CachedBytes>,
    /// Whether the session is on the engine's tracked sparse-wire path
    /// (rs#1207). Once the engine reports `Untracked` (its masks spread
    /// past the sparse-tracking limit) the session stays on the direct
    /// path, exactly as the engine does.
    tracked: bool,
}

impl MaskInner {
    /// Release the cached wire reference. Callers hold the GIL.
    #[inline]
    fn clear_cached_wire(&mut self) {
        if let Some(CachedBytes(pointer)) = self.last_wire.take() {
            // SAFETY: `pointer` is an owned reference and the GIL is held.
            unsafe { ffi::Py_DECREF(pointer) };
        }
    }
}

/// A constrained-decoding mask session over one artifact entry and
/// vocabulary. Holds the engine session; stepped with [`step`].
///
/// The engine session lives behind a `parking_lot::Mutex` acquired through
/// `MutexExt::lock_py_attached` (py#183): an uncontended lock is one atomic
/// compare-exchange on the step path, and a contended one detaches from the
/// interpreter while it waits — so concurrent calls on ONE session serialize
/// on a free-threaded build instead of tripping a borrow error, while
/// separate sessions still run in parallel (rs#1168 floor).
#[pyclass(module = "parsanol._native")]
struct MaskSession {
    inner: Mutex<MaskInner>,
}

/// An owned Rust `String` copy of a Python `str` argument (UTF-8 by
/// construction). Interior NUL is refused with the message the C-string
/// argument conversion gave.
fn py_string_owned(py: Python<'_>, text: &Bound<'_, PyString>) -> PyResult<String> {
    let bytes = utf8_bytes(py, text)?;
    let (pointer, length) = bytes_view(py, &bytes)?;
    let raw = unsafe { std::slice::from_raw_parts(pointer as *const u8, length) };
    if raw.contains(&0) {
        return Err(NativeError::new_err("interior NUL in argument"));
    }
    String::from_utf8(raw.to_vec()).map_err(|_| NativeError::new_err("argument is not valid UTF-8"))
}

/// The mask session's vocabulary as the engine's `Token` list, read
/// straight off the Python list of `(id, text)` pairs (rs#1206): the
/// compiled binding's fast path, which skips building and re-parsing the
/// JSON vocabulary wire (at 128k tokens the Python `json.dumps` plus the
/// engine's wire decode cost more than the whole session open).
///
/// The validation and error types are `_ffi._vocab_wire_text`'s: an empty
/// list raises `ValueError`, a non-int (or bool) id `TypeError`, a
/// repeated id `ValueError` naming the id. Any item outside the fast
/// shape raises `VocabFallback`, and `_ffi.mask_open` re-runs the wire
/// path unchanged for it.
fn vocab_list_to_tokens(py: Python<'_>, vocab: &Bound<'_, PyAny>) -> PyResult<Vec<Token>> {
    let list = vocab.as_ptr();
    let length = unsafe { ffi::PyList_Size(list) };
    if length < 0 {
        return Err(PyErr::fetch(py));
    }
    if length == 0 {
        return Err(PyValueError::new_err(
            "vocab must be a non-empty list of (id, text) pairs",
        ));
    }
    let utf8 = utf8_and_size();
    let mut tokens: Vec<Token> = Vec::with_capacity(length as usize);
    let mut strictly_increasing = true;
    let mut previous: Option<u64> = None;
    for index in 0..length {
        let item = unsafe { ffi::PyList_GetItem(list, index) };
        if item.is_null() {
            return Err(PyErr::fetch(py));
        }
        // The pair shape `(id, text)` is a 2-tuple; anything else unpacks
        // through Python in the wire path (its errors stay Python's).
        if unsafe { ffi::PyTuple_Check(item) } == 0 || unsafe { ffi::PyTuple_Size(item) } != 2 {
            return Err(VocabFallback::new_err("vocab item is not a 2-tuple"));
        }
        let id_object = unsafe { ffi::PyTuple_GetItem(item, 0) };
        let text_object = unsafe { ffi::PyTuple_GetItem(item, 1) };
        if id_object.is_null() || text_object.is_null() {
            return Err(PyErr::fetch(py));
        }
        if unsafe { ffi::PyBool_Check(id_object) } != 0
            || unsafe { ffi::PyLong_Check(id_object) } == 0
        {
            return Err(PyTypeError::new_err("vocab ids must be ints"));
        }
        let id = unsafe { ffi::PyLong_AsUnsignedLongLong(id_object) };
        if id == u64::MAX && !unsafe { ffi::PyErr_Occurred() }.is_null() {
            unsafe { ffi::PyErr_Clear() };
            // Negative or beyond u64: the engine's wire decode refuses it
            // with the same message.
            return Err(raise_parsanol(
                py,
                format!("vocabulary[{index}] lacks a u64 \"id\""),
            ));
        }
        if unsafe { ffi::PyUnicode_Check(text_object) } == 0 {
            return Err(VocabFallback::new_err("vocab text is not a str"));
        }
        let Some(as_utf8) = utf8 else {
            return Err(VocabFallback::new_err("no PyUnicode_AsUTF8AndSize"));
        };
        let mut size: ffi::Py_ssize_t = 0;
        let pointer = unsafe { as_utf8(text_object, &mut size) };
        if pointer.is_null() {
            unsafe { ffi::PyErr_Clear() };
            return Err(VocabFallback::new_err("vocab text is not UTF-8 encodable"));
        }
        // SAFETY: `PyUnicode_AsUTF8AndSize` returns UTF-8, and the buffer
        // belongs to `text_object`, alive for the whole call.
        let raw = unsafe { std::slice::from_raw_parts(pointer as *const u8, size as usize) };
        let Ok(text) = std::str::from_utf8(raw) else {
            return Err(VocabFallback::new_err("vocab text is not UTF-8"));
        };
        if let Some(prev) = previous {
            if id <= prev {
                strictly_increasing = false;
            }
        }
        previous = Some(id);
        tokens.push(Token {
            id,
            text: text.to_owned(),
        });
    }
    // A strictly increasing id run is sorted and duplicate-free already;
    // anything else takes the wire path's two passes: refuse the first
    // repeated id (input order, as the Python validation did), else sort.
    if !strictly_increasing {
        let mut seen = std::collections::HashSet::with_capacity(tokens.len());
        for token in &tokens {
            if !seen.insert(token.id) {
                return Err(PyValueError::new_err(format!(
                    "duplicate token id {} in vocab",
                    token.id
                )));
            }
        }
        tokens.sort_by_key(|token| token.id);
    }
    Ok(tokens)
}

/// The vocabulary `_native.mask_open` takes: the JSON wire (a `str`; the
/// C ABI's vocabulary format, `None` derives the artifact's terminals) or
/// the Python list of `(id, text)` pairs (rs#1206).
enum SessionVocab {
    Wire(Option<String>),
    Tokens(Vec<Token>),
}

fn open_mask_session<'py>(
    py: Python<'py>,
    artifact_json: &Bound<'py, PyString>,
    entry: Option<&Bound<'py, PyString>>,
    vocab: Option<&Bound<'py, PyAny>>,
    _wire_len: Option<usize>,
) -> PyResult<MaskSession> {
    let artifact = py_string_owned(py, artifact_json)?;
    let entry = match entry {
        Some(text) => Some(py_string_owned(py, text)?),
        None => None,
    };
    let vocab = match vocab {
        None => SessionVocab::Wire(None),
        Some(obj) => {
            if let Ok(text) = obj.cast::<PyString>() {
                SessionVocab::Wire(Some(py_string_owned(py, text)?))
            } else if unsafe { ffi::PyList_Check(obj.as_ptr()) } != 0 {
                SessionVocab::Tokens(vocab_list_to_tokens(py, obj)?)
            } else {
                return Err(PyTypeError::new_err(
                    "vocab must be a JSON wire str or a list of (id, text) pairs",
                ));
            }
        }
    };
    // Opening decodes the artifact and builds the token trie: seconds at
    // 128k tokens, so the GIL is released for the whole call (ctypes did
    // the same).
    let oracle = match vocab {
        SessionVocab::Wire(text) => py.detach(move || {
            SessionOracle::open_wire(&artifact, entry.as_deref(), text.as_deref())
        }),
        SessionVocab::Tokens(tokens) => py.detach(move || {
            SessionOracle::open_with_vocab(&artifact, entry.as_deref(), tokens)
        }),
    };
    let oracle = oracle.map_err(|message| raise_parsanol(py, message))?;
    // The wire length is a property of the opened session's trie (one u32
    // word per 32 token ids up to the largest id): exact for every
    // vocabulary, derived or given (rs#1206: no hint needed).
    let wire_len = oracle.wire_len();
    Ok(MaskSession {
        inner: Mutex::new(MaskInner {
            oracle: Some(oracle),
            wire_len,
            last_wire: None,
            tracked: true,
        }),
    })
}

impl MaskSession {
    #[inline]
    fn step_with_hint<'py>(
        &self,
        py: Python<'py>,
        prefix: &Bound<'py, PyAny>,
        wire_len: Option<usize>,
        advance: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        // The prefix (or, on the advance path, the chosen token) as UTF-8
        // text: a Python `str` is UTF-8 by construction (CPython validates
        // it on encode); bytes must be valid UTF-8, exactly as the C ABI
        // required. The compiled binding calls the engine's Rust step
        // entries directly — no C ABI wrapper, no per-step re-validation and
        // no engine-side mutex (rs#1168 floor).
        let mut _encoded: Option<Bound<'py, PyBytes>> = None;
        let text: &str = if let Ok(text) = prefix.cast::<PyString>() {
            if let Some(as_utf8) = utf8_and_size() {
                // The string's UTF-8 bytes in place: the pointer lives in
                // the `str` object (or its cached UTF-8 form), which the
                // call frame keeps alive for the whole call.
                let mut length: ffi::Py_ssize_t = 0;
                let pointer = unsafe { as_utf8(text.as_ptr(), &mut length) };
                if pointer.is_null() {
                    return Err(PyErr::fetch(py));
                }
                let raw =
                    unsafe { std::slice::from_raw_parts(pointer as *const u8, length as usize) };
                // SAFETY: `PyUnicode_AsUTF8AndSize` returns UTF-8.
                unsafe { std::str::from_utf8_unchecked(raw) }
            } else {
                let bytes = utf8_bytes(py, text)?;
                let (pointer, length) = bytes_view(py, &bytes)?;
                let raw = unsafe { std::slice::from_raw_parts(pointer as *const u8, length) };
                _encoded = Some(bytes);
                // SAFETY: `PyUnicode_AsUTF8String` produces UTF-8.
                unsafe { std::str::from_utf8_unchecked(raw) }
            }
        } else if let Ok(bytes) = prefix.cast::<PyBytes>() {
            let (pointer, length) = bytes_view(py, bytes)?;
            let raw = unsafe { std::slice::from_raw_parts(pointer as *const u8, length) };
            std::str::from_utf8(raw)
                .map_err(|_| raise_parsanol(py, "prefix text is not valid UTF-8".into()))?
        } else {
            return Err(PyTypeError::new_err(if advance {
                "token must be str or bytes"
            } else {
                "prefix must be str or bytes"
            }));
        };

        let mut guard = self.inner.lock_py_attached(py);
        let inner = &mut *guard;
        if inner.oracle.is_none() {
            return Err(raise_parsanol(py, "null mask handle or out pointer".into()));
        }
        if let Some(hint) = wire_len {
            inner.wire_len = hint;
        }
        if inner.wire_len == 0 {
            // Size the wire once (the wire length is fixed per session: the
            // session's trie word count). A zero-capacity call reports the
            // length only; on the advance path it does not move the prefix
            // (rs#1168).
            let oracle = inner.oracle.as_mut().expect("checked non-null handle");
            // The sizing call is pure engine work: release the interpreter
            // (py#205), as every engine step below does.
            let needed = py.detach(|| {
                if advance {
                    oracle.mask_advance_into(text, &mut [])
                } else {
                    oracle.mask_for_wire_into(text, &mut [])
                }
            });
            if needed == 0 {
                return Err(raise_parsanol(
                    py,
                    "mask step failed: zero wire length".into(),
                ));
            }
            inner.wire_len = needed;
            inner.clear_cached_wire();
        }
        // The tracked sparse-wire path (rs#1207): the engine computes the
        // mask without materialising the wire and reports whether it
        // differs from the previous tracked step's wire. An unchanged mask
        // returns the bytes object already handed out (bytes is immutable:
        // equal content is the same value), skipping the allocation and
        // the vocabulary-wide zero-fill; a changed mask is written straight
        // into a fresh bytes buffer (zeroes plus the nonzero words only).
        // Once the engine's masks are too dense to track it answers
        // `Untracked` without computing the step, and the session takes the
        // direct path below for this and the following steps.
        if inner.tracked {
            let outcome = {
                let oracle = inner.oracle.as_mut().expect("checked non-null handle");
                // The mask build is pure engine work over the session prefix:
                // release the interpreter so other Python threads run while
                // separate sessions step in parallel (py#205).
                py.detach(|| {
                    if advance {
                        oracle.mask_advance_wire_update(text)
                    } else {
                        oracle.mask_for_wire_update(text)
                    }
                })
            };
            match outcome {
                MaskWireUpdate::Unchanged => {
                    if let Some(CachedBytes(pointer)) = inner.last_wire.as_ref() {
                        let pointer = *pointer;
                        // SAFETY: `pointer` is an owned reference to a bytes
                        // object; the GIL is held; the new reference is
                        // adopted by the returned `Bound`.
                        unsafe { ffi::Py_INCREF(pointer) };
                        let bytes: Bound<'py, PyBytes> = unsafe {
                            Bound::from_owned_ptr(py, pointer).cast_into_unchecked::<PyBytes>()
                        };
                        return Ok(bytes);
                    }
                    // No cached object (only possible if a direct step
                    // cleared it, which also invalidates the engine's
                    // comparison): materialise the tracked wire below.
                }
                MaskWireUpdate::Changed => {}
                MaskWireUpdate::Untracked => {
                    inner.tracked = false;
                    inner.clear_cached_wire();
                }
            }
            if inner.tracked {
                let capacity = inner.wire_len;
                // The fresh buffer is uninitialised; `write_mask_wire`
                // zeroes it and writes the mask's nonzero words in place.
                let pointer = unsafe {
                    ffi::PyBytes_FromStringAndSize(ptr::null(), capacity as ffi::Py_ssize_t)
                };
                if pointer.is_null() {
                    return Err(PyErr::fetch(py));
                }
                // SAFETY: a fresh owned reference to a bytes object of
                // `capacity` bytes; the engine writes the whole wire before
                // the object is exposed to Python.
                let bytes: Bound<'py, PyBytes> =
                    unsafe { Bound::from_owned_ptr(py, pointer).cast_into_unchecked::<PyBytes>() };
                let buffer = unsafe { ffi::PyBytes_AsString(pointer) } as *mut u8;
                let buffer_address = buffer as usize;
                let needed = {
                    let oracle = inner.oracle.as_ref().expect("checked non-null handle");
                    // The wire write fills the fresh bytes buffer (owned by
                    // this frame, not yet exposed to Python) in pure engine
                    // work: release the interpreter (py#205).
                    py.detach(move || {
                        // SAFETY: `buffer_address` points into the live
                        // `bytes` object held by this frame; no other thread
                        // can reach the unexposed object.
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut(buffer_address as *mut u8, capacity)
                        };
                        oracle.write_mask_wire(slice)
                    })
                };
                if needed != capacity {
                    drop(bytes);
                    return Err(raise_parsanol(
                        py,
                        "mask step failed: unstable wire length".into(),
                    ));
                }
                let cached = bytes.as_ptr();
                // SAFETY: the GIL is held and `cached` is a live bytes
                // object: the cache takes its own reference, and the
                // previous cached reference is released directly.
                unsafe { ffi::Py_INCREF(cached) };
                if let Some(CachedBytes(old)) =
                    inner.last_wire.replace(CachedBytes(cached))
                {
                    unsafe { ffi::Py_DECREF(old) };
                }
                return Ok(bytes);
            }
        }
        inner.clear_cached_wire();
        let mut capacity = inner.wire_len;
        for _ in 0..3 {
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
            let buffer_address = buffer as usize;
            let needed = {
                let oracle = inner.oracle.as_mut().expect("checked non-null handle");
                // The mask build and direct wire write are pure engine work
                // into the fresh bytes buffer: release the interpreter
                // (py#205).
                py.detach(move || {
                    // SAFETY: `buffer_address` points into the live `bytes`
                    // object held by this frame, not yet exposed to Python.
                    let slice = unsafe {
                        std::slice::from_raw_parts_mut(buffer_address as *mut u8, capacity)
                    };
                    if advance {
                        oracle.mask_advance_into(text, slice)
                    } else {
                        oracle.mask_for_wire_into(text, slice)
                    }
                })
            };
            if needed == capacity {
                inner.wire_len = capacity;
                return Ok(bytes);
            }
            if needed > capacity || (!advance && needed > 0) {
                // A short buffer is refused without side effects; a shorter
                // wire than the buffer (a stale/oversized hint) can only be
                // retried on the whole-prefix step — the advance path has
                // already consumed the token.
                capacity = needed;
                inner.wire_len = needed;
                drop(bytes);
                continue;
            }
            break;
        }
        Err(raise_parsanol(
            py,
            "mask step failed: unstable wire length".into(),
        ))
    }
}

impl MaskSession {
    /// The forced-token advance implementation (rs#1229): the token text
    /// (None = empty: the state at the current prefix) as UTF-8, the
    /// session's own prefix extended by it and by the forced run, and the
    /// tuple `(mask_bytes, forced_ids, forced_text, truncated)`.
    fn advance_forced_impl<'py>(
        &self,
        py: Python<'py>,
        token: Option<&Bound<'py, PyAny>>,
        max_forced: usize,
    ) -> PyResult<Py<PyAny>> {
        let mut _encoded: Option<Bound<'py, PyBytes>> = None;
        let text: &str = match token {
            None => "",
            Some(obj) => {
                if let Ok(text) = obj.cast::<PyString>() {
                    if let Some(as_utf8) = utf8_and_size() {
                        let mut length: ffi::Py_ssize_t = 0;
                        let pointer = unsafe { as_utf8(text.as_ptr(), &mut length) };
                        if pointer.is_null() {
                            return Err(PyErr::fetch(py));
                        }
                        let raw = unsafe {
                            std::slice::from_raw_parts(pointer as *const u8, length as usize)
                        };
                        // SAFETY: `PyUnicode_AsUTF8AndSize` returns UTF-8.
                        unsafe { std::str::from_utf8_unchecked(raw) }
                    } else {
                        let bytes = utf8_bytes(py, text)?;
                        let (pointer, length) = bytes_view(py, &bytes)?;
                        let raw =
                            unsafe { std::slice::from_raw_parts(pointer as *const u8, length) };
                        _encoded = Some(bytes);
                        // SAFETY: `PyUnicode_AsUTF8String` produces UTF-8.
                        unsafe { std::str::from_utf8_unchecked(raw) }
                    }
                } else if let Ok(bytes) = obj.cast::<PyBytes>() {
                    let (pointer, length) = bytes_view(py, bytes)?;
                    let raw = unsafe { std::slice::from_raw_parts(pointer as *const u8, length) };
                    std::str::from_utf8(raw)
                        .map_err(|_| raise_parsanol(py, "token text is not valid UTF-8".into()))?
                } else {
                    return Err(PyTypeError::new_err("token must be str, bytes or None"));
                }
            }
        };

        let mut guard = self.inner.lock_py_attached(py);
        let inner = &mut *guard;
        if inner.oracle.is_none() {
            return Err(raise_parsanol(py, "null mask handle or out pointer".into()));
        }
        if inner.wire_len == 0 {
            let oracle = inner.oracle.as_ref().expect("checked non-null handle");
            let needed = oracle.wire_len();
            if needed == 0 {
                return Err(raise_parsanol(
                    py,
                    "mask advance forced failed: zero wire length".into(),
                ));
            }
            inner.wire_len = needed;
        }
        let mut capacity = inner.wire_len;
        for _ in 0..3 {
            let pointer =
                unsafe { ffi::PyBytes_FromStringAndSize(ptr::null(), capacity as ffi::Py_ssize_t) };
            if pointer.is_null() {
                return Err(PyErr::fetch(py));
            }
            // SAFETY: a fresh owned reference to a bytes object of `capacity`
            // bytes; the engine fills the whole wire, or the iteration is
            // dropped on a short answer (never exposed to Python).
            let bytes: Bound<'py, PyBytes> =
                unsafe { Bound::from_owned_ptr(py, pointer).cast_into_unchecked::<PyBytes>() };
            let buffer = unsafe { ffi::PyBytes_AsString(pointer) } as *mut u8;
            let buffer_address = buffer as usize;
            let result = {
                let oracle = inner.oracle.as_mut().expect("checked non-null handle");
                // The forced run computes the mask and prefixes in pure
                // engine work into the fresh bytes buffer: release the
                // interpreter (py#205).
                py.detach(move || {
                    // SAFETY: `buffer_address` points into the live `bytes`
                    // object held by this frame, not yet exposed to Python.
                    let slice = unsafe {
                        std::slice::from_raw_parts_mut(buffer_address as *mut u8, capacity)
                    };
                    oracle.mask_advance_forced_into(text, max_forced, slice)
                })
            };
            match result {
                Ok(run) => {
                    inner.wire_len = capacity;
                    let out = (bytes, run.tokens, run.text, run.truncated);
                    return Ok(out.into_pyobject(py)?.into_any().unbind());
                }
                Err(needed) if needed > capacity => {
                    capacity = needed;
                    inner.wire_len = needed;
                    drop(bytes);
                    continue;
                }
                Err(_) => break,
            }
        }
        Err(raise_parsanol(
            py,
            "mask advance forced failed: unstable wire length".into(),
        ))
    }
}

#[pymethods]
impl MaskSession {
    /// Open a mask session over an artifact entry and vocabulary: the
    /// JSON wire str (`vocab_json`, `None` derives the artifact's
    /// terminals) or a Python list of `(id, text)` pairs.
    #[staticmethod]
    #[pyo3(signature = (artifact_json, entry=None, vocab_json=None))]
    fn open<'py>(
        py: Python<'py>,
        artifact_json: &Bound<'py, PyString>,
        entry: Option<&Bound<'py, PyString>>,
        vocab_json: Option<&Bound<'py, PyAny>>,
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

    /// Re-target the session to a new artifact entry over its committed
    /// prefix (rs#1231) and return the next-step mask at that prefix as
    /// Python `bytes` — the same wire `step` / `advance` return, and
    /// byte-identical to a fresh `open(new)` replayed to the committed
    /// prefix. The committed prefix is the session's own (the text last
    /// stepped or advanced through). `entry=None` selects the artifact's
    /// default entry. A prefix the new grammar rejects raises
    /// `ParsanolError` (the message names the failure byte position) and
    /// leaves the session on its old grammar.
    #[pyo3(signature = (artifact_json, entry=None))]
    fn update<'py>(
        &self,
        py: Python<'py>,
        artifact_json: &Bound<'py, PyString>,
        entry: Option<&Bound<'py, PyString>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let artifact = py_string_owned(py, artifact_json)?;
        let entry = match entry {
            Some(text) => Some(py_string_owned(py, text)?),
            None => None,
        };
        let mut guard = self.inner.lock_py_attached(py);
        let inner = &mut *guard;
        let Some(mut oracle) = inner.oracle.take() else {
            return Err(raise_parsanol(py, "null mask handle or out pointer".into()));
        };
        // The artifact decode and quotient-trie rebuild dominate the
        // update: release the interpreter for the engine call, as the
        // mask open does (the session lock is held for the call).
        let outcome = py.detach(move || {
            let mut buf = vec![0u8; oracle.wire_len()];
            match oracle.update_wire_into(&artifact, entry.as_deref(), &mut buf) {
                Ok(needed) => Ok((oracle, buf, needed)),
                Err(error) => Err((oracle, error)),
            }
        });
        match outcome {
            Ok((oracle, buf, needed)) => {
                inner.oracle = Some(oracle);
                if needed != buf.len() {
                    // The wire length is fixed by the vocabulary, which an
                    // update retains.
                    return Err(raise_parsanol(
                        py,
                        "mask update failed: unstable wire length".into(),
                    ));
                }
                inner.wire_len = needed;
                // The cached wire object belonged to the old grammar; the
                // primed step invalidated the engine's tracked baseline, so
                // the next tracked step materialises a fresh wire.
                inner.clear_cached_wire();
                Ok(PyBytes::new(py, &buf[..needed]))
            }
            Err((oracle, error)) => {
                // The engine's refusal is transactional: the old grammar
                // session is intact and stays installed.
                inner.oracle = Some(oracle);
                Err(raise_parsanol(py, error.to_string()))
            }
        }
    }

    /// The forced-token advance step (rs#1229): append `token`'s text to
    /// the session's own prefix (`None` = the state at the current prefix),
    /// then append the tokens the grammar forces — the vocabulary tokens
    /// spelling the allowed set's longest common prefix (the forced
    /// byte/char prefix) — until the next branching state or `max_forced`
    /// forced tokens. Returns `(mask, forced_ids, forced_text, truncated)`:
    /// the mask wire at the final state (the same bytes `advance` returns
    /// at that prefix), the forced token ids in append order, the forced
    /// text they cover, and whether the run stopped at `max_forced`.
    #[pyo3(signature = (token=None, max_forced=256))]
    fn advance_forced<'py>(
        &self,
        py: Python<'py>,
        token: Option<&Bound<'py, PyAny>>,
        max_forced: usize,
    ) -> PyResult<Py<PyAny>> {
        self.advance_forced_impl(py, token, max_forced)
    }

    /// Whether the session's current prefix parses completely (rs#1237):
    /// the grammar's accepting state at the prefix of the session's latest
    /// step (`step`, `advance`, `advance_forced`). The step's own prefix
    /// parse already produced the verdict — the query runs no parse and
    /// costs nothing per step, replacing the per-step prefix parse the
    /// stop-token policy paid. A freshly opened session reports False.
    fn accepting(&self, py: Python<'_>) -> PyResult<bool> {
        let guard = self.inner.lock_py_attached(py);
        match guard.oracle.as_ref() {
            Some(oracle) => Ok(oracle.prefix_accepting()),
            None => Err(raise_parsanol(py, "null mask handle or out pointer".into())),
        }
    }

    /// Release the engine session. Idempotent.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let (oracle, cached) = {
            let mut guard = self.inner.lock_py_attached(py);
            (guard.oracle.take(), guard.last_wire.take())
        };
        // The interpreter is attached here: release the cached bytes
        // reference directly.
        if let Some(CachedBytes(pointer)) = cached {
            // SAFETY: `pointer` is an owned reference and `py` guarantees
            // the thread is attached.
            unsafe { ffi::Py_DECREF(pointer) };
        }
        if let Some(oracle) = oracle {
            py.detach(move || drop(oracle));
        }
        Ok(())
    }
}

impl Drop for MaskSession {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        drop(inner.oracle.take());
        if let Some(CachedBytes(pointer)) = inner.last_wire.take() {
            // Release under a proper attach; if the interpreter can no
            // longer be attached (finalizing), the reference is left for
            // the interpreter's teardown.
            Python::try_attach(|_| {
                // SAFETY: the thread is attached to the interpreter and
                // `pointer` is an owned reference.
                unsafe { ffi::Py_DECREF(pointer) };
            });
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
    vocab_json: Option<&Bound<'py, PyAny>>,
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
    let session = session.try_borrow().map_err(PyErr::from)?;
    session.step_with_hint(py, prefix, None, false)
}

/// Advance a mask session by one chosen token: thin wrapper over
/// [`MaskSession::advance`] (rs#1168).
#[pyfunction]
fn mask_advance<'py>(
    py: Python<'py>,
    session: &Bound<'py, MaskSession>,
    token: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let session = session.try_borrow().map_err(PyErr::from)?;
    session.step_with_hint(py, token, None, true)
}

/// Advance a mask session with forced-token detection (rs#1229): thin
/// wrapper over [`MaskSession::advance_forced`]. Returns
/// `(mask, forced_ids, forced_text, truncated)`.
#[pyfunction]
#[pyo3(signature = (session, token=None, max_forced=256))]
fn mask_advance_forced<'py>(
    py: Python<'py>,
    session: &Bound<'py, MaskSession>,
    token: Option<&Bound<'py, PyAny>>,
    max_forced: usize,
) -> PyResult<Py<PyAny>> {
    let session = session.try_borrow().map_err(PyErr::from)?;
    session.advance_forced_impl(py, token, max_forced)
}

/// Whether the session's current prefix parses completely (rs#1237):
/// thin wrapper over [`MaskSession::accepting`].
#[pyfunction]
fn mask_accepting(py: Python<'_>, session: &Bound<'_, MaskSession>) -> PyResult<bool> {
    let session = session.try_borrow().map_err(PyErr::from)?;
    session.accepting(py)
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
#[pyo3(name = "_mask_step_dispatch_generic", signature = (handle, prefix, *, context=None))]
fn mask_step_dispatch<'py>(
    py: Python<'py>,
    handle: &Bound<'py, PyAny>,
    prefix: &Bound<'py, PyAny>,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(session) = handle.cast::<MaskSession>() {
        let session = session.try_borrow().map_err(PyErr::from)?;
        let out = session.step_with_hint(py, prefix, None, false)?;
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
#[pyo3(name = "_mask_advance_dispatch_generic", signature = (handle, token, *, context=None))]
fn mask_advance_dispatch<'py>(
    py: Python<'py>,
    handle: &Bound<'py, PyAny>,
    token: &Bound<'py, PyAny>,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(session) = handle.cast::<MaskSession>() {
        let session = session.try_borrow().map_err(PyErr::from)?;
        let out = session.step_with_hint(py, token, None, true)?;
        return Ok(out.into_any().unbind());
    }
    call_ctypes_fallback(py, "_mask_advance_ctypes", handle, token, context)
}

// ---------------------------------------------------------------------------
// Raw METH_FASTCALL dispatch entries (rs#1168 floor)
// ---------------------------------------------------------------------------
//
// The official cell calls `mask_step(handle, prefix, context=ctx)` once per
// token. On abi3-py39 PyO3 generates METH_VARARGS|METH_KEYWORDS entries: the
// call site wraps the arguments and PyO3's generic extractor parses them
// (measured ~85-125 ns per step for the `context=` keyword alone). CPython
// 3.10+ implements the PEP 590 vectorcall convention for
// `METH_FASTCALL | METH_KEYWORDS` (part of the stable ABI from 3.10), which
// hands `(args, nargs, kwnames)` straight to the callee. Those raw entries
// are registered as `mask_step_dispatch` / `mask_advance_dispatch` when the
// running interpreter is >= 3.10; every other call form (keywords for
// `handle`/`prefix`, extra or missing arguments, Python 3.9) goes to the
// PyO3-generated `_mask_*_dispatch_generic` entry, which answers with its
// own errors.

/// CPython `methodobject.h` call-convention flags (stable ABI from 3.10;
/// pyo3-ffi hides them under abi3-py39).
const METH_FASTCALL_FLAG: c_int = 0x0080;
const METH_KEYWORDS_FLAG: c_int = 0x0002;

/// The `METH_FASTCALL | METH_KEYWORDS` signature: positional argument
/// pointers followed by the keyword values, with `kwnames` the tuple of
/// keyword names (NULL when no keywords were passed).
type FastcallWithKeywords = unsafe extern "C" fn(
    slf: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject;

/// `context` as a NUL-terminated ASCII string.
const CONTEXT_KEYWORD: &[u8] = b"context\0";

/// Whether a keyword name object is `"context"`.
fn is_context_keyword(name: *mut ffi::PyObject) -> bool {
    // CPython interns keyword names, so `PyUnicode_InternFromString` yields
    // the same object as the call site's name (pointer equality); the ASCII
    // compare covers any non-interned name and other runtimes. The interned
    // object is a leaked module-lifetime reference.
    static INTERNED: OnceLock<usize> = OnceLock::new();
    let interned = *INTERNED.get_or_init(|| unsafe {
        ffi::PyUnicode_InternFromString(CONTEXT_KEYWORD.as_ptr() as *const c_char) as usize
    });
    if name as usize == interned {
        return true;
    }
    unsafe {
        ffi::PyUnicode_CompareWithASCIIString(name, CONTEXT_KEYWORD.as_ptr() as *const c_char) == 0
    }
}

/// The keyword values of a fastcall call: `Ok(None)` when no keyword was
/// passed, `Ok(Some(value))` for a sole `context=` keyword, `Err(())` for
/// any other keyword form (the generic entry answers).
unsafe fn fastcall_context(
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    kwnames: *mut ffi::PyObject,
) -> Result<Option<*mut ffi::PyObject>, ()> {
    if kwnames.is_null() {
        return Ok(None);
    }
    if unsafe { ffi::PyTuple_Size(kwnames) } != 1 {
        return Err(());
    }
    let name = unsafe { ffi::PyTuple_GetItem(kwnames, 0) };
    if name.is_null() || !is_context_keyword(name) {
        return Err(());
    }
    // The keyword value for `kwnames[i]` sits at `args[nargs + i]`.
    Ok(Some(unsafe { *args.add(nargs as usize) }))
}

/// One `(handle, text, context)` dispatch: a compiled `MaskSession` steps
/// (or advances) directly; any other handle goes to the Python
/// `_ffi._mask_*_ctypes` fallback with the same `context`.
#[inline]
fn dispatch_mask_call<'py>(
    py: Python<'py>,
    handle: *mut ffi::PyObject,
    text: *mut ffi::PyObject,
    context: Option<*mut ffi::PyObject>,
    advance: bool,
) -> *mut ffi::PyObject {
    let result: PyResult<Py<PyAny>> = (|| {
        // SAFETY: the caller (a CPython call frame) holds borrowed argument
        // references valid for the whole call; `Borrowed` neither takes a
        // new reference nor drops one.
        let handle_obj = unsafe { Borrowed::from_ptr(py, handle) };
        let text_obj = unsafe { Borrowed::from_ptr(py, text) };
        if let Ok(session) = handle_obj.cast::<MaskSession>() {
            let session = session.try_borrow().map_err(PyErr::from)?;
            let out = session.step_with_hint(py, &text_obj, None, advance)?;
            return Ok(out.into_any().unbind());
        }
        let context_obj = context.map(|ptr| unsafe { Borrowed::from_ptr(py, ptr) });
        let fallback = if advance {
            "_mask_advance_ctypes"
        } else {
            "_mask_step_ctypes"
        };
        call_ctypes_fallback(
            py,
            fallback,
            &handle_obj,
            &text_obj,
            context_obj.as_ref().map(|value| &**value),
        )
    })();
    match result {
        Ok(out) => out.into_ptr(),
        Err(error) => {
            error.restore(py);
            ptr::null_mut()
        }
    }
}

/// Hand a non-standard call form (`handle=`, `prefix=`, extra arguments) to
/// the PyO3-generated generic entry with the original arguments intact.
unsafe fn call_generic_entry(
    py: Python<'_>,
    entry: &str,
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    let result: PyResult<*mut ffi::PyObject> = (|| {
        let module = py.import("parsanol._native")?;
        let function = module.getattr(entry)?;
        let positional = unsafe { ffi::PyTuple_New(nargs) };
        if positional.is_null() {
            return Err(PyErr::fetch(py));
        }
        for i in 0..nargs {
            let item = unsafe { *args.add(i as usize) };
            unsafe { ffi::Py_INCREF(item) };
            if unsafe { ffi::PyTuple_SetItem(positional, i, item) } != 0 {
                unsafe { ffi::Py_DECREF(positional) };
                return Err(PyErr::fetch(py));
            }
        }
        let keywords = unsafe { ffi::PyDict_New() };
        if keywords.is_null() {
            unsafe { ffi::Py_DECREF(positional) };
            return Err(PyErr::fetch(py));
        }
        if !kwnames.is_null() {
            let count = unsafe { ffi::PyTuple_Size(kwnames) };
            for i in 0..count {
                let name = unsafe { ffi::PyTuple_GetItem(kwnames, i) };
                let value = unsafe { *args.add((nargs + i) as usize) };
                if unsafe { ffi::PyDict_SetItem(keywords, name, value) } != 0 {
                    unsafe {
                        ffi::Py_DECREF(positional);
                        ffi::Py_DECREF(keywords);
                    }
                    return Err(PyErr::fetch(py));
                }
            }
        }
        let out = unsafe { ffi::PyObject_Call(function.as_ptr(), positional, keywords) };
        unsafe {
            ffi::Py_DECREF(positional);
            ffi::Py_DECREF(keywords);
        }
        if out.is_null() {
            return Err(PyErr::fetch(py));
        }
        Ok(out)
    })();
    match result {
        Ok(out) => out,
        Err(error) => {
            error.restore(py);
            ptr::null_mut()
        }
    }
}

/// The fast `mask_step(handle, prefix, *, context=None)` entry: two
/// positional arguments plus at most the `context` keyword take the direct
/// path; anything else is handed to the generic entry.
unsafe extern "C" fn mask_step_fastcall(
    _slf: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    let py = unsafe { Python::assume_attached() };
    if nargs == 2 {
        if let Ok(context) = unsafe { fastcall_context(args, nargs, kwnames) } {
            let (handle, prefix) = unsafe { (*args, *args.add(1)) };
            return dispatch_mask_call(py, handle, prefix, context, false);
        }
    }
    unsafe { call_generic_entry(py, "_mask_step_dispatch_generic", args, nargs, kwnames) }
}

/// The fast `mask_advance(handle, token, *, context=None)` entry: the
/// [`mask_step_fastcall`] shape for the incremental token step.
unsafe extern "C" fn mask_advance_fastcall(
    _slf: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    let py = unsafe { Python::assume_attached() };
    if nargs == 2 {
        if let Ok(context) = unsafe { fastcall_context(args, nargs, kwnames) } {
            let (handle, token) = unsafe { (*args, *args.add(1)) };
            return dispatch_mask_call(py, handle, token, context, true);
        }
    }
    unsafe { call_generic_entry(py, "_mask_advance_dispatch_generic", args, nargs, kwnames) }
}

/// A `PyMethodDef` for a `METH_FASTCALL | METH_KEYWORDS` module function.
/// `name` and `doc` are NUL-terminated byte strings.
fn fastcall_method_def(
    name: &'static [u8],
    function: FastcallWithKeywords,
    doc: &'static [u8],
) -> ffi::PyMethodDef {
    // SAFETY: `PyMethodDefPointer` is a union of function-pointer variants
    // (pointer-sized); the fastcall function pointer is one such pointer,
    // paired with the `METH_FASTCALL | METH_KEYWORDS` flags above. The
    // union's fields are private to pyo3-ffi on abi3-py39 (which hides the
    // fastcall variants), hence the transmute.
    let method =
        unsafe { std::mem::transmute::<FastcallWithKeywords, ffi::PyMethodDefPointer>(function) };
    ffi::PyMethodDef {
        ml_name: name.as_ptr() as *const c_char,
        ml_meth: method,
        ml_flags: METH_FASTCALL_FLAG | METH_KEYWORDS_FLAG,
        ml_doc: doc.as_ptr() as *const c_char,
    }
}

/// Whether the running interpreter's stable ABI covers `METH_FASTCALL`
/// (CPython >= 3.10). `Py_GetVersion()` reports e.g. "3.10.5 (main, ...)".
fn runtime_supports_fastcall() -> bool {
    let version = unsafe { ffi::Py_GetVersion() };
    if version.is_null() {
        return false;
    }
    let text = unsafe { CStr::from_ptr(version) }.to_string_lossy();
    let mut parts = text.split(|c: char| !c.is_ascii_digit());
    let major: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let minor: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    (major, minor) >= (3, 10)
}

/// Publish `mask_step_dispatch` / `mask_advance_dispatch`: the raw fastcall
/// entries on Python >= 3.10, or the PyO3-generated generic entries under
/// the public names on Python 3.9.
fn register_dispatch_entries(module: &Bound<'_, PyModule>) -> PyResult<()> {
    if runtime_supports_fastcall() {
        // CPython's `PyCFunction_NewEx` (called by `PyModule_AddFunctions`)
        // keeps the POINTER to the `PyMethodDef` in the function object's
        // `m_ml` — the definitions must outlive the module, so they are
        // leaked once here.
        let defs: &'static mut [ffi::PyMethodDef] = Box::leak(
            vec![
                fastcall_method_def(
                    b"mask_step_dispatch\0",
                    mask_step_fastcall,
                    b"mask_step_dispatch(handle, prefix, *, context=None)\n--\n\nThe next-step token bitmask at `prefix` (the consumed text so far), `bytes`.",
                ),
                fastcall_method_def(
                    b"mask_advance_dispatch\0",
                    mask_advance_fastcall,
                    b"mask_advance_dispatch(handle, token, *, context=None)\n--\n\nAppend the chosen token to the session's own prefix and return the next-step token bitmask, `bytes`.",
                ),
                ffi::PyMethodDef::zeroed(),
            ]
            .into_boxed_slice(),
        );
        let status = unsafe { ffi::PyModule_AddFunctions(module.as_ptr(), defs.as_mut_ptr()) };
        if status != 0 {
            return Err(PyErr::fetch(module.py()));
        }
    } else {
        let step = module.getattr("_mask_step_dispatch_generic")?;
        module.add("mask_step_dispatch", step)?;
        let advance = module.getattr("_mask_advance_dispatch_generic")?;
        module.add("mask_advance_dispatch", advance)?;
    }
    Ok(())
}

/// Release a mask session: thin wrapper over [`MaskSession::close`].
#[pyfunction]
fn mask_free<'py>(py: Python<'py>, session: &Bound<'py, MaskSession>) -> PyResult<()> {
    let session = session.try_borrow().map_err(PyErr::from)?;
    session.close(py)
}

// ---------------------------------------------------------------------------
// Edit-aware bytecode-VM parse session (py#183, engine rs#1155)
// ---------------------------------------------------------------------------

/// Compile a grammar wire to a bytecode program. `source` is a bare
/// portable grammar JSON (what `parse_shaped` accepts) or an artifact
/// envelope whose `entry` (or default entry) grammar is compiled.
/// Decoding and compilation run detached from the interpreter; the
/// bytecode compiler recurses over the atom tree, so it runs on a thread
/// with a parser-stack budget (256 MiB, the Ruby binding's compile
/// thread, rs#905).
fn compile_vm_program(
    py: Python<'_>,
    source: &CString,
    entry: Option<String>,
) -> Result<Program, String> {
    let address = source.as_ptr() as usize;
    let grammar = py.detach(move || {
        // SAFETY: `source` is held by this frame for the whole detached
        // call and is a valid NUL-terminated UTF-8 C string.
        let text = unsafe { CStr::from_ptr(address as *const c_char) }
            .to_str()
            .map_err(|_| "grammar text is not valid UTF-8".to_string())?;
        let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            match Grammar::from_json(text) {
                Ok(grammar) => Ok(grammar),
                Err(grammar_error) => match parsanol::PargArtifact::from_json(text) {
                    Ok(artifact) => {
                        let name = match entry {
                            Some(name) => {
                                if !artifact.entry_names().contains(&name.as_str()) {
                                    return Err(format!("unknown entry {name:?}"));
                                }
                                name
                            }
                            None => artifact
                                .default_entry()
                                .or_else(|| artifact.entry_names().first().copied())
                                .ok_or_else(|| "artifact envelope has no entries".to_string())?
                                .to_string(),
                        };
                        artifact.grammar(&name).map_err(|error| error.to_string())
                    }
                    Err(_) => Err(format!("grammar json error: {grammar_error}")),
                },
            }
        }));
        match decoded {
            Ok(result) => result,
            // A malformed grammar that trips an engine assertion surfaces
            // as ParsanolError (not a panic across the FFI boundary).
            Err(_) => Err("grammar could not be decoded".to_string()),
        }
    })?;
    std::thread::Builder::new()
        .name("parsanol-vm-compile".into())
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_bytecode(grammar)
            })) {
                Ok(result) => result.map_err(|error| error.to_string()),
                Err(_) => Err("grammar does not compile to a bytecode-VM program".to_string()),
            }
        })
        .map_err(|error| format!("vm compile worker unavailable: {error}"))?
        .join()
        .map_err(|_| "vm compile worker panicked".to_string())?
}

/// An owned Python reference released on drop; `release` hands it to the
/// caller (a container that stole it, or the return value).
struct PyOwned(PyPtr);

impl Drop for PyOwned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ffi::Py_DecRef(self.0) };
        }
    }
}

impl PyOwned {
    fn new(py: Python<'_>, pointer: PyPtr) -> PyResult<Self> {
        if pointer.is_null() {
            Err(PyErr::fetch(py))
        } else {
            Ok(PyOwned(pointer))
        }
    }

    fn release(mut self) -> PyPtr {
        let pointer = self.0;
        self.0 = ptr::null_mut();
        pointer
    }
}

/// Python objects one shaped-tree conversion reuses: the five slice-member
/// keys and one Python string per shaped hash-member key (by the shaped
/// arena's interned key pool index). Every created object is recorded in
/// `owned` and released when the conversion ends.
struct ShapeKeys {
    value: PyPtr,
    line: PyPtr,
    column: PyPtr,
    offset: PyPtr,
    length: PyPtr,
    hash_keys: HashMap<u32, PyPtr>,
    owned: Vec<PyPtr>,
}

impl ShapeKeys {
    fn new(py: Python<'_>) -> PyResult<Self> {
        let mut keys = ShapeKeys {
            value: ptr::null_mut(),
            line: ptr::null_mut(),
            column: ptr::null_mut(),
            offset: ptr::null_mut(),
            length: ptr::null_mut(),
            hash_keys: HashMap::new(),
            owned: Vec::new(),
        };
        keys.value = keys.own(py, b"value")?;
        keys.line = keys.own(py, b"line")?;
        keys.column = keys.own(py, b"column")?;
        keys.offset = keys.own(py, b"offset")?;
        keys.length = keys.own(py, b"length")?;
        Ok(keys)
    }

    fn own(&mut self, py: Python<'_>, bytes: &[u8]) -> PyResult<PyPtr> {
        let pointer = unicode_new(py, bytes)?;
        self.owned.push(pointer);
        Ok(pointer)
    }

    fn hash_key(&mut self, py: Python<'_>, arena: &AstArena, pool_index: u32) -> PyResult<PyPtr> {
        if let Some(pointer) = self.hash_keys.get(&pool_index) {
            return Ok(*pointer);
        }
        let pointer = self.own(py, arena.get_string(pool_index as usize).as_bytes())?;
        self.hash_keys.insert(pool_index, pointer);
        Ok(pointer)
    }

    fn release(&mut self) {
        for pointer in self.owned.drain(..) {
            unsafe { ffi::Py_DecRef(pointer) };
        }
    }
}

/// Byte positions of every `\n` in `input`, sorted: the slice line/column
/// lookup uses them instead of rescanning the prefix per slice (the
/// engine's `parg::suite::ast_to_value` scans `input[..offset]` per leaf,
/// which is quadratic over a large document's slice count).
fn newline_positions(input: &str) -> Vec<usize> {
    input
        .bytes()
        .enumerate()
        .filter_map(|(index, byte)| (byte == b'\n').then_some(index))
        .collect()
}

/// Depth bound for the recursive shaped-tree build (the same 1,000 the
/// shaped-wire reader uses).
const MAX_SHAPE_DEPTH: usize = 1000;

/// One slice leaf as the Python dict the shaped wire carries: `value` (the
/// source text), `line` / `column` (1-based; line counts newlines, column
/// counts characters since the last newline), `offset` (bytes) and
/// `length` (characters) — the engine's Slice contract.
fn shaped_slice_to_py(
    py: Python<'_>,
    offset: usize,
    length: usize,
    input: &str,
    newlines: &[usize],
    keys: &ShapeKeys,
) -> PyResult<PyPtr> {
    let value = input.get(offset..offset + length).unwrap_or_default();
    let clamped = offset.min(input.len());
    let line_index = newlines.partition_point(|&position| position < clamped);
    let line = line_index + 1;
    let line_start = if line_index > 0 {
        newlines[line_index - 1] + 1
    } else {
        0
    };
    let column = input[line_start..clamped].chars().count() + 1;
    let value_owned = PyOwned::new(py, unicode_new(py, value.as_bytes())?)?;
    let line_owned = PyOwned::new(
        py,
        unsafe { ffi::PyLong_FromLongLong(line as i64) },
    )?;
    let column_owned = PyOwned::new(
        py,
        unsafe { ffi::PyLong_FromLongLong(column as i64) },
    )?;
    let offset_owned = PyOwned::new(
        py,
        unsafe { ffi::PyLong_FromLongLong(offset as i64) },
    )?;
    let length_owned = PyOwned::new(
        py,
        unsafe { ffi::PyLong_FromLongLong(value.chars().count() as i64) },
    )?;
    let dict = PyOwned::new(py, unsafe { ffi::PyDict_New() })?;
    for (key, pointer) in [
        (keys.value, value_owned.0),
        (keys.line, line_owned.0),
        (keys.column, column_owned.0),
        (keys.offset, offset_owned.0),
        (keys.length, length_owned.0),
    ] {
        if unsafe { ffi::PyDict_SetItem(dict.0, key, pointer) } != 0 {
            return Err(PyErr::fetch(py));
        }
    }
    Ok(dict.release())
}

/// Build the Python objects of a shaped AST node directly — the same
/// values the engine's shaped wire carries (`parg::suite::ast_to_value`,
/// crate-private in the pinned engine, mirrored here without the JSON
/// round trip): dicts/lists/str/int/float/bool/None, slice leaves as the
/// five-key dict above. Hash member order and last-wins duplicate keys
/// match the wire's `serde_json::Map` (and therefore Python's dict).
fn shaped_ast_to_py(
    py: Python<'_>,
    node: &AstNode,
    arena: &AstArena,
    input: &str,
    newlines: &[usize],
    keys: &mut ShapeKeys,
    none: PyPtr,
    depth: usize,
) -> PyResult<PyPtr> {
    if depth > MAX_SHAPE_DEPTH {
        return Err(NativeError::new_err("shaped tree nesting too deep"));
    }
    match node {
        AstNode::Nil => {
            unsafe { ffi::Py_IncRef(none) };
            Ok(none)
        }
        AstNode::Bool(value) => PyOwned::new(
            py,
            // `PyBool_FromLong` takes a C `long`: 32-bit on Windows (LLP64),
            // 64-bit elsewhere — `c_long::from(bool)` is 0/1 on either.
            unsafe { ffi::PyBool_FromLong(std::os::raw::c_long::from(*value)) },
        )
        .map(PyOwned::release),
        AstNode::Int(value) => PyOwned::new(
            py,
            unsafe { ffi::PyLong_FromLongLong(*value) },
        )
        .map(PyOwned::release),
        AstNode::Float(value) => {
            if value.is_finite() {
                PyOwned::new(py, unsafe { ffi::PyFloat_FromDouble(*value) }).map(PyOwned::release)
            } else {
                // The wire maps a non-finite float to null.
                unsafe { ffi::Py_IncRef(none) };
                Ok(none)
            }
        }
        AstNode::StringRef { pool_index } => {
            unicode_new(py, arena.get_string(*pool_index as usize).as_bytes())
        }
        AstNode::InputRef { offset, length } => {
            shaped_slice_to_py(py, *offset as usize, *length as usize, input, newlines, keys)
        }
        AstNode::Array { pool_index, length } => {
            let items = arena.get_array(*pool_index as usize, *length as usize);
            let mut pointers: Vec<PyOwned> = Vec::with_capacity(items.len());
            for item in &items {
                pointers.push(PyOwned(shaped_ast_to_py(
                    py,
                    item,
                    arena,
                    input,
                    newlines,
                    keys,
                    none,
                    depth + 1,
                )?));
            }
            let list = PyOwned::new(py, unsafe { ffi::PyList_New(pointers.len() as ffi::Py_ssize_t) })?;
            let list_pointer = list.0;
            for (index, pointer) in pointers.into_iter().enumerate() {
                // PyList_SetItem steals the reference.
                unsafe {
                    ffi::PyList_SetItem(
                        list_pointer,
                        index as ffi::Py_ssize_t,
                        pointer.release(),
                    )
                };
            }
            Ok(list.release())
        }
        AstNode::Hash { pool_index, length } => {
            let pairs = arena.get_hash_pairs_indexed(*pool_index as usize, *length as usize);
            let dict = PyOwned::new(py, unsafe { ffi::PyDict_New() })?;
            for (key_index, value) in &pairs {
                let key_pointer = keys.hash_key(py, arena, *key_index)?;
                let value_owned = PyOwned(shaped_ast_to_py(
                    py,
                    value,
                    arena,
                    input,
                    newlines,
                    keys,
                    none,
                    depth + 1,
                )?);
                if unsafe { ffi::PyDict_SetItem(dict.0, key_pointer, value_owned.0) } != 0 {
                    return Err(PyErr::fetch(py));
                }
                // `value_owned` drops here; the dict holds its own reference.
            }
            Ok(dict.release())
        }
        // `AstNode` is #[non_exhaustive]; the pinned engine's eight variants
        // are all covered above. A new variant must be mirrored here.
        other => Err(NativeError::new_err(format!(
            "unhandled AstNode variant in shaped_ast_to_py: {other:?}"
        ))),
    }
}

/// What one detached session pass produced: the normalized root (in the
/// session's own arena) plus the newline table for slice line/column, or
/// an input rejection.
enum VmParseOutcome {
    Ready {
        root: AstNode,
        newlines: Vec<usize>,
    },
    Rejected(String),
}

struct VmSessionInner {
    session: EngineVmSession,
    /// Wall-clock microseconds of the most recent derivation (engine side
    /// only: excludes the Parslet transform).
    last_derive_us: u64,
    /// Wall-clock microseconds of the shaped-tree pass (the engine's
    /// incremental normalize).
    last_shape_us: u64,
    /// Wall-clock microseconds of the Python object build.
    last_build_us: u64,
}

impl VmSessionInner {
    /// One derivation and the engine's Parslet shaping pass, run detached
    /// from the interpreter (the caller holds the session lock).
    fn parse_detached(&mut self, text: &str, edit: Option<Edit>) -> VmParseOutcome {
        let started = Instant::now();
        let parsed = match edit {
            None => self.session.parse(text),
            Some(edit) => self.session.parse_with_edit(text, edit),
        };
        self.last_derive_us = started.elapsed().as_micros() as u64;
        if let Err(error) = parsed {
            return VmParseOutcome::Rejected(format!("parse failed: {error}"));
        }
        // The engine's own incremental normalize (rs#1169): the Parslet
        // transform runs over the session arena through its NormalizeCache,
        // keyed by raw container identity, so an edit re-normalizes only the
        // changed region and its path to the root. With rs#1188 the walker
        // and VM key layouts agree (canonical key interning, last-wins
        // sibling merge), so this output equals the fresh parse path.
        let shape_started = Instant::now();
        let Some(root) = self.session.normalize(text) else {
            return VmParseOutcome::Rejected(
                "parse produced no normalized tree".to_string(),
            );
        };
        self.last_shape_us = shape_started.elapsed().as_micros() as u64;
        VmParseOutcome::Ready {
            root,
            newlines: newline_positions(text),
        }
    }
}

/// Edit-aware bytecode-VM parse session over a compiled program the
/// engine's [`VmSession`](parsanol::VmSession) carries: the rule-call memo
/// and arena persist across [`parse_with_edit`](Self::parse_with_edit)
/// calls, so an edit re-parses only the changed region and returns the
/// tree a fresh parse produces (wire-identical Python objects). The
/// shaped-tree pass is the engine's own incremental normalize
/// (`VmSession::normalize`, rs#1169): the Parslet transform runs over the
/// session arena through its `NormalizeCache`, so only the containers
/// whose raw identity changed are re-normalized; rs#1188's canonical key
/// interning and last-wins sibling merge keep it equal to the fresh parse
/// path.
///
/// One session is stateful and serializes concurrent calls on its lock
/// (the derivation runs released from the interpreter); separate sessions
/// — one per thread — run in parallel under free-threaded CPython.
/// Programs outside the engine's reusable class (lookbehind, word
/// boundaries, LR-table runs, host callbacks) still open a session: the
/// engine cold-parses each edit for those (`stats()["cold"]` is true).
#[pyclass(module = "parsanol._native")]
struct VmSession {
    inner: Mutex<Option<VmSessionInner>>,
}

impl VmSession {
    fn run_parse<'py>(
        &self,
        py: Python<'py>,
        input_text: &Bound<'py, PyString>,
        edit: Option<Edit>,
    ) -> PyResult<Py<PyAny>> {
        let input_bytes = utf8_bytes(py, input_text)?;
        let (pointer, length) = bytes_view(py, &input_bytes)?;
        // SAFETY: `input_bytes` is an owned immutable UTF-8 bytes object
        // held by this frame; the view is valid for its lifetime.
        let bytes = unsafe { std::slice::from_raw_parts(pointer as *const u8, length) };
        let text = std::str::from_utf8(bytes)
            .map_err(|_| raise_parsanol(py, "input is not valid UTF-8".into()))?;
        let mut guard = self.inner.lock_py_attached(py);
        let Some(inner) = guard.as_mut() else {
            return Err(raise_parsanol(py, "VmSession is closed".into()));
        };
        // The derivation and the normalize pass run released from the
        // interpreter. The session lock stays held across the detached
        // call (a competing call detaches while blocking on it), so no
        // other call can replace the session's normalized tree before the
        // Python object build below.
        let outcome = py.detach(|| inner.parse_detached(text, edit));
        match outcome {
            VmParseOutcome::Ready { root, newlines } => {
                let mut keys = ShapeKeys::new(py)?;
                let none_object: Py<PyAny> = py.None();
                let build_started = Instant::now();
                let built = shaped_ast_to_py(
                    py,
                    &root,
                    inner.session.arena(),
                    text,
                    &newlines,
                    &mut keys,
                    none_object.as_ptr(),
                    0,
                );
                inner.last_build_us = build_started.elapsed().as_micros() as u64;
                keys.release();
                let pointer = built?;
                // SAFETY: a non-null pointer returned by the ffi
                // constructors is an owned Python reference.
                let value = unsafe { Bound::from_owned_ptr(py, pointer) };
                Ok(value.unbind())
            }
            VmParseOutcome::Rejected(message) => Err(raise_parsanol(py, message)),
        }
    }
}

#[pymethods]
impl VmSession {
    /// Open a session over `grammar_json`: a portable grammar wire (the
    /// string `parse_shaped` takes) or a checksum-verified artifact
    /// envelope; `entry` selects an envelope entry (None = the default
    /// entry). Raises `ParsanolError` when the grammar does not parse or
    /// does not compile to a bytecode-VM program.
    #[new]
    #[pyo3(signature = (grammar_json, entry=None))]
    fn new(
        py: Python<'_>,
        grammar_json: &Bound<'_, PyString>,
        entry: Option<&Bound<'_, PyString>>,
    ) -> PyResult<Self> {
        let source = cstring_from_str(py, grammar_json)?;
        let entry = match entry {
            Some(text) => Some(
                cstring_from_str(py, text)?
                    .into_string()
                    .map_err(|_| raise_parsanol(py, "entry is not valid UTF-8".into()))?,
            ),
            None => None,
        };
        let program = compile_vm_program(py, &source, entry)
            .map_err(|message| raise_parsanol(py, message))?;
        Ok(VmSession {
            inner: Mutex::new(Some(VmSessionInner {
                session: EngineVmSession::new(program),
                last_derive_us: 0,
                last_shape_us: 0,
                last_build_us: 0,
            })),
        })
    }

    /// Parse `input_text` from scratch (the session's first call), keeping
    /// the memo and arena for later edits. Returns the shaped tree as
    /// Python objects (equal to a fresh `parse_shaped` of the same input);
    /// raises `ParsanolError` on a rejected input (the session drops its
    /// tree and the next call cold-parses).
    fn parse<'py>(
        &self,
        py: Python<'py>,
        input_text: &Bound<'py, PyString>,
    ) -> PyResult<Py<PyAny>> {
        self.run_parse(py, input_text, None)
    }

    /// Re-parse after one edit: `input_text` is the document after
    /// replacing the byte span `[offset, offset + old_length)` with
    /// `new_length` bytes. The engine reuses every memo entry the edit did
    /// not touch and returns the tree a fresh parse of `input_text`
    /// produces; an edit that does not fit the session's state (or a
    /// program outside the reusable class) falls back to a cold parse
    /// (`stats()["cold"]`). Raises `ParsanolError` on a rejected input.
    fn parse_with_edit<'py>(
        &self,
        py: Python<'py>,
        input_text: &Bound<'py, PyString>,
        offset: usize,
        old_length: usize,
        new_length: usize,
    ) -> PyResult<Py<PyAny>> {
        self.run_parse(py, input_text, Some(Edit::replace(offset, old_length, new_length)))
    }

    /// Alias of [`parse_with_edit`](Self::parse_with_edit).
    #[pyo3(signature = (input_text, offset, old_length, new_length))]
    fn edit<'py>(
        &self,
        py: Python<'py>,
        input_text: &Bound<'py, PyString>,
        offset: usize,
        old_length: usize,
        new_length: usize,
    ) -> PyResult<Py<PyAny>> {
        self.parse_with_edit(py, input_text, offset, old_length, new_length)
    }

    /// The engine's session counters for the most recent parse: `hits`,
    /// `misses`, `stores`, `entries`, `kept_prefix`, `shifted_suffix`,
    /// `dropped`, `cold`, `compacted`, `memo_len`, `input_len`, `has_tree`,
    /// `compactions`, plus `last_derive_us` (wall-clock microseconds of
    /// the last engine derivation), `last_shape_us` (wall-clock
    /// microseconds of the shaped-tree pass: the engine's incremental
    /// `VmSession::normalize`), `last_build_us` (wall-clock microseconds of
    /// the Python object build), and the normalize cache counters
    /// `normalize_hits` / `normalize_misses` (raw containers answered from
    /// the engine's `NormalizeCache` vs re-normalized; the engine's
    /// `normalize_stats()` of the last normalize call).
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (
            stats,
            memo_len,
            input_len,
            has_tree,
            compactions,
            last_derive_us,
            last_shape_us,
            last_build_us,
            normalize_hits,
            normalize_misses,
        ) = {
            let guard = self.inner.lock_py_attached(py);
            let Some(inner) = guard.as_ref() else {
                return Err(raise_parsanol(py, "VmSession is closed".into()));
            };
            let normalize = inner.session.normalize_stats();
            (
                inner.session.last_stats(),
                inner.session.memo_len(),
                inner.session.input_len(),
                inner.session.has_tree(),
                inner.session.compactions(),
                inner.last_derive_us,
                inner.last_shape_us,
                inner.last_build_us,
                normalize.hits,
                normalize.misses,
            )
        };
        let dict = PyDict::new(py);
        dict.set_item("hits", stats.hits)?;
        dict.set_item("misses", stats.misses)?;
        dict.set_item("stores", stats.stores)?;
        dict.set_item("entries", stats.entries)?;
        dict.set_item("kept_prefix", stats.kept_prefix)?;
        dict.set_item("shifted_suffix", stats.shifted_suffix)?;
        dict.set_item("dropped", stats.dropped)?;
        dict.set_item("cold", stats.cold)?;
        dict.set_item("compacted", stats.compacted)?;
        dict.set_item("memo_len", memo_len)?;
        dict.set_item("input_len", input_len)?;
        dict.set_item("has_tree", has_tree)?;
        dict.set_item("compactions", compactions)?;
        dict.set_item("last_derive_us", last_derive_us)?;
        dict.set_item("last_shape_us", last_shape_us)?;
        dict.set_item("last_build_us", last_build_us)?;
        dict.set_item("normalize_hits", normalize_hits)?;
        dict.set_item("normalize_misses", normalize_misses)?;
        Ok(dict)
    }

    /// The length of the input the session's tree currently reflects.
    fn input_len(&self, py: Python<'_>) -> PyResult<usize> {
        let guard = self.inner.lock_py_attached(py);
        guard
            .as_ref()
            .map(|inner| inner.session.input_len())
            .ok_or_else(|| raise_parsanol(py, "VmSession is closed".into()))
    }

    /// Whether the session holds a tree (false after a failed parse).
    fn has_tree(&self, py: Python<'_>) -> PyResult<bool> {
        let guard = self.inner.lock_py_attached(py);
        guard
            .as_ref()
            .map(|inner| inner.session.has_tree())
            .ok_or_else(|| raise_parsanol(py, "VmSession is closed".into()))
    }

    /// Number of memo entries the session currently carries.
    fn memo_len(&self, py: Python<'_>) -> PyResult<usize> {
        let guard = self.inner.lock_py_attached(py);
        guard
            .as_ref()
            .map(|inner| inner.session.memo_len())
            .ok_or_else(|| raise_parsanol(py, "VmSession is closed".into()))
    }

    /// Number of arena compactions performed so far.
    fn compactions(&self, py: Python<'_>) -> PyResult<usize> {
        let guard = self.inner.lock_py_attached(py);
        guard
            .as_ref()
            .map(|inner| inner.session.compactions())
            .ok_or_else(|| raise_parsanol(py, "VmSession is closed".into()))
    }

    /// Release the engine session (its arena and memo). Idempotent; further
    /// calls raise `ParsanolError`.
    fn close(&self, py: Python<'_>) {
        let pending = {
            let mut guard = self.inner.lock_py_attached(py);
            guard.take()
        };
        if let Some(inner) = pending {
            py.detach(move || drop(inner));
        }
    }

    /// Whether the session was closed.
    #[getter]
    fn closed(&self, py: Python<'_>) -> bool {
        self.inner.lock_py_attached(py).is_none()
    }
}

impl Drop for VmSession {
    fn drop(&mut self) {
        self.inner.get_mut().take();
    }
}

#[pymodule(gil_used = false)]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("NativeError", py.get_type::<NativeError>())?;
    module.add("_VocabFallback", py.get_type::<VocabFallback>())?;
    module.add_class::<MaskSession>()?;
    module.add_class::<PackedArtifact>()?;
    module.add_class::<VmSession>()?;
    module.add_function(wrap_pyfunction!(parse_shaped, module)?)?;
    module.add_function(wrap_pyfunction!(parse_shaped_json, module)?)?;
    module.add_function(wrap_pyfunction!(mask_open, module)?)?;
    module.add_function(wrap_pyfunction!(mask_step, module)?)?;
    module.add_function(wrap_pyfunction!(mask_advance, module)?)?;
    module.add_function(wrap_pyfunction!(mask_advance_forced, module)?)?;
    module.add_function(wrap_pyfunction!(mask_accepting, module)?)?;
    module.add_function(wrap_pyfunction!(mask_step_dispatch, module)?)?;
    module.add_function(wrap_pyfunction!(mask_advance_dispatch, module)?)?;
    register_dispatch_entries(module)?;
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
