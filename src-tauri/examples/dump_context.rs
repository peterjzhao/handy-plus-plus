//! Takes one on-screen context snapshot and prints it as JSON.
//!
//!     cargo run --example dump_context -- [--pid N] [--delay-ms N] [--no-visible] [--show-text]
//!
//! Extra: `--deadline-ms N` overrides the 150 ms deadline, `--repeat N` takes
//! N snapshots in one process and prints each `capture_ms` (warm timings, as
//! inside the app) before the last snapshot, `--log` prints the collector's
//! debug log (counts and timings only) to stderr.
//!
//! Test-only: `--warm-up` calls `warm_up()` first and prints how long it took;
//! `--set-caret N` / `--set-selection N,LEN` set `AXSelectedTextRange` on the
//! focused element of `--pid` before capturing (never part of `capture`).
//!
//! `--pid` reads that app in the background without bringing it forward.
//! By default every text field is replaced by its character count; pass
//! `--show-text` to print the text itself.

use std::time::Duration;

use handy_app_lib::context::collector::{capture, warm_up};
use handy_app_lib::context::CaptureOptions;
use serde_json::{json, Value};

struct StderrLog;

impl log::Log for StderrLog {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        if record.target().contains("context") {
            eprintln!("[{}] {}", record.level(), record.args());
        }
    }
    fn flush(&self) {}
}

fn usage() -> ! {
    eprintln!(
        "usage: dump_context [--pid N] [--delay-ms N] [--deadline-ms N] [--repeat N] [--no-visible] [--show-text] [--log]"
    );
    std::process::exit(2);
}

fn count(value: &Value) -> Value {
    match value {
        Value::String(s) => json!(s.chars().count()),
        Value::Array(items) => Value::Array(items.iter().map(count).collect()),
        other => other.clone(),
    }
}

fn main() {
    let mut opts = CaptureOptions::default();
    let mut delay_ms = 0_u64;
    let mut show_text = false;
    let mut repeat = 1_u64;
    let mut warm = false;
    let mut set_range: Option<(isize, isize)> = None;
    let mut press_menu: Option<String> = None;
    let mut close_matching: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || -> u64 {
            args.next()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| usage())
        };
        match arg.as_str() {
            "--pid" => opts.target_pid = Some(number() as i32),
            "--delay-ms" => delay_ms = number(),
            "--deadline-ms" => opts.deadline = Duration::from_millis(number()),
            "--no-visible" => opts.read_visible_text = false,
            "--show-text" => show_text = true,
            "--repeat" => repeat = number().max(1),
            "--warm-up" => warm = true,
            "--press-menu" => press_menu = Some(args.next().unwrap_or_else(|| usage())),
            "--focused-window-title" => {
                let Some(pid) = opts.target_pid else { usage() };
                println!(
                    "{}",
                    json!({ "focused_window_title": test_ax::focused_window_title(pid) })
                );
                return;
            }
            "--count-windows-matching" => {
                let m = args.next().unwrap_or_else(|| usage());
                let Some(pid) = opts.target_pid else { usage() };
                println!(
                    "{}",
                    json!({ "windows_matching": test_ax::count_windows_matching(pid, &m) })
                );
                return;
            }
            "--close-window-matching" => {
                close_matching = Some(args.next().unwrap_or_else(|| usage()))
            }
            "--set-caret" => set_range = Some((number() as isize, 0)),
            "--set-selection" => {
                let v = args.next().unwrap_or_else(|| usage());
                let (a, b) = v.split_once(',').unwrap_or_else(|| usage());
                set_range = Some((
                    a.parse().unwrap_or_else(|_| usage()),
                    b.parse().unwrap_or_else(|_| usage()),
                ));
            }
            "--log" => {
                let _ = log::set_logger(&StderrLog);
                log::set_max_level(log::LevelFilter::Debug);
            }
            _ => usage(),
        }
    }
    if delay_ms > 0 {
        std::thread::sleep(Duration::from_millis(delay_ms));
    }
    if let Some(title) = press_menu {
        let Some(pid) = opts.target_pid else { usage() };
        let status = test_ax::press_menu_item(pid, &title);
        println!("{}", json!({ "press_menu_status": status }));
        return;
    }
    if let Some(marker) = close_matching {
        let Some(pid) = opts.target_pid else { usage() };
        let closed = test_ax::close_windows_matching(pid, &marker);
        println!("{}", json!({ "windows_closed": closed }));
        return;
    }
    if let Some((location, length)) = set_range {
        let Some(pid) = opts.target_pid else { usage() };
        let status = set_selection(pid, location, length);
        if status != 0 {
            eprintln!("setting AXSelectedTextRange failed: {status}");
            std::process::exit(1);
        }
    }
    if warm {
        let t = std::time::Instant::now();
        warm_up();
        println!(
            "{}",
            json!({ "warm_up_ms": t.elapsed().as_secs_f64() * 1000.0 })
        );
    }

    let mut context = capture(&opts);
    if repeat > 1 {
        let mut timings = vec![context.capture_ms];
        for _ in 1..repeat {
            context = capture(&opts);
            timings.push(context.capture_ms);
        }
        println!("{}", json!({ "capture_ms_runs": timings }));
    }
    let mut value = serde_json::to_value(&context).expect("context serialises");
    if !show_text {
        if let Value::Object(map) = &mut value {
            for key in [
                "window_title",
                "documents",
                "url",
                "text_before",
                "selected_text",
                "text_after",
                "visible_text",
            ] {
                if let Some(v) = map.get_mut(key) {
                    *v = count(v);
                }
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&value).expect("json prints")
    );
}

/// Test-only: sets `AXSelectedTextRange` on the focused element of `pid`.
#[cfg(target_os = "macos")]
fn set_selection(pid: i32, location: isize, length: isize) -> i32 {
    use std::ffi::c_void;
    type Ref = *const c_void;
    #[repr(C)]
    struct CfRange {
        location: isize,
        length: isize,
    }
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXUIElementCreateApplication(pid: i32) -> Ref;
        fn AXUIElementCopyAttributeValue(element: Ref, attribute: Ref, value: *mut Ref) -> i32;
        fn AXUIElementSetAttributeValue(element: Ref, attribute: Ref, value: Ref) -> i32;
        fn AXValueCreate(value_type: u32, value: *const c_void) -> Ref;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFStringCreateWithCString(alloc: Ref, s: *const std::ffi::c_char, enc: u32) -> Ref;
        fn CFRelease(value: Ref);
    }
    // SAFETY: test-only FFI with checked results; leaks are irrelevant in a
    // one-shot tool.
    unsafe {
        let name = |s: &std::ffi::CStr| {
            CFStringCreateWithCString(std::ptr::null(), s.as_ptr(), 0x0800_0100)
        };
        let app = AXUIElementCreateApplication(pid);
        let mut focused: Ref = std::ptr::null();
        let status = AXUIElementCopyAttributeValue(app, name(c"AXFocusedUIElement"), &mut focused);
        if status != 0 || focused.is_null() {
            return if status != 0 { status } else { -1 };
        }
        let range = CfRange { location, length };
        let value = AXValueCreate(4, (&range as *const CfRange).cast());
        let status = AXUIElementSetAttributeValue(focused, name(c"AXSelectedTextRange"), value);
        CFRelease(value);
        CFRelease(focused);
        CFRelease(app);
        status
    }
}

#[cfg(not(target_os = "macos"))]
fn set_selection(_pid: i32, _location: isize, _length: isize) -> i32 {
    -1
}

/// Test-only Accessibility actions for live checks: press a menu item or a
/// window's close button in a background app, without activating it.
#[cfg(target_os = "macos")]
mod test_ax {
    use std::ffi::{c_void, CStr};
    type Ref = *const c_void;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXUIElementCreateApplication(pid: i32) -> Ref;
        fn AXUIElementCopyAttributeValue(element: Ref, attribute: Ref, value: *mut Ref) -> i32;
        fn AXUIElementPerformAction(element: Ref, action: Ref) -> i32;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFStringCreateWithCString(alloc: Ref, s: *const std::ffi::c_char, enc: u32) -> Ref;
        fn CFStringCreateWithBytes(
            alloc: Ref,
            bytes: *const u8,
            len: isize,
            enc: u32,
            external: u8,
        ) -> Ref;
        fn CFEqual(a: Ref, b: Ref) -> u8;
        fn CFGetTypeID(v: Ref) -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFArrayGetTypeID() -> usize;
        fn CFArrayGetCount(a: Ref) -> isize;
        fn CFArrayGetValueAtIndex(a: Ref, i: isize) -> Ref;
        fn CFStringGetLength(s: Ref) -> isize;
        fn CFStringGetCharacters(s: Ref, range: Range, buf: *mut u16);
    }

    #[repr(C)]
    struct Range(isize, isize);

    // Leaks are irrelevant in a one-shot test tool.
    unsafe fn name(s: &CStr) -> Ref {
        CFStringCreateWithCString(std::ptr::null(), s.as_ptr(), 0x0800_0100)
    }
    unsafe fn attr(el: Ref, n: &CStr) -> Option<Ref> {
        let mut v: Ref = std::ptr::null();
        (AXUIElementCopyAttributeValue(el, name(n), &mut v) == 0 && !v.is_null()).then_some(v)
    }
    unsafe fn children(el: Ref) -> Vec<Ref> {
        match attr(el, c"AXChildren") {
            Some(a) if CFGetTypeID(a) == CFArrayGetTypeID() => (0..CFArrayGetCount(a))
                .map(|i| CFArrayGetValueAtIndex(a, i))
                .collect(),
            _ => Vec::new(),
        }
    }
    unsafe fn text(v: Ref) -> Option<String> {
        if CFGetTypeID(v) != CFStringGetTypeID() {
            return None;
        }
        let n = CFStringGetLength(v);
        let mut buf = vec![0u16; n.max(0) as usize];
        CFStringGetCharacters(v, Range(0, n), buf.as_mut_ptr());
        Some(String::from_utf16_lossy(&buf))
    }

    pub fn press_menu_item(pid: i32, title: &str) -> i32 {
        unsafe {
            let app = AXUIElementCreateApplication(pid);
            let Some(bar) = attr(app, c"AXMenuBar") else {
                return -1;
            };
            let want = CFStringCreateWithBytes(
                std::ptr::null(),
                title.as_ptr(),
                title.len() as isize,
                0x0800_0100,
                0,
            );
            let mut stack = vec![(bar, 0)];
            while let Some((el, depth)) = stack.pop() {
                if let Some(t) = attr(el, c"AXTitle") {
                    if depth > 1 && CFEqual(t, want) != 0 {
                        return AXUIElementPerformAction(el, name(c"AXPress"));
                    }
                }
                if depth < 4 {
                    stack.extend(children(el).into_iter().map(|c| (c, depth + 1)));
                }
            }
            -2
        }
    }

    /// Prints a window title: use only on windows the test opened itself.
    pub fn focused_window_title(pid: i32) -> Option<String> {
        unsafe {
            let app = AXUIElementCreateApplication(pid);
            let w = attr(app, c"AXFocusedWindow")?;
            attr(w, c"AXTitle").and_then(|t| text(t))
        }
    }

    pub fn close_windows_matching(pid: i32, marker: &str) -> usize {
        windows_matching(pid, marker, true)
    }

    pub fn count_windows_matching(pid: i32, marker: &str) -> usize {
        windows_matching(pid, marker, false)
    }

    fn windows_matching(pid: i32, marker: &str, close: bool) -> usize {
        let marker = marker.to_lowercase();
        let mut closed = 0;
        unsafe {
            let app = AXUIElementCreateApplication(pid);
            // AXWindows can come back empty for a background app, so the
            // focused and main windows are looked at too.
            let mut all: Vec<Ref> = Vec::new();
            if let Some(windows) = attr(app, c"AXWindows") {
                if CFGetTypeID(windows) == CFArrayGetTypeID() {
                    all.extend(
                        (0..CFArrayGetCount(windows)).map(|i| CFArrayGetValueAtIndex(windows, i)),
                    );
                }
            }
            for name in [c"AXFocusedWindow", c"AXMainWindow"] {
                if let Some(w) = attr(app, name) {
                    if !all.iter().any(|known| CFEqual(*known, w) != 0) {
                        all.push(w);
                    }
                }
            }
            for w in all {
                let title = attr(w, c"AXTitle")
                    .and_then(|t| text(t))
                    .unwrap_or_default();
                if title.to_lowercase().contains(&marker) {
                    if !close {
                        closed += 1;
                        continue;
                    }
                    if let Some(button) = attr(w, c"AXCloseButton") {
                        if AXUIElementPerformAction(button, name(c"AXPress")) == 0 {
                            closed += 1;
                        }
                    }
                }
            }
        }
        closed
    }
}

#[cfg(not(target_os = "macos"))]
mod test_ax {
    pub fn press_menu_item(_pid: i32, _title: &str) -> i32 {
        -1
    }
    pub fn close_windows_matching(_pid: i32, _marker: &str) -> usize {
        0
    }
    pub fn count_windows_matching(_pid: i32, _marker: &str) -> usize {
        0
    }
    pub fn focused_window_title(_pid: i32) -> Option<String> {
        None
    }
}
