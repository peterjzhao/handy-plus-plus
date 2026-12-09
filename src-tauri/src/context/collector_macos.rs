//! macOS collector: one bounded Accessibility snapshot of the target app.
//!
//! Adapted from Hex (github.com/anomalyco/hex), src/accessibility.rs,
//! MIT licence, Copyright (c) 2026 Christopher Langton. See
//! THIRD_PARTY_NOTICES.md at the repository root.
//!
//! Bindings are hand-declared against the ApplicationServices and
//! CoreFoundation frameworks (as Hex and `secure_input.rs` do); the running
//! application is looked up through `objc2-app-kit`.
//!
//! Every Accessibility call goes through [`Ax`], which refuses calls once the
//! deadline has passed and gives every element a messaging timeout no longer
//! than the time left, so a hung app cannot hold the capture much past it.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_void, CStr};
use std::hash::{Hash, Hasher};
use std::ptr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use objc2_app_kit::{NSRunningApplication, NSWorkspace};

use super::{
    append_bounded, cap_chars, caret_ranges, document_basename, is_browser_bundle,
    is_chromium_bundle, is_excluded_bundle, is_private_marker, reduce_url, utf16_window, FieldRead,
    FieldWant, Keep, UnitRange, MAX_TITLE_CHARS, OWN_BUNDLE_ID,
};
use crate::context::types::{CaptureOptions, DictationContext, SkipReason};

type CfTypeRef = *const c_void;
type AxUiElementRef = *const c_void;

const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
/// `kAXValueTypeCFRange`.
const AX_VALUE_CF_RANGE: u32 = 4;
/// `kCFNumberSInt64Type`.
const CF_NUMBER_SINT64_TYPE: isize = 4;
/// `kAXErrorCannotComplete`: the app did not answer in time (or at all).
const AX_ERROR_CANNOT_COMPLETE: i32 = -25204;

/// Text around the caret, in UTF-16 units.
const MAX_BEFORE: i64 = 1_000;
const MAX_SELECTION: i64 = 2_000;
const MAX_AFTER: i64 = 1_000;
/// A focused field this small may be read whole when the app does not
/// answer `AXStringForRange`.
const MAX_WHOLE_VALUE: i64 = 4_000;

/// Visible-text walk budgets.
const MAX_TEXT_NODES: usize = 1_500;
const MAX_TEXT_DEPTH: usize = 40;
const MAX_TEXT_BYTES: usize = 32 * 1024;
const MAX_VALUE_CHARS: i64 = 4 * 1024;
/// Upper bound on any single Accessibility message.
const MAX_MESSAGE_TIMEOUT: Duration = Duration::from_millis(100);
/// Lower bound (0 would mean the system default of 6 s).
const MIN_MESSAGE_TIMEOUT: Duration = Duration::from_millis(5);
/// How much of a window title the private-marker check reads from its start.
const MAX_TITLE_CHECK_UNITS: usize = 4_096;
/// Most levels walked up from the focused element looking for a web area.
const MAX_PARENT_DEPTH: usize = 64;
/// Roles whose `AXValue` is text worth reading in the visible-text walk.
const TEXT_ROLES: &[&str] = &[
    "AXStaticText",
    "AXTextField",
    "AXTextArea",
    "AXComboBox",
    "AXHeading",
];

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CfRange {
    location: isize,
    length: isize,
}

#[repr(C)]
struct CfArrayCallBacks {
    version: isize,
    retain: *const c_void,
    release: *const c_void,
    copy_description: *const c_void,
    equal: *const c_void,
}

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> bool;
    fn AXUIElementCreateApplication(pid: i32) -> AxUiElementRef;
    fn AXUIElementGetTypeID() -> usize;
    fn AXUIElementCopyAttributeValue(
        element: AxUiElementRef,
        attribute: CfTypeRef,
        value: *mut CfTypeRef,
    ) -> i32;
    fn AXUIElementCopyMultipleAttributeValues(
        element: AxUiElementRef,
        attributes: CfTypeRef,
        options: u32,
        values: *mut CfTypeRef,
    ) -> i32;
    fn AXUIElementSetMessagingTimeout(element: AxUiElementRef, timeout_in_seconds: f32) -> i32;
    fn AXUIElementSetAttributeValue(
        element: AxUiElementRef,
        attribute: CfTypeRef,
        value: CfTypeRef,
    ) -> i32;
    fn AXUIElementCopyParameterizedAttributeValue(
        element: AxUiElementRef,
        parameterized_attribute: CfTypeRef,
        parameter: CfTypeRef,
        result: *mut CfTypeRef,
    ) -> i32;
    fn AXValueGetTypeID() -> usize;
    fn AXValueCreate(value_type: u32, value: *const c_void) -> CfTypeRef;
    fn AXValueGetValue(value: CfTypeRef, value_type: u32, value_out: *mut c_void) -> bool;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFGetTypeID(value: CfTypeRef) -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFNumberGetValue(number: CfTypeRef, kind: isize, value: *mut c_void) -> u8;
    fn CFStringGetTypeID() -> usize;
    fn CFStringGetLength(value: CfTypeRef) -> isize;
    fn CFStringGetCharacters(value: CfTypeRef, range: CfRange, buffer: *mut u16);
    fn CFStringCreateWithCString(
        allocator: *const c_void,
        string: *const c_char,
        encoding: u32,
    ) -> CfTypeRef;
    fn CFURLGetTypeID() -> usize;
    fn CFURLGetString(url: CfTypeRef) -> CfTypeRef;
    fn CFRelease(value: CfTypeRef);
    fn CFRetain(value: CfTypeRef) -> CfTypeRef;
    fn CFEqual(left: CfTypeRef, right: CfTypeRef) -> u8;
    fn CFArrayGetTypeID() -> usize;
    fn CFArrayGetCount(array: CfTypeRef) -> isize;
    fn CFArrayGetValueAtIndex(array: CfTypeRef, index: isize) -> CfTypeRef;
    fn CFArrayCreate(
        allocator: *const c_void,
        values: *const CfTypeRef,
        count: isize,
        callbacks: *const CfArrayCallBacks,
    ) -> CfTypeRef;
    static kCFTypeArrayCallBacks: CfArrayCallBacks;
    static kCFBooleanTrue: CfTypeRef;
}

/// An owned (retained) Core Foundation object.
struct Cf(CfTypeRef);

impl Drop for Cf {
    fn drop(&mut self) {
        // SAFETY: only constructed from non-null, retained references.
        unsafe { CFRelease(self.0) };
    }
}

impl Cf {
    fn type_is(&self, type_id: usize) -> bool {
        // SAFETY: a live CF object.
        unsafe { CFGetTypeID(self.0) == type_id }
    }

    fn same_as(&self, other: &Cf) -> bool {
        // SAFETY: both are live CF objects.
        unsafe { CFEqual(self.0, other.0) != 0 }
    }
}

fn cf_str(name: &CStr) -> Option<Cf> {
    // SAFETY: a NUL-terminated UTF-8 string; returns a retained CFString.
    let s =
        unsafe { CFStringCreateWithCString(ptr::null(), name.as_ptr(), CF_STRING_ENCODING_UTF8) };
    (!s.is_null()).then(|| Cf(s))
}

/// A CFArray of attribute names, for `AXUIElementCopyMultipleAttributeValues`.
fn cf_name_array(names: &[&CStr]) -> Option<Cf> {
    let strings: Vec<Cf> = names.iter().map(|n| cf_str(n)).collect::<Option<_>>()?;
    let raw: Vec<CfTypeRef> = strings.iter().map(|s| s.0).collect();
    // SAFETY: `raw` holds `raw.len()` live CFStrings; the array retains them.
    let array = unsafe {
        CFArrayCreate(
            ptr::null(),
            raw.as_ptr(),
            raw.len() as isize,
            &kCFTypeArrayCallBacks,
        )
    };
    (!array.is_null()).then(|| Cf(array))
}

fn is_ax_element(value: &Cf) -> bool {
    // SAFETY: plain type query on a live CF object.
    value.type_is(unsafe { AXUIElementGetTypeID() })
}

/// A CFString's text when it is at most `max_units` UTF-16 units long; the
/// length is checked before anything is converted.
fn cf_string_max(value: &Cf, max_units: i64) -> Option<String> {
    // SAFETY: type checked before the length query.
    if !value.type_is(unsafe { CFStringGetTypeID() }) {
        return None;
    }
    if unsafe { CFStringGetLength(value.0) } as i64 > max_units {
        return None;
    }
    cf_string(value)
}

/// A CFString's text, or `None` for any other type.
fn cf_string(value: &Cf) -> Option<String> {
    // SAFETY: type checked before use.
    if !value.type_is(unsafe { CFStringGetTypeID() }) {
        return None;
    }
    let len = unsafe { CFStringGetLength(value.0) };
    cf_string_units(value, len.max(0) as usize, Keep::Head)
}

/// At most `max_units` UTF-16 units of a CFString, from `keep`'s end.
fn cf_string_units(value: &Cf, max_units: usize, keep: Keep) -> Option<String> {
    // SAFETY: type checked before use.
    if !value.type_is(unsafe { CFStringGetTypeID() }) {
        return None;
    }
    let length = unsafe { CFStringGetLength(value.0) };
    if length < 0 {
        return None;
    }
    let kept = (length as usize).min(max_units);
    if kept == 0 {
        return Some(String::new());
    }
    // A surrogate half left at the cut edge is dropped by `utf16_window`.
    let location = match keep {
        Keep::Head => 0,
        Keep::Tail => length - kept as isize,
    };
    let mut units = vec![0_u16; kept];
    // SAFETY: the range lies within the string and `units` holds exactly it.
    unsafe {
        CFStringGetCharacters(
            value.0,
            CfRange {
                location,
                length: kept as isize,
            },
            units.as_mut_ptr(),
        )
    };
    Some(utf16_window(&units, kept, keep))
}

fn cf_number(value: &Cf) -> Option<i64> {
    // SAFETY: type checked before use; `n` is an SInt64.
    if !value.type_is(unsafe { CFNumberGetTypeID() }) {
        return None;
    }
    let mut n = 0_i64;
    let ok =
        unsafe { CFNumberGetValue(value.0, CF_NUMBER_SINT64_TYPE, (&mut n as *mut i64).cast()) };
    (ok != 0).then_some(n)
}

fn cf_range(value: &Cf) -> Option<UnitRange> {
    // SAFETY: type checked before use; `range` has CFRange's layout.
    if !value.type_is(unsafe { AXValueGetTypeID() }) {
        return None;
    }
    let mut range = CfRange::default();
    let ok = unsafe {
        AXValueGetValue(
            value.0,
            AX_VALUE_CF_RANGE,
            (&mut range as *mut CfRange).cast(),
        )
    };
    ok.then_some(UnitRange {
        location: range.location as i64,
        length: range.length as i64,
    })
}

/// A CFURL or CFString value as text.
fn cf_url(value: &Cf) -> Option<String> {
    // SAFETY: type checked; CFURLGetString follows the Get rule, `value`
    // keeps the string alive while it is retained into a `Cf`.
    if value.type_is(unsafe { CFURLGetTypeID() }) {
        let s = unsafe { CFURLGetString(value.0) };
        if s.is_null() {
            return None;
        }
        let s = Cf(unsafe { CFRetain(s) });
        return cf_string(&s);
    }
    cf_string(value)
}

/// The first `limit` items of a CFArray, each retained.
fn cf_array_items(array: &Cf, limit: usize) -> Vec<Cf> {
    // SAFETY: type checked before use; Get rule items are retained.
    if !array.type_is(unsafe { CFArrayGetTypeID() }) {
        return Vec::new();
    }
    let count = unsafe { CFArrayGetCount(array.0) }.max(0) as usize;
    (0..count.min(limit))
        .filter_map(|i| {
            let item = unsafe { CFArrayGetValueAtIndex(array.0, i as isize) };
            (!item.is_null()).then(|| Cf(unsafe { CFRetain(item) }))
        })
        .collect()
}

/// All Accessibility traffic for one capture, bounded by its deadline.
struct Ax {
    deadline: Instant,
    /// Some call could not complete (timeout or hung app) or the deadline
    /// passed.
    timed_out: bool,
    calls: u32,
    /// Status of the most recent call, for debug logging.
    last_status: i32,
}

impl Ax {
    fn remaining(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }

    fn expired(&mut self) -> bool {
        if Instant::now() >= self.deadline {
            self.timed_out = true;
            true
        } else {
            false
        }
    }

    /// Gives an element a messaging timeout no longer than the time left.
    /// `None` when the value is not an AXUIElement.
    fn bound(&self, element: Cf) -> Option<Cf> {
        if !is_ax_element(&element) {
            return None;
        }
        self.arm(&element);
        Some(element)
    }

    /// Re-arms an element's messaging timeout to the time left, right before
    /// a call, so no single call can run much past the deadline. Local call,
    /// no round trip.
    fn arm(&self, element: &Cf) {
        // Never on anything but a per-app element: on the system-wide element
        // this would change the process-wide default.
        if !is_ax_element(element) {
            return;
        }
        let t = self
            .remaining()
            .clamp(MIN_MESSAGE_TIMEOUT, MAX_MESSAGE_TIMEOUT);
        // SAFETY: a live AXUIElement (type checked).
        unsafe { AXUIElementSetMessagingTimeout(element.0, t.as_secs_f32()) };
    }

    fn note(&mut self, status: i32) {
        self.last_status = status;
        self.calls += 1;
        if status == AX_ERROR_CANNOT_COMPLETE {
            self.timed_out = true;
        }
    }

    fn attr(&mut self, element: &Cf, name: &CStr) -> Option<Cf> {
        if self.expired() {
            return None;
        }
        let attribute = cf_str(name)?;
        self.arm(element);
        let mut value = ptr::null();
        // SAFETY: live element and CFString; on success `value` is retained.
        let status = unsafe { AXUIElementCopyAttributeValue(element.0, attribute.0, &mut value) };
        self.note(status);
        (status == 0 && !value.is_null()).then(|| Cf(value))
    }

    fn element(&mut self, element: &Cf, name: &CStr) -> Option<Cf> {
        let child = self.attr(element, name)?;
        self.bound(child)
    }

    /// At most `max_units` UTF-16 units of a string attribute, from its start.
    fn string_head(&mut self, element: &Cf, name: &CStr, max_units: usize) -> Option<String> {
        self.attr(element, name)
            .and_then(|v| cf_string_units(&v, max_units, Keep::Head))
    }

    fn url(&mut self, element: &Cf, name: &CStr) -> Option<String> {
        self.attr(element, name).and_then(|v| cf_url(&v))
    }

    /// Several attributes in one round trip. Missing ones come back as `None`.
    fn multi(&mut self, element: &Cf, names: &Cf, count: usize) -> Option<Vec<Option<Cf>>> {
        if self.expired() {
            return None;
        }
        self.arm(element);
        let mut values = ptr::null();
        // SAFETY: live element and a CFArray of CFStrings; `values` is
        // retained on success.
        let status =
            unsafe { AXUIElementCopyMultipleAttributeValues(element.0, names.0, 0, &mut values) };
        self.note(status);
        if status != 0 || values.is_null() {
            return None;
        }
        let values = Cf(values);
        let mut items = cf_array_items(&values, count)
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>();
        items.resize_with(count, || None);
        // An attribute the element lacks comes back as an AXValue holding an
        // error; the typed readers reject those.
        Some(items)
    }

    /// `AXStringForRange`, at most the range's own length kept from `keep`'s end.
    fn string_for_range(&mut self, element: &Cf, range: UnitRange, keep: Keep) -> Option<String> {
        if self.expired() || range.length <= 0 {
            return None;
        }
        let cf_range = CfRange {
            location: range.location as isize,
            length: range.length as isize,
        };
        // SAFETY: AXValueCreate copies the CFRange and returns a retained object.
        let parameter =
            unsafe { AXValueCreate(AX_VALUE_CF_RANGE, (&cf_range as *const CfRange).cast()) };
        if parameter.is_null() {
            return None;
        }
        let parameter = Cf(parameter);
        let attribute = cf_str(c"AXStringForRange")?;
        self.arm(element);
        let mut value = ptr::null();
        // SAFETY: live element, CFString name and AXValue parameter.
        let status = unsafe {
            AXUIElementCopyParameterizedAttributeValue(
                element.0,
                attribute.0,
                parameter.0,
                &mut value,
            )
        };
        self.note(status);
        if status != 0 || value.is_null() {
            return None;
        }
        cf_string_units(&Cf(value), range.length as usize, keep)
    }
}

fn is_secure_role(role: Option<&str>, subrole: Option<&str>) -> bool {
    role == Some("AXSecureTextField") || subrole == Some("AXSecureTextField")
}

/// Processes whose `AXManualAccessibility` was switched on, keyed by pid and
/// launch time so a reused pid does not inherit the mark.
static MANUAL_AX_DONE: Mutex<Vec<(i32, i64)>> = Mutex::new(Vec::new());

/// Switches on Chromium's web accessibility tree, once per process. Marked
/// done only when the call succeeds, so a busy app is asked again at the next
/// capture. Returns true if it was switched on by this call (the tree may
/// still be building).
fn enable_manual_accessibility(ax: &mut Ax, target: &Target, application: &Cf) -> bool {
    let key = (target.pid, target.launch_secs);
    let already = MANUAL_AX_DONE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key);
    if already || ax.expired() {
        return false;
    }
    let Some(attribute) = cf_str(c"AXManualAccessibility") else {
        return false;
    };
    ax.arm(application);
    // SAFETY: live application element, CFString name, shared constant.
    // Never `AXEnhancedUserInterface`: it breaks window animations.
    let status =
        unsafe { AXUIElementSetAttributeValue(application.0, attribute.0, kCFBooleanTrue) };
    ax.note(status);
    log::debug!("context capture: AXManualAccessibility set (status {status})");
    if status != 0 {
        return false;
    }
    let mut done = MANUAL_AX_DONE.lock().unwrap_or_else(|e| e.into_inner());
    done.retain(|(pid, _)| *pid != target.pid);
    done.push(key);
    if done.len() > 256 {
        done.remove(0);
    }
    true
}

/// Whether the bundle embeds Chromium, cached per bundle path so a slow
/// volume costs at most one look.
fn is_chromium_cached(path: &std::path::Path) -> bool {
    static CACHE: Mutex<Option<HashMap<std::path::PathBuf, bool>>> = Mutex::new(None);
    if let Some(hit) = CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(path).copied())
    {
        return hit;
    }
    let result = is_chromium_bundle(path);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = cache.get_or_insert_with(HashMap::new);
    if map.len() > 512 {
        map.clear();
    }
    map.insert(path.to_path_buf(), result);
    result
}

struct Target {
    pid: i32,
    app_name: Option<String>,
    bundle_id: Option<String>,
    bundle_path: Option<std::path::PathBuf>,
    /// Launch time in whole seconds (0 if unknown), to tell reused pids apart.
    launch_secs: i64,
}

fn target_app(target_pid: Option<i32>) -> Option<Target> {
    let app: objc2::rc::Retained<NSRunningApplication> = match target_pid {
        Some(pid) => NSRunningApplication::runningApplicationWithProcessIdentifier(pid)?,
        None => NSWorkspace::sharedWorkspace().frontmostApplication()?,
    };
    let pid = app.processIdentifier();
    if pid <= 0 {
        return None;
    }
    Some(Target {
        pid,
        app_name: app.localizedName().map(|s| s.to_string()),
        bundle_id: app.bundleIdentifier().map(|s| s.to_string()),
        bundle_path: app
            .bundleURL()
            .and_then(|u| u.path())
            .map(|p| std::path::PathBuf::from(p.to_string())),
        launch_secs: app
            .launchDate()
            .map(|d| d.timeIntervalSince1970() as i64)
            .unwrap_or(0),
    })
}

/// See `collector::warm_up`. Reads only identities and role names.
pub(super) fn warm_up() {
    // SAFETY: plain query.
    if !unsafe { AXIsProcessTrusted() } {
        return;
    }
    let _ = crate::secure_input::is_enabled_now();
    let target = target_app(None);
    if let Some(t) = &target {
        // Fill the same bundle-check cache the capture uses.
        let _ = t.bundle_path.as_deref().map(is_chromium_cached);
    }
    let mut ax = Ax {
        deadline: Instant::now() + Duration::from_millis(200),
        timed_out: false,
        calls: 0,
        last_status: 0,
    };
    // Open the first Accessibility connection with a role query (a fixed
    // name, no text) on the frontmost app, or on Finder when the frontmost
    // app is this one or excluded. The system-wide element is not used: a
    // messaging timeout set on it would become the process-wide default.
    let own = std::process::id() as i32;
    let pid = target
        .filter(|t| {
            let bundle = t.bundle_id.as_deref().unwrap_or("");
            t.pid != own
                && !bundle.eq_ignore_ascii_case(OWN_BUNDLE_ID)
                && !is_excluded_bundle(bundle, &[])
        })
        .map(|t| t.pid)
        .or_else(|| {
            let finder = objc2_foundation::NSString::from_str("com.apple.finder");
            NSRunningApplication::runningApplicationsWithBundleIdentifier(&finder)
                .firstObject()
                .map(|a| a.processIdentifier())
                .filter(|p| *p > 0 && *p != own)
        });
    let Some(pid) = pid else { return };
    // SAFETY: returns a retained element (or null).
    let raw = unsafe { AXUIElementCreateApplication(pid) };
    if !raw.is_null() {
        if let Some(application) = ax.bound(Cf(raw)) {
            let _ = ax.string_head(&application, c"AXRole", 64);
        }
    }
}

fn with_app(mut ctx: DictationContext, target: &Target) -> DictationContext {
    ctx.app_name = target.app_name.clone();
    ctx.bundle_id = target.bundle_id.clone();
    ctx
}

/// Steps 1 and 2 of every read: permission, secure input, and an app that
/// may be read. A refusal names the app when one was found.
fn readable_target(
    target_pid: Option<i32>,
    excluded: &[String],
) -> Result<Target, (SkipReason, Option<Target>)> {
    // SAFETY: plain query.
    if !unsafe { AXIsProcessTrusted() } {
        return Err((SkipReason::NoPermission, None));
    }
    if crate::secure_input::is_enabled_now() {
        return Err((SkipReason::SecureInput, None));
    }
    let Some(target) = target_app(target_pid) else {
        return Err((SkipReason::NoFocus, None));
    };
    let own_pid = std::process::id() as i32;
    let bundle = target.bundle_id.as_deref().unwrap_or("");
    if target.pid == own_pid || bundle.eq_ignore_ascii_case(OWN_BUNDLE_ID) {
        return Err((SkipReason::OwnApp, Some(target)));
    }
    if is_excluded_bundle(bundle, excluded) {
        return Err((SkipReason::ExcludedApp, Some(target)));
    }
    Ok(target)
}

/// The focused window's title: the part kept (capped), and the start and
/// end of it for the private-marker check.
fn window_title(ax: &mut Ax, window: &Cf) -> (Option<String>, Option<String>) {
    let Some(value) = ax.attr(window, c"AXTitle") else {
        return (None, None);
    };
    // The marker check sees the start and the end of the title (Safari
    // appends ", Private Browsing"), even when the kept title is cut.
    let head = cf_string_units(&value, MAX_TITLE_CHECK_UNITS, Keep::Head);
    let tail = cf_string_units(&value, 256, Keep::Tail);
    let check = format!(
        "{} {}",
        head.as_deref().unwrap_or(""),
        tail.as_deref().unwrap_or("")
    );
    let kept = head
        .map(|t| cap_chars(t.trim(), MAX_TITLE_CHARS))
        .filter(|t| !t.is_empty());
    (kept, Some(check))
}

/// Why a window must not be read as private, if it must not. A browser
/// must show a readable window and title, without a private marker in the
/// title or in the window's own controls; anything less is refused. Other
/// apps: a missing title is normal.
fn private_window(
    ax: &mut Ax,
    window: Option<&Cf>,
    title: Option<&str>,
    title_check: Option<&str>,
    browser: bool,
) -> Option<&'static str> {
    match (window, title) {
        _ if title_check.is_some_and(is_private_marker) => Some("title marker"),
        (Some(window), Some(_)) if browser => {
            window_chrome_is_private(ax, window).then_some("marker in window controls")
        }
        (None, _) if browser => Some("browser window unreadable"),
        (_, None) if browser => Some("browser window title unreadable"),
        _ => None,
    }
}

pub(super) fn capture(opts: &CaptureOptions, started: Instant) -> DictationContext {
    // 1 and 2. Refuse early; the target app.
    let target = match readable_target(opts.target_pid, &opts.excluded_bundle_ids) {
        Ok(target) => target,
        Err((reason, None)) => return DictationContext::skipped(reason),
        Err((reason, Some(target))) => return with_app(DictationContext::skipped(reason), &target),
    };
    let bundle = target.bundle_id.as_deref().unwrap_or("");

    let mut ax = Ax {
        deadline: started + opts.deadline,
        timed_out: false,
        calls: 0,
        last_status: 0,
    };
    // SAFETY: returns a retained element (or null).
    let raw = unsafe { AXUIElementCreateApplication(target.pid) };
    if raw.is_null() {
        return with_app(DictationContext::skipped(SkipReason::NoFocus), &target);
    }
    let Some(application) = ax.bound(Cf(raw)) else {
        return with_app(DictationContext::skipped(SkipReason::NoFocus), &target);
    };
    log::debug!(
        "context capture: target resolved at {} ms",
        started.elapsed().as_millis()
    );

    // 3. Chromium / Electron: ask for the web accessibility tree.
    let chromium = target
        .bundle_path
        .as_deref()
        .is_some_and(is_chromium_cached);
    let just_enabled = chromium && enable_manual_accessibility(&mut ax, &target, &application);
    let browser = is_browser_bundle(bundle);

    let mut ctx = with_app(DictationContext::default(), &target);

    // 5 (window identity first, so a private window is refused before any text
    // is read).
    let window = ax
        .element(&application, c"AXFocusedWindow")
        .or_else(|| ax.element(&application, c"AXMainWindow"));
    log::debug!(
        "context capture: window {} (status {}) at {} ms",
        window.is_some(),
        ax.last_status,
        started.elapsed().as_millis()
    );
    let mut title_check: Option<String> = None;
    if let Some(window) = &window {
        (ctx.window_title, title_check) = window_title(&mut ax, window);
    }
    // A private browsing window is refused before any text is read.
    let private = private_window(
        &mut ax,
        window.as_ref(),
        ctx.window_title.as_deref(),
        title_check.as_deref(),
        browser,
    );
    if let Some(why) = private {
        log::debug!("context capture: window refused ({why})");
        return with_app(DictationContext::skipped(SkipReason::ExcludedApp), &target);
    }

    // 4. Focused element and the text around its caret.
    let mut focused = ax.element(&application, c"AXFocusedUIElement");
    if just_enabled && focused.is_none() && !ax.expired() {
        // The tree is being built; one short retry inside the deadline.
        let pause = (ax.remaining() / 4).min(Duration::from_millis(30));
        std::thread::sleep(pause);
        focused = ax.element(&application, c"AXFocusedUIElement");
    }
    log::debug!(
        "context capture: focused {} (status {}) at {} ms",
        focused.is_some(),
        ax.last_status,
        started.elapsed().as_millis()
    );
    if focused.is_none() && window.is_none() {
        let reason = if ax.timed_out {
            SkipReason::Timeout
        } else {
            SkipReason::NoFocus
        };
        return with_app(DictationContext::skipped(reason), &target);
    }

    if let Some(field) = &focused {
        match read_caret(&mut ax, field, &mut ctx, CAPTURE_LIMITS) {
            CaretOutcome::Secure => {
                return with_app(DictationContext::skipped(SkipReason::SecureField), &target);
            }
            CaretOutcome::Read { .. } | CaretOutcome::Nothing => {}
        }
    }

    // 5. Documents and URL.
    let mut documents: Vec<String> = Vec::new();
    for element in [focused.as_ref(), window.as_ref()].into_iter().flatten() {
        for name in [c"AXDocument", c"AXFilename"] {
            if let Some(base) = ax.url(element, name).as_deref().and_then(document_basename) {
                if !documents.iter().any(|d| d.eq_ignore_ascii_case(&base)) {
                    documents.push(base);
                }
            }
        }
    }
    ctx.documents = documents;
    let mut web_area = None;
    if let Some(field) = &focused {
        let (url, area) = web_url_above(&mut ax, field);
        ctx.url = url.as_deref().and_then(reduce_url);
        web_area = area;
    }

    // 6. Visible text.
    if opts.read_visible_text {
        if let Some(window) = &window {
            let (text, url) = visible_text(&mut ax, window, web_area.as_ref(), focused.as_ref());
            ctx.visible_text = text;
            if ctx.url.is_none() {
                ctx.url = url.as_deref().and_then(reduce_url);
            }
        }
    }

    log::debug!(
        "context capture: {} AX calls, timed_out={}, chromium={}, just_enabled={}",
        ax.calls,
        ax.timed_out,
        chromium,
        just_enabled
    );
    if ctx.is_empty() && ax.timed_out {
        return with_app(DictationContext::skipped(SkipReason::Timeout), &target);
    }
    ctx
}

enum CaretOutcome {
    Secure,
    /// Some text was read; `complete` when every wanted part was.
    Read {
        complete: bool,
    },
    Nothing,
}

/// Most UTF-16 units read before the caret, of the selection, and after it.
#[derive(Clone, Copy)]
struct CaretLimits {
    before: i64,
    selection: i64,
    after: i64,
}

const CAPTURE_LIMITS: CaretLimits = CaretLimits {
    before: MAX_BEFORE,
    selection: MAX_SELECTION,
    after: MAX_AFTER,
};

fn read_caret(
    ax: &mut Ax,
    field: &Cf,
    ctx: &mut DictationContext,
    limits: CaretLimits,
) -> CaretOutcome {
    const NAMES: [&CStr; 4] = [
        c"AXRole",
        c"AXSubrole",
        c"AXSelectedTextRange",
        c"AXNumberOfCharacters",
    ];
    let Some(names) = cf_name_array(&NAMES) else {
        return CaretOutcome::Nothing;
    };
    let values = match ax.multi(field, &names, NAMES.len()) {
        Some(v) => v,
        None => {
            // Some apps do not answer the batched call: ask one by one.
            vec![
                ax.attr(field, NAMES[0]),
                ax.attr(field, NAMES[1]),
                ax.attr(field, NAMES[2]),
                ax.attr(field, NAMES[3]),
            ]
        }
    };
    let role = values[0].as_ref().and_then(cf_string);
    let subrole = values[1].as_ref().and_then(cf_string);
    if is_secure_role(role.as_deref(), subrole.as_deref()) {
        return CaretOutcome::Secure;
    }
    let selection = values[2].as_ref().and_then(cf_range);
    let total = values[3].as_ref().and_then(cf_number);
    log::debug!(
        "context capture: focused role {:?}/{:?}, selection range {}, length {:?}",
        role,
        subrole,
        selection.is_some(),
        total
    );
    let Some(selection) = selection else {
        return CaretOutcome::Nothing;
    };
    let Some(ranges) = caret_ranges(
        selection,
        total,
        limits.before,
        limits.selection,
        limits.after,
    ) else {
        return CaretOutcome::Nothing;
    };

    let mut read_any = false;
    let mut range_failed = false;
    for (range, keep, slot) in [
        (ranges.before, Keep::Tail, &mut ctx.text_before),
        (ranges.selected, Keep::Head, &mut ctx.selected_text),
        (ranges.after, Keep::Head, &mut ctx.text_after),
    ] {
        let Some(range) = range else { continue };
        match ax.string_for_range(field, range, keep) {
            Some(text) => {
                read_any |= !text.is_empty();
                *slot = text;
            }
            None => range_failed = true,
        }
    }

    // Fallback for fields that do not answer `AXStringForRange`: a small
    // value may be read whole and sliced here.
    if range_failed && !read_any && total.is_some_and(|t| t <= MAX_WHOLE_VALUE) {
        if let Some(value) = ax.attr(field, c"AXValue") {
            // SAFETY: plain type query.
            if value.type_is(unsafe { CFStringGetTypeID() })
                && unsafe { CFStringGetLength(value.0) } as i64 <= MAX_WHOLE_VALUE
            {
                if let Some(text) = cf_string(&value) {
                    let units: Vec<u16> = text.encode_utf16().collect();
                    let slice = |r: Option<UnitRange>, keep: Keep| -> String {
                        r.and_then(|r| {
                            let start = (r.location as usize).min(units.len());
                            let end = ((r.location + r.length) as usize).min(units.len());
                            (start < end)
                                .then(|| utf16_window(&units[start..end], end - start, keep))
                        })
                        .unwrap_or_default()
                    };
                    ctx.text_before = slice(ranges.before, Keep::Tail);
                    ctx.selected_text = slice(ranges.selected, Keep::Head);
                    ctx.text_after = slice(ranges.after, Keep::Head);
                    read_any = true;
                    range_failed = false;
                }
            }
        }
    }
    if read_any {
        CaretOutcome::Read {
            complete: !range_failed,
        }
    } else {
        CaretOutcome::Nothing
    }
}

/// The `AXURL` of the outermost `AXWebArea` above `start`, so focus inside an
/// iframe still reports the page itself.
fn web_url_above(ax: &mut Ax, start: &Cf) -> (Option<String>, Option<Cf>) {
    const NAMES: [&CStr; 3] = [c"AXRole", c"AXParent", c"AXURL"];
    let Some(names) = cf_name_array(&NAMES) else {
        return (None, None);
    };
    let mut url = None;
    let mut area: Option<Cf> = None;
    // SAFETY: retaining a live element.
    let mut element = Cf(unsafe { CFRetain(start.0) });
    for _ in 0..MAX_PARENT_DEPTH {
        let Some(mut values) = ax.multi(&element, &names, NAMES.len()) else {
            break;
        };
        let role = values[0].as_ref().and_then(cf_string);
        match role.as_deref() {
            Some("AXWebArea") => {
                if let Some(u) = values[2]
                    .as_ref()
                    .and_then(cf_url)
                    .filter(|u| !u.is_empty())
                {
                    url = Some(u);
                }
                // SAFETY: retaining a live element.
                area = Some(Cf(unsafe { CFRetain(element.0) }));
            }
            Some("AXWindow") | Some("AXApplication") => break,
            _ => {}
        }
        match values[1].take() {
            Some(parent) => match ax.bound(parent) {
                Some(parent) => element = parent,
                None => break,
            },
            _ => break,
        }
    }
    (url, area)
}

/// Most elements of a browser window's own controls looked at for a private
/// marker, and how deep.
const MAX_CHROME_NODES: usize = 250;
const MAX_CHROME_DEPTH: usize = 8;

/// Whether a browser window's own controls (toolbar, tab strip, buttons) carry
/// a private-browsing marker, for windows whose title does not. Web content
/// is not entered. Fails closed: if the deadline passes first, the window
/// counts as private.
fn window_chrome_is_private(ax: &mut Ax, window: &Cf) -> bool {
    const NAMES: [&CStr; 7] = [
        c"AXRole",
        c"AXTitle",
        c"AXDescription",
        c"AXHelp",
        c"AXPlaceholderValue",
        c"AXIdentifier",
        c"AXChildren",
    ];
    let Some(names) = cf_name_array(&NAMES) else {
        return true;
    };
    let mut queue: VecDeque<(Cf, usize)> = VecDeque::new();
    // SAFETY: retaining a live element.
    queue.push_back((Cf(unsafe { CFRetain(window.0) }), 0));
    let mut visited = 0;
    while let Some((element, depth)) = queue.pop_front() {
        if ax.expired() {
            return true;
        }
        if visited >= MAX_CHROME_NODES {
            break;
        }
        visited += 1;
        let Some(mut values) = ax.multi(&element, &names, NAMES.len()) else {
            continue;
        };
        let role = values[0].as_ref().and_then(cf_string);
        if role.as_deref() == Some("AXWebArea") {
            continue;
        }
        // The window's own title was checked already.
        let first = if depth == 0 { 2 } else { 1 };
        for value in values[first..6].iter().flatten() {
            if cf_string_max(value, 512).is_some_and(|s| is_private_marker(&s)) {
                return true;
            }
        }
        if depth >= MAX_CHROME_DEPTH {
            continue;
        }
        if let Some(children) = values[6].take() {
            let room = MAX_CHROME_NODES.saturating_sub(visited + queue.len());
            for child in cf_array_items(&children, room) {
                if let Some(child) = ax.bound(child) {
                    queue.push_back((child, depth + 1));
                }
            }
        }
    }
    false
}

fn hash_str(s: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// Breadth-first walk of the focused window collecting static text, values,
/// titles and descriptions. When the focus is inside web content, the walk
/// starts at that page's outermost web area, so toolbars and sidebars do not
/// use up the budget first, and then spends what is left on the rest of the
/// window. Returns the text and the URL of the first web area met.
fn visible_text(
    ax: &mut Ax,
    window: &Cf,
    web_area: Option<&Cf>,
    focused: Option<&Cf>,
) -> (String, Option<String>) {
    const NAMES: [&CStr; 7] = [
        c"AXRole",
        c"AXSubrole",
        c"AXTitle",
        c"AXDescription",
        c"AXNumberOfCharacters",
        c"AXChildren",
        c"AXURL",
    ];
    let mut text = String::new();
    let mut url = None;
    let Some(names) = cf_name_array(&NAMES) else {
        return (text, url);
    };
    let mut seen: HashSet<u64> = HashSet::new();
    let mut queue: VecDeque<(Cf, usize)> = VecDeque::new();
    // Roots in order: the web area (if any), then the window.
    let mut roots: Vec<&Cf> = vec![window];
    if let Some(area) = web_area {
        roots.push(area);
    }
    let mut window_root = false;
    let mut visited = 0_usize;

    'walk: loop {
        let Some((element, depth)) = queue.pop_front().or_else(|| {
            let root = roots.pop()?;
            window_root = std::ptr::eq(root, window);
            if window_root && web_area.is_some() {
                log::debug!(
                    "context capture: web area walk {} nodes, {} bytes",
                    visited,
                    text.len()
                );
            }
            // SAFETY: retaining a live element.
            Some((Cf(unsafe { CFRetain(root.0) }), 0))
        }) else {
            break;
        };
        if visited >= MAX_TEXT_NODES || text.len() >= MAX_TEXT_BYTES || ax.expired() {
            break;
        }
        visited += 1;
        let Some(mut values) = ax.multi(&element, &names, NAMES.len()) else {
            continue;
        };
        let role = values[0].as_ref().and_then(cf_string);
        let subrole = values[1].as_ref().and_then(cf_string);
        if is_secure_role(role.as_deref(), subrole.as_deref()) {
            continue; // skip the whole subtree
        }
        // The web area was walked first; do not walk it again from the window.
        if window_root
            && depth > 0
            && role.as_deref() == Some("AXWebArea")
            && web_area.is_some_and(|a| a.same_as(&element))
        {
            continue;
        }
        let is_focused = focused.is_some_and(|f| f.same_as(&element));
        if role.as_deref() == Some("AXWebArea") && url.is_none() {
            url = values[6]
                .as_ref()
                .and_then(cf_url)
                .filter(|u| !u.is_empty());
        }

        let mut pieces: Vec<String> = Vec::with_capacity(3);
        let numchars = values[4].as_ref().and_then(cf_number);
        // The focused field's text around the caret is already in
        // before/after. A field larger than that window (a document, a
        // terminal's scrollback) still contributes what is visible of it.
        let focused_beyond_caret =
            is_focused && numchars.is_some_and(|n| n > MAX_BEFORE + MAX_AFTER);
        if focused_beyond_caret {
            if let Some(v) = element_value(ax, &element, numchars) {
                pieces.push(v);
            }
        }
        if !is_focused && depth > 0 {
            let text_role = role.as_deref().is_some_and(|r| TEXT_ROLES.contains(&r));
            if text_role || numchars.is_some() {
                if let Some(v) = element_value(ax, &element, numchars) {
                    pieces.push(v);
                }
            }
            for i in [2, 3] {
                if let Some(s) = values[i]
                    .as_ref()
                    .and_then(|v| cf_string_max(v, MAX_VALUE_CHARS))
                {
                    pieces.push(s);
                }
            }
        }
        for piece in pieces {
            let trimmed = piece.trim();
            if trimmed.is_empty() || !seen.insert(hash_str(trimmed)) {
                continue;
            }
            if !append_bounded(&mut text, trimmed, MAX_TEXT_BYTES) {
                break 'walk;
            }
        }

        if depth >= MAX_TEXT_DEPTH {
            continue;
        }
        let room = MAX_TEXT_NODES.saturating_sub(visited + queue.len());
        if room == 0 {
            continue;
        }
        if let Some(children) = values[5].take() {
            for child in cf_array_items(&children, room) {
                if let Some(child) = ax.bound(child) {
                    queue.push_back((child, depth + 1));
                }
            }
        }
    }
    log::debug!(
        "context capture: visible walk {} nodes, {} bytes",
        visited,
        text.len()
    );
    (text, url)
}

/// An element's `AXValue` as text. A value over `MAX_VALUE_CHARS` (a
/// document, a terminal's scrollback) contributes only its
/// `AXVisibleCharacterRange`, and nothing when the app names none.
fn element_value(ax: &mut Ax, element: &Cf, numchars: Option<i64>) -> Option<String> {
    if let Some(n) = numchars {
        if n > MAX_VALUE_CHARS {
            let range = ax
                .attr(element, c"AXVisibleCharacterRange")
                .and_then(|v| cf_range(&v))?;
            if range.location < 0 || range.length <= 0 {
                return None;
            }
            let range = UnitRange {
                location: range.location,
                length: range.length.min(MAX_VALUE_CHARS),
            };
            return ax.string_for_range(element, range, Keep::Head);
        }
    }
    let value = ax.attr(element, c"AXValue")?;
    // SAFETY: plain type query; length checked before copying out.
    if !value.type_is(unsafe { CFStringGetTypeID() }) {
        return None;
    }
    if unsafe { CFStringGetLength(value.0) } as i64 > MAX_VALUE_CHARS {
        return None;
    }
    cf_string(&value)
}

// ---------------------------------------------------------------------------
// The text around the caret right before a paste (Handy++ fitting a paste).
// Same refusals as the capture; nothing read here is logged or kept.
// ---------------------------------------------------------------------------

/// The text just before the caret (or the selection) of the focused field
/// and just after it, read under the capture's refusals within `deadline`.
/// `None` when anything is refused, unreadable or late. `expected` is the
/// app and window title the dictation's own capture read: the browser
/// private-window walk is skipped only when both still match.
pub(super) fn read_around_caret(
    excluded: &[String],
    expected: Option<(&str, Option<&str>)>,
    deadline: Duration,
    max_before: i64,
    max_after: i64,
) -> Option<(String, String)> {
    let target = readable_target(None, excluded).ok()?;
    let bundle = target.bundle_id.as_deref().unwrap_or("");
    let mut ax = Ax {
        deadline: Instant::now() + deadline,
        timed_out: false,
        calls: 0,
        last_status: 0,
    };
    // SAFETY: returns a retained element (or null).
    let raw = unsafe { AXUIElementCreateApplication(target.pid) };
    if raw.is_null() {
        return None;
    }
    let application = ax.bound(Cf(raw))?;
    let window = ax
        .element(&application, c"AXFocusedWindow")
        .or_else(|| ax.element(&application, c"AXMainWindow"));
    let (title, title_check) = match &window {
        Some(window) => window_title(&mut ax, window),
        None => (None, None),
    };
    // The capture checked this very window at the key press when the app
    // and title are unchanged; a title marker is still looked for.
    // Accepted gap: an incognito window with the same title, switched to
    // mid-dictation, skips the walk (the text read stays in memory only).
    let same_window = expected.is_some_and(|(expected_bundle, expected_title)| {
        expected_bundle.eq_ignore_ascii_case(bundle)
            && expected_title.is_some()
            && title.as_deref() == expected_title
    });
    if private_window(
        &mut ax,
        window.as_ref(),
        title.as_deref(),
        title_check.as_deref(),
        is_browser_bundle(bundle) && !same_window,
    )
    .is_some()
    {
        return None;
    }
    let focused = ax.element(&application, c"AXFocusedUIElement")?;
    let mut ctx = DictationContext::default();
    let limits = CaretLimits {
        before: max_before,
        selection: 0,
        after: max_after,
    };
    let outcome = read_caret(&mut ax, &focused, &mut ctx, limits);
    log::debug!(
        "paste fit: field read in {} AX calls, timed_out={}",
        ax.calls,
        ax.timed_out
    );
    match outcome {
        CaretOutcome::Read { complete: true } if !ax.timed_out => {
            Some((ctx.text_before, ctx.text_after))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The field a dictation was pasted into, read again while the user edits it
// (Handy++ learning from corrections). Same refusals and time limits as the
// capture; nothing read here is logged.
// ---------------------------------------------------------------------------

/// Time limit for one read of the watched field.
const FIELD_READ_DEADLINE: Duration = Duration::from_millis(150);
/// UTF-16 units read on each side of the wanted part.
const WATCH_MARGIN: i64 = 200;
/// Most units read in one go.
const MAX_WATCH_READ: i64 = 16_000;

/// The focused text element, bound at the first read.
pub(super) struct FieldWatch {
    excluded: Vec<String>,
    /// The app the dictation's capture read; another app is refused.
    expected_bundle: Option<String>,
    bound: Option<(i32, Cf, Cf)>,
    /// Length and selection at the last text read.
    last: Option<(i64, UnitRange)>,
}

impl FieldWatch {
    pub(super) fn new(excluded: Vec<String>, expected_bundle: Option<String>) -> Self {
        Self {
            excluded,
            expected_bundle,
            bound: None,
            last: None,
        }
    }

    pub(super) fn read(&mut self, want: FieldWant) -> FieldRead {
        let first = self.bound.is_none();
        let target = match readable_target(None, &self.excluded) {
            Ok(target) => target,
            // Another app came to the front.
            Err((SkipReason::NoFocus | SkipReason::OwnApp | SkipReason::ExcludedApp, _))
                if !first =>
            {
                return FieldRead::FocusLost
            }
            Err(_) => return FieldRead::Refused,
        };
        let mut ax = Ax {
            deadline: Instant::now() + FIELD_READ_DEADLINE,
            timed_out: false,
            calls: 0,
            last_status: 0,
        };
        let field = match self.bound.take() {
            Some((pid, application, element)) => {
                if pid != target.pid {
                    return FieldRead::FocusLost;
                }
                let focused = ax.element(&application, c"AXFocusedUIElement");
                let still = focused.as_ref().is_some_and(|f| f.same_as(&element));
                let timed_out = ax.timed_out;
                self.bound = Some((pid, application, element));
                match (still, focused) {
                    (true, _) => {}
                    (false, None) if timed_out => return FieldRead::Slow,
                    (false, _) => return FieldRead::FocusLost,
                }
                let Some((_, _, element)) = &self.bound else {
                    return FieldRead::Refused;
                };
                read_field_text(&mut ax, element, want, &mut self.last)
            }
            None => {
                let bundle = target.bundle_id.as_deref().unwrap_or("");
                if self
                    .expected_bundle
                    .as_deref()
                    .is_some_and(|b| !b.eq_ignore_ascii_case(bundle))
                {
                    return FieldRead::Refused;
                }
                // SAFETY: returns a retained element (or null).
                let raw = unsafe { AXUIElementCreateApplication(target.pid) };
                if raw.is_null() {
                    return FieldRead::Refused;
                }
                let Some(application) = ax.bound(Cf(raw)) else {
                    return FieldRead::Refused;
                };
                let window = ax
                    .element(&application, c"AXFocusedWindow")
                    .or_else(|| ax.element(&application, c"AXMainWindow"));
                let (title, title_check) = match &window {
                    Some(window) => window_title(&mut ax, window),
                    None => (None, None),
                };
                if private_window(
                    &mut ax,
                    window.as_ref(),
                    title.as_deref(),
                    title_check.as_deref(),
                    is_browser_bundle(bundle),
                )
                .is_some()
                {
                    return FieldRead::Refused;
                }
                let Some(element) = ax.element(&application, c"AXFocusedUIElement") else {
                    return FieldRead::Refused;
                };
                let read = read_field_text(&mut ax, &element, want, &mut self.last);
                if matches!(read, FieldRead::Text { .. }) {
                    self.bound = Some((target.pid, application, element));
                }
                read
            }
        };
        log::trace!(
            "correction watch: read in {} AX calls, timed_out={}",
            ax.calls,
            ax.timed_out
        );
        match field {
            FieldRead::Slow if first => FieldRead::Refused,
            other => other,
        }
    }
}

/// The wanted part of a focused element's text (plus [`WATCH_MARGIN`] on
/// each side) and its caret, or why not. `Unchanged` when length and
/// selection match `last`, without reading the text.
fn read_field_text(
    ax: &mut Ax,
    field: &Cf,
    want: FieldWant,
    last: &mut Option<(i64, UnitRange)>,
) -> FieldRead {
    const NAMES: [&CStr; 4] = [
        c"AXRole",
        c"AXSubrole",
        c"AXSelectedTextRange",
        c"AXNumberOfCharacters",
    ];
    let Some(names) = cf_name_array(&NAMES) else {
        return FieldRead::Refused;
    };
    let values = match ax.multi(field, &names, NAMES.len()) {
        Some(v) => v,
        None if ax.timed_out => return FieldRead::Slow,
        None => NAMES.iter().map(|name| ax.attr(field, name)).collect(),
    };
    let role = values[0].as_ref().and_then(cf_string);
    let subrole = values[1].as_ref().and_then(cf_string);
    if is_secure_role(role.as_deref(), subrole.as_deref()) {
        return FieldRead::Refused;
    }
    let selection = values[2]
        .as_ref()
        .and_then(cf_range)
        .filter(|s| s.location >= 0 && s.length >= 0);
    // Without a length the field cannot be read in parts; it is not read
    // whole instead.
    let Some(total) = values[3].as_ref().and_then(cf_number).filter(|t| *t >= 0) else {
        return if ax.timed_out {
            FieldRead::Slow
        } else {
            FieldRead::Refused
        };
    };
    if let (Some(sel), Some((was_total, was_sel))) = (selection, *last) {
        if was_total == total && was_sel == sel {
            return FieldRead::Unchanged;
        }
    }
    let caret = selection.map(|s| s.location + s.length);
    let (from, to) = match want {
        FieldWant::BeforeCaret(units) => {
            let Some(caret) = caret else {
                return FieldRead::Refused;
            };
            (caret - units as i64 - WATCH_MARGIN, caret + WATCH_MARGIN)
        }
        FieldWant::Span { start, len } => (
            start as i64 - WATCH_MARGIN,
            (start + len) as i64 + WATCH_MARGIN,
        ),
    };
    let from = from.clamp(0, total);
    let to = to.clamp(from, total).min(from + MAX_WATCH_READ);
    let text = if to > from {
        ax.string_for_range(
            field,
            UnitRange {
                location: from,
                length: to - from,
            },
            Keep::Head,
        )
    } else {
        Some(String::new())
    };
    let Some(text) = text else {
        return if ax.timed_out {
            FieldRead::Slow
        } else {
            FieldRead::Refused
        };
    };
    *last = selection.map(|sel| (total, sel));
    let caret = caret.and_then(|c| unit_to_char_index(&text, c - from));
    FieldRead::Text {
        text,
        base: from as usize,
        at_start: from == 0,
        at_end: to == total,
        caret,
    }
}

/// The char index of UTF-16 offset `units` in `text`, if it falls on a char
/// boundary inside it.
fn unit_to_char_index(text: &str, units: i64) -> Option<usize> {
    if units < 0 {
        return None;
    }
    let mut seen = 0_i64;
    for (index, c) in text.chars().enumerate() {
        if seen == units {
            return Some(index);
        }
        seen += c.len_utf16() as i64;
    }
    (seen == units).then(|| text.chars().count())
}
