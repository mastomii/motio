//! Keep the window at the video's aspect ratio while the user resizes it, so
//! the picture fills it with no black bars.
//!
//! Windows asks the window for every step of a resize (`WM_SIZING`, with the
//! proposed rectangle). A subclass procedure adjusts that rectangle before it
//! is applied, so the window never shows a wrong size and nothing flickers.
//! The ratio lives in a global: 0 = unlocked (also while maximised or
//! fullscreen, where the size isn't the user's to drag).

use std::sync::atomic::{AtomicU64, Ordering};

/// Locked client aspect (width / height, f64 bits); 0 = free.
static ASPECT: AtomicU64 = AtomicU64::new(0);

pub fn set(aspect: Option<f64>) {
    let v = aspect.filter(|a| a.is_finite() && *a > 0.1 && *a < 10.0).unwrap_or(0.0);
    ASPECT.store(v.to_bits(), Ordering::Release);
}

fn get() -> Option<f64> {
    let a = f64::from_bits(ASPECT.load(Ordering::Acquire));
    (a > 0.0).then_some(a)
}

// edges in WM_SIZING's wParam
const LEFT: usize = 1;
const RIGHT: usize = 2;
const TOP: usize = 3;
const TOPLEFT: usize = 4;
const TOPRIGHT: usize = 5;
const BOTTOM: usize = 6;
const BOTTOMLEFT: usize = 7;
const BOTTOMRIGHT: usize = 8;

/// The window rectangle (l, t, r, b) Windows proposes while dragging `edge`,
/// corrected so its client area (rect minus `frame` width/height) has
/// `aspect`. The edge being dragged leads; the opposite side stays put.
fn adjust(edge: usize, (l, t, r, b): (i32, i32, i32, i32), (fw, fh): (i32, i32), aspect: f64) -> (i32, i32, i32, i32) {
    let (mut l, mut t, mut r, mut b) = (l, t, r, b);
    let cw = (r - l - fw).max(1) as f64;
    let ch = (b - t - fh).max(1) as f64;
    match edge {
        // dragging a side edge: width leads
        LEFT | RIGHT => b = t + (cw / aspect).round() as i32 + fh,
        // top or bottom edge: height leads
        TOP | BOTTOM => r = l + (ch * aspect).round() as i32 + fw,
        // corners: follow whichever side moved more, keep the opposite corner put
        TOPLEFT | TOPRIGHT | BOTTOMLEFT | BOTTOMRIGHT => {
            let (nw, nh) = if cw / ch > aspect { (ch * aspect, ch) } else { (cw, cw / aspect) };
            let (nw, nh) = (nw.round() as i32 + fw, nh.round() as i32 + fh);
            if edge == TOPLEFT || edge == BOTTOMLEFT {
                l = r - nw;
            } else {
                r = l + nw;
            }
            if edge == TOPLEFT || edge == TOPRIGHT {
                t = b - nh;
            } else {
                b = t + nh;
            }
        }
        _ => {}
    }
    (l, t, r, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_video_shape() {
        let a = 3840.0 / 1608.0;
        let ratio = |(l, t, r, b): (i32, i32, i32, i32)| (r - l) as f64 / (b - t) as f64;
        for (edge, rect) in [(RIGHT, (100, 100, 1700, 1300)), (BOTTOM, (100, 100, 1700, 500)), (BOTTOMRIGHT, (100, 100, 2500, 1900)), (TOPLEFT, (100, 100, 2500, 1900))] {
            let out = adjust(edge, rect, (0, 0), a);
            println!("edge {edge}: {rect:?} -> {out:?} ratio {:.3}", ratio(out));
            assert!((ratio(out) - a).abs() < 0.01, "edge {edge}: {out:?}");
        }
        // the anchored corner doesn't move
        let out = adjust(TOPLEFT, (100, 100, 2500, 1900), (0, 0), a);
        assert_eq!((out.2, out.3), (2500, 1900));
        // a window frame is left out of the ratio
        let out = adjust(RIGHT, (0, 0, 1616, 900), (16, 39), a);
        assert!((((out.2 - out.0 - 16) as f64) / ((out.3 - out.1 - 39) as f64) - a).abs() < 0.01);
    }
}

#[cfg(windows)]
mod imp {
    use super::get;
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use winit::window::Window;

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        l: i32,
        t: i32,
        r: i32,
        b: i32,
    }

    type SubProc = unsafe extern "system" fn(isize, u32, usize, isize, usize, usize) -> isize;

    #[link(name = "comctl32")]
    unsafe extern "system" {
        fn SetWindowSubclass(hwnd: isize, proc: SubProc, id: usize, data: usize) -> i32;
        fn DefSubclassProc(hwnd: isize, msg: u32, w: usize, l: isize) -> isize;
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetWindowRect(hwnd: isize, r: *mut Rect) -> i32;
        fn GetClientRect(hwnd: isize, r: *mut Rect) -> i32;
    }

    const WM_SIZING: u32 = 0x0214;

    unsafe extern "system" fn proc(hwnd: isize, msg: u32, w: usize, l: isize, _id: usize, _data: usize) -> isize {
        if msg == WM_SIZING && l != 0 {
            if let Some(aspect) = get() {
                unsafe {
                    let r = &mut *(l as *mut Rect);
                    // window frame around the client area (0 for Motio's own frame)
                    let (mut wr, mut cr) = (Rect::default(), Rect::default());
                    GetWindowRect(hwnd, &mut wr);
                    GetClientRect(hwnd, &mut cr);
                    let fw = (wr.r - wr.l) - (cr.r - cr.l);
                    let fh = (wr.b - wr.t) - (cr.b - cr.t);
                    (r.l, r.t, r.r, r.b) = super::adjust(w, (r.l, r.t, r.r, r.b), (fw, fh), aspect);
                }
                return 1;
            }
        }
        unsafe { DefSubclassProc(hwnd, msg, w, l) }
    }

    pub fn install(window: &Window) {
        let Ok(h) = window.window_handle() else { return };
        if let RawWindowHandle::Win32(h) = h.as_raw() {
            let ok = unsafe { SetWindowSubclass(h.hwnd.get(), proc, 0x4d6f74, 0) };
            if ok == 0 {
                log::warn!("aspect lock unavailable (SetWindowSubclass failed)");
            }
        }
    }
}

#[cfg(windows)]
pub use imp::install;

#[cfg(not(windows))]
pub fn install(_: &winit::window::Window) {}
