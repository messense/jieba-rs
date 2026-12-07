//! Reusable per-thread scratch buffer pools and `MaybeUninit` slice helpers.

use std::cell::Cell;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::thread::LocalKey;

/// Maximum retained capacity (in bytes) per scratch `Vec` between calls.
pub(crate) const SCRATCH_BUDGET: usize = 4 << 20;

/// Drop `buf` if its allocation grew past `max_bytes`, so a thread that once
/// handled a huge input does not pin that memory forever.
#[inline(always)]
pub(crate) fn release_if_huge<T>(buf: &mut Vec<T>, max_bytes: usize) {
    if buf.capacity() * std::mem::size_of::<T>() > max_bytes {
        *buf = Vec::new();
    }
}

/// Convert an initialized `MaybeUninit<T>` slice into `&[T]`.
///
/// # Safety
/// Every element in `slice` must be initialized.
#[inline(always)]
pub(crate) unsafe fn assume_init_slice<T>(slice: &[MaybeUninit<T>]) -> &[T] {
    // SAFETY: `MaybeUninit<T>` is `#[repr(transparent)]` over `T`, and the caller guarantees initialization.
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const T, slice.len()) }
}

/// Convert an initialized `MaybeUninit<T>` slice into `&mut [T]`.
///
/// # Safety
/// Every element in `slice` must be initialized.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn assume_init_slice_mut<T>(slice: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: `MaybeUninit<T>` is `#[repr(transparent)]` over `T`, and the caller guarantees initialization.
    unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut T, slice.len()) }
}

/// A per-thread scratch struct that can shed excess capacity when returned to its pool.
pub(crate) trait ScratchBuf: Default + 'static {
    fn trim(&mut self, max_bytes: usize);
}

/// Thread-local storage slot backing a [`Pooled`] scratch buffer.
pub(crate) type TlsSlot<T> = LocalKey<Cell<Option<Box<T>>>>;

/// RAII handle to a `Box<T>` checked out from a thread-local [`TlsSlot`].
///
/// On drop (including during unwinding), excess capacity is trimmed via
/// [`ScratchBuf::trim`] and the allocation is returned to the thread-local slot.
pub(crate) struct Pooled<T: ScratchBuf> {
    pool: &'static TlsSlot<T>,
    buf: Option<Box<T>>,
}

impl<T: ScratchBuf> Pooled<T> {
    /// Check out the thread-local scratch buffer, allocating a fresh one if empty.
    #[inline(always)]
    pub(crate) fn take(pool: &'static TlsSlot<T>) -> Self {
        let buf = pool.try_with(Cell::take).ok().flatten().unwrap_or_default();
        Self { pool, buf: Some(buf) }
    }

    /// Cold out-of-line checkout for stack-first buffers that only spill on large inputs.
    #[cold]
    #[inline(never)]
    pub(crate) fn take_cold(pool: &'static TlsSlot<T>) -> Self {
        Self::take(pool)
    }
}

impl<T: ScratchBuf> Deref for Pooled<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        self.buf.as_deref().unwrap()
    }
}

impl<T: ScratchBuf> DerefMut for Pooled<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        self.buf.as_deref_mut().unwrap()
    }
}

impl<T: ScratchBuf> Drop for Pooled<T> {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            return_to_pool(self.pool, buf);
        }
    }
}

#[inline(never)]
fn return_to_pool<T: ScratchBuf>(pool: &'static TlsSlot<T>, mut buf: Box<T>) {
    buf.trim(SCRATCH_BUDGET);
    let _ = pool.try_with(|cell| cell.set(Some(buf)));
}
