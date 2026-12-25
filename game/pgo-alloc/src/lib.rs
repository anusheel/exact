//! Optional Profile-Guided Memory Allocator (`exact-pgo-alloc`) for Wasm32.
//!
//! - `--features observe`: records exact `(size, align)` allocation histograms,
//!   peak live counts, and churn during live traffic so an offline synthesizer
//!   can emit `exact.alloc-profile.json`.
//! - `--features bake`: reads `EXACT_ALLOC_PROFILE` at compile time, bakes the
//!   learned custom size classes into branchless O(1) slab freelists, and embeds
//!   the profile inside the Wasm binary custom section `exact.alloc.v1`.

use std::alloc::{GlobalAlloc, Layout, System};
#[cfg(any(feature = "observe", feature = "bake"))]
use std::cell::UnsafeCell;
#[cfg(feature = "bake")]
use std::ptr;

#[cfg(feature = "bake")]
pub mod baked {
    include!(concat!(env!("OUT_DIR"), "/pgo_config.rs"));
}

#[cfg(feature = "observe")]
mod observer {
    use super::*;

    const MAX_BUCKETS: usize = 256;

    #[derive(Clone, Copy)]
    pub struct Bucket {
        pub size: usize,
        pub align: usize,
        pub allocs: u64,
        pub frees: u64,
        pub live: i64,
        pub peak_live: i64,
    }

    impl Bucket {
        const EMPTY: Self = Self {
            size: 0,
            align: 0,
            allocs: 0,
            frees: 0,
            live: 0,
            peak_live: 0,
        };
    }

    struct State {
        buckets: [Bucket; MAX_BUCKETS],
        len: usize,
        total_allocs: u64,
        total_frees: u64,
    }

    struct SyncState(UnsafeCell<State>);
    unsafe impl Sync for SyncState {}

    static STATE: SyncState = SyncState(UnsafeCell::new(State {
        buckets: [Bucket::EMPTY; MAX_BUCKETS],
        len: 0,
        total_allocs: 0,
        total_frees: 0,
    }));

    #[inline]
    pub fn record_alloc(size: usize, align: usize) {
        unsafe {
            let st = &mut *STATE.0.get();
            st.total_allocs += 1;
            for i in 0..st.len {
                if st.buckets[i].size == size && st.buckets[i].align == align {
                    st.buckets[i].allocs += 1;
                    st.buckets[i].live += 1;
                    if st.buckets[i].live > st.buckets[i].peak_live {
                        st.buckets[i].peak_live = st.buckets[i].live;
                    }
                    return;
                }
            }
            if st.len < MAX_BUCKETS {
                st.buckets[st.len] = Bucket {
                    size,
                    align,
                    allocs: 1,
                    frees: 0,
                    live: 1,
                    peak_live: 1,
                };
                st.len += 1;
            }
        }
    }

    #[inline]
    pub fn record_free(size: usize, align: usize) {
        unsafe {
            let st = &mut *STATE.0.get();
            st.total_frees += 1;
            for i in 0..st.len {
                if st.buckets[i].size == size && st.buckets[i].align == align {
                    st.buckets[i].frees += 1;
                    st.buckets[i].live -= 1;
                    return;
                }
            }
        }
    }

    #[no_mangle]
    pub extern "C" fn pgo_bucket_count() -> u32 {
        unsafe { (*STATE.0.get()).len as u32 }
    }

    #[no_mangle]
    pub extern "C" fn pgo_bucket_field(idx: u32, field: u32) -> u32 {
        unsafe {
            let st = &*STATE.0.get();
            let i = idx as usize;
            if i >= st.len {
                return 0;
            }
            let b = st.buckets[i];
            match field {
                0 => b.size as u32,
                1 => b.align as u32,
                2 => b.allocs as u32,
                3 => b.frees as u32,
                4 => b.peak_live.max(0) as u32,
                _ => 0,
            }
        }
    }

    #[no_mangle]
    pub extern "C" fn pgo_total_allocs() -> u32 {
        unsafe { (*STATE.0.get()).total_allocs as u32 }
    }
}

#[cfg(feature = "bake")]
mod slab {
    use super::*;
    use baked::{CLASS_ALIGNS, CLASS_CAPS, CLASS_SIZES, NUM_CLASSES};

    /// Intrusive freelist node stored inside free slab slots (all slots >= 8 bytes).
    struct FreeNode {
        next: *mut FreeNode,
    }

    struct Pool {
        head: *mut FreeNode,
        slab_cur: *mut u8,
        slab_end: *mut u8,
        slot_stride: usize,
        hits: u64,
        misses: u64,
        slab_bytes: u64,
    }

    impl Pool {
        const EMPTY: Self = Self {
            head: ptr::null_mut(),
            slab_cur: ptr::null_mut(),
            slab_end: ptr::null_mut(),
            slot_stride: 0,
            hits: 0,
            misses: 0,
            slab_bytes: 0,
        };
    }

    struct SlabState {
        pools: [Pool; 16],
        fallback_allocs: u64,
        initialized: bool,
    }

    struct SyncSlab(UnsafeCell<SlabState>);
    unsafe impl Sync for SyncSlab {}

    static SLAB: SyncSlab = SyncSlab(UnsafeCell::new(SlabState {
        pools: [Pool::EMPTY; 16],
        fallback_allocs: 0,
        initialized: false,
    }));

    #[inline(always)]
    fn align_up(v: usize, a: usize) -> usize {
        (v + a - 1) & !(a - 1)
    }

    #[cold]
    unsafe fn ensure_init(st: &mut SlabState) {
        if st.initialized {
            return;
        }
        st.initialized = true;
        // Pre-reserve exact learned contiguous slabs once at startup (eliminates mid-frame dlmalloc + memory.grow)
        for i in 0..NUM_CLASSES {
            let sz = CLASS_SIZES[i];
            let al = CLASS_ALIGNS[i].max(8);
            let cap = CLASS_CAPS[i];
            if sz == 0 || cap == 0 {
                continue;
            }
            let stride = align_up(sz.max(core::mem::size_of::<FreeNode>()), al);
            let total = stride.saturating_mul(cap);
            if total == 0 {
                continue;
            }
            if let Ok(layout) = Layout::from_size_align(total, al) {
                let base = System.alloc(layout);
                if !base.is_null() {
                    st.pools[i] = Pool {
                        head: ptr::null_mut(),
                        slab_cur: base,
                        slab_end: base.add(total),
                        slot_stride: stride,
                        hits: 0,
                        misses: 0,
                        slab_bytes: total as u64,
                    };
                }
            }
        }
    }

    #[inline(always)]
    fn find_class(size: usize, align: usize) -> Option<usize> {
        // Unrolled exact match against the app's learned size classes (typically 4-12 classes)
        let mut i = 0;
        while i < NUM_CLASSES {
            if CLASS_SIZES[i] == size && align <= CLASS_ALIGNS[i] {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    #[inline(always)]
    pub unsafe fn alloc(layout: Layout) -> *mut u8 {
        let size = layout.size();
        let align = layout.align();
        let st = &mut *SLAB.0.get();
        if !st.initialized {
            ensure_init(st);
        }
        if let Some(idx) = find_class(size, align) {
            let p = &mut st.pools[idx];
            if !p.head.is_null() {
                let node = p.head;
                p.head = (*node).next;
                p.hits += 1;
                return node as *mut u8;
            }
            let next_cur = p.slab_cur.add(p.slot_stride);
            if !p.slab_cur.is_null() && next_cur <= p.slab_end {
                let ptr = p.slab_cur;
                p.slab_cur = next_cur;
                p.hits += 1;
                return ptr;
            }
            // Refill chunk from System if traffic exceeded profile peak
            let batch_slots = if p.slot_stride <= 4096 { 256 } else { 64 };
            let batch_bytes = p.slot_stride.saturating_mul(batch_slots);
            if let Ok(chunk_layout) = Layout::from_size_align(batch_bytes, align.max(8)) {
                let base = System.alloc(chunk_layout);
                if !base.is_null() {
                    p.slab_cur = base.add(p.slot_stride);
                    p.slab_end = base.add(batch_bytes);
                    p.slab_bytes += batch_bytes as u64;
                    p.hits += 1;
                    return base;
                }
            }
            p.misses += 1;
        }
        st.fallback_allocs += 1;
        System.alloc(layout)
    }

    #[inline(always)]
    pub unsafe fn dealloc(ptr: *mut u8, layout: Layout) {
        let size = layout.size();
        let align = layout.align();
        let st = &mut *SLAB.0.get();
        if let Some(idx) = find_class(size, align) {
            let p = &mut st.pools[idx];
            // Only push to freelist if slot is large enough for FreeNode
            if size >= core::mem::size_of::<FreeNode>() && !p.slab_end.is_null() {
                let node = ptr as *mut FreeNode;
                (*node).next = p.head;
                p.head = node;
                return;
            }
        }
        System.dealloc(ptr, layout);
    }

    #[no_mangle]
    pub extern "C" fn pgo_slab_hits() -> u32 {
        unsafe {
            let st = &*SLAB.0.get();
            let mut sum = 0u64;
            for i in 0..NUM_CLASSES {
                sum += st.pools[i].hits;
            }
            sum as u32
        }
    }

    #[no_mangle]
    pub extern "C" fn pgo_slab_fallbacks() -> u32 {
        unsafe { (*SLAB.0.get()).fallback_allocs as u32 }
    }

    #[no_mangle]
    pub extern "C" fn pgo_slab_classes() -> u32 {
        NUM_CLASSES as u32
    }
}

pub struct PgoAllocator;

unsafe impl GlobalAlloc for PgoAllocator {
    #[inline(always)]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        #[cfg(feature = "observe")]
        {
            observer::record_alloc(layout.size(), layout.align());
            System.alloc(layout)
        }
        #[cfg(all(feature = "bake", not(feature = "observe")))]
        {
            slab::alloc(layout)
        }
        #[cfg(not(any(feature = "observe", feature = "bake")))]
        {
            System.alloc(layout)
        }
    }

    #[inline(always)]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        #[cfg(feature = "observe")]
        {
            observer::record_free(layout.size(), layout.align());
            System.dealloc(ptr, layout)
        }
        #[cfg(all(feature = "bake", not(feature = "observe")))]
        {
            slab::dealloc(ptr, layout)
        }
        #[cfg(not(any(feature = "observe", feature = "bake")))]
        {
            System.dealloc(ptr, layout)
        }
    }
}
