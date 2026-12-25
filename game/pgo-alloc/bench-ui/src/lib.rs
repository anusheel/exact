use std::alloc::{alloc, dealloc, Layout};
use std::hint::black_box;

#[cfg(any(feature = "observe", feature = "bake"))]
#[global_allocator]
static ALLOC: exact_pgo_alloc::PgoAllocator = exact_pgo_alloc::PgoAllocator;

const ARCHETYPES: [[(usize, usize); 4]; 3] = [
    [(96, 8), (192, 8), (384, 8), (640, 8)],
    [(144, 8), (576, 8), (2624, 8), (3136, 8)],
    [(576, 8), (2624, 8), (12288, 8), (20544, 8)],
];

#[no_mangle]
pub extern "C" fn run_ui_frame(archetype: u32, ops_per_frame: u32, seed: u32) -> u32 {
    let classes = &ARCHETYPES[(archetype as usize) % 3];
    const WIN: usize = 256;
    let mut ptrs: [*mut u8; WIN] = [core::ptr::null_mut(); WIN];
    let mut layouts: [Layout; WIN] = [Layout::new::<u64>(); WIN];
    let mut rng = seed.wrapping_add(0x9e3779b9);
    let mut checksum = 0u32;

    for i in 0..ops_per_frame as usize {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        let slot = (rng as usize) & (WIN - 1);
        if !ptrs[slot].is_null() {
            unsafe {
                checksum = checksum.wrapping_add(*ptrs[slot] as u32);
                dealloc(ptrs[slot], layouts[slot]);
            }
            ptrs[slot] = core::ptr::null_mut();
        }
        let (sz, al) = classes[((rng >> 8) as usize) & 3];
        let layout = unsafe { Layout::from_size_align_unchecked(sz, al) };
        let p = unsafe { alloc(layout) };
        if !p.is_null() {
            unsafe {
                *p = (i & 0xff) as u8;
                *p.add(sz - 1) = ((i >> 4) & 0xff) as u8;
            }
            ptrs[slot] = p;
            layouts[slot] = layout;
        }
    }
    for slot in 0..WIN {
        if !ptrs[slot].is_null() {
            unsafe {
                checksum = checksum.wrapping_add(*ptrs[slot] as u32);
                dealloc(ptrs[slot], layouts[slot]);
            }
        }
    }
    black_box(checksum)
}
