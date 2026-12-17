//! Device side of the Metal 1D/2D integration (feature `metal` on macOS).
#![allow(clippy::too_many_arguments)]

use std::{
    collections::HashMap,
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex, OnceLock, PoisonError},
    time::Instant,
};

use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::sel;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLArgumentBuffersTier, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLLibrary,
    MTLMathMode, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSize,
};
use rayon::prelude::*;

use super::{
    Metal1dOptions, Metal1dPlan, Metal2dOptions, Metal2dPlan, MetalError, MetalInfo,
    MetalPrecision, sealed::Frames,
};
pub(super) use crate::integration::gpu_common::Layout;
use crate::integration::gpu_common::{
    Bslz4Tile, DEFAULT_BATCH_BYTES, FRAMES_PER_LAUNCH, HostTable, HostTableError, LayoutRounding,
    PARALLEL_STAGE_THRESHOLD, SLOT_BYTES, choose_layout, parse_bslz4_tile, with_table_1d,
    with_table_2d,
};
use crate::integration::{Bslz4Dtype, Fixed1dResult, Integrator};

/// Maximum average entries per bin that prefer `Layout::Thread` (1 thread/bin, ideal for sparse fine 2D cakes).
pub(super) const THREAD_MAX_ENTRIES_PER_BIN: usize = 10;

fn map_table_error(error: HostTableError) -> MetalError {
    match error {
        HostTableError::Unsupported(msg) => MetalError::Unsupported(msg),
        HostTableError::InvalidInput(msg) => MetalError::InvalidInput(msg),
        HostTableError::Device(msg) => MetalError::Device(msg),
    }
}
/// macOS VM page size (16 KiB on Apple Silicon ARM64, 4 KiB on x86_64).
const PAGE_SIZE: usize = if cfg!(target_arch = "aarch64") {
    16_384
} else {
    4_096
};

/// Verifies via Mach `mach_vm_region` that every page in `[start, start + len)`
/// is mapped and writable (`VM_PROT_READ | VM_PROT_WRITE`).
///
/// Metal's `newBufferWithBytesNoCopy` maps host pages RW into the GPU and raises
/// `SIGBUS` on read-only pages (`.rodata`, `mmap_mode='r'`, `bytes`). Checking
/// region protections here ensures read-only inputs fall back cleanly to staging.
fn is_rw_mapped(start: usize, len: usize) -> bool {
    const VM_REGION_BASIC_INFO_64: i32 = 9;
    const VM_REGION_BASIC_INFO_COUNT_64: u32 = 9;
    const VM_PROT_RW: i32 = 1 | 2; // VM_PROT_READ | VM_PROT_WRITE

    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_region(
            target_task: u32,
            address: *mut u64,
            size: *mut u64,
            flavor: i32,
            info: *mut i32,
            info_cnt: *mut u32,
            object_name: *mut u32,
        ) -> i32;
    }

    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let mut cur = start as u64;
    let end_u64 = end as u64;
    while cur < end_u64 {
        let mut region_addr = cur;
        let mut region_size: u64 = 0;
        let mut info = [0i32; 16];
        let mut count = VM_REGION_BASIC_INFO_COUNT_64;
        let mut object_name: u32 = 0;
        // SAFETY: all out-pointers are valid stack variables; `mach_task_self_` is
        // the current task's Mach port from libSystem.
        let kr = unsafe {
            mach_vm_region(
                mach_task_self_,
                &mut region_addr,
                &mut region_size,
                VM_REGION_BASIC_INFO_64,
                info.as_mut_ptr(),
                &mut count,
                &mut object_name,
            )
        };
        if kr != 0 || region_size == 0 || region_addr > cur {
            return false;
        }
        let protection = info[0];
        if (protection & VM_PROT_RW) != VM_PROT_RW {
            return false;
        }
        cur = match region_addr.checked_add(region_size) {
            Some(next) if next > cur => next,
            _ => return false,
        };
    }
    true
}

/// Marker trait restricting `MetalHandle`'s `Send + Sync` impl to Metal protocols
/// that Apple documents as thread-safe (excluding command buffers and encoders).
trait ThreadSafeMetalProtocol {}
impl ThreadSafeMetalProtocol for dyn MTLDevice {}
impl ThreadSafeMetalProtocol for dyn MTLCommandQueue {}
impl ThreadSafeMetalProtocol for dyn MTLLibrary {}
impl ThreadSafeMetalProtocol for dyn MTLComputePipelineState {}
impl ThreadSafeMetalProtocol for dyn MTLBuffer {}

/// Wrapper asserting `Send + Sync` for thread-safe Metal protocol objects.
struct MetalHandle<T: ?Sized>(Retained<ProtocolObject<T>>);

// SAFETY: `ThreadSafeMetalProtocol` is only implemented for Metal devices,
// command queues, libraries, compute pipelines, and buffers, which are
// thread-safe per Apple's Metal specification. Mutable access to scratch
// buffers is synchronised by the plan's mutex.
unsafe impl<T: ?Sized + ThreadSafeMetalProtocol> Send for MetalHandle<T> {}
unsafe impl<T: ?Sized + ThreadSafeMetalProtocol> Sync for MetalHandle<T> {}

impl<T: ?Sized> std::ops::Deref for MetalHandle<T> {
    type Target = ProtocolObject<T>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PixelKind {
    F32,
    F64,
    U16,
    U32,
    I32,
}

impl PixelKind {
    fn kernel_name(self) -> &'static str {
        match self {
            Self::F32 => "integrate_f32",
            Self::F64 => "integrate_f64",
            Self::U16 => "integrate_u16",
            Self::U32 => "integrate_u32",
            Self::I32 => "integrate_i32",
        }
    }

    fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => size_of::<f32>(),
            Self::F64 => size_of::<f64>(),
            Self::U16 => size_of::<u16>(),
            Self::U32 => size_of::<u32>(),
            Self::I32 => size_of::<i32>(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PipelineKey {
    pixel: PixelKind,
    acc_mode: u32,
    bins_per_tg: u32,
    frames_per_tg: u32,
    weighted: bool,
    with_variance: bool,
    ptr_table: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Bslz4KernelKind {
    U16,
    U32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KernelParams {
    pixels: u32,
    bins: u32,
    num_frames: u32,
}

/// Process-wide state of one initialised Metal device.
pub(super) struct Device {
    device: MetalHandle<dyn MTLDevice>,
    queue: MetalHandle<dyn MTLCommandQueue>,
    library: MetalHandle<dyn MTLLibrary>,
    pipelines: Mutex<HashMap<PipelineKey, Arc<MetalHandle<dyn MTLComputePipelineState>>>>,
    bslz4_pipelines: Mutex<HashMap<Bslz4KernelKind, Arc<MetalHandle<dyn MTLComputePipelineState>>>>,
    /// Registry of buffers allocated via `alloc_shared_bytes` so zero-copy
    /// binding works even when the caller's logical byte length is not a
    /// multiple of `PAGE_SIZE` (the underlying Metal buffer is page-padded).
    shared_allocs: Mutex<HashMap<usize, Arc<MetalHandle<dyn MTLBuffer>>>>,
    supports_ptr_table: bool,
    pub(super) info: MetalInfo,
    #[allow(dead_code)]
    pub(super) compile_ms: f64,
}

impl Device {
    fn pipeline(
        &self,
        key: PipelineKey,
    ) -> Result<Arc<MetalHandle<dyn MTLComputePipelineState>>, MetalError> {
        let mut cache = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = cache.get(&key) {
            return Ok(Arc::clone(p));
        }

        let constants = MTLFunctionConstantValues::new();
        let with_var = key.with_variance;
        let weighted = key.weighted;
        let acc_mode = key.acc_mode;
        let bins_per_tg = key.bins_per_tg;
        let frames_per_tg = key.frames_per_tg;
        let ptr_table = key.ptr_table;
        // SAFETY: pointers are valid for the duration of the calls and match the declared MTLDataType.
        unsafe {
            constants.setConstantValue_type_atIndex(
                NonNull::from(&with_var).cast::<c_void>(),
                MTLDataType::Bool,
                0,
            );
            constants.setConstantValue_type_atIndex(
                NonNull::from(&weighted).cast::<c_void>(),
                MTLDataType::Bool,
                1,
            );
            constants.setConstantValue_type_atIndex(
                NonNull::from(&acc_mode).cast::<c_void>(),
                MTLDataType::UInt,
                2,
            );
            constants.setConstantValue_type_atIndex(
                NonNull::from(&bins_per_tg).cast::<c_void>(),
                MTLDataType::UInt,
                3,
            );
            constants.setConstantValue_type_atIndex(
                NonNull::from(&frames_per_tg).cast::<c_void>(),
                MTLDataType::UInt,
                4,
            );
            constants.setConstantValue_type_atIndex(
                NonNull::from(&ptr_table).cast::<c_void>(),
                MTLDataType::Bool,
                5,
            );
        }

        let fn_name = NSString::from_str(key.pixel.kernel_name());
        let function = self
            .library
            .newFunctionWithName_constantValues_error(&fn_name, &constants)
            .map_err(|e| {
                MetalError::Device(format!(
                    "failed to specialize Metal function {}: {e}",
                    key.pixel.kernel_name()
                ))
            })?;
        let state = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| {
                MetalError::Device(format!(
                    "failed to create Metal compute pipeline {}: {e}",
                    key.pixel.kernel_name()
                ))
            })?;
        let handle = Arc::new(MetalHandle(state));
        cache.insert(key, Arc::clone(&handle));
        Ok(handle)
    }

    fn bslz4_pipeline(
        &self,
        kind: Bslz4KernelKind,
    ) -> Result<Arc<MetalHandle<dyn MTLComputePipelineState>>, MetalError> {
        let mut cache = self
            .bslz4_pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = cache.get(&kind) {
            return Ok(Arc::clone(p));
        }
        let name = match kind {
            Bslz4KernelKind::U16 => "bshuf_lz4_decode_u16",
            Bslz4KernelKind::U32 => "bshuf_lz4_decode_u32",
        };
        let fn_name = NSString::from_str(name);
        let function = self.library.newFunctionWithName(&fn_name).ok_or_else(|| {
            MetalError::Device(format!("Metal BSLZ4 kernel {name} not found in library"))
        })?;
        let state = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| {
                MetalError::Device(format!("failed to create Metal BSLZ4 pipeline {name}: {e}"))
            })?;
        let handle = Arc::new(MetalHandle(state));
        cache.insert(kind, Arc::clone(&handle));
        Ok(handle)
    }

    fn alloc_shared_buffer(&self, bytes: usize) -> Result<MetalHandle<dyn MTLBuffer>, MetalError> {
        let len = bytes.max(16);
        let buf = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                MetalError::Device(format!(
                    "Metal failed to allocate shared buffer of {len} bytes"
                ))
            })?;
        Ok(MetalHandle(buf))
    }

    fn alloc_private_buffer(&self, bytes: usize) -> Result<MetalHandle<dyn MTLBuffer>, MetalError> {
        let len = bytes.max(16);
        let buf = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| {
                MetalError::Device(format!(
                    "Metal failed to allocate private buffer of {len} bytes"
                ))
            })?;
        Ok(MetalHandle(buf))
    }

    fn upload_private_slice<T: Copy>(
        &self,
        data: &[T],
    ) -> Result<MetalHandle<dyn MTLBuffer>, MetalError> {
        let bytes = std::mem::size_of_val(data);
        if bytes == 0 {
            return self.alloc_private_buffer(16);
        }
        // SAFETY: `data.as_ptr()` is valid for `bytes` bytes; Metal copies immediately into staging.
        let staging = unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::new_unchecked(data.as_ptr() as *mut c_void),
                bytes,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| {
            MetalError::Device(format!(
                "Metal failed to stage private upload of {bytes} bytes"
            ))
        })?;
        let private = self.alloc_private_buffer(bytes)?;
        let cmd = self.queue.commandBuffer().ok_or_else(|| {
            MetalError::Device("failed to create Metal blit command buffer".into())
        })?;
        let blit = cmd
            .blitCommandEncoder()
            .ok_or_else(|| MetalError::Device("failed to create Metal blit encoder".into()))?;
        // SAFETY: both buffers are valid for `bytes` bytes and kept alive until waitUntilCompleted.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &staging, 0, &private, 0, bytes,
            );
        }
        blit.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        if let Some(err) = cmd.error() {
            return Err(MetalError::Device(format!(
                "Metal private buffer upload failed: {err}"
            )));
        }
        Ok(private)
    }

    /// Binds a readable host slice zero-copy on Apple Silicon Unified Memory.
    ///
    /// First checks buffers allocated via `alloc_shared_bytes`; otherwise wraps
    /// the enclosing 16 KiB VM page span with `newBufferWithBytesNoCopy` and
    /// returns the byte offset to the slice start. On macOS ARM64, memory
    /// protection is per 16 KiB page, so every page intersecting a valid
    /// readable slice is mapped and readable.
    fn try_zero_copy_buffer(
        &self,
        ptr: *const u8,
        byte_len: usize,
    ) -> Option<(Arc<MetalHandle<dyn MTLBuffer>>, usize)> {
        if byte_len == 0 {
            return None;
        }
        let addr = ptr as usize;
        // 1. Fast path: buffer allocated by `alloc_shared_bytes`.
        {
            let allocs = self
                .shared_allocs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for (&base, buf) in allocs.iter() {
                let cap = buf.length();
                if addr >= base
                    && addr
                        .checked_add(byte_len)
                        .is_some_and(|end| end <= base + cap)
                {
                    return Some((Arc::clone(buf), addr - base));
                }
            }
        }
        // 2. General zero-copy path (Unified Memory only): wrap the enclosing VM page span.
        if self.info.has_unified_memory != Some(true) {
            return None;
        }
        let aligned_start = addr & !(PAGE_SIZE - 1);
        let end = addr.checked_add(byte_len)?;
        let aligned_end = end.div_ceil(PAGE_SIZE).checked_mul(PAGE_SIZE)?;
        let aligned_len = aligned_end - aligned_start;
        let offset = addr - aligned_start;
        if !is_rw_mapped(aligned_start, aligned_len) {
            return None;
        }
        // SAFETY: `[addr, end)` is an immutable borrowed slice valid until GPU completion;
        // `is_rw_mapped` verified every page in `[aligned_start, aligned_end)` is mapped
        // RW, and the GPU kernel only reads `[offset, offset + byte_len)`.
        let buf = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    NonNull::new(aligned_start as *mut c_void)?,
                    aligned_len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }?;
        Some((Arc::new(MetalHandle(buf)), offset))
    }
}

/// Owned Metal shared byte buffer exposed to Python (`alloc_shared_batch`) or Rust callers.
pub(crate) struct SharedBytes {
    device: Arc<Device>,
    buf: Arc<MetalHandle<dyn MTLBuffer>>,
    base_ptr: usize,
    len: usize,
}

impl SharedBytes {
    pub(crate) fn new(device: Arc<Device>, bytes: usize) -> Result<Self, MetalError> {
        if bytes > isize::MAX as usize {
            return Err(MetalError::InvalidInput(format!(
                "shared buffer size {bytes} exceeds isize::MAX"
            )));
        }
        let padded = bytes
            .max(16)
            .div_ceil(PAGE_SIZE)
            .checked_mul(PAGE_SIZE)
            .filter(|&p| p <= isize::MAX as usize)
            .ok_or_else(|| {
                MetalError::InvalidInput(format!(
                    "shared buffer size {bytes} overflows page alignment"
                ))
            })?;
        let raw = device.alloc_shared_buffer(padded)?;
        let base_ptr = raw.contents().as_ptr() as usize;
        let buf = Arc::new(raw);
        device
            .shared_allocs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(base_ptr, Arc::clone(&buf));
        Ok(Self {
            device,
            buf,
            base_ptr,
            len: bytes,
        })
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.contents().as_ptr().cast::<u8>()
    }

    #[allow(dead_code)]
    pub(crate) fn as_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self` owns unique mutable access to the buffer region of `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.len) }
    }

    #[allow(dead_code)]
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.buf` is backed by `>= self.len` valid shared bytes.
        unsafe { std::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<u8>(), self.len) }
    }
}

impl Drop for SharedBytes {
    fn drop(&mut self) {
        self.device
            .shared_allocs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.base_ptr);
    }
}

/// Returns the cached state of Metal device `ordinal` (0 = system default device).
pub(super) fn device(ordinal: usize) -> Result<Arc<Device>, MetalInfo> {
    static DEVICES: OnceLock<Mutex<HashMap<usize, Arc<Device>>>> = OnceLock::new();
    let mut devices = DEVICES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(dev) = devices.get(&ordinal) {
        return Ok(Arc::clone(dev));
    }
    let mut info = MetalInfo::unavailable(ordinal, true, String::new());
    match initialise(ordinal, &mut info) {
        Ok(dev) => {
            let dev = Arc::new(dev);
            devices.insert(ordinal, Arc::clone(&dev));
            Ok(dev)
        }
        Err(reason) => {
            info.available = false;
            info.reason = Some(reason);
            Err(info)
        }
    }
}

fn initialise(ordinal: usize, info: &mut MetalInfo) -> Result<Device, String> {
    if ordinal != 0 {
        return Err(format!(
            "Metal device {ordinal} is not supported; use device 0 (system default GPU)"
        ));
    }
    let mtl_device =
        MTLCreateSystemDefaultDevice().ok_or_else(|| "no Metal GPU device found".to_string())?;
    info.device_name = Some(mtl_device.name().to_string());
    info.has_unified_memory = Some(mtl_device.hasUnifiedMemory());
    info.recommended_max_working_set_size =
        Some(mtl_device.recommendedMaxWorkingSetSize() as usize);
    info.max_threadgroup_memory_length = Some(mtl_device.maxThreadgroupMemoryLength());

    let queue = mtl_device
        .newCommandQueue()
        .ok_or_else(|| "failed to create Metal command queue".to_string())?;

    let start = Instant::now();
    let options = MTLCompileOptions::new();
    if options.respondsToSelector(sel!(setMathMode:)) {
        options.setMathMode(MTLMathMode::Safe);
    } else {
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
    }
    let source = NSString::from_str(include_str!("kernels.metal"));
    let library = mtl_device
        .newLibraryWithSource_options_error(&source, Some(&options))
        .map_err(|e| format!("failed to compile Metal kernels: {e}"))?;
    let compile_ms = start.elapsed().as_secs_f64() * 1_000.0;

    let supports_gpu_address = mtl_device
        .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
        .is_some_and(|probe| probe.respondsToSelector(sel!(gpuAddress)));
    let supports_ptr_table = info.has_unified_memory == Some(true)
        && mtl_device.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier2
        && supports_gpu_address;

    info.available = true;
    info.reason = None;
    Ok(Device {
        device: MetalHandle(mtl_device),
        queue: MetalHandle(queue),
        library: MetalHandle(library),
        pipelines: Mutex::new(HashMap::new()),
        bslz4_pipelines: Mutex::new(HashMap::new()),
        shared_allocs: Mutex::new(HashMap::new()),
        supports_ptr_table,
        info: info.clone(),
        compile_ms,
    })
}

#[derive(Default)]
struct GrowableBuf {
    buf: Option<MetalHandle<dyn MTLBuffer>>,
    cap: usize,
}

impl GrowableBuf {
    fn ensure(
        &mut self,
        bytes: usize,
        alloc: impl FnOnce(usize) -> Result<MetalHandle<dyn MTLBuffer>, MetalError>,
    ) -> Result<&MetalHandle<dyn MTLBuffer>, MetalError> {
        if self.cap < bytes || self.buf.is_none() {
            // Drop the smaller buffer before allocating its replacement.
            self.buf = None;
            self.cap = 0;
            let size = bytes.max(16);
            self.buf = Some(alloc(size)?);
            self.cap = size;
        }
        Ok(self.buf.as_ref().unwrap())
    }

    fn ensure_shared(
        &mut self,
        device: &Device,
        bytes: usize,
    ) -> Result<&MetalHandle<dyn MTLBuffer>, MetalError> {
        self.ensure(bytes, |n| device.alloc_shared_buffer(n))
    }

    fn ensure_private(
        &mut self,
        device: &Device,
        bytes: usize,
    ) -> Result<&MetalHandle<dyn MTLBuffer>, MetalError> {
        self.ensure(bytes, |n| device.alloc_private_buffer(n))
    }

    fn get(&self) -> &MetalHandle<dyn MTLBuffer> {
        self.buf.as_ref().unwrap()
    }
}

#[derive(Default)]
struct SlotScratch {
    input: GrowableBuf,
    output: GrowableBuf,
    bslz4_comp: GrowableBuf,
    bslz4_desc: GrowableBuf,
    bslz4_decoded: GrowableBuf,
    bslz4_err: GrowableBuf,
}

impl SlotScratch {
    fn ensure_bslz4(
        &mut self,
        device: &Device,
        comp_bytes: usize,
        desc_bytes: usize,
        decoded_bytes: usize,
    ) -> Result<(), MetalError> {
        self.bslz4_comp.ensure_shared(device, comp_bytes)?;
        self.bslz4_desc.ensure_shared(device, desc_bytes)?;
        self.bslz4_err.ensure_shared(device, 16)?;
        self.bslz4_decoded.ensure_private(device, decoded_bytes)?;
        Ok(())
    }
}

struct Scratch {
    slots: [SlotScratch; 2],
}

impl Scratch {
    fn new() -> Self {
        Self {
            slots: [SlotScratch::default(), SlotScratch::default()],
        }
    }
}

/// Raw per-frame `(intensity, optional_errors)` output before wrapping into 1D/2D results.
type RawFrameResults = Vec<(Vec<f64>, Option<Vec<f64>>)>;

enum InputBinding<'a> {
    Contiguous {
        buf: &'a ProtocolObject<dyn MTLBuffer>,
        offset: usize,
    },
    PtrTable {
        addrs: &'a [u64],
        resources: &'a [Arc<MetalHandle<dyn MTLBuffer>>],
    },
}

fn register_read_resources(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    resources: &[Arc<MetalHandle<dyn MTLBuffer>>],
) {
    let mut seen: Vec<usize> = Vec::new();
    for buf in resources {
        let mtl_buf: &ProtocolObject<dyn MTLBuffer> = buf;
        let ptr = std::ptr::from_ref(mtl_buf) as usize;
        if !seen.contains(&ptr) {
            seen.push(ptr);
            let res: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(mtl_buf);
            encoder.useResource_usage(res, MTLResourceUsage::Read);
        }
    }
}

/// Shared execution engine for both `Metal1dPlan` and `Metal2dPlan`.
pub(super) struct Engine {
    device: Arc<Device>,
    pixels: usize,
    bins: usize,
    entries: usize,
    weighted: bool,
    precision: MetalPrecision,
    layout: Layout,
    rows: MetalHandle<dyn MTLBuffer>,
    columns: MetalHandle<dyn MTLBuffer>,
    weights: MetalHandle<dyn MTLBuffer>,
    denominator: Vec<f64>,
    max_batch_frames: usize,
    scratch: Mutex<Scratch>,
}

impl Engine {
    fn build(
        device: Arc<Device>,
        table: &HostTable<'_>,
        precision: MetalPrecision,
        max_batch_bytes: Option<usize>,
        allow_subwarp: bool,
    ) -> Result<Self, MetalError> {
        let rows = device.upload_private_slice(&table.rows)?;
        let columns = if table.columns.is_empty() {
            device.upload_private_slice(&[0u32])?
        } else {
            device.upload_private_slice(table.columns.as_ref())?
        };
        let (weights, weighted) = match table.weights {
            Some(w) if !w.is_empty() => {
                let w_f32: Vec<f32> = w.iter().map(|&v| v as f32).collect();
                (device.upload_private_slice(&w_f32)?, true)
            }
            _ => (device.upload_private_slice(&[1.0_f32])?, false),
        };

        let pixels = table.pixels as usize;
        let bins = table.bins as usize;
        let per_frame_bytes = pixels
            .checked_mul(size_of::<f32>())
            .and_then(|b| b.checked_add(bins.checked_mul(4 * size_of::<f32>())?))
            .ok_or_else(|| MetalError::InvalidInput("frame byte size overflow".into()))?;
        let budget = match max_batch_bytes {
            Some(b) => b,
            None => {
                let working_set = device
                    .info
                    .recommended_max_working_set_size
                    .unwrap_or(DEFAULT_BATCH_BYTES);
                DEFAULT_BATCH_BYTES
                    .min(working_set / 4)
                    .max(per_frame_bytes)
            }
        };
        let max_batch_frames = budget / per_frame_bytes.max(1);
        if max_batch_frames == 0 {
            return Err(MetalError::InvalidInput(format!(
                "max_batch_bytes ({budget}) is too small for one frame ({per_frame_bytes} bytes)"
            )));
        }

        let layout = choose_layout(
            table.entries,
            table.bins,
            allow_subwarp,
            THREAD_MAX_ENTRIES_PER_BIN,
            LayoutRounding::FloorAverage,
        );

        // Pre-warm the default f32 intensity-only pipeline so first call has no stall.
        let _ = device.pipeline(PipelineKey {
            pixel: PixelKind::F32,
            acc_mode: precision.acc_mode(),
            bins_per_tg: layout.bins_per_group(),
            frames_per_tg: 8,
            weighted,
            with_variance: false,
            ptr_table: false,
        })?;

        Ok(Self {
            device,
            pixels,
            bins,
            entries: table.entries as usize,
            weighted,
            precision,
            layout,
            rows,
            columns,
            weights,
            denominator: table.denominator.to_vec(),
            max_batch_frames,
            scratch: Mutex::new(Scratch::new()),
        })
    }

    pub(super) fn alloc_shared_bytes(&self, bytes: usize) -> Result<SharedBytes, MetalError> {
        SharedBytes::new(Arc::clone(&self.device), bytes)
    }

    #[cfg(test)]
    pub(super) fn layout(&self) -> Layout {
        self.layout
    }

    fn tile_frames(&self, total: usize, elem_bytes: usize) -> usize {
        let max_by_slot = (SLOT_BYTES / (self.pixels * elem_bytes).max(1)).max(1);
        let tile = total
            .min(self.max_batch_frames)
            .min(FRAMES_PER_LAUNCH as usize)
            .min(max_by_slot);
        // Round down to a multiple of 8 when >= 8 so 8-frame tiling stays full.
        if tile >= 8 && tile < total {
            (tile / 8) * 8
        } else if tile >= 4 && tile < total {
            (tile / 4) * 4
        } else {
            tile.max(1)
        }
    }

    fn encode_integrate(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        pixel: PixelKind,
        input: InputBinding<'_>,
        output_buf: &ProtocolObject<dyn MTLBuffer>,
        num_frames: u32,
        errors: bool,
        layout_override: Option<Layout>,
    ) -> Result<(), MetalError> {
        let layout = layout_override.unwrap_or(self.layout);
        let acc_mode = self.precision.acc_mode();
        let frames_per_tg = if acc_mode == 0 || !errors { 8u32 } else { 4u32 };
        let ptr_table = matches!(input, InputBinding::PtrTable { .. });
        let pipeline = self.device.pipeline(PipelineKey {
            pixel,
            acc_mode,
            bins_per_tg: layout.bins_per_group(),
            frames_per_tg,
            weighted: self.weighted,
            with_variance: errors,
            ptr_table,
        })?;

        let encoder = cmd_buf
            .computeCommandEncoder()
            .ok_or_else(|| MetalError::Device("failed to create Metal compute encoder".into()))?;
        encoder.setComputePipelineState(&pipeline);

        let params = KernelParams {
            pixels: self.pixels as u32,
            bins: self.bins as u32,
            num_frames,
        };
        let dummy_addr = 0u64;
        // SAFETY: buffers are alive until command buffer finishes; indices match kernels.metal.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&*self.rows), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&*self.columns), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&*self.weights), 0, 2);
            match input {
                InputBinding::Contiguous { buf, offset } => {
                    encoder.setBuffer_offset_atIndex(Some(buf), offset, 3);
                    encoder.setBytes_length_atIndex(
                        NonNull::from(&dummy_addr).cast::<c_void>(),
                        size_of::<u64>(),
                        6,
                    );
                }
                InputBinding::PtrTable { addrs, resources } => {
                    debug_assert_eq!(addrs.len(), num_frames as usize);
                    debug_assert!(std::mem::size_of_val(addrs) <= 4096);
                    encoder.setBuffer_offset_atIndex(Some(&*self.rows), 0, 3);
                    encoder.setBytes_length_atIndex(
                        NonNull::new(addrs.as_ptr() as *mut c_void).unwrap(),
                        std::mem::size_of_val(addrs),
                        6,
                    );
                    register_read_resources(&encoder, resources);
                }
            }
            encoder.setBuffer_offset_atIndex(Some(output_buf), 0, 4);
            encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast::<c_void>(),
                size_of::<KernelParams>(),
                5,
            );
        }

        let grid_x = self.bins.div_ceil(layout.bins_per_group() as usize);
        let grid_y = (num_frames as usize).div_ceil(frames_per_tg as usize);
        let tg_grid = MTLSize {
            width: grid_x,
            height: grid_y,
            depth: 1,
        };
        let tg_size = MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(tg_grid, tg_size);
        encoder.endEncoding();
        Ok(())
    }

    fn drain_output(
        &self,
        output_buf: &ProtocolObject<dyn MTLBuffer>,
        frame_count: usize,
        errors: bool,
        out_intensity: &mut [f64],
        out_errors: Option<&mut [f64]>,
    ) {
        let stride = if errors { 4usize } else { 2usize };
        let total_floats = frame_count * self.bins * stride;
        // SAFETY: `output_buf` is StorageModeShared and GPU execution has completed.
        let raw = unsafe {
            std::slice::from_raw_parts(output_buf.contents().as_ptr().cast::<f32>(), total_floats)
        };
        let bins = self.bins;
        let den = &self.denominator;
        let parallel = frame_count * bins >= 32_768;

        if let Some(err_slice) = out_errors {
            let frame_stride = bins * 4;
            let fill_row = |(frame_raw, (int_row, err_row)): (&[f32], (&mut [f64], &mut [f64]))| {
                for b in 0..bins {
                    let (y, e) = convert_bin_err(frame_raw, b, den[b]);
                    int_row[b] = y;
                    err_row[b] = e;
                }
            };
            if parallel {
                raw.par_chunks_exact(frame_stride)
                    .zip(
                        out_intensity
                            .par_chunks_exact_mut(bins)
                            .zip(err_slice.par_chunks_exact_mut(bins)),
                    )
                    .for_each(fill_row);
            } else {
                raw.chunks_exact(frame_stride)
                    .zip(
                        out_intensity
                            .chunks_exact_mut(bins)
                            .zip(err_slice.chunks_exact_mut(bins)),
                    )
                    .for_each(fill_row);
            }
        } else {
            let frame_stride = bins * 2;
            let fill_row = |(frame_raw, int_row): (&[f32], &mut [f64])| {
                for b in 0..bins {
                    int_row[b] = convert_bin(frame_raw, b, den[b]);
                }
            };
            if parallel {
                raw.par_chunks_exact(frame_stride)
                    .zip(out_intensity.par_chunks_exact_mut(bins))
                    .for_each(fill_row);
            } else {
                raw.chunks_exact(frame_stride)
                    .zip(out_intensity.chunks_exact_mut(bins))
                    .for_each(fill_row);
            }
        }
    }

    fn drain_output_into_vecs(
        &self,
        output_buf: &ProtocolObject<dyn MTLBuffer>,
        frame_count: usize,
        errors: bool,
        out: &mut RawFrameResults,
    ) {
        let stride = if errors { 4usize } else { 2usize };
        let per_frame = self.bins * stride;
        let total_floats = frame_count * per_frame;
        // SAFETY: `output_buf` is StorageModeShared and GPU execution has completed.
        let raw = unsafe {
            std::slice::from_raw_parts(output_buf.contents().as_ptr().cast::<f32>(), total_floats)
        };
        let den = &self.denominator;
        if frame_count * self.bins >= 32_768 {
            out.par_extend(
                raw.par_chunks_exact(per_frame)
                    .map(|frame_raw| drain_frame_into_vecs(frame_raw, den, errors)),
            );
        } else {
            for frame_raw in raw.chunks_exact(per_frame) {
                out.push(drain_frame_into_vecs(frame_raw, den, errors));
            }
        }
    }

    pub(super) fn run_into(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        out_intensity: &mut [f64],
        out_errors: Option<&mut [f64]>,
    ) -> Result<(), MetalError> {
        self.run_into_with_layout(frames, stacked, out_intensity, out_errors, None)
    }

    pub(super) fn run_into_with_layout(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        out_intensity: &mut [f64],
        mut out_errors: Option<&mut [f64]>,
        layout_override: Option<Layout>,
    ) -> Result<(), MetalError> {
        let errors = out_errors.is_some();
        let bins = self.bins;
        self.run_with_sink(
            frames,
            stacked,
            errors,
            layout_override,
            |prev_off, prev_count, output_buf| {
                let s_int = &mut out_intensity[prev_off * bins..(prev_off + prev_count) * bins];
                let s_err = out_errors
                    .as_deref_mut()
                    .map(|e| &mut e[prev_off * bins..(prev_off + prev_count) * bins]);
                self.drain_output(output_buf, prev_count, errors, s_int, s_err);
            },
        )
    }

    fn run_with_sink(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        errors: bool,
        layout_override: Option<Layout>,
        mut drain: impl FnMut(usize, usize, &ProtocolObject<dyn MTLBuffer>),
    ) -> Result<(), MetalError> {
        let total = frames
            .count(self.pixels, stacked)
            .map_err(MetalError::InvalidInput)?;
        if total == 0 {
            return Ok(());
        }
        let is_f64 = matches!(frames, Frames::F64(_));
        let native_pixel_kind = match frames {
            Frames::F64(_) => PixelKind::F64,
            Frames::F32(_) => PixelKind::F32,
            Frames::U16(_) => PixelKind::U16,
            Frames::U32(_) => PixelKind::U32,
            Frames::I32(_) => PixelKind::I32,
        };
        let staging_pixel_kind = if is_f64 {
            PixelKind::F32
        } else {
            native_pixel_kind
        };
        let elem_bytes = staging_pixel_kind.elem_bytes();
        let tile = self.tile_frames(total, elem_bytes);
        let f64_frame_bytes = self.pixels.saturating_mul(size_of::<f64>());
        let allow_f64_contig = total >= 2
            && (f64_frame_bytes <= 16 * 1024 * 1024
                || self.entries.saturating_mul(2) <= self.pixels.saturating_mul(5));
        let allow_f64_ptr_table = total >= 2 && f64_frame_bytes <= 16 * 1024 * 1024;
        let out_stride_bytes = if errors { 4 } else { 2 } * size_of::<f32>();

        let mut scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);

        /// RAII guard for a committed command buffer: guarantees `waitUntilCompleted`
        /// runs even on early `?` returns so GPU work can never outlive borrowed
        /// zero-copy caller memory or the scratch mutex lock.
        struct InFlightTile {
            cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
            slot_idx: usize,
            start_frame: usize,
            count: usize,
            _keep_alive: Vec<Arc<MetalHandle<dyn MTLBuffer>>>,
            waited: bool,
        }

        impl InFlightTile {
            fn wait(mut self) -> Result<(usize, usize, usize), MetalError> {
                self.cmd_buf.waitUntilCompleted();
                self.waited = true;
                if let Some(err) = self.cmd_buf.error() {
                    return Err(MetalError::Device(format!(
                        "Metal command buffer failed: {err}"
                    )));
                }
                Ok((self.slot_idx, self.start_frame, self.count))
            }
        }

        impl Drop for InFlightTile {
            fn drop(&mut self) {
                if !self.waited {
                    self.cmd_buf.waitUntilCompleted();
                }
            }
        }

        let mut pending: Option<InFlightTile> = None;

        let mut offset = 0usize;
        let mut slot_idx = 0usize;

        while offset < total {
            let count = (total - offset).min(tile);
            let out_bytes = count * self.bins * out_stride_bytes;
            let in_bytes = count * self.pixels * elem_bytes;

            let zero_copy_contig = if !is_f64 || allow_f64_contig {
                frames
                    .contiguous_bytes(offset, count, self.pixels, stacked)
                    .and_then(|(ptr, len)| self.device.try_zero_copy_buffer(ptr, len))
            } else {
                None
            };

            let allow_ptr_table = zero_copy_contig.is_none()
                && !stacked
                && count > 1
                && self.device.supports_ptr_table
                && if is_f64 {
                    allow_f64_ptr_table
                } else {
                    self.pixels * elem_bytes <= 8 * 1024 * 1024 || total <= tile
                };
            let zero_copy_list = if allow_ptr_table {
                let spans = frames.frame_byte_spans(offset, count, self.pixels);
                let mut addrs = Vec::with_capacity(count);
                let mut bufs = Vec::with_capacity(count);
                let mut ok = true;
                for (ptr, len) in spans {
                    if let Some((buf, off)) = self.device.try_zero_copy_buffer(ptr, len) {
                        addrs.push(buf.gpuAddress() + off as u64);
                        bufs.push(buf);
                    } else {
                        ok = false;
                        break;
                    }
                }
                ok.then_some((addrs, bufs))
            } else {
                None
            };

            let slot = &mut scratch.slots[slot_idx];
            slot.output.ensure_shared(&self.device, out_bytes)?;
            if zero_copy_contig.is_none() && zero_copy_list.is_none() {
                slot.input.ensure_shared(&self.device, in_bytes)?;
                let dst = slot.input.get().contents().as_ptr();
                stage_frames_into(frames, stacked, offset, count, self.pixels, dst);
            }

            let cmd_buf = self.device.queue.commandBuffer().ok_or_else(|| {
                MetalError::Device("failed to create Metal command buffer".into())
            })?;

            let encode = |pixel, binding| {
                self.encode_integrate(
                    &cmd_buf,
                    pixel,
                    binding,
                    slot.output.get(),
                    count as u32,
                    errors,
                    layout_override,
                )
            };
            let keep_alive = match (zero_copy_contig, zero_copy_list) {
                (Some((zc_buf, zc_off)), _) => {
                    encode(
                        native_pixel_kind,
                        InputBinding::Contiguous {
                            buf: &zc_buf,
                            offset: zc_off,
                        },
                    )?;
                    vec![zc_buf]
                }
                (None, Some((addrs, bufs))) => {
                    encode(
                        native_pixel_kind,
                        InputBinding::PtrTable {
                            addrs: &addrs,
                            resources: &bufs,
                        },
                    )?;
                    bufs
                }
                (None, None) => {
                    encode(
                        staging_pixel_kind,
                        InputBinding::Contiguous {
                            buf: slot.input.get(),
                            offset: 0,
                        },
                    )?;
                    Vec::new()
                }
            };
            cmd_buf.commit();

            let next_tile = InFlightTile {
                cmd_buf,
                slot_idx,
                start_frame: offset,
                count,
                _keep_alive: keep_alive,
                waited: false,
            };
            if let Some(prev) = pending.replace(next_tile) {
                let (prev_slot, prev_off, prev_count) = prev.wait()?;
                drain(prev_off, prev_count, scratch.slots[prev_slot].output.get());
            }

            offset += count;
            slot_idx ^= 1;
        }

        if let Some(prev) = pending {
            let (prev_slot, prev_off, prev_count) = prev.wait()?;
            drain(prev_off, prev_count, scratch.slots[prev_slot].output.get());
        }

        Ok(())
    }

    pub(super) fn run_raw(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        errors: bool,
    ) -> Result<RawFrameResults, MetalError> {
        let total = frames
            .count(self.pixels, stacked)
            .map_err(MetalError::InvalidInput)?;
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(total);
        self.run_with_sink(frames, stacked, errors, None, |_, count, output_buf| {
            self.drain_output_into_vecs(output_buf, count, errors, &mut out);
        })?;
        Ok(out)
    }

    pub(super) fn run_1d(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        errors: bool,
        radial: &[f64],
    ) -> Result<Vec<Fixed1dResult>, MetalError> {
        let raw = self.run_raw(frames, stacked, errors)?;
        Ok(raw
            .into_iter()
            .map(|(intensity, errors)| Fixed1dResult {
                radial: radial.to_vec(),
                intensity,
                errors,
            })
            .collect())
    }

    pub(super) fn run_bslz4_into(
        &self,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        out_intensity: &mut [f64],
        mut out_errors: Option<&mut [f64]>,
    ) -> Result<(), MetalError> {
        let errors = out_errors.is_some();
        let bins = self.bins;
        self.run_bslz4_with_sink(chunks, dtype, errors, |offset, count, output_buf| {
            let s_int = &mut out_intensity[offset * bins..(offset + count) * bins];
            let s_err = out_errors
                .as_deref_mut()
                .map(|e| &mut e[offset * bins..(offset + count) * bins]);
            self.drain_output(output_buf, count, errors, s_int, s_err);
        })
    }

    fn run_bslz4_with_sink(
        &self,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        errors: bool,
        mut drain: impl FnMut(usize, usize, &ProtocolObject<dyn MTLBuffer>),
    ) -> Result<(), MetalError> {
        if chunks.is_empty() {
            return Ok(());
        }
        let elem_bytes = dtype.elem_bytes();
        let pixel_kind = match dtype {
            Bslz4Dtype::U16 => PixelKind::U16,
            Bslz4Dtype::U32 => PixelKind::U32,
            Bslz4Dtype::I32 => PixelKind::I32,
        };
        let bslz4_kind = match dtype {
            Bslz4Dtype::U16 => Bslz4KernelKind::U16,
            Bslz4Dtype::U32 | Bslz4Dtype::I32 => Bslz4KernelKind::U32,
        };
        let bslz4_pipeline = self.device.bslz4_pipeline(bslz4_kind)?;
        let max_tg_mem = self
            .device
            .info
            .max_threadgroup_memory_length
            .unwrap_or(32_768);
        let tile = self.tile_frames(chunks.len(), elem_bytes);
        let out_stride_bytes = if errors { 4 } else { 2 } * size_of::<f32>();

        let mut scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);

        let mut offset = 0usize;
        while offset < chunks.len() {
            let count = (chunks.len() - offset).min(tile);
            let tile_chunks = &chunks[offset..offset + count];

            let Bslz4Tile {
                descs,
                total_comp,
                max_block_bytes,
            } = parse_bslz4_tile(tile_chunks, self.pixels, elem_bytes, max_tg_mem)
                .map_err(MetalError::InvalidInput)?;

            let decoded_bytes = count * self.pixels * elem_bytes;
            let out_bytes = count * self.bins * out_stride_bytes;
            let desc_bytes = descs.len() * size_of::<u32>();

            let slot = &mut scratch.slots[0];
            slot.ensure_bslz4(&self.device, total_comp, desc_bytes, decoded_bytes)?;
            slot.output.ensure_shared(&self.device, out_bytes)?;

            // Copy compressed chunks into shared Metal buffer.
            {
                let comp_ptr = slot.bslz4_comp.get().contents().as_ptr().cast::<u8>();
                let mut pos = 0usize;
                for c in tile_chunks {
                    // SAFETY: `comp_buf` has capacity >= `total_comp`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(c.as_ptr(), comp_ptr.add(pos), c.len());
                    }
                    pos += c.len();
                }
            }
            // Copy descriptors and clear error flag.
            {
                let desc_ptr = slot.bslz4_desc.get().contents().as_ptr().cast::<u32>();
                // SAFETY: `desc_buf` has capacity >= `desc_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(descs.as_ptr(), desc_ptr, descs.len());
                }
                let err_ptr = slot.bslz4_err.get().contents().as_ptr().cast::<u32>();
                // SAFETY: `err_buf` has capacity >= 16 bytes.
                unsafe {
                    *err_ptr = 0;
                }
            }

            let cmd_buf = self.device.queue.commandBuffer().ok_or_else(|| {
                MetalError::Device("failed to create Metal command buffer".into())
            })?;

            // Pass 1: GPU BSLZ4 decode into `slot.bslz4_decoded`.
            let n_blocks = descs.len() / 4;
            if n_blocks > 0 {
                let enc = cmd_buf.computeCommandEncoder().ok_or_else(|| {
                    MetalError::Device("failed to create Metal BSLZ4 compute encoder".into())
                })?;
                enc.setComputePipelineState(&bslz4_pipeline);
                // SAFETY: buffers are valid for the lifetime of the command buffer.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&**slot.bslz4_comp.get()), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&**slot.bslz4_desc.get()), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&**slot.bslz4_decoded.get()), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&**slot.bslz4_err.get()), 0, 3);
                    let tg_mem = (max_block_bytes as usize).max(16).div_ceil(16) * 16;
                    enc.setThreadgroupMemoryLength_atIndex(tg_mem, 0);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: n_blocks,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                enc.endEncoding();
            }

            // Pass 2: Integrate decoded frames in-place within the same command buffer.
            self.encode_integrate(
                &cmd_buf,
                pixel_kind,
                InputBinding::Contiguous {
                    buf: slot.bslz4_decoded.get(),
                    offset: 0,
                },
                slot.output.get(),
                count as u32,
                errors,
                None,
            )?;

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            if let Some(err) = cmd_buf.error() {
                return Err(MetalError::Device(format!(
                    "Metal BSLZ4 command buffer failed: {err}"
                )));
            }
            // SAFETY: GPU execution has completed and `err_buf` is StorageModeShared.
            let err_val = unsafe { *slot.bslz4_err.get().contents().as_ptr().cast::<u32>() };
            if err_val != 0 {
                return Err(MetalError::InvalidInput(
                    "corrupt or invalid Bitshuffle/LZ4 stream".into(),
                ));
            }

            drain(offset, count, slot.output.get());
            offset += count;
        }
        Ok(())
    }

    pub(super) fn run_bslz4_raw(
        &self,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        errors: bool,
    ) -> Result<RawFrameResults, MetalError> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(chunks.len());
        self.run_bslz4_with_sink(chunks, dtype, errors, |_, count, output_buf| {
            self.drain_output_into_vecs(output_buf, count, errors, &mut out);
        })?;
        Ok(out)
    }

    pub(super) fn run_bslz4_1d(
        &self,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        errors: bool,
        radial: &[f64],
    ) -> Result<Vec<Fixed1dResult>, MetalError> {
        let raw = self.run_bslz4_raw(chunks, dtype, errors)?;
        Ok(raw
            .into_iter()
            .map(|(intensity, errors)| Fixed1dResult {
                radial: radial.to_vec(),
                intensity,
                errors,
            })
            .collect())
    }
}

#[inline(always)]
fn convert_bin(frame_raw: &[f32], b: usize, d: f64) -> f64 {
    if d == 0.0 {
        0.0
    } else {
        let i = b * 2;
        (frame_raw[i] as f64 + frame_raw[i + 1] as f64) / d
    }
}

#[inline(always)]
fn convert_bin_err(frame_raw: &[f32], b: usize, d: f64) -> (f64, f64) {
    if d == 0.0 {
        (0.0, 0.0)
    } else {
        let i = b * 4;
        let sig = frame_raw[i] as f64 + frame_raw[i + 1] as f64;
        let var = frame_raw[i + 2] as f64 + frame_raw[i + 3] as f64;
        (sig / d, var.max(0.0).sqrt() / d.abs())
    }
}

fn drain_frame_into_vecs(
    frame_raw: &[f32],
    den: &[f64],
    errors: bool,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let bins = den.len();
    let mut intensity = Vec::with_capacity(bins);
    if errors {
        let mut err = Vec::with_capacity(bins);
        let i_dst = intensity.spare_capacity_mut();
        let e_dst = err.spare_capacity_mut();
        for b in 0..bins {
            let (y, e) = convert_bin_err(frame_raw, b, den[b]);
            i_dst[b].write(y);
            e_dst[b].write(e);
        }
        // SAFETY: every element in `0..bins` was initialized in the loop above.
        unsafe {
            intensity.set_len(bins);
            err.set_len(bins);
        }
        (intensity, Some(err))
    } else {
        let i_dst = intensity.spare_capacity_mut();
        for b in 0..bins {
            i_dst[b].write(convert_bin(frame_raw, b, den[b]));
        }
        // SAFETY: every element in `0..bins` was initialized in the loop above.
        unsafe {
            intensity.set_len(bins);
        }
        (intensity, None)
    }
}

fn stage_frames_into(
    frames: Frames<'_, '_>,
    stacked: bool,
    offset: usize,
    count: usize,
    pixels: usize,
    dst: *mut c_void,
) {
    match frames {
        Frames::F64(slices) => {
            // SAFETY: `dst` has capacity for `count * pixels` f32 elements.
            let out = unsafe { std::slice::from_raw_parts_mut(dst.cast::<f32>(), count * pixels) };
            if stacked {
                let src = &slices[0][offset * pixels..(offset + count) * pixels];
                if src.len() >= PARALLEL_STAGE_THRESHOLD {
                    out.par_iter_mut()
                        .zip(src.par_iter())
                        .for_each(|(d, &s)| *d = s as f32);
                } else {
                    for (d, &s) in out.iter_mut().zip(src.iter()) {
                        *d = s as f32;
                    }
                }
            } else {
                out.par_chunks_exact_mut(pixels)
                    .zip(slices[offset..offset + count].par_iter())
                    .for_each(|(dst_frame, src_frame)| {
                        for (d, &s) in dst_frame.iter_mut().zip(src_frame.iter()) {
                            *d = s as f32;
                        }
                    });
            }
        }
        Frames::F32(slices) => {
            copy_typed(slices, stacked, offset, count, pixels, dst.cast::<f32>())
        }
        Frames::U16(slices) => {
            copy_typed(slices, stacked, offset, count, pixels, dst.cast::<u16>())
        }
        Frames::U32(slices) => {
            copy_typed(slices, stacked, offset, count, pixels, dst.cast::<u32>())
        }
        Frames::I32(slices) => {
            copy_typed(slices, stacked, offset, count, pixels, dst.cast::<i32>())
        }
    }
}

fn copy_typed<T: Copy + Send + Sync>(
    slices: &[&[T]],
    stacked: bool,
    offset: usize,
    count: usize,
    pixels: usize,
    dst: *mut T,
) {
    // SAFETY: `dst` has capacity for `count * pixels` elements of `T`.
    let out = unsafe { std::slice::from_raw_parts_mut(dst, count * pixels) };
    if stacked {
        let src = &slices[0][offset * pixels..(offset + count) * pixels];
        if src.len() >= PARALLEL_STAGE_THRESHOLD * 4 {
            out.par_chunks_mut(pixels)
                .zip(src.par_chunks(pixels))
                .for_each(|(d, s)| d.copy_from_slice(s));
        } else {
            out.copy_from_slice(src);
        }
    } else if count >= 2 {
        out.par_chunks_exact_mut(pixels)
            .zip(slices[offset..offset + count].par_iter())
            .for_each(|(d, s)| d.copy_from_slice(s));
    } else {
        out.copy_from_slice(slices[offset]);
    }
}

pub(super) fn prepare(
    integrator: &Integrator,
    shape: (usize, usize),
    _pixels: usize,
    n_points: usize,
    options: &Metal1dOptions,
) -> Result<Metal1dPlan, MetalError> {
    let dev = device(options.device()).map_err(|info| {
        MetalError::Unavailable(info.reason.unwrap_or_else(|| "unknown reason".into()))
    })?;
    let device_name = dev.info.device_name.clone().unwrap_or_default();
    with_table_1d(
        integrator,
        shape,
        n_points,
        options.input_order(),
        "Metal",
        map_table_error,
        |table| {
            let engine = Engine::build(
                Arc::clone(&dev),
                table,
                options.precision(),
                options.max_batch_bytes(),
                false,
            )?;
            Ok(Metal1dPlan {
                shape,
                n_points,
                precision: options.precision(),
                device: options.device(),
                device_name,
                radial: table.radial.clone(),
                max_batch_frames: engine.max_batch_frames,
                table_entries: engine.entries,
                engine,
            })
        },
    )
}

pub(super) fn prepare_2d(
    integrator: &Integrator,
    shape: (usize, usize),
    _pixels: usize,
    n_radial: usize,
    n_azimuthal: usize,
    azimuthal_range: Option<(f64, f64)>,
    options: &Metal2dOptions,
) -> Result<Metal2dPlan, MetalError> {
    let dev = device(options.device()).map_err(|info| {
        MetalError::Unavailable(info.reason.unwrap_or_else(|| "unknown reason".into()))
    })?;
    let device_name = dev.info.device_name.clone().unwrap_or_default();
    with_table_2d(
        integrator,
        shape,
        n_radial,
        n_azimuthal,
        azimuthal_range,
        options.input_order(),
        "Metal",
        map_table_error,
        |table, radial_axis, azimuthal_axis| {
            let engine = Engine::build(
                Arc::clone(&dev),
                table,
                options.precision(),
                options.max_batch_bytes(),
                true,
            )?;
            Ok(Metal2dPlan {
                shape,
                n_radial,
                n_azimuthal,
                precision: options.precision(),
                device: options.device(),
                device_name,
                radial: radial_axis,
                azimuthal: azimuthal_axis,
                max_batch_frames: engine.max_batch_frames,
                table_entries: engine.entries,
                engine,
            })
        },
    )
}
