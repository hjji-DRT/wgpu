//! [`PipelineCache`] backed by [`ID3D12PipelineLibrary`].
//!
//! Pipelines are named by a hash of their description's contents, so that a later
//! process finds them. The runtime checks the full description on load, so a name
//! collision only causes a miss. Data the runtime refuses (other driver or adapter)
//! is discarded for an empty library.

use alloc::{boxed::Box, vec, vec::Vec};
use core::slice;

use wgpu_sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows_core::{Interface as _, PCWSTR};

use super::pipeline_desc::{RenderPipelineStateStream, RenderPipelineStateStreamDesc};

/// Number of locks that guard pipeline loads. See [`Library::load_lock`].
const LOAD_LOCKS: usize = 16;

#[derive(Debug)]
pub struct PipelineCache {
    /// `None` if the runtime refused an empty library (some graphics debuggers do).
    library: Option<Library>,
}

unsafe impl Send for PipelineCache {}
unsafe impl Sync for PipelineCache {}

impl crate::DynPipelineCache for PipelineCache {}

#[derive(Debug)]
pub(super) struct Library {
    raw: ID3D12PipelineLibrary,
    raw1: Option<ID3D12PipelineLibrary1>,
    /// Read by the runtime while the library lives; declared after `raw*` to drop after them.
    _blob: Box<[u8]>,
    /// Threads must not load the same pipeline concurrently; striped by name.
    load_lock: [Mutex<()>; LOAD_LOCKS],
}

impl PipelineCache {
    /// Never fails: refused data is discarded.
    pub(super) fn new(device: &ID3D12Device1, data: Option<&[u8]>) -> Self {
        if let Some(data) = data.filter(|data| !data.is_empty()) {
            match Library::new(device, data.into()) {
                Ok(library) => {
                    return Self {
                        library: Some(library),
                    }
                }
                Err(err) => log::info!("DX12: pipeline cache data refused ({err}); starting empty"),
            }
        }
        match Library::new(device, Box::default()) {
            Ok(library) => Self {
                library: Some(library),
            },
            Err(err) => {
                log::warn!("DX12: pipeline library creation failed ({err}); cache disabled");
                Self { library: None }
            }
        }
    }

    pub(super) fn serialize(&self) -> Option<Vec<u8>> {
        let library = self.library.as_ref()?;
        // A concurrent store can make the size stale.
        for _ in 0..4 {
            let size = unsafe { library.raw.GetSerializedSize() };
            let mut data = vec![0u8; size];
            match unsafe { library.raw.Serialize(&mut data) } {
                Ok(()) => return Some(data),
                Err(err) => log::debug!("DX12: pipeline library serialization failed ({err})"),
            }
        }
        None
    }

    pub(super) fn library(&self) -> Option<&Library> {
        self.library.as_ref()
    }
}

impl Library {
    fn new(device: &ID3D12Device1, blob: Box<[u8]>) -> windows_core::Result<Self> {
        let raw: ID3D12PipelineLibrary = unsafe { device.CreatePipelineLibrary(&blob) }?;
        let raw1 = raw.cast::<ID3D12PipelineLibrary1>().ok();
        Ok(Self {
            raw,
            raw1,
            _blob: blob,
            load_lock: Default::default(),
        })
    }

    fn load_lock(&self, name: &PipelineName) -> &Mutex<()> {
        &self.load_lock[name.stripe()]
    }

    /// Loads a pipeline created from a pipeline state stream.
    ///
    /// # Safety
    /// The same as [`RenderPipelineStateStream::load_pipeline_state`].
    pub(super) unsafe fn load_stream(
        &self,
        name: &PipelineName,
        stream: &mut RenderPipelineStateStream<'_>,
    ) -> Option<ID3D12PipelineState> {
        let raw1 = self.raw1.as_ref()?;
        let _guard = self.load_lock(name).lock();
        unsafe { stream.load_pipeline_state(raw1, name.as_pcwstr()) }.ok()
    }

    /// # Safety
    /// `desc` and everything it points to must be valid.
    pub(super) unsafe fn load_graphics(
        &self,
        name: &PipelineName,
        desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    ) -> Option<ID3D12PipelineState> {
        let _guard = self.load_lock(name).lock();
        unsafe { self.raw.LoadGraphicsPipeline(name.as_pcwstr(), desc) }.ok()
    }

    /// # Safety
    /// `desc` and everything it points to must be valid.
    pub(super) unsafe fn load_compute(
        &self,
        name: &PipelineName,
        desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    ) -> Option<ID3D12PipelineState> {
        let _guard = self.load_lock(name).lock();
        unsafe { self.raw.LoadComputePipeline(name.as_pcwstr(), desc) }.ok()
    }

    /// Fails harmlessly if another thread stored the same name first.
    pub(super) fn store(&self, name: &PipelineName, pipeline: &ID3D12PipelineState) {
        if let Err(err) = unsafe { self.raw.StorePipeline(name.as_pcwstr(), pipeline) } {
            log::debug!("DX12: pipeline was not stored in the pipeline library ({err})");
        }
    }
}

/// NUL-terminated UTF-16 hex of a 128-bit content hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PipelineName([u16; 33]);

impl PipelineName {
    fn from_hash(hash: u128) -> Self {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut name = [0u16; 33];
        for (i, c) in name[..32].iter_mut().enumerate() {
            let nibble = (hash >> (124 - 4 * i)) & 0xf;
            *c = HEX[nibble as usize] as u16;
        }
        Self(name)
    }

    fn as_pcwstr(&self) -> PCWSTR {
        PCWSTR(self.0.as_ptr())
    }

    fn stripe(&self) -> usize {
        (self.0[31] as usize) % LOAD_LOCKS
    }
}

/// FNV-1a 128: names must be stable across processes and builds.
#[derive(Clone)]
pub(super) struct NameHasher(u128);

impl NameHasher {
    const OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
    const PRIME: u128 = 0x0000000001000000000000000000013b;

    pub(super) fn new() -> Self {
        Self(Self::OFFSET)
    }

    pub(super) fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u128;
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn u32(&mut self, value: u32) {
        self.write(&value.to_le_bytes());
    }

    fn i32(&mut self, value: i32) {
        self.write(&value.to_le_bytes());
    }

    fn f32(&mut self, value: f32) {
        self.u32(value.to_bits());
    }

    fn bool(&mut self, value: windows_core::BOOL) {
        self.u32(value.as_bool() as u32);
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.write(&(bytes.len() as u64).to_le_bytes());
        self.write(bytes);
    }

    pub(super) fn finish(&self) -> u128 {
        self.0
    }

    fn finish_name(&self) -> PipelineName {
        PipelineName::from_hash(self.0)
    }
}

/// # Safety
/// A non-null pointer must point to `BytecodeLength` readable bytes.
unsafe fn bytecode(shader: &D3D12_SHADER_BYTECODE) -> &[u8] {
    if shader.pShaderBytecode.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(shader.pShaderBytecode.cast(), shader.BytecodeLength) }
    }
}

/// # Safety
/// A non-null pointer must point to `count` valid elements.
unsafe fn array<'a, T>(ptr: *const T, count: u32) -> &'a [T] {
    if ptr.is_null() || count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, count as usize) }
    }
}

pub(super) fn compute_pipeline_name(root_signature: u128, cs: &[u8]) -> PipelineName {
    let mut h = NameHasher::new();
    h.write(b"wgpu-dx12-compute\0");
    h.write(&root_signature.to_le_bytes());
    h.bytes(cs);
    h.finish_name()
}

/// # Safety
/// Every pointer in `desc` must be null or valid, as for pipeline creation.
pub(super) unsafe fn render_pipeline_name(
    root_signature: u128,
    desc: &RenderPipelineStateStreamDesc<'_>,
) -> PipelineName {
    let mut h = NameHasher::new();
    h.write(b"wgpu-dx12-render\0");
    h.write(&root_signature.to_le_bytes());
    for shader in [
        &desc.vertex_shader,
        &desc.pixel_shader,
        &desc.task_shader,
        &desc.mesh_shader,
    ] {
        h.bytes(unsafe { bytecode(shader) });
    }

    let b = &desc.blend_state;
    h.bool(b.AlphaToCoverageEnable);
    h.bool(b.IndependentBlendEnable);
    for rt in &b.RenderTarget {
        h.bool(rt.BlendEnable);
        h.bool(rt.LogicOpEnable);
        h.i32(rt.SrcBlend.0);
        h.i32(rt.DestBlend.0);
        h.i32(rt.BlendOp.0);
        h.i32(rt.SrcBlendAlpha.0);
        h.i32(rt.DestBlendAlpha.0);
        h.i32(rt.BlendOpAlpha.0);
        h.i32(rt.LogicOp.0);
        h.u32(rt.RenderTargetWriteMask.into());
    }
    h.u32(desc.sample_mask);

    let r = &desc.rasterizer_state;
    h.i32(r.FillMode.0);
    h.i32(r.CullMode.0);
    h.bool(r.FrontCounterClockwise);
    h.i32(r.DepthBias);
    h.f32(r.DepthBiasClamp);
    h.f32(r.SlopeScaledDepthBias);
    h.bool(r.DepthClipEnable);
    h.bool(r.MultisampleEnable);
    h.bool(r.AntialiasedLineEnable);
    h.u32(r.ForcedSampleCount);
    h.i32(r.ConservativeRaster.0);

    let d = &desc.depth_stencil_state;
    h.bool(d.DepthEnable);
    h.i32(d.DepthWriteMask.0);
    h.i32(d.DepthFunc.0);
    h.bool(d.StencilEnable);
    h.u32(d.StencilReadMask.into());
    h.u32(d.StencilWriteMask.into());
    for face in [&d.FrontFace, &d.BackFace] {
        h.i32(face.StencilFailOp.0);
        h.i32(face.StencilDepthFailOp.0);
        h.i32(face.StencilPassOp.0);
        h.i32(face.StencilFunc.0);
    }

    h.i32(desc.primitive_topology_type.0);
    h.u32(desc.rtv_formats.NumRenderTargets);
    for format in &desc.rtv_formats.RTFormats {
        h.i32(format.0);
    }
    h.i32(desc.dsv_format.0);
    let DXGI_SAMPLE_DESC { Count, Quality } = desc.sample_desc;
    h.u32(Count);
    h.u32(Quality);
    h.u32(desc.node_mask);
    h.i32(desc.flags.0);

    match &desc.view_instancing {
        None => h.u32(0),
        Some(vi) => {
            h.u32(vi.ViewInstanceCount);
            h.i32(vi.Flags.0);
            for loc in unsafe { array(vi.pViewInstanceLocations, vi.ViewInstanceCount) } {
                h.u32(loc.ViewportArrayIndex);
                h.u32(loc.RenderTargetArrayIndex);
            }
        }
    }

    if !desc.vertex_shader.pShaderBytecode.is_null() {
        let il = &desc.input_layout;
        let elements = unsafe { array(il.pInputElementDescs, il.NumElements) };
        h.u32(elements.len() as u32);
        for e in elements {
            // The semantic name is always the same.
            h.u32(e.SemanticIndex);
            h.i32(e.Format.0);
            h.u32(e.InputSlot);
            h.u32(e.AlignedByteOffset);
            h.i32(e.InputSlotClass.0);
            h.u32(e.InstanceDataStepRate);
        }
        h.i32(desc.index_buffer_strip_cut_value.0);
    }

    h.finish_name()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_128_reference_values() {
        assert_eq!(
            NameHasher::new().finish(),
            0x6c62272e07bb014262b821756295c58d
        );
        let mut h = NameHasher::new();
        h.write(b"a");
        assert_eq!(h.finish(), 0xd228cb696f1a8caf78912b704e4a8964);
        let mut h = NameHasher::new();
        h.write(b"foobar");
        assert_eq!(h.finish(), 0x343e1662793c64bf6f0d3597ba446f18);
    }

    #[test]
    fn name_is_hex_and_nul_terminated() {
        let name = PipelineName::from_hash(0x0123456789abcdef_fedcba9876543210);
        let text: alloc::string::String = name.0[..32]
            .iter()
            .map(|&c| char::from_u32(c as u32).unwrap())
            .collect();
        assert_eq!(text, "0123456789abcdeffedcba9876543210");
        assert_eq!(name.0[32], 0);
        assert!(name.stripe() < LOAD_LOCKS);
    }

    #[test]
    fn length_prefix_separates_byte_strings() {
        let mut a = NameHasher::new();
        a.bytes(b"ab");
        a.bytes(b"c");
        let mut b = NameHasher::new();
        b.bytes(b"a");
        b.bytes(b"bc");
        assert_ne!(a.finish(), b.finish());
    }

    #[test]
    fn compute_names() {
        let a = compute_pipeline_name(1, &[1, 2, 3]);
        assert_eq!(a, compute_pipeline_name(1, &[1, 2, 3]));
        assert_ne!(a, compute_pipeline_name(2, &[1, 2, 3]));
        assert_ne!(a, compute_pipeline_name(1, &[1, 2, 4]));
    }

    fn render_desc<'a>(
        vs: &'a [u8],
        ps: &'a [u8],
        elements: &'a [D3D12_INPUT_ELEMENT_DESC],
    ) -> RenderPipelineStateStreamDesc<'a> {
        let shader = |code: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        };
        RenderPipelineStateStreamDesc {
            root_signature: None,
            pixel_shader: shader(ps),
            blend_state: Default::default(),
            sample_mask: !0,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            rtv_formats: Default::default(),
            dsv_format: Default::default(),
            sample_desc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            node_mask: 0,
            cached_pso: Default::default(),
            flags: D3D12_PIPELINE_STATE_FLAG_NONE,
            view_instancing: None,
            vertex_shader: shader(vs),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: elements.as_ptr(),
                NumElements: elements.len() as u32,
            },
            index_buffer_strip_cut_value: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            stream_output: Default::default(),
            task_shader: Default::default(),
            mesh_shader: Default::default(),
        }
    }

    #[test]
    fn render_names_depend_on_contents_not_pointers() {
        let elements = [D3D12_INPUT_ELEMENT_DESC {
            SemanticIndex: 0,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT,
            ..Default::default()
        }];
        let vs = [1u8, 2, 3];
        let ps = [4u8, 5];
        let vs2 = vs;
        let ps2 = ps;
        let elements2 = elements;
        let a = unsafe { render_pipeline_name(7, &render_desc(&vs, &ps, &elements)) };
        let b = unsafe { render_pipeline_name(7, &render_desc(&vs2, &ps2, &elements2)) };
        assert_eq!(a, b);

        assert_ne!(a, unsafe {
            render_pipeline_name(8, &render_desc(&vs, &ps, &elements))
        });
        assert_ne!(a, unsafe {
            render_pipeline_name(7, &render_desc(&vs, &[4, 6], &elements))
        });
        assert_ne!(a, unsafe {
            render_pipeline_name(7, &render_desc(&vs, &ps, &[]))
        });
        let mut blended = render_desc(&vs, &ps, &elements);
        blended.blend_state.RenderTarget[0].BlendEnable = true.into();
        assert_ne!(a, unsafe { render_pipeline_name(7, &blended) });
        let mut culled = render_desc(&vs, &ps, &elements);
        culled.rasterizer_state.CullMode = D3D12_CULL_MODE_BACK;
        assert_ne!(a, unsafe { render_pipeline_name(7, &culled) });
        let mut depth = render_desc(&vs, &ps, &elements);
        depth.depth_stencil_state.DepthEnable = true.into();
        assert_ne!(a, unsafe { render_pipeline_name(7, &depth) });
    }

    #[test]
    fn swapping_shader_stages_changes_the_name() {
        let a = unsafe { render_pipeline_name(0, &render_desc(&[1], &[2], &[])) };
        let b = unsafe { render_pipeline_name(0, &render_desc(&[2], &[1], &[])) };
        assert_ne!(a, b);
    }
}
