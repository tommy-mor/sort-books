//! WebAssembly + WebGL2 replay of a sort-books run.
//!
//! Everything heavy happens here: the vote log is decoded, rank
//! centrality is re-run (the same `sortcore::Ranker` the sorter uses) to
//! produce a snapshot of every item's rank and score every `every`
//! votes, and two canvases are drawn straight from GPU buffers.
//!
//! - **Grid**: the n×n matrix of pairs. Each vote is two instanced quads,
//!   (row a, col b) and its mirror, coloured by how strongly the row
//!   sentence was preferred. Axes are in book order or in the ranking of
//!   the moment — the vertex shader looks each item's position up in the
//!   snapshot texture, so re-sorting 200k cells per frame costs nothing
//!   on the CPU.
//! - **Series**: one polyline per sentence through the snapshots, drawn
//!   as instanced line segments with no vertex buffers at all: the
//!   instance id names (item, segment) and the shader fetches both
//!   endpoints from the snapshot texture.
//!
//! The snapshot texture is RG32F: R = rank position as a fraction
//! (0 = best), G = score × n. Each snapshot is wrapped onto as many
//! 4096-texel rows as it needs, so item count is not bound by texture width.

mod gl;

use gl::Program;
use sortcore::{votelog, Ranker, Vote};
use wasm_bindgen::prelude::*;
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as GL, WebGlBuffer, WebGlFramebuffer, WebGlTexture, WebGlVertexArrayObject,
};

const GRID_VS: &str = r#"#version 300 es
precision highp float;
precision highp sampler2D;
layout(location = 0) in vec4 a_inst; // row item, col item, row's share, vote index
uniform sampler2D u_hist;
uniform int u_w;          // snapshot texture width; a snapshot wraps onto u_r rows
uniform int u_r;
ivec2 tx(int item, int s) { return ivec2(item % u_w, s * u_r + item / u_w); }
uniform int u_snap;       // snapshot row below the cursor
uniform float u_frac;     // blend towards the next snapshot
uniform float u_rank;     // 0 = book order, 1 = rank order
uniform float u_n;
uniform vec2 u_center;    // grid coords in [0,1]^2 at the canvas centre
uniform float u_zoom;
uniform float u_px;       // canvas size in pixels (square)
uniform float u_cursor;   // votes shown
uniform float u_flash;    // how many most-recent votes glow
out float v_share;
out float v_fresh;
float pos(float item) {
  float book = (item + 0.5) / u_n;
  int i = int(item);
  float r = mix(texelFetch(u_hist, tx(i, u_snap), 0).r, texelFetch(u_hist, tx(i, u_snap + 1), 0).r, u_frac);
  return mix(book, r, u_rank);
}
void main() {
  if (a_inst.w >= u_cursor) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) - 0.5;
  vec2 c = vec2(pos(a_inst.y), pos(a_inst.x));
  float size = max(u_zoom * u_px / u_n, 2.0);
  vec2 clip = (c - u_center) * u_zoom * 2.0 + corner * size * 2.0 / u_px;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  v_share = a_inst.z;
  v_fresh = clamp(1.0 - (u_cursor - a_inst.w) / u_flash, 0.0, 1.0);
}"#;

// Diverging: blue = the row sentence was preferred, red = the column
// sentence, neutral gray at an even split.
const GRID_FS: &str = r#"#version 300 es
precision mediump float;
in float v_share;
in float v_fresh;
uniform float u_span;
out vec4 o;
void main() {
  float t = clamp((v_share - 0.5) / u_span, -1.0, 1.0);
  vec3 mid = vec3(0.30, 0.30, 0.30);
  vec3 c = t > 0.0 ? mix(mid, vec3(0.25, 0.60, 1.0), t) : mix(mid, vec3(0.95, 0.27, 0.25), -t);
  o = vec4(mix(c, vec3(1.0), v_fresh * 0.85), 0.92);
}"#;

const SERIES_COMMON: &str = r#"
precision highp float;
precision highp sampler2D;
uniform sampler2D u_hist;
uniform int u_w;          // snapshot texture width; a snapshot wraps onto u_r rows
uniform int u_r;
ivec2 tx(int item, int s) { return ivec2(item % u_w, s * u_r + item / u_w); }
uniform int u_n;
uniform float u_every;
uniform float u_total;
uniform float u_xmax;
uniform float u_score;    // 0 = rank on y, 1 = log score on y
uniform float u_range;    // log2 half-range for score mode
vec2 point(int item, int s) {
  vec2 h = texelFetch(u_hist, tx(item, s), 0).rg;
  float x = min(float(s) * u_every, u_total) / u_xmax;
  float y = mix(h.r, 0.5 - 0.5 * log2(max(h.g, 1e-20)) / u_range, u_score);
  return vec2(x * 2.0 - 1.0, 1.0 - 2.0 * y);
}"#;

const LINES_VS_MAIN: &str = r#"
uniform int u_last;       // newest snapshot: colour follows the item's latest rank
out float v_s;
out float v_c;
void main() {
  int item = gl_InstanceID % u_n;
  int s = gl_InstanceID / u_n + gl_VertexID;
  gl_Position = vec4(point(item, s), 0.0, 1.0);
  v_s = float(s);
  v_c = texelFetch(u_hist, tx(item, u_last), 0).r;
}"#;

// Sequential single hue: light for sentences that end near the top,
// dark for the bottom. Lines accumulate additively into a float buffer
// (rgb = summed colour, a = how many lines crossed the pixel) and
// TONE_FS turns that into the picture: hue is the average of the lines
// through a pixel, brightness saturates smoothly with their number.
// Blending 8,000 lines straight into an 8-bit canvas instead either
// clips to white or quantizes into bands.
const LINES_FS: &str = r#"#version 300 es
precision mediump float;
in float v_s;
in float v_c;
uniform float u_cursor_snap;
uniform float u_alpha;
out vec4 o;
void main() {
  if (v_s > u_cursor_snap) discard;
  vec3 c = mix(vec3(0.72, 0.88, 1.0), vec3(0.07, 0.22, 0.60), v_c);
  o = vec4(c, 1.0) * u_alpha;
}"#;

const TONE_VS: &str = r#"#version 300 es
void main() {
  gl_Position = vec4(float(gl_VertexID & 1) * 2.0 - 1.0, float(gl_VertexID >> 1) * 2.0 - 1.0, 0.0, 1.0);
}"#;

const TONE_FS: &str = r#"#version 300 es
precision highp float;
uniform sampler2D u_acc;
uniform float u_k;        // line count at which a pixel is ~63% bright
out vec4 o;
void main() {
  vec4 a = texelFetch(u_acc, ivec2(gl_FragCoord.xy), 0);
  vec3 bg = vec3(0.098);
  if (a.a <= 0.0) { o = vec4(bg, 1.0); return; }
  float b = mix(0.32, 1.0, 1.0 - exp(-a.a / u_k));   // a lone line stays visible
  o = vec4(mix(bg, a.rgb / a.a, b), 1.0);
}"#;

const THICK_VS_MAIN: &str = r#"
uniform int u_item;
uniform vec2 u_px;
uniform float u_width;
out float v_s;
void main() {
  int s = gl_InstanceID;
  vec2 p0 = point(u_item, s);
  vec2 p1 = point(u_item, s + 1);
  vec2 d = (p1 - p0) * u_px;
  vec2 nrm = normalize(vec2(-d.y, d.x) + vec2(0.0, 1e-6)) / u_px * u_width;
  float along = float(gl_VertexID >> 1);
  float side = float(gl_VertexID & 1) * 2.0 - 1.0;
  gl_Position = vec4(mix(p0, p1, along) + nrm * side, 0.0, 1.0);
  v_s = float(s) + along;
}"#;

const THICK_FS: &str = r#"#version 300 es
precision mediump float;
in float v_s;
uniform float u_cursor_snap;
uniform vec4 u_color;
out vec4 o;
void main() {
  if (v_s > u_cursor_snap) discard;
  o = u_color;
}"#;

struct Grid {
    gl: GL,
    prog: Program,
    rect: Program,
    vao: WebGlVertexArrayObject,
    buf: WebGlBuffer,
    hist: WebGlTexture,
    uploaded: usize,
    center: (f32, f32),
    zoom: f32,
    rank_order: bool,
}

struct Series {
    gl: GL,
    lines: Program,
    thick: Program,
    rect: Program,
    tone: Program,
    vao: WebGlVertexArrayObject,
    hist: WebGlTexture,
    /// float accumulation target, when the GPU can render to one
    acc: Option<(WebGlFramebuffer, WebGlTexture)>,
    acc_size: (i32, i32),
    score_mode: bool,
}

#[wasm_bindgen]
pub struct Viz {
    n: usize,
    every: usize,
    votes: Vec<Vote>,
    ranker: Ranker,
    applied: usize,
    /// votes included in each snapshot; `snap_votes[0] == 0`
    snap_votes: Vec<usize>,
    /// RG per item per snapshot (rank fraction, score × n)
    hist: Vec<f32>,
    hist_cap: usize,
    layout: Layout,
    max_snaps: usize,
    log_range: f32,
    grid: Grid,
    series: Series,
    highlight: i32,
    pinned: Vec<u32>,
}

/// Layout of the snapshot texture. A snapshot of `n` items is wrapped
/// onto `rows` texture rows of `width` texels, so a book can have more
/// items than the GPU's maximum texture width.
#[derive(Clone, Copy)]
struct Layout {
    n: usize,
    width: usize,
    rows: usize,
}

impl Layout {
    fn new(n: usize, max_tex: usize) -> Self {
        let width = n.clamp(1, max_tex.min(4096));
        Layout { n, width, rows: n.div_ceil(width).max(1) }
    }
}

/// (Re)allocate the snapshot texture for `cap` snapshots and upload the
/// ones already in `data` (2 floats per item per snapshot).
fn alloc_hist(gl: &GL, tex: &WebGlTexture, l: Layout, cap: usize, data: &[f32]) -> Result<(), JsValue> {
    gl.bind_texture(GL::TEXTURE_2D, Some(tex));
    gl.pixel_storei(GL::UNPACK_ALIGNMENT, 1);
    gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
        GL::TEXTURE_2D,
        0,
        GL::RG32F as i32,
        l.width as i32,
        (cap * l.rows) as i32,
        0,
        GL::RG,
        GL::FLOAT,
        None,
    )?;
    for p in [GL::TEXTURE_MIN_FILTER, GL::TEXTURE_MAG_FILTER] {
        gl.tex_parameteri(GL::TEXTURE_2D, p, GL::NEAREST as i32);
    }
    for p in [GL::TEXTURE_WRAP_S, GL::TEXTURE_WRAP_T] {
        gl.tex_parameteri(GL::TEXTURE_2D, p, GL::CLAMP_TO_EDGE as i32);
    }
    for (s, row) in data.chunks_exact(2 * l.n).enumerate() {
        upload_snapshot(gl, tex, l, s, row)?;
    }
    Ok(())
}

fn upload_snapshot(gl: &GL, tex: &WebGlTexture, l: Layout, s: usize, row: &[f32]) -> Result<(), JsValue> {
    gl.bind_texture(GL::TEXTURE_2D, Some(tex));
    gl.pixel_storei(GL::UNPACK_ALIGNMENT, 1);
    let arr = js_sys::Float32Array::new_with_length((l.width * l.rows * 2) as u32);
    arr.subarray(0, row.len() as u32).copy_from(row);
    gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
        GL::TEXTURE_2D,
        0,
        0,
        (s * l.rows) as i32,
        l.width as i32,
        l.rows as i32,
        GL::RG,
        GL::FLOAT,
        Some(&arr),
    )
}

fn clear(gl: &GL, w: i32, h: i32) {
    gl.viewport(0, 0, w, h);
    gl.clear_color(0.098, 0.098, 0.098, 1.0);
    gl.clear(GL::COLOR_BUFFER_BIT);
}

#[wasm_bindgen]
impl Viz {
    /// `n` items; a snapshot is taken every `every` votes.
    #[wasm_bindgen(constructor)]
    pub fn new(grid_canvas: HtmlCanvasElement, series_canvas: HtmlCanvasElement, n: usize, every: usize) -> Result<Viz, JsValue> {
        let every = every.max(1);
        let hist_cap = 128;

        let g = gl::context(&grid_canvas)?;
        let max_tex = g.get_parameter(GL::MAX_TEXTURE_SIZE)?.as_f64().unwrap_or(4096.0) as usize;
        let layout = Layout::new(n, max_tex);
        let max_snaps = max_tex / layout.rows;
        let hist_cap = hist_cap.min(max_snaps);
        let grid_vao = g.create_vertex_array().ok_or("vao")?;
        let buf = g.create_buffer().ok_or("buffer")?;
        g.bind_vertex_array(Some(&grid_vao));
        g.bind_buffer(GL::ARRAY_BUFFER, Some(&buf));
        g.enable_vertex_attrib_array(0);
        g.vertex_attrib_pointer_with_i32(0, 4, GL::FLOAT, false, 16, 0);
        g.vertex_attrib_divisor(0, 1);
        let grid_hist = g.create_texture().ok_or("texture")?;
        alloc_hist(&g, &grid_hist, layout, hist_cap, &[])?;
        let grid = Grid {
            prog: Program::new(&g, GRID_VS, GRID_FS)?,
            rect: Program::new(&g, gl::RECT_VS, gl::RECT_FS)?,
            vao: grid_vao,
            buf,
            hist: grid_hist,
            uploaded: 0,
            center: (0.5, 0.5),
            zoom: 1.0,
            rank_order: true,
            gl: g,
        };

        let s = gl::context(&series_canvas)?;
        let series_vao = s.create_vertex_array().ok_or("vao")?;
        let series_hist = s.create_texture().ok_or("texture")?;
        alloc_hist(&s, &series_hist, layout, hist_cap, &[])?;
        let head = "#version 300 es";
        let acc = match s.get_extension("EXT_color_buffer_float") {
            Ok(Some(_)) => Some((s.create_framebuffer().ok_or("framebuffer")?, s.create_texture().ok_or("texture")?)),
            _ => None,
        };
        let series = Series {
            lines: Program::new(&s, &format!("{head}{SERIES_COMMON}{LINES_VS_MAIN}"), LINES_FS)?,
            thick: Program::new(&s, &format!("{head}{SERIES_COMMON}{THICK_VS_MAIN}"), THICK_FS)?,
            rect: Program::new(&s, gl::RECT_VS, gl::RECT_FS)?,
            tone: Program::new(&s, TONE_VS, TONE_FS)?,
            vao: series_vao,
            hist: series_hist,
            acc,
            acc_size: (0, 0),
            score_mode: false,
            gl: s,
        };

        let mut viz = Viz {
            n,
            every,
            votes: Vec::new(),
            ranker: Ranker::new(n),
            applied: 0,
            snap_votes: Vec::new(),
            hist: Vec::new(),
            hist_cap,
            layout,
            max_snaps,
            log_range: 0.25,
            grid,
            series,
            highlight: -1,
            pinned: Vec::new(),
        };
        // Snapshot 0: nothing known, everyone in the middle.
        let row: Vec<f32> = (0..n).flat_map(|_| [0.5f32, 1.0]).collect();
        viz.push_snapshot(0, &row)?;
        Ok(viz)
    }

    /// Append raw vote-log bytes (whole 16-byte records).
    pub fn push_votes(&mut self, bytes: &[u8]) {
        self.votes.extend(votelog::decode_all(bytes));
    }

    pub fn total_votes(&self) -> usize {
        self.votes.len()
    }

    /// Votes covered by computed snapshots; the replay cursor may go this far.
    pub fn frontier(&self) -> usize {
        *self.snap_votes.last().unwrap_or(&0)
    }

    pub fn snapshots(&self) -> usize {
        self.snap_votes.len()
    }

    /// Round number of vote `i` (for the status line).
    pub fn round_at(&self, votes: usize) -> u32 {
        if votes == 0 || self.votes.is_empty() {
            0
        } else {
            self.votes[votes.min(self.votes.len()) - 1].round + 1
        }
    }

    /// Advance rank centrality towards the end of the log for up to
    /// `budget_ms`. Returns true once snapshots cover every vote.
    pub fn compute(&mut self, budget_ms: f64) -> Result<bool, JsValue> {
        let start = js_sys::Date::now();
        loop {
            let total = self.votes.len();
            if self.frontier() == total {
                return Ok(true);
            }
            // A partial tail snapshot is superseded once more votes exist.
            if self.frontier() % self.every != 0 {
                self.snap_votes.pop();
                self.hist.truncate(self.snap_votes.len() * 2 * self.n);
            }
            let target = (self.snap_votes.len() * self.every).min(total);
            for i in self.applied..target {
                self.ranker.add_vote(self.votes[i]);
            }
            self.applied = target;
            self.ranker.solve(300, 1e-5);

            let n = self.n;
            let mut row = vec![0f32; 2 * n];
            for (p, &item) in self.ranker.order().iter().enumerate() {
                row[2 * item as usize] = (p as f32 + 0.5) / n as f32;
            }
            // The score axis fits the newest snapshot; the wild swings of the
            // first, still-disconnected rounds are allowed to leave the chart.
            let mut range = 0.25f32;
            for (i, &s) in self.ranker.scores().iter().enumerate() {
                let rel = (s * n as f64) as f32;
                row[2 * i + 1] = rel;
                range = range.max(rel.max(1e-20).log2().abs() * 1.15);
            }
            self.log_range = range;
            self.push_snapshot(target, &row)?;
            if js_sys::Date::now() - start > budget_ms {
                return Ok(self.frontier() == self.votes.len());
            }
        }
    }

    fn push_snapshot(&mut self, votes: usize, row: &[f32]) -> Result<(), JsValue> {
        let s = self.snap_votes.len();
        self.snap_votes.push(votes);
        self.hist.extend_from_slice(row);
        if s >= self.max_snaps {
            return Err(JsValue::from_str("too many snapshots for this GPU's texture height"));
        }
        if s >= self.hist_cap {
            self.hist_cap = (self.hist_cap * 2).min(self.max_snaps);
            alloc_hist(&self.grid.gl, &self.grid.hist, self.layout, self.hist_cap, &self.hist)?;
            alloc_hist(&self.series.gl, &self.series.hist, self.layout, self.hist_cap, &self.hist)?;
        } else {
            upload_snapshot(&self.grid.gl, &self.grid.hist, self.layout, s, row)?;
            upload_snapshot(&self.series.gl, &self.series.hist, self.layout, s, row)?;
        }
        Ok(())
    }

    /// Fractional snapshot index for a vote count.
    fn snap_at(&self, votes: f64) -> f64 {
        let last = self.snap_votes.len() - 1;
        if last == 0 {
            return 0.0;
        }
        let full = (last - 1) as f64 * self.every as f64;
        if votes <= full {
            votes / self.every as f64
        } else {
            let tail = self.snap_votes[last] as f64 - full;
            (last - 1) as f64 + ((votes - full) / tail.max(1.0)).min(1.0)
        }
    }

    // ---- interaction -------------------------------------------------

    pub fn set_rank_order(&mut self, on: bool) {
        self.grid.rank_order = on;
    }

    pub fn set_score_mode(&mut self, on: bool) {
        self.series.score_mode = on;
    }

    pub fn set_highlight(&mut self, item: i32) {
        self.highlight = item;
    }

    pub fn toggle_pin(&mut self, item: u32) {
        match self.pinned.iter().position(|&p| p == item) {
            Some(i) => {
                self.pinned.remove(i);
            }
            None => self.pinned.push(item),
        }
    }

    pub fn pinned(&self) -> Vec<u32> {
        self.pinned.clone()
    }

    /// Zoom the grid by `factor` about a point given in canvas fractions.
    pub fn grid_zoom(&mut self, fx: f32, fy: f32, factor: f32) {
        let g = &mut self.grid;
        let before = (g.center.0 + (fx - 0.5) / g.zoom, g.center.1 + (fy - 0.5) / g.zoom);
        g.zoom = (g.zoom * factor).clamp(1.0, self.n as f32 / 4.0);
        g.center = (before.0 - (fx - 0.5) / g.zoom, before.1 - (fy - 0.5) / g.zoom);
        Self::clamp_view(g);
    }

    /// Pan the grid by a drag given in canvas fractions.
    pub fn grid_pan(&mut self, dx: f32, dy: f32) {
        let g = &mut self.grid;
        g.center = (g.center.0 - dx / g.zoom, g.center.1 - dy / g.zoom);
        Self::clamp_view(g);
    }

    pub fn grid_reset(&mut self) {
        self.grid.center = (0.5, 0.5);
        self.grid.zoom = 1.0;
    }

    fn clamp_view(g: &mut Grid) {
        let half = 0.5 / g.zoom;
        g.center.0 = g.center.0.clamp(half, 1.0 - half);
        g.center.1 = g.center.1.clamp(half, 1.0 - half);
    }

    /// Item ids best-first at the snapshot at or before `votes`.
    pub fn order_at(&self, votes: usize) -> Vec<u32> {
        let s = self.snap_at(votes as f64).floor() as usize;
        self.order_of(s)
    }

    fn order_of(&self, s: usize) -> Vec<u32> {
        let n = self.n;
        if s == 0 {
            return (0..n as u32).collect();
        }
        let row = &self.hist[s * 2 * n..(s + 1) * 2 * n];
        let mut order = vec![0u32; n];
        for i in 0..n {
            let p = ((row[2 * i] * n as f32 - 0.5).round() as usize).min(n - 1);
            order[p] = i as u32;
        }
        order
    }

    /// Rank (0-based) and relative score of `item` at `votes`.
    pub fn item_at(&self, item: usize, votes: usize) -> Vec<f32> {
        let s = self.snap_at(votes as f64).floor() as usize;
        let k = (s * self.n + item) * 2;
        vec![(self.hist[k] * self.n as f32 - 0.5).round(), self.hist[k + 1]]
    }

    /// What is under the pointer on the grid: `[row item, col item, row's
    /// share]`; share is NaN when the pair has not been judged by `votes`.
    pub fn grid_pick(&self, fx: f32, fy: f32, votes: usize) -> Vec<f32> {
        let g = &self.grid;
        let gx = g.center.0 + (fx - 0.5) / g.zoom;
        let gy = g.center.1 + (fy - 0.5) / g.zoom;
        if !(0.0..1.0).contains(&gx) || !(0.0..1.0).contains(&gy) {
            return vec![];
        }
        let n = self.n;
        let (px, py) = ((gx * n as f32) as usize, (gy * n as f32) as usize);
        let (row, col) = if g.rank_order {
            let s = self.snap_at(votes as f64).round() as usize;
            let order = self.order_of(s.min(self.snap_votes.len() - 1));
            (order[py.min(n - 1)], order[px.min(n - 1)])
        } else {
            (py.min(n - 1) as u32, px.min(n - 1) as u32)
        };
        let mut share = f32::NAN;
        if self.ranker.has_pair(row, col) || votes > self.applied {
            for v in &self.votes[..votes.min(self.votes.len())] {
                if v.a == row && v.b == col {
                    share = v.share_a;
                    break;
                }
                if v.a == col && v.b == row {
                    share = 1.0 - v.share_a;
                    break;
                }
            }
        }
        vec![row as f32, col as f32, share]
    }

    /// The item whose line is nearest the pointer on the series chart.
    pub fn series_pick(&self, fx: f32, fy: f32, xmax_votes: f64) -> i32 {
        let votes = (fx as f64 * xmax_votes).clamp(0.0, self.frontier() as f64);
        let s = (self.snap_at(votes).round() as usize).min(self.snap_votes.len() - 1);
        let n = self.n;
        if s == 0 {
            return -1;
        }
        let row = &self.hist[s * 2 * n..(s + 1) * 2 * n];
        let mut best = (f32::MAX, -1);
        for i in 0..n {
            let y = if self.series.score_mode {
                0.5 - 0.5 * row[2 * i + 1].max(1e-20).log2() / self.log_range
            } else {
                row[2 * i]
            };
            let d = (y - fy).abs();
            if d < best.0 {
                best = (d, i as i32);
            }
        }
        best.1
    }

    // ---- drawing -----------------------------------------------------

    /// Draw both canvases with `cursor` votes shown (fractional while
    /// playing, so re-sorting and line growth are smooth).
    pub fn render(&mut self, cursor: f64, xmax_votes: f64, gw: i32, gh: i32, sw: i32, sh: i32) {
        let cursor = cursor.clamp(0.0, self.frontier() as f64);
        let cs = self.snap_at(cursor);
        let last = (self.snap_votes.len() - 1) as i32;
        let lo = (cs.floor() as i32).min((last - 1).max(0));
        let frac = if last == 0 { 0.0 } else { (cs - lo as f64).clamp(0.0, 1.0) as f32 };
        self.draw_grid(cursor, lo, frac, gw, gh);
        self.draw_series(cs as f32, last, cursor, xmax_votes, sw, sh);
    }

    fn draw_grid(&mut self, cursor: f64, lo: i32, frac: f32, w: i32, h: i32) {
        let n = self.n as f32;
        // Upload instances for votes not yet on the GPU.
        if self.grid.uploaded != self.votes.len() {
            let mut data = Vec::with_capacity(self.votes.len() * 8);
            for (i, v) in self.votes.iter().enumerate() {
                data.extend_from_slice(&[v.a as f32, v.b as f32, v.share_a, i as f32]);
                data.extend_from_slice(&[v.b as f32, v.a as f32, 1.0 - v.share_a, i as f32]);
            }
            let g = &self.grid.gl;
            g.bind_buffer(GL::ARRAY_BUFFER, Some(&self.grid.buf));
            g.buffer_data_with_array_buffer_view(GL::ARRAY_BUFFER, &js_sys::Float32Array::from(data.as_slice()), GL::DYNAMIC_DRAW);
            self.grid.uploaded = self.votes.len();
        }
        let grid = &self.grid;
        let g = &grid.gl;
        clear(g, w, h);
        g.enable(GL::BLEND);
        g.blend_func(GL::SRC_ALPHA, GL::ONE_MINUS_SRC_ALPHA);
        g.use_program(Some(&grid.prog.p));
        g.active_texture(GL::TEXTURE0);
        g.bind_texture(GL::TEXTURE_2D, Some(&grid.hist));
        let p = &grid.prog;
        p.i(g, "u_hist", 0);
        p.i(g, "u_w", self.layout.width as i32);
        p.i(g, "u_r", self.layout.rows as i32);
        p.i(g, "u_snap", lo);
        p.f(g, "u_frac", frac);
        p.f(g, "u_rank", if grid.rank_order { 1.0 } else { 0.0 });
        p.f(g, "u_n", n);
        p.v2(g, "u_center", grid.center.0, grid.center.1);
        p.f(g, "u_zoom", grid.zoom);
        p.f(g, "u_px", w.min(h) as f32);
        p.f(g, "u_cursor", cursor as f32);
        p.f(g, "u_flash", (self.every as f32 * 0.75).max(1.0));
        p.f(g, "u_span", 0.10);
        g.bind_vertex_array(Some(&grid.vao));
        let shown = (cursor.ceil() as usize).min(self.votes.len());
        g.draw_arrays_instanced(GL::TRIANGLE_STRIP, 0, 4, (shown * 2) as i32);

        // Crosshair on the highlighted and pinned sentences.
        g.use_program(Some(&grid.rect.p));
        let line = 1.5 / w.min(h) as f32;
        let cross = |item: u32, color: [f32; 4]| {
            let pos = if grid.rank_order {
                let k = |s: i32| self.hist[(s as usize * self.n + item as usize) * 2];
                let next = (lo + 1).min(self.snap_votes.len() as i32 - 1);
                k(lo) + (k(next) - k(lo)) * frac
            } else {
                (item as f32 + 0.5) / n
            };
            let cx = (pos - grid.center.0) * grid.zoom * 2.0;
            let cy = -(pos - grid.center.1) * grid.zoom * 2.0;
            grid.rect.v4(g, "u_color", color);
            grid.rect.v4(g, "u_rect", [cx - line, -1.0, cx + line, 1.0]);
            g.draw_arrays(GL::TRIANGLE_STRIP, 0, 4);
            grid.rect.v4(g, "u_rect", [-1.0, cy - line, 1.0, cy + line]);
            g.draw_arrays(GL::TRIANGLE_STRIP, 0, 4);
        };
        for &item in &self.pinned {
            cross(item, [1.0, 0.72, 0.2, 0.55]);
        }
        if self.highlight >= 0 {
            cross(self.highlight as u32, [1.0, 1.0, 1.0, 0.6]);
        }
    }

    fn draw_series(&mut self, cs: f32, last: i32, cursor: f64, xmax: f64, w: i32, h: i32) {
        // (Re)size the accumulation buffer to the canvas.
        if let Some((fb, tex)) = &self.series.acc {
            if self.series.acc_size != (w, h) {
                let g = &self.series.gl;
                g.active_texture(GL::TEXTURE1);
                g.bind_texture(GL::TEXTURE_2D, Some(tex));
                let ok = g
                    .tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
                        GL::TEXTURE_2D, 0, GL::RGBA16F as i32, w, h, 0, GL::RGBA, GL::HALF_FLOAT, None,
                    )
                    .is_ok();
                g.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MIN_FILTER, GL::NEAREST as i32);
                g.tex_parameteri(GL::TEXTURE_2D, GL::TEXTURE_MAG_FILTER, GL::NEAREST as i32);
                g.bind_framebuffer(GL::FRAMEBUFFER, Some(fb));
                g.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT0, GL::TEXTURE_2D, Some(tex), 0);
                let complete = g.check_framebuffer_status(GL::FRAMEBUFFER) == GL::FRAMEBUFFER_COMPLETE;
                g.bind_framebuffer(GL::FRAMEBUFFER, None);
                g.active_texture(GL::TEXTURE0);
                if ok && complete {
                    self.series.acc_size = (w, h);
                } else {
                    self.series.acc = None;
                }
            }
        }
        let ser = &self.series;
        let g = &ser.gl;
        clear(g, w, h);
        g.enable(GL::BLEND);
        g.bind_vertex_array(Some(&ser.vao));
        g.active_texture(GL::TEXTURE0);
        g.bind_texture(GL::TEXTURE_2D, Some(&ser.hist));
        let xmax = xmax.max(1.0) as f32;
        let common = |p: &Program| {
            g.use_program(Some(&p.p));
            p.i(g, "u_hist", 0);
            p.i(g, "u_w", self.layout.width as i32);
            p.i(g, "u_r", self.layout.rows as i32);
            p.i(g, "u_n", self.n as i32);
            p.f(g, "u_every", self.every as f32);
            p.f(g, "u_total", self.frontier() as f32);
            p.f(g, "u_xmax", xmax);
            p.f(g, "u_score", if ser.score_mode { 1.0 } else { 0.0 });
            p.f(g, "u_range", self.log_range);
            p.f(g, "u_cursor_snap", cs);
        };
        let segs = (cs.ceil() as i32).min(last);
        if segs > 0 {
            // Every sentence, summed.
            let per_px = self.n as f32 / h as f32;
            g.blend_func(GL::ONE, GL::ONE);
            common(&ser.lines);
            ser.lines.i(g, "u_last", last);
            match &ser.acc {
                Some((fb, tex)) => {
                    g.bind_framebuffer(GL::FRAMEBUFFER, Some(fb));
                    g.clear_color(0.0, 0.0, 0.0, 0.0);
                    g.clear(GL::COLOR_BUFFER_BIT);
                    ser.lines.f(g, "u_alpha", 1.0);
                    g.draw_arrays_instanced(GL::LINES, 0, 2, segs * self.n as i32);
                    g.bind_framebuffer(GL::FRAMEBUFFER, None);
                    g.disable(GL::BLEND);
                    g.use_program(Some(&ser.tone.p));
                    g.active_texture(GL::TEXTURE1);
                    g.bind_texture(GL::TEXTURE_2D, Some(tex));
                    ser.tone.i(g, "u_acc", 1);
                    ser.tone.f(g, "u_k", (per_px * 0.7).max(0.6));
                    g.draw_arrays(GL::TRIANGLE_STRIP, 0, 4);
                    g.active_texture(GL::TEXTURE0);
                    g.enable(GL::BLEND);
                }
                // No float render targets: blend straight to the canvas.
                None => {
                    ser.lines.f(g, "u_alpha", (0.22 / per_px).clamp(0.012, 0.35));
                    g.draw_arrays_instanced(GL::LINES, 0, 2, segs * self.n as i32);
                }
            }

            g.blend_func(GL::SRC_ALPHA, GL::ONE_MINUS_SRC_ALPHA);
            common(&ser.thick);
            ser.thick.v2(g, "u_px", w as f32, h as f32);
            let thick = |item: u32, color: [f32; 4], width: f32| {
                ser.thick.i(g, "u_item", item as i32);
                ser.thick.v4(g, "u_color", color);
                ser.thick.f(g, "u_width", width);
                g.draw_arrays_instanced(GL::TRIANGLE_STRIP, 0, 4, segs);
            };
            for &item in &self.pinned {
                thick(item, [1.0, 0.72, 0.2, 1.0], 2.0);
            }
            if self.highlight >= 0 {
                thick(self.highlight as u32, [1.0, 1.0, 1.0, 1.0], 2.4);
            }
        }
        // Replay cursor.
        g.blend_func(GL::SRC_ALPHA, GL::ONE_MINUS_SRC_ALPHA);
        g.use_program(Some(&ser.rect.p));
        let x = (cursor as f32 / xmax) * 2.0 - 1.0;
        let half = 1.0 / w as f32;
        ser.rect.v4(g, "u_color", [1.0, 1.0, 1.0, 0.35]);
        ser.rect.v4(g, "u_rect", [x - half, -1.0, x + half, 1.0]);
        g.draw_arrays(GL::TRIANGLE_STRIP, 0, 4);
    }
}
