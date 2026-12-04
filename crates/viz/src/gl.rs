//! Thin WebGL2 helpers.

use wasm_bindgen::{JsCast, JsValue};
use web_sys::{HtmlCanvasElement, WebGl2RenderingContext as GL, WebGlProgram, WebGlShader, WebGlUniformLocation};

pub fn context(canvas: &HtmlCanvasElement) -> Result<GL, JsValue> {
    let opts = js_sys::Object::new();
    js_sys::Reflect::set(&opts, &"antialias".into(), &JsValue::TRUE)?;
    js_sys::Reflect::set(&opts, &"alpha".into(), &JsValue::FALSE)?;
    canvas
        .get_context_with_context_options("webgl2", &opts)?
        .ok_or_else(|| JsValue::from_str("WebGL2 is not available"))?
        .dyn_into::<GL>()
        .map_err(|_| JsValue::from_str("webgl2 context has the wrong type"))
}

fn shader(gl: &GL, kind: u32, src: &str) -> Result<WebGlShader, JsValue> {
    let s = gl.create_shader(kind).ok_or("create_shader failed")?;
    gl.shader_source(&s, src);
    gl.compile_shader(&s);
    if gl.get_shader_parameter(&s, GL::COMPILE_STATUS).as_bool().unwrap_or(false) {
        Ok(s)
    } else {
        Err(JsValue::from_str(&format!("shader: {}", gl.get_shader_info_log(&s).unwrap_or_default())))
    }
}

pub struct Program {
    pub p: WebGlProgram,
}

impl Program {
    pub fn new(gl: &GL, vs: &str, fs: &str) -> Result<Self, JsValue> {
        let v = shader(gl, GL::VERTEX_SHADER, vs)?;
        let f = shader(gl, GL::FRAGMENT_SHADER, fs)?;
        let p = gl.create_program().ok_or("create_program failed")?;
        gl.attach_shader(&p, &v);
        gl.attach_shader(&p, &f);
        gl.link_program(&p);
        if gl.get_program_parameter(&p, GL::LINK_STATUS).as_bool().unwrap_or(false) {
            Ok(Program { p })
        } else {
            Err(JsValue::from_str(&format!("link: {}", gl.get_program_info_log(&p).unwrap_or_default())))
        }
    }

    pub fn loc(&self, gl: &GL, name: &str) -> Option<WebGlUniformLocation> {
        gl.get_uniform_location(&self.p, name)
    }

    pub fn f(&self, gl: &GL, name: &str, x: f32) {
        gl.uniform1f(self.loc(gl, name).as_ref(), x);
    }

    pub fn i(&self, gl: &GL, name: &str, x: i32) {
        gl.uniform1i(self.loc(gl, name).as_ref(), x);
    }

    pub fn v2(&self, gl: &GL, name: &str, x: f32, y: f32) {
        gl.uniform2f(self.loc(gl, name).as_ref(), x, y);
    }

    pub fn v4(&self, gl: &GL, name: &str, v: [f32; 4]) {
        gl.uniform4f(self.loc(gl, name).as_ref(), v[0], v[1], v[2], v[3]);
    }
}

/// Solid rectangle in clip space; used for cursors and crosshairs.
pub const RECT_VS: &str = r#"#version 300 es
uniform vec4 u_rect; // x0, y0, x1, y1 in clip space
void main() {
  vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
  gl_Position = vec4(mix(u_rect.xy, u_rect.zw, c), 0.0, 1.0);
}"#;

pub const RECT_FS: &str = r#"#version 300 es
precision mediump float;
uniform vec4 u_color;
out vec4 o;
void main() { o = u_color; }"#;
