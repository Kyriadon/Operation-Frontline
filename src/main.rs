use macroquad::prelude::*;
use macroquad::miniquad::{Bindings, BufferLayout, BufferSource, BufferType, BufferUsage, Comparison, PassAction,
    Pipeline, PipelineParams, BlendState, BlendFactor, BlendValue, Equation, ShaderMeta, TextureId, UniformBlockLayout, UniformDesc, UniformType, UniformsSource,
    VertexAttribute, VertexFormat};
use macroquad::audio::{load_sound, play_sound, PlaySoundParams, Sound};
use std::collections::HashMap;

const VERTEX: &str = "#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
attribute vec4 normal;
uniform mat4 Model;
uniform mat4 Projection;
varying vec2 uv;
varying vec4 tint;
varying vec3 world;
varying vec3 nrm;
void main() {
    world = (Model * vec4(position, 1.0)).xyz;
    nrm = normal.xyz;
    uv = texcoord;
    tint = color0 / 255.0;
    gl_Position = Projection * vec4(world, 1.0);
}";

const MAP_N: usize = 512;
const MAP_SPAN: f32 = 56.0;

// baked once per map. red: how high the sun stays blocked above this ground point (of 8 m),
// green: contact shading on the ground
fn bake_shadows(boxes: &[(Vec3, Vec3)]) -> Texture2D {
    let sun = vec3(0.45, 0.8, 0.35).normalize();
    let mut pixels = vec![255u8; MAP_N * MAP_N * 4];
    for j in 0..MAP_N {
        for i in 0..MAP_N {
            let at = |k: usize| (k as f32 + 0.5) / MAP_N as f32 * MAP_SPAN - MAP_SPAN / 2.0;
            let q = vec3(at(i), 0.0, at(j));
            let mut top = 0.0f32;
            let mut ao = 1.0f32;
            for (c, size) in boxes {
                let h = *size * 0.5;
                let a = (*c - h - q) / sun;
                let b = (*c + h - q) / sun;
                let t0 = a.min(b).max_element();
                let t1 = a.max(b).min_element();
                if t1 > t0.max(0.0) { top = top.max(t1 * sun.y); }
                let d = ((q - *c).abs() - h).max(Vec3::ZERO).length();
                if d >= 0.01 {
                    let k = (d / 1.2).clamp(0.0, 1.0);
                    ao *= 0.55 + 0.45 * k * k * (3.0 - 2.0 * k);
                }
            }
            let n = (j * MAP_N + i) * 4;
            pixels[n] = (top / 8.0 * 255.0).min(255.0) as u8;
            pixels[n + 1] = (ao * 255.0) as u8;
        }
    }
    let map = Texture2D::from_rgba8(MAP_N as u16, MAP_N as u16, &pixels);
    map.set_filter(FilterMode::Linear);
    map
}

// sun + sky light, baked shadows and contact shading, muzzle light, fog
fn light_fragment(gloss: f32) -> String {
    format!("#version 100
precision highp float;
varying vec2 uv;
varying vec4 tint;
varying vec3 world;
varying vec3 nrm;
uniform sampler2D Texture;
uniform vec3 Eye;
uniform vec4 Flash;
uniform float Mask;
uniform float Heat;
uniform vec4 Fog;
uniform vec4 Torch;
uniform sampler2D ShadowMap;
float shade(vec2 q, float y) {{
    return smoothstep(0.04, 0.2, texture2D(ShadowMap, q / 56.0 + 0.5).r * 8.0 - y);
}}
float hash(vec3 p) {{
    return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
}}
float noise(vec3 p) {{
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = mix(mix(hash(i), hash(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(hash(i + vec3(0.0, 1.0, 0.0)), hash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y);
    float b = mix(mix(hash(i + vec3(0.0, 0.0, 1.0)), hash(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(hash(i + vec3(0.0, 1.0, 1.0)), hash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y);
    return mix(a, b, f.z);
}}
void main() {{
    vec3 n = normalize(nrm);
    vec3 view = normalize(Eye - world);
    if (dot(n, view) < 0.0) n = -n;
    if (Heat >= 0.0) {{
        float lum = dot(texture2D(Texture, uv).rgb * tint.rgb, vec3(0.3, 0.6, 0.1));
        float t = clamp(Heat + lum * 0.16 + max(dot(n, view), 0.0) * 0.12, 0.0, 1.0);
        vec3 c = mix(vec3(0.02, 0.01, 0.12), vec3(0.45, 0.05, 0.55), smoothstep(0.0, 0.35, t));
        c = mix(c, vec3(0.95, 0.3, 0.08), smoothstep(0.35, 0.65, t));
        c = mix(c, vec3(1.0, 0.85, 0.15), smoothstep(0.65, 0.85, t));
        c = mix(c, vec3(1.0, 1.0, 0.9), smoothstep(0.85, 1.0, t));
        gl_FragColor = vec4(c, Mask);
        return;
    }}
    if (Torch.w > 0.5) {{
        vec3 surface = pow(texture2D(Texture, uv).rgb * tint.rgb, vec3(2.2));
        vec3 ray = world - Eye;
        float far = max(length(ray), 0.001);
        float facing = max(dot(n, view), 0.0);
        float aim = dot(ray / far, Torch.xyz);
        float beam = smoothstep(0.88, 0.95, aim) + 0.18 * smoothstep(0.70, 0.92, aim);
        float on = step(1.5, Torch.w);
        vec3 dark = surface * 0.012;
        dark += surface * vec3(2.6, 2.45, 2.2) * beam * on * (0.25 + 0.75 * facing) / (1.0 + far * far * 0.025);
        dark += surface * 0.12 * (1.0 - smoothstep(0.4, 1.2, far));
        dark += surface * vec3(0.09, 0.12, 0.2) * smoothstep(12.5, 13.0, world.z);
        vec3 gap = Flash.xyz - world;
        dark += surface * vec3(5.0, 3.0, 1.2) * Flash.w * max(dot(n, normalize(gap)), 0.0) / (1.0 + dot(gap, gap) * 0.25);
        dark = clamp((dark * (2.51 * dark + 0.03)) / (dark * (2.43 * dark + 0.59) + 0.14), 0.0, 1.0);
        gl_FragColor = vec4(pow(dark, vec3(1.0 / 2.2)), Mask);
        return;
    }}
    vec3 sun = normalize(vec3(0.45, 0.8, 0.35));
    vec3 o = world + n * 0.12;
    vec2 q = o.xz - sun.xz * (o.y / sun.y);
    float lit = 1.0 - 0.25 * (shade(q + vec2(0.09, 0.03), o.y) + shade(q - vec2(0.09, 0.03), o.y)
        + shade(q + vec2(-0.03, 0.09), o.y) + shade(q - vec2(-0.03, 0.09), o.y));
    float ao = mix(texture2D(ShadowMap, world.xz / 56.0 + 0.5).g, 1.0, smoothstep(0.0, 1.2, world.y));
    if (abs(n.y) < 0.5) ao *= mix(0.55, 1.0, smoothstep(0.0, 1.4, world.y));
    vec3 base = pow(texture2D(Texture, uv).rgb * tint.rgb, vec3(2.2));
    vec3 sky = mix(vec3(0.24, 0.19, 0.16), vec3(0.36, 0.46, 0.66), n.y * 0.5 + 0.5);
    float diff = max(dot(n, sun), 0.0) * lit;
    vec3 sunlight = vec3(2.3, 1.9, 1.45);
    vec3 color = base * (sky * ao + sunlight * diff);
    float spec = pow(max(dot(n, normalize(sun + view)), 0.0), 40.0) * lit;
    color += sunlight * spec * {gloss:.2};
    float rim = pow(1.0 - max(dot(n, view), 0.0), 3.0);
    color += vec3(0.05, 0.08, 0.14) * rim * ao;
    vec3 to = Flash.xyz - world;
    float dist = length(to);
    float glow = max(dot(n, to / max(dist, 0.001)), 0.0) / (1.0 + dist * dist * 0.25);
    color += base * vec3(5.0, 3.0, 1.2) * glow * Flash.w;
    float fog = 1.0 - exp(-length(Eye - world) * Fog.w);
    color = mix(color, Fog.rgb, fog);
    color *= 0.85;
    color = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
    gl_FragColor = vec4(pow(color, vec3(1.0 / 2.2)), Mask);
}}")
}

fn light_material(map: &Texture2D, gloss: f32) -> Material {
    let fragment = light_fragment(gloss);
    let material = load_material(
        ShaderSource::Glsl { vertex: VERTEX, fragment: &fragment },
        MaterialParams {
            uniforms: vec![
                UniformDesc::new("Eye", UniformType::Float3),
                UniformDesc::new("Flash", UniformType::Float4),
                UniformDesc::new("Mask", UniformType::Float1),
                UniformDesc::new("Heat", UniformType::Float1),
                UniformDesc::new("Fog", UniformType::Float4),
                UniformDesc::new("Torch", UniformType::Float4),
            ],
            pipeline_params: PipelineParams {
                depth_write: true,
                depth_test: Comparison::LessOrEqual,
                ..Default::default()
            },
            textures: vec!["ShadowMap".to_string()],
            ..Default::default()
        },
    ).expect("lighting shader failed");
    material.set_texture("ShadowMap", map.clone());
    material
}

const BLUR_VERTEX: &str = "#version 100
attribute vec3 position;
varying vec2 uv;
void main() {
    uv = position.xy * 0.5 + 0.5;
    gl_Position = vec4(position.xy, 0.0, 1.0);
}";

// pixels with alpha 0 are your weapon: it is never smeared
const BLUR_FRAGMENT: &str = "#version 100
precision mediump float;
varying vec2 uv;
uniform sampler2D Texture;
uniform vec3 Blur;
void main() {
    vec4 here = texture2D(Texture, uv);
    if (here.a < 0.5) {
        gl_FragColor = vec4(here.rgb, 1.0);
        return;
    }
    vec2 dir = Blur.xy + (uv - 0.5) * Blur.z;
    vec3 sum = here.rgb;
    float total = 1.0;
    for (int i = 0; i < 8; i++) {
        vec4 s = texture2D(Texture, uv + dir * (float(i) / 7.0 - 0.5));
        float w = step(0.5, s.a);
        sum += s.rgb * w;
        total += w;
    }
    gl_FragColor = vec4(sum / total, 1.0);
}";

fn blur_material() -> Material {
    load_material(
        ShaderSource::Glsl { vertex: BLUR_VERTEX, fragment: BLUR_FRAGMENT },
        MaterialParams {
            uniforms: vec![UniformDesc::new("Blur", UniformType::Float3)],
            ..Default::default()
        },
    ).expect("blur shader failed")
}

// thermal camera: smooth picture that smears, ripples and ghosts hard when you move
const THERMAL_FRAGMENT: &str = "#version 100
precision highp float;
varying vec2 uv;
uniform sampler2D Texture;
uniform vec3 Blur;
uniform vec4 Info; // motion 0..1, time, screen width, screen height
void main() {
    float m = Info.x;
    vec2 p = uv + m * vec2(sin(uv.y * 38.0 + Info.y * 11.0) * 0.009 + sin(uv.y * 9.0 - Info.y * 5.0) * 0.006,
        cos(uv.x * 27.0 + Info.y * 8.0) * 0.007);
    p += (uv - 0.5) * dot(uv - 0.5, uv - 0.5) * m * 0.07;
    vec2 dir = Blur.xy + (uv - 0.5) * (Blur.z + m * 0.07);
    vec2 soft = (1.2 + m * 5.0) / Info.zw;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 8; i++) {
        float side = mod(float(i), 2.0) * 2.0 - 1.0;
        vec2 q = p + dir * (float(i) / 7.0 - 0.5);
        sum += texture2D(Texture, q + soft * vec2(side, 0.5)).rgb + texture2D(Texture, q - soft * vec2(0.5, side)).rgb;
    }
    vec3 c = sum / 16.0;
    vec2 ghost = dir * 0.8 + vec2(m * 0.014, 0.0);
    c = mix(c, max(c, texture2D(Texture, p + ghost).rgb), m * 0.6);
    c.r = mix(c.r, texture2D(Texture, p + vec2(m * 0.012, 0.0)).r, m * 0.7);
    c.b = mix(c.b, texture2D(Texture, p - vec2(m * 0.012, 0.0)).b, m * 0.7);
    c *= 1.05 - 0.4 * dot(uv - 0.5, uv - 0.5);
    gl_FragColor = vec4(c, 1.0);
}";

fn thermal_material() -> Material {
    load_material(
        ShaderSource::Glsl { vertex: BLUR_VERTEX, fragment: THERMAL_FRAGMENT },
        MaterialParams {
            uniforms: vec![UniformDesc::new("Blur", UniformType::Float3), UniformDesc::new("Info", UniformType::Float4)],
            ..Default::default()
        },
    ).expect("thermal shader failed")
}

// barrel smoke: one thin, soft ribbon that curls up after long bursts
#[derive(Default)]
struct Smoke {
    points: Vec<(Vec3, f32, f32)>, // position, age, curl phase
    heat: f32, idle: f32, left: f32, tick: f32, clock: f32, held: usize, eye: Vec3,
}

const SMOKE_LIFE: f32 = 1.3;
const SMOKE_TIME: f32 = 4.0;

impl Smoke {
    fn update(&mut self, g: &Game, dt: f32) {
        let eye_now = eye(g);
        if self.held != g.held { *self = Smoke { held: g.held, eye: eye_now, ..Default::default() }; }
        // mostly travel with you, so walking does not stretch the thread
        let walked = (eye_now - self.eye) * 0.92;
        self.eye = eye_now;
        self.clock += dt;
        // the kick is exactly 1 only on the frame a shot goes off
        if g.held < 2 && g.kick == 1.0 {
            self.heat = (self.heat + 1.0).min(smoke_shots(g.held));
            self.idle = 0.0;
            self.left = 0.0;
            self.points.clear();
        } else {
            self.idle += dt;
        }
        // stopping after a long burst lets the barrel smoke
        let delay = g.guns[g.held.min(1)].delay;
        if g.held < 2 && self.heat >= smoke_shots(g.held) && self.idle > delay + 0.15 {
            self.left = SMOKE_TIME;
            self.heat = 0.0;
        }
        // cooling starts only once you pause longer than the gun's own fire delay
        if g.held < 2 && self.idle > delay + 0.6 { self.heat = (self.heat - dt * smoke_shots(g.held) * 0.5).max(0.0); }
        for p in &mut self.points {
            p.0 += walked + vec3(0.0, dt * (0.11 + 0.07 * p.1), 0.0);
            p.1 += dt;
        }
        self.points.retain(|p| p.1 < SMOKE_LIFE);
        self.left = (self.left - dt).max(0.0);
        self.tick += dt;
        if self.left > 0.0 && self.tick >= 1.0 / 30.0 {
            self.tick = 0.0;
            self.points.push((muzzle(g), 0.0, self.clock * 3.0));
        }
    }

    // call while the 3D camera is active
    fn draw(&self, g: &Game) {
        if self.left <= 0.0 && self.points.is_empty() { return; }
        // newest first, joined to the muzzle so the thread never floats free
        let mut line: Vec<(Vec3, f32, f32)> = Vec::new();
        if self.left > 0.0 { line.push((muzzle(g), 0.0, self.clock * 3.0)); }
        line.extend(self.points.iter().rev().cloned());
        if line.len() < 2 { return; }
        let right = right_of(g);
        let curled: Vec<Vec3> = line.iter().map(|&(at, age, phase)| {
            // straight at the barrel, a slow S-curl higher up
            let wave = (age * 5.5 - phase).sin() + 0.4 * (age * 11.0 - phase * 1.7).sin();
            at + right * wave * age * age * 0.012
        }).collect();
        let strength = ((self.left + SMOKE_LIFE) / 2.5).min(1.0);
        let mut vertices = Vec::with_capacity(line.len() * 3);
        let mut indices: Vec<u16> = Vec::new();
        for (i, &(_, age, _)) in line.iter().enumerate() {
            let at = curled[i];
            let along = curled[(i + 1).min(line.len() - 1)] - curled[i.saturating_sub(1)];
            let side = along.cross(at - self.eye).normalize_or_zero() * (0.0011 + age * 0.0045);
            // long gaps come from quick turns: let the thread break there
            let gap = (curled[i] - curled[i.saturating_sub(1)]).length();
            let life = (1.0 - age / SMOKE_LIFE).max(0.0);
            let alpha = 0.34 * strength * life * (age * 14.0).min(1.0).max(0.35) * (1.0 - gap / 0.06).clamp(0.0, 1.0);
            for (offset, a) in [(-side, 0.0), (Vec3::ZERO, alpha), (side, 0.0)] {
                vertices.push(Vertex::new2(at + offset, vec2(0.0, 0.0), Color::new(0.86, 0.87, 0.9, a)));
            }
            if i + 1 < line.len() {
                let n = (i * 3) as u16;
                for k in [n, n + 1] {
                    indices.extend([k, k + 1, k + 4, k, k + 4, k + 3]);
                }
            }
        }
        draw_mesh(&Mesh { vertices, indices, texture: None });
    }
}

// the end of the barrel, where the flash and smoke come from
fn muzzle(g: &Game) -> Vec3 {
    let (at, fwd, up, _, size) = gun_pose(g);
    // (forward, up) of each barrel in the model's own units
    let (front, rise) = [(0.52, 0.103), (0.43, 0.15), (0.61, 0.14), (0.53, 0.20), (0.54, 0.265), (0.58, 0.25)][weapon_id(g.held.min(1))];
    at + fwd * size * front + up * size * rise
}

// chance of any single shot jamming the gun, once it has fired enough clean shots
const JAM_CHANCE: f32 = 0.003;
// shots each gun always fires cleanly at the start of a match and after a jam
const CLEAN_SHOTS: u32 = 150;

// the flame at the barrel and the burning powder it throws out
#[derive(Default)]
struct Sparks { list: Vec<(Vec3, Vec3, f32, f32)>, eye: Vec3, seed: f32, glow: Option<Texture2D>, add: Option<Material> } // position, velocity, age, life

impl Sparks {
    fn update(&mut self, g: &Game, dt: f32) {
        let eye_now = eye(g);
        let walked = eye_now - self.eye;
        self.eye = eye_now;
        for p in &mut self.list {
            p.1 *= (1.0 - 6.0 * dt).max(0.0);
            p.1.y -= 1.4 * dt;
            p.0 += p.1 * dt + walked;
            p.2 += dt;
        }
        self.list.retain(|p| p.2 < p.3);
        if g.held < 2 && g.kick == 1.0 {
            self.seed = rand::gen_range(0.0, 6.28);
            // the big calibres throw more
            let count = [7, 6, 10, 16, 6, 12][weapon_id(g.held)];
            let (ahead, right, up) = (forward(g), right_of(g), cam_up(g));
            for _ in 0..count {
                let side = right * rand::gen_range(-0.45, 0.45) + up * rand::gen_range(-0.3, 0.45);
                let vel = (ahead + side).normalize() * rand::gen_range(0.5, 2.2);
                self.list.push((muzzle(g), vel, 0.0, rand::gen_range(0.06, 0.24)));
            }
        }
    }

    // call while the 3D camera is active
    fn draw(&self, g: &Game) {
        let eye_now = eye(g);
        // a tapered sliver from a to b that faces the camera
        let sliver = |a: Vec3, b: Vec3, width: f32, start: Color, end: Color| {
            let side = (b - a).cross(a - eye_now).normalize_or_zero() * width;
            let v = |p: Vec3, c: Color| Vertex::new2(p, vec2(0.0, 0.0), c);
            let middle = a.lerp(b, 0.3);
            draw_mesh(&Mesh {
                vertices: vec![v(a, start), v(middle + side, start), v(b, end), v(middle - side, start)],
                indices: vec![0, 1, 2, 0, 2, 3],
                texture: None,
            });
        };
        for &(at, vel, age, life) in &self.list {
            let left = 1.0 - age / life;
            // white hot, cooling to orange
            let color = Color::new(1.0, 0.45 + 0.5 * left, 0.1 + 0.6 * left * left, left.sqrt());
            sliver(at, at - vel * 0.014, 0.0007, color, Color::new(1.0, 0.35, 0.05, 0.0));
        }
        // no flame over the sights while aiming
        if g.kick <= 0.5 || g.a.ads > 0.5 { return; }
        // light is added to the scene, so overlapping layers burn toward white
        if let Some(m) = &self.add { gl_use_material(m); }
        let power = ((g.kick - 0.5) / 0.5).clamp(0.0, 1.0).sqrt();
        let at = muzzle(g);
        let (_, ahead, up, right, _) = gun_pose(g);
        let big: f32 = if weapon_id(g.held) == 3 || weapon_id(g.held) == 5 { 1.5 } else { 1.0 };
        // soft-edged ribbons like the barrel smoke: a long tongue and two side licks
        for (n, (side_lean, rise, long, wide)) in [(0.0, 0.0, 0.085, 0.011), (0.55, 0.3, 0.045, 0.007),
            (-0.55, 0.2, 0.04, 0.007)].into_iter().enumerate() {
            let dir = (ahead + right * side_lean + up * rise).normalize();
            let mut vertices = Vec::with_capacity(33);
            let mut indices: Vec<u16> = Vec::new();
            for i in 0..11u16 {
                let t = i as f32 / 10.0;
                let wave = (t * 7.0 + self.seed * (n as f32 + 2.0)).sin() * t * 0.006;
                let centre = at + (dir * t * long + right * wave + up * wave * 0.5) * big;
                let side = dir.cross(centre - eye_now).normalize_or_zero()
                    * wide * big * (0.35 + (t * std::f32::consts::PI).sin()) * (1.0 - t * 0.6);
                let alpha = (1.0 - t) * power;
                let core = Color::new(1.0, 0.95 - t * 0.55, 0.75 - t * 0.7, alpha);
                for (offset, fade) in [(-side, 0.0), (Vec3::ZERO, 1.0), (side, 0.0)] {
                    vertices.push(Vertex::new2(centre + offset, vec2(0.5, 0.5),
                        Color::new(core.r, core.g, core.b, core.a * fade)));
                }
                if i < 10 {
                    let v = i * 3;
                    for k in [v, v + 1] { indices.extend([k, k + 1, k + 4, k, k + 4, k + 3]); }
                }
            }
            // the ribbons sample the bright middle of the glow texture
            draw_mesh(&Mesh { vertices, indices, texture: self.glow.clone() });
        }
        let puff = |size: f32, color: Color| {
            let x = (right * self.seed.cos() + up * self.seed.sin()) * size * big;
            let y = (up * self.seed.cos() - right * self.seed.sin()) * size * big;
            let v = |p: Vec3, u: f32, w: f32| Vertex::new2(p, vec2(u, w), color);
            draw_mesh(&Mesh {
                vertices: vec![v(at - x - y, 0.0, 0.0), v(at + x - y, 1.0, 0.0),
                    v(at + x + y, 1.0, 1.0), v(at - x + y, 0.0, 1.0)],
                indices: vec![0, 1, 2, 0, 2, 3],
                texture: self.glow.clone(),
            });
        };
        puff(0.032, Color::new(1.0, 0.5, 0.15, 0.45 * power));
        puff(0.011, Color::new(1.0, 0.93, 0.75, power));
        gl_use_default_material();
    }
}

// colours add on top of what is behind them, and never write depth
fn flame_material() -> Material {
    load_material(
        ShaderSource::Glsl { vertex: FLAME_VERTEX, fragment: FLAME_FRAGMENT },
        MaterialParams {
            pipeline_params: PipelineParams {
                color_blend: Some(BlendState::new(Equation::Add,
                    BlendFactor::Value(BlendValue::SourceAlpha), BlendFactor::One)),
                depth_test: Comparison::Always,
                depth_write: false,
                ..Default::default()
            },
            ..Default::default()
        },
    ).expect("flame shader failed")
}

const FLAME_VERTEX: &str = "#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
varying lowp vec2 uv;
varying lowp vec4 color;
uniform mat4 Model;
uniform mat4 Projection;
void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    color = color0 / 255.0;
    uv = texcoord;
}";

const FLAME_FRAGMENT: &str = "#version 100
precision mediump float;
varying lowp vec2 uv;
varying lowp vec4 color;
uniform sampler2D Texture;
void main() {
    gl_FragColor = color * texture2D(Texture, uv);
}";

// a soft, slightly uneven round glow
fn glow_texture() -> Texture2D {
    let mut px: Vec<u8> = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64 {
        for x in 0..64 {
            let d = vec2(x as f32 / 31.5 - 1.0, y as f32 / 31.5 - 1.0);
            let wisp = 0.82 + 0.18 * (x as f32 * 0.31 + (y as f32 * 0.17).sin() * 3.0).sin() * (y as f32 * 0.27).cos();
            let a = (1.0 - d.length()).clamp(0.0, 1.0).powf(1.6) * wisp;
            px.extend([255, 255, 255, (a * 255.0) as u8]);
        }
    }
    let t = Texture2D::from_rgba8(64, 64, &px);
    t.set_filter(FilterMode::Linear);
    t
}

fn screen_target() -> RenderTarget {
    let target = render_target_ex(screen_width().max(1.0) as u32, screen_height().max(1.0) as u32,
        RenderTargetParams { sample_count: 1, depth: true });
    target.texture.set_filter(FilterMode::Linear);
    target
}

fn draw_blurred(material: &Material, target: &RenderTarget, blur: Vec3) {
    let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let quad = Mesh {
        vertices: corners.iter().map(|&(x, y)| {
            Vertex::new2(vec3(x, y, 0.0), vec2(0.0, 0.0), WHITE)
        }).collect(),
        indices: vec![0, 1, 2, 0, 2, 3],
        texture: Some(target.texture.clone()),
    };
    material.set_uniform("Blur", blur);
    gl_use_material(material);
    draw_mesh(&quad);
    gl_use_default_material();
}

// four layers of splatter, painted once at startup; more appear as health drops
fn blood_layer(level: usize) -> Texture2D {
    const W: usize = 480;
    const H: usize = 270;
    let mut alpha = vec![0.0f32; W * H];
    let mut blob = |cx: f32, cy: f32, r: f32, strength: f32| {
        let (a, b) = (rand::gen_range(0.0f32, 6.28), rand::gen_range(0.0f32, 6.28));
        let reach = r * 1.6;
        for y in (cy - reach).max(0.0) as usize..(cy + reach).clamp(0.0, H as f32) as usize {
            for x in (cx - reach).max(0.0) as usize..(cx + reach).clamp(0.0, W as f32) as usize {
                let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                let angle = dy.atan2(dx);
                let edge = r * (1.0 + 0.22 * (angle * 5.0 + a).sin() + 0.16 * (angle * 11.0 + b).sin());
                let cover = ((edge - (dx * dx + dy * dy).sqrt()) * 0.6).clamp(0.0, 1.0) * strength;
                let i = y * W + x;
                alpha[i] = alpha[i].max(cover);
            }
        }
    };
    for _ in 0..7 + level * 3 {
        // hug the edges so the middle of the screen stays readable
        let along = rand::gen_range(0.0f32, 1.0);
        let inset = rand::gen_range(0.0f32, 0.04 + level as f32 * 0.035);
        let (x, y) = match rand::gen_range(0, 4) {
            0 => (along, inset),
            1 => (along, 1.0 - inset),
            2 => (inset, along),
            _ => (1.0 - inset, along),
        };
        let (x, y) = (x * W as f32, y * H as f32);
        let r = rand::gen_range(7.0f32, 16.0 + level as f32 * 5.0);
        blob(x, y, r, 0.85);
        for _ in 0..9 {
            let angle = rand::gen_range(0.0f32, 6.28);
            let far = r * rand::gen_range(1.3f32, 3.0);
            blob(x + angle.cos() * far, y + angle.sin() * far, rand::gen_range(1.0, 3.5), 0.8);
        }
        // a drip running down
        if rand::gen_range(0, 3) == 0 {
            let length = rand::gen_range(15, 55);
            for step in 0..length {
                blob(x, y + step as f32, 2.6 - step as f32 / length as f32, 0.75);
            }
            blob(x, y + length as f32, 3.0, 0.8);
        }
    }
    let mut px = Vec::with_capacity(W * H * 4);
    for y in 0..H {
        for x in 0..W {
            let dx = x as f32 / W as f32 * 2.0 - 1.0;
            let dy = y as f32 / H as f32 * 2.0 - 1.0;
            let rim = ((dx * dx + dy * dy - 0.7) * 0.22).clamp(0.0, 0.3);
            let a = alpha[y * W + x];
            let shade = rand::gen_range(0.85f32, 1.1);
            px.extend_from_slice(&[(112.0 * shade) as u8, (12.0 * shade) as u8, (10.0 * shade) as u8,
                (a.max(rim) * 255.0) as u8]);
        }
    }
    let t = Texture2D::from_rgba8(W as u16, H as u16, &px);
    t.set_filter(FilterMode::Linear);
    t
}

fn draw_blood(layers: &[Texture2D], amount: f32) {
    for (i, layer) in layers.iter().enumerate() {
        let strength = (amount * layers.len() as f32 - i as f32).clamp(0.0, 1.0);
        if strength > 0.0 {
            draw_texture_ex(layer, 0.0, 0.0, Color::new(1.0, 1.0, 1.0, strength), DrawTextureParams {
                dest_size: Some(vec2(screen_width(), screen_height())),
                ..Default::default()
            });
        }
    }
}

// a box with normals, so the shader can light each face
fn cube(c: Vec3, size: Vec3, color: Color, tex: Option<&Texture2D>) -> Mesh {
    let h = size / 2.0;
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for n in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
        let a = if n.y.abs() > 0.5 { Vec3::X } else { Vec3::Y };
        let b = n.cross(a);
        let start = vertices.len() as u16;
        for (i, j) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let pos = c + (n + a * i + b * j) * h;
            let mut v = Vertex::new2(pos, vec2((j + 1.0) / 2.0, (1.0 - i) / 2.0), color);
            v.normal = vec4(n.x, n.y, n.z, 0.0);
            vertices.push(v);
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|k| start + k));
    }
    Mesh { vertices, indices, texture: tex.cloned() }
}

fn level(boxes: &[(Vec3, Vec3)], tex: &[Texture2D; 3], reach: i32) -> Vec<Mesh> {
    let mut out = Vec::new();
    for x in -reach..reach {
        for z in -reach..reach {
            let c = vec3(x as f32 * 4.0 + 2.0, -0.05, z as f32 * 4.0 + 2.0);
            out.push(cube(c, vec3(4.0, 0.1, 4.0), WHITE, Some(&tex[0])));
        }
    }
    for i in -reach..reach {
        let a = i as f32 * 4.0 + 2.0;
        for side in [-reach as f32 * 4.0, reach as f32 * 4.0] {
            out.push(cube(vec3(a, 2.0, side), vec3(4.0, 4.0, 0.2), WHITE, Some(&tex[1])));
            out.push(cube(vec3(side, 2.0, a), vec3(0.2, 4.0, 4.0), WHITE, Some(&tex[1])));
        }
    }
    for (c, size) in boxes {
        let tint = if size.y < 1.2 { PEACH } else if size.y > 2.8 { SAGE } else { WHITE };
        out.push(cube(*c, *size, tint, Some(&tex[2])));
    }
    // rubble: half gathered at the foot of obstacles, half loose
    for i in 0..36 {
        let (x, z) = if i % 2 == 0 {
            let (c, size) = boxes[rand::gen_range(0, boxes.len())];
            let side = if rand::gen_range(0, 2) == 0 { -1.0 } else { 1.0 };
            if rand::gen_range(0, 2) == 0 {
                (c.x + side * (size.x / 2.0 + rand::gen_range(0.05, 0.35)), c.z + rand::gen_range(-0.5, 0.5) * size.z)
            } else {
                (c.x + rand::gen_range(-0.5, 0.5) * size.x, c.z + side * (size.z / 2.0 + rand::gen_range(0.05, 0.35)))
            }
        } else {
            (rand::gen_range(-19.0, 19.0), rand::gen_range(-19.0, 19.0))
        };
        let size = vec3(rand::gen_range(0.04, 0.16), rand::gen_range(0.02, 0.07), rand::gen_range(0.04, 0.14));
        let tint = [COCOA, DARK, RUST][i % 3];
        out.push(cube(vec3(x, size.y / 2.0, z), size, tint, None));
    }
    out
}

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0)
}
// pastel rust palette
const RUST: Color = rgb(198, 122, 94);
const PEACH: Color = rgb(236, 180, 150);
const CREAM: Color = rgb(246, 232, 215);
const SAGE: Color = rgb(164, 176, 142);
const COCOA: Color = rgb(74, 52, 48);
const DARK: Color = rgb(48, 44, 46);
const HALF: f32 = 20.0;
// half-width of the arena being played; the night raid is bigger
static ARENA: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(20);
fn half() -> f32 { ARENA.load(std::sync::atomic::Ordering::Relaxed) as f32 }
const DECK: f32 = 3.35;
fn stairs(p: Vec3) -> bool { half() > 25.0 && (15.4..18.0).contains(&p.x) && (-6.0..10.0).contains(&p.z) }
// height of the floor under the player
fn storey(p: Vec3) -> f32 {
    if half() < 25.0 { 0.0 }
    else if stairs(p) { ((10.0 - p.z) / 12.0).clamp(0.0, 1.0) * DECK }
    else if p.y - EYE > 3.0 && p.x < 15.4 { DECK }
    else { 0.0 }
}
fn barred(from: Vec3, to: Vec3, boxes: &[(Vec3, Vec3)]) -> bool {
    if half() > 25.0 {
        let h = from.y - EYE;
        if stairs(to) { return from.y < 1.0 || (!stairs(from) && h < 3.0 && from.z < 9.5); }
        if stairs(from) && h > 0.3 && h < 3.0 { return true; }
        if h > 3.0 {
            let deck = to.x.abs() < 13.6 && to.z > -13.6 && to.z < 11.6;
            let door = (13.5..15.4).contains(&to.x) && (-5.6..-2.4).contains(&to.z);
            return !(deck || door);
        }
    }
    blocked(to, boxes)
}
const EYE: f32 = 1.6;
const RELOAD_TIME: f32 = 1.6;
const SLIP_TIME: f32 = 2.3;
// middle of the holographic window, in the rifle's own units
const WINDOW_UP: f32 = 0.2096;

// guns are shinier than the world
const GUN_GLOSS: f32 = 0.22;

// gun vertices stay on the graphics card; only the placement changes each frame
const GUN_VERTEX: &str = "#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec3 normal;
uniform mat4 Model;
uniform mat4 Projection;
varying vec2 uv;
varying vec4 tint;
varying vec3 world;
varying vec3 nrm;
void main() {
    world = (Model * vec4(position, 1.0)).xyz;
    nrm = (Model * vec4(normal, 0.0)).xyz;
    uv = texcoord;
    tint = vec4(1.0);
    gl_Position = Projection * vec4(world, 1.0);
}";

#[repr(C)]
struct GunVertex { position: [f32; 3], uv: [f32; 2], normal: [f32; 3] }

// field order and sizes must match the uniform list in gun_pipeline
#[repr(C)]
struct GunUniforms {
    projection: [f32; 16], model: [f32; 16], eye: [f32; 3], flash: [f32; 4], mask: f32, heat: f32, fog: [f32; 4], torch: [f32; 4],
}

// what every gun drawn this frame shares
struct Look<'a> {
    pipeline: Pipeline, shadows: &'a Texture2D,
    projection: Mat4, eye: Vec3, flash: Vec4, mask: f32, heat: f32, fog: Vec4, torch: Vec4,
}

// your Meshy models: 6 floats per vertex (forward, up, right, u, v, shade)
struct Rifle { data: Vec<[f32; 6]>, texture: Texture2D, bindings: Bindings, count: i32 }

fn gun_pipeline() -> Pipeline {
    let fragment = light_fragment(GUN_GLOSS);
    // SAFETY: called from the render thread after the window exists
    let ctx = unsafe { get_internal_gl() }.quad_context;
    let shader = ctx.new_shader(
        ShaderSource::Glsl { vertex: GUN_VERTEX, fragment: &fragment },
        ShaderMeta {
            images: vec!["Texture".to_string(), "ShadowMap".to_string()],
            uniforms: UniformBlockLayout { uniforms: vec![
                UniformDesc::new("Projection", UniformType::Mat4),
                UniformDesc::new("Model", UniformType::Mat4),
                UniformDesc::new("Eye", UniformType::Float3),
                UniformDesc::new("Flash", UniformType::Float4),
                UniformDesc::new("Mask", UniformType::Float1),
                UniformDesc::new("Heat", UniformType::Float1),
                UniformDesc::new("Fog", UniformType::Float4),
                UniformDesc::new("Torch", UniformType::Float4),
            ] },
        },
    ).expect("gun shader failed");
    ctx.new_pipeline(
        &[BufferLayout::default()],
        &[
            VertexAttribute::new("position", VertexFormat::Float3),
            VertexAttribute::new("texcoord", VertexFormat::Float2),
            VertexAttribute::new("normal", VertexFormat::Float3),
        ],
        shader,
        PipelineParams { depth_write: true, depth_test: Comparison::LessOrEqual, ..Default::default() },
    )
}

// send a model to the graphics card once, sharing identical corners
fn upload(data: Vec<[f32; 6]>, texture: Texture2D) -> Rifle {
    let normals = smooth_normals(&data);
    let mut seen: HashMap<[u32; 8], u32> = HashMap::new();
    let mut vertices: Vec<GunVertex> = Vec::new();
    let indices: Vec<u32> = data.iter().zip(&normals).map(|(v, n)| {
        let key = [v[0], v[1], v[2], v[3], v[4], n.x, n.y, n.z].map(f32::to_bits);
        *seen.entry(key).or_insert_with(|| {
            vertices.push(GunVertex { position: [v[0], v[1], v[2]], uv: [v[3], v[4]], normal: n.to_array() });
            vertices.len() as u32 - 1
        })
    }).collect();
    let image: TextureId = texture.raw_miniquad_id();
    // SAFETY: called from the render thread after the window exists
    let ctx = unsafe { get_internal_gl() }.quad_context;
    let bindings = Bindings {
        vertex_buffers: vec![ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Immutable,
            BufferSource::slice(&vertices))],
        index_buffer: ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable,
            BufferSource::slice(&indices)),
        images: vec![image],
    };
    Rifle { count: indices.len() as i32, data, texture, bindings }
}

// average the faces around each point so round shapes look smooth, but keep hard edges
fn smooth_normals(data: &[[f32; 6]]) -> Vec<Vec3> {
    let key = |v: &[f32; 6]| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()];
    let pos = |v: &[f32; 6]| vec3(v[0], v[1], v[2]);
    let mut faces = Vec::with_capacity(data.len() / 3);
    let mut sum: HashMap<[u32; 3], Vec3> = HashMap::new();
    for t in data.chunks_exact(3) {
        let n = (pos(&t[1]) - pos(&t[0])).cross(pos(&t[2]) - pos(&t[0]));
        for v in t {
            *sum.entry(key(v)).or_insert(Vec3::ZERO) += n;
        }
        faces.push(n.normalize_or_zero());
    }
    data.iter().enumerate().map(|(i, v)| {
        let face = faces.get(i / 3).copied().unwrap_or(Vec3::Y);
        let soft = sum.get(&key(v)).copied().unwrap_or(face).normalize_or_zero();
        if soft.dot(face) > 0.5 { soft } else { face }
    }).collect()
}

async fn load_model(shape: &str, skin: &str) -> Option<Rifle> {
    let bytes = load_file(&format!("assets/{shape}.bin")).await.ok()?;
    let tex = load_texture(&format!("assets/{skin}.png")).await.ok()?;
    tex.set_filter(FilterMode::Linear);
    let data: Vec<[f32; 6]> = bytes.chunks_exact(24).map(|c| {
        let mut v = [0.0f32; 6];
        for (i, b) in c.chunks_exact(4).enumerate() {
            v[i] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        v
    }).collect();
    Some(upload(data, tex))
}

// keeps the triangles above or below the slide line
fn part(r: &Rifle, top: bool) -> Rifle {
    let data = r.data.chunks_exact(3).filter(|t| ((t[0][1] + t[1][1] + t[2][1]) / 3.0 > 0.12) == top)
        .flatten().copied().collect();
    upload(data, r.texture.clone())
}

async fn load_rifle(name: &str) -> Option<Rifle> {
    load_model(name, name).await
}

// SHRINK keeps the same look while staying out of walls
const GUN_SIZE: f32 = 0.44;
const PISTOL_SIZE: f32 = 0.17;
const SHRINK: f32 = 0.55;

#[derive(Default)]
struct Anim {
    plate: f32,
    sway: Vec2, step: f32, moving: f32, strafe: f32, sprint: f32, ads: f32, tired: f32, rest: f32, winded: bool, burst: u32, variant: usize, stage: u8, empty: bool, jam: [bool; 2], clean: [u32; 2], clear: f32, plant: f32, momentum: f32, boost: f32, stumble: f32, settle: f32,
    lag: Vec2, lag_vel: Vec2, pace: f32, quiet: f32, ready: f32, take: f32, prey: Vec3,
    lean: f32, low: f32, crouch: f32, land: f32, vault: f32, dive: f32, dive_dir: Vec3, slowmo: bool, equip: f32, swing: f32,
}

// ejected brass and shells, stored relative to the camera (right, up, forward)
struct Casing { at: Vec3, vel: Vec3, spin: f32, life: f32, shell: bool, length: f32 }

fn approach(value: f32, target: f32, rate: f32, dt: f32) -> f32 {
    value + (target - value) * (1.0 - (-rate * dt).exp())
}

fn right_of(g: &Game) -> Vec3 {
    vec3(-g.yaw.sin(), 0.0, g.yaw.cos())
}

// the camera: body position plus lean and dive
fn eye(g: &Game) -> Vec3 {
    g.pos + right_of(g) * (g.a.lean * 0.75) - vec3(0.0, g.a.low.max(g.a.crouch * 0.65) + g.a.lean.abs() * 0.08 + (g.a.land * std::f32::consts::PI).sin().max(0.0) * 0.09
        + (g.a.stumble * 11.0).sin().abs() * g.a.stumble * 0.08, 0.0)
}

// vertical field of view in degrees, set under Settings > Display
static FOV: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(45);

fn fov(g: &Game) -> f32 {
    let base = FOV.load(std::sync::atomic::Ordering::Relaxed) as f32;
    (base + (30.0 - base) * g.a.ads + 4.0 * g.a.sprint).to_radians()
}

// camera up vector, tilted when leaning or diving
fn cam_up(g: &Game) -> Vec3 {
    let fwd = forward(g);
    let up = right_of(g).cross(fwd).normalize();
    let roll = g.a.vault * 0.11 + g.a.lean * 0.14 + (g.a.dive * 4.8).sin().max(0.0) * 0.12
        + (g.a.stumble * 15.0).sin() * g.a.stumble * 0.08;
    Quat::from_axis_angle(fwd, roll) * up
}

// uneven, never-repeating wobble between about -1 and 1
fn jitter(t: f32) -> f32 {
    (t * 7.3).sin() * 0.55 + (t * 13.7 + 1.9).sin() * 0.3 + (t * 29.1 + 4.2).sin() * 0.15
}

// chest camera during a reload: (look down, look sideways, roll)
fn bodycam(g: &Game) -> (f32, f32, f32) {
    let (mut down, mut side, mut roll): (f32, f32, f32) = (0.0, 0.0, 0.0);
    // a takedown pulls the whole body into the strike
    if g.a.take > 0.0 {
        let p = 1.0 - g.a.take / TAKE_TIME;
        let hit = ease(1.0 - (p - 0.32).abs() * 9.0);
        let hold = ease((p * 5.0).min((1.0 - p) * 4.0));
        down += hold * 0.05 + hit * 0.05;
        roll += hit * 0.07 - hold * 0.025;
    }
    // the camera is strapped to a chest: steps, breathing and recoil all move it
    if realistic() {
        let t = get_time() as f32;
        let a = &g.a;
        let calm = 1.0 - a.ads * 0.85;
        let gait = a.moving * (0.6 + a.sprint * 1.4) * calm;
        let strain = a.tired.max(if g.hp < 40 { 0.7 } else { 0.0 });
        down += (-(a.step * 2.0).cos() * 0.006 * gait) + (t * (1.8 + strain * 3.0)).sin() * (0.0015 + strain * 0.007) * calm
            - g.kick * 0.012 * calm;
        side += a.step.sin() * 0.006 * gait;
        roll += a.step.sin() * 0.016 * gait + a.strafe * 0.02 * calm + g.kick * (t * 31.0).sin().signum() * 0.008 * calm;
    }
    if g.reload <= 0.0 || is_boar(g) { return (down, side, roll); }
    let k = reload_progress(g);
    let t = get_time() as f32;
    let edge = (k * 4.0).min((1.0 - k) * 4.0).clamp(0.0, 1.0);
    let hold = edge * edge * (3.0 - 2.0 * edge);
    let power = if g.tense { 1.0 } else { 0.35 };
    // the body jerks when the magazine drops, seats and the bolt slams
    let bump = |at: f32| (1.0 - (k - at).abs() * 16.0).max(0.0).powi(2);
    let hit = bump(if g.slip { 0.14 } else { 0.18 }) * 0.5 + bump(reload_beats(g).1)
        + bump(0.83) * 0.8 + if g.slip { bump(reload_beats(g).0) * 1.3 } else { 0.0 };
    down += hold * (0.05 + 0.04 * power) + hit * 0.022 * power + jitter(t * 0.4) * 0.008 * power * hold;
    side += jitter(t * 0.33 + 11.0) * 0.016 * power * hold;
    roll += hold * 0.035 + jitter(t * 0.27 + 23.0) * 0.03 * power * hold + hit * 0.02 * power;
    (down, side, roll)
}

// smooth motion through keyframes (time, values): speed carries through each key instead of stopping
fn track<const N: usize>(keys: &[(f32, [f32; N])], t: f32) -> [f32; N] {
    let last = keys.len() - 1;
    if t <= keys[0].0 { return keys[0].1; }
    if t >= keys[last].0 { return keys[last].1; }
    let i = keys.iter().position(|k| k.0 > t).unwrap_or(last) - 1;
    let span = keys[i + 1].0 - keys[i].0;
    let s = (t - keys[i].0) / span;
    let (s2, s3) = (s * s, s * s * s);
    std::array::from_fn(|n| {
        let slope = |j: usize| if j == 0 || j == last { 0.0 }
            else { (keys[j + 1].1[n] - keys[j - 1].1[n]) / (keys[j + 1].0 - keys[j - 1].0) };
        (2.0 * s3 - 3.0 * s2 + 1.0) * keys[i].1[n] + (s3 - 2.0 * s2 + s) * span * slope(i)
            + (-2.0 * s3 + 3.0 * s2) * keys[i + 1].1[n] + (s3 - s2) * span * slope(i + 1)
    })
}

// a knock that rings and dies away, `since` in seconds
fn jolt(since: f32) -> f32 {
    if since <= 0.0 { 0.0 } else { (since * 34.0).sin() * (-since * 15.0).exp() }
}

// the moments of a reload as fractions of it: (magazine first touched, magazine seated)
fn reload_beats(g: &Game) -> (f32, f32) {
    if !g.slip { (0.55, 0.64) }
    else if g.a.variant == 4 { (0.46, 0.62) }
    else { (0.50, 0.72) }
}
const RACK_AT: f32 = 0.83;

// a magazine away from its seat. Distances are in magazine lengths: (out of the well, forward, right)
#[derive(Clone, Copy)]
struct MagPose { at: Vec3, spin: f32, roll: f32 }
const SEATED: MagPose = MagPose { at: Vec3::ZERO, spin: 0.0, roll: 0.0 };

// keys are (time, [out, forward, right, spin, roll])
fn keyed(keys: &[(f32, [f32; 5])], t: f32) -> MagPose {
    let v = track(keys, t);
    MagPose { at: vec3(v[0], v[1], v[2]), spin: v[3], roll: v[4] }
}

// a magazine let go of: `since` seconds of flight from where it was, with a starting speed and tumble
fn loose(from: MagPose, speed: Vec3, spin: f32, since: f32) -> MagPose {
    MagPose { at: from.at + speed * since, spin: from.spin + spin * since, roll: from.roll + spin * 0.35 * since }
}

// where a fumbled magazine really meets each gun: (depth at the well mouth, then for each strike
// (how much of the sideways miss fits on the gun, depth at contact))
struct Touch { mouth: f32, a: [(f32, f32); 2], b: [(f32, f32); 2], c: [(f32, f32); 2], flick: (f32, f32) }
fn touch_points(id: usize) -> Touch {
    let t = |mouth, a, b, c, flick| Touch { mouth, a, b, c, flick };
    match id {
        0 => t(0.06, [(0.6, 0.03), (0.5, 0.03)], [(1.0, 0.07), (1.0, 0.07)], [(0.15, 0.06), (0.1, 0.06)], (0.55, 0.93)),
        1 => t(0.04, [(1.0, 0.03), (0.95, 0.01)], [(1.0, 0.02), (1.0, 0.10)], [(0.25, 0.05), (0.25, 0.01)], (0.6, 0.04)),
        2 => t(0.35, [(1.0, 0.33), (1.0, 0.31)], [(1.0, 0.49), (1.0, 0.46)], [(0.2, 0.32), (0.15, 0.35)], (1.0, 0.71)),
        4 => t(0.98, [(1.0, 0.94), (0.85, 0.93)], [(1.0, 0.98), (1.0, 0.99)], [(0.2, 0.94), (0.15, 0.97)], (0.65, 0.93)),
        _ => t(0.96, [(0.4, 0.91), (0.3, 0.93)], [(0.3, 0.91), (0.65, 0.91)], [(0.25, 0.97), (0.25, 0.97)], (0.2, 0.92)),
    }
}

// the magazine that was in the gun, and the one going in: (old, fresh, seconds the old one has been falling)
fn magazines(g: &Game) -> (Option<MagPose>, Option<MagPose>, f32) {
    if g.a.clear > 0.0 {
        let done: f32 = 1.0 - g.a.clear / JAM_TIME;
        // tug it free, hold it aside while racking, then push it home
        let pose = keyed(&[(0.16, [0.0; 5]), (0.22, [0.12, 0.0, 0.0, 0.0, 0.0]), (0.34, [1.5, 0.2, -0.9, 0.3, -0.5]),
            (0.56, [1.6, 0.3, -1.0, 0.35, -0.5]), (0.68, [0.9, 0.05, -0.1, 0.05, 0.0]), (0.74, [0.0; 5])], done);
        return (Some(pose), None, 0.0);
    }
    if g.reload <= 0.0 { return (Some(SEATED), None, 0.0); }
    let k = reload_progress(g);
    let time = reload_time(g);
    let spare = g.held < 2 && g.guns[g.held].ammo > 0;
    if !g.slip {
        // calm with rounds left: draw it out by hand and keep it
        if spare && g.a.variant % 2 == 1 {
            let old = if k < 0.42 { Some(keyed(&[(0.12, [0.0; 5]), (0.18, [0.1, 0.0, 0.0, 0.0, 0.0]),
                (0.29, [1.25, 0.0, -0.15, 0.05, -0.1]), (0.42, [2.6, -0.5, -2.2, 0.5, -0.9])], k)) } else { None };
            let new = if k >= 0.42 { Some(keyed(&[(0.42, [3.2, 0.5, -1.4, 0.45, -0.6]), (0.55, [1.15, 0.12, -0.1, 0.08, 0.0]),
                (0.60, [0.75, 0.0, 0.0, 0.0, 0.0]), (0.64, [0.0; 5])], k)) } else { None };
            return (old, new, 0.0);
        }
        // otherwise hit the release: it slides out of the well, then tumbles
        let since = (k - 0.18).max(0.0) * time;
        let old = if k < 0.18 { Some(SEATED) } else if k < 0.42 {
            let out = 2.0 * since + 9.0 * since * since;
            let free = (since - 0.14).max(0.0);
            Some(MagPose { at: vec3(out, -0.6 * free, -0.3 * free), spin: 3.5 * free, roll: 1.2 * free })
        } else { None };
        let new = if k >= 0.42 { Some(keyed(&[(0.42, [3.4, 0.6, -0.8, 0.5, -0.4]), (0.55, [1.15, 0.1, 0.0, 0.08, 0.0]),
            (0.60, [0.7, 0.0, 0.0, 0.0, 0.0]), (0.64, [0.0; 5])], k)) } else { None };
        return (old, new, (since - 0.14).max(0.0));
    }
    let (touch, seat) = reload_beats(g);
    let hit = touch_points(weapon_id(g.held.min(1)));
    let m = hit.mouth;
    if g.a.variant == 4 {
        // the fresh magazine strikes the old one out and carries on into the well in one motion
        let (w, o) = hit.flick;
        let new = if k < 0.20 { None } else {
            Some(keyed(&[(0.20, [3.4, 1.7, -0.5, 0.75, -0.3]), (0.36, [o + 0.45, 1.05, -0.05, 0.55, 0.0]),
                (touch, [o, 0.55 * w, 0.0, 0.32 * w, 0.0]), (0.55, [m * 0.7, 0.06 * w, 0.0, 0.05 * w, 0.0]), (seat, [0.0; 5])], k))
        };
        let since = (k - touch).max(0.0) * time;
        // the blow sends it back and down, spinning; gravity is added when it is drawn
        let old = if k < touch { Some(SEATED) } else if since < 0.45 {
            Some(loose(SEATED, vec3(3.2, -5.5, -0.8), -11.0, since))
        } else { None };
        return (old, new, since);
    }
    // every other rough reload: let the old one fall, then fight the fresh one in
    let since = (k - 0.14).max(0.0) * time;
    let old = if k < 0.14 { Some(SEATED) } else if k < 0.38 {
        let out = 1.6 * since + 8.0 * since * since;
        let free = (since - 0.15).max(0.0);
        Some(MagPose { at: vec3(out, -0.5 * free, -0.4 * free), spin: -3.0 * free, roll: 1.5 * free })
    } else { None };
    let start = (0.36, [3.4, 0.5, -0.9, 0.4, -0.5]);
    let end = (seat, [0.0; 5]);
    let path: [(f32, [f32; 5]); 4] = match g.a.variant % 4 {
        0 => {
            let [(u, p), (v, q)] = hit.a;
            [(touch, [p, 0.34 * u, 0.0, 0.28 * u, 0.0]), (0.57, [q + 0.28, 0.42 * v, 0.0, 0.36 * v, 0.0]),
                (0.64, [m, 0.02, 0.0, 0.04, 0.0]), (0.68, [m * 0.55, 0.0, 0.0, 0.0, 0.0])]
        }
        1 => {
            let [(u, p), (v, q)] = hit.b;
            [(touch, [p, -0.42 * u, 0.0, -0.3 * u, 0.0]), (0.57, [q, -0.2 * v, 0.0, -0.16 * v, 0.0]),
                (0.64, [m, 0.02, 0.0, 0.0, 0.0]), (0.68, [m * 0.55, 0.0, 0.0, 0.0, 0.0])]
        }
        // goes in crooked and sticks just inside the mouth
        2 => [(touch, [m, 0.0, 0.0, 0.0, 0.0]), (0.56, [m * 0.35, 0.0, 0.0, 0.05, 0.0]),
            (0.66, [m * 0.35, 0.0, 0.0, 0.05, 0.0]), (0.69, [m * 0.35 + 0.1, 0.0, 0.0, 0.02, 0.0])],
        _ => {
            let [(u, p), (v, q)] = hit.c;
            [(touch, [p, 0.05 * u, 0.55 * u, 0.1 * u, 0.35 * u]), (0.56, [q + 0.22, 0.05 * v, 0.62 * v, 0.12 * v, 0.4 * v]),
                (0.63, [m, 0.0, 0.08 * v, 0.0, 0.05 * v]), (0.68, [m * 0.6, 0.0, 0.0, 0.0, 0.0])]
        }
    };
    let keys = [start, path[0], path[1], path[2], path[3], end];
    let new = if k < start.0 { None } else {
        let mut pose = keyed(&keys, k);
        // it stops against the gun instead of swinging through it
        if k >= touch && k <= path[1].0 { pose.at.x = pose.at.x.max(path[0].1[0].min(path[1].1[0])); }
        Some(pose)
    };
    (old, new, (since - 0.15).max(0.0))
}

// draw a magazine turned about its own middle, falling under real gravity if it is loose
fn draw_mag(m: &Rifle, g: &Game, pose: MagPose, fall: f32, look: &Look) {
    let (at, fwd, up, right, size) = gun_pose(g);
    let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for v in m.data.iter().step_by(7) {
        low = low.min(vec3(v[0], v[1], v[2]));
        high = high.max(vec3(v[0], v[1], v[2]));
    }
    let middle = (low + high) * 0.5;
    let length = (high.y - low.y).max(0.14);
    let id = weapon_id(g.held.min(1));
    // the way out of the well, in (forward, up, right)
    let down = if g.held == 1 { vec3(-0.3, -0.954, 0.0) } else { vec3(if id == 2 { 0.03 } else { 0.14 }, -0.99, 0.0).normalize() };
    let ahead = vec3(-down.y, down.x, 0.0);
    let mut shift = (down * pose.at.x + ahead * pose.at.y + Vec3::Z * pose.at.z) * length;
    if fall > 0.0 {
        // the world's down, seen from the gun; pistol units are smaller, so they fall faster in them
        let pull = if g.held == 1 { 16.0 } else { 6.0 };
        shift += vec3(-fwd.y, -up.y, -right.y) * (0.5 * pull * fall * fall);
    }
    let (sin, cos) = pose.spin.sin_cos();
    let tilt = Quat::from_axis_angle(fwd, pose.roll);
    let new_fwd = tilt * (fwd * cos + up * sin);
    let new_up = tilt * (up * cos - fwd * sin);
    let new_right = tilt * right;
    if id == 0 { shift.x -= 0.012; }
    let centre = shift + middle;
    let origin = at + (fwd * centre.x + up * centre.y + right * centre.z) * size
        - (new_fwd * middle.x + new_up * middle.y + new_right * middle.z) * size;
    draw_model(m, Vec3::ZERO, origin, new_fwd, new_up, new_right, size, look);
}

// position and orientation of the held gun for this frame
fn gun_pose(g: &Game) -> (Vec3, Vec3, Vec3, Vec3, f32) {
    let a = &g.a;
    let fwd = forward(g);
    let up = cam_up(g);
    let right = fwd.cross(up).normalize();
    let pistol = g.held == 1;
    let knife = g.held == 2;
    let size = if knife { 0.24 } else if pistol { PISTOL_SIZE } else { GUN_SIZE };
    let hip = if knife { vec3(0.12, -0.095, 0.38) } else if pistol { vec3(0.09, -0.085, 0.36) } else { vec3(0.13, -0.12, 0.40) };
    let holo = g.held == 0 && picked(&PRIMARY) == 0;
    let aim = if pistol { vec3(0.0, -0.36 * PISTOL_SIZE, 0.34) }
        else if holo { vec3(0.0, -WINDOW_UP * GUN_SIZE, 0.25) }
        else if is_boar(g) { vec3(0.0, -0.232 * GUN_SIZE, 0.32) }
        else { vec3(0.0, -0.125 * GUN_SIZE, 0.38) };
    let sights = ease(a.ads);
    let mut off = hip.lerp(aim, sights);
    // the gun dips through an arc on its way to the eye
    let arc = (sights * std::f32::consts::PI).sin();
    off.y -= arc * 0.012;
    let calm = 1.0 - a.ads * 0.9;
    let t = get_time() as f32;
    let run = if knife { 0.0 } else { ease(a.sprint) };
    let walk = a.moving * calm * (1.0 - run);

    // breathing, and a figure-eight walk
    off.y += (t * 1.7).sin() * 0.0022 * calm;
    off.x += a.step.sin() * walk * 0.008;
    off.y += (a.step * 2.0).cos() * walk * -0.0045;

    let mut yaw = -a.sway.x * calm;
    let mut pitch = a.sway.y * calm;
    let mut roll = a.strafe * 0.1 * calm - a.sway.x * 0.6 * calm + a.step.sin() * walk * 0.025 + arc * 0.05;
    off.x -= a.strafe * 0.01 * calm;

    // sprint: a tidy high carry that swings once per stride
    let (swing, bob) = (a.step.sin() * a.moving.min(1.0), (a.step * 2.0).cos() * a.moving.min(1.0));
    yaw -= run * if pistol { 0.18 } else { 0.55 };
    pitch += run * if pistol { 0.95 } else { 0.62 };
    roll -= run * if pistol { 0.12 } else { 0.38 };
    off.x += run * (if pistol { 0.03 } else { -0.005 } + swing * 0.022);
    off.y += run * (-0.012 - bob * 0.014);
    off.z -= run * 0.035;
    yaw += run * swing * 0.07;
    roll += run * swing * 0.06;
    pitch += run * bob * 0.035;

    // recoil: a sharp kick back and up that settles fast
    let punch = g.kick * g.kick * (1.0 - a.ads * 0.45);
    let weight = if knife { 0.0 } else { [1.0, 0.7, 2.1, 2.3, 1.2, 1.6][weapon_id(g.held.min(1))] };
    off.z -= punch * 0.022 * weight;
    off.y += punch * 0.004 * weight;
    if a.plate > 0.0 { off.y -= 0.3; }
    pitch += punch * (if pistol { 0.11 } else { 0.05 }) * weight;
    roll += punch * (t * 53.0).sin() * 0.018 * weight;
    if is_boar(g) { pitch += punch * 0.28; off.y += punch * 0.022; }

    if realistic() {
        // the weapon has weight: it trails your turns, overshoots and settles
        let drag = a.lag - a.sway;
        yaw -= drag.x * 1.6 * calm;
        pitch += drag.y * 1.6 * calm;
        roll -= drag.x * 1.2 * calm;
        // carried lower when nothing has happened for a while
        pitch -= a.ready * 0.14;
        roll += a.ready * 0.12;
        off.y -= a.ready * 0.012;
        // breathing hard after running or when hurt
        let strain = a.tired.max(if g.hp < 40 { 0.7 } else { 0.0 });
        off.y += (t * (1.8 + strain * 3.0)).sin() * strain * 0.007 * calm;
        yaw += g.kick * (t * 47.0).sin() * 0.022;
        roll += g.kick * (t * 39.0).cos() * 0.05;
        pitch -= (a.land * std::f32::consts::PI).sin().max(0.0) * 0.12;
    }

    // clearing a jam: turn it over to look, strip, rack, reload, rack
    if a.clear > 0.0 {
        let done: f32 = 1.0 - a.clear / JAM_TIME;
        let [y, p, r, x, z] = track(&[(0.0, [0.0; 5]), (0.04, [-0.05, -0.04, 0.1, 0.0, 0.0]),
            (0.13, [0.42, 0.22, -0.95, -0.035, -0.035]), (0.26, [0.1, 0.24, -0.6, -0.035, -0.02]),
            (0.43, [-0.05, 0.3, 0.42, -0.04, -0.02]), (0.60, [0.08, 0.24, -0.5, -0.035, -0.015]),
            (0.80, [-0.05, 0.3, 0.4, -0.04, -0.02]), (1.0, [0.0; 5])], done);
        yaw += y; pitch += p; roll += r; off.x += x; off.z += z;
        for at in [0.43, 0.54, 0.89] {
            let j = jolt((done - at) * JAM_TIME);
            off.z -= j * 0.035;
            pitch += j * 0.11;
        }
        let seat = jolt((done - 0.74) * JAM_TIME);
        off.y += seat * 0.02;
        pitch += seat * 0.13;
    }

    if is_boar(g) && (g.reload > 0.0 || a.settle > 0.0) {
        let hold = if g.reload > 0.0 { boar_hold(g) } else { ease(a.settle) };
        // roll the loading port into view
        roll -= hold * 0.55;
        pitch += hold * 0.28;
        off.y += hold * 0.025;
        off.x -= hold * 0.035;
        // each shell is thumbed home with a small shove
        if g.reload > 0.0 && a.stage == 1 {
            let push = jolt((1.0 - g.reload / shell_time(a.variant) - 0.86) * shell_time(a.variant));
            off.z += push * 0.016;
            off.y += push * 0.01;
            pitch += push * 0.06;
        }
    } else if g.reload > 0.0 {
        let k = reload_progress(g);
        let time = reload_time(g);
        let (touch, seat) = reload_beats(g);
        // [turn, muzzle up, cant, left/right, up/down, forward/back]
        let cant = if pistol { 0.75 } else { 0.9 };
        let lift = if pistol { 0.075 } else if holo { 0.055 } else { -0.03 };
        let [y, p, r, x, h, z] = track(&[(0.0, [0.0; 6]),
            (0.05, [-0.06, -0.07, -0.12, 0.008, -0.012, 0.0]),
            (0.18, [0.16, 0.34, cant * 1.08, -0.04, lift, -0.015]),
            (0.30, [0.12, 0.30, cant * 0.95, -0.038, lift, -0.01]),
            (touch, [0.08, 0.28, cant, -0.042, lift + 0.004, -0.012]),
            (seat, [0.04, 0.36, cant * 0.88, -0.036, lift + 0.012, -0.008]),
            (0.75, [-0.08, 0.16, -0.12, -0.02, lift * 0.5, 0.0]),
            (RACK_AT, [-0.14, 0.14, if pistol { -0.3 } else { -0.55 }, -0.014, 0.004, -0.03]),
            (0.90, [-0.04, 0.08, -0.16, -0.006, 0.0, 0.004]),
            (1.0, [0.0; 6])], k);
        yaw += y; pitch += p; roll += r;
        off.x += x * (1.0 - a.ads); off.y += h; off.z += z;
        if holo { off.z += 0.04 * ease((k * 6.0).min((1.0 - k) * 6.0)); }
        // what the hands feel: the strike, the seat and the bolt going home
        if g.slip {
            let j = jolt((k - touch) * time);
            roll -= j * if a.variant == 3 { -0.2 } else { 0.18 };
            pitch += j * 0.1;
            off.x -= j * 0.012;
        }
        let home = jolt((k - seat) * time);
        off.y += home * 0.022;
        pitch += home * 0.15;
        let bolt = jolt((k - RACK_AT - 0.04) * time);
        off.z += bolt * 0.03;
        pitch -= bolt * 0.07;
        // unsteady hands under fire
        if g.tense {
            let hold = ease((k * 5.0).min((1.0 - k) * 8.0));
            off.x += jitter(t * 0.55) * 0.004 * hold;
            off.y += jitter(t * 0.6 + 5.0) * 0.004 * hold;
            off.z -= 0.022 * hold;
            yaw += jitter(t * 0.4 + 9.0) * 0.035 * hold;
            roll += jitter(t * 0.45 + 7.0) * 0.05 * hold;
        }
    }
    // dagger: blade held up and inward
    if knife && a.take > 0.0 {
        let (shift, turn) = takedown_pose(1.0 - a.take / TAKE_TIME);
        off += shift;
        yaw += turn.x - 0.45;
        pitch += turn.y + 0.55;
        roll += turn.z;
    } else if knife {
        // wind back, whip across, follow through and recover
        let k = if a.swing > 0.0 { 1.0 - a.swing / 0.35 } else { 1.0 };
        let [y, p, r, x, z] = track(&[(0.0, [0.0; 5]), (0.18, [0.4, 0.2, 0.35, 0.04, -0.03]),
            (0.45, [-1.15, -0.65, -0.95, -0.15, 0.1]), (0.65, [-1.25, -0.6, -0.8, -0.16, 0.04]), (1.0, [0.0; 5])], k);
        yaw += -0.45 + y;
        pitch += 0.55 + p;
        roll += r;
        off.x += x;
        off.z += z;
    }
    // drawing a weapon: up from the hip with a roll, past the mark and back
    let draw = ease(a.equip);
    let bounce = (a.equip * std::f32::consts::PI * 2.5).sin() * (1.0 - a.equip) * a.equip;
    off.y -= draw * 0.17 - bounce * 0.035;
    off.x += draw * 0.04;
    pitch -= draw * 0.75 - bounce * 0.3;
    roll += draw * 0.55;
    // landing: the arms give, then bounce
    let thud = (a.land * std::f32::consts::PI * 1.5).sin() * a.land;
    off.y += thud * 0.03;
    pitch += thud * 0.08;
    // vault: lay the gun flat on top of the obstacle, then go over it
    off = off.lerp(vec3(0.07, -0.17, 0.46), a.plant);
    off.y += (a.plant * std::f32::consts::PI).sin() * 0.05 - a.vault * a.plant * 0.035;
    off.z += (a.plant * std::f32::consts::PI).sin() * 0.04;
    yaw = yaw * (1.0 - a.plant) - 0.55 * a.plant;
    pitch = pitch * (1.0 - a.plant) - 0.08 * a.plant;
    roll = roll * (1.0 - a.plant) + 1.35 * a.plant;

    let at = eye(g) + (right * off.x + up * off.y + fwd * off.z) * SHRINK;
    // positive yaw turns the muzzle to the right
    let q = Quat::from_axis_angle(up, -yaw) * Quat::from_axis_angle(right, pitch)
        * Quat::from_axis_angle(fwd, -roll);
    (at, q * fwd, q * up, q * right, size * SHRINK)
}

// how far the shotgun is rolled over for loading, 0..1
fn boar_hold(g: &Game) -> f32 {
    ease(match g.a.stage {
        0 => 1.0 - g.reload / SHELL_RAISE,
        1 => 1.0,
        _ => g.reload / SHELL_END,
    })
}

// the pump shotgun loads one shell at a time
fn is_boar(g: &Game) -> bool { g.held == 0 && picked(&PRIMARY) == 3 }

const SHELL_RAISE: f32 = 0.35;
const SHELL_END: f32 = 0.5;

// 0 is clean; 1 drops the shell, 2 misses the port, 3 offers it backwards
fn shell_time(variant: usize) -> f32 { [0.55, 1.15, 0.95, 1.1][variant] }

fn next_shell(g: &mut Game) {
    let chance = if g.tense { 0.4 } else { 0.05 };
    g.a.variant = if rand::gen_range(0.0, 1.0) < chance { rand::gen_range(1, 4) } else { 0 };
    g.a.stage = 1;
    g.reload = shell_time(g.a.variant);
}

fn shell_reload(g: &mut Game, dt: f32) {
    let total = match g.a.stage { 0 => SHELL_RAISE, 1 => shell_time(g.a.variant), _ => SHELL_END };
    let before = 1.0 - g.reload / total;
    g.reload -= dt;
    let after = 1.0 - g.reload / total;
    let passed = |at: f32| before < at && after >= at;
    if g.a.stage == 1 {
        // knocks and fumbles
        let knocks: &[f32] = [&[][..], &[0.3], &[0.35, 0.55], &[0.35]][g.a.variant];
        for &at in knocks { if passed(at) { g.sfx.push((Sfx::Click, 0.6)); } }
        if passed(0.88) {
            g.guns[0].ammo += 1;
            g.guns[0].reserve -= 1;
            g.sfx.push((Sfx::MagIn, 0.7));
        }
    } else if g.a.stage == 2 && g.a.empty && passed(0.3) {
        g.sfx.push((Sfx::Bolt, 1.0));
    }
    if g.reload > 0.0 { return; }
    let more = g.guns[0].ammo < g.guns[0].mag && g.guns[0].reserve > 0;
    match g.a.stage {
        0 | 1 if more => next_shell(g),
        0 | 1 => { g.a.stage = 2; g.reload = SHELL_END; }
        _ => g.reload = 0.0,
    }
}

// where the shell in your hand is, in the shotgun's units, and which way it points
fn shell_pose(g: &Game) -> Option<(Vec3, f32)> {
    if !is_boar(g) || g.reload <= 0.0 || g.a.stage != 1 { return None; }
    let t = 1.0 - g.reload / shell_time(g.a.variant);
    // (forward, up, right): low in your hand, touching the port, pushed home
    let hand = vec3(-0.12, -0.04, 0.05);
    let port = vec3(-0.01, 0.135, 0.0);
    let home = vec3(0.04, 0.175, 0.0);
    let go = |a: Vec3, b: Vec3, from: f32, to: f32| a.lerp(b, ((t - from) / (to - from)).clamp(0.0, 1.0));
    if t > 0.9 { return None; }
    Some(match g.a.variant {
        // clips the lip, slips from your fingers, grab another
        1 => if t < 0.3 { (go(hand, port + vec3(0.03, -0.01, 0.0), 0.0, 0.3), 1.0) }
            else if t < 0.55 { let f = (t - 0.3) / 0.25; (port + vec3(0.03 + f * 0.05, -0.01 - f * f * 0.45, f * 0.06), 1.0 - f * 2.0) }
            else if t < 0.78 { (go(hand, port, 0.55, 0.78), 1.0) }
            else { (go(port, home, 0.78, 0.9), 1.0) },
        // hits the receiver ahead of the port and gets dragged back into it
        2 => if t < 0.35 { (go(hand, port + vec3(0.08, 0.0, 0.0), 0.0, 0.35), 1.0) }
            else if t < 0.7 { (go(port + vec3(0.08, 0.0, 0.0), port - vec3(0.015, 0.0, 0.0), 0.45, 0.7), 1.0) }
            else { (go(port - vec3(0.015, 0.0, 0.0), home, 0.7, 0.9), 1.0) },
        // wrong way round: touch, pull back, flip it, feed it in
        3 => if t < 0.35 { (go(hand, port, 0.0, 0.35), -1.0) }
            else if t < 0.65 { (go(port, port - vec3(0.02, 0.09, -0.04), 0.4, 0.55), (((t - 0.42) / 0.2).clamp(0.0, 1.0) * std::f32::consts::PI).cos() * -1.0) }
            else if t < 0.78 { (go(port - vec3(0.02, 0.09, -0.04), port, 0.65, 0.78), 1.0) }
            else { (go(port, home, 0.78, 0.9), 1.0) },
        _ => if t < 0.65 { (go(hand, port, 0.0, 0.65), 1.0) } else { (go(port, home, 0.65, 0.9), 1.0) },
    })
}

const JAM_TIME: f32 = 2.4;

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

// how far the slide or pump is pulled back right now, 0..1
fn action_pull(g: &Game) -> f32 {
    // out, held for a moment, and forward again
    let stroke = |t: f32, at: f32, half: f32| ((1.0 - (t - at).abs() / half) * 1.8).clamp(0.0, 1.0);
    if g.a.clear > 0.0 {
        let done: f32 = 1.0 - g.a.clear / JAM_TIME;
        return stroke(done, 0.43, 0.05).max(stroke(done, 0.54, 0.05)).max(stroke(done, 0.89, 0.06));
    }
    if is_boar(g) {
        // pumps after each shot, and once more after loading from empty
        if g.reload > 0.0 {
            return if g.a.stage == 2 && g.a.empty { stroke(1.0 - g.reload / SHELL_END, 0.45, 0.35) } else { 0.0 };
        }
        let since: f32 = 1.0 - g.cool / g.guns[0].delay;
        return if g.cool > 0.0 { stroke(since, 0.5, 0.3) } else { 0.0 };
    }
    if g.reload > 0.0 { return stroke(reload_progress(g), 0.83, 0.09); }
    if g.guns[1].ammo == 0 || g.kick > 0.4 { 1.0 } else { 0.0 }
}

// heavier guns reload more slowly: AR-9, Viper, Longbow, Boar, Wraith, Kestrel
fn reload_time(g: &Game) -> f32 {
    let weight = [1.15, 1.05, 1.35, 1.0, 0.95, 1.0][weapon_id(g.held.min(1))];
    let pace = if realistic() { 1.0 + g.a.pace } else { 1.0 };
    weight * pace * if g.slip { SLIP_TIME } else { RELOAD_TIME }
}

fn reload_progress(g: &Game) -> f32 {
    1.0 - g.reload / reload_time(g)
}

// in combat your hands are far more likely to fumble the magazine
const PLATE_TIME: f32 = 2.1;

fn start_reload(g: &mut Game) {
    if g.a.plate > 0.0 { return; }
    if bare(g) { return; }
    g.tense = g.combat > 0.0;
    g.a.burst = 0;
    if is_boar(g) {
        g.slip = false;
        g.a.stage = 0;
        g.a.empty = g.guns[0].ammo == 0;
        g.reload = SHELL_RAISE;
        return;
    }
    // under fire every reload is a rough one, and never the same one twice in a row
    g.slip = g.tense || rand::gen_range(0.0, 1.0) < 0.05;
    g.a.variant = (g.a.variant + rand::gen_range(1, 5)) % 5;
    g.a.pace = rand::gen_range(-0.08, 0.14) - if g.tense { 0.06 } else { 0.0 };
    g.reload = reload_time(g);
}

fn draw_rifle(r: &Rifle, g: &Game, shift: Vec3, look: &Look) {
    let (at, fwd, up, right, size) = gun_pose(g);
    draw_model(r, shift, at, fwd, up, right, size, look);
}

// a lighter copy of a weapon for enemies: nearby points are merged
fn simplify(r: &Rifle, cell: f32) -> Rifle {
    let key = |v: &[f32; 6]| [(v[0] / cell).round() as i32, (v[1] / cell).round() as i32, (v[2] / cell).round() as i32];
    let mut data = Vec::new();
    for t in r.data.chunks_exact(3) {
        let (a, b, c) = (key(&t[0]), key(&t[1]), key(&t[2]));
        if a == b || b == c || a == c { continue; }
        for v in t {
            let k = key(v);
            data.push([k[0] as f32 * cell, k[1] as f32 * cell, k[2] as f32 * cell, v[3], v[4], v[5]]);
        }
    }
    upload(data, r.texture.clone())
}

fn draw_model(r: &Rifle, shift: Vec3, at: Vec3, fwd: Vec3, up: Vec3, right: Vec3, size: f32, look: &Look) {
    let origin = at + (fwd * shift.x + up * shift.y + right * shift.z) * size;
    let model = Mat4::from_cols((fwd * size).extend(0.0), (up * size).extend(0.0), (right * size).extend(0.0),
        origin.extend(1.0));
    let uniforms = GunUniforms {
        projection: look.projection.to_cols_array(), model: model.to_cols_array(), eye: look.eye.to_array(),
        flash: look.flash.to_array(), mask: look.mask, heat: look.heat, fog: look.fog.to_array(), torch: look.torch.to_array(),
    };
    let mut bindings = r.bindings.clone();
    bindings.images.push(look.shadows.raw_miniquad_id());

    // SAFETY: called from the render thread while a frame is being drawn
    let mut gl = unsafe { get_internal_gl() };
    // draw what macroquad has queued first, so the order stays the same
    gl.flush();
    let pass = gl.quad_gl.get_active_render_pass();
    let ctx = gl.quad_context;
    match pass {
        Some(pass) => ctx.begin_pass(Some(pass), PassAction::Nothing),
        None => ctx.begin_default_pass(PassAction::Nothing),
    }
    ctx.apply_pipeline(&look.pipeline);
    ctx.apply_bindings(&bindings);
    ctx.apply_uniforms(UniformsSource::table(&uniforms));
    ctx.draw(0, r.count, 1);
    ctx.end_render_pass();
}

#[derive(Clone, Copy, PartialEq)]
enum State { Loadout, Menu, Maps, Settings, Paused, Play, Won, Lost }

struct Gun { name: &'static str, mag: u32, ammo: u32, damage: i32, delay: f32, range: f32, auto: bool, reserve: u32 }

// a health or ammo crate; wait counts down until it comes back
struct Pickup { pos: Vec3, health: bool, wait: f32 }

struct Chip { pos: Vec3, vel: Vec3, life: f32, color: Color }

#[derive(Clone, Copy, PartialEq)]
enum Mode { Patrol, ToCover, Hide, Peek, Search }

struct Bot { pos: Vec3, hp: i32, yaw: f32, mode: Mode, timer: f32, goal: Vec3, field: Vec<u16>,
    cover: Vec3, last: Vec3, home: Vec3, roam: f32, react: f32, cool: f32, burst: u32, ammo: u32,
    crouch: f32, walk: f32, moving: f32, flinch: f32, flash: f32, dive: f32, dive_dir: Vec3,
    vault: Option<Vault>, lift: f32, weapon: usize }

struct Corpse { pos: Vec3, yaw: f32, t: f32, knifed: bool }

// every sound, in the same order as the file list in load_sounds
#[derive(Clone, Copy)]
enum Sfx { Rifle, Pistol, Enemy, Ricochet, Step, MagOut, MagIn, Bolt, Draw, Slash, Dive, Hit, Headshot, Hurt, Hover, Click, Grunt, Death, Heartbeat, Pant, Eerie }

async fn load_sounds() -> Vec<Vec<Sound>> {
    let groups: [&[&str]; 21] = [
        &["rifle", "rifle2", "rifle3"], &["pistol", "pistol2", "pistol3"], &["enemy", "enemy2", "enemy3"], &["ricochet1", "ricochet2", "ricochet3"],
        &["step1", "step2", "step3", "step4"], &["mag_out"], &["mag_in"], &["bolt"], &["draw"],
        &["slash"], &["dive"], &["hit"], &["headshot"], &["hurt", "hurt2", "hurt3"], &["ui_hover"], &["ui_click"], &["grunt1", "grunt2", "grunt3"], &["death1", "death2", "death3"],
        &["heartbeat"],
        &["pant"],
        &["creak", "drip", "clang"],
    ];
    let mut all = Vec::new();
    for names in groups {
        let mut set = Vec::new();
        for name in names {
            if let Ok(sound) = load_sound(&format!("assets/sounds/{name}.wav")).await {
                set.push(sound);
            }
        }
        all.push(set);
    }
    all
}

fn play_queued(sounds: &[Vec<Sound>], queue: &mut Vec<(Sfx, f32)>, muted: bool, master: f32) {
    for (sfx, volume) in queue.drain(..) {
        let set = &sounds[sfx as usize];
        if muted || set.is_empty() { continue; }
        // pick a random take so repeats don't sound robotic
        let take = &set[rand::gen_range(0, set.len())];
        play_sound(take, PlaySoundParams { looped: false, volume: volume * master });
    }
}

// how far a missed bullet travels before it strikes an obstacle, the floor or the outer wall
fn surface_dist(o: Vec3, d: Vec3, boxes: &[(Vec3, Vec3)]) -> f32 {
    let mut best = wall_dist(o, d, boxes);
    if d.y < 0.0 { best = best.min(o.y / -d.y); }
    if o.y > DECK && d.y < 0.0 { best = best.min((o.y - DECK) / -d.y); }
    if d.x != 0.0 { best = best.min((half() * d.x.signum() - o.x) / d.x); }
    if d.z != 0.0 { best = best.min((half() * d.z.signum() - o.z) / d.z); }
    best
}

struct Game { plates: u32, armor: i32, pos: Vec3, yaw: f32, pitch: f32, hp: i32, kills: u32, guns: [Gun; 3], held: usize,
    cool: f32, reload: f32, kick: f32, hurt: f32, bots: Vec<Bot>, wave: u32, headshot: f32, a: Anim, casings: Vec<Casing>,
    field: Vec<u16>, repath: f32, sfx: Vec<(Sfx, f32)>,
    combat: f32, tense: bool, slip: bool,
    vault: Option<Vault>,
    hitmark: f32, killmark: bool, note: &'static str, note_time: f32, blows: Vec<(Vec3, f32)>, pickups: Vec<Pickup>, chips: Vec<Chip>,
    thermal: bool, cine: f32, clock: f32, armed: bool, done: bool, spawn_in: f32, mission: u32, stage: u32, hold: f32, corpses: Vec<Corpse>, tracers: Vec<(Vec3, Vec3, f32)>, props: Vec<(Vec3, bool)>, boom: (Vec3, f32), torch: bool, gear: Vec<(Vec3, &'static str)>, eerie: f32 }

// the chosen loadout
static PRIMARY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SECONDARY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
// experimental body-camera style handling; off unless switched on under Advanced
static REALISTIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn realistic() -> bool { REALISTIC.load(std::sync::atomic::Ordering::Relaxed) }

const TAKE_TIME: f32 = 1.2;

// the takedown dagger: (progress, offset, yaw/pitch/roll) - wind up, drive in, twist, rip out
fn takedown_pose(p: f32) -> (Vec3, Vec3) {
    let keys = [(0.0, vec3(0.0, 0.0, 0.0), vec3(0.0, 0.0, 0.0)),
        (0.2, vec3(0.05, 0.05, -0.07), vec3(0.25, 0.25, -0.5)),
        (0.3, vec3(-0.11, 0.035, 0.12), vec3(-0.55, -0.7, 0.4)),
        (0.62, vec3(-0.11, 0.02, 0.11), vec3(-0.55, -0.75, 1.3)),
        (0.78, vec3(0.09, -0.02, -0.03), vec3(0.55, -0.2, 0.2)),
        (1.0, vec3(0.0, 0.0, 0.0), vec3(0.0, 0.0, 0.0))];
    for w in keys.windows(2) {
        if p <= w[1].0 {
            let t = ease((p - w[0].0) / (w[1].0 - w[0].0));
            return (w[0].1.lerp(w[1].1, t), w[0].2.lerp(w[1].2, t));
        }
    }
    (Vec3::ZERO, Vec3::ZERO)
}

// reload by clicking on an empty gun; switched in Settings
static AUTO_RELOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
fn auto_reload() -> bool { AUTO_RELOAD.load(std::sync::atomic::Ordering::Relaxed) }
// which of the six guns a slot holds: 0..3 primaries, 4..5 pistols
fn weapon_id(held: usize) -> usize {
    if held == 0 { picked(&PRIMARY) } else { 4 + picked(&SECONDARY) }
}

#[derive(Clone, Copy, PartialEq)]
enum Fire { Auto, Burst, Semi }

impl Fire {
    fn name(self) -> &'static str {
        match self { Fire::Auto => "AUTO", Fire::Burst => "BURST", Fire::Semi => "SEMI" }
    }
}

// the modes each gun has, its usual one first
fn fire_modes(held: usize) -> &'static [Fire] {
    use Fire::*;
    if held > 1 { return &[Semi]; }
    match weapon_id(held) {
        0 | 1 => &[Auto, Burst, Semi], // AR-9, Viper
        4 => &[Semi, Burst, Auto],     // Wraith
        _ => &[Semi],                  // Longbow, Boar, Kestrel
    }
}

// the chosen mode of every gun, kept between rounds
static MODES: [std::sync::atomic::AtomicUsize; 6] = [const { std::sync::atomic::AtomicUsize::new(0) }; 6];

fn fire_mode(held: usize) -> Fire {
    let modes = fire_modes(held);
    if held > 1 { modes[0] } else { modes[picked(&MODES[weapon_id(held)]) % modes.len()] }
}

// how many quick shots before the barrel smokes: small, weak guns need more
fn smoke_shots(held: usize) -> f32 {
    [8.0, 13.0, 4.0, 3.0, 11.0, 5.0][weapon_id(held)]
}

fn picked(slot: &std::sync::atomic::AtomicUsize) -> usize { slot.load(std::sync::atomic::Ordering::Relaxed) }

fn primary(i: usize) -> Gun {
    match i {
        1 => Gun { name: "VIPER SMG", mag: 35, ammo: 35, damage: 18, delay: 0.07, range: 45.0, auto: true, reserve: 140 },
        2 => Gun { name: "LONGBOW DMR", mag: 8, ammo: 8, damage: 75, delay: 0.55, range: 80.0, auto: false, reserve: 40 },
        3 => Gun { name: "BOAR-12", mag: 6, ammo: 6, damage: 100, delay: 0.8, range: 14.0, auto: false, reserve: 30 },
        _ => Gun { name: "VEKTOR AR-9", mag: 30, ammo: 30, damage: 25, delay: 0.1, range: 80.0, auto: true, reserve: 90 },
    }
}

fn secondary(i: usize) -> Gun {
    match i {
        1 => Gun { name: "KESTREL .50", mag: 7, ammo: 7, damage: 60, delay: 0.35, range: 50.0, auto: false, reserve: 35 },
        _ => Gun { name: "WRAITH P-9", mag: 15, ammo: 15, damage: 34, delay: 0.11, range: 50.0, auto: false, reserve: 45 },
    }
}

fn guns() -> [Gun; 3] {
    [
        primary(picked(&PRIMARY)),
        secondary(picked(&SECONDARY)),
        Gun { name: "FROSTFANG", mag: 0, ammo: 0, damage: 100, delay: 0.5, range: 2.4, auto: false, reserve: 0 },
    ]
}

// textures are generated in code: speckled base, darker seams
fn texture(base: Color, seam: usize) -> Texture2D {
    const N: usize = 256;
    let seam = seam * 4;
    let mut px = Vec::with_capacity(N * N * 4);
    for y in 0..N {
        for x in 0..N {
            // smooth panels: a thin dark joint with a light bevel beside it
            let edge = (x % seam).min(y % seam);
            let mut k = 1.04 - 0.08 * (y % seam) as f32 / seam as f32;
            if edge < 2 { k *= 0.7; } else if edge < 5 { k *= 1.1; }
            for v in [base.r, base.g, base.b] {
                px.push((v * k * 255.0).min(255.0) as u8);
            }
            px.push(255);
        }
    }
    let t = Texture2D::from_rgba8(N as u16, N as u16, &px);
    t.set_filter(FilterMode::Linear);
    t
}

// darkens the corners of the screen, like a camera lens
fn vignette_texture() -> Texture2D {
    let mut px = Vec::with_capacity(128 * 128 * 4);
    for y in 0..128 {
        for x in 0..128 {
            let d = vec2(x as f32 / 63.5 - 1.0, y as f32 / 63.5 - 1.0).length();
            let a = ((d - 0.6) / 0.8).clamp(0.0, 1.0);
            px.extend([12, 8, 8, (a * a * 170.0) as u8]);
        }
    }
    let t = Texture2D::from_rgba8(128, 128, &px);
    t.set_filter(FilterMode::Linear);
    t
}

// red screen edges that throb with the heartbeat when you are nearly dead
fn danger_texture() -> Texture2D {
    let mut px = Vec::with_capacity(128 * 128 * 4);
    for y in 0..128 {
        for x in 0..128 {
            let d = vec2(x as f32 / 63.5 - 1.0, y as f32 / 63.5 - 1.0).length();
            let a = ((d - 0.45) / 0.8).clamp(0.0, 1.0);
            px.extend([150, 8, 8, (a * 230.0) as u8]);
        }
    }
    let t = Texture2D::from_rgba8(128, 128, &px);
    t.set_filter(FilterMode::Linear);
    t
}

// strength of the "lub-dub" at this many seconds into a beat, matching heartbeat.wav
fn throb(t: f32) -> f32 {
    let bump = |at: f32| (-((t - at) / 0.07).powi(2)).exp();
    (bump(0.04) + 0.65 * bump(0.27)).min(1.0)
}

// (x, z, width, height, depth): crates, low cover you can dive behind, containers and pillars
fn crates() -> Vec<(Vec3, Vec3)> {
    [
        (-8.0, -6.0, 3.0, 2.5, 3.0), (7.0, -9.0, 3.0, 2.5, 3.0), (0.0, 0.0, 3.0, 2.5, 3.0),
        (-11.0, 8.0, 3.0, 2.5, 3.0), (10.0, 6.0, 3.0, 2.5, 3.0), (3.0, 11.0, 3.0, 2.5, 3.0),
        (-3.0, -13.0, 3.0, 2.5, 3.0),
        (-4.0, 6.0, 4.0, 1.1, 0.8), (5.0, 2.0, 0.8, 1.1, 4.0), (-6.0, 1.0, 0.8, 1.1, 3.5),
        (8.0, -2.0, 4.0, 1.1, 0.8), (0.0, -7.0, 5.0, 1.1, 0.8),
        (-15.0, -1.0, 2.0, 3.0, 6.0), (15.0, -3.0, 2.0, 3.0, 6.0),
        (-12.0, -11.0, 1.2, 4.0, 1.2), (13.0, -12.0, 1.2, 4.0, 1.2), (14.0, 13.0, 1.2, 4.0, 1.2),
        (-5.0, 13.0, 1.5, 1.5, 1.5), (-16.0, 14.0, 2.0, 1.5, 2.0),
    ]
        .iter()
        .map(|&(x, z, w, h, d)| (vec3(x, h / 2.0, z), vec3(w, h, d)))
        .collect()
}

fn blocked(p: Vec3, boxes: &[(Vec3, Vec3)]) -> bool {
    p.x.abs() > half() - 0.5 || p.z.abs() > half() - 0.5 || boxes.iter().any(|(c, s)| {
        (p.x - c.x).abs() < s.x / 2.0 + 0.4 && (p.z - c.z).abs() < s.z / 2.0 + 0.4
    })
}

// an obstacle low enough to vault, right in front of you, with clear ground on the far side
fn find_vault(pos: Vec3, dir: Vec3, boxes: &[(Vec3, Vec3)]) -> Option<(Vec3, f32)> {
    let inside = |p: Vec3, c: Vec3, s: Vec3| (p.x - c.x).abs() < s.x / 2.0 + 0.4 && (p.z - c.z).abs() < s.z / 2.0 + 0.4;
    let tall = |p: Vec3| boxes.iter().any(|(c, s)| s.y > 1.5 && inside(p, *c, *s));
    // the first thing within reach
    let (near, top) = (1..=10).find_map(|i| {
        let d = i as f32 * 0.1;
        let p = pos + dir * d;
        boxes.iter().find(|(c, s)| inside(p, *c, *s)).map(|(_, s)| (d, s.y))
    })?;
    if top > 1.5 { return None; }
    // walk forward to the first clear spot beyond it
    for i in 1..=35 {
        let d = near + i as f32 * 0.1;
        let p = pos + dir * d;
        if tall(p) { return None; }
        if !blocked(p, boxes) {
            let further = p + dir * 0.25;
            return Some((if blocked(further, boxes) { p } else { further }, top));
        }
    }
    None
}

// a vault in progress
struct Vault { from: Vec3, to: Vec3, top: f32, t: f32, time: f32 }

// move one axis at a time so you slide along walls
fn slide(p: &mut Vec3, step: Vec3, boxes: &[(Vec3, Vec3)]) {
    for part in [vec3(step.x, 0.0, 0.0), vec3(0.0, 0.0, step.z)] {
        if !barred(*p, *p + part, boxes) {
            *p += part;
            if p.y > 1.0 { p.y = EYE + storey(*p); }
        }
    }
}

// distance along the ray to a box, if it hits
fn ray_box(o: Vec3, d: Vec3, c: Vec3, s: Vec3) -> Option<f32> {
    let inv = vec3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
    let a = (c - s / 2.0 - o) * inv;
    let b = (c + s / 2.0 - o) * inv;
    let near = a.min(b).max_element();
    let far = a.max(b).min_element();
    if far >= near.max(0.0) { Some(near.max(0.0)) } else { None }
}

fn wall_dist(o: Vec3, d: Vec3, boxes: &[(Vec3, Vec3)]) -> f32 {
    boxes.iter().filter_map(|(c, s)| ray_box(o, d, *c, *s)).fold(f32::MAX, f32::min)
}

fn soldier(pos: Vec3, roam: f32) -> Bot {
    Bot { pos, hp: 100, yaw: std::f32::consts::FRAC_PI_2, mode: Mode::Patrol, timer: rand::gen_range(0.2, 2.0),
        goal: pos, field: Vec::new(), cover: pos, last: pos, home: pos, roam, react: 0.0, cool: 0.0,
        burst: 0, ammo: 30, crouch: 0.0, walk: 0.0, moving: 0.0, flinch: 0.0, flash: 0.0, dive: 0.0,
        dive_dir: Vec3::ZERO, vault: None, lift: 0.0, weapon: 0 }
}

fn spawn_bots(count: u32) -> Vec<Bot> {
    (0..count).map(|i| soldier(vec3(-16.0 + i as f32 * 3.2, 0.0, -17.0), 22.0)).collect()
}

const INTEL: Vec3 = vec3(8.0, 0.0, -16.0);
const EXIT: Vec3 = vec3(0.0, 0.0, 17.0);

// the blackout building as (west, north, east, south) edges: outer walls, rooms, then low cover
const HOUSE: [(f32, f32, f32, f32); 24] = [
    (-15.0, -15.0, 15.0, -14.0), (-15.0, -14.0, -14.0, 12.0), (14.0, -14.0, 15.0, 12.0),
    (-15.0, 12.0, -2.0, 13.0), (2.0, 12.0, 15.0, 13.0),
    (-3.0, -6.0, -2.0, -2.0), (-3.0, 1.0, -2.0, 7.0), (-3.0, 10.0, -2.0, 12.0),
    (2.0, -6.0, 3.0, 0.0), (2.0, 3.0, 3.0, 8.0), (2.0, 11.0, 3.0, 12.0),
    (-14.0, 3.0, -3.0, 4.0), (3.0, 3.0, 14.0, 4.0),
    (-14.0, -7.0, -10.0, -6.0), (-7.0, -7.0, -2.0, -6.0), (2.0, -7.0, 7.0, -6.0), (10.0, -7.0, 14.0, -6.0),
    (-1.0, -14.0, 0.0, -10.0),
    (-9.0, -1.0, -7.0, 0.0), (8.0, -2.0, 10.0, -1.0), (-8.0, 8.0, -6.0, 9.0), (7.0, 7.0, 9.0, 8.0),
    (-6.0, -11.0, -4.0, -10.0), (5.0, -11.0, 7.0, -10.0),
];

// tall furniture against the walls: (west, north, east, south, height, kind) 0 shelf, 1 lockers
const FITTINGS: [(f32, f32, f32, f32, f32, u8); 9] = [
    (-14.0, 5.0, -13.0, 8.0, 2.4, 0), (-14.0, -5.0, -13.0, -2.0, 2.0, 1), (-6.0, -6.0, -4.0, -5.0, 2.4, 0),
    (13.0, -5.0, 14.0, -1.0, 2.0, 1), (4.0, -6.0, 6.0, -5.0, 2.4, 0), (13.0, 5.0, 14.0, 9.0, 2.4, 0),
    (-14.0, -11.0, -13.0, -8.0, 2.4, 0), (13.0, -11.0, 14.0, -8.0, 2.0, 1), (6.0, -14.0, 9.0, -13.0, 2.4, 0),
];

// the entry cage in front of the door, with a gap in its south side
const CAGE: [(f32, f32, f32, f32); 4] = [
    (-3.1, 13.0, -2.9, 17.0), (2.9, 13.0, 3.1, 17.0), (-3.1, 16.9, -1.2, 17.1), (1.2, 16.9, 3.1, 17.1),
];

// no weapons in the blackout until you find the case
fn bare(g: &Game) -> bool { g.mission == 4 && !g.armed }

const GEAR: [(f32, f32, &str); 7] = [(0.0, -10.0, "ARMOR PLATES"), (0.0, 10.0, "WEAPONS"), (-12.0, -12.5, "HARD DRIVE"), (12.0, -12.5, "NIGHT OPS PACK"),
    (-11.5, -3.5, "AMMO POUCH"), (-12.0, 10.0, "PLATE CARRIER"), (11.5, 10.5, "MEDKIT")];

fn near_gear(g: &Game) -> Option<usize> {
    g.gear.iter().position(|(at, _)| vec2(at.x - g.pos.x, at.z - g.pos.z).length() < 1.8
        && (at.y - (g.pos.y - EYE)).abs() < 1.5)
}

fn slab(x0: f32, z0: f32, x1: f32, z1: f32, h: f32) -> (Vec3, Vec3) {
    (vec3((x0 + x1) / 2.0, h / 2.0, (z0 + z1) / 2.0), vec3(x1 - x0, h, z1 - z0))
}

const TREES: [(f32, f32); 14] = [(-24.0, -22.0), (-19.0, -12.0), (-23.0, -3.0), (-20.0, 9.0), (-24.0, 19.0), (-11.0, 22.0),
    (11.0, 23.0), (23.0, 18.0), (22.0, 6.0), (24.0, -7.0), (20.0, -23.0), (8.0, -20.0), (-9.0, -23.0), (-14.0, -19.0)];
const SHEDS: [(f32, f32); 3] = [(-21.0, 15.0), (22.0, -13.0), (-6.0, -19.0)];

// 18 walls, 6 desks, then the fittings and the cage
fn house() -> Vec<(Vec3, Vec3)> {
    HOUSE.iter().enumerate().map(|(i, &(x0, z0, x1, z1))| slab(x0, z0, x1, z1, if i < 18 { 3.2 } else { 1.0 }))
        .chain(FITTINGS.iter().map(|&(x0, z0, x1, z1, h, _)| slab(x0, z0, x1, z1, h)))
        .chain(CAGE.iter().map(|&(x0, z0, x1, z1)| slab(x0, z0, x1, z1, 2.8)))
        .chain(TREES.iter().map(|&(x, z)| slab(x - 0.3, z - 0.3, x + 0.3, z + 0.3, 3.0)))
        .chain(SHEDS.iter().map(|&(x, z)| slab(x - 2.0, z - 1.0, x + 2.0, z + 1.0, 2.2)))
        .collect()
}

fn house_level(boxes: &[(Vec3, Vec3)], tex: &[Texture2D; 3]) -> Vec<Mesh> {
    // long walls are cut up so the texture isn't stretched
    let mut pieces = Vec::new();
    for (c, size) in &boxes[..18] {
        let (nx, nz) = ((size.x / 3.0).ceil() as usize, (size.z / 3.0).ceil() as usize);
        let part = vec3(size.x / nx as f32, size.y, size.z / nz as f32);
        for i in 0..nx {
            for j in 0..nz {
                let corner = *c - vec3(size.x, 0.0, size.z) / 2.0;
                pieces.push((corner + vec3((i as f32 + 0.5) * part.x, 0.0, (j as f32 + 0.5) * part.z), part));
            }
        }
    }
    let mut out = level(&pieces, tex, 7);
    let mut block = |x: f32, y: f32, z: f32, w: f32, h: f32, d: f32, color: Color| {
        out.push(cube(vec3(x, y, z), vec3(w, h, d), color, None));
    };
    let (wood, metal, dark, trim) = (rgb(150, 112, 78), rgb(104, 122, 134), rgb(34, 38, 46), rgb(188, 184, 172));
    // ceiling
    for i in 0..6 {
        for j in 0..7 {
            block(-12.5 + i as f32 * 5.0, 3.25, -13.0 + j as f32 * 4.0, 5.0, 0.1, 4.0, rgb(92, 96, 108));
        }
    }
    // upper storey with windows, and a parapet
    for (x, z, w, d) in [(0.0, 12.5, 30.0, 1.0), (0.0, -14.5, 30.0, 1.0), (-14.5, -1.0, 1.0, 26.0), (14.5, -10.0, 1.0, 8.0), (14.5, 5.0, 1.0, 14.0)] {
        block(x, 4.8, z, w, 3.0, d, rgb(120, 106, 100));
        block(x, 6.4, z, w + 0.3, 0.3, d + 0.3, trim);
        block(x, 3.35, z, w + 0.2, 0.2, d + 0.2, trim);
    }
    for i in 0..9 {
        let x = -12.0 + i as f32 * 3.0;
        block(x, 4.9, 13.02, 1.4, 1.5, 0.05, trim);
        block(x, 4.9, 13.05, 1.2, 1.3, 0.05, rgb(30, 44, 70));
        block(x, 4.9, 13.09, 0.08, 1.3, 0.02, trim);
    }
    // a frame and a lintel over every doorway: (x, z, width, depth)
    for (x, z, w, d) in [(0.0, 12.5, 4.0, 1.0), (-2.5, -0.5, 1.0, 3.0), (-2.5, 8.5, 1.0, 3.0), (2.5, 1.5, 1.0, 3.0),
        (2.5, 9.5, 1.0, 3.0), (-8.5, -6.5, 3.0, 1.0), (8.5, -6.5, 3.0, 1.0)] {
        block(x, 2.85, z, w, 0.7, d, rgb(120, 106, 100));
        let (dx, dz) = if w >= d { (w / 2.0 - 0.06, 0.0) } else { (0.0, d / 2.0 - 0.06) };
        for side in [-1.0, 1.0] {
            block(x + dx * side, 1.25, z + dz * side, if dx > 0.0 { 0.14 } else { w + 0.08 }, 2.5,
                if dx > 0.0 { d + 0.08 } else { 0.14 }, wood);
        }
    }
    // desks with a monitor and drawers
    for (c, size) in &boxes[18..24] {
        block(c.x, 0.96, c.z, size.x, 0.08, size.z, wood);
        block(c.x - size.x / 2.0 + 0.25, 0.46, c.z, 0.4, 0.92, size.z - 0.1, metal);
        block(c.x + size.x / 2.0 - 0.08, 0.46, c.z, 0.08, 0.92, size.z - 0.1, metal);
        block(c.x, 1.3, c.z, 0.6, 0.4, 0.06, dark);
        block(c.x, 1.05, c.z, 0.08, 0.12, 0.08, dark);
    }
    for &(x0, z0, x1, z1, h, kind) in &FITTINGS {
        let (cx, cz, w, d) = ((x0 + x1) / 2.0, (z0 + z1) / 2.0, x1 - x0, z1 - z0);
        let long = w.max(d);
        if kind == 0 {
            // open shelving with boxes on it
            for y in [0.15, 0.9, 1.65, 2.35] { block(cx, y, cz, w, 0.06, d, metal); }
            for (x, z) in [(x0 + 0.05, z0 + 0.05), (x1 - 0.05, z0 + 0.05), (x0 + 0.05, z1 - 0.05), (x1 - 0.05, z1 - 0.05)] {
                block(x, 1.2, z, 0.08, 2.4, 0.08, dark);
            }
            for i in 0..(long * 4.0) as usize / 2 {
                let along = -long / 2.0 + 0.35 + (i % (long as usize).max(1)) as f32;
                let y = [0.38, 1.13, 1.88][i % 3];
                let (x, z) = if w > d { (cx + along, cz) } else { (cx, cz + along) };
                block(x, y, z, 0.55, 0.4, 0.55, if i % 2 == 0 { wood } else { rgb(98, 110, 76) });
            }
        } else {
            block(cx, h / 2.0, cz, w, h, d, metal);
            // door seams and handles on the side facing the room
            for i in 0..(long * 2.0) as usize {
                let along = -long / 2.0 + 0.5 * i as f32;
                let face = if cx < 0.0 { x1 + 0.01 } else { x0 - 0.01 };
                block(face, h / 2.0, cz + along, 0.02, h - 0.1, 0.03, dark);
                block(face, 1.1, cz + along + 0.38, 0.04, 0.16, 0.04, trim);
            }
        }
    }
    // the cage: posts, bars, rails and its gate swung open
    let bar = rgb(160, 164, 170);
    for i in 0..=16 {
        let z = 13.0 + i as f32 * 0.25;
        for x in [-3.0, 3.0] { block(x, 1.4, z, 0.04, 2.8, 0.04, bar); }
    }
    for i in 0..=7 {
        for side in [-1.0, 1.0] {
            block(side * (1.2 + i as f32 * 0.257), 1.4, 17.0, 0.04, 2.8, 0.04, bar);
            block(side * 1.2, 1.3, 17.05 + i as f32 * 0.14, 0.04, 2.6, 0.04, bar);
        }
    }
    for y in [0.1, 1.4, 2.8] {
        for side in [-1.0, 1.0] {
            block(side * 3.0, y, 15.0, 0.08, 0.08, 4.0, dark);
            block(side * 2.1, y, 17.0, 1.8, 0.08, 0.08, dark);
            block(side * 1.2, y.min(2.6), 17.54, 0.08, 0.08, 1.05, dark);
        }
    }
    for i in 0..=12 {
        block(-3.0 + i as f32 * 0.5, 2.82, 15.0, 0.04, 0.04, 4.0, bar);
    }
    for &(x, z) in &TREES { pine(&mut out, vec3(x, 0.0, z)); }
    for &(x, z) in &SHEDS { out.push(cube(vec3(x, 1.1, z), vec3(4.0, 2.2, 2.0), rgb(104, 122, 134), None)); }
    // upper floor, stairs up the east side and the landing
    let plank = rgb(150, 112, 78);
    out.push(cube(vec3(0.0, 3.33, -1.0), vec3(28.0, 0.04, 26.0), plank, None));
    out.push(cube(vec3(15.7, 3.3, -4.0), vec3(3.4, 0.1, 4.0), plank, None));
    for i in 0..16 {
        let h = (i as f32 + 1.0) / 16.0 * DECK;
        out.push(cube(vec3(16.7, h - 0.1, 10.0 - (i as f32 + 0.5) * 0.75), vec3(2.6, 0.2, 0.75), rgb(188, 184, 172), None));
    }
    for i in 0..48 {
        let angle = i as f32 / 48.0 * std::f32::consts::TAU;
        let far = 30.0 + (i * 7 % 5) as f32 * 1.6;
        pine(&mut out, vec3(angle.cos() * far, 0.0, angle.sin() * far));
    }
    out
}

// mission 0 is the wave fight, mission 1 the short intel raid, mission 2 training, mission 4 the blackout
fn start(mission: u32) -> Game {
    let mut g = new_game();
    g.mission = mission;
    if mission == 2 {
        g.bots = dummies();
        g.props = training_props();
        g.pickups = [(-9.0, 12.0, true), (9.0, 12.0, false)].iter()
            .map(|&(x, z, health)| Pickup { pos: vec3(x, 0.0, z), health, wait: 0.0 }).collect();
    }
    if mission == 1 {
        g.bots = [(8.0, -13.0), (-9.0, -9.0), (12.0, -6.0), (-3.0, -16.0)]
            .iter().map(|&(x, z)| soldier(vec3(x, 0.0, z), 5.0)).collect();
    }
    if mission == 4 {
        ARENA.store(28, std::sync::atomic::Ordering::Relaxed);
        g.bots = [(-22.0, 0.0), (22.0, -18.0), (0.0, -21.0), (-10.0, -3.0), (-8.0, 6.0), (9.0, -3.0), (10.0, 10.0), (-8.0, -11.0), (8.0, -12.0), (0.0, -4.0)]
            .iter().map(|&(x, z)| {
                let mut b = soldier(vec3(x, 0.0, z), 4.0);
                b.yaw = rand::gen_range(0.0, std::f32::consts::TAU);
                b
            }).collect();
        g.props = Vec::new();
        g.gear = GEAR.iter().map(|&(x, z, name)| (vec3(x, if name == "ARMOR PLATES" { DECK } else { 0.0 }, z), name)).collect();
        g.pos = vec3(0.0, EYE, 19.0);
        g.pickups = [(-4.0, -12.0, true), (4.0, -12.0, false)].iter()
            .map(|&(x, z, health)| Pickup { pos: vec3(x, 0.0, z), health, wait: 0.0 }).collect();
    }
    g
}

fn set_goal(b: &mut Bot, goal: Vec3, boxes: &[(Vec3, Vec3)]) {
    b.goal = goal;
    b.field = flow_field(goal, boxes);
}

// walk, or vault, toward the goal; true on arrival
fn advance(b: &mut Bot, speed: f32, boxes: &[(Vec3, Vec3)], dt: f32) -> bool {
    let to = vec3(b.goal.x - b.pos.x, 0.0, b.goal.z - b.pos.z);
    if to.length() < 0.4 { return true; }
    let straight = to.normalize();
    let clear = (1..=12).all(|k| !blocked(b.pos + to * (k as f32 / 12.0), boxes));
    if !clear {
        if let Some((land, top)) = find_vault(b.pos, straight, boxes) {
            if b.pos.distance(land) < to.length() {
                b.vault = Some(Vault { from: b.pos, to: land, top, t: 0.0, time: 0.75 });
                return false;
            }
        }
    }
    let dir = if clear { straight } else { route(&b.field, b.pos) };
    slide(&mut b.pos, dir * speed * dt, boxes);
    b.moving = 1.0;
    b.walk += speed * dt * 2.6;
    b.yaw = dir.z.atan2(dir.x);
    false
}

// a free spot beside an obstacle where a crouching soldier is hidden
fn cover_spot(from: Vec3, threat: Vec3, boxes: &[(Vec3, Vec3)], taken: &[Vec3]) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    for (c, size) in boxes {
        for side in [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z] {
            let spot = vec3(c.x, 0.0, c.z) + side * (vec3(size.x, 0.0, size.z) / 2.0 + Vec3::splat(0.65));
            let far = spot.distance(vec3(threat.x, 0.0, threat.z));
            if blocked(spot, boxes) || far < 6.0 || far > 22.0 || taken.iter().any(|t| t.distance(spot) < 2.0)
                || can_see(spot + vec3(0.0, 0.9, 0.0), threat, boxes) { continue; }
            let cost = from.distance(spot) + (far - 12.0).abs() * 0.4 + rand::gen_range(0.0, 3.0);
            if best.map_or(true, |(low, _)| cost < low) { best = Some((cost, spot)); }
        }
    }
    best.map(|(_, spot)| spot)
}

fn pickups() -> Vec<Pickup> {
    [(-10.0, 0.0, true), (11.0, 0.0, true), (0.0, -16.0, true),
        (0.0, 5.0, false), (-14.0, -7.0, false), (12.0, 12.0, false)]
        .iter()
        .map(|&(x, z, health)| Pickup { pos: vec3(x, 0.0, z), health, wait: 0.0 })
        .collect()
}

// shootable things: true is a fuel barrel, false a wooden crate
fn props() -> Vec<(Vec3, bool)> {
    vec![(vec3(-9.0, 0.0, 2.0), true), (vec3(10.0, 0.0, -5.0), true), (vec3(3.0, 0.0, -15.0), true),
        (vec3(-2.0, 0.0, 4.0), false), (vec3(6.0, 0.0, 13.0), false), (vec3(-12.0, 0.0, -14.0), false)]
}

fn break_prop(g: &mut Game, i: usize) {
    let (at, barrel) = g.props.remove(i);
    let color = if barrel { rgb(255, 150, 60) } else { rgb(150, 108, 74) };
    for _ in 0..26 {
        let vel = vec3(rand::gen_range(-4.0, 4.0), rand::gen_range(1.0, 5.0), rand::gen_range(-4.0, 4.0));
        g.chips.push(Chip { pos: at + vec3(0.0, 0.6, 0.0), vel, life: rand::gen_range(0.5, 1.3), color });
    }
    if !barrel { g.sfx.push((Sfx::Ricochet, 0.8)); return; }
    g.boom = (at, 0.35);
    g.sfx.push((Sfx::Rifle, 1.0));
    g.sfx.push((Sfx::Dive, 1.0));
    let mut dead = Vec::new();
    g.bots.retain(|b| {
        let out = b.pos.distance(at) < 5.0;
        if out { dead.push(Corpse { pos: b.pos, yaw: b.yaw, t: 0.0, knifed: false }); }
        !out
    });
    g.kills += dead.len() as u32;
    if !dead.is_empty() { g.sfx.push((Sfx::Death, 1.0)); }
    g.corpses.extend(dead);
    if vec2(g.pos.x - at.x, g.pos.z - at.z).length() < 4.0 { g.hp -= 35; g.hurt = 0.35; }
    // barrels set each other off
    while let Some(j) = g.props.iter().position(|(p, b)| *b && p.distance(at) < 5.0) { break_prop(g, j); }
}

// gunfire brings every unaware guard looking
fn alert(g: &mut Game, boxes: &[(Vec3, Vec3)]) {
    let feet = vec3(g.pos.x, 0.0, g.pos.z);
    for b in g.bots.iter_mut() {
        if b.mode == Mode::Patrol && b.pos.distance(feet) < if g.mission == 4 { 14.0 } else { 30.0 } {
            b.mode = Mode::Search;
            b.last = feet;
            b.timer = 9.0;
            set_goal(b, feet, boxes);
        }
    }
}

// an unaware guard within reach, with you at his back
fn sneak_target(g: &Game) -> Option<usize> {
    if g.pos.y > EYE + 1.0 { return None; }
    if bare(g) { return None; }
    g.bots.iter().position(|b| {
        let to = g.pos - b.pos;
        b.mode == Mode::Patrol && vec2(to.x, to.z).length() < 2.2 && b.yaw.cos() * to.x + b.yaw.sin() * to.z < 0.0
    })
}

// the frozen forest: pine trunks, rocks and fallen logs (x, z, width, height, depth)
fn forest() -> Vec<(Vec3, Vec3)> {
    let mut out: Vec<(Vec3, Vec3)> = [(-16.0, -16.0), (-10.0, -15.0), (-7.0, -17.0), (3.0, -11.0), (12.0, -11.0),
        (16.0, -16.0), (-15.0, -10.0), (-5.0, -4.0), (4.0, -5.0), (16.0, -9.0), (-11.0, -3.0), (7.0, 1.0),
        (-7.0, 4.0), (3.0, 3.0), (15.0, 4.0), (-16.0, 5.0), (-10.0, 11.0), (6.0, 9.0), (-4.0, 12.0),
        (16.0, 15.0), (-15.0, 16.0), (9.0, 16.0)]
        .iter().map(|&(x, z)| (vec3(x, 2.5, z), vec3(0.8, 5.0, 0.8))).collect();
    for (x, z, w, h, d) in [(-2.0, -8.0, 2.0, 1.2, 1.5), (9.0, -8.0, 1.5, 1.4, 1.5), (-12.0, 7.0, 2.0, 1.1, 2.0),
        (11.0, 8.0, 1.8, 1.3, 1.5), (-2.0, 0.0, 1.6, 1.2, 1.6), (-8.0, -12.0, 4.0, 0.8, 0.8),
        (5.0, -2.0, 3.5, 0.8, 0.8), (-3.0, 7.0, 4.0, 0.8, 0.8), (2.0, 13.0, 3.0, 0.8, 0.8)] {
        out.push((vec3(x, h / 2.0, z), vec3(w, h, d)));
    }
    out
}

fn training_yard() -> Vec<(Vec3, Vec3)> {
    [(-6.0, 9.0, 4.0, 1.1, 0.8), (0.0, 6.0, 5.0, 1.1, 0.8), (6.0, 9.0, 4.0, 1.1, 0.8),
        (-12.0, 2.0, 3.0, 2.5, 3.0), (12.0, 2.0, 3.0, 2.5, 3.0), (-15.0, -8.0, 2.0, 3.0, 6.0),
        (12.0, -10.0, 1.2, 4.0, 1.2), (0.0, -4.0, 1.5, 1.5, 1.5)]
        .iter()
        .map(|&(x, z, w, h, d)| (vec3(x, h / 2.0, z), vec3(w, h, d)))
        .collect()
}

// practice targets have roam 0: they stand still and never fight back
fn dummies() -> Vec<Bot> {
    let mut out: Vec<Bot> = [-6.0, 0.0, 6.0].iter().map(|&x| soldier(vec3(x, 0.0, -10.0), 0.0)).collect();
    out[1].yaw = -std::f32::consts::FRAC_PI_2;
    out[1].weapon = 1;
    out[2].weapon = 2;
    out
}

fn training_props() -> Vec<(Vec3, bool)> {
    vec![(vec3(-10.0, 0.0, -3.0), true), (vec3(10.0, 0.0, -3.0), true),
        (vec3(-3.0, 0.0, 13.0), false), (vec3(3.0, 0.0, 13.0), false)]
}

fn cone(base: Vec3, radius: f32, height: f32, color: Color) -> Mesh {
    let mut vertices = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    for i in 0..10u16 {
        for (step, up) in [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)] {
            let a = (i as f32 + step) / 10.0 * std::f32::consts::TAU;
            let out = vec3(a.cos(), 0.0, a.sin());
            let n = (out * height + Vec3::Y * radius).normalize();
            let pos = base + out * radius * (1.0 - up) + Vec3::Y * height * up;
            let mut v = Vertex::new2(pos, vec2(0.0, 0.0), color);
            v.normal = vec4(n.x, n.y, n.z, 0.0);
            vertices.push(v);
        }
        indices.extend([i * 3, i * 3 + 1, i * 3 + 2]);
    }
    Mesh { vertices, indices, texture: None }
}

fn pine(out: &mut Vec<Mesh>, at: Vec3) {
    let green = rgb(46, 84, 66);
    for (y, r) in [(2.6, 2.0), (3.8, 1.55), (5.0, 1.1)] {
        out.push(cone(at + vec3(0.0, y, 0.0), r, 1.9, green));
        out.push(cone(at + vec3(0.0, y + 1.15, 0.0), r * 0.42, 0.78, rgb(235, 242, 250)));
    }
}

fn forest_level(boxes: &[(Vec3, Vec3)]) -> Vec<Mesh> {
    let mut out = Vec::new();
    for x in -7..7 {
        for z in -7..7 {
            let c = vec3(x as f32 * 4.0 + 2.0, -0.05, z as f32 * 4.0 + 2.0);
            out.push(cube(c, vec3(4.0, 0.1, 4.0), rgb(214, 224, 238), None));
        }
    }
    let bark = rgb(92, 66, 50);
    for (c, size) in boxes {
        if size.y > 3.0 {
            out.push(cube(*c, *size, bark, None));
            pine(&mut out, vec3(c.x, 0.0, c.z));
        } else {
            let tint = if size.y < 1.0 { bark } else { rgb(122, 128, 138) };
            out.push(cube(*c, *size, tint, None));
            out.push(cube(*c + vec3(0.0, size.y / 2.0, 0.0), vec3(size.x * 0.9, 0.08, size.z * 0.9), rgb(235, 242, 250), None));
        }
    }
    // a treeline beyond the edge instead of walls
    for i in -7..=7 {
        let a = i as f32 * 3.2;
        for at in [vec3(a, 0.0, -22.0), vec3(a, 0.0, 22.0), vec3(-22.0, 0.0, a), vec3(22.0, 0.0, a)] {
            out.push(cube(at + vec3(0.0, 2.0, 0.0), vec3(0.7, 4.0, 0.7), bark, None));
            pine(&mut out, at);
        }
    }
    out
}

// ---------- story mission (3): four stages with a checkpoint at each ----------
const CINE: f32 = 7.0;
const RELAY: Vec3 = vec3(0.0, 0.0, -17.0);
const DEFEND: f32 = 120.0;
const EVAC: f32 = 75.0;

const BRIEF: [[&str; 3]; 4] = [
    ["1. SILENT PINES", "Their radio relay is north of the treeline.", "Reach it. A quiet knife beats a loud rifle."],
    ["2. THE CHECKPOINT", "Three fuel barrels feed the whole outpost.", "Shoot all three. Make some noise."],
    ["3. THE DEPOT", "The launch codes are inside.", "Take them, then hold until the signal gets out."],
    ["4. WHITEOUT", "The storm is here and so are they.", "Reach the flare and survive until pickup. V sees through it."],
];

fn gate() -> Vec<(Vec3, Vec3)> {
    [(-11.0, -2.0, 14.0, 3.0, 1.0), (11.0, -2.0, 14.0, 3.0, 1.0),
        (-7.0, 8.0, 4.0, 1.1, 0.8), (7.0, 8.0, 4.0, 1.1, 0.8), (0.0, 3.0, 3.0, 1.1, 0.8),
        (-10.0, -9.0, 3.0, 2.5, 3.0), (8.0, -8.0, 3.0, 2.5, 3.0), (-3.0, -8.0, 1.5, 1.5, 1.5),
        (15.0, 6.0, 2.0, 3.0, 6.0), (-15.0, 6.0, 2.0, 3.0, 6.0)]
        .iter()
        .map(|&(x, z, w, h, d)| (vec3(x, h / 2.0, z), vec3(w, h, d)))
        .collect()
}

// flat pastel shapes with snow caps, no grime
fn clean_level(boxes: &[(Vec3, Vec3)]) -> Vec<Mesh> {
    let mut out = Vec::new();
    for x in -5..5 {
        for z in -5..5 {
            let c = vec3(x as f32 * 4.0 + 2.0, -0.05, z as f32 * 4.0 + 2.0);
            out.push(cube(c, vec3(4.0, 0.1, 4.0), rgb(222, 228, 242), None));
        }
    }
    for i in -5..5 {
        let a = i as f32 * 4.0 + 2.0;
        for side in [-HALF, HALF] {
            out.push(cube(vec3(a, 2.0, side), vec3(4.0, 4.0, 0.2), rgb(168, 158, 196), None));
            out.push(cube(vec3(side, 2.0, a), vec3(0.2, 4.0, 4.0), rgb(168, 158, 196), None));
        }
    }
    for (c, size) in boxes {
        let tint = if size.y < 1.6 { rgb(198, 160, 178) } else if size.y > 2.8 { rgb(140, 170, 176) } else { rgb(228, 172, 148) };
        out.push(cube(*c, *size, tint, None));
        out.push(cube(*c + vec3(0.0, size.y / 2.0, 0.0), vec3(size.x + 0.08, 0.1, size.z + 0.08), rgb(248, 248, 252), None));
    }
    out
}

fn mood(g: &Game) -> Vec4 {
    if g.mission == 4 { return vec4(0.0, 0.0, 0.0, 0.02); }
    if g.mission != 3 { return vec4(0.58, 0.66, 0.80, 0.012); }
    match g.stage {
        0 => vec4(0.62, 0.62, 0.82, 0.016),
        1 => vec4(0.90, 0.64, 0.56, 0.012),
        2 => vec4(0.46, 0.50, 0.74, 0.014),
        _ => vec4(0.80, 0.84, 0.92, 0.055),
    }
}

fn open_spot(mut p: Vec3, boxes: &[(Vec3, Vec3)]) -> Vec3 {
    for _ in 0..8 {
        if !blocked(p, boxes) { break; }
        p.x += if p.x > 0.0 { -1.3 } else { 1.3 };
    }
    p
}

fn story(stage: u32) -> Game {
    let stage = stage.min(3);
    let mut g = new_game();
    g.mission = 3;
    g.stage = stage;
    g.cine = CINE;
    let boxes = match stage { 1 => gate(), 2 => crates(), _ => forest() };
    let spots: &[(f32, f32)] = match stage {
        0 => &[(-8.0, -2.0), (9.0, -3.0), (-2.0, -10.0), (8.0, -14.0), (-12.0, -13.0), (2.0, -15.0)],
        1 => &[(-12.0, 1.0), (10.0, 2.0), (0.0, -6.0), (-6.0, -12.0), (7.0, -13.0), (14.0, -6.0), (-14.0, -6.0)],
        2 => &[(-9.0, -12.0), (9.0, -15.0), (0.0, -10.0), (12.0, -6.0), (-12.0, 3.0)],
        _ => &[(-9.0, -5.0), (10.0, -6.0), (0.0, -10.0)],
    };
    g.bots = spots.iter().map(|&(x, z)| soldier(open_spot(vec3(x, 0.0, z), &boxes), 5.0)).collect();
    if stage == 1 {
        g.props = vec![(vec3(-13.0, 0.0, -12.0), true), (vec3(13.0, 0.0, -12.0), true), (vec3(0.0, 0.0, -16.0), true),
            (vec3(-4.0, 0.0, 10.0), false), (vec3(5.0, 0.0, -5.0), false)];
    }
    g.pickups = [(0.0, 10.0, true), (-4.0, 15.0, false), (4.0, 15.0, false), (0.0, -12.0, true)].iter()
        .map(|&(x, z, health)| Pickup { pos: vec3(x, 0.0, z), health, wait: 0.0 }).collect();
    g
}

fn goal_spot(g: &Game) -> Option<Vec3> {
    match g.stage {
        0 | 3 => Some(RELAY),
        2 if !g.armed => Some(INTEL),
        _ => None,
    }
}

fn story_text(g: &Game) -> String {
    match g.stage {
        0 if g.hold > 0.0 => format!("SABOTAGING {:.0}%", g.hold / 3.0 * 100.0),
        0 => "REACH THE RADIO RELAY".to_string(),
        1 => format!("DESTROY THE FUEL BARRELS  {} LEFT", g.props.iter().filter(|p| p.1).count()),
        2 if g.armed => format!("HOLD THE DEPOT  {:.0}s", (DEFEND - g.clock).max(0.0)),
        2 => "TAKE THE CODES".to_string(),
        _ if g.armed => format!("SURVIVE UNTIL PICKUP  {:.0}s", (EVAC - g.clock).max(0.0)),
        _ => "REACH THE FLARE".to_string(),
    }
}

fn story_update(g: &mut Game, boxes: &[(Vec3, Vec3)], dt: f32) {
    let near = goal_spot(g).map_or(false, |p| vec2(p.x - g.pos.x, p.z - g.pos.z).length() < 2.2);
    match g.stage {
        0 => {
            g.hold = if near { g.hold + dt } else { 0.0 };
            if g.hold >= 3.0 { g.done = true; }
        }
        1 => if !g.props.iter().any(|p| p.1) { g.done = true; },
        _ => {
            if !g.armed {
                if near {
                    g.armed = true;
                    g.note = if g.stage == 2 { "ALARM! THEY ARE COMING" } else { "FLARE LIT. HOLD ON" };
                    g.note_time = 2.5;
                }
                return;
            }
            g.clock += dt;
            g.spawn_in -= dt;
            if g.spawn_in <= 0.0 && g.bots.len() < 7 {
                g.spawn_in = 14.0;
                let feet = vec3(g.pos.x, 0.0, g.pos.z);
                let corners = [(-17.0, -15.0), (17.0, -15.0), (17.0, 8.0), (-17.0, 8.0)];
                let first = rand::gen_range(0, 4);
                for k in 0..3 {
                    let (x, z) = corners[(first + k) % 4];
                    // one in each group rushes you with a knife
                    let mut b = soldier(open_spot(vec3(x, 0.0, z), boxes), if k == 0 { -1.0 } else { 5.0 });
                    b.mode = Mode::Search;
                    b.timer = 14.0;
                    set_goal(&mut b, feet, boxes);
                    g.bots.push(b);
                }
            }
            if g.clock >= if g.stage == 2 { DEFEND } else { EVAC } { g.done = true; }
        }
    }
}

// letterbox and typed briefing over the flyover
fn draw_cutscene(g: &Game, font: Option<&Font>) {
    let (w, h) = (screen_width(), screen_height());
    draw_rectangle(0.0, 0.0, w, h * 0.13, DARK);
    draw_rectangle(0.0, h * 0.77, w, h * 0.23, DARK);
    let lines = BRIEF[g.stage as usize];
    let mut typed = ((CINE - g.cine) * 30.0) as usize;
    centered(font, lines[0], h * 0.09, 44, PEACH);
    for (i, line) in lines.iter().skip(1).enumerate() {
        let shown: String = line.chars().take(typed).collect();
        typed = typed.saturating_sub(line.len());
        centered(font, &shown, h * (0.84 + i as f32 * 0.06), 28, CREAM);
    }
    centered(font, "SPACE to skip", h * 0.97, 18, SAGE);
}

fn new_game() -> Game {
    ARENA.store(20, std::sync::atomic::Ordering::Relaxed);
    Game { plates: 0, armor: 0, pos: vec3(0.0, EYE, 17.0), yaw: -std::f32::consts::FRAC_PI_2, pitch: 0.0, hp: 100,
        kills: 0, guns: guns(), held: 0, cool: 0.0, reload: 0.0, kick: 0.0, hurt: 0.0,
        bots: spawn_bots(6), wave: 1, headshot: 0.0, a: Anim::default(), casings: Vec::new(),
        field: Vec::new(), repath: 0.0, sfx: Vec::new(), combat: 0.0, tense: false, slip: false,
        vault: None,
        hitmark: 0.0, killmark: false, note: "", note_time: 0.0, blows: Vec::new(), pickups: pickups(), chips: Vec::new(),
        thermal: false, cine: 0.0, clock: 0.0, armed: false, done: false, spawn_in: 1.0, mission: 0, stage: 0, hold: 0.0, corpses: Vec::new(), tracers: Vec::new(), props: props(), boom: (Vec3::ZERO, 0.0), torch: true, gear: Vec::new(), eerie: 4.0 }
}

fn forward(g: &Game) -> Vec3 {
    vec3(g.yaw.cos() * g.pitch.cos(), g.pitch.sin(), g.yaw.sin() * g.pitch.cos()).normalize()
}

fn update(g: &mut Game, boxes: &[(Vec3, Vec3)], mouse: Vec2, dt: f32) {
    let mouse = if g.a.take > 0.0 { Vec2::ZERO } else { mouse };
    let sens = 0.0025 * (1.0 - g.a.ads * 0.4);
    g.yaw += mouse.x * sens;
    g.pitch = (g.pitch - mouse.y * sens).clamp(-1.4, 1.4);
    // the gun lags a little behind the view
    let lag = vec2(mouse.x, mouse.y) * 0.006;
    g.a.sway = g.a.sway.lerp(lag.clamp(vec2(-0.12, -0.12), vec2(0.12, 0.12)), 1.0 - (-10.0 * dt).exp());
    let step = dt.min(1.0 / 30.0);
    g.a.lag_vel += ((g.a.sway - g.a.lag) * 110.0 - g.a.lag_vel * 11.0) * step;
    g.a.lag += g.a.lag_vel * step;
    let busy = g.combat > 0.0 || g.reload > 0.0 || g.a.take > 0.0
        || is_mouse_button_down(MouseButton::Left) || is_mouse_button_down(MouseButton::Right);
    g.a.quiet = if busy { 0.0 } else { g.a.quiet + dt };
    g.a.ready = approach(g.a.ready, if g.a.quiet > 4.0 { 1.0 } else { 0.0 }, if busy { 14.0 } else { 3.0 }, dt);

    let ahead = vec3(g.yaw.cos(), 0.0, g.yaw.sin());
    let right = right_of(g);
    let mut mv = Vec3::ZERO;
    let mut side = 0.0;
    if is_key_down(KeyCode::W) { mv += ahead; }
    if is_key_down(KeyCode::S) { mv -= ahead; }
    if is_key_down(KeyCode::D) { mv += right; side += 1.0; }
    if is_key_down(KeyCode::A) { mv -= right; side -= 1.0; }
    let mv = if g.a.take > 0.0 { Vec3::ZERO } else { mv.normalize_or_zero() };
    if g.a.take > 0.0 {
        let before = 1.0 - g.a.take / TAKE_TIME;
        g.a.take = (g.a.take - dt).max(0.0);
        let after = 1.0 - g.a.take / TAKE_TIME;
        let to = g.a.prey - g.pos;
        let flat = vec3(to.x, 0.0, to.z);
        if after < 0.62 {
            let turn = (flat.z.atan2(flat.x) - g.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            g.yaw += turn * (1.0 - (-14.0 * dt).exp());
            g.pitch = approach(g.pitch, -0.12, 10.0, dt);
        }
        // lunge in close
        if after < 0.3 && flat.length() > 0.85 { slide(&mut g.pos, flat.normalize() * 5.0 * dt, boxes); }
        if before < 0.3 && after >= 0.3 {
            g.sfx.push((Sfx::Slash, 0.7));
            g.sfx.push((Sfx::Grunt, 0.6));
        }
        if before < 0.74 && after >= 0.74 { g.sfx.push((Sfx::Slash, 0.3)); }
    }

    let diving = g.a.dive > 0.0;
    let aiming = !bare(g) && g.vault.is_none() && g.held < 2 && is_mouse_button_down(MouseButton::Right) && g.reload <= 0.0;
    let crouching = is_key_down(KeyCode::LeftControl);
    if is_key_pressed(KeyCode::Space) && g.a.take <= 0.0 && g.vault.is_none() && g.a.dive <= 0.0 {
        if let Some((to, top)) = find_vault(g.pos, ahead, boxes).filter(|_| g.pos.y < EYE + 1.0) {
            let across = vec2(to.x - g.pos.x, to.z - g.pos.z).length();
            g.vault = Some(Vault { from: g.pos, to, top, t: 0.0, time: 0.5 + across * 0.08 });
        }
    }
    let vaulting = g.vault.is_some();
    if g.mission == 4 && is_key_pressed(KeyCode::L) {
        g.torch = !g.torch;
        g.sfx.push((Sfx::Click, 0.8));
    }
    if g.mission == 4 {
        g.eerie -= dt;
        if g.eerie <= 0.0 {
            g.eerie = rand::gen_range(5.0, 13.0);
            g.sfx.push((Sfx::Eerie, rand::gen_range(0.25, 0.7)));
        }
        if is_key_pressed(KeyCode::G) {
            if let Some(i) = near_gear(g) {
                let (_, name) = g.gear.remove(i);
                if name == "AMMO POUCH" { for gun in g.guns.iter_mut() { gun.reserve += gun.mag * 2; } }
                if name == "PLATE CARRIER" || name == "MEDKIT" { g.hp = (g.hp + 40).min(100); }
                if name == "WEAPONS" { g.armed = true; }
                if name == "ARMOR PLATES" { g.plates += 3; }
                g.note = name;
                g.note_time = 1.6;
                g.sfx.push((Sfx::Draw, 1.0));
            }
        }
    }
    if is_key_pressed(KeyCode::Key4) && g.plates > 0 && g.armor < 150 && g.a.plate <= 0.0 {
        g.a.plate = PLATE_TIME;
        g.reload = 0.0;
        g.cool = PLATE_TIME;
        g.sfx.push((Sfx::MagOut, 1.0));
    }
    if g.a.plate > 0.0 {
        let before = g.a.plate;
        g.a.plate -= dt;
        if before > 1.0 && g.a.plate <= 1.0 { g.sfx.push((Sfx::MagIn, 1.0)); }
        if before > 0.5 && g.a.plate <= 0.5 { g.sfx.push((Sfx::Draw, 1.0)); }
        if g.a.plate <= 0.0 {
            g.plates -= 1;
            g.armor += 50;
        }
    }
    if g.mission != 4 && is_key_pressed(KeyCode::V) {
        g.thermal = !g.thermal;
        g.sfx.push((Sfx::Click, 0.6));
    }
    if is_key_pressed(KeyCode::F) && g.a.take <= 0.0 {
        if let Some(i) = sneak_target(g) {
            let dead = g.bots.remove(i);
            g.corpses.push(Corpse { pos: dead.pos, yaw: dead.yaw, t: 0.0, knifed: true });
            g.kills += 1;
            g.held = 2;
            g.reload = 0.0;
            g.a.take = TAKE_TIME;
            g.a.prey = dead.pos;
            g.note = "SILENT TAKEDOWN";
            g.note_time = 1.4;
        }
    }
    let sprinting = !g.a.winded && !vaulting && !crouching && is_key_down(KeyCode::LeftShift) && is_key_down(KeyCode::W) && !aiming
        && !diving && g.reload <= 0.0 && !is_mouse_button_down(MouseButton::Left);
    // stamina: about 6 s of sprinting, then a breather before it comes back
    if sprinting && mv != Vec3::ZERO {
        g.a.tired = (g.a.tired + dt / 6.0).min(1.0);
        g.a.rest = 1.0;
    } else {
        g.a.rest -= dt;
        if g.a.rest <= 0.0 { g.a.tired = (g.a.tired - dt / 8.0).max(0.0); }
    }
    if g.a.tired >= 1.0 { g.a.winded = true; }
    if g.a.tired <= 0.8 { g.a.winded = false; }

    // dive: C throws you the way you are moving
    if (is_key_pressed(KeyCode::C) || is_key_pressed(KeyCode::X)) && g.a.dive <= 0.0 && !vaulting && g.a.take <= 0.0 {
        g.a.dive = 0.9;
        g.a.slowmo = is_key_pressed(KeyCode::X);
        // diving costs sprint: more on the move, and more again for the slow-mo one
        let cost = match (g.a.slowmo, mv != Vec3::ZERO) {
            (false, false) => 0.05,
            (false, true) | (true, false) => 0.08,
            (true, true) => 0.12,
        };
        g.a.tired = (g.a.tired + cost).min(1.0);
        g.a.rest = 1.0;
        if g.a.tired >= 1.0 { g.a.winded = true; }
        g.sfx.push((Sfx::Dive, 0.9));
        g.a.dive_dir = if mv == Vec3::ZERO { ahead } else { mv };
        g.a.momentum = if mv == Vec3::ZERO { 0.0 } else if g.a.sprint > 0.5 { 8.0 } else { 5.0 };
        g.a.boost = 0.0;
    }
    if vaulting {
        // the vault moves you, not the keys
    } else if g.a.dive > 0.0 {
        g.a.dive -= dt;
        let burst = ((g.a.dive - 0.3) / 0.6).max(0.0);
        let step = g.a.dive_dir * (12.0 * burst).max(g.a.momentum) * dt;
        slide(&mut g.pos, step, boxes);
        if g.a.dive <= 0.0 && g.a.momentum > 0.0 {
            g.a.boost = 1.0;
            // now and then your feet do not land right
            if rand::gen_range(0.0, 1.0) < 0.15 {
                g.a.stumble = 1.0;
                g.sfx.push((Sfx::Step, 1.0));
            }
        }
    } else {
        let speed = if sprinting { 8.0 } else if aiming || crouching { 2.8 } else { 5.0 };
        // under 20% stamina your legs get heavy
        let speed: f32 = if g.a.tired > 0.8 { speed * 0.72 } else { speed };
        // up and running: carry the speed you went in with, a touch more, then settle
        let speed = speed.max(g.a.momentum * g.a.boost) * (1.0 + 0.12 * g.a.boost);
        slide(&mut g.pos, mv * speed * dt, boxes);
    }
    // ease across the obstacle in a smooth arc
    let mut arc = 0.0;
    let mut lift = 0.0;
    let mut landed = false;
    g.a.plant = 0.0;
    if let Some(v) = g.vault.as_mut() {
        let before = v.t;
        v.t = (v.t + dt / v.time).min(1.0);
        // same total time: the first part plants the gun, the rest is the jump
        let jump = ((v.t - 0.3) / 0.7).max(0.0);
        let e = jump * jump * (3.0 - 2.0 * jump);
        g.pos = v.from.lerp(v.to, e);
        arc = (jump * std::f32::consts::PI).sin();
        lift = arc * v.top * 0.75;
        landed = v.t >= 1.0;
        let down = (v.t / 0.3).min(1.0);
        let up = ((v.t - 0.7) / 0.3).clamp(0.0, 1.0);
        g.a.plant = down * down * (3.0 - 2.0 * down) * (1.0 - up * up * (3.0 - 2.0 * up));
        if before < 0.27 && v.t >= 0.27 { g.sfx.push((Sfx::Step, 0.9)); }
        if before < 0.3 && v.t >= 0.3 { g.sfx.push((Sfx::Dive, 0.45)); }
    }
    if landed {
        g.vault = None;
        g.a.land = 1.0;
        g.sfx.push((Sfx::Step, 1.0));
    }
    g.a.vault = arc;
    g.a.boost = (g.a.boost - dt / 0.9).max(0.0);
    g.a.stumble = (g.a.stumble - dt / 0.7).max(0.0);
    g.boom.1 -= dt;
    for (p, _) in &g.props {
        let away = vec2(g.pos.x - p.x, g.pos.z - p.z);
        if away.length() < 0.75 {
            let push = away.normalize_or_zero() * (0.75 - away.length());
            g.pos.x += push.x;
            g.pos.z += push.y;
        }
    }
    g.pos.y = EYE + lift + storey(g.pos);
    g.a.crouch = approach(g.a.crouch, if crouching { 1.0 } else { 0.0 }, 12.0, dt);
    g.a.land = (g.a.land - dt * 5.0).max(0.0);
    let low = if g.a.dive > 0.25 { 1.0 } else { 0.0 };
    g.a.low = approach(g.a.low, low, 9.0, dt);

    // peek with Q and E, but never through a wall
    let mut peek = 0.0;
    if is_key_down(KeyCode::Q) { peek -= 1.0; }
    if is_key_down(KeyCode::E) { peek += 1.0; }
    if sprinting || diving || vaulting || blocked(g.pos + right * (peek * 0.75), boxes) { peek = 0.0; }
    g.a.lean = approach(g.a.lean, peek, 12.0, dt);
    if blocked(g.pos + right * (g.a.lean * 0.75), boxes) { g.a.lean = 0.0; }

    let walking = if mv != Vec3::ZERO && !diving && !vaulting { 1.0 } else { 0.0 };
    g.a.moving = approach(g.a.moving, walking, 8.0, dt);
    let stride = (g.a.step / std::f32::consts::PI).floor();
    g.a.step += dt * walking * if sprinting { 13.0 } else { 9.0 };
    // a footstep every time the gun bob hits the bottom
    if (g.a.step / std::f32::consts::PI).floor() > stride {
        g.sfx.push((Sfx::Step, if sprinting { 0.9 } else if aiming || crouching { 0.3 } else { 0.65 }));
    }
    g.a.strafe = approach(g.a.strafe, side, 8.0, dt);
    g.a.sprint = approach(g.a.sprint, if sprinting && walking > 0.0 { 1.0 } else { 0.0 }, 9.0, dt);
    g.a.ads = approach(g.a.ads, if aiming { 1.0 } else { 0.0 }, 14.0, dt);
    g.a.equip = (g.a.equip - dt * 3.5).max(0.0);
    g.a.swing = (g.a.swing - dt).max(0.0);
    for c in g.casings.iter_mut() {
        c.vel.y -= 2.2 * dt;
        c.at += c.vel * dt;
        c.spin += 18.0 * dt;
        c.life -= dt;
    }
    g.casings.retain(|c| c.life > 0.0);

    for (i, key) in [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3].iter().enumerate() {
        if is_key_pressed(*key) && g.held == i && fire_modes(i).len() > 1 {
            MODES[weapon_id(i)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            g.a.burst = 0;
            g.note = match fire_mode(i) { Fire::Auto => "FULL AUTO", Fire::Burst => "3 ROUND BURST", Fire::Semi => "SEMI AUTO" };
            g.note_time = 1.2;
            g.sfx.push((Sfx::Click, 0.9));
        }
        if is_key_pressed(*key) && g.held != i {
            g.a.burst = 0;
            g.a.clear = 0.0;
            g.held = i;
            g.reload = 0.0;
            g.a.equip = 1.0;
            g.sfx.push((Sfx::Draw, 0.8));
            g.a.ads = 0.0;
        }
    }
    g.cool -= dt;
    g.hitmark = (g.hitmark - dt).max(0.0);
    g.note_time = (g.note_time - dt).max(0.0);
    for blow in g.blows.iter_mut() { blow.1 -= dt; }
    g.blows.retain(|blow| blow.1 > 0.0);
    for c in g.chips.iter_mut() {
        c.vel.y -= 9.0 * dt;
        c.pos += c.vel * dt;
        if c.pos.y < 0.02 { c.pos.y = 0.02; c.vel = Vec3::ZERO; }
        c.life -= dt;
    }
    g.chips.retain(|c| c.life > 0.0);
    // walk over a crate to take it, only if you need it
    for p in g.pickups.iter_mut() {
        p.wait = (p.wait - dt).max(0.0);
        if p.wait > 0.0 || vaulting || vec2(p.pos.x - g.pos.x, p.pos.z - g.pos.z).length() > 1.1 { continue; }
        if p.health {
            if g.hp >= 100 { continue; }
            g.hp = (g.hp + 35).min(100);
            g.note = "+35 HEALTH";
        } else {
            if g.guns[0].reserve >= 150 && g.guns[1].reserve >= 75 { continue; }
            g.guns[0].reserve = (g.guns[0].reserve + 60).min(150);
            g.guns[1].reserve = (g.guns[1].reserve + 30).min(75);
            g.note = "AMMO PICKED UP";
        }
        g.note_time = 1.2;
        g.sfx.push((Sfx::MagIn, 0.9));
        p.wait = 15.0;
    }
    g.headshot = (g.headshot - dt).max(0.0);
    g.kick = (g.kick - dt * 7.0).max(0.0);
    g.a.settle = (g.a.settle - dt * 4.0).max(0.0);
    g.hurt = (g.hurt - dt).max(0.0);
    g.combat = (g.combat - dt).max(0.0);

    // nothing else happens with your hands until the takedown is over
    if g.a.take > 0.0 {
        g.held = 2;
        g.reload = 0.0;
        g.a.clear = 0.0;
    }
    let h = g.held;
    // a shotgun with shells in it can fire at any point of the reload
    if is_boar(g) && g.reload > 0.0 && g.guns[0].ammo > 0 && is_mouse_button_pressed(MouseButton::Left) {
        g.a.settle = boar_hold(g);
        g.reload = 0.0;
    }
    if g.reload > 0.0 && is_boar(g) {
        shell_reload(g, dt);
    } else if g.reload > 0.0 {
        let before = reload_progress(g);
        g.reload -= dt;
        // sounds timed to the reload animation
        let after = reload_progress(g);
        let (touch, seat) = reload_beats(g);
        let out = if g.slip { if g.a.variant == 4 { touch } else { 0.14 } } else { 0.18 };
        for (moment, sound) in [(out, Sfx::MagOut), (seat, Sfx::MagIn), (RACK_AT - 0.04, Sfx::Bolt)] {
            if before < moment && after >= moment { g.sfx.push((sound, 1.0)); }
        }
        if g.slip && before < touch && after >= touch { g.sfx.push((Sfx::Click, 0.9)); }
        if g.reload <= 0.0 {
            let gun = &mut g.guns[h];
            let take = (gun.mag - gun.ammo).min(gun.reserve);
            gun.ammo += take;
            gun.reserve -= take;
        }
    } else if is_key_pressed(KeyCode::R) && !(h < 2 && g.a.jam[h]) && g.guns[h].ammo < g.guns[h].mag && g.guns[h].reserve > 0 {
        start_reload(g);
    }

    // R racks out a jammed round
    if h > 1 {
        g.a.clear = 0.0;
    } else if g.a.clear > 0.0 {
        let before: f32 = 1.0 - g.a.clear / JAM_TIME;
        g.a.clear -= dt;
        let after: f32 = 1.0 - g.a.clear / JAM_TIME;
        for (at, sound) in [(0.2, Sfx::MagOut), (0.43, Sfx::Bolt), (0.54, Sfx::Bolt), (0.74, Sfx::MagIn)] {
            if before < at && after >= at { g.sfx.push((sound, 0.8)); }
        }
        if g.a.clear <= 0.0 {
            g.a.clear = 0.0;
            g.a.jam[h] = false;
            g.sfx.push((Sfx::Bolt, 1.0));
        }
    } else if g.a.jam[h] && is_key_pressed(KeyCode::R) {
        g.a.clear = JAM_TIME;
        g.reload = 0.0;
        g.sfx.push((Sfx::Click, 0.8));
    }
    let mode = fire_mode(h);
    // a burst is dropped if anything interrupts it
    if g.reload > 0.0 || g.a.equip >= 0.2 || vaulting || g.a.sprint >= 0.3 { g.a.burst = 0; }
    let trigger = g.a.burst > 0 || if mode == Fire::Auto && g.guns[h].mag > 0 {
        !bare(g) && is_mouse_button_down(MouseButton::Left)
    } else {
        !bare(g) && is_mouse_button_pressed(MouseButton::Left)
    };
    let melee = g.guns[h].mag == 0;
    if trigger && !vaulting && g.a.take <= 0.0 && g.cool <= 0.0 && g.reload <= 0.0 && g.a.equip < 0.2 && g.a.sprint < 0.3 && g.a.clear <= 0.0 {
        if !melee && g.a.jam[h] {
            g.a.burst = 0;
            if is_mouse_button_pressed(MouseButton::Left) { g.sfx.push((Sfx::Click, 1.0)); }
        } else if !melee && g.guns[h].ammo == 0 {
            if auto_reload() && g.guns[h].reserve > 0 { start_reload(g); }
        } else if !melee && g.a.clean[h] >= CLEAN_SHOTS && rand::gen_range(0.0, 1.0) < JAM_CHANCE {
            g.a.jam[h] = true;
            g.a.clean[h] = 0;
            g.a.burst = 0;
            g.cool = 0.3;
            g.sfx.push((Sfx::Click, 1.0));
        } else {
            if melee {
                g.a.swing = 0.35;
                g.sfx.push((Sfx::Slash, 0.9));
            } else {
                g.guns[h].ammo -= 1;
                g.a.clean[h] += 1;
                g.sfx.push((if h == 1 { Sfx::Pistol } else { Sfx::Rifle }, 1.0));
                let from = if h == 1 { vec3(0.05, -0.035, 0.19) } else { vec3(0.07, -0.05, 0.21) };
                let vel = vec3(rand::gen_range(0.25, 0.4), rand::gen_range(0.25, 0.4),
                    rand::gen_range(-0.08, 0.02));
                // the Boar throws shells; pistol and SMG brass is shorter than rifle brass
                let (shell, length) = match (h, picked(&PRIMARY), picked(&SECONDARY)) {
                    (0, 3, _) => (true, 0.018),
                    (0, 1, _) => (false, 0.009),
                    (0, _, _) => (false, 0.013),
                    (_, _, 1) => (false, 0.011),
                    _ => (false, 0.009),
                };
                g.casings.push(Casing { at: from, vel, spin: 0.0, life: 0.45, shell, length });
            }
            g.cool = g.guns[h].delay;
            if mode == Fire::Burst {
                if g.a.burst == 0 { g.a.burst = 3; }
                g.a.burst -= 1;
                if g.guns[h].ammo == 0 { g.a.burst = 0; }
                // quick inside the burst, a short pause after it
                g.cool = if g.a.burst > 0 { g.guns[h].delay.min(0.075) } else { g.guns[h].delay + 0.18 };
            }
            g.kick = 1.0;
            if is_boar(g) {
                g.pitch = (g.pitch + 0.09).min(1.4);
                g.sfx.push((Sfx::Rifle, 1.0));
                g.sfx.push((Sfx::Rifle, 1.0));
            }
            shoot(g, boxes);
        }
    }

    if g.mission == 1 {
        let near = |p: Vec3| vec2(p.x - g.pos.x, p.z - g.pos.z).length();
        if g.stage == 0 {
            g.hold = if near(INTEL) < 1.6 { g.hold + dt } else { 0.0 };
            if g.hold >= 2.0 {
                g.stage = 1;
                g.note = "INTEL SECURED";
                g.note_time = 2.0;
                for x in [-14.0, 14.0] {
                    let mut b = soldier(vec3(x, 0.0, -17.0), 6.0);
                    b.mode = Mode::Search;
                    b.timer = 12.0;
                    set_goal(&mut b, INTEL, boxes);
                    g.bots.push(b);
                }
            }
        } else if g.stage == 1 && near(EXIT) < 2.5 {
            g.stage = 2;
        }
    }
    if g.mission == 2 {
        // no dying or running dry in training, and targets come back
        g.hp = 100;
        g.guns[0].reserve = 90;
        g.guns[1].reserve = 45;
        if !g.bots.iter().any(|b| b.roam == 0.0) { g.bots.extend(dummies()); }
        if g.props.is_empty() { g.props = training_props(); }
        if is_key_pressed(KeyCode::T) { g.bots.push(soldier(vec3(0.0, 0.0, -17.0), 10.0)); }
    }
    if g.mission == 3 { story_update(g, boxes, dt); }
    update_bots(g, boxes, mv != Vec3::ZERO, dt);
}

// one cell per metre of the 40 x 40 arena
fn grid() -> i32 { half() as i32 * 2 }

fn cell_of(p: Vec3) -> (i32, i32) {
    (((p.x + half()) as i32).clamp(0, grid() - 1), ((p.z + half()) as i32).clamp(0, grid() - 1))
}

fn middle(x: i32, z: i32) -> Vec3 {
    vec3(x as f32 - half() + 0.5, 0.0, z as f32 - half() + 0.5)
}

// walking distance from every cell to the player, so bots can route around obstacles
fn flow_field(goal: Vec3, boxes: &[(Vec3, Vec3)]) -> Vec<u16> {
    let mut field = vec![u16::MAX; (grid() * grid()) as usize];
    let start = cell_of(goal);
    field[(start.1 * grid() + start.0) as usize] = 0;
    let mut queue = std::collections::VecDeque::from([start]);
    while let Some((x, z)) = queue.pop_front() {
        let next = field[(z * grid() + x) as usize] + 1;
        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (nx, nz) = (x + dx, z + dz);
            if nx < 0 || nz < 0 || nx >= grid() || nz >= grid() { continue; }
            let i = (nz * grid() + nx) as usize;
            if field[i] <= next || blocked(middle(nx, nz), boxes) { continue; }
            field[i] = next;
            queue.push_back((nx, nz));
        }
    }
    field
}

// direction of the next step along the shortest route
fn route(field: &[u16], pos: Vec3) -> Vec3 {
    let (x, z) = cell_of(pos);
    let at = |x: i32, z: i32| {
        if x < 0 || z < 0 || x >= grid() || z >= grid() { u16::MAX }
        else { field.get((z * grid() + x) as usize).copied().unwrap_or(u16::MAX) }
    };
    let mut best = (at(x, z), x, z);
    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let value = at(x + dx, z + dz);
        if value < best.0 { best = (value, x + dx, z + dz); }
    }
    let to = middle(best.1, best.2) - pos;
    vec3(to.x, 0.0, to.z).normalize_or_zero()
}

fn can_see(from: Vec3, to: Vec3, boxes: &[(Vec3, Vec3)]) -> bool {
    let line = to - from;
    let dist = line.length();
    wall_dist(from, line / dist.max(0.001), boxes) > dist
}

// a nearby open spot, reachable in a straight line, that the player cannot see
fn find_cover(from: Vec3, player: Vec3, boxes: &[(Vec3, Vec3)]) -> Option<Vec3> {
    let up = vec3(0.0, 1.2, 0.0);
    let mut best: Option<(f32, Vec3)> = None;
    for ring in [2.0, 3.5, 5.0, 6.5] {
        for i in 0..12 {
            let angle = i as f32 / 12.0 * std::f32::consts::TAU;
            let spot = from + vec3(angle.cos(), 0.0, angle.sin()) * ring;
            if blocked(spot, boxes) || can_see(spot + up, player, boxes) { continue; }
            let clear = (1..10).all(|k| !blocked(from.lerp(spot, k as f32 / 10.0), boxes));
            if clear && best.map_or(true, |(d, _)| ring < d) { best = Some((ring, spot)); }
        }
    }
    best.map(|(_, spot)| spot)
}

fn update_bots(g: &mut Game, boxes: &[(Vec3, Vec3)], player_moving: bool, dt: f32) {
    let target = eye(g);
    let feet = vec3(g.pos.x, 0.0, g.pos.z);
    let diving = g.a.dive > 0.0;
    let (sight, sense) = if g.mission == 4 {
        if g.torch { (18.0, 5.0) } else if g.a.crouch > 0.5 { (3.5, 1.2) } else { (6.0, 2.5) }
    } else if g.a.crouch > 0.5 { (14.0, 1.2) } else { (28.0, 6.0) };
    let upstairs = g.pos.y > EYE + 2.0;
    let (sight, sense) = if upstairs { (0.0, 0.0) } else { (sight, sense) };
    let taken: Vec<Vec3> = g.bots.iter().map(|b| b.cover).collect();
    let mut shout = None;
    for c in g.corpses.iter_mut() { c.t += dt; }
    g.corpses.retain(|c| c.t < 8.0);
    for t in g.tracers.iter_mut() { t.2 -= dt; }
    g.tracers.retain(|t| t.2 > 0.0);
    for i in 0..g.bots.len() {
        let b = &mut g.bots[i];
        b.flash = (b.flash - dt).max(0.0);
        b.flinch = (b.flinch - dt).max(0.0);
        b.cool -= dt;
        b.timer -= dt;
        b.moving = 0.0;
        let stride = b.walk;
        if g.mission == 2 && b.roam == 0.0 { b.mode = Mode::Patrol; continue; }
        // vaulting and diving carry on by themselves
        let mut done = false;
        if let Some(v) = b.vault.as_mut() {
            v.t = (v.t + dt / v.time).min(1.0);
            b.pos = v.from.lerp(v.to, v.t * v.t * (3.0 - 2.0 * v.t));
            b.lift = (v.t * std::f32::consts::PI).sin() * v.top * 0.75;
            done = v.t >= 1.0;
            if !done { continue; }
        }
        if done { b.vault = None; b.lift = 0.0; }
        if b.dive > 0.0 {
            b.dive -= dt;
            slide(&mut b.pos, b.dive_dir * 8.0 * dt, boxes);
            b.crouch = 1.0;
            continue;
        }

        let head = b.pos + vec3(0.0, 1.65 - 0.6 * b.crouch, 0.0);
        let to = target - head;
        let dist = to.length();
        let facing = vec3(b.yaw.cos(), 0.0, b.yaw.sin());
        let noticed = b.mode != Mode::Patrol || dist < sense || facing.dot(to.normalize_or_zero()) > 0.15;
        let seen = dist < sight && noticed && can_see(head, target, boxes);
        if seen {
            b.last = feet;
            shout = Some((b.pos, feet));
            b.react += dt;
            b.yaw = to.z.atan2(to.x);
            if b.mode == Mode::Patrol || b.mode == Mode::Search {
                b.mode = Mode::ToCover;
                let spot = cover_spot(b.pos, target, boxes, &taken).unwrap_or(b.pos);
                b.cover = spot;
                set_goal(b, spot, boxes);
                b.timer = 4.0;
            }
        } else {
            b.react = 0.0;
        }
        // knife up close, pistol when the rifle runs dry, otherwise rifle
        b.weapon = if dist < 2.6 { 2 } else if b.ammo == 0 && dist < 10.0 { 1 } else { 0 };

        let rusher = b.roam < 0.0;
        if rusher {
            b.weapon = 2;
            if b.goal.distance(feet) > 2.0 { set_goal(b, feet, boxes); }
        }
        let mut crouch = 0.0;
        match b.mode {
            _ if rusher => { if dist > 2.2 { advance(b, 3.8, boxes, dt); } }
            Mode::Patrol => {
                if advance(b, 1.6, boxes, dt) && b.timer <= 0.0 {
                    let next = b.home + vec3(rand::gen_range(-b.roam, b.roam), 0.0, rand::gen_range(-b.roam, b.roam));
                    if !blocked(next, boxes) { set_goal(b, next, boxes); b.timer = rand::gen_range(2.0, 5.0); }
                }
            }
            Mode::ToCover => {
                if advance(b, 4.2, boxes, dt) || b.timer <= 0.0 {
                    b.mode = Mode::Hide;
                    b.timer = rand::gen_range(0.6, 1.6);
                }
            }
            Mode::Hide => {
                crouch = 1.0;
                if b.timer <= 0.0 {
                    b.ammo = 30;
                    b.burst = 0;
                    b.react = 0.0;
                    b.mode = Mode::Peek;
                    b.timer = rand::gen_range(1.8, 3.0);
                    // step out sideways if standing up is not enough to see
                    let away = (b.last - b.cover).normalize_or_zero();
                    let across = vec3(-away.z, 0.0, away.x) * 1.4;
                    let up = vec3(0.0, 1.6, 0.0);
                    let eyes = b.last + up;
                    let out = [Vec3::ZERO, across, -across].into_iter().map(|o| b.cover + o)
                        .find(|p| !blocked(*p, boxes) && can_see(*p + up, eyes, boxes));
                    match out {
                        Some(p) => set_goal(b, p, boxes),
                        None => { b.mode = Mode::Search; let last = b.last; set_goal(b, last, boxes); b.timer = 8.0; }
                    }
                }
            }
            Mode::Peek => {
                advance(b, 2.6, boxes, dt);
                if seen { b.yaw = to.z.atan2(to.x); }
                if b.timer <= 0.0 {
                    // back to cover, or move to a fresh one so you can't pre-aim
                    let spot = if rand::gen_range(0.0, 1.0) < 0.4 {
                        cover_spot(b.pos, target, boxes, &taken).unwrap_or(b.cover)
                    } else { b.cover };
                    b.cover = spot;
                    set_goal(b, spot, boxes);
                    b.mode = Mode::ToCover;
                    b.timer = 4.0;
                }
            }
            Mode::Search => {
                crouch = 0.35;
                if seen { b.mode = Mode::Hide; b.timer = 0.0; }
                else if advance(b, 2.2, boxes, dt) || b.timer <= 0.0 {
                    b.mode = Mode::Patrol;
                    b.timer = 3.0;
                }
            }
        }
        b.crouch = approach(b.crouch, crouch, 10.0, dt);
        // footsteps: louder when close, muffled through walls
        let pi = std::f32::consts::PI;
        if g.mission == 4 && dist < 16.0 && (b.walk / pi).floor() != (stride / pi).floor() {
            let muffle = if can_see(head, target, boxes) { 1.0 } else { 0.4 };
            g.sfx.push((Sfx::Step, (1.0 - dist / 16.0) * muffle));
        }

        // aim for a moment, then fire a short burst
        let reach = if b.weapon == 2 { 2.6 } else { 26.0 };
        let empty = b.weapon == 0 && b.ammo == 0;
        if seen && dist < reach && b.react > 0.45 && b.cool <= 0.0 && b.crouch < 0.6 && !empty {
            b.flash = 0.08;
            b.burst += 1;
            b.cool = if b.weapon == 2 { 0.9 } else if b.burst % 3 == 0 { rand::gen_range(0.6, 1.1) }
                else if b.weapon == 1 { 0.3 } else { 0.13 };
            if b.weapon == 0 { b.ammo -= 1; }
            let sound = match b.weapon { 2 => Sfx::Slash, 1 => Sfx::Pistol, _ => Sfx::Enemy };
            g.sfx.push((sound, (1.0 - dist / 30.0).clamp(0.12, 0.7)));
            g.combat = 4.0;
            let mut chance = (0.55 - dist * 0.016).clamp(0.12, 0.5);
            if player_moving { chance *= 0.7; }
            if diving { chance *= 0.3; }
            if b.weapon == 2 { chance = 0.8; }
            let hit = rand::gen_range(0.0, 1.0) < chance;
            if b.weapon != 2 {
                let miss = if hit { 0.25 } else { 1.2 };
                let end = target + vec3(rand::gen_range(-miss, miss), -0.3, rand::gen_range(-miss, miss));
                g.tracers.push((head - vec3(0.0, 0.25, 0.0) + facing * 0.8, end, 0.07));
            }
            if hit {
                g.hurt = 0.35;
                g.sfx.push((Sfx::Hurt, 0.9));
                let hit = if upstairs { 0 } else if b.weapon == 2 { 20 } else { 6 };
                let soak = hit.min(g.armor);
                g.armor -= soak;
                g.hp -= hit - soak;
                g.blows.push((b.pos, 1.2));
            }
        }
    }
    // whoever sees you calls it out to those nearby
    if let Some((from, spotted)) = shout {
        for b in g.bots.iter_mut() {
            if b.mode == Mode::Patrol && b.pos.distance(from) < 11.0 {
                b.mode = Mode::Search;
                b.last = spotted;
                b.timer = 8.0;
                set_goal(b, spotted, boxes);
            }
        }
    }
}

fn shoot(g: &mut Game, boxes: &[(Vec3, Vec3)]) {
    if g.guns[g.held].mag > 0 { alert(g, boxes); }
    // bullets spread from the hip and tighten when aiming
    let spread = if g.guns[g.held].mag == 0 { 0.0 } else {
        0.022 * (1.0 - g.a.ads) + 0.002 + 0.015 * g.a.moving * (1.0 - g.a.ads)
    };
    let jitter = vec3(rand::gen_range(-1.0, 1.0), rand::gen_range(-1.0, 1.0),
        rand::gen_range(-1.0, 1.0));
    let (o, d) = (eye(g), (forward(g) + jitter * spread).normalize());
    let gun = &g.guns[g.held];
    let mut best = wall_dist(o, d, boxes).min(gun.range);
    if o.y > DECK && d.y < 0.0 { best = best.min((o.y - DECK) / -d.y); }
    let mut hit = None;
    for (i, b) in g.bots.iter().enumerate() {
        if let Some(t) = ray_box(o, d, b.pos + vec3(0.0, b.lift + (1.85 - 0.6 * b.crouch) / 2.0, 0.0), vec3(0.8, 1.85 - 0.6 * b.crouch, 0.8)) {
            if t < best { best = t; hit = Some(i); }
        }
    }
    let mut prop = None;
    for (i, (at, _)) in g.props.iter().enumerate() {
        if let Some(t) = ray_box(o, d, *at + vec3(0.0, 0.55, 0.0), vec3(0.9, 1.1, 0.9)) {
            if t < best { best = t; prop = Some(i); hit = None; }
        }
    }
    if let Some(i) = prop {
        break_prop(g, i);
        return;
    }
    let mut damage = gun.damage;
    // hits above the shoulders do double damage
    if hit.is_some() && gun.mag > 0 && hit.map_or(false, |i| o.y + d.y * best > g.bots[i].lift + 1.45 - 0.6 * g.bots[i].crouch) {
        damage *= 2;
        g.headshot = 0.6;
    }
    if let Some(i) = hit {
        let head = gun.mag > 0 && damage > gun.damage;
        g.sfx.push((if head { Sfx::Headshot } else { Sfx::Hit }, 0.85));
    } else if gun.mag > 0 {
        let far = surface_dist(o, d, boxes);
        if far < gun.range {
            let at = o + d * (far - 0.03);
            if at.y < 4.0 {
                for _ in 0..6 {
                    let scatter = vec3(rand::gen_range(-1.5, 1.5), rand::gen_range(-0.5, 2.0), rand::gen_range(-1.5, 1.5));
                    g.chips.push(Chip { pos: at, vel: scatter - d * 1.5, life: rand::gen_range(0.35, 0.8), color: CREAM });
                }
            }
            g.sfx.push((Sfx::Ricochet, (1.0 - far / 45.0).clamp(0.15, 0.7)));
        }
    }
    if let Some(i) = hit {
        let head = gun.mag > 0 && damage > gun.damage;
        g.hitmark = 0.18;
        g.killmark = false;
        g.bots[i].hp -= damage;
        let feet = vec3(g.pos.x, 0.0, g.pos.z);
        let b = &mut g.bots[i];
        b.flinch = 0.25;
        b.last = feet;
        if b.hp > 0 { g.sfx.push((Sfx::Grunt, 0.8)); }
        if b.mode == Mode::Patrol { b.mode = Mode::Search; b.timer = 8.0; set_goal(b, feet, boxes); }
        if b.vault.is_none() && rand::gen_range(0.0, 1.0) < 0.25 {
            let away = (b.pos - feet).normalize_or_zero();
            b.dive_dir = vec3(-away.z, 0.0, away.x) * if rand::gen_range(0, 2) == 0 { 1.0 } else { -1.0 };
            b.dive = 0.35;
        }
        if g.bots[i].hp <= 0 {
            let dead = g.bots.remove(i);
            g.corpses.push(Corpse { pos: dead.pos, yaw: dead.yaw, t: 0.0, knifed: false });
            g.kills += 1;
            g.hitmark = 0.35;
            g.killmark = true;
            g.sfx.push((Sfx::Death, 0.9));
            g.note = if head { "HEADSHOT KILL" } else { "ENEMY DOWN" };
            g.note_time = 1.2;
        }
    }
}

// a box stretched between two points of a posed body
fn limb(at: Vec3, rot: Quat, a: Vec3, b: Vec3, wide: f32, deep: f32, color: Color) {
    let d = b - a;
    let mut mesh = cube(Vec3::ZERO, vec3(wide, d.length(), deep), color, None);
    let turn = rot * Quat::from_rotation_arc(Vec3::Y, d.normalize_or_zero());
    let mid = at + rot * ((a + b) / 2.0);
    for v in mesh.vertices.iter_mut() {
        v.position = mid + turn * v.position;
        let n = turn * v.normal.truncate();
        v.normal = vec4(n.x, n.y, n.z, 0.0);
    }
    draw_mesh(&mesh);
}

// body parts in the soldier's own space: z is forward, negative x is the right hand
fn draw_soldier(at: Vec3, rot: Quat, crouch: f32, walk: f32, moving: f32, armed: bool) {
    let v = vec3;
    let suit = rgb(92, 108, 96);
    let gear = rgb(54, 62, 60);
    let hip = 0.92 - 0.38 * crouch;
    for (side, phase) in [(-0.14, 0.0), (0.14, std::f32::consts::PI)] {
        let swing = (walk + phase).sin() * moving;
        let foot = v(side, 0.08 + (walk + phase).cos().max(0.0) * 0.16 * moving, swing * 0.34);
        let knee = v(side, hip * 0.52, swing * 0.18 + 0.05 + crouch * 0.3);
        limb(at, rot, v(side, hip, 0.0), knee, 0.19, 0.2, suit);
        limb(at, rot, knee, foot, 0.16, 0.17, suit);
        limb(at, rot, foot + v(0.0, -0.08, 0.04), foot + v(0.0, 0.05, 0.04), 0.18, 0.32, DARK);
    }
    let chest = v(0.0, hip + 0.56, 0.05 + crouch * 0.12);
    limb(at, rot, v(0.0, hip - 0.04, 0.0), chest, 0.42, 0.25, suit);
    limb(at, rot, v(0.0, hip + 0.18, 0.04), chest + v(0.0, -0.06, 0.02), 0.45, 0.3, gear);
    let head = chest + v(0.0, 0.09, 0.02);
    limb(at, rot, head, head + v(0.0, 0.24, 0.0), 0.22, 0.23, PEACH);
    limb(at, rot, head + v(0.0, 0.18, 0.0), head + v(0.0, 0.31, 0.0), 0.28, 0.29, gear);
    limb(at, rot, head + v(0.0, 0.1, 0.12), head + v(0.0, 0.16, 0.12), 0.21, 0.03, DARK);
    let grip = v(-0.13, hip + 0.34, 0.3);
    let front = if armed { v(-0.02, hip + 0.36, 0.55) } else { v(0.2, hip + 0.05, 0.1) };
    for (side, hand) in [(-0.27, grip), (0.27, front)] {
        let shoulder = chest + v(side, -0.06, 0.0);
        let elbow = (shoulder + hand) / 2.0 + v(side * 0.35, -0.14, -0.04);
        limb(at, rot, shoulder, elbow, 0.13, 0.13, suit);
        limb(at, rot, elbow, hand, 0.11, 0.11, suit);
        limb(at, rot, hand, hand + v(0.0, 0.09, 0.02), 0.1, 0.1, DARK);
    }
}

fn draw_enemies(g: &Game, mats: &[Material; 2], arms: &[Option<Rifle>; 3], rifle_parts: &[Option<Rifle>; 2],
    look: Look) {
    let turn = |yaw: f32| Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - yaw);
    // their guns glow as hot as their bodies in thermal view
    let look = Look { heat: if g.thermal { 0.8 } else { -1.0 }, ..look };
    let heat = |v: f32| if g.thermal { for m in mats { m.set_uniform("Heat", v); } };
    heat(0.8);
    for b in &g.bots {
        gl_use_material(&mats[0]);
        draw_mesh(&cube(vec3(b.pos.x, 0.006, b.pos.z), vec3(0.65, 0.004, 0.65), rgb(70, 58, 60), None));
        let lean = b.flinch * -0.8 + if b.dive > 0.0 { 0.9 } else { 0.0 };
        let rot = turn(b.yaw) * Quat::from_rotation_x(lean);
        let at = b.pos + vec3(0.0, b.lift, 0.0);
        draw_soldier(at, rot, b.crouch, b.walk, b.moving, b.weapon == 0);
        let (size, ahead) = match b.weapon { 0 => (0.95, 0.42), 1 => (0.3, 0.36), _ => (0.4, 0.45) };
        let hold = at + rot * vec3(-0.11, 1.3 - 0.38 * b.crouch, ahead);
        // at ease the muzzle points down
        let aim = rot * Quat::from_rotation_x(if b.mode == Mode::Patrol { 0.55 } else { 0.0 });
        let (fwd, up) = (aim * Vec3::Z, aim * Vec3::Y);
        if let Some(r) = arms[b.weapon].as_ref() {
            draw_model(r, Vec3::ZERO, hold, fwd, up, fwd.cross(up), size, &look);
            if b.weapon == 0 {
                for part in rifle_parts.iter().flatten() {
                    draw_model(part, Vec3::ZERO, hold, fwd, up, fwd.cross(up), size, &look);
                }
            }
        }
        if b.flash > 0.0 && b.weapon < 2 {
            gl_use_default_material();
            draw_sphere(hold + fwd * size * 0.56, 0.07, None, rgb(255, 214, 140));
        }
    }
    heat(0.35);
    gl_use_material(&mats[0]);
    for (at, barrel) in &g.props {
        let (body, band) = if *barrel { (rgb(176, 58, 46), DARK) } else { (rgb(150, 108, 74), rgb(96, 68, 48)) };
        draw_mesh(&cube(*at + vec3(0.0, 0.55, 0.0), vec3(0.8, 1.1, 0.8), body, None));
        for y in [0.25, 0.85] {
            draw_mesh(&cube(*at + vec3(0.0, y, 0.0), vec3(0.84, 0.09, 0.84), band, None));
        }
    }
    gl_use_default_material();
    if g.boom.1 > 0.0 {
        draw_sphere(g.boom.0 + vec3(0.0, 0.8, 0.0), (0.35 - g.boom.1) * 9.0 + 0.4, None,
            Color::new(1.0, 0.55, 0.15, g.boom.1 * 2.2));
    }
    if (g.mission == 1 || (g.mission == 3 && (g.stage == 0 || g.stage == 3))) && !g.thermal {
        for i in 0..260 {
            let x = ((i * 73) % 400) as f32 / 10.0 - 20.0;
            let z = ((i * 151) % 397) as f32 / 10.0 - 20.0;
            let y = 8.0 - (get_time() as f32 * 1.1 + i as f32 * 0.37) % 8.0;
            draw_line_3d(vec3(x, y, z), vec3(x + 0.02, y + 0.06, z), WHITE);
        }
    }
    gl_use_material(&mats[0]);
    for c in &g.corpses {
        let (lean, sag) = if c.knifed {
            let hit = ease(1.0 - (c.t - 0.4).abs() * 7.0);
            let fall = ((c.t - 0.8) * 2.2).clamp(0.0, 1.0).powi(2);
            (fall * 1.5 - hit * 0.22, ease((c.t - 0.45) / 0.4) * (1.0 - fall))
        } else {
            (-(c.t * 3.0).min(1.0).powi(2) * 1.5, 0.0)
        };
        let rot = turn(c.yaw) * Quat::from_rotation_x(lean);
        heat((0.75 - c.t * 0.07).max(0.15)); // bodies cool down
        draw_soldier(c.pos + vec3(0.0, 0.12, 0.0), rot, sag, 0.0, 0.0, false);
    }
}

fn draw_world<'a>(g: &Game, world: &[Mesh], mats: &[Material; 2], models: &[Option<Rifle>; 3],
    parts: &[Option<Rifle>; 11], ammo: &[Option<Rifle>; 4], target: Option<&RenderTarget>, pipeline: Pipeline, shadows: &'a Texture2D) -> Look<'a> {
    let view = eye(g);
    let (dip, turn, tilt) = bodycam(g);
    let camera = Camera3D {
        position: view,
        target: view + forward(g) - vec3(0.0, g.a.vault * 0.12 + g.a.plant * 0.18 + dip, 0.0) + right_of(g) * turn,
        up: Quat::from_axis_angle(forward(g), tilt) * cam_up(g),
        fovy: fov(g),
        render_target: target.cloned(),
        ..Default::default()
    };
    set_camera(&camera);
    clear_background(if g.mission == 4 { rgb(5, 8, 16) } else if g.thermal { rgb(14, 8, 40) } else if g.mission == 3 { let m = mood(g); Color::new(m.x, m.y, m.z, 1.0) } else { rgb(168, 190, 218) });
    let flash = if g.held < 2 && g.kick > 0.55 { 1.0 } else { 0.0 };
    let light = view + forward(g) * 0.6;
    let sharp = if target.is_some() { 0.0f32 } else { 1.0f32 };
    // 0 daylight, 1 blackout with the light off, 2 blackout with it on
    let torch = forward(g).extend(if g.mission != 4 { 0.0 } else if g.torch { 2.0 } else { 1.0 });
    for (i, m) in mats.iter().enumerate() {
        m.set_uniform("Mask", if i == 0 { 1.0f32 } else { sharp });
        m.set_uniform("Eye", view);
        m.set_uniform("Fog", mood(g));
        m.set_uniform("Heat", if g.thermal { 0.12f32 } else { -1.0f32 });
        m.set_uniform("Flash", vec4(light.x, light.y, light.z, flash));
        m.set_uniform("Torch", torch);
    }

    let look = Look {
        pipeline, shadows, projection: camera.matrix(), eye: view, flash: vec4(light.x, light.y, light.z, flash),
        mask: sharp, heat: if g.thermal { 0.12 } else { -1.0 }, fog: mood(g), torch,
    };

    gl_use_material(&mats[0]);
    for mesh in world {
        draw_mesh(mesh);
    }
    if g.mission == 1 {
        draw_mesh(&cube(EXIT + vec3(0.0, 0.01, 0.0), vec3(3.0, 0.01, 3.0), SAGE, None));
        if g.stage == 0 {
            draw_mesh(&cube(INTEL + vec3(0.0, 0.25, 0.0), vec3(0.8, 0.5, 0.5), COCOA, None));
            draw_mesh(&cube(INTEL + vec3(0.0, 0.53, 0.0), vec3(0.3, 0.06, 0.2), rgb(255, 214, 140), None));
        }
    }
    if g.mission == 3 {
        if let Some(at) = goal_spot(g) {
            let orange = rgb(255, 150, 70);
            draw_mesh(&cube(at + vec3(0.0, 0.3, 0.0), vec3(0.8, 0.6, 0.6), orange, None));
            draw_mesh(&cube(at + vec3(0.0, 4.0, 0.0), vec3(0.08, 7.0, 0.08), orange, None));
        }
    }
    if g.mission == 4 {
        for (at, _) in &g.gear {
            draw_mesh(&cube(*at + vec3(0.0, 0.18, 0.0), vec3(0.55, 0.36, 0.4), rgb(98, 110, 76), None));
            draw_mesh(&cube(*at + vec3(0.0, 0.38, 0.0), vec3(0.3, 0.05, 0.12), COCOA, None));
        }
        gl_use_default_material();
        let t = get_time() as f32;
        if (t * 1.3).fract() < 0.5 {
            for (at, _) in &g.gear {
                draw_mesh(&cube(*at + vec3(0.0, 0.43, 0.0), vec3(0.06, 0.04, 0.06), rgb(90, 255, 140), None));
            }
        }
        // moon with craters, stars and circling crows
        let moon = view + vec3(0.35, 0.55, -0.75).normalize() * 80.0;
        draw_sphere(moon, 3.2, None, rgb(226, 230, 214));
        for (dx, dy, size) in [(-0.9, 0.7, 0.7), (1.0, -0.4, 0.5), (-0.2, -1.1, 0.4)] {
            draw_sphere(moon + vec3(dx, dy, 0.0) + (view - moon).normalize() * 3.0, size, None, rgb(184, 190, 184));
        }
        for i in 0..90 {
            let (a, e) = (i as f32 * 2.4, 0.2 + (i as f32 * 0.618).fract());
            let star = view + vec3(a.cos() * e.cos(), e.sin(), a.sin() * e.cos()) * 90.0;
            draw_cube(star, Vec3::splat(0.18), None, rgb(200, 210, 235));
        }
        for i in 0..7 {
            let a = t * 0.35 + i as f32 * 0.9;
            let at = vec3(a.cos() * (9.0 + i as f32), 8.0 + (a * 2.0).sin(), a.sin() * (9.0 + i as f32));
            let side = vec3(a.cos(), 0.0, a.sin()) * 0.45;
            let flap = Vec3::Y * (t * 9.0 + i as f32).sin() * 0.25;
            draw_line_3d(at, at + side + flap, BLACK);
            draw_line_3d(at, at - side + flap, BLACK);
            draw_cube(at, vec3(0.14, 0.1, 0.14), None, BLACK);
        }
        // the lamp over the door, and emergency lights that stutter
        draw_mesh(&cube(vec3(0.0, 2.95, 13.06), vec3(0.6, 0.14, 0.08), rgb(255, 214, 140), None));
        for (i, at) in [vec3(-1.96, 2.6, 3.5), vec3(1.96, 2.6, -4.0), vec3(0.0, 2.6, -13.96), vec3(-13.96, 2.6, 0.5)]
            .into_iter().enumerate() {
            if (t * 7.0 + i as f32 * 2.0).sin() + (t * 2.3 + i as f32).sin() > -1.2 {
                draw_mesh(&cube(at, vec3(0.08, 0.12, 0.08), rgb(220, 40, 30), None));
            }
        }
        gl_use_material(&mats[0]);
    }
    for c in &g.chips {
        draw_mesh(&cube(c.pos, vec3(0.04, 0.04, 0.04), c.color, None));
    }
    for p in g.pickups.iter().filter(|p| p.wait <= 0.0) {
        let at = p.pos + vec3(0.0, 0.45 + (get_time() as f32 * 2.5).sin() * 0.08, 0.0);
        if p.health {
            draw_mesh(&cube(at, vec3(0.6, 0.4, 0.6), CREAM, None));
            draw_mesh(&cube(at + vec3(0.0, 0.21, 0.0), vec3(0.42, 0.04, 0.13), RUST, None));
            draw_mesh(&cube(at + vec3(0.0, 0.215, 0.0), vec3(0.13, 0.04, 0.42), RUST, None));
        } else {
            draw_mesh(&cube(at, vec3(0.7, 0.4, 0.45), SAGE, None));
            draw_mesh(&cube(at, vec3(0.72, 0.1, 0.47), COCOA, None));
            // live rounds and shells standing on the ammo crate
            for (x, kind, length) in [(-0.24, 2, 0.2), (-0.13, 2, 0.2), (-0.02, 2, 0.2), (0.11, 3, 0.23), (0.23, 3, 0.23)] {
                if let Some(r) = ammo[kind].as_ref() {
                    let base = at + vec3(x, 0.2 + length / 2.0, 0.0);
                    draw_model(r, Vec3::ZERO, base, Vec3::Y, Vec3::X, Vec3::NEG_Z, length, &look);
                }
            }
        }
    }
    // the AR-9 is aimed through its own sight; other primaries switch to the flat overlay
    let holo = g.held == 0 && picked(&PRIMARY) == 0;
    if !bare(g) && g.cine <= 0.0 && (holo || is_boar(g) || !(g.held == 0 && g.a.ads > 0.85)) {
        if let Some(r) = models[g.held].as_ref() {
            let [pistol_mag, ar_mag, ar_sight, wraith_back, viper_mag, longbow_mag, shell, kestrel_slide, boar_pump, kestrel_mag, wraith_grip] = parts;
            // the Wraith's slide kicks back on each shot, and stays back when empty until you reload
            let done: f32 = 1.0 - g.a.clear / JAM_TIME;
            let racked = (g.reload > 0.0 && (0.78..0.89).contains(&reload_progress(g)))
                || (g.a.clear > 0.0 && [0.43, 0.54, 0.89].iter().any(|at: &f32| (done - *at).abs() < 0.035));
            let open = g.held == 1 && picked(&SECONDARY) == 0
                && (racked || (g.reload <= 0.0 && g.a.clear <= 0.0 && (g.guns[1].ammo == 0 || g.kick > 0.4)));
            match (open, wraith_back.as_ref()) {
                (true, Some(slide)) => {
                    draw_rifle(wraith_grip.as_ref().unwrap_or(r), g, Vec3::ZERO, &look);
                    draw_rifle(slide, g, Vec3::ZERO, &look);
                }
                _ => draw_rifle(r, g, Vec3::ZERO, &look),
            }
            // the Kestrel's slide and the Boar's pump are separate so they can be pulled back
            let action = if g.held > 1 { None }
                else if weapon_id(g.held) == 5 { kestrel_slide.as_ref().map(|m| (m, 0.09_f32)) }
                else if is_boar(g) { boar_pump.as_ref().map(|m| (m, 0.06_f32)) }
                else { None };
            if let Some((m, travel)) = action {
                draw_rifle(m, g, vec3(-travel * action_pull(g), 0.0, 0.0), &look);
            }
            if holo {
                if let Some(sight) = ar_sight { draw_rifle(sight, g, Vec3::ZERO, &look); }
            }
            let id = weapon_id(g.held.min(1));
            let none: Option<Rifle> = None;
            let mag = if g.held > 1 { None } else {
                [ar_mag, viper_mag, longbow_mag, &none, pistol_mag, kestrel_mag][id].as_ref()
            };
            if let Some(m) = mag {
                let (old, fresh, fall) = magazines(g);
                if let Some(pose) = old { draw_mag(m, g, pose, fall, &look); }
                if let Some(pose) = fresh { draw_mag(m, g, pose, 0.0, &look); }
            }
            if let (Some(sh), Some((pos, dir))) = (shell.as_ref(), shell_pose(g)) {
                let (at, fwd, up, right, size) = gun_pose(g);
                let place = at + (fwd * pos.x + up * pos.y + right * pos.z) * size;
                // turning it over swings it through vertical
                let axis = (fwd * dir + up * (1.0 - dir * dir).max(0.0).sqrt()).normalize();
                let side = right.cross(axis).normalize();
                draw_model(sh, Vec3::ZERO, place, axis, side, right, size * 0.07, &look);
            }
        }
    }
    let fwd = forward(g);
    let up = cam_up(g);
    let right = fwd.cross(up).normalize();
    for c in &g.casings {
        let at = view + right * c.at.x + up * c.at.y + fwd * c.at.z;
        let axis = Quat::from_axis_angle(right, c.spin) * fwd;
        if let Some(r) = ammo[usize::from(c.shell)].as_ref() {
            draw_model(r, Vec3::ZERO, at, axis, right.cross(axis), right, c.length, &look);
        }
    }
    gl_use_default_material();
    look
}

// one unit is one pixel on a 1280 x 720 window
fn ui() -> f32 {
    (screen_height() / 720.0).min(screen_width() / 1280.0) * 0.85
}

fn text(font: Option<&Font>, s: &str, x: f32, y: f32, size: u16, color: Color) {
    let size = (size as f32 * ui() * 1.08) as u16;
    draw_text_ex(s, x + 2.0, y + 2.0, TextParams { font, font_size: size, color: Color::new(0.0, 0.0, 0.0, 0.55 * color.a), ..Default::default() });
    draw_text_ex(s, x, y, TextParams { font, font_size: size, color, ..Default::default() });
}

fn centered(font: Option<&Font>, s: &str, y: f32, size: u16, color: Color) {
    let wide = measure_text(s, font, (size as f32 * ui() * 1.08) as u16, 1.0).width;
    text(font, s, (screen_width() - wide) / 2.0, y, size, color);
}

const AMBER: Color = rgb(255, 176, 32);
const PANEL: Color = Color::new(0.04, 0.05, 0.06, 0.72);

// a flat stat bar with its label above
fn bar(font: Option<&Font>, label: &str, value: f32, x: f32, y: f32, color: Color) {
    let u = ui();
    text(font, label, x, y - 6.0 * u, 18, LIGHTGRAY);
    draw_rectangle(x, y, 300.0 * u, 12.0 * u, Color::new(1.0, 1.0, 1.0, 0.16));
    draw_rectangle(x, y, 300.0 * u * value.clamp(0.0, 1.0), 12.0 * u, color);
}

fn draw_sight(g: &Game) {
    let (w, h) = (screen_width(), screen_height());
    let unit = h / 720.0;
    let t = get_time() as f32;
    let a = &g.a;
    let shift = vec2(
        -a.sway.x * 420.0 + a.step.sin() * a.moving * 16.0 - a.strafe * 18.0,
        a.sway.y * 320.0 + a.step.cos().abs() * a.moving * 13.0 + (t * 1.7).sin() * 3.0
            + g.kick * 22.0,
    ) * unit;
    let roll = a.strafe * 0.07 + a.sway.x * 0.35 + a.step.sin() * a.moving * 0.015;
    let dot = vec2(w / 2.0, h / 2.0);
    let turn = Vec2::from_angle(roll);
    let at = |x: f32, y: f32| dot + shift + turn.rotate(vec2(x, y));

    let r = h * 0.17 * (1.0 + g.kick * 0.04);
    let corners = [at(-r * 1.25, -r), at(r * 1.25, -r), at(r * 1.25, r), at(-r * 1.25, r)];
    for i in 0..4 {
        let (p, q) = (corners[i], corners[(i + 1) % 4]);
        draw_line(p.x, p.y, q.x, q.y, 34.0 * unit, DARK);
        draw_circle(p.x, p.y, 17.0 * unit, DARK);
    }
    // the mount runs off the bottom of the screen
    let (a1, a2) = (at(-r * 0.7, r), at(r * 0.7, r));
    let (b1, b2) = (vec2(a1.x - roll * h, h + 60.0), vec2(a2.x - roll * h, h + 60.0));
    draw_triangle(a1, a2, b2, DARK);
    draw_triangle(a1, b2, b1, DARK);

    let red = rgb(255, 80, 60);
    let (cx, cy) = (dot.x, dot.y);
    draw_circle_lines(cx, cy, 22.0 * unit, 2.0, red);
    draw_circle(cx, cy, 3.0 * unit, red);
}

fn draw_hud(g: &Game, font: Option<&Font>, has_rifle: bool, boxes: &[(Vec3, Vec3)]) {
    let u = ui();
    if g.plates > 0 || g.armor > 0 {
        text(font, &format!("ARMOR {}   PLATES {}  [4]", g.armor, g.plates), 24.0 * u, screen_height() - 150.0 * u, 22, WHITE);
    }
    if g.a.plate > 0.0 {
        let k = 1.0 - g.a.plate / PLATE_TIME;
        let (w, x, y) = (320.0 * u, screen_width() / 2.0 - 160.0 * u, screen_height() - 190.0 * u);
        let open = if k < 0.3 { k / 0.3 } else if k < 0.7 { 1.0 } else { ((1.0 - k) / 0.3).max(0.0) };
        // vest pouch, then the plate sliding down into it
        draw_rectangle(x, y, w, 190.0 * u, rgb(66, 74, 52));
        draw_rectangle(x + 30.0 * u, y + 16.0 * u, w - 60.0 * u, 34.0 * u * open, rgb(20, 22, 18));
        if (0.3..0.7).contains(&k) {
            let drop = (k - 0.3) / 0.4;
            let top = y - 170.0 * u * (1.0 - drop);
            draw_rectangle(x + 55.0 * u, top, w - 110.0 * u, 150.0 * u * (1.0 - drop * 0.8), rgb(92, 98, 104));
            for side in [30.0, 240.0] { draw_rectangle(x + side * u, top + 30.0 * u, 50.0 * u, 70.0 * u, rgb(190, 142, 112)); }
        }
        // zipper track and the hand pulling it
        let pull = x + 30.0 * u + (w - 60.0 * u) * open;
        draw_line(x + 30.0 * u, y + 16.0 * u, x + w - 30.0 * u, y + 16.0 * u, 4.0 * u, rgb(150, 150, 140));
        draw_rectangle(pull - 6.0 * u, y + 8.0 * u, 12.0 * u, 22.0 * u, rgb(220, 220, 210));
        if !(0.3..0.7).contains(&k) { draw_rectangle(pull - 10.0 * u, y + 26.0 * u, 54.0 * u, 80.0 * u, rgb(190, 142, 112)); }
    }
    let (w, h) = (screen_width(), screen_height());
    let k = g.kick * 18.0;
    // the dagger sways with you too
    let bob = g.a.step.sin() * g.a.moving * 16.0;
    let drop = g.a.equip * 220.0 + g.a.step.cos().abs() * g.a.moving * 12.0;
    let x = w * 0.66 + k + bob - g.a.sway.x * 500.0 - g.a.sprint * 90.0;
    let y = h - 170.0 + k + drop + g.a.sway.y * 400.0;
    // held weapon
    match g.held {
        _ if has_rifle => {}
        0 => {
            draw_rectangle(x - 150.0, y + 20.0, 120.0, 16.0, DARK);
            draw_rectangle(x - 40.0, y, 220.0, 62.0, COCOA);
            draw_rectangle(x + 20.0, y - 26.0, 46.0, 26.0, DARK);
            draw_rectangle(x + 30.0, y + 62.0, 42.0, 90.0, SAGE);
            draw_rectangle(x + 120.0, y + 62.0, 46.0, 110.0, DARK);
            draw_rectangle(x + 180.0, y + 10.0, 130.0, 60.0, SAGE);
        }
        1 => {
            draw_rectangle(x, y + 20.0, 170.0, 40.0, DARK);
            draw_rectangle(x + 10.0, y + 60.0, 150.0, 18.0, COCOA);
            draw_rectangle(x + 100.0, y + 78.0, 58.0, 100.0, COCOA);
        }
        _ => {
            draw_triangle(vec2(x - 60.0 - k * 4.0, y - 30.0), vec2(x + 90.0, y + 60.0),
                vec2(x + 60.0, y + 95.0), CREAM);
            draw_line(x + 55.0, y + 100.0, x + 105.0, y + 50.0, 14.0, RUST);
            draw_line(x + 82.0, y + 78.0, x + 180.0, y + 176.0, 34.0, SAGE);
        }
    }
    // crosshair, or the holographic sight when aiming the rifle
    let (cx, cy) = (w / 2.0, h / 2.0);
    if g.held == 0 && g.a.ads > 0.85 && !is_boar(g) {
        // the AR-9's sight is the 3D model, so it only needs the aiming point
        if picked(&PRIMARY) == 0 { draw_circle(cx, cy, 3.0 * h / 720.0, rgb(255, 80, 60)); }
        else { draw_sight(g); }
    } else if g.a.ads < 0.5 {
        let gap = 7.0 + g.a.moving * 7.0 + g.kick * 6.0;
        for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            draw_line(cx + dx * gap, cy + dy * gap, cx + dx * (gap + 8.0),
                cy + dy * (gap + 8.0), 2.0, CREAM);
        }
    }
    let unit = h / 720.0;
    if g.hitmark > 0.0 {
        let color = if g.killmark { RUST } else { CREAM };
        for (dx, dy) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
            draw_line(cx + dx * 8.0 * unit, cy + dy * 8.0 * unit, cx + dx * 20.0 * unit,
                cy + dy * 20.0 * unit, 4.0 * unit, color);
        }
    }
    // arrows around the crosshair point at whoever is hitting you
    for (from, left) in &g.blows {
        let to = *from - g.pos;
        let ahead = to.x * g.yaw.cos() + to.z * g.yaw.sin();
        let side = -to.x * g.yaw.sin() + to.z * g.yaw.cos();
        let angle = side.atan2(ahead);
        let out = vec2(angle.sin(), -angle.cos());
        let across = vec2(-out.y, out.x);
        let base = vec2(cx, cy) + out * 120.0 * unit;
        draw_triangle(base + out * 34.0 * unit, base + across * 22.0 * unit,
            base - across * 22.0 * unit, Color::new(0.8, 0.22, 0.15, left.min(1.0)));
    }
    if g.a.slowmo && g.a.dive > 0.2 { draw_rectangle(0.0, 0.0, w, h, Color::new(0.3, 0.5, 0.9, 0.12)); }
    if sneak_target(g).is_some() { centered(font, "F  TAKEDOWN", h * 0.73, 26, COCOA); }
    let ahead = vec3(g.yaw.cos(), 0.0, g.yaw.sin());
    if g.vault.is_none() && g.a.dive <= 0.0 && g.pos.y < EYE + 1.0 && find_vault(g.pos, ahead, boxes).is_some() {
        centered(font, "SPACE  VAULT", h * 0.68, 26, COCOA);
    }
    if g.mission == 4 {
        if let Some(i) = near_gear(g) { centered(font, &format!("G  COLLECT {}", g.gear[i].1), h * 0.79, 26, AMBER); }
    }
    if g.note_time > 0.0 { centered(font, g.note, h * 0.32, 34, COCOA); }
    if g.held < 2 && g.a.jam[g.held] {
        let message = if g.a.clear > 0.0 { "CLEARING JAM" } else { "GUN JAMMED - PRESS R" };
        centered(font, message, h * 0.64, 32, AMBER);
    }
    if g.hurt > 0.0 {
        draw_rectangle(0.0, 0.0, w, h, Color::new(0.75, 0.2, 0.15, g.hurt));
    }
    let gun = &g.guns[g.held];
    let u = ui();
    // health and stamina, bottom left
    draw_rectangle(24.0 * u, h - 136.0 * u, 332.0 * u, 112.0 * u, GLASS);
    draw_rectangle(24.0 * u, h - 136.0 * u, 5.0 * u, 112.0 * u, AMBER);
    let health = if g.hp < 30 { rgb(230, 60, 50) } else { WHITE };
    bar(font, &format!("HEALTH  {}", g.hp.max(0)), g.hp as f32 / 100.0, 42.0 * u, h - 104.0 * u, health);
    let stamina = 1.0 - g.a.tired;
    let color = if stamina < 0.2 { rgb(230, 60, 50) } else { AMBER };
    bar(font, "SPRINT", stamina, 42.0 * u, h - 54.0 * u, color);
    // weapon and ammo, bottom right
    let right = w - 356.0 * u;
    draw_rectangle(right, h - 136.0 * u, 332.0 * u, 112.0 * u, GLASS);
    draw_rectangle(w - 29.0 * u, h - 136.0 * u, 5.0 * u, 112.0 * u, AMBER);
    text(font, gun.name, right + 18.0 * u, h - 102.0 * u, 22, LIGHTGRAY);
    if gun.mag > 0 {
        let mode = fire_mode(g.held).name();
        let wide = measure_text(mode, font, (18.0 * u * 1.08) as u16, 1.0).width;
        text(font, mode, right + 314.0 * u - wide, h - 102.0 * u, 18, AMBER);
    }
    if g.reload > 0.0 && !is_boar(g) { text(font, "RELOADING", right + 18.0 * u, h - 46.0 * u, 40, AMBER); }
    else if gun.mag == 0 { text(font, "MELEE", right + 18.0 * u, h - 46.0 * u, 44, WHITE); }
    else {
        let low = if gun.ammo * 4 <= gun.mag { rgb(230, 60, 50) } else { WHITE };
        text(font, &format!("{}", gun.ammo), right + 18.0 * u, h - 42.0 * u, 64, low);
        text(font, &format!("/ {}", gun.reserve), right + 160.0 * u, h - 46.0 * u, 30, LIGHTGRAY);
    }
    if g.thermal { centered(font, "THERMAL", 44.0 * u, 28, AMBER); }
    let goal = if g.mission == 3 { story_text(g) }
        else if g.mission == 4 && g.gear.is_empty() { "GEAR SECURED - GET BACK TO THE CAGE".to_string() }
        else if g.mission == 4 { format!("COLLECT THE GEAR  {} LEFT   L: LIGHT {}", g.gear.len(), if g.torch { "ON" } else { "OFF" }) }
        else if g.mission == 2 { "TRAINING   T: live enemy".to_string() }
        else if g.mission == 0 { format!("WAVE {} / 3   KILLS {}", g.wave, g.kills) }
        else if g.stage > 0 { "GET TO THE GREEN ZONE".to_string() }
        else if g.hold > 0.0 { format!("DOWNLOADING {:.0}%", g.hold * 50.0) }
        else { "FIND THE INTEL CASE".to_string() };
    let wide = measure_text(&goal, font, (28.0 * u * 1.08) as u16, 1.0).width;
    draw_rectangle(24.0 * u, 24.0 * u, wide + 36.0 * u, 50.0 * u, GLASS);
    draw_rectangle(24.0 * u, 24.0 * u, 5.0 * u, 50.0 * u, AMBER);
    text(font, &goal, 42.0 * u, 59.0 * u, 28, WHITE);
    text(font, &format!("FPS {}", get_fps()), 26.0 * u, 102.0 * u, 20, LIGHTGRAY);
    if g.mission == 2 {
        text(font, "SPACE vault  CTRL crouch  F takedown  C dive  X slow-mo  V thermal  Q/E peek",
            26.0 * u, 130.0 * u, 18, LIGHTGRAY);
    }
    if g.headshot > 0.0 { centered(font, "HEADSHOT", h * 0.4, 40, AMBER); }
    // no map in the dark: use your ears
    if g.mission == 4 { return; }
    // minimap
    let half = 100.0 * u;
    let (mx, my, m) = (w - 124.0 * u, 124.0 * u, half / crate::half());
    draw_rectangle(mx - half, my - half, half * 2.0, half * 2.0, GLASS);
    for (c, size) in boxes {
        draw_rectangle(mx + (c.x - size.x / 2.0) * m, my + (c.z - size.z / 2.0) * m,
            size.x * m, size.z * m, Color::new(1.0, 1.0, 1.0, 0.25));
    }
    for p in g.pickups.iter().filter(|p| p.wait <= 0.0) {
        let color = if p.health { RUST } else { SAGE };
        draw_rectangle(mx + p.pos.x * m - 4.0 * u, my + p.pos.z * m - 4.0 * u, 8.0 * u, 8.0 * u, color);
    }
    if g.mission == 1 && g.stage == 0 { draw_circle(mx + INTEL.x * m, my + INTEL.z * m, 7.0 * u, AMBER); }
    for b in &g.bots { draw_circle(mx + b.pos.x * m, my + b.pos.z * m, 5.0 * u, rgb(230, 60, 50)); }
    draw_circle(mx + g.pos.x * m, my + g.pos.z * m, 6.0 * u, WHITE);
    draw_rectangle_lines(mx - half, my - half, half * 2.0, half * 2.0, 2.0 * u, AMBER);
}

const GLASS: Color = Color::new(0.02, 0.03, 0.04, 0.28);
const ROW_WIDE: f32 = 760.0;

// a see-through list row: label on the left, value on the right
fn row(font: Option<&Font>, label: &str, value: &str, y: f32, enabled: bool) -> bool {
    let u = ui();
    let (w, h) = (ROW_WIDE * u, 50.0 * u);
    let x = (screen_width() - w) / 2.0;
    let (mx, my) = mouse_position();
    let over = enabled && mx >= x && mx <= x + w && (my - y).abs() <= h / 2.0;
    ui_sound(y, over);
    let lit = glow(y, over);
    draw_rectangle(x, y - h / 2.0, w, h, blend(GLASS, Color::new(1.0, 1.0, 1.0, 0.16), lit));
    draw_rectangle(x, y + h / 2.0 - 1.0, w, 1.0, Color::new(1.0, 1.0, 1.0, 0.22));
    draw_rectangle(x, y - h / 2.0, 4.0 * u * lit, h, AMBER);
    text(font, label, x + 24.0 * u, y + 9.0 * u, 26, if enabled { WHITE } else { GRAY });
    let wide = measure_text(value, font, (26.0 * u * 1.08) as u16, 1.0).width;
    text(font, value, x + w - 24.0 * u - wide, y + 9.0 * u, 26, AMBER);
    over && is_mouse_button_released(MouseButton::Left)
}

// a row holding a draggable bar
fn slider(font: Option<&Font>, label: &str, value: &mut f32, low: f32, high: f32, y: f32, shown: &str) {
    let u = ui();
    row(font, label, shown, y, true);
    let w = 300.0 * u;
    let x = screen_width() / 2.0 - 60.0 * u;
    let (mx, my) = mouse_position();
    if is_mouse_button_down(MouseButton::Left) && (my - y).abs() < 20.0 * u && mx > x - 20.0 && mx < x + w + 20.0 {
        *value = low + ((mx - x) / w).clamp(0.0, 1.0) * (high - low);
    }
    let filled = (*value - low) / (high - low) * w;
    draw_rectangle(x, y - 2.0 * u, w, 4.0 * u, Color::new(1.0, 1.0, 1.0, 0.22));
    draw_rectangle(x, y - 2.0 * u, filled, 4.0 * u, AMBER);
    draw_rectangle(x + filled - 3.0 * u, y - 11.0 * u, 6.0 * u, 22.0 * u, WHITE);
}

// category tabs across the top, the open one underlined
fn tabs(font: Option<&Font>, names: &[&str], open: &mut usize, y: f32) {
    let u = ui();
    let wide = 248.0 * u;
    let left = (screen_width() - wide * names.len() as f32) / 2.0;
    let (mx, my) = mouse_position();
    for (i, name) in names.iter().enumerate() {
        let x = left + wide * i as f32;
        let over = mx >= x && mx < x + wide && (my - y).abs() <= 24.0 * u;
        ui_sound(y + i as f32, over);
        if over && is_mouse_button_released(MouseButton::Left) { *open = i; }
        let on = *open == i;
        draw_rectangle(x + 2.0, y - 24.0 * u, wide - 4.0, 48.0 * u, blend(GLASS, Color::new(1.0, 1.0, 1.0, 0.12), glow(y + i as f32, on || over)));
        if on { draw_rectangle(x + 2.0, y + 21.0 * u, wide - 4.0, 4.0 * u, AMBER); }
        let size = measure_text(name, font, (18.0 * u * 1.08) as u16, 1.0).width;
        text(font, name, x + (wide - size) / 2.0, y + 7.0 * u, 18, if on { WHITE } else { LIGHTGRAY });
    }
}

// menus note which sound they want; the main loop plays it
thread_local! {
    static HOVERED: std::cell::Cell<f32> = std::cell::Cell::new(-1.0);
    static UI_SOUND: std::cell::Cell<Option<Sfx>> = std::cell::Cell::new(None);
}

// how far a control's highlight has faded in, 0..1
fn glow(id: f32, over: bool) -> f32 {
    thread_local! { static GLOW: std::cell::RefCell<HashMap<u32, f32>> = Default::default(); }
    GLOW.with(|all| {
        let mut all = all.borrow_mut();
        let t = all.entry(id.to_bits()).or_insert(0.0);
        let step = get_frame_time() * 10.0;
        *t = if over { (*t + step).min(1.0) } else { (*t - step).max(0.0) };
        *t
    })
}

fn blend(a: Color, b: Color, t: f32) -> Color {
    Color::new(a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t)
}

fn ui_sound(id: f32, over: bool) {
    let was = HOVERED.with(|h| h.get()) == id;
    if over && !was {
        HOVERED.with(|h| h.set(id));
        UI_SOUND.with(|u| u.set(Some(Sfx::Hover)));
    } else if !over && was {
        HOVERED.with(|h| h.set(-1.0));
    }
    if over && is_mouse_button_released(MouseButton::Left) { UI_SOUND.with(|u| u.set(Some(Sfx::Click))); }
}

// a menu button; true on the frame it is clicked
fn button(font: Option<&Font>, label: &str, y: f32, enabled: bool) -> bool {
    let u = ui();
    let (w, h) = (460.0 * u, 54.0 * u);
    let x = (screen_width() - w) / 2.0;
    let (mx, my) = mouse_position();
    let over = enabled && mx >= x && mx <= x + w && (my - y).abs() <= h / 2.0;
    ui_sound(y, over);
    let lit = glow(y, over);
    draw_rectangle(x, y - h / 2.0, w, h, blend(PANEL, AMBER, lit));
    draw_rectangle(x, y - h / 2.0, 5.0 * u, h, if enabled { AMBER } else { GRAY });
    let color = if over { BLACK } else if enabled { WHITE } else { GRAY };
    centered(font, label, y + 10.0 * u, 30, color);
    over && is_mouse_button_released(MouseButton::Left)
}

// the first map, drawn from its own obstacles; true when clicked
fn map_card(font: Option<&Font>, boxes: &[(Vec3, Vec3)], x: f32, id: f32, name: &str, info: &str,
    art: Option<&Texture2D>) -> bool {
    let (w, h) = (380.0 * ui(), screen_height() * 0.54);
    let y = screen_height() * 0.22;
    let (mx, my) = mouse_position();
    let over = mx >= x && mx <= x + w && my >= y && my <= y + h;
    ui_sound(id, over);
    draw_rectangle(x, y, w, h, blend(GLASS, AMBER, glow(id, over)));
    let side = (h - 110.0 * ui()).min(w - 40.0 * ui());
    let (cx, cy, m) = (x + w / 2.0, y + 20.0 * ui() + side / 2.0, side / 2.0 / boxes.iter().fold(HALF, |a, (c, s)| a.max(c.x.abs() + s.x / 2.0).max(c.z.abs() + s.z / 2.0)));
    draw_rectangle(cx - side / 2.0, cy - side / 2.0, side, side, CREAM);
    for (c, size) in boxes {
        draw_rectangle(cx + (c.x - size.x / 2.0) * m, cy + (c.z - size.z / 2.0) * m,
            size.x * m, size.z * m, if size.y > 1.5 { COCOA } else { SAGE });
    }
    if let Some(art) = art {
        draw_texture_ex(art, cx - side / 2.0, cy - side / 2.0, WHITE,
            DrawTextureParams { dest_size: Some(vec2(side, side)), ..Default::default() });
    }
    text(font, name, x + 20.0 * ui(), y + h - 46.0 * ui(), 28, if over { BLACK } else { WHITE });
    text(font, info, x + 20.0 * ui(), y + h - 16.0 * ui(), 18, if over { BLACK } else { LIGHTGRAY });
    over && is_mouse_button_released(MouseButton::Left)
}

// progress and settings are kept in two small text files next to the game
fn read_numbers(path: &str) -> Vec<f32> {
    std::fs::read_to_string(path).unwrap_or_default()
        .split_whitespace().filter_map(|v| v.parse().ok()).collect()
}

fn save_progress(g: &Game) {
    if g.mission == 2 { return; }
    let _ = std::fs::write("save.txt", format!("{} {} {}", if g.mission == 3 { g.stage } else { g.wave }, g.kills, g.mission));
}

fn saved_game() -> Option<Game> {
    let v = read_numbers("save.txt");
    if v.len() < 2 { return None; }
    if v.get(2) == Some(&3.0) {
        let mut g = story(v[0] as u32);
        g.kills = v[1] as u32;
        return Some(g);
    }
    if v.get(2) == Some(&4.0) { return Some(start(4)); }
    let mut g = start(if v.get(2) == Some(&1.0) { 1 } else { 0 });
    g.wave = (v[0] as u32).clamp(1, 3);
    g.kills = v[1] as u32;
    if g.mission == 0 { g.bots = spawn_bots(4 + g.wave * 2); }
    Some(g)
}

// a flat side view of a gun, far triangles first
fn picture(r: &Rifle, x: f32, y: f32, width: f32) {
    let mut tris: Vec<&[[f32; 6]]> = r.data.chunks_exact(3).collect();
    let depth = |t: &[[f32; 6]]| t[0][2] + t[1][2] + t[2][2];
    tris.sort_by(|a, b| depth(a).total_cmp(&depth(b)));
    for batch in tris.chunks(500) {
        let vertices: Vec<macroquad::models::Vertex> = batch.iter().flat_map(|t| t.iter()).map(|v| {
            let c = v[5].clamp(0.3, 1.0);
            macroquad::models::Vertex::new(x + v[0] * width, y - v[1] * width, 0.0, v[3], v[4], Color::new(c, c, c, 1.0))
        }).collect();
        let indices = (0..vertices.len() as u16).collect();
        draw_mesh(&Mesh { vertices, indices, texture: Some(r.texture.clone()) });
    }
}

fn conf() -> Conf {
    Conf { window_title: "Operation Frostline".to_string(), window_width: 1280,
        window_height: 720,
        // VSync off and no frame cap
        platform: macroquad::miniquad::conf::Platform { swap_interval: Some(0), ..Default::default() },
        ..Default::default() }
}

#[macroquad::main(conf)]
async fn main() {
    let font = load_ttf_font("assets/Rubik-Dirt.ttf").await.ok();
    let tex = [texture(PEACH, 32), texture(RUST, 16), texture(rgb(176, 138, 110), 62)];
    let depot = crates();
    let woods = forest();
    let mut models = [load_rifle("Vektor-AR9").await, load_rifle("Wraith-P9").await,
        load_rifle("Frostfang-Dagger").await];
    let parts = [load_rifle("Wraith-P9-Mag").await, load_rifle("Vektor-AR9-Mag").await,
        load_rifle("Vektor-AR9-Sight").await,
        load_rifle("Wraith-P9-Recoil").await,
        load_model("Viper-SMG-Mag", "Viper-SMG").await, load_model("Longbow-Mag", "Longbow").await,
        load_rifle("Shell-12g").await,
        load_model("Kestrel-Slide", "Kestrel").await, load_model("Boar-12-Pump", "Boar-12").await,
        load_model("Kestrel-Mag", "Kestrel").await];
    // casing and shell in flight, then the round and shell shown on ammo crates
    let mut ammo: [Option<Rifle>; 4] = [None, None, None, None];
    for (slot, (name, cell)) in [("Casing", 0.012), ("Shell-12g", 0.012), ("Bullet-9mm", 0.04), ("Shell-12g", 0.04)]
        .into_iter().enumerate()
    {
        ammo[slot] = load_model(name, name).await.map(|r| simplify(&r, cell));
    }
    let grip = models[1].as_ref().map(|r| part(r, false));
    let [p0, p1, p2, back, p4, p5, p6, p7, p8, p9] = parts;
    let parts = [p0, p1, p2, back.as_ref().map(|r| part(r, true)), p4, p5, p6, p7, p8, p9, grip];
    // light copies of every gun for the loadout pictures
    let mut shown = Vec::new();
    for name in ["Vektor-AR9", "Viper-SMG", "Longbow", "Boar-12", "Wraith-P9", "Kestrel"] {
        shown.push(load_rifle(name).await.map(|r| simplify(&r, 0.008)));
    }
    let yard = training_yard();
    let dark = house();
    let post = gate();
    let lit = |boxes: &[(Vec3, Vec3)]| {
        let map = bake_shadows(boxes);
        ([light_material(&map, 0.04), light_material(&map, GUN_GLOSS)], map)
    };
    let mut covers = Vec::new();
    for name in ["depot", "forest", "training"] {
        covers.push(load_texture(&format!("assets/covers/{name}.png")).await.ok());
    }
    let maps = [
        (level(&depot, &tex, 5), lit(&depot)),
        (forest_level(&woods), lit(&woods)),
        (level(&yard, &tex, 5), lit(&yard)),
        (clean_level(&post), lit(&post)),
        (clean_level(&depot), lit(&depot)),
        (house_level(&dark, &tex), lit(&dark)),
    ];
    let blur = blur_material();
    let thermal = thermal_material();
    // how shaky the thermal picture is right now
    let mut fuzz = 0.0f32;
    let gun_shader = gun_pipeline();
    let blood: Vec<Texture2D> = (0..4).map(blood_layer).collect();
    let mut target = screen_target();
    let mut blur_level = 1usize;
    let mut fullscreen = false;
    let mut settle = 0;
    let mut bleeding = 0.0f32;
    let mut view_before = vec2(0.0, 0.0);
    let vignette = vignette_texture();
    let danger = danger_texture();
    // seconds since the last heartbeat; negative while your heart is not pounding
    let mut beat = -1.0f32;
    let mut breath = 0.0f32;
    let lighter = |m: &Option<Rifle>, cell: f32| m.as_ref().map(|r| simplify(r, cell));
    let arms = [lighter(&models[0], 0.022), lighter(&models[1], 0.022), lighter(&models[2], 0.022)];
    let rifle_parts = [lighter(&parts[1], 0.012), lighter(&parts[2], 0.008)];
    // weapons not in your hands wait here
    let mut rack = Vec::new();
    for (shape, skin) in [("Viper-SMG-Body", "Viper-SMG"), ("Longbow-Body", "Longbow"), ("Boar-12-Body", "Boar-12")] {
        rack.push(load_model(shape, skin).await);
    }
    let mut side_rack = load_model("Kestrel-Body", "Kestrel").await;
    let (mut in_hand, mut in_side) = (0usize, 0usize);
    let saved_kit = read_numbers("loadout.txt");
    PRIMARY.store((saved_kit.first().copied().unwrap_or(0.0) as usize).min(3), std::sync::atomic::Ordering::Relaxed);
    SECONDARY.store((saved_kit.get(1).copied().unwrap_or(0.0) as usize).min(1), std::sync::atomic::Ordering::Relaxed);
    let mut g = new_game();
    let sounds = load_sounds().await;
    // the wind and hum that loop through the night raid
    let night = load_sound("assets/sounds/amb_night.wav").await.ok();
    let mut humming = false;
    let mut muted = false;
    let kept = read_numbers("settings.txt");
    let mut sensitivity = kept.first().copied().unwrap_or(1.0).clamp(0.2, 3.0);
    let mut volume = kept.get(1).copied().unwrap_or(1.0).clamp(0.0, 1.0);
    if let Some(level) = kept.get(2) { blur_level = (*level as usize).min(2); }
    if let Some(auto) = kept.get(3) { AUTO_RELOAD.store(*auto > 0.5, std::sync::atomic::Ordering::Relaxed); }
    let mut smoke = Smoke::default();
    let mut sparks = Sparks { glow: Some(glow_texture()), add: Some(flame_material()), ..Default::default() };
    let mut smoke_on = kept.get(4).is_some_and(|v| *v > 0.5);
    REALISTIC.store(kept.get(5).is_some_and(|v| *v > 0.5), std::sync::atomic::Ordering::Relaxed);
    let mut view_angle = kept.get(6).copied().unwrap_or(45.0).clamp(40.0, 110.0);
    FOV.store(view_angle.round() as u32, std::sync::atomic::Ordering::Relaxed);
    // fades each menu screen in
    let mut fade = 0.0f32;
    let mut state = State::Menu;
    let mut tab = 0usize;
    // which mission card the list is scrolled to, and where it has got to
    let (mut card, mut slide_at) = (0.0f32, 0.0f32);
    let mut back = State::Menu;
    // true while g holds a round that isn't over
    let mut live = false;
    let mut last: Vec2 = mouse_position().into();

    loop {
        let dt = get_frame_time().min(0.05);
        let now: Vec2 = mouse_position().into();
        let mut mouse = now - last;
        last = now;
        let f = font.as_ref();
        let was = state;
        // put the chosen models in your hands (rack slot n-1 holds whichever weapon n is not)
        let want = picked(&PRIMARY);
        if want != in_hand {
            if in_hand > 0 { std::mem::swap(&mut models[0], &mut rack[in_hand - 1]); }
            if want > 0 { std::mem::swap(&mut models[0], &mut rack[want - 1]); }
            in_hand = want;
        }
        if picked(&SECONDARY) != in_side {
            std::mem::swap(&mut models[1], &mut side_rack);
            in_side = picked(&SECONDARY);
        }
        let (boxes, (world, mats)) = match g.mission {
            0 => (&depot, &maps[0]),
            1 => (&woods, &maps[1]),
            2 => (&yard, &maps[2]),
            4 => (&dark, &maps[5]),
            _ => match g.stage {
                1 => (&post, &maps[3]),
                2 => (&depot, &maps[4]),
                _ => (&woods, &maps[1]),
            },
        };
        let mut toggle_screen = is_key_pressed(KeyCode::F11);
        if is_key_pressed(KeyCode::B) { blur_level = (blur_level + 1) % 3; }
        if is_key_pressed(KeyCode::M) { muted = !muted; }
        // ignore the mouse jump while the window changes size or the cursor is captured
        if settle > 0 {
            settle -= 1;
            mouse = Vec2::ZERO;
            if settle == 0 && state == State::Play { set_cursor_grab(true); }
        }
        if target.texture.width() != screen_width().floor() || target.texture.height() != screen_height().floor() {
            target = screen_target();
        }

        if state == State::Play {
            let slow = if g.a.slowmo && g.a.dive > 0.2 { 0.35 } else { 1.0 };
            if g.cine > 0.0 {
                // flyover that lands in your own eyes
                g.cine -= dt;
                if is_key_pressed(KeyCode::Space) || is_key_pressed(KeyCode::Enter) { g.cine = 0.0; }
                let k = (1.0 - g.cine / CINE).clamp(0.0, 1.0);
                let k = k * k * (3.0 - 2.0 * k);
                g.pos = vec3(-15.0, 12.0, 6.0).lerp(vec3(0.0, EYE, 17.0), k);
                g.yaw = -0.7 - (std::f32::consts::FRAC_PI_2 - 0.7) * k;
                g.pitch = -0.6 * (1.0 - k);
            } else {
                update(&mut g, &boxes, mouse * sensitivity, dt * slow);
            }
            if g.done {
                if g.stage < 3 {
                    let kills = g.kills;
                    g = story(g.stage + 1);
                    g.kills = kills;
                    save_progress(&g);
                } else {
                    state = State::Won;
                }
            }
            // under 15 HP the heart pounds, faster the closer you are to death
            if g.hp > 0 && g.hp < 15 && g.cine <= 0.0 {
                if beat < 0.0 || beat + dt >= 0.55 + 0.035 * g.hp as f32 {
                    beat = 0.0;
                    g.sfx.push((Sfx::Heartbeat, 1.0));
                } else {
                    beat += dt;
                }
            } else {
                beat = -1.0;
            }
            // gasping for air under 15% stamina
            breath -= dt;
            if g.hp > 0 && g.a.tired > 0.85 && g.cine <= 0.0 && breath <= 0.0 {
                g.sfx.push((Sfx::Pant, 0.9));
                breath = 1.1;
            }
            play_queued(&sounds, &mut g.sfx, muted, volume);
            if g.hp <= 0 { state = State::Lost; }
            if g.mission == 1 && g.stage == 2 && state == State::Play { state = State::Won; }
            if g.mission == 4 && g.gear.is_empty() && g.pos.z > 13.5 && g.pos.x.abs() < 3.0 && state == State::Play { state = State::Won; }
            if g.mission == 0 && g.bots.is_empty() && state == State::Play {
                if g.wave < 3 {
                    g.wave += 1;
                    g.bots = spawn_bots(4 + g.wave * 2);
                    g.hp = (g.hp + 40).min(100);
                    g.guns = guns();
                    save_progress(&g);
                } else {
                    state = State::Won;
                }
            }
            if state == State::Won || state == State::Lost {
                live = false;
                // a story death keeps the checkpoint
                if !(g.mission == 3 && state == State::Lost) { let _ = std::fs::remove_file("save.txt"); }
            } else if is_key_pressed(KeyCode::Escape) {
                state = State::Paused;
            }
        } else if is_key_pressed(KeyCode::Escape) {
            state = match state {
                State::Paused => State::Play,
                State::Settings => back,
                _ => State::Menu,
            };
        }

        // old smoke never carries into another round
        if !smoke_on || !matches!(state, State::Play | State::Paused | State::Settings) {
            smoke = Smoke::default();
        }

        let (w, h) = (screen_width(), screen_height());
        clear_background(rgb(14, 18, 22));
        let in_world = matches!(was, State::Play | State::Paused | State::Won | State::Lost) || (was == State::Settings && back == State::Paused);
        if in_world {
            // blur follows how fast you turn, plus a rush when sprinting or diving
            let looking = vec2(g.yaw, g.pitch);
            let turned = looking - view_before;
            view_before = looking;
            let blurring = blur_level > 0 && state == State::Play;
            let look = draw_world(&g, world, &mats.0, &models, &parts, &ammo,
                if blurring || g.thermal { Some(&target) } else { None }, gun_shader, &mats.1);
            draw_enemies(&g, &mats.0, &arms, &rifle_parts, look);
            gl_use_default_material();
            // hidden while a flat scope overlay replaces the gun
            let scoped = g.held == 0 && picked(&PRIMARY) != 0 && !is_boar(&g) && g.a.ads > 0.85;
            if g.cine <= 0.0 {
                if state == State::Play { sparks.update(&g, dt); }
                if g.held < 2 && !scoped { sparks.draw(&g); }
            }
            if smoke_on && g.cine <= 0.0 {
                if state == State::Play { smoke.update(&g, dt); }
                if g.held < 2 && !scoped { smoke.draw(&g); }
            }
            for t in &g.tracers {
                draw_line_3d(t.0, t.1, rgb(255, 226, 160));
            }
            set_default_camera();
            let mut streak = Vec3::ZERO;
            if blurring {
                let power = blur_level as f32 * 0.5 * ((1.0 / 60.0) / dt.max(0.001)).min(2.0);
                let smear = vec2(turned.x * 0.45, turned.y * 0.75) * power;
                let rush = (g.a.sprint * 0.012 + g.a.dive.max(0.0) * 0.05 + g.a.vault * 0.02) * blur_level as f32;
                let smear = smear.clamp_length_max(0.06);
                streak = vec3(smear.x, smear.y, rush);
            }
            if g.thermal {
                // turning and running make the sensor blur, then it settles
                let motion = if state == State::Play {
                    (turned.length() / dt.max(0.001) * 0.35 + g.a.moving * 0.45 + g.a.sprint * 0.35
                        + g.a.dive.max(0.0)).min(1.0)
                } else { 0.0 };
                fuzz = approach(fuzz, motion, 8.0, dt);
                thermal.set_uniform("Info", vec4(fuzz, get_time() as f32 % 100.0, w, h));
                // its own smear, so it works even with motion blur off
                let drag = (turned * (1.0 / 60.0) / dt.max(0.001)).clamp_length_max(0.09);
                draw_blurred(&thermal, &target, vec3(drag.x * 1.2, drag.y * 1.6, streak.z));
            } else if blurring {
                draw_blurred(&blur, &target, streak);
            }
            let lost = (100 - g.hp.max(0)) as f32 / 100.0;
            bleeding = approach(bleeding, lost, 5.0, dt);
            draw_texture_ex(&vignette, 0.0, 0.0, WHITE,
                DrawTextureParams { dest_size: Some(vec2(w, h)), ..Default::default() });
            draw_blood(&blood, bleeding);
            if state == State::Play && beat >= 0.0 {
                draw_texture_ex(&danger, 0.0, 0.0, Color::new(1.0, 1.0, 1.0, 0.3 + 0.7 * throb(beat)),
                    DrawTextureParams { dest_size: Some(vec2(w, h)), ..Default::default() });
            }
            let has_model = models[g.held].is_some();
            if g.cine > 0.0 { draw_cutscene(&g, f); } else if was != State::Settings { draw_hud(&g, f, has_model, &boxes); }
        } else {
            draw_rectangle(0.0, h * 0.86, w, 3.0 * ui(), AMBER);
        }

        if matches!(was, State::Paused | State::Won | State::Lost) {
            draw_rectangle(0.0, 0.0, w, h, Color::new(0.0, 0.0, 0.0, 0.35));
        }
        match was {
            State::Menu => {
                centered(f, "OPERATION", h * 0.17, 62, WHITE);
                centered(f, "FROSTLINE", h * 0.33, 110, AMBER);
                let can_continue = live || read_numbers("save.txt").len() >= 2;
                if button(f, "CONTINUE", h * 0.43, can_continue) {
                    if !live {
                        if let Some(saved) = saved_game() { g = saved; live = true; }
                    }
                    if live { state = State::Play; }
                }
                if button(f, "PLAY", h * 0.52, true) { state = State::Maps; }
                if button(f, "LOADOUT", h * 0.61, true) { state = State::Loadout; }
                if button(f, "SETTINGS", h * 0.70, true) { back = State::Menu; state = State::Settings; }
                if button(f, "QUIT", h * 0.79, true) { break; }
                centered(f, "WASD move  SHIFT sprint  RIGHT CLICK aim  SPACE vault  CTRL crouch  C dive  V thermal  Q/E peek",
                    h * 0.93, 20, LIGHTGRAY);
            }
            State::Loadout => {
                centered(f, "LOADOUT", h * 0.18, 56, WHITE);
                let (a, b) = (primary(picked(&PRIMARY)), secondary(picked(&SECONDARY)));
                let mut changed = false;
                if row(f, "PRIMARY", a.name, h * 0.36, true) {
                    PRIMARY.store((picked(&PRIMARY) + 1) % 4, std::sync::atomic::Ordering::Relaxed);
                    changed = true;
                }
                centered(f, &format!("damage {}   magazine {}   range {:.0} m", a.damage, a.mag, a.range), h * 0.44, 22, WHITE);
                if row(f, "SECONDARY", b.name, h * 0.56, true) {
                    SECONDARY.store((picked(&SECONDARY) + 1) % 2, std::sync::atomic::Ordering::Relaxed);
                    changed = true;
                }
                centered(f, &format!("damage {}   magazine {}   range {:.0} m", b.damage, b.mag, b.range), h * 0.64, 22, WHITE);
                if let Some(r) = shown[picked(&PRIMARY)].as_ref() { picture(r, w * 0.17, h * 0.36, 280.0 * ui()); }
                if let Some(r) = shown[4 + picked(&SECONDARY)].as_ref() { picture(r, w * 0.17, h * 0.60, 150.0 * ui()); }
                if changed {
                    g.guns = guns();
                    g.reload = 0.0;
                    let _ = std::fs::write("loadout.txt", format!("{} {}", picked(&PRIMARY), picked(&SECONDARY)));
                }
                if row(f, "BACK", "", h * 0.82, true) { state = State::Menu; }
            }
            State::Maps => {
                centered(f, "SELECT MAP", h * 0.15, 56, WHITE);
                let u = ui();
                let wheel = mouse_wheel().1;
                if wheel < 0.0 || is_key_pressed(KeyCode::D) || is_key_pressed(KeyCode::Right) { card += 1.0; }
                if wheel > 0.0 || is_key_pressed(KeyCode::A) || is_key_pressed(KeyCode::Left) { card -= 1.0; }
                row(f, "SCROLL FOR MORE", "A / D", h * 0.83, false);
                card = card.clamp(0.0, 2.0);
                slide_at += (card - slide_at) * (1.0 - (-12.0 * dt).exp());
                let cards = [(&depot, "FROSTLINE DEPOT", "3 waves", covers[0].as_ref()),
                    (&woods, "COLD EXTRACT", "frozen forest raid", covers[1].as_ref()),
                    (&yard, "TRAINING YARD", "practise everything", covers[2].as_ref()),
                    (&post, "STORY: FROSTLINE", "four chapters", None),
                    (&dark, "NIGHT RAID", "collect the gear in the dark", None)];
                let mut pick = None;
                for (i, (boxes, name, info, art)) in cards.into_iter().enumerate() {
                    let x = w / 2.0 + (-590.0 + (i as f32 - slide_at) * 400.0) * u;
                    if map_card(f, boxes, x, 10000.0 + i as f32, name, info, art) { pick = Some(i); }
                }
                if let Some(i) = pick {
                    g = match i { 3 => story(0), 4 => start(4), _ => start(i as u32) };
                    live = true;
                    save_progress(&g);
                    state = State::Play;
                }
                if row(f, "BACK", "", h * 0.93, true) { state = State::Menu; }
            }
            State::Settings => {
                centered(f, "SETTINGS", h * 0.13, 52, WHITE);
                tabs(f, &["DISPLAY", "AUDIO", "MOUSE & CONTROLS", "GAMEPLAY", "ADVANCED"], &mut tab, h * 0.22);
                let on = |yes: bool| if yes { "ON" } else { "OFF" };
                match tab {
                    0 => {
                        if row(f, "FULLSCREEN", on(fullscreen), h * 0.34, true) { toggle_screen = true; }
                        if row(f, "MOTION BLUR", ["OFF", "LOW", "HIGH"][blur_level], h * 0.42, true) { blur_level = (blur_level + 1) % 3; }
                        let shown = format!("{view_angle:.0}");
                        slider(f, "FIELD OF VIEW", &mut view_angle, 40.0, 110.0, h * 0.50, &shown);
                        FOV.store(view_angle.round() as u32, std::sync::atomic::Ordering::Relaxed);
                    }
                    1 => {
                        if row(f, "SOUND", on(!muted), h * 0.34, true) { muted = !muted; }
                        let shown = format!("{:.0}%", volume * 100.0);
                        slider(f, "VOLUME", &mut volume, 0.0, 1.0, h * 0.42, &shown);
                        // play a sample when you let go, so you can judge the volume
                        if is_mouse_button_released(MouseButton::Left) && (mouse_position().1 - h * 0.42).abs() < 20.0 * ui() {
                            play_queued(&sounds, &mut vec![(Sfx::Hit, 0.85)], muted, volume);
                        }
                    }
                    2 => {
                        let shown = format!("{:.0}%", sensitivity * 100.0);
                        slider(f, "SENSITIVITY", &mut sensitivity, 0.2, 3.0, h * 0.34, &shown);
                        for (i, (action, key)) in [("MOVE / SPRINT", "WASD / SHIFT"), ("AIM / FIRE", "RIGHT / LEFT CLICK"),
                            ("VAULT / CROUCH", "SPACE / CTRL"), ("DIVE / SLOW-MO DIVE", "C / X"), ("RELOAD OR CLEAR JAM", "R"),
                            ("WEAPONS / FIRE MODE", "1 2 3"), ("TAKEDOWN / THERMAL / PEEK", "F / V / Q E")].iter().enumerate() {
                            row(f, action, key, h * (0.43 + i as f32 * 0.065), false);
                        }
                    }
                    3 => {
                        if row(f, "AUTO-RELOAD", on(auto_reload()), h * 0.34, true) {
                            AUTO_RELOAD.store(!auto_reload(), std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    _ => {
                        if row(f, "BARREL SMOKE", on(smoke_on), h * 0.34, true) { smoke_on = !smoke_on; }
                        if row(f, "REALISTIC ANIMATIONS", on(realistic()), h * 0.43, true) {
                            REALISTIC.store(!realistic(), std::sync::atomic::Ordering::Relaxed);
                        }
                        centered(f, "WARNING: EXPERIMENTAL. May look odd or cause motion discomfort.", h * 0.51, 18, AMBER);
                    }
                }
                if row(f, "BACK", "ESC", h * 0.92, true) { state = back; }
            }
            State::Paused => {
                
                centered(f, "PAUSED", h * 0.3, 72, WHITE);
                if row(f, "RESUME", "", h * 0.46, true) { state = State::Play; }
                if row(f, "SETTINGS", "", h * 0.56, true) { back = State::Paused; state = State::Settings; }
                if row(f, "MAIN MENU", "", h * 0.66, true) { state = State::Menu; }
            }
            State::Won | State::Lost => {
                let title = if was == State::Won { "AREA SECURED" } else { "YOU FELL" };
                centered(f, title, h * 0.34, 90, WHITE);
                if row(f, "PLAY AGAIN", "", h * 0.5, true) {
                    g = if g.mission == 3 { story(g.stage) } else { start(g.mission) };
                    live = true;
                    save_progress(&g);
                    state = State::Play;
                }
                if row(f, "MAIN MENU", "", h * 0.6, true) { state = State::Menu; }
            }
            State::Play => {}
        }

        if let Some(sfx) = UI_SOUND.with(|u| u.take()) {
            play_queued(&sounds, &mut vec![(sfx, 0.7)], muted, volume);
        }
        if was != State::Play && is_key_pressed(KeyCode::Escape) {
            play_queued(&sounds, &mut vec![(Sfx::Click, 0.7)], muted, volume);
        }
        if toggle_screen {
            fullscreen = !fullscreen;
            set_fullscreen(fullscreen);
            if !fullscreen { request_new_screen_size(1280.0, 720.0); }
            settle = 40;
        }
        // capture the mouse only while playing
        if (state == State::Play) != (was == State::Play) {
            let playing = state == State::Play;
            set_cursor_grab(playing);
            show_mouse(!playing);
            if playing && settle < 15 { settle = 15; }
        }
        if matches!(was, State::Settings) && state != was {
            let _ = std::fs::write("settings.txt", format!("{sensitivity} {volume} {blur_level} {} {} {} {view_angle}", auto_reload() as u8, smoke_on as u8, realistic() as u8));
        }
        if let Some(sound) = &night {
            let wanted = g.mission == 4 && !muted && matches!(state, State::Play | State::Paused);
            if wanted && !humming { play_sound(sound, PlaySoundParams { looped: true, volume: volume * 0.6 }); }
            if !wanted && humming { macroquad::audio::stop_sound(sound); }
            if wanted { macroquad::audio::set_sound_volume(sound, volume * 0.6); }
            humming = wanted;
        }
        if state != was { fade = 1.0; }
        if state != State::Play && fade > 0.0 {
            draw_rectangle(0.0, 0.0, w, h, Color::new(0.05, 0.07, 0.09, fade * 0.6));
            fade -= dt * 6.0;
        }
        next_frame().await;
    }
}
