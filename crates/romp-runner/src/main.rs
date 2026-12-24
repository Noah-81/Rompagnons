mod nuzlocke;
// Passerelle romp-pkmem pas encore branché sur la boucle d'émulation.
#[allow(dead_code)]
mod pkmem_bridge;

use anyhow::Context;
use clap::Parser;
use parking_lot::Mutex;
use romp_libretro::{self as lr, HwContextProvider};
use romp_proto::frame::{self, FrameWriter, SrcFormat};
use romp_proto::msg::{AppMsg, RunnerMsg, FAST_FORWARD_UNLIMITED};
use romp_runner::achievements::Achievements;
use romp_runner::frontend::Frontend;
use romp_runner::ipc::Link;
use romp_runner::state::{self, StateManager};
use romp_runner::{archive, audio, hw_gl, hw_vulkan, perf, sandbox};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

const UNLOAD_GRACE: Duration = Duration::from_secs(2);
const RESUME_WAIT: Duration = Duration::from_secs(10);

/// Frames a core is left to run before it's given where the player left off. ARMSX2 takes a
/// state while the PS2 is still starting, and in swapping the BIOS's memory table for the game's
/// it loses mappings of a game that lays its table out its own way, such as Jak and Daxter: a
/// black screen until the game is reset. Once the game has started, the table is already its own.
fn resume_after(core: &std::path::Path) -> u64 {
    match core.file_stem().and_then(|s| s.to_str()) {
        Some("armsx2_libretro") => 300,
        _ => 0,
    }
}

/// A game that starts where the player left off, and when it's given its state.
struct Resume {
    slot: u8,
    after: u64,
    give_up: Option<Instant>,
}

impl Resume {
    /// Whether the core is still being left to start, with nothing of it shown or heard.
    fn waiting(&self, frames: u64) -> bool {
        frames < self.after
    }

    /// The slot to load once the core has run long enough, and when to stop trying: counted
    /// from the first try, as a core may take long over the frames before it.
    fn due(&mut self, frames: u64, now: Instant) -> Option<(u8, Instant)> {
        if self.waiting(frames) {
            return None;
        }
        let give_up = *self.give_up.get_or_insert(now + RESUME_WAIT);
        Some((self.slot, give_up))
    }
}

#[derive(Parser)]
#[command(name = "romp-runner")]
struct Args {
    #[arg(long)]
    core: PathBuf,
    #[arg(long)]
    rom: PathBuf,
    #[arg(long)]
    system_dir: PathBuf,
    #[arg(long)]
    save_dir: PathBuf,
    #[arg(long)]
    states_dir: PathBuf,
    #[arg(long)]
    socket: PathBuf,
    #[arg(long)]
    frames: String,
    #[arg(long)]
    load_slot: Option<u8>,
    #[arg(long)]
    jit: bool,
    /// Lets DOSBox Pure create and change the disks of installed systems, for this run.
    #[arg(long)]
    install_system: bool,
    #[arg(long)]
    vulkan: bool,
    #[arg(long, default_value_t = 100)]
    volume: u8,
    #[arg(long)]
    no_auto_state: bool,
    /// Where a disc unpacked from an archive is kept for the next launch, instead of being removed.
    #[arg(long)]
    disc_cache: Option<PathBuf>,
    #[arg(long = "option", value_parser = parse_option)]
    options: Vec<(String, String)>,
}

fn send_discs(link: &Link, core: &mut lr::Core, frontend: &mut Frontend) {
    if let Some(discs) = core.discs(frontend) {
        link.send(&RunnerMsg::Discs {
            count: discs.count,
            current: discs.current,
        });
    }
}

/// The DS main RAM, as the watch reads it directly.
struct DsMemory<'a> {
    ram: &'a [u8],
}

impl nuzlocke::WatchMemory for DsMemory<'_> {
    fn ram(&mut self) -> Option<&[u8]> {
        Some(self.ram)
    }
    fn read_virtual(&mut self, address: u32, out: &mut [u8]) -> bool {
        let start = address as usize;
        let Some(end) = start.checked_add(out.len()) else {
            return false;
        };
        let Some(bytes) = self.ram.get(start..end) else {
            return false;
        };
        out.copy_from_slice(bytes);
        true
    }
    fn title_id(&mut self) -> u64 {
        0
    }
}

/// The 3DS game's virtual memory, read through the core's Rompagnons extension. Only used on
/// the emulation thread, between two `retro_run` calls.
struct CoreMemory<'a, 'b> {
    core: &'a mut lr::Core,
    frontend: &'b mut Frontend,
}

impl nuzlocke::WatchMemory for CoreMemory<'_, '_> {
    fn ram(&mut self) -> Option<&[u8]> {
        None
    }
    fn read_virtual(&mut self, address: u32, out: &mut [u8]) -> bool {
        self.core.romp_read_memory(address, out, self.frontend)
    }
    fn title_id(&mut self) -> u64 {
        self.core.romp_title_id(self.frontend)
    }
}

/// Achievement progress is kept beside the save state it belongs to.
fn progress_path(states_dir: &std::path::Path, slot: u8) -> PathBuf {
    states_dir.join(format!("{}.achievements", state::slot_file_name(slot)))
}

fn parse_option(s: &str) -> Result<(String, String), String> {
    s.split_once('=')
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .ok_or_else(|| format!("expected KEY=VALUE, got `{s}`"))
}

/// Prototype scope: only the Azahar core is allowed to change an option while the game runs,
/// and only its internal resolution. The pinned core re-reads the variable on its next frame
/// (RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE), so no restart is needed.
fn runtime_option_allowed(core_stem: Option<&str>, key: &str, value: &str) -> bool {
    core_stem == Some("azahar_libretro")
        && key == "citra_resolution_factor"
        && matches!(value, "1" | "2" | "3" | "4" | "5")
}

/// The lowest libretro log level written: emulators' debug messages only when asked for.
fn core_log_min(rust_log: Option<&str>) -> u32 {
    let asked = rust_log.is_some_and(|filter| {
        let filter = filter.to_ascii_lowercase();
        filter.contains("debug") || filter.contains("trace")
    });
    if asked {
        0
    } else {
        1
    }
}

fn main() -> anyhow::Result<()> {
    // The app writes these lines into its own log, which adds the time.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .without_time()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
    if std::env::args().nth(1).as_deref() == Some("--probe-vulkan") {
        std::process::exit(hw_vulkan::probe().exit_code());
    }
    let args = Args::parse();
    lr::set_core_log_min(core_log_min(std::env::var("RUST_LOG").ok().as_deref()));
    #[cfg(windows)]
    unsafe {
        windows_sys::Win32::System::Com::CoInitializeEx(
            std::ptr::null(),
            windows_sys::Win32::System::Com::COINIT_MULTITHREADED as u32,
        );
    }
    if cfg!(target_os = "macos") {
        // Cores that keep data under the user's Documents or Library write it into the game's save folder instead.
        let home = core_home(&args.save_dir);
        std::fs::create_dir_all(&home).context("creating the core's home folder")?;
        std::env::set_var("CFFIXED_USER_HOME", &home);
    }
    let mut frontend = Frontend::new();
    let input = frontend.input.clone();
    lr::set_input_source(Some(std::sync::Arc::new(move |port, device, index, id| {
        input.state(port, device, index, id)
    })));
    let audio = frontend.audio.clone();
    lr::set_audio_sink(Some(std::sync::Arc::new(move |samples: &[i16]| {
        romp_runner::audio_pipe::push(&audio, samples)
    })));
    let link = Link::connect(&args.socket, frontend.input.clone()).context("connect to app")?;
    let result = run(&args, &mut frontend, &link);
    let error = result.as_ref().err().map(|e| format!("{e:#}"));
    if let Some(e) = &error {
        tracing::error!("{e}");
    }
    link.send(&RunnerMsg::Exited { error });
    if skip_exit_handlers(&args.core) {
        exit_runner(i32::from(result.is_err()), true);
    }
    result
}

// On macOS Cemu's CafeStaticVarBase destructor locks a destroyed mutex during
// __cxa_finalize, even after retro_unload_game and retro_deinit have succeeded.
// Only bypass process exit handlers in this single-game child, after reporting
// the result, or when the existing unload watchdog has to end the process.
fn skip_exit_handlers(core: &std::path::Path) -> bool {
    cfg!(target_os = "macos") && core.file_stem() == Some("cemu_libretro".as_ref())
}

fn exit_runner(code: i32, skip_handlers: bool) -> ! {
    #[cfg(unix)]
    if skip_handlers {
        // SAFETY: _exit takes just an exit status and runs no further callbacks.
        unsafe { libc::_exit(code) }
    }
    #[cfg(not(unix))]
    let _ = skip_handlers;
    std::process::exit(code)
}

fn run(args: &Args, frontend: &mut Frontend, link: &Link) -> anyhow::Result<()> {
    let frames = Arc::new(Mutex::new(
        FrameWriter::open(&args.frames).context("open frame buffer")?,
    ));
    let _ = frame::unlink(&args.frames);
    std::fs::create_dir_all(&args.save_dir)?;
    std::fs::create_dir_all(&args.states_dir)?;
    std::fs::create_dir_all(&args.system_dir)?;
    if let Some(dir) = &args.disc_cache {
        std::fs::create_dir_all(dir)?;
    }
    sandbox::create_core_cache_dirs(&args.core, &args.system_dir)
        .context("creating the core's cache folder")?;
    let system_dir = sandbox::core_system_dir(&args.core, &args.system_dir);
    lr::set_core_dirs(Some(&system_dir), Some(&args.save_dir));

    let vulkan_library = args.vulkan.then(hw_vulkan::library_path);
    let mut vulkan = None;
    // Kept apart: only the OpenGL context can grow its target (internal resolution).
    let mut gl_ctx = None;
    let hw_ctx: Option<Rc<dyn lr::HwContextProvider>> = match &vulkan_library {
        Some(library) => {
            // Cores that load Vulkan themselves find the same library through this.
            std::env::set_var("LIBVULKAN_PATH", library);
            let ctx = hw_vulkan::HwVulkanContext::create(library)
                .with_context(|| format!("Vulkan is unavailable ({})", library.display()))
                .inspect_err(|e| report_vulkan_failure(link, format!("{e:#}")))?;
            let ctx = Rc::new(ctx);
            vulkan = Some(ctx.clone());
            Some(ctx)
        }
        None => hw_gl::HwGlContext::create(hw_gl::FBO_WIDTH, hw_gl::FBO_HEIGHT)
            .map_err(|e| warn!("HW GL context unavailable: {e}"))
            .ok()
            .map(|ctx| {
                let ctx = Rc::new(ctx);
                gl_ctx = Some(ctx.clone());
                ctx as Rc<dyn lr::HwContextProvider>
            }),
    };
    if let Some(ctx) = &hw_ctx {
        // SAFETY: the shared context outlives the core and is uninstalled before it drops.
        unsafe {
            lr::install_hw_provider(ctx.as_ref() as *const dyn lr::HwContextProvider as *mut _);
        };
    }

    archive::remove_stale_scratch(&std::env::temp_dir());
    apply_sandbox(args, vulkan_library.as_deref())?;

    lr::set_memory_map_hook(Some(|map| unsafe { romp_cheevos::set_memory_map(map) }));
    let mut core = unsafe { lr::Core::load(&args.core) }.context("load core")?;
    lr::set_core_option_values(&args.options);
    let sys = core.system_info();
    frontend.cdi_controller = sys.library_name == "SAME_CDI";
    info!(core = %sys.library_name, version = %sys.library_version, "core loaded");
    let session_tag = std::process::id().to_string();
    let rom = archive::open_rom(
        &args.rom,
        &session_tag,
        args.disc_cache.as_deref(),
        sys.need_fullpath,
        &sys.valid_extensions,
        archive::opens_zips(&args.core),
        &mut |percent| link.send(&RunnerMsg::Unpacking { percent }),
    )?;
    if !archive::plays(&sys.valid_extensions, &rom.effective_path) {
        let ext = rom
            .effective_path
            .extension()
            .map_or_else(String::new, |e| format!(".{}", e.to_string_lossy()));
        let listed: Vec<String> = sys
            .valid_extensions
            .split('|')
            .map(|e| format!(".{}", e.trim()))
            .collect();
        anyhow::bail!(
            "{} can't play {ext} files. It plays {}.",
            sys.library_name,
            listed.join(", ")
        );
    }

    if args.core.file_stem().and_then(|s| s.to_str()) == Some("dosbox_pure_libretro") {
        state::hand_dos_save_over(&args.save_dir, &args.rom, &rom.effective_path);
    }

    core.init(frontend);
    core.load_game(
        lr::GameInfo {
            path: Some(rom.effective_path.as_path()),
            data: rom.bytes.as_deref(),
        },
        frontend,
    )
    .context("the core could not load this game")?;
    if let Some(reset) = lr::take_pending_hw_reset() {
        if let Some(ctx) = &hw_ctx {
            ctx.make_current();
            if let Some(gl) = &gl_ctx {
                let geometry = core.av_info(frontend).geometry;
                gl.grow_framebuffer(geometry.base_width, geometry.base_height)
                    .context("sizing the OpenGL framebuffer")?;
            }
            lr::with_frontend_installed(frontend, || ctx.prepare()).map_err(|e| {
                if let Some(reason) = ctx.failure() {
                    report_vulkan_failure(link, reason);
                }
                anyhow::anyhow!("the game's graphics could not start: {e}")
            })?;
            lr::with_frontend_installed(frontend, || unsafe { reset() });
        }
    }
    for port in 0..4 {
        core.set_controller_port_device(port, lr::RETRO_DEVICE_JOYPAD, frontend);
    }
    let (memory_data, memory_size) = core.memory_functions();
    romp_cheevos::set_core_memory(memory_data, memory_size);
    let mut achievements: Option<Achievements> = None;

    let mut saves = StateManager::new(&args.save_dir, &args.states_dir);
    saves.load_initial_sram(&mut core, frontend);
    // Some cores initialise lazily on the first run, and some boot on a thread of their own
    // and refuse a state until they have, so loading is retried for a while.
    let mut rumbled = false;
    let mut resume = args.load_slot.map(|slot| Resume {
        slot,
        after: resume_after(&args.core),
        give_up: None,
    });
    let mut frames_run: u64 = 0;
    if let Some(pending) = &mut resume {
        core.run(frontend);
        frames_run += 1;
        if let Some((slot, _)) = pending.due(frames_run, Instant::now()) {
            if saves.try_load_state(slot, &mut core, frontend).is_ok() {
                resume = None;
            }
        }
        frontend.video_dirty = false;
        frontend.hw_frame_dirty = false;
    }
    let mut volume = args.volume;
    let silent = |resume: &Option<Resume>, frames: u64| {
        resume
            .as_ref()
            .is_some_and(|pending| pending.waiting(frames))
    };

    let av = core.av_info(frontend);
    let sample_rate = av.timing.sample_rate.round() as u32;
    let buffer_ms: usize = if cfg!(target_os = "macos") { 250 } else { 500 };
    // Without a sound device the game still plays, silently, at the same pace.
    let _audio = match audio::open(sample_rate, buffer_ms) {
        Ok((output, producer)) => {
            let mut pipe = frontend.audio.lock();
            pipe.set_producer(producer);
            pipe.set_rates(sample_rate, output.rate);
            pipe.refill();
            pipe.set_volume(if silent(&resume, frames_run) {
                0
            } else {
                volume
            });
            Some(output)
        }
        Err(e) => {
            tracing::warn!("no sound, as the audio output couldn't open: {e}");
            None
        }
    };
    link.send(&RunnerMsg::Started {
        core_name: sys.library_name.clone(),
        core_version: sys.library_version.clone(),
        fps: av.timing.fps,
        sample_rate: av.timing.sample_rate,
    });
    let mut rotation = lr::rotation();
    link.send(&RunnerMsg::Rotation(rotation as u8));
    link.send(&RunnerMsg::Controllers {
        ports: lr::controller_info()
            .into_iter()
            .map(|types| types.into_iter().map(|t| (t.name, t.id)).collect())
            .collect(),
    });
    send_discs(link, &mut core, frontend);

    frontend.aspect = av.geometry.aspect_ratio;
    frontend.pending_fps = None;
    let mut frame_duration = Duration::from_secs_f64(1.0 / av.timing.fps.max(1.0));
    let mut next_frame_at = Instant::now();
    let mut paused = false;
    let mut nuzlocke: Option<nuzlocke::Watch> = None;
    // 0 at normal speed, otherwise how many times faster the game runs (`AppMsg::FastForward`).
    let mut speed: u8 = 0;
    let mut last_shown = Instant::now();
    let mut stop_requested = false;
    let mut vulkan_failure = None;
    let mut frames_shown: u64 = 0;
    let started = Instant::now();
    if let Some(ctx) = &vulkan {
        if std::env::var_os("ROMP_SYNC_READBACK").is_none() {
            ctx.start_presenter(frames.clone());
        }
    }
    let mut stats = perf::FrameStats::new(Duration::from_secs(10), Instant::now());
    loop {
        let now = Instant::now();
        if now < next_frame_at {
            std::thread::sleep(next_frame_at - now);
        }
        let wait_started = Instant::now();
        if let Some(ctx) = &vulkan {
            ctx.wait_for_image();
            if let Some(reason) = ctx.failure() {
                report_vulkan_failure(link, reason.clone());
                vulkan_failure = Some(reason);
                break;
            }
        }
        let image_wait = wait_started.elapsed();
        for msg in link.drain() {
            match msg {
                AppMsg::Pause(p) => {
                    if paused && !p {
                        stats.resume(Instant::now());
                        frontend.audio.lock().refill();
                    }
                    paused = p;
                }
                AppMsg::FastForward(s) => {
                    let mut audio = frontend.audio.lock();
                    audio.set_discard(s != 0);
                    if speed != 0 && s == 0 {
                        audio.refill();
                    }
                    drop(audio);
                    speed = s;
                    lr::set_fast_forwarding(s != 0);
                }
                AppMsg::Volume(v) => {
                    volume = v;
                    if !silent(&resume, frames_run) {
                        frontend.audio.lock().set_volume(v);
                    }
                }
                AppMsg::Key {
                    code,
                    character,
                    modifiers,
                    down,
                } => {
                    frontend.input.set_key(code, down);
                    lr::invoke_keyboard_callback(down, code, character, modifiers);
                }
                AppMsg::PortDevice { port, device } => {
                    core.set_controller_port_device(u32::from(port), device, frontend);
                    frontend.input.set_port_device(u32::from(port), device);
                }
                AppMsg::SaveSlot(slot) => {
                    let ok = saves.save_state(slot, &mut core, frontend);
                    if let (true, Some(a)) = (ok, &mut achievements) {
                        a.save_progress(&progress_path(&args.states_dir, slot));
                    }
                    link.send(&RunnerMsg::StateWritten { slot, ok });
                }
                AppMsg::LoadSlot(slot) => {
                    let blocked = achievements.as_ref().is_some_and(Achievements::hardcore);
                    let ok = !blocked && saves.load_state(slot, &mut core, frontend);
                    if let (true, Some(a)) = (ok, &mut achievements) {
                        a.load_progress(&progress_path(&args.states_dir, slot));
                    }
                    link.send(&RunnerMsg::StateLoaded { slot, ok });
                    send_discs(link, &mut core, frontend);
                }
                AppMsg::Shutdown => stop_requested = true,
                AppMsg::ChangeDisc(index) => {
                    if !core.change_disc(frontend, index) {
                        warn!("couldn't change to disc {}", index + 1);
                    }
                    send_discs(link, &mut core, frontend);
                }
                AppMsg::Reset => {
                    core.reset(frontend);
                    if let Some(a) = &mut achievements {
                        a.reset();
                    }
                }
                AppMsg::Achievements {
                    username,
                    token,
                    hardcore,
                    console_id,
                    hash,
                } => {
                    achievements = Achievements::start(
                        &username,
                        &token,
                        hardcore,
                        console_id,
                        hash,
                        (&sys.library_name, &sys.library_version),
                    );
                }
                AppMsg::ListAchievements => {
                    let list = achievements
                        .as_mut()
                        .map(Achievements::list)
                        .unwrap_or_default();
                    link.send(&RunnerMsg::AchievementList(list));
                }
                AppMsg::AchievementsResponse { id, status, body } => {
                    if let Some(a) = &mut achievements {
                        a.respond(id, status, &body);
                    }
                }
                AppMsg::WatchNuzlocke(layouts) => {
                    let core_name = args.core.file_stem().and_then(|s| s.to_str());
                    nuzlocke = match core_name {
                        // mGBA sert le GBA et le GB/GBC : une ROM GBA passe new_gba,
                        // une ROM GB échoue au contrôle d'en-tête et passe new_gb.
                        Some("mgba_libretro") => {
                            nuzlocke::Watch::new_gba(&rom).or_else(|| nuzlocke::Watch::new_gb(&rom))
                        }
                        Some("melondsds_libretro") => nuzlocke::Watch::new(&rom, layouts),
                        // The 3DS title id and memory come from the core's Rompagnons extension;
                        // a core without those symbols gets no live tracking, not an error.
                        Some("azahar_libretro") if core.has_romp_extension() => {
                            nuzlocke::Watch::new_3ds(layouts)
                        }
                        _ => None,
                    };
                    // Sans cette trace, un suivi qui ne démarre pas est invisible dans les journaux
                    info!(core = ?core_name, actif = nuzlocke.is_some(), "suivi Nuzlocke");
                }
                AppMsg::SetOption { key, value } => {
                    let stem = args.core.file_stem().and_then(|s| s.to_str());
                    if runtime_option_allowed(stem, &key, &value) {
                        // Marks the variable dirty: the core's next retro_run sees
                        // GET_VARIABLE_UPDATE, re-reads it and applies it, no restart.
                        lr::update_core_option(&key, &value);
                        info!(key, value, "core option changed while running");
                    } else {
                        warn!(key, value, "this option can't change while running");
                    }
                }
                AppMsg::Pad { .. } | AppMsg::Pointer { .. } | AppMsg::Mouse { .. } => {}
            }
        }
        if stop_requested {
            break;
        }
        if !paused {
            let run_started = Instant::now();
            core.run(frontend);
            let run_time = run_started.elapsed();
            // Cemu learns a title's rate after boot and can switch between menus and play.
            if let Some(fps) = frontend.pending_fps.take() {
                let period = Duration::from_secs_f64(1.0 / fps.max(1.0));
                if !period.is_zero() && period != frame_duration {
                    frame_duration = period;
                    next_frame_at = run_started;
                    info!(fps, "core changed the frame rate");
                }
            }
            for (port, strong, weak) in frontend.take_rumble() {
                if !rumbled {
                    rumbled = true;
                    info!(port, strong, weak, "the core rumbled");
                }
                link.send(&RunnerMsg::Rumble { port, strong, weak });
            }
            frames_run += 1;
            if let Some(pending) = &mut resume {
                let was_silent = pending.waiting(frames_run - 1);
                if let Some((slot, give_up)) = pending.due(frames_run, Instant::now()) {
                    match saves.try_load_state(slot, &mut core, frontend) {
                        Ok(()) => {
                            resume = None;
                            send_discs(link, &mut core, frontend);
                        }
                        Err(e) if Instant::now() > give_up => {
                            warn!("{e}");
                            resume = None;
                        }
                        Err(_) => {}
                    }
                    if was_silent {
                        frontend.audio.lock().set_volume(volume);
                    }
                }
                frontend.video_dirty = false;
                frontend.hw_frame_dirty = false;
            }
            // Fast-forwarding, a screen only shows about one frame per normal frame time: handing over
            // (and for GPU cores, reading back) every one of them would only slow the game down.
            if speed != 0 && last_shown.elapsed() < frame_duration {
                frontend.video_dirty = false;
                frontend.hw_frame_dirty = false;
            } else if frontend.video_dirty || frontend.hw_frame_dirty {
                last_shown = Instant::now();
            }
            let readback_started = Instant::now();
            if frontend.hw_frame_dirty {
                frontend.hw_frame_dirty = false;
                let w = frontend.hw_frame_width.min(frame::MAX_W);
                let h = frontend.hw_frame_height.min(frame::MAX_H);
                // A core can change geometry while drawing. Discard that frame if the
                // OpenGL target was too small, then draw into the larger target next time.
                let resized = match &gl_ctx {
                    Some(gl) => gl
                        .grow_framebuffer(w, h)
                        .context("resizing the OpenGL framebuffer")?,
                    None => false,
                };
                if let Some(ctx) = hw_ctx.as_ref().filter(|_| !resized) {
                    let queued = vulkan
                        .as_ref()
                        .is_some_and(|vk| vk.present(w, h, frontend.aspect));
                    let pixels = (!queued).then(|| ctx.readback_bgra(w, h));
                    if let Some(reason) = ctx.failure() {
                        error!(
                            frames = frames_shown,
                            ran_ms = started.elapsed().as_millis() as u64,
                            "stopping the game, as Vulkan failed"
                        );
                        report_vulkan_failure(link, reason.clone());
                        vulkan_failure = Some(reason);
                        break;
                    }
                    frames_shown += 1;
                    if let Some(pixels) = pixels {
                        frames.lock().write(
                            &pixels,
                            w,
                            h,
                            w as usize * 4,
                            SrcFormat::Xrgb8888,
                            frontend.aspect,
                        );
                    }
                }
            }
            if frontend.video_dirty {
                frontend.video_dirty = false;
                if let Some(v) = &frontend.video {
                    if let Some(ctx) = &vulkan {
                        ctx.flush_presenter();
                    }
                    frames.lock().write(
                        &v.data,
                        v.width,
                        v.height,
                        v.pitch,
                        src_format(frontend.video_format),
                        frontend.aspect,
                    );
                }
            }
            let (audio_frames, audio_fill) = frontend.audio.lock().take_stats();
            let copy = readback_started.elapsed();
            let now = Instant::now();
            if let Some(gap) = stats.frame_gap(now, frame_duration) {
                let ms = |d: Duration| d.as_secs_f64() * 1000.0;
                info!(
                    "late runner frame {frames_run}: {:.1} ms interval (target {:.1}, core {:.1}, previous image wait {:.1}, frame output {:.1} ms), audio {:.0}%",
                    ms(gap), ms(frame_duration), ms(run_time), ms(image_wait), ms(copy), audio_fill * 100.0
                );
            }
            stats.record(
                run_time,
                image_wait + copy,
                hw_ctx.as_ref().and_then(|ctx| ctx.take_readback_timing()),
                audio_frames,
                audio_fill,
            );
            if let Some(line) = stats.report(now) {
                info!("{line}");
            }
            if lr::rotation() != rotation {
                rotation = lr::rotation();
                link.send(&RunnerMsg::Rotation(rotation as u8));
            }
            if saves.tick_sram(&mut core, frontend) {
                link.send(&RunnerMsg::SramWritten);
            }
            if let Some(watch) = &mut nuzlocke {
                let team_due = watch.due(Instant::now());
                let encounter_due = watch.encounter_due();
                if team_due || encounter_due {
                    // These views stay on the emulation thread, between calls into the core.
                    let messages = if watch.is_3ds() {
                        let mut mem = CoreMemory {
                            core: &mut core,
                            frontend,
                        };
                        watch.update(&mut mem, team_due, encounter_due)
                    } else if watch.is_gba() {
                        // mGBA exposes both work RAM banks through its libretro memory map.
                        // SAFETY: the watch only reads these views, between calls into the core.
                        let (ewram, iwram) = unsafe {
                            (
                                romp_cheevos::mapped_region(0x0200_0000),
                                romp_cheevos::mapped_region(0x0300_0000),
                            )
                        };
                        watch.update_gba(
                            ewram.unwrap_or_default(),
                            iwram.unwrap_or_default(),
                            team_due,
                            encounter_due,
                        )
                    } else if watch.is_gb() {
                        // En mode GB, mGBA expose la WRAM via sa memory map libretro
                        // (banque 0 en 0xC000, banque courante en 0xD000) ;
                        // RETRO_MEMORY_SYSTEM_RAM renvoie NULL.
                        // SAFETY: the watch only reads these views, between calls into the core.
                        let (bank0, bank1) = unsafe {
                            (
                                romp_cheevos::mapped_region(0xC000),
                                romp_cheevos::mapped_region(0xD000),
                            )
                        };
                        watch.update_gb(
                            bank0.unwrap_or_default(),
                            bank1.unwrap_or_default(),
                            team_due,
                            encounter_due,
                        )
                    } else {
                        let ram =
                            unsafe { core.memory_region(lr::RETRO_MEMORY_SYSTEM_RAM, frontend) };
                        let mut mem = DsMemory {
                            ram: ram.unwrap_or_default(),
                        };
                        watch.update(&mut mem, team_due, encounter_due)
                    };
                    for message in messages.into_iter().flatten() {
                        link.send(&message);
                    }
                }
            }
        }
        if let Some(a) = &mut achievements {
            let tick = a.tick(!paused, &rom);
            for message in &tick.messages {
                link.send(message);
            }
            if tick.reset_core {
                core.reset(frontend);
            }
        }
        if frontend.shutdown {
            break;
        }
        next_frame_at += match speed {
            _ if paused => frame_duration,
            0 => frame_duration,
            FAST_FORWARD_UNLIMITED => Duration::ZERO,
            n => frame_duration / u32::from(n),
        };
        let now = Instant::now();
        if next_frame_at + frame_duration * 4 < now {
            next_frame_at = now;
        }
    }
    if let Some(ctx) = &vulkan {
        ctx.stop_presenter();
    }
    if stop_requested || vulkan_failure.is_some() {
        // A core may never finish unloading, least of all one whose graphics device is gone.
        let scratch = archive::scratch_dir(&session_tag);
        let code = i32::from(vulkan_failure.is_some());
        let skip_handlers = skip_exit_handlers(&args.core);
        std::thread::spawn(move || {
            std::thread::sleep(UNLOAD_GRACE);
            let _ = std::fs::remove_dir_all(scratch);
            exit_runner(code, skip_handlers);
        });
    }
    if stop_requested {
        saves.save_on_shutdown(&mut core, frontend, !args.no_auto_state);
    } else {
        // A state taken without a working graphics device may not load again.
        saves.flush_sram(&mut core, frontend);
    }
    core.unload_game(frontend);
    lr::uninstall_hw_provider();
    drop(core);
    let _ = std::fs::remove_dir_all(archive::scratch_dir(&session_tag));
    match vulkan_failure {
        Some(reason) => Err(anyhow::anyhow!("Vulkan failed: {reason}")),
        None => Ok(()),
    }
}

fn report_vulkan_failure(link: &Link, reason: String) {
    link.send(&RunnerMsg::VulkanFailed { reason });
}

fn src_format(format: lr::PixelFormat) -> SrcFormat {
    match format {
        lr::PixelFormat::Xrgb8888 => SrcFormat::Xrgb8888,
        lr::PixelFormat::Rgb565 => SrcFormat::Rgb565,
        lr::PixelFormat::Rgb1555 => SrcFormat::Rgb1555,
    }
}

fn core_home(save_dir: &std::path::Path) -> PathBuf {
    save_dir.join("home")
}

fn apply_sandbox(args: &Args, vulkan_library: Option<&std::path::Path>) -> anyhow::Result<()> {
    if std::env::var_os("ROMP_NO_SANDBOX").is_some() {
        warn!("sandbox disabled by ROMP_NO_SANDBOX");
        return Ok(());
    }
    let canon = |p: &PathBuf| dunce::canonicalize(p).unwrap_or_else(|_| p.clone());
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"));
    let disc_cache = args.disc_cache.as_ref().map(canon);
    sandbox::apply(&sandbox::SandboxParams {
        rom_path: &canon(&args.rom),
        core_path: &canon(&args.core),
        socket_path: &args.socket,
        system_dir: &canon(&args.system_dir),
        save_dir: &canon(&args.save_dir),
        disc_cache: disc_cache.as_deref(),
        home_dir: &home,
        vulkan_library,
        needs_jit: args.jit,
        installs_system: args.install_system,
        permissive_mach: std::env::var_os("ROMP_SANDBOX_PERMISSIVE_MACH").is_some(),
        permissive_read: std::env::var_os("ROMP_SANDBOX_PERMISSIVE_READ").is_some(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_armsx2_is_left_to_start_before_it_resumes() {
        let core = |name: &str| resume_after(std::path::Path::new(name));
        assert_eq!(core("/c/armsx2/armsx2_libretro.dylib"), 300);
        assert_eq!(core("/c/pcsx2/pcsx2_libretro.so"), 0);
        assert_eq!(core("/c/snes9x/snes9x_libretro.dll"), 0);
    }

    #[test]
    fn a_resume_waits_for_its_frames_and_then_counts_its_tries_from_the_first() {
        let start = Instant::now();
        let mut resume = Resume {
            slot: 0,
            after: 300,
            give_up: None,
        };
        assert!(resume.waiting(299));
        assert_eq!(resume.due(299, start), None);
        assert!(!resume.waiting(300));
        assert_eq!(resume.due(300, start), Some((0, start + RESUME_WAIT)));
        let later = start + Duration::from_secs(3);
        assert_eq!(resume.due(301, later), Some((0, start + RESUME_WAIT)));

        let mut at_once = Resume {
            slot: 2,
            after: 0,
            give_up: None,
        };
        assert!(!at_once.waiting(1));
        assert_eq!(at_once.due(1, start), Some((2, start + RESUME_WAIT)));
    }

    #[test]
    fn emulator_debug_messages_are_left_out_unless_asked_for() {
        assert_eq!(core_log_min(None), 1);
        assert_eq!(core_log_min(Some("info")), 1);
        assert_eq!(core_log_min(Some("romp=warn")), 1);
        assert_eq!(core_log_min(Some("debug")), 0);
        assert_eq!(core_log_min(Some("info,romp_runner=TRACE")), 0);
    }

    #[test]
    fn cores_get_a_home_inside_the_game_save_folder() {
        let save = std::path::Path::new("/data/saves/server-1/7");
        assert_eq!(
            core_home(save),
            PathBuf::from("/data/saves/server-1/7/home")
        );
    }

    #[test]
    fn options_parse_as_key_value() {
        assert_eq!(
            parse_option("puae_kickstart=auto"),
            Ok(("puae_kickstart".into(), "auto".into()))
        );
        assert_eq!(parse_option("a=b=c"), Ok(("a".into(), "b=c".into())));
        assert!(parse_option("novalue").is_err());
    }

    #[test]
    fn only_azahar_resolution_changes_at_runtime() {
        assert!(runtime_option_allowed(
            Some("azahar_libretro"),
            "citra_resolution_factor",
            "5"
        ));
        assert!(runtime_option_allowed(
            Some("azahar_libretro"),
            "citra_resolution_factor",
            "1"
        ));
        assert!(!runtime_option_allowed(
            Some("azahar_libretro"),
            "citra_resolution_factor",
            "0"
        ));
        assert!(!runtime_option_allowed(
            Some("azahar_libretro"),
            "citra_resolution_factor",
            "6"
        ));
        assert!(!runtime_option_allowed(
            Some("azahar_libretro"),
            "citra_resolution_factor",
            "wide"
        ));
        assert!(!runtime_option_allowed(
            Some("azahar_libretro"),
            "citra_layout_option",
            "single_screen"
        ));
        assert!(!runtime_option_allowed(
            Some("mgba_libretro"),
            "citra_resolution_factor",
            "5"
        ));
        assert!(!runtime_option_allowed(
            None,
            "citra_resolution_factor",
            "5"
        ));
    }
}
