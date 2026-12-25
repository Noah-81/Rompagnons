use crate::cores::ScreenLayout;
use crate::gamepads::Gamepads;
use crate::input::{self, map_key, Command, Controls, KeyAction};
use crate::mapping::{Hotkey, Mappings};
use crate::paths;
use crate::players::{Assignments, KEYBOARD};
use crate::ports;
use crate::prefs::{Preferences, FAST_FORWARD_SPEEDS};
use crate::restore::{Observed, Placement};
use crate::session::{Session, SessionConfig, SessionEvent};
use crate::GameWindow;
use crate::{GameGeometry, GameRect, LookRow, PortRow};
use anyhow::Context;
use romp_proto::msg::{
    AppMsg, NuzlockeEncounter, NuzlockeLayouts, NuzlockeTeam, RunnerMsg, FAST_FORWARD_UNLIMITED,
};
use slint::{ComponentHandle, Image, Rgba8Pixel, SharedPixelBuffer, Timer, TimerMode};
use slint::{ModelRc, VecModel};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::path::PathBuf;
use std::rc::{Rc, Weak};
use std::sync::mpsc;
use std::time::Duration;
use tokio::sync::watch;
use tr::tr;

pub type MissingKey = Box<dyn FnOnce(&GameWindow)>;
pub type SavePorts = Box<dyn Fn(Vec<(u8, u32)>)>;
/// A key change made from the pause menu's key panel, handed to the main window so it lands
/// in the one `Mappings` it owns and is saved under the same `mappings` key. Returns what
/// the assignment did, so the panel can say so.
pub type SaveMapping = Box<dyn Fn(KeyEdit) -> crate::mapping::Assigned>;

/// One key capture in the pause menu's key panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyEdit {
    /// A game button of one console, by the key exactly as pressed.
    ConsoleButton {
        console: String,
        button: u32,
        key: String,
    },
    /// A global shortcut, modifiers included.
    Hotkey(Hotkey, String),
}

pub type VolumeChanged = Box<dyn Fn(u8)>;
pub type PopupsChanged = Box<dyn Fn(u8, u8)>;
pub type SavePlacement = Box<dyn Fn(usize, &Observed)>;
pub type ScreenshotTaken = Box<dyn Fn(PathBuf)>;
/// Told the resolution factor chosen for this game in the pause menu, or `None` when it goes
/// back to following the console's setting.
pub type ResolutionChanged = Box<dyn Fn(Option<u8>)>;

/// How a console is drawn, and where the player's changes to it are kept.
pub struct LookOptions {
    pub platform: String,
    pub choice: crate::looks::Choice,
    pub shaders: PathBuf,
    pub changed: Box<dyn Fn(crate::looks::Choice)>,
}
type Saved = Result<PathBuf, String>;

/// How a game's Vulkan graphics let it down.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphicsFailure {
    /// The runner said so, and why.
    Reported(String),
    /// The runner died without a word before showing a frame, as a graphics driver can make it.
    Unconfirmed,
}

pub type GraphicsFailed = Box<dyn Fn(GraphicsFailure)>;

pub struct GameOptions {
    pub core: PathBuf,
    pub rom: PathBuf,
    pub save_dir: PathBuf,
    pub states_dir: PathBuf,
    pub title: String,
    pub jit: bool,
    pub vulkan: bool,
    /// A run in which the emulator may install a system.
    pub install_system: bool,
    /// Where the game's disc stays once unpacked from an archive, when the player keeps them.
    pub disc_cache: Option<PathBuf>,
    /// Told when Vulkan fails, for a game that can be played again without it; the game then
    /// closes by itself.
    pub graphics_failed: Option<GraphicsFailed>,
    pub missing_key: Option<MissingKey>,
    pub first_frame: Box<dyn Fn()>,
    pub options: Vec<(String, String)>,
    pub screen_layout: ScreenLayout,
    pub gamepads: Rc<RefCell<Gamepads>>,
    pub players: Rc<RefCell<Assignments>>,
    pub prefs: Preferences,
    pub load_slot: Option<u8>,
    pub auto_state: bool,
    /// Whether the emulator's save states bring a game back; without them there are no slots.
    pub states: bool,
    pub mappings: Rc<RefCell<Mappings>>,
    /// The platform slug of the running game, so the key panel edits that console's layer.
    pub platform: String,
    /// The platform's display name, for the key panel's titles.
    pub platform_name: String,
    pub save_mapping: SaveMapping,
    pub nintendo: bool,
    pub mouse: bool,
    pub computer: bool,
    pub port_devices: Vec<(u8, u32)>,
    pub save_ports: SavePorts,
    pub volume_changed: VolumeChanged,
    pub fast_forward_changed: Box<dyn Fn(u8)>,
    pub popups_changed: PopupsChanged,
    pub placements: Vec<Option<Placement>>,
    pub save_placement: SavePlacement,
    pub screenshot_taken: ScreenshotTaken,
    pub achievements: Option<crate::achievements::popups::Launch>,
    pub look: Option<LookOptions>,
    pub smoke: Option<crate::smoke::Smoke>,
    /// This game's saved internal resolution factor, when it has one; Azahar only.
    pub resolution_override: Option<u8>,
    pub resolution_changed: ResolutionChanged,
}

pub struct CoreGame {
    game: Rc<Game>,
    _timer: Timer,
}

struct Nuzlocke {
    layouts: Option<mpsc::Receiver<NuzlockeLayouts>>,
    team: watch::Sender<Option<NuzlockeTeam>>,
    encounters: tokio::sync::mpsc::UnboundedSender<(i32, NuzlockeEncounter)>,
}

pub enum RunningGame {
    Core(CoreGame),
    External(crate::external::Running),
}

impl RunningGame {
    pub fn watch_nuzlocke(
        &self,
        layouts: mpsc::Receiver<NuzlockeLayouts>,
        team: watch::Sender<Option<NuzlockeTeam>>,
        encounters: tokio::sync::mpsc::UnboundedSender<(i32, NuzlockeEncounter)>,
    ) -> Option<slint::Weak<GameWindow>> {
        let Self::Core(core) = self else {
            return None;
        };
        *core.game.nuzlocke.borrow_mut() = Some(Nuzlocke {
            layouts: Some(layouts),
            team,
            encounters,
        });
        Some(core.game.primary().as_weak())
    }

    pub fn wait_exit(&self, timeout: Duration) -> bool {
        match self {
            Self::Core(core) => core.game.session.borrow().wait_exit(timeout),
            Self::External(running) => running.wait_exit(timeout),
        }
    }

    pub fn apply_prefs(&self, prefs: &Preferences) {
        if let Self::Core(core) = self {
            core.game.apply_prefs(prefs);
        }
    }

    pub fn save_placements(&self) {
        if let Self::Core(core) = self {
            core.game.save_placements();
        }
    }

    /// Shows a line in the game's window for long enough to read.
    pub fn notify(&self, text: &str) {
        if let Self::Core(core) = self {
            flash_for(core.game.primary(), text.to_string(), NOTICE_FOR);
        }
    }
}

pub fn run(
    core: PathBuf,
    rom: PathBuf,
    jit: bool,
    vulkan: bool,
    smoke: Option<PathBuf>,
) -> anyhow::Result<()> {
    let core_id = core
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_suffix("_libretro"))
        .map(str::to_owned);
    let states = core_id.as_deref().is_none_or(crate::cores::saves_states);
    // Played as Rompagnons plays it, except in a smoke test, which checks the emulator on its own.
    let as_romp = core_id.as_deref().filter(|_| smoke.is_none());
    let (smoke, outcome) = match smoke {
        Some(dir) => {
            let (mut smoke, outcome) =
                crate::smoke::Smoke::new(dir.clone(), std::time::Instant::now());
            if !states {
                smoke.skip_states();
            }
            (Some(smoke), Some((outcome, dir)))
        }
        None => (None, None),
    };
    let rom =
        dunce::canonicalize(&rom).with_context(|| format!("ROM not found: {}", rom.display()))?;
    let title = rom
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let save_dir = paths::data_dir()
        .join("saves")
        .join(paths::local_save_dir_name(&rom));
    let game = launch(
        GameOptions {
            screenshot_taken: Box::new(|_| {}),
            achievements: None,
            look: std::env::var("ROMP_PLATFORM")
                .ok()
                .map(|platform| LookOptions {
                    choice: crate::looks::default_choice(&platform),
                    platform,
                    shaders: paths::shaders_dir(),
                    changed: Box::new(|_| {}),
                }),
            smoke,
            core,
            rom,
            states_dir: save_dir.clone(),
            save_dir,
            title,
            jit,
            vulkan,
            install_system: false,
            disc_cache: None,
            graphics_failed: None,
            missing_key: None,
            first_frame: Box::new(|| {}),
            options: as_romp.map_or_else(Vec::new, |id| crate::cores::default_options(id, vulkan)),
            screen_layout: as_romp.map_or(ScreenLayout::Single, crate::cores::screen_layout),
            gamepads: Rc::new(RefCell::new(Gamepads::new())),
            players: Rc::default(),
            prefs: Preferences::default(),
            load_slot: None,
            auto_state: states,
            states,
            mappings: Rc::default(),
            platform: std::env::var("ROMP_PLATFORM").unwrap_or_default(),
            platform_name: std::env::var("ROMP_PLATFORM").unwrap_or_default(),
            save_mapping: Box::new(|_| crate::mapping::Assigned::Set),
            nintendo: false,
            mouse: false,
            computer: false,
            port_devices: Vec::new(),
            save_ports: Box::new(|_| {}),
            volume_changed: Box::new(|_| {}),
            fast_forward_changed: Box::new(|_| {}),
            popups_changed: Box::new(|_, _| {}),
            placements: Vec::new(),
            save_placement: Box::new(|_, _| {}),
            resolution_override: None,
            resolution_changed: Box::new(|_| {}),
        },
        |_, _| {},
        || {},
    )?;
    slint::run_event_loop()?;
    game.wait_exit(Duration::from_secs(4));
    let Some((outcome, dir)) = outcome else {
        return Ok(());
    };
    let result = outcome
        .borrow_mut()
        .take()
        .unwrap_or_else(|| Err("the window closed before it finished".into()));
    crate::smoke::report(&dir, &result);
    result.map_err(|reason| anyhow::anyhow!("smoke test failed: {reason}"))
}

pub type CoreIdentity = (String, String);

const RESUME_GRACE: Duration = Duration::from_secs(20);
const NOTICE_FOR: Duration = Duration::from_secs(8);

/// Whether the runner's end looks like a graphics driver taking it down: on Vulkan, before any
/// frame, with no error of its own. Such a death is the graphics' fault, never a failed resume.
fn died_early_on_vulkan(
    vulkan: bool,
    said_why: bool,
    frame_shown: bool,
    code: Option<i32>,
) -> bool {
    vulkan && !said_why && !frame_shown && code != Some(0)
}

/// Whether this event is a failed resume: a save was loading, the emulator said no why,
/// the graphics are not to blame, and it stopped within the grace period. Only the end of the
/// run counts: anything else the runner says means the game is still going.
fn failed_resume(
    resumed: bool,
    vulkan_reported: bool,
    graphics_blamed: bool,
    within_grace: bool,
    event: &SessionEvent,
) -> bool {
    resumed
        && !vulkan_reported
        && !graphics_blamed
        && within_grace
        && matches!(event, SessionEvent::Ended { code, .. } if *code != Some(0))
}

struct Game {
    session: RefCell<Session>,
    windows: Vec<GameWindow>,
    shading: Vec<Rc<RefCell<crate::shading::Shading>>>,
    look: RefCell<Option<LookOptions>>,
    look_open: Cell<bool>,
    look_focus: Cell<i32>,
    controls: RefCell<Controls>,
    paused: Cell<bool>,
    fast_forward: Cell<bool>,
    fast_forward_index: Cell<u8>,
    fast_forward_changed: Box<dyn Fn(u8)>,
    menu_open: Cell<bool>,
    focus_paused: Cell<bool>,
    pause_unfocused: Cell<bool>,
    finish: Rc<dyn Fn()>,
    open_controllers: Box<dyn Fn()>,
    mappings: Rc<RefCell<Mappings>>,
    /// The pause menu's key panel, open over the menu while the menu stays open underneath.
    keys_open: Cell<bool>,
    /// The row the panel is capturing a key for, if any.
    keys_waiting: Cell<Option<KeyTarget>>,
    platform: String,
    platform_name: String,
    save_mapping: SaveMapping,
    menu_focus: Cell<i32>,
    pad_buttons: Cell<u16>,
    menu_combo: Cell<bool>,
    mouse_captured: Cell<bool>,
    mouse_buttons: Cell<u8>,
    always_mouse: bool,
    port_options: RefCell<Vec<ports::Options>>,
    port_devices: RefCell<Vec<u32>>,
    discs: Cell<Option<Discs>>,
    rumble: RefCell<crate::rumble::Rumble>,
    saved_ports: Vec<(u8, u32)>,
    save_ports: SavePorts,
    volume: Cell<u8>,
    volume_changed: VolumeChanged,
    popups: Cell<u8>,
    corner: Cell<u8>,
    popups_changed: PopupsChanged,
    achievements_focus: Cell<i32>,
    save_placement: SavePlacement,
    computer: bool,
    held_keys: RefCell<HashSet<u32>>,
    modifiers: Cell<u16>,
    rotation: Cell<u8>,
    screen_layout: ScreenLayout,
    nuzlocke: RefCell<Option<Nuzlocke>>,
    aim: Cell<(i16, i16)>,
    title: String,
    screenshot_dir: PathBuf,
    screenshot_wanted: Cell<bool>,
    screenshots: (
        std::sync::mpsc::Sender<Saved>,
        std::sync::mpsc::Receiver<Saved>,
    ),
    screenshot_taken: ScreenshotTaken,
    achievements: RefCell<Option<crate::achievements::popups::Link>>,
    achievements_open: Cell<bool>,
    smoke: Option<RefCell<crate::smoke::Smoke>>,
    _awake: crate::awake::Awake,
    achievement_list: RefCell<Vec<romp_proto::msg::AchievementInfo>>,
    hardcore: Cell<bool>,
    states: bool,
    /// The internal resolution factor the core currently renders at, Azahar only.
    resolution: Cell<u8>,
    /// The console's resolution setting, which a game without its own choice follows.
    resolution_console: u8,
    resolution_changed: ResolutionChanged,
    resolution_supported: bool,
    states_dir: PathBuf,
    slots_open: Cell<bool>,
    slots_focus: Cell<u8>,
    slots_load: Cell<bool>,
    thumbnail_wanted: Cell<Option<u8>>,
    thumbnail_frame: Cell<u32>,
    recent_thumbnail: RefCell<Option<image::RgbaImage>>,
    thumbnails: (std::sync::mpsc::Sender<u8>, std::sync::mpsc::Receiver<u8>),
}

const MENU_RESUME: i32 = 0;
const MENU_PAUSE: i32 = 1;
const MENU_RESTART: i32 = 2;
const MENU_SAVE_STATES: i32 = 3;
const MENU_LOOK: i32 = 4;
const MENU_VOLUME: i32 = 5;
const MENU_FAST_FORWARD: i32 = 6;
const MENU_FULLSCREEN: i32 = 7;
const MENU_SCREENSHOT: i32 = 8;
const MENU_ACHIEVEMENTS: i32 = 9;
const MENU_CONTROLLERS: i32 = 10;
const MENU_KEYS: i32 = 11;
const MENU_PORTS_START: i32 = 12;
const ACHIEVEMENT_ROW: f32 = 52.0;
const VOLUME_STEP: i32 = 10;
/// The internal resolution the pause menu can switch between at runtime, Azahar only.
pub(crate) const RESOLUTION_MIN: u8 = 1;
pub(crate) const RESOLUTION_MAX: u8 = 5;
/// The core whose internal resolution changes at runtime in the pause menu prototype.
const RESOLUTION_CORE: &str = "azahar_libretro";
const RESOLUTION_OPTION: &str = "citra_resolution_factor";
/// How often, in frames, the small picture kept for the automatic save is refreshed.
const THUMBNAIL_EVERY: u32 = 120;

/// A game's discs, as its emulator reports them, and the one that's in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Discs {
    count: u32,
    current: u32,
}

impl Discs {
    fn stepped(self, step: i32) -> u32 {
        (i64::from(self.current) + i64::from(step)).rem_euclid(i64::from(self.count)) as u32
    }
}

/// The menu row that changes discs, after the controller ports, for games with more than one.
fn disc_row(discs: Option<Discs>, ports: usize) -> Option<i32> {
    discs
        .filter(|d| d.count > 1)
        .map(|_| MENU_PORTS_START + ports as i32)
}

/// The pause menu rows about the internal resolution, after the ports and the disc row: the
/// stepper, then the row that goes back to the console's setting. Both exist only for the
/// core that applies a change at runtime.
fn resolution_rows(
    supported: bool,
    ports: usize,
    discs: Option<Discs>,
) -> (Option<i32>, Option<i32>) {
    if !supported {
        return (None, None);
    }
    let stepper = MENU_PORTS_START + ports as i32 + i32::from(disc_row(discs, ports).is_some());
    (Some(stepper), Some(stepper + 1))
}

const MENU_ROW: [i32; 3] = [MENU_RESUME, MENU_PAUSE, MENU_RESTART];

/// A row of the pause menu's key panel that is waiting for a key press.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyTarget {
    Button(u32),
    Hotkey(Hotkey),
}

/// What a key press does while the key panel is open: captured for the waiting row,
/// swallowed so it never reaches the game, cancelled with Esc, or left to the menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyHandling {
    Pass,
    Capture,
    Cancel,
    Swallow,
}

/// While the panel captures a key, a window-closing combination is refused rather than
/// captured: it would both quit the game and be saved as an unusable shortcut.
fn capture_refuses(text: &str, mods: crate::mapping::Mods) -> bool {
    closes_window(text, mods)
}

fn key_handling(
    keys_open: bool,
    waiting: Option<KeyTarget>,
    text: &str,
    pressed: bool,
    repeat: bool,
) -> KeyHandling {
    if !keys_open {
        return KeyHandling::Pass;
    }
    if text == char::from(slint::platform::Key::Escape).to_string() {
        return if pressed && !repeat {
            KeyHandling::Cancel
        } else {
            KeyHandling::Swallow
        };
    }
    match waiting {
        Some(_) if pressed && !repeat => KeyHandling::Capture,
        Some(_) => KeyHandling::Swallow,
        None => KeyHandling::Pass,
    }
}

/// The key panel's game rows: the buttons the console's page lists, with the keys in effect.
fn game_key_rows(
    mappings: &Mappings,
    platform: &str,
    waiting: Option<KeyTarget>,
) -> Vec<crate::KeyRow> {
    crate::controllers::buttons(platform)
        .into_iter()
        .map(|(button, label)| crate::KeyRow {
            name: crate::i18n::translate(label).into(),
            binding: crate::mapping::key_label(&mappings.key_for(button)).into(),
            waiting: waiting == Some(KeyTarget::Button(button)),
        })
        .collect()
}

/// The key panel's shortcut rows, in the same order as `HOTKEYS`.
fn hotkey_rows(mappings: &Mappings, waiting: Option<KeyTarget>) -> Vec<crate::KeyRow> {
    crate::mapping::HOTKEYS
        .iter()
        .map(|(hotkey, _, label)| crate::KeyRow {
            name: crate::i18n::translate(label).into(),
            binding: crate::mapping::combo_label(&mappings.hotkey_key(*hotkey)).into(),
            waiting: waiting == Some(KeyTarget::Hotkey(*hotkey)),
        })
        .collect()
}

fn menu_move(focus: i32, button: u32, items: i32) -> Option<i32> {
    let directional = matches!(button, input::UP | input::DOWN | input::LEFT | input::RIGHT);
    if focus < 0 {
        return directional.then_some(MENU_RESUME);
    }
    if let Some(c) = MENU_ROW.iter().position(|&i| i == focus) {
        return match button {
            input::LEFT => Some(MENU_ROW[c.saturating_sub(1)]),
            input::RIGHT => Some(MENU_ROW[(c + 1).min(2)]),
            input::UP => Some(focus),
            input::DOWN => Some(MENU_SAVE_STATES),
            _ => None,
        };
    }
    match button {
        input::UP if focus == MENU_SAVE_STATES => Some(MENU_RESUME),
        input::UP => Some((focus - 1).max(0)),
        input::DOWN => Some((focus + 1).min(items - 1)),
        _ => None,
    }
}

/// Moves between the Save and Load buttons of the 2×2 grid of save slots, stopping at its
/// edges and skipping Load on slots that can't be loaded.
fn slot_button_move(
    slot: u8,
    load: bool,
    button: u32,
    loadable: impl Fn(u8) -> bool,
) -> (u8, bool) {
    let (row, col) = ((slot.max(1) - 1) / 2, (slot.max(1) - 1) % 2);
    let at = |row: u8, column: u8| (row * 2 + column / 2 + 1, column % 2 == 1);
    let usable = |(slot, load): (u8, bool)| !load || loadable(slot);
    let column = col * 2 + u8::from(load);
    let found = match button {
        input::LEFT => (0..column).rev().map(|c| at(row, c)).find(|f| usable(*f)),
        input::RIGHT => (column + 1..4).map(|c| at(row, c)).find(|f| usable(*f)),
        input::UP | input::DOWN => {
            let row = if button == input::UP { 0 } else { 1 };
            let (slot, load) = at(row, column);
            Some((slot, load && loadable(slot)))
        }
        _ => None,
    };
    found.unwrap_or((slot, load))
}

/// Command-W on a Mac, which Slint reports as Control there, and Control-W elsewhere.
fn closes_window(text: &str, mods: crate::mapping::Mods) -> bool {
    mods.ctrl && !mods.alt && !mods.meta && matches!(text, "w" | "W" | "\u{17}")
}

fn fit_rect(width: f32, height: f32, aspect: f32) -> GameRect {
    let fitted_width = width.min(height * aspect);
    let fitted_height = fitted_width / aspect;
    GameRect {
        x: (width - fitted_width) / 2.0,
        y: (height - fitted_height) / 2.0,
        width: fitted_width,
        height: fitted_height,
    }
}

/// Logical window coordinates shared by the image and the pointer area.
fn game_geometry(window_width: f32, window_height: f32, aspect: f32) -> GameGeometry {
    let frame = fit_rect(window_width, window_height, aspect);
    // Azahar fits a 400×240 top screen beside a 160×120 touch screen within
    // the video frame, which can itself contain black bars.
    let screens = fit_rect(frame.width, frame.height, 7.0 / 3.0);
    let large_top_panel = GameRect {
        x: frame.x + screens.x + screens.width * (5.0 / 7.0),
        y: frame.y + screens.y,
        width: screens.width * (2.0 / 7.0),
        height: screens.height / 2.0,
    };
    // Single-screen consoles have no free corner in the game image: the letterbox
    // band beside the image is where their Nuzlocke team column goes, when wide enough.
    let free_right = (window_width - frame.x - frame.width).max(0.0);
    let side_panel = GameRect {
        x: frame.x + frame.width,
        y: 0.0,
        width: free_right,
        height: window_height,
    };
    GameGeometry {
        frame,
        large_top_panel,
        side_panel,
        free_right,
    }
}

fn stepped_volume(volume: u8, delta: i32) -> u8 {
    let volume = i32::from(volume);
    let stepped = if delta > 0 {
        (volume / VOLUME_STEP + 1) * VOLUME_STEP
    } else if volume % VOLUME_STEP != 0 {
        volume / VOLUME_STEP * VOLUME_STEP
    } else {
        volume - VOLUME_STEP
    };
    stepped.clamp(0, 100) as u8
}

/// The resolution factor after a step in the pause menu, clamped to the prototype's 1x to 5x.
fn stepped_resolution(current: u8, step: i32) -> u8 {
    i32::from(current)
        .saturating_add(step)
        .clamp(i32::from(RESOLUTION_MIN), i32::from(RESOLUTION_MAX)) as u8
}

/// The internal resolution the game was launched with, from the saved core options.
fn launched_resolution(options: &[(String, String)]) -> u8 {
    options
        .iter()
        .find(|(key, _)| key == RESOLUTION_OPTION)
        .and_then(|(_, value)| value.parse::<u8>().ok())
        .unwrap_or(RESOLUTION_MIN)
        .clamp(RESOLUTION_MIN, RESOLUTION_MAX)
}

/// The factor a game starts at: the game's own saved choice when it is one the pause menu can
/// apply, else the console's setting.
fn effective_resolution(console: u8, game_choice: Option<u8>) -> u8 {
    game_choice
        .filter(|v| (RESOLUTION_MIN..=RESOLUTION_MAX).contains(v))
        .unwrap_or(console)
}

impl Game {
    fn primary(&self) -> &GameWindow {
        &self.windows[0]
    }

    fn save_placements(&self) {
        for (i, window) in self.windows.iter().enumerate() {
            if window.window().is_visible() {
                (self.save_placement)(i, &Observed::of(window.window()));
            }
        }
    }

    fn send(&self, msg: &AppMsg) {
        self.session.borrow_mut().send(msg);
    }

    fn run_commands(&self, commands: Vec<Command>) {
        for command in commands {
            match command {
                Command::Send(AppMsg::LoadSlot(slot)) => self.load_slot(slot),
                Command::Send(AppMsg::SaveSlot(slot)) => self.save_slot(slot),
                Command::Send(msg) => self.send(&msg),
                Command::Menu => self.toggle_menu(),
                Command::TogglePause => self.set_paused(!self.paused.get()),
                Command::ToggleFastForward => self.set_fast_forward(!self.fast_forward.get()),
                Command::ToggleFullscreen => self.toggle_fullscreen(),
                Command::Screenshot => self.screenshot_wanted.set(true),
                Command::SlotChanged(slot) => self.show_slot(slot),
            }
        }
    }

    fn capture_mouse(&self, on: bool) {
        if self.mouse_captured.replace(on) == on {
            return;
        }
        crate::mouse::capture(self.primary().window(), on);
        self.primary().set_mouse_captured(on);
        self.release_mouse_buttons();
        if on {
            let key = if self.computer { "F12" } else { "Esc" };
            flash(
                self.primary(),
                tr!("Mouse captured. Press {key} to release it.", key),
            );
        }
    }

    fn release_mouse_buttons(&self) {
        self.mouse_buttons.set(0);
        self.send(&AppMsg::Mouse {
            dx: 0,
            dy: 0,
            buttons: 0,
        });
    }

    fn pointer(&self, u: f32, v: f32, pressed: bool) {
        let (u, v) = crate::rotation::unrotate_point(u, v, self.rotation.get());
        let (x, y) = input::pointer_coords(u, v);
        let pressed = self.screen_layout.pointer_pressed(u, v, pressed);
        self.aim.set((x, y));
        self.send(&AppMsg::Pointer { x, y, pressed });
    }

    fn mouse_button(&self, bit: i32, pressed: bool) {
        let Ok(bit) = u8::try_from(bit) else { return };
        let buttons = if pressed {
            self.mouse_buttons.get() | bit
        } else {
            self.mouse_buttons.get() & !bit
        };
        self.mouse_buttons.set(buttons);
        if self.primary().get_lightgun_mode() {
            let (x, y) = self.aim.get();
            self.send(&AppMsg::Pointer {
                x,
                y,
                pressed: buttons & 1 != 0,
            });
        }
        self.send(&AppMsg::Mouse {
            dx: 0,
            dy: 0,
            buttons,
        });
    }

    fn send_mouse_motion(&self) {
        if !self.mouse_captured.get() {
            return;
        }
        let (dx, dy) = crate::mouse::take_motion();
        let (dx, dy) = crate::rotation::unrotate_delta(dx, dy, self.rotation.get());
        if (dx, dy) != (0, 0) {
            self.send(&AppMsg::Mouse {
                dx,
                dy,
                buttons: self.mouse_buttons.get(),
            });
        }
    }

    fn set_paused(&self, paused: bool) {
        if paused {
            self.capture_mouse(false);
            self.release_keys();
            let released = self.controls.borrow_mut().release_all();
            self.run_commands(released);
        }
        self.paused.set(paused);
        self.send(&AppMsg::Pause(paused));
        for window in &self.windows {
            window.set_paused(paused);
        }
    }

    fn set_fast_forward(&self, on: bool) {
        self.fast_forward.set(on);
        let speed = FAST_FORWARD_SPEEDS[usize::from(self.fast_forward_index.get())];
        self.send(&AppMsg::FastForward(if on { speed } else { 0 }));
        let text = match (on, speed) {
            (false, _) => tr!("Normal speed"),
            (true, FAST_FORWARD_UNLIMITED) => tr!("Fast-forward, as fast as possible"),
            (true, speed) => tr!("Fast-forward {speed}×", speed),
        };
        flash(self.primary(), text);
    }

    /// The menu key closes an open list first, then the menu.
    fn toggle_menu(&self) {
        if self.achievements_open.get() {
            self.close_achievements();
        } else if self.slots_open.get() {
            self.close_slots();
        } else if self.look_open.get() {
            self.close_look();
        } else if self.keys_open.get() {
            self.close_keys();
        } else {
            self.set_menu(!self.menu_open.get());
        }
    }

    fn set_menu(&self, open: bool) {
        // The menu covers the game, so a button let go over it never reaches the game. Held through
        // a restart, the left button stops an Amiga booting from its disk.
        self.release_mouse_buttons();
        self.menu_open.set(open);
        self.set_menu_focus(-1);
        self.primary().set_menu_open(open);
        self.focus_paused.set(false);
        self.set_paused(open);
    }

    fn toggle_fullscreen(&self) {
        let window = self.primary().window();
        let fullscreen = !window.is_fullscreen();
        window.set_fullscreen(fullscreen);
        self.primary().set_fullscreen(fullscreen);
    }

    /// Saves the frame on screen off the UI thread; `screenshot_saved` picks up the result.
    fn capture(&self, rgba: &[u8], shown: Option<(u32, u32, f32)>) {
        let Some((width, height, aspect)) = shown else {
            return flash(self.primary(), tr!("The game hasn't drawn anything yet"));
        };
        let (pixels, width, height) =
            crate::rotation::rotate(rgba, width, height, self.rotation.get());
        let dir = self.screenshot_dir.clone();
        let title = self.title.clone();
        let done = self.screenshots.0.clone();
        std::thread::spawn(move || {
            let saved = crate::screenshot::image(&pixels, width, height, aspect)
                .ok_or_else(|| "the picture was incomplete".to_string())
                .and_then(|picture| {
                    crate::screenshot::save(&dir, &title, std::time::SystemTime::now(), &picture)
                        .map_err(|e| e.to_string())
                });
            let _ = done.send(saved);
        });
    }

    fn screenshot_saved(&self) {
        while let Ok(saved) = self.screenshots.1.try_recv() {
            match saved {
                Ok(path) => {
                    flash(self.primary(), tr!("Screenshot saved"));
                    (self.screenshot_taken)(path);
                }
                Err(e) => flash(self.primary(), tr!("Couldn't save the screenshot: {e}", e)),
            }
        }
    }

    fn show_achievements(&self, now: std::time::Instant) {
        let polled = self.achievements.borrow_mut().as_mut().map(|l| l.poll(now));
        let Some(polled) = polled else {
            return;
        };
        for reply in &polled.replies {
            self.send(reply);
        }
        if polled.new_badges && self.achievements_open.get() {
            self.show_achievement_rows();
        }
        let chip = polled.chip.clone().unwrap_or_default();
        if self.primary().get_chip_text() != chip.as_str() {
            self.primary().set_chip_text(chip.into());
        }
        let overlay = self
            .achievements
            .borrow_mut()
            .as_mut()
            .and_then(|l| l.overlay(now));
        if let Some(overlay) = overlay {
            let ui = self.primary();
            ui.set_trackers(ModelRc::new(VecModel::from(
                overlay
                    .trackers
                    .into_iter()
                    .map(slint::SharedString::from)
                    .collect::<Vec<_>>(),
            )));
            ui.set_challenge_badges(ModelRc::new(VecModel::from(overlay.challenges)));
            match overlay.progress {
                Some(progress) => {
                    ui.set_progress_title(progress.title.into());
                    ui.set_progress_detail(progress.detail.into());
                    ui.set_has_progress_badge(progress.badge.is_some());
                    ui.set_progress_badge(progress.badge.unwrap_or_default());
                }
                None => ui.set_progress_title("".into()),
            }
        }
        let ui = self.primary();
        match polled.view {
            Some(view) => {
                let changed = ui.get_toast_title() != view.title.as_str()
                    || ui.get_toast_detail() != view.detail.as_str();
                if changed || ui.get_toast_has_badge() != view.badge.is_some() {
                    ui.set_toast_title(view.title.into());
                    ui.set_toast_detail(view.detail.into());
                    ui.set_toast_has_badge(view.badge.is_some());
                    ui.set_toast_badge(view.badge.unwrap_or_default());
                }
            }
            None if !ui.get_toast_title().is_empty() => ui.set_toast_title("".into()),
            None => {}
        }
    }

    /// Draws every window with the console's look, and shows it in the menu.
    fn apply_look(&self) {
        let look = self.look.borrow();
        let Some(options) = look.as_ref() else {
            for (window, shading) in self.windows.iter().zip(&self.shading) {
                shading.borrow_mut().set_stages(Vec::new());
                show_plain(window, &shading.borrow());
            }
            return;
        };
        let choice = options.choice;
        let stages = crate::looks::stages(&choice, &options.platform, &options.shaders);
        let rows: Vec<LookRow> = crate::looks::rows(&choice, &options.platform)
            .into_iter()
            .map(|row| LookRow {
                label: crate::i18n::translate(crate::looks::row_label(row)).into(),
                value: crate::i18n::translate(crate::looks::row_value(
                    &choice,
                    &options.platform,
                    row,
                ))
                .into(),
            })
            .collect();
        let rows = ModelRc::new(VecModel::from(rows));
        for (window, shading) in self.windows.iter().zip(&self.shading) {
            shading.borrow_mut().set_stages(stages.clone());
            if !shading.borrow().active() {
                show_plain(window, &shading.borrow());
            }
            match choice.look {
                crate::looks::Look::Sharp => window.set_sharp(true),
                crate::looks::Look::Smooth => window.set_sharp(false),
                _ => {}
            }
            window.set_look_label(crate::i18n::translate(crate::looks::label(choice.look)).into());
            window.set_look_rows(rows.clone());
            window.window().request_redraw();
        }
    }

    fn look_rows(&self) -> Vec<crate::looks::Row> {
        self.look
            .borrow()
            .as_ref()
            .map(|l| crate::looks::rows(&l.choice, &l.platform))
            .unwrap_or_default()
    }

    fn open_look(&self) {
        if self.look.borrow().is_none() {
            return;
        }
        self.look_open.set(true);
        self.focus_look(0);
        self.primary().set_look_open(true);
        self.primary().window().request_redraw();
    }

    fn close_look(&self) {
        self.look_open.set(false);
        self.primary().set_look_open(false);
    }

    /// Opens the key panel over the pause menu, for the console this game runs on.
    fn open_keys(&self) {
        self.keys_waiting.set(None);
        self.keys_open.set(true);
        for window in &self.windows {
            window.set_keys_open(true);
        }
        self.refresh_keys(None);
    }

    /// Closes the key panel; the pause menu underneath is still open.
    fn close_keys(&self) {
        self.keys_waiting.set(None);
        self.keys_open.set(false);
        for window in &self.windows {
            window.set_keys_open(false);
        }
    }

    /// A game row of the key panel starts waiting for its key.
    fn pick_key(&self, row: i32) {
        let target = usize::try_from(row)
            .ok()
            .and_then(|i| {
                crate::controllers::buttons(&self.platform)
                    .get(i)
                    .map(|(b, _)| *b)
            })
            .map(KeyTarget::Button);
        self.keys_waiting.set(target);
        self.refresh_keys(None);
    }

    /// A shortcut row of the key panel starts waiting for its key.
    fn pick_hotkey(&self, row: i32) {
        let target = usize::try_from(row)
            .ok()
            .and_then(|i| crate::mapping::HOTKEYS.get(i).map(|(h, _, _)| *h))
            .map(KeyTarget::Hotkey);
        self.keys_waiting.set(target);
        self.refresh_keys(None);
    }

    /// Rebuilds the panel's rows and the in-game shortcut hints from the mappings in effect.
    fn refresh_keys(&self, notice: Option<&str>) {
        let waiting = self.keys_waiting.get();
        let mappings = self.mappings.borrow();
        let game_rows = game_key_rows(&mappings, &self.platform, waiting);
        let hotkey_rows = hotkey_rows(&mappings, waiting);
        let hint = notice.map(str::to_string).unwrap_or_else(|| {
            if waiting.is_some() {
                tr!("Press a key for it. Esc cancels.")
            } else {
                tr!("Pick a row, then press its new key. Esc closes this panel.")
            }
        });
        drop(mappings);
        for window in &self.windows {
            window.set_keys_game_rows(ModelRc::new(VecModel::from(game_rows.clone())));
            window.set_keys_hotkey_rows(ModelRc::new(VecModel::from(hotkey_rows.clone())));
            window.set_keys_console_name(self.platform_name.clone().into());
            window.set_keys_hint(hint.clone().into());
        }
        self.update_key_hints();
    }

    /// Pushes the current shortcut labels to the game window, so a remap shows at once.
    fn update_key_hints(&self) {
        let mappings = self.mappings.borrow();
        let label = |hotkey| crate::mapping::combo_label(&mappings.hotkey_key(hotkey)).into();
        for window in &self.windows {
            window.set_pause_key(label(Hotkey::Pause));
            window.set_save_key(label(Hotkey::SaveState));
            window.set_load_key(label(Hotkey::LoadState));
            window.set_slot_key(label(Hotkey::NextSlot));
            window.set_fullscreen_key(label(Hotkey::Fullscreen));
            window.set_screenshot_key(label(Hotkey::Screenshot));
            window.set_fast_forward_key(label(Hotkey::FastForward));
        }
    }

    /// Captures the pressed key for the waiting row. The key is consumed here and never
    /// reaches the game; the change goes through `save_mapping`, which saves it under the
    /// `mappings` key and refreshes this game's mappings, so it applies as soon as play resumes.
    fn capture_key(&self, text: &str, mods: crate::mapping::Mods) {
        let Some(target) = self.keys_waiting.get() else {
            return;
        };
        let edit = match target {
            KeyTarget::Button(button) => KeyEdit::ConsoleButton {
                console: self.platform.clone(),
                button,
                key: text.to_string(),
            },
            KeyTarget::Hotkey(hotkey) => {
                if crate::mapping::is_modifier(text) {
                    return;
                }
                KeyEdit::Hotkey(hotkey, crate::mapping::combo(mods, text))
            }
        };
        // The row's key before the edit, for the swap notice.
        let previous = {
            let mappings = self.mappings.borrow();
            match target {
                KeyTarget::Button(button) => crate::mapping::key_label(&mappings.key_for(button)),
                KeyTarget::Hotkey(hotkey) => {
                    crate::mapping::combo_label(&mappings.hotkey_key(hotkey))
                }
            }
        };
        let outcome = (self.save_mapping)(edit);
        let notice = match outcome {
            crate::mapping::Assigned::Reserved => Some(tr!(
                "Esc always opens the game menu. Choose a different key."
            )),
            crate::mapping::Assigned::Swapped(ref other) => Some(tr!(
                "{0} now uses {1}.",
                crate::i18n::translate(other),
                previous
            )),
            crate::mapping::Assigned::Taken(ref label) => Some(tr!(
                "{0} is a shortcut key. Choose a different key.",
                crate::i18n::translate(label)
            )),
            crate::mapping::Assigned::Set => None,
        };
        if matches!(
            outcome,
            crate::mapping::Assigned::Set | crate::mapping::Assigned::Swapped(_)
        ) {
            self.keys_waiting.set(None);
        }
        self.refresh_keys(notice.as_deref());
    }

    fn focus_look(&self, row: i32) {
        self.look_focus.set(row);
        self.primary().set_look_focus(row);
    }

    /// Steps one of the look panel's rows left or right.
    fn step_look(&self, row: i32, delta: i32) {
        let Some(row) = usize::try_from(row)
            .ok()
            .and_then(|i| self.look_rows().get(i).copied())
        else {
            return;
        };
        {
            let mut look = self.look.borrow_mut();
            let Some(options) = look.as_mut() else {
                return;
            };
            crate::looks::step(&mut options.choice, &options.platform, row, delta);
            (options.changed)(options.choice);
        }
        self.apply_look();
        if self.look_focus.get() >= self.look_rows().len() as i32 {
            self.focus_look(0);
        }
    }

    /// Says so when the emulator can't save states, and then does nothing.
    fn without_states(&self) -> bool {
        if !self.states {
            flash(self.primary(), tr!("This emulator can't save states"));
        }
        !self.states
    }

    fn open_slots(&self) {
        if self.without_states() {
            return;
        }
        self.slots_open.set(true);
        self.slots_focus.set(self.controls.borrow().slot());
        self.slots_load.set(false);
        self.show_slots();
        self.primary().set_slots_open(true);
    }

    fn close_slots(&self) {
        self.slots_open.set(false);
        self.primary().set_slots_open(false);
    }

    fn focus_slot(&self, slot: u8, load: bool) {
        self.slots_focus.set(slot.clamp(1, input::SLOTS));
        self.slots_load.set(load);
        let ui = self.primary();
        ui.set_slots_focus(i32::from(self.slots_focus.get()));
        ui.set_slots_focus_load(load);
    }

    fn loadable(&self, slot: u8) -> bool {
        !self.hardcore.get()
            && crate::slots::read(&self.states_dir, [slot])
                .first()
                .is_some_and(|info| !info.is_empty())
    }

    fn show_slots(&self) {
        let now = std::time::SystemTime::now();
        let current = self.controls.borrow().slot();
        let cards: Vec<crate::SlotCard> = crate::slots::read(&self.states_dir, 1..=input::SLOTS)
            .iter()
            .map(|info| crate::slots::card(info, now, Some(current)))
            .collect();
        let ui = self.primary();
        ui.set_slot_cards(ModelRc::new(VecModel::from(cards)));
        ui.set_slots_focus(i32::from(self.slots_focus.get()));
        ui.set_slots_focus_load(self.slots_load.get());
    }

    /// Saves to `slot`, which becomes the current one, with a picture of the game as it is now.
    fn save_slot(&self, slot: u8) {
        if self.without_states() {
            return;
        }
        self.controls.borrow_mut().set_slot(slot);
        self.thumbnail_wanted.set(Some(slot));
        self.send(&AppMsg::SaveSlot(slot));
    }

    fn load_from(&self, slot: u8) {
        let saved = crate::slots::read(&self.states_dir, [slot]);
        if saved.first().is_none_or(crate::slots::SlotInfo::is_empty) {
            return;
        }
        self.controls.borrow_mut().set_slot(slot);
        self.load_slot(slot);
        if !self.hardcore.get() {
            self.close_slots();
            self.set_menu(false);
        }
    }

    /// Writes a slot's picture off the UI thread; `thumbnail_written` hears when it's there.
    fn write_thumbnail(&self, slot: u8, picture: image::RgbaImage) {
        let path = crate::slots::thumbnail_path(&self.states_dir, slot);
        let done = self.thumbnails.0.clone();
        std::thread::spawn(move || {
            if let Err(e) = picture.save_with_format(&path, image::ImageFormat::Png) {
                tracing::warn!("saving the picture for slot {slot}: {e}");
            }
            let _ = done.send(slot);
        });
    }

    fn take_thumbnails(&self, rgba: &[u8], shown: Option<(u32, u32, f32)>, frame: u32) {
        let wanted = self.thumbnail_wanted.take();
        let due = frame != self.thumbnail_frame.get() && frame.is_multiple_of(THUMBNAIL_EVERY);
        if wanted.is_none() && !due {
            return;
        }
        self.thumbnail_frame.set(frame);
        let Some((width, height, aspect)) = shown else {
            return;
        };
        let turns = self.rotation.get();
        let (pixels, width, height) = if turns.is_multiple_of(4) {
            (std::borrow::Cow::Borrowed(rgba), width, height)
        } else {
            let (rotated, w, h) = crate::rotation::rotate(rgba, width, height, turns);
            (std::borrow::Cow::Owned(rotated), w, h)
        };
        let Some(picture) = crate::slots::thumbnail(&pixels, width, height, aspect) else {
            return;
        };
        if let Some(slot) = wanted {
            self.write_thumbnail(slot, picture.clone());
        }
        *self.recent_thumbnail.borrow_mut() = Some(picture);
    }

    fn thumbnail_written(&self) {
        let mut any = false;
        while self.thumbnails.1.try_recv().is_ok() {
            any = true;
        }
        if any && self.slots_open.get() {
            self.show_slots();
        }
    }

    /// The automatic save made on quitting gets the most recent picture of the game.
    fn write_auto_thumbnail(&self) {
        if let Some(picture) = self.recent_thumbnail.borrow_mut().take() {
            self.write_thumbnail(crate::slots::AUTO, picture);
        }
    }

    /// Hardcore mode never loads a state; the runner refuses too, this explains why nothing happened.
    fn load_slot(&self, slot: u8) {
        if self.without_states() {
            return;
        }
        if self.hardcore.get() {
            return flash(
                self.primary(),
                tr!("Loading states is off in hardcore mode"),
            );
        }
        self.send(&AppMsg::LoadSlot(slot));
    }

    fn open_achievements(&self) {
        if self.achievements.borrow().is_none() {
            return;
        }
        self.achievements_open.set(true);
        self.focus_achievements(0);
        self.send(&AppMsg::ListAchievements);
        let ui = self.primary();
        ui.set_achievements_scroll(0.0);
        ui.set_achievements_open(true);
        self.show_achievement_rows();
    }

    fn smoke_step(&self, step: crate::smoke::Step) {
        match step {
            crate::smoke::Step::Wait => {}
            crate::smoke::Step::SaveState => self.save_slot(crate::smoke::SLOT),
            crate::smoke::Step::Finish => (self.finish)(),
        }
    }

    /// Shows how much RetroAchievements may show over the game, and where.
    fn apply_popups(&self) {
        use crate::achievements::popups::{Level, CORNERS, LEVELS};
        if let Some(link) = self.achievements.borrow_mut().as_mut() {
            link.set_level(Level::from_index(self.popups.get()));
        }
        let label = |list: &[&str], i: u8| {
            crate::i18n::translate(list.get(usize::from(i)).copied().unwrap_or("")).into()
        };
        for window in &self.windows {
            window.set_popups_label(label(&LEVELS, self.popups.get()));
            window.set_corner_label(label(&CORNERS, self.corner.get()));
            window.set_achievement_corner(i32::from(self.corner.get()));
        }
    }

    fn step_popups(&self, delta: i32) {
        let levels = crate::achievements::popups::LEVELS.len() as i32;
        let level = (i32::from(self.popups.get()) + delta).clamp(0, levels - 1);
        self.popups.set(level as u8);
        self.popups_saved();
    }

    fn step_corner(&self, delta: i32) {
        let corners = crate::achievements::popups::CORNERS.len() as i32;
        let corner = (i32::from(self.corner.get()) + delta).rem_euclid(corners);
        self.corner.set(corner as u8);
        self.popups_saved();
    }

    fn popups_saved(&self) {
        self.apply_popups();
        (self.popups_changed)(self.popups.get(), self.corner.get());
    }

    /// Moves between the panel's popup settings (0 and 1) and its list (2).
    fn focus_achievements(&self, focus: i32) {
        self.achievements_focus.set(focus);
        self.primary().set_achievements_focus(focus);
    }

    fn close_achievements(&self) {
        self.achievements_open.set(false);
        self.primary().set_achievements_open(false);
    }

    fn scroll_achievements(&self, rows: f32) {
        let ui = self.primary();
        let max = -(self.achievement_list.borrow().len() as f32 * ACHIEVEMENT_ROW);
        let scroll =
            (ui.get_achievements_scroll() - rows * ACHIEVEMENT_ROW).clamp(max.min(0.0), 0.0);
        ui.set_achievements_scroll(scroll);
    }

    fn achievement_list_arrived(&self, list: Vec<romp_proto::msg::AchievementInfo>) {
        let list = crate::achievements::without_notices(list);
        let label = crate::achievements::summary(&list);
        if let Some(link) = self.achievements.borrow_mut().as_mut() {
            for a in &list {
                link.want_badge(crate::achievements::badge_url(a));
            }
        }
        *self.achievement_list.borrow_mut() = list;
        for window in &self.windows {
            window.set_achievements_label(label.clone().into());
        }
        if self.achievements_open.get() {
            self.show_achievement_rows();
        }
    }

    fn show_achievement_rows(&self) {
        let link = self.achievements.borrow();
        let mut rows: Vec<crate::AchievementRow> = self
            .achievement_list
            .borrow()
            .iter()
            .map(|a| {
                let badge = link
                    .as_ref()
                    .and_then(|l| l.badge(crate::achievements::badge_url(a)));
                let note = link.as_ref().and_then(|l| l.session_note(&a.title));
                crate::AchievementRow {
                    title: a.title.clone().into(),
                    detail: crate::achievements::row_detail(a).into(),
                    has_badge: badge.is_some(),
                    badge: badge.unwrap_or_default(),
                    unlocked: a.unlocked,
                    note: crate::i18n::translate(note.unwrap_or_default()).into(),
                }
            })
            .collect();
        // What happened while playing comes first.
        rows.sort_by_key(|row| row.note.is_empty());
        self.primary()
            .set_achievement_rows(ModelRc::new(VecModel::from(rows)));
    }

    fn show_slot(&self, slot: u8) {
        flash(self.primary(), tr!("Save slot {slot}", slot));
    }

    fn set_menu_focus(&self, focus: i32) {
        self.menu_focus.set(focus);
        self.primary().set_menu_focus(focus);
    }

    fn menu_items(&self) -> i32 {
        let ports = self.pickable_ports().len();
        MENU_PORTS_START
            + ports as i32
            + i32::from(self.disc_row().is_some())
            + i32::from(self.resolution_row().is_some())
            + i32::from(self.resolution_console_row().is_some())
            + 1
    }

    fn disc_row(&self) -> Option<i32> {
        disc_row(self.discs.get(), self.pickable_ports().len())
    }

    fn set_discs(&self, discs: Discs) {
        self.discs.set(Some(discs));
        let label = if discs.count > 1 {
            tr!("{} of {}", discs.current + 1, discs.count)
        } else {
            String::new()
        };
        self.primary().set_disc_label(label.into());
    }

    fn step_disc(&self, step: i32) {
        if let Some(discs) = self.discs.get().filter(|d| d.count > 1) {
            self.send(&AppMsg::ChangeDisc(discs.stepped(step)));
        }
    }

    fn pickable_ports(&self) -> Vec<usize> {
        ports::pickable(&self.port_options.borrow())
    }

    fn port_row(&self, item: i32) -> Option<usize> {
        let row = usize::try_from(item - MENU_PORTS_START).ok()?;
        self.pickable_ports().get(row).copied()
    }

    fn set_ports(&self, offered: Vec<ports::Options>) {
        tracing::debug!(?offered, "controller ports");
        let devices: Vec<u32> = offered
            .iter()
            .enumerate()
            .map(|(port, options)| {
                let saved = self
                    .saved_ports
                    .iter()
                    .find(|(p, _)| usize::from(*p) == port)
                    .map(|(_, d)| *d);
                ports::choose(options, saved)
            })
            .collect();
        for (port, device) in devices.iter().enumerate() {
            if *device != ports::JOYPAD {
                self.send(&AppMsg::PortDevice {
                    port: port as u8,
                    device: *device,
                });
            }
        }
        *self.port_options.borrow_mut() = offered;
        *self.port_devices.borrow_mut() = devices;
        self.refresh_ports();
    }

    fn cycle_port(&self, port: usize, step: i32) {
        let device = {
            let options = self.port_options.borrow();
            let Some(options) = options.get(port) else {
                return;
            };
            let current = self
                .port_devices
                .borrow()
                .get(port)
                .copied()
                .unwrap_or(ports::JOYPAD);
            ports::cycle(options, current, step)
        };
        if let Some(slot) = self.port_devices.borrow_mut().get_mut(port) {
            *slot = device;
        }
        self.send(&AppMsg::PortDevice {
            port: port as u8,
            device,
        });
        let chosen = self
            .port_devices
            .borrow()
            .iter()
            .enumerate()
            .map(|(p, d)| (p as u8, *d))
            .collect();
        (self.save_ports)(chosen);
        self.refresh_ports();
    }

    fn refresh_ports(&self) {
        let devices = self.port_devices.borrow().clone();
        let mouse = self.always_mouse || ports::uses_mouse(&devices);
        let gun = !mouse && ports::uses_lightgun(&devices);
        if !mouse {
            self.capture_mouse(false);
        }
        let rows: Vec<PortRow> = {
            let options = self.port_options.borrow();
            self.pickable_ports()
                .into_iter()
                .map(|port| PortRow {
                    label: tr!("Port {}", port + 1).into(),
                    device: ports::name_of(&options[port], devices[port]).into(),
                })
                .collect()
        };
        for window in &self.windows {
            window.set_mouse_mode(mouse);
            window.set_lightgun_mode(gun);
        }
        self.primary().set_ports(ModelRc::new(VecModel::from(rows)));
    }

    fn activate(&self, item: i32) {
        if let Some(port) = self.port_row(item) {
            return self.cycle_port(port, 1);
        }
        if Some(item) == self.disc_row() {
            return self.step_disc(1);
        }
        if Some(item) == self.resolution_console_row() {
            return self.use_console_resolution();
        }
        if Some(item) == self.resolution_row() {
            return self.step_resolution(1);
        }
        if item == self.menu_items() - 1 {
            return (self.finish)();
        }
        match item {
            MENU_RESUME => self.set_menu(false),
            MENU_PAUSE => self.set_paused(!self.paused.get()),
            MENU_RESTART => self.restart(),
            MENU_SAVE_STATES => self.open_slots(),
            MENU_LOOK => self.open_look(),
            MENU_VOLUME => self.step_volume(1),
            MENU_FAST_FORWARD => self.step_fast_forward(1),
            MENU_FULLSCREEN => self.toggle_fullscreen(),
            MENU_SCREENSHOT => self.screenshot_wanted.set(true),
            MENU_ACHIEVEMENTS => self.open_achievements(),
            MENU_CONTROLLERS => (self.open_controllers)(),
            MENU_KEYS => self.open_keys(),
            _ => {}
        }
    }

    fn restart(&self) {
        self.send(&AppMsg::Reset);
        self.set_menu(false);
    }

    fn step_volume(&self, delta: i32) {
        let volume = stepped_volume(self.volume.get(), delta);
        self.volume.set(volume);
        self.send(&AppMsg::Volume(volume));
        for window in &self.windows {
            window.set_volume(i32::from(volume));
        }
        (self.volume_changed)(volume);
    }

    fn step_fast_forward(&self, delta: i32) {
        let current = i32::from(self.fast_forward_index.get());
        let index = current
            .saturating_add(delta)
            .clamp(0, FAST_FORWARD_SPEEDS.len() as i32 - 1);
        if index != current {
            self.apply_fast_forward(index as u8);
            (self.fast_forward_changed)(index as u8);
        }
    }

    fn apply_fast_forward(&self, index: u8) {
        self.fast_forward_index.set(index);
        let speed = FAST_FORWARD_SPEEDS[usize::from(index)];
        self.primary().set_fast_forward_speed(i32::from(speed));
        self.primary()
            .set_fast_forward_unlimited(speed == FAST_FORWARD_UNLIMITED);
        if self.fast_forward.get() {
            self.send(&AppMsg::FastForward(speed));
        }
    }

    /// The menu row of the resolution stepper, after the ports and the disc row, when the core
    /// supports changing it at runtime.
    fn resolution_row(&self) -> Option<i32> {
        resolution_rows(
            self.resolution_supported,
            self.pickable_ports().len(),
            self.discs.get(),
        )
        .0
    }

    /// The menu row right after the stepper, which goes back to the console's resolution setting.
    fn resolution_console_row(&self) -> Option<i32> {
        resolution_rows(
            self.resolution_supported,
            self.pickable_ports().len(),
            self.discs.get(),
        )
        .1
    }

    /// Changes the internal resolution while the game runs: the runner marks the libretro
    /// variable dirty and the core applies it on its next frame, without restarting the game.
    /// The new factor is remembered as this game's own choice.
    fn step_resolution(&self, step: i32) {
        if !self.resolution_supported {
            return;
        }
        let next = stepped_resolution(self.resolution.get(), step);
        if next == self.resolution.get() {
            return;
        }
        self.choose_resolution(Some(next));
    }

    /// Applies a resolution factor to the running game and tells the app whether it is this
    /// game's own choice (`Some`) or a return to the console's setting (`None`).
    fn choose_resolution(&self, choice: Option<u8>) {
        let factor = effective_resolution(self.resolution_console, choice);
        (self.resolution_changed)(choice);
        if factor != self.resolution.get() {
            self.resolution.set(factor);
            self.send(&AppMsg::SetOption {
                key: RESOLUTION_OPTION.into(),
                value: factor.to_string(),
            });
        }
        for window in &self.windows {
            window.set_resolution(i32::from(factor));
            window.set_resolution_override(choice.is_some());
        }
    }

    /// Forgets this game's own resolution choice and applies the console's factor, so the
    /// game resumes at the setting the console has.
    fn use_console_resolution(&self) {
        if self.resolution_supported {
            self.choose_resolution(None);
        }
    }

    fn menu_button(&self, button: u32) {
        let button = crate::mapping::as_seen(button, crate::i18n::rtl());
        // Over the key panel, a pad only closes it; the panel is driven by its own rows.
        if self.keys_open.get() {
            if button == input::B {
                self.close_keys();
            }
            return;
        }
        if self.look_open.get() {
            let rows = self.look_rows().len() as i32;
            let focus = self.look_focus.get();
            match button {
                input::UP => self.focus_look((focus - 1).max(0)),
                input::DOWN => self.focus_look((focus + 1).min(rows - 1)),
                input::LEFT => self.step_look(focus, -1),
                input::RIGHT => self.step_look(focus, 1),
                input::A | input::B | input::START => self.close_look(),
                _ => {}
            }
            return;
        }
        if self.slots_open.get() {
            let (focus, load) = (self.slots_focus.get(), self.slots_load.get());
            match button {
                input::LEFT | input::RIGHT | input::UP | input::DOWN => {
                    let (slot, load) =
                        slot_button_move(focus, load, button, |slot| self.loadable(slot));
                    self.focus_slot(slot, load);
                }
                input::A | input::START if load => self.load_from(focus),
                input::A | input::START => self.save_slot(focus),
                input::B => self.close_slots(),
                _ => {}
            }
            return;
        }
        if self.achievements_open.get() {
            let focus = self.achievements_focus.get();
            let step = if button == input::LEFT { -1 } else { 1 };
            match button {
                input::UP if focus == 2 && self.primary().get_achievements_scroll() >= 0.0 => {
                    self.focus_achievements(1);
                }
                input::UP if focus == 2 => self.scroll_achievements(-1.0),
                input::UP => self.focus_achievements((focus - 1).max(0)),
                input::DOWN if focus == 2 => self.scroll_achievements(1.0),
                input::DOWN => self.focus_achievements(focus + 1),
                input::LEFT | input::RIGHT if focus == 0 => self.step_popups(step),
                input::LEFT | input::RIGHT if focus == 1 => self.step_corner(step),
                input::B | input::A | input::START => self.close_achievements(),
                _ => {}
            }
            return;
        }
        let focus = self.menu_focus.get();
        if let Some(next) = menu_move(focus, button, self.menu_items()) {
            return self.set_menu_focus(next);
        }
        let step = if button == input::LEFT { -1 } else { 1 };
        match button {
            input::LEFT | input::RIGHT => {
                if let Some(port) = self.port_row(focus) {
                    self.cycle_port(port, step);
                } else if Some(focus) == self.disc_row() {
                    self.step_disc(step);
                } else if Some(focus) == self.resolution_row() {
                    self.step_resolution(step);
                } else if focus == MENU_VOLUME {
                    self.step_volume(step);
                } else if focus == MENU_FAST_FORWARD {
                    self.step_fast_forward(step);
                }
            }
            input::A | input::START => self.activate(focus.max(0)),
            input::B => self.set_menu(false),
            _ => {}
        }
    }

    fn pads(&self, inputs: &[crate::gamepads::PadInput]) {
        let combo = inputs.iter().any(|p| p.opens_menu);
        if combo && !self.menu_combo.get() {
            self.toggle_menu();
        }
        self.menu_combo.set(combo);
        let buttons = inputs.iter().fold(0u16, |b, p| b | p.menu.buttons);
        let pressed = buttons & !self.pad_buttons.replace(buttons);
        if self.menu_open.get() {
            for (button, _) in crate::mapping::BUTTONS {
                if pressed & 1 << button != 0 {
                    self.menu_button(button);
                }
            }
        }
    }

    fn computer_key(&self, text: &str, pressed: bool, repeat: bool) -> bool {
        let Some(key) = crate::keyboard::retro_key(text) else {
            return false;
        };
        if repeat {
            return true;
        }
        let bit = crate::keyboard::modifier_bit(key.code);
        let modifiers = if pressed {
            self.modifiers.get() | bit
        } else {
            self.modifiers.get() & !bit
        };
        self.modifiers.set(modifiers);
        {
            let mut held = self.held_keys.borrow_mut();
            if pressed {
                held.insert(key.code);
            } else if !held.remove(&key.code) {
                return true;
            }
        }
        self.send(&AppMsg::Key {
            code: key.code,
            character: if pressed { key.character } else { 0 },
            modifiers,
            down: pressed,
        });
        true
    }

    fn release_keys(&self) {
        let held: Vec<u32> = self.held_keys.borrow_mut().drain().collect();
        self.modifiers.set(0);
        for code in held {
            self.send(&AppMsg::Key {
                code,
                character: 0,
                modifiers: 0,
                down: false,
            });
        }
    }

    fn key(&self, text: &str, mods: crate::mapping::Mods, pressed: bool, repeat: bool) -> bool {
        // The key panel gets the key before anything else while it is open: a captured key
        // never reaches the game, Esc cancels the capture or closes the panel (leaving the
        // menu open), and a window-closing combination during a capture is refused instead
        // of quitting the game or being saved as a shortcut.
        match key_handling(
            self.keys_open.get(),
            self.keys_waiting.get(),
            text,
            pressed,
            repeat,
        ) {
            KeyHandling::Pass => {}
            KeyHandling::Capture => {
                if capture_refuses(text, mods) {
                    self.refresh_keys(Some(&tr!(
                        "That combination closes the game. Choose a different key."
                    )));
                } else {
                    self.capture_key(text, mods);
                }
                return true;
            }
            KeyHandling::Cancel => {
                if self.keys_waiting.get().is_some() {
                    self.keys_waiting.set(None);
                    self.refresh_keys(None);
                } else {
                    self.close_keys();
                }
                return true;
            }
            KeyHandling::Swallow => return true,
        }
        if closes_window(text, mods) {
            if pressed && !repeat {
                (self.finish)();
            }
            return true;
        }
        if !self.primary().get_failure().is_empty() {
            return false;
        }
        if self.computer {
            let menu_key = text.chars().eq([char::from(slint::platform::Key::F12)]);
            if menu_key {
                if pressed && !repeat {
                    self.toggle_menu();
                }
                return true;
            }
            if !self.menu_open.get() {
                return self.paused.get() || self.computer_key(text, pressed, repeat);
            }
        }
        let mappings = self.mappings.borrow();
        let action = map_key(text, mods, &mappings);
        if self.menu_open.get() {
            if let Some(KeyAction::Button(button)) = action {
                if pressed {
                    self.menu_button(button);
                }
                return true;
            }
        }
        let result = self
            .controls
            .borrow_mut()
            .key(text, mods, pressed, repeat, &mappings);
        match result {
            None => false,
            Some(commands) => {
                self.run_commands(commands);
                true
            }
        }
    }

    fn window_active(&self, active: bool) {
        if !active {
            self.capture_mouse(false);
        }
        // Smoke tests must produce frames even when another window has focus.
        if active {
            if self.focus_paused.replace(false) && !self.menu_open.get() {
                self.set_paused(false);
            }
        } else if self.smoke.is_none() && self.pause_unfocused.get() && !self.paused.get() {
            self.focus_paused.set(true);
            self.set_paused(true);
        }
    }

    fn apply_prefs(&self, prefs: &Preferences) {
        self.pause_unfocused.set(prefs.pause_unfocused);
        self.popups.set(prefs.achievement_popups);
        self.corner.set(prefs.achievement_corner);
        self.apply_popups();
        self.apply_fast_forward(prefs.fast_forward);
        self.volume.set(prefs.volume);
        for window in &self.windows {
            window.set_volume(i32::from(prefs.volume));
            window
                .global::<crate::Palette>()
                .set_color_scheme(prefs.color_scheme());
        }
        self.send(&AppMsg::Volume(prefs.volume));
    }
}

pub fn launch(
    opts: GameOptions,
    on_closed: impl Fn(Option<CoreIdentity>, bool) + 'static,
    open_controllers: impl Fn() + 'static,
) -> anyhow::Result<RunningGame> {
    let hardcore = opts.achievements.as_ref().is_some_and(|a| a.hardcore);
    let tracks_achievements = opts.achievements.is_some();
    // The pause menu's resolution stepper exists only for the core that applies it at runtime.
    // The game starts at its own saved factor when it has a valid one, else at the console's;
    // both the normal launch and a graphics fallback relaunch come through here.
    let resolution_supported =
        opts.core.file_stem().and_then(|s| s.to_str()) == Some(RESOLUTION_CORE);
    let resolution_console = launched_resolution(&opts.options);
    let resolution_override = opts
        .resolution_override
        .filter(|_| resolution_supported)
        .filter(|v| (RESOLUTION_MIN..=RESOLUTION_MAX).contains(v));
    let resolution = effective_resolution(resolution_console, resolution_override);
    let mut options = opts.options;
    if let Some(choice) = resolution_override {
        if let Some(entry) = options.iter_mut().find(|(key, _)| key == RESOLUTION_OPTION) {
            entry.1 = choice.to_string();
        } else {
            options.push((RESOLUTION_OPTION.into(), choice.to_string()));
        }
    }
    let cfg = SessionConfig {
        title: opts.title.clone(),
        runner: paths::runner_exe()?,
        core: opts.core,
        rom: opts.rom,
        system_dir: paths::system_dir(),
        save_dir: opts.save_dir.clone(),
        states_dir: opts.states_dir.clone(),
        jit: opts.jit,
        vulkan: opts.vulkan,
        install_system: opts.install_system,
        load_slot: opts.load_slot,
        options,
        volume: opts.prefs.volume,
        auto_state: opts.auto_state,
        disc_cache: opts.disc_cache,
    };
    let session = Session::start(&cfg)?;
    let states = opts.states;

    let ui = GameWindow::new()?;
    if !crate::i18n::applied() {
        crate::i18n::apply(crate::i18n::pick(0));
    }
    ui.set_game_title(format!("{} — Rompagnons", opts.title).into());
    ui.set_game_name(opts.title.clone().into());
    ui.set_large_top(opts.screen_layout == ScreenLayout::LargeTop);
    ui.on_game_geometry(game_geometry);
    ui.set_mouse_mode(opts.mouse);
    ui.set_menu_key(if opts.computer { "F12" } else { "Esc" }.into());
    ui.set_has_achievements(tracks_achievements);
    ui.set_hardcore(hardcore);
    ui.set_states(states);
    ui.set_achievements_label(tr!("Not started yet").into());
    {
        let mappings = opts.mappings.borrow();
        let label = |hotkey| crate::mapping::combo_label(&mappings.hotkey_key(hotkey)).into();
        ui.set_pause_key(label(Hotkey::Pause));
        ui.set_save_key(label(Hotkey::SaveState));
        ui.set_load_key(label(Hotkey::LoadState));
        ui.set_slot_key(label(Hotkey::NextSlot));
        ui.set_fullscreen_key(label(Hotkey::Fullscreen));
        ui.set_screenshot_key(label(Hotkey::Screenshot));
        ui.set_fast_forward_key(label(Hotkey::FastForward));
    }
    ui.set_has_menu(true);
    ui.set_status(tr!("Starting…").into());
    let windows = vec![ui];
    for window in &windows {
        window.global::<crate::Locale>().set_rtl(crate::i18n::rtl());
        window
            .global::<crate::Palette>()
            .set_color_scheme(opts.prefs.color_scheme());
        window.set_volume(i32::from(opts.prefs.volume));
        window.set_resolution_supported(resolution_supported);
        window.set_resolution(i32::from(resolution));
        window.set_resolution_override(resolution_override.is_some());
    }

    let finished = Rc::new(Cell::new(false));
    let closing = finished.clone();
    let started: Rc<RefCell<Option<CoreIdentity>>> = Rc::default();
    let game = Rc::new_cyclic(|weak: &Weak<Game>| {
        let finish: Rc<dyn Fn()> = Rc::new({
            let weak = weak.clone();
            let started = started.clone();
            move || {
                if finished.replace(true) {
                    return;
                }
                let game = weak.upgrade();
                // Whether the session ended in hardcore mode, which RomM records with the save.
                let hardcore = game.as_ref().is_some_and(|g| g.hardcore.get());
                if let Some(game) = game {
                    game.write_auto_thumbnail();
                    game.save_placements();
                    game.capture_mouse(false);
                    game.session.borrow_mut().request_stop();
                    for window in &game.windows {
                        let _ = window.hide();
                    }
                }
                on_closed(started.borrow().clone(), hardcore);
            }
        });
        Game {
            session: RefCell::new(session),
            shading: windows.iter().map(shade).collect(),
            look: RefCell::new(opts.look),
            look_open: Cell::new(false),
            look_focus: Cell::new(0),
            windows,
            controls: RefCell::new(Controls::default()),
            paused: Cell::new(false),
            fast_forward: Cell::new(false),
            fast_forward_index: Cell::new(opts.prefs.fast_forward),
            fast_forward_changed: opts.fast_forward_changed,
            menu_open: Cell::new(false),
            focus_paused: Cell::new(false),
            pause_unfocused: Cell::new(opts.prefs.pause_unfocused),
            finish,
            open_controllers: Box::new(open_controllers),
            mappings: opts.mappings.clone(),
            keys_open: Cell::new(false),
            keys_waiting: Cell::new(None),
            platform: opts.platform.clone(),
            platform_name: opts.platform_name.clone(),
            save_mapping: opts.save_mapping,
            menu_focus: Cell::new(-1),
            pad_buttons: Cell::new(0),
            menu_combo: Cell::new(false),
            mouse_captured: Cell::new(false),
            mouse_buttons: Cell::new(0),
            always_mouse: opts.mouse,
            port_options: RefCell::default(),
            port_devices: RefCell::default(),
            discs: Cell::new(None),
            rumble: RefCell::default(),
            saved_ports: opts.port_devices.clone(),
            save_ports: opts.save_ports,
            volume: Cell::new(opts.prefs.volume),
            volume_changed: opts.volume_changed,
            popups: Cell::new(opts.prefs.achievement_popups),
            corner: Cell::new(opts.prefs.achievement_corner),
            popups_changed: opts.popups_changed,
            achievements_focus: Cell::new(0),
            save_placement: opts.save_placement,
            computer: opts.computer,
            held_keys: RefCell::default(),
            modifiers: Cell::new(0),
            rotation: Cell::new(0),
            screen_layout: opts.screen_layout,
            nuzlocke: RefCell::new(None),
            aim: Cell::new((0, 0)),
            title: opts.title.clone(),
            screenshot_dir: opts.save_dir.join(crate::screenshot::FOLDER),
            screenshot_wanted: Cell::new(false),
            screenshots: std::sync::mpsc::channel(),
            screenshot_taken: opts.screenshot_taken,
            achievements: RefCell::new(
                opts.achievements
                    .map(crate::achievements::popups::Link::new),
            ),
            achievements_open: Cell::new(false),
            smoke: opts.smoke.map(RefCell::new),
            _awake: crate::awake::Awake::begin(),
            achievement_list: RefCell::default(),
            hardcore: Cell::new(hardcore),
            states,
            resolution: Cell::new(resolution),
            resolution_console,
            resolution_changed: opts.resolution_changed,
            resolution_supported,
            states_dir: opts.states_dir.clone(),
            slots_open: Cell::new(false),
            slots_focus: Cell::new(1),
            slots_load: Cell::new(false),
            thumbnail_wanted: Cell::new(None),
            thumbnail_frame: Cell::new(0),
            recent_thumbnail: RefCell::new(None),
            thumbnails: std::sync::mpsc::channel(),
        }
    });
    let _ = game
        .controls
        .borrow_mut()
        .set_keyboard_player(opts.players.borrow().player(KEYBOARD));
    for window in &game.windows {
        wire(window, &game);
    }
    game.apply_look();
    game.apply_popups();

    let timer = Timer::default();
    timer.start(TimerMode::Repeated, Duration::from_millis(4), {
        let weak = Rc::downgrade(&game);
        let mut buf = Vec::new();
        let mut last_seq = 0;
        let mut shown = None;
        let mut frame_count: u32 = 0;
        let gamepads = opts.gamepads.clone();
        let players = opts.players.clone();
        let mappings = opts.mappings.clone();
        let nintendo = opts.nintendo;
        let mut known: HashSet<String> = HashSet::new();
        let mut first_poll = true;
        let resumed = opts.load_slot == Some(0);
        let launched = std::time::Instant::now();
        let states_dir = opts.states_dir.clone();
        let vulkan = opts.vulkan;
        let graphics_failed = opts.graphics_failed;
        let mut missing_key = opts.missing_key;
        let first_frame = opts.first_frame;
        let mut frame_shown = false;
        let mut said_why = false;
        let mut vulkan_reported = false;
        let mut ended = false;
        move || {
            let Some(game) = weak.upgrade() else { return };
            if let Some(nuzlocke) = game.nuzlocke.borrow_mut().as_mut() {
                if let Some(layouts) = &nuzlocke.layouts {
                    match layouts.try_recv() {
                        Ok(layouts) => {
                            game.send(&AppMsg::WatchNuzlocke(layouts));
                            nuzlocke.layouts = None;
                        }
                        Err(mpsc::TryRecvError::Disconnected) => nuzlocke.layouts = None,
                        Err(mpsc::TryRecvError::Empty) => {}
                    }
                }
            }
            let ui = game.primary();
            if ended && game.smoke.is_none() {
                return;
            }
            let (inputs, states): (Vec<_>, Vec<_>) = {
                let mut pads = gamepads.borrow_mut();
                pads.poll();
                let connected = pads.connected();
                let keys: Vec<String> = connected.iter().map(|p| p.key.clone()).collect();
                let mut players = players.borrow_mut();
                for pad in &connected {
                    if !known.insert(pad.key.clone()) {
                        continue;
                    }
                    let player = players.connect(&pad.key, &keys);
                    if !first_poll {
                        flash(
                            ui,
                            match player {
                                Some(p) => tr!("{name} → Player {p}", name = pad.name, p),
                                None => tr!(
                                    "{} connected. Choose its player in Settings.",
                                    pad.name
                                ),
                            },
                        );
                    }
                }
                known.retain(|k| keys.contains(k));
                first_poll = false;
                let inputs = pads.states(&mappings.borrow(), nintendo);
                let family = pads.family_in_use(&mappings.borrow());
                let combo = mappings.borrow().menu_combo();
                let guide = if combo.is_empty() {
                    crate::i18n::translate(family.map_or("Guide", |family| {
                        crate::pad_labels::name(family, crate::gamepads::Button::Mode)
                    }))
                } else {
                    crate::pad_labels::combo_name(family.unwrap_or_default(), &combo)
                };
                if ui.get_guide_name() != guide.as_str() {
                    ui.set_guide_name(guide.into());
                }
                let states = inputs
                    .iter()
                    .map(|p| (players.player(&p.key), p.state))
                    .collect();
                (inputs, states)
            };
            game.pads(&inputs);
            game.send_mouse_motion();
            game.rumble
                .borrow_mut()
                .set_quiet(game.paused.get() || game.menu_open.get());
            if let Some(motors) = game.rumble.borrow_mut().due(std::time::Instant::now()) {
                let players = players.borrow();
                gamepads.borrow_mut().rumble(
                    |key| {
                        players
                            .player(key)
                            .map_or((0, 0), |p| motors[usize::from(p) - 1])
                    },
                    crate::rumble::RUMBLE_FOR,
                );
            }
            if !game.paused.get() && !game.menu_open.get() {
                let keyboard = players.borrow().player(KEYBOARD);
                let mut commands = game.controls.borrow_mut().set_keyboard_player(keyboard);
                commands.extend(game.controls.borrow_mut().set_gamepads(states));
                game.run_commands(commands);
            }
            let mut fresh = false;
            let events = {
                let session = game.session.borrow();
                if let Some(info) = session.frames.read_into(last_seq, &mut buf) {
                    last_seq = info.seq;
                    fresh = true;
                    frame_count = frame_count.wrapping_add(1);
                    if !frame_shown {
                        frame_shown = true;
                        first_frame();
                    }
                    shown = Some((info.width, info.height, info.aspect));
                    if game.rotation.get() % 4 != 0 {
                        let turns = game.rotation.get();
                        let (rotated, w, h) =
                            crate::rotation::rotate(&buf, info.width, info.height, turns);
                        show_frame(ui, &game.shading[0], &rotated, w, h, info.aspect);
                    } else {
                        show_frame(ui, &game.shading[0], &buf, info.width, info.height, info.aspect);
                    }
                }
                session.poll_events()
            };
            if game.screenshot_wanted.take() {
                game.capture(&buf, shown);
            }
            game.take_thumbnails(&buf, shown, frame_count);
            if let Some(smoke) = &game.smoke {
                let mut step = smoke.borrow().tick(std::time::Instant::now());
                if let (crate::smoke::Step::Wait, true, Some((w, h, _))) = (&step, fresh, shown) {
                    step = smoke.borrow_mut().frame(&buf, w, h, last_seq);
                }
                game.smoke_step(step);
            }
            game.thumbnail_written();
            game.screenshot_saved();
            game.show_achievements(std::time::Instant::now());
            for event in events {
                if let SessionEvent::Runner(RunnerMsg::NuzlockeEncounter(encounter)) = event {
                    if let Some(nuzlocke) = game.nuzlocke.borrow().as_ref() {
                        let revision = ui.get_nuzlocke_encounter_revision().wrapping_add(1);
                        ui.set_nuzlocke_encounter_revision(revision);
                        ui.set_nuzlocke_encounter(Default::default());
                        if let Some(encounter) = encounter {
                            let _ = nuzlocke.encounters.send((revision, encounter));
                        }
                    }
                    continue;
                }
                if let SessionEvent::Runner(RunnerMsg::NuzlockeTeam(team)) = event {
                    if let Some(nuzlocke) = game.nuzlocke.borrow().as_ref() {
                        let _ = nuzlocke.team.send(team);
                    }
                    continue;
                }
                if let SessionEvent::Runner(RunnerMsg::AchievementsRequest {
                    id,
                    url,
                    post,
                    content_type,
                    agent,
                }) = event
                {
                    if let Some(link) = game.achievements.borrow().as_ref() {
                        link.request(id, url, post, content_type, agent);
                    }
                    continue;
                }
                if let SessionEvent::Runner(RunnerMsg::Achievement(event)) = event {
                    if let Some(link) = game.achievements.borrow_mut().as_mut() {
                        link.event(&event);
                    }
                    if matches!(event, romp_proto::msg::AchievementEvent::HardcoreOff(_)) {
                        game.hardcore.set(false);
                        for window in &game.windows {
                            window.set_hardcore(false);
                        }
                    }
                    if matches!(
                        event,
                        romp_proto::msg::AchievementEvent::GameLoaded { .. }
                            | romp_proto::msg::AchievementEvent::Unlocked { .. }
                    ) {
                        game.send(&AppMsg::ListAchievements);
                    }
                    continue;
                }
                if let (Some(smoke), SessionEvent::Runner(RunnerMsg::StateWritten { slot, ok })) =
                    (&game.smoke, &event)
                {
                    game.smoke_step(smoke.borrow().state_written(*slot, *ok, &states_dir));
                }
                if let (Some(smoke), SessionEvent::Ended { code, .. }) = (&game.smoke, &event) {
                    if *code != Some(0) {
                        smoke.borrow().ended(*code);
                        (game.finish)();
                    }
                }
                if let SessionEvent::Runner(RunnerMsg::StateWritten { ok: true, .. }) = &event {
                    if game.slots_open.get() {
                        game.show_slots();
                    }
                }
                if let SessionEvent::Runner(RunnerMsg::AchievementList(list)) = event {
                    game.achievement_list_arrived(list);
                    continue;
                }
                if let SessionEvent::Runner(RunnerMsg::Controllers { ports }) = event {
                    game.set_ports(ports);
                    continue;
                }
                if let SessionEvent::Runner(RunnerMsg::Rumble { port, strong, weak }) = event {
                    game.rumble.borrow_mut().set(port, strong, weak);
                    continue;
                }
                if let SessionEvent::Runner(RunnerMsg::Discs { count, current }) = event {
                    game.set_discs(Discs { count, current });
                    continue;
                }
                if let SessionEvent::Runner(RunnerMsg::Rotation(turns)) = event {
                    tracing::debug!(turns, "rotation");
                    game.rotation.set(turns);
                    let tall = turns % 2 == 1;
                    let window = ui.window();
                    let size = window.size();
                    let window_tall = size.height > size.width;
                    if tall != window_tall && !window.is_fullscreen() {
                        let (w, h) = if tall { (600.0, 800.0) } else { (960.0, 720.0) };
                        window.set_size(slint::LogicalSize::new(w, h));
                    }
                    continue;
                }
                if let SessionEvent::Runner(RunnerMsg::VulkanFailed { reason }) = event {
                    tracing::warn!("the emulator's Vulkan graphics failed: {reason}");
                    said_why = true;
                    vulkan_reported = true;
                    if let Some(failed) = &graphics_failed {
                        failed(GraphicsFailure::Reported(reason));
                        // No automatic save is written, so its picture stays as it was too.
                        game.recent_thumbnail.borrow_mut().take();
                        (game.finish)();
                    }
                    continue;
                }
                if matches!(
                    event,
                    SessionEvent::Runner(RunnerMsg::Exited { error: Some(_) })
                ) {
                    said_why = true;
                }
                let started_now = matches!(event, SessionEvent::Runner(RunnerMsg::Started { .. }));
                let died_early = !closing.get()
                    && matches!(&event, SessionEvent::Ended { code, .. }
                        if died_early_on_vulkan(vulkan, said_why, frame_shown, *code));
                // A runner stopped by its graphics didn't fail to load the save.
                let failed_resume = failed_resume(
                    resumed,
                    vulkan_reported,
                    died_early,
                    launched.elapsed() < RESUME_GRACE,
                    &event,
                );
                if matches!(event, SessionEvent::Ended { .. }) {
                    ended = true;
                    game.capture_mouse(false);
                    // Left open behind the error, the key panel would go on taking every key.
                    game.close_keys();
                }
                handle_event(ui, event, &game.finish, &started);
                if ended && !closing.get() && crate::cemu::missing_key(&ui.get_failure()) {
                    if let Some(check) = missing_key.take() {
                        check(ui);
                    }
                }
                if let (true, Some(failed)) = (died_early, &graphics_failed) {
                    failed(GraphicsFailure::Unconfirmed);
                    (game.finish)();
                }
                if failed_resume {
                    if let Err(e) = crate::saves::set_aside_auto_state(&states_dir) {
                        tracing::warn!("setting aside the automatic save: {e}");
                    }
                    ui.set_resume_advice(
                        tr!("The game couldn't continue from where you left off, so that automatic save was set aside. Start the game again to play from the beginning or from a save slot.").into(),
                    );
                }
                if started_now {
                    let start = game
                        .achievements
                        .borrow()
                        .as_ref()
                        .map(crate::achievements::popups::Link::start_message);
                    if let Some(message) = start {
                        game.send(&message);
                    }
                }
                if started_now && game.computer {
                    flash(
                        ui,
                        tr!("Your keyboard goes to the game. Press {key} for the menu.", key = "F12"),
                    );
                }
            }
        }
    });

    let placements = opts.placements;
    let saved = |i: usize| placements.get(i).copied().flatten();
    for (i, window) in game.windows.iter().enumerate() {
        if let Some(placement) = saved(i) {
            placement.apply(window.window());
        }
    }
    let ui = game.primary();
    game.apply_fast_forward(opts.prefs.fast_forward);
    ui.show()?;
    crate::scale::track(ui);
    if opts.prefs.fullscreen {
        ui.window().set_fullscreen(true);
        ui.set_fullscreen(true);
    }
    if let Some(window) = game.windows.get(1) {
        window.show()?;
        crate::scale::track(window);
        if saved(1).is_none() {
            let position = ui.window().position();
            let width = ui.window().size().width as i32;
            window.window().set_position(slint::PhysicalPosition::new(
                position.x + width + 16,
                position.y,
            ));
        }
    }
    Ok(RunningGame::Core(CoreGame {
        game,
        _timer: timer,
    }))
}

/// Draws `window`'s game through the shader with the window's own OpenGL, as the picture it shows.
fn shade(window: &GameWindow) -> Rc<RefCell<crate::shading::Shading>> {
    let shading = Rc::new(RefCell::new(crate::shading::Shading::default()));
    let state = shading.clone();
    let weak = window.as_weak();
    let installed = window
        .window()
        .set_rendering_notifier(move |rendering, api| {
            let mut state = state.borrow_mut();
            match rendering {
                slint::RenderingState::RenderingSetup => {
                    if let slint::GraphicsAPI::NativeOpenGL { get_proc_address } = api {
                        state.setup(get_proc_address);
                    } else {
                        tracing::warn!("shaders need OpenGL, which this window doesn't draw with");
                        state.set_unavailable();
                        if let Some(window) = weak.upgrade() {
                            show_plain(&window, &state);
                        }
                    }
                }
                slint::RenderingState::BeforeRendering => {
                    let Some(window) = weak.upgrade() else { return };
                    if !state.active() {
                        return;
                    }
                    let size = window.window().size();
                    if let Some(drawn) = state.draw((size.width, size.height)) {
                        let texture = unsafe {
                            slint::BorrowedOpenGLTextureBuilder::new_gl_2d_rgba_texture(
                                drawn.texture,
                                (drawn.width, drawn.height).into(),
                            )
                        }
                        .origin(slint::BorrowedOpenGLTextureOrigin::TopLeft)
                        .build();
                        window.set_frame(texture);
                    } else if !state.active() {
                        show_plain(&window, &state);
                    }
                    if state.settling() {
                        window.window().request_redraw();
                    }
                }
                slint::RenderingState::RenderingTeardown => state.teardown(),
                _ => {}
            }
        });
    if let Err(e) = installed {
        tracing::warn!("shaders are unavailable in this window: {e}");
        shading.borrow_mut().set_unavailable();
    }
    shading
}

/// Shows the game's last frame as it is, for when the shader stops drawing it.
fn show_plain(window: &GameWindow, shading: &crate::shading::Shading) {
    if let Some((rgba, width, height)) = shading.frame() {
        let pixels = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(rgba, width, height);
        window.set_frame(Image::from_rgba8(pixels));
    }
}

fn show_frame(
    window: &GameWindow,
    shading: &RefCell<crate::shading::Shading>,
    rgba: &[u8],
    width: u32,
    height: u32,
    aspect: f32,
) {
    let aspect = if aspect > 0.0 {
        aspect
    } else {
        width as f32 / height.max(1) as f32
    };
    window.set_aspect(aspect);
    shading.borrow_mut().set_frame(rgba, width, height, aspect);
    if shading.borrow().active() {
        window.window().request_redraw();
        return;
    }
    let pixels = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(rgba, width, height);
    window.set_frame(Image::from_rgba8(pixels));
}

fn wire(window: &GameWindow, game: &Rc<Game>) {
    let weak = Rc::downgrade(game);
    let with = move |f: &dyn Fn(&Game)| {
        if let Some(game) = weak.upgrade() {
            f(&game);
        }
    };
    let with = Rc::new(with);
    window.on_pointer({
        let with = with.clone();
        move |u, v, pressed| with(&|g| g.pointer(u, v, pressed))
    });
    window.window().on_close_requested({
        let with = with.clone();
        move || {
            with(&|g| (g.finish)());
            slint::CloseRequestResponse::HideWindow
        }
    });
    window.on_key_event({
        let with = with.clone();
        move |text, pressed, repeat, modifiers| {
            let mods = crate::mapping::Mods {
                ctrl: modifiers.control,
                alt: modifiers.alt,
                shift: modifiers.shift,
                meta: modifiers.meta,
            };
            let handled = Cell::new(false);
            with(&|g| handled.set(g.key(&text, mods, pressed, repeat)));
            handled.get()
        }
    });
    window.on_focus_lost({
        let with = with.clone();
        move || {
            with(&|g| {
                g.release_keys();
                let released = g.controls.borrow_mut().release_all();
                g.run_commands(released);
            });
        }
    });
    window.on_window_active({
        let with = with.clone();
        move |active| with(&|g| g.window_active(active))
    });
    window.on_capture_mouse({
        let with = with.clone();
        move || with(&|g| g.capture_mouse(true))
    });
    window.on_mouse_button({
        let with = with.clone();
        move |bit, pressed| with(&|g| g.mouse_button(bit, pressed))
    });
    window.on_cycle_port({
        let with = with.clone();
        move |row, step| {
            with(&|g| {
                let port = usize::try_from(row)
                    .ok()
                    .and_then(|r| g.pickable_ports().get(r).copied());
                if let Some(port) = port {
                    g.cycle_port(port, step);
                }
            });
        }
    });
    window.on_step_disc({
        let with = with.clone();
        move |step| with(&|g| g.step_disc(step))
    });
    window.on_resume({
        let with = with.clone();
        move || with(&|g| g.set_menu(false))
    });
    window.on_toggle_pause({
        let with = with.clone();
        move || with(&|g| g.set_paused(!g.paused.get()))
    });
    window.on_restart({
        let with = with.clone();
        move || with(&|g| g.restart())
    });
    window.on_step_fast_forward({
        let with = with.clone();
        move |delta| with(&|g| g.step_fast_forward(delta))
    });
    window.on_step_volume({
        let with = with.clone();
        move |delta| with(&|g| g.step_volume(delta))
    });
    window.on_step_resolution({
        let with = with.clone();
        move |delta| with(&|g| g.step_resolution(delta))
    });
    window.on_use_console_resolution({
        let with = with.clone();
        move || with(&|g| g.use_console_resolution())
    });
    window.on_toggle_fullscreen({
        let with = with.clone();
        move || with(&|g| g.toggle_fullscreen())
    });
    window.on_take_screenshot({
        let with = with.clone();
        move || with(&|g| g.screenshot_wanted.set(true))
    });
    window.on_open_look({
        let with = with.clone();
        move || with(&|g| g.open_look())
    });
    window.on_close_look({
        let with = with.clone();
        move || with(&|g| g.close_look())
    });
    window.on_step_look({
        let with = with.clone();
        move |row, delta| with(&|g| g.step_look(row, delta))
    });
    window.on_open_slots({
        let with = with.clone();
        move || with(&|g| g.open_slots())
    });
    window.on_close_slots({
        let with = with.clone();
        move || with(&|g| g.close_slots())
    });
    window.on_save_slot({
        let with = with.clone();
        move |slot| with(&|g| g.save_slot(u8::try_from(slot).unwrap_or(1)))
    });
    window.on_load_slot({
        let with = with.clone();
        move |slot| with(&|g| g.load_from(u8::try_from(slot).unwrap_or(1)))
    });
    window.on_open_achievements({
        let with = with.clone();
        move || with(&|g| g.open_achievements())
    });
    window.on_close_achievements({
        let with = with.clone();
        move || with(&|g| g.close_achievements())
    });
    window.on_step_popups({
        let with = with.clone();
        move |delta| with(&|g| g.step_popups(delta))
    });
    window.on_step_corner({
        let with = with.clone();
        move |delta| with(&|g| g.step_corner(delta))
    });
    window.on_open_controllers({
        let with = with.clone();
        move || with(&|g| (g.open_controllers)())
    });
    window.on_open_keys({
        let with = with.clone();
        move || with(&|g| g.open_keys())
    });
    window.on_close_keys({
        let with = with.clone();
        move || with(&|g| g.close_keys())
    });
    window.on_pick_key({
        let with = with.clone();
        move |row| with(&|g| g.pick_key(row))
    });
    window.on_pick_hotkey({
        let with = with.clone();
        move |row| with(&|g| g.pick_hotkey(row))
    });
    window.on_quit({
        let with = with.clone();
        move || with(&|g| (g.finish)())
    });
}

/// What the game window says while the runner unpacks a disc; once it is all out the core is
/// starting, as for a game that needed no unpacking.
fn unpacking_text(percent: u8) -> String {
    if percent >= 100 {
        tr!("Starting…")
    } else {
        tr!("Unpacking the disc… {percent}%", percent)
    }
}

fn handle_event(
    ui: &GameWindow,
    event: SessionEvent,
    finish: &Rc<dyn Fn()>,
    started: &RefCell<Option<CoreIdentity>>,
) {
    if let SessionEvent::Ended { code, .. } = &event {
        tracing::info!(?code, "emulator exited");
    }
    match event {
        SessionEvent::Runner(RunnerMsg::Started {
            core_name,
            core_version,
            ..
        }) => {
            tracing::info!("running {core_name} {core_version}");
            ui.set_status("".into());
            *started.borrow_mut() = Some((core_name, core_version));
        }
        SessionEvent::Runner(RunnerMsg::StateWritten { slot, ok }) => flash(
            ui,
            if ok {
                tr!("Saved to slot {slot}", slot)
            } else {
                tr!("Could not save slot {slot}", slot)
            },
        ),
        SessionEvent::Runner(RunnerMsg::StateLoaded { slot, ok }) => flash(
            ui,
            if ok {
                tr!("Loaded slot {slot}", slot)
            } else {
                tr!("Slot {slot} is empty or unreadable", slot)
            },
        ),
        SessionEvent::Runner(RunnerMsg::Unpacking { percent }) => {
            ui.set_status(unpacking_text(percent).into());
        }
        SessionEvent::Runner(RunnerMsg::Exited { error: Some(error) }) => {
            ui.set_failure(error.into());
        }
        SessionEvent::Runner(_) => {}
        SessionEvent::Ended { code: Some(0), .. } if ui.get_failure().is_empty() => finish(),
        SessionEvent::Ended { code, log_tail } => {
            let code = code.map_or(tr!("a signal"), |c| tr!("code {}", c));
            let stopped = tr!("The emulator stopped ({code}).", code);
            if ui.get_failure().is_empty() {
                ui.set_failure(stopped.clone().into());
                ui.set_diagnostics(log_tail.join("\n").into());
            } else {
                ui.set_diagnostics(format!("{stopped}\n\n{}", log_tail.join("\n")).into());
            }
        }
    }
}

fn flash(ui: &GameWindow, text: String) {
    flash_for(ui, text, Duration::from_secs(2));
}

fn flash_for(ui: &GameWindow, text: String, shown_for: Duration) {
    ui.set_status(text.into());
    let ui = ui.as_weak();
    Timer::single_shot(shown_for, move || {
        if let Some(ui) = ui.upgrade() {
            ui.set_status("".into());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::game_geometry;

    #[test]
    fn large_top_panel_stays_in_the_free_corner_of_the_visible_frame() {
        for (window, expected_origin) in [
            ((560.0, 240.0), (0.0, 0.0)),
            ((1500.0, 240.0), (470.0, 0.0)),
            ((560.0, 720.0), (0.0, 240.0)),
        ] {
            let layout = game_geometry(window.0, window.1, 7.0 / 3.0);
            let f = layout.frame;
            let p = layout.large_top_panel;
            let near = |a: f32, b: f32| (a - b).abs() < 0.001;
            assert!(near(f.x, expected_origin.0) && near(f.y, expected_origin.1));
            assert!(near(f.width, 560.0) && near(f.height, 240.0));
            assert!(near(p.x, f.x + 400.0) && near(p.y, f.y));
            assert!(near(p.x + p.width, f.x + f.width));
            assert!(near(p.y + p.height, f.y + 120.0));
        }
    }

    #[test]
    fn large_top_panel_accounts_for_black_bars_inside_the_core_frame() {
        let layout = game_geometry(1500.0, 280.0, 2.0);
        let f = layout.frame;
        let p = layout.large_top_panel;
        assert_eq!((f.x, f.y, f.width, f.height), (470.0, 0.0, 560.0, 280.0));
        assert_eq!((p.x, p.width), (870.0, 160.0));
        assert!((p.y - 20.0).abs() < 0.001);
        assert!((p.height - 120.0).abs() < 0.001);
    }

    /// The side column needs a right band of at least this many pixels, as game.slint
    /// decides with `geometry.free-right >= 150`.
    const SINGLE_SIDE_MIN: f32 = 150.0;

    #[test]
    fn gb_in_a_wide_window_leaves_a_side_band_wide_enough_for_the_team_column() {
        // GB/GBC are 10:9: in a 16:9 window the image is 1200 wide, with 360 px bands.
        let layout = game_geometry(1920.0, 1080.0, 10.0 / 9.0);
        let f = layout.frame;
        assert!((f.x - 360.0).abs() < 0.001);
        assert!((f.width - 1200.0).abs() < 0.001);
        assert!((layout.free_right - 360.0).abs() < 0.001);
        assert!(layout.free_right >= SINGLE_SIDE_MIN);
        let p = layout.side_panel;
        assert!((p.x - 1560.0).abs() < 0.001);
        assert!((p.y - 0.0).abs() < 0.001);
        assert!((p.width - 360.0).abs() < 0.001);
        assert!((p.height - 1080.0).abs() < 0.001);
        // The band hugs the right edge of the window and starts at the image's right edge.
        assert!((p.x + p.width - 1920.0).abs() < 0.001);
        assert!((p.x - (f.x + f.width)).abs() < 0.001);
    }

    #[test]
    fn gba_in_a_matching_window_leaves_too_narrow_a_band_for_the_column() {
        // GBA is 3:2: in a 1280x720 window the image is 1080 wide, bands are 100 px,
        // under the threshold, so the team falls back to the corner strip.
        let layout = game_geometry(1280.0, 720.0, 3.0 / 2.0);
        let f = layout.frame;
        assert!((f.x - 100.0).abs() < 0.001);
        assert!((layout.free_right - 100.0).abs() < 0.001);
        assert!(layout.free_right < SINGLE_SIDE_MIN);
        let p = layout.side_panel;
        assert!((p.x - 1180.0).abs() < 0.001);
        assert!((p.width - 100.0).abs() < 0.001);
    }

    #[test]
    fn a_window_exactly_as_wide_as_the_image_leaves_no_side_band() {
        let layout = game_geometry(960.0, 720.0, 4.0 / 3.0);
        assert!((layout.free_right - 0.0).abs() < 0.001);
        assert!((layout.side_panel.width - 0.0).abs() < 0.001);
        assert!((layout.side_panel.x - 960.0).abs() < 0.001);
    }

    #[test]
    fn shutdown_keeps_the_load_error_and_the_entire_log_tail() {
        struct Display;
        impl slint::platform::Platform for Display {
            fn create_window_adapter(
                &self,
            ) -> Result<Rc<dyn slint::platform::WindowAdapter>, slint::PlatformError> {
                Ok(
                    slint::platform::software_renderer::MinimalSoftwareWindow::new(
                        Default::default(),
                    ),
                )
            }
        }
        slint::platform::set_platform(Box::new(Display)).unwrap();
        let ui = GameWindow::new().unwrap();
        let started = RefCell::new(None);
        let finish: Rc<dyn Fn()> = Rc::new(|| panic!("dismissed the error"));
        handle_event(
            &ui,
            SessionEvent::Runner(RunnerMsg::Exited {
                error: Some("Missing disc key".into()),
            }),
            &finish,
            &started,
        );
        let log_tail: Vec<_> = (0..40).map(|i| format!("line {i}")).collect();
        let log = log_tail.join("\n");
        handle_event(
            &ui,
            SessionEvent::Ended {
                code: None,
                log_tail,
            },
            &finish,
            &started,
        );
        assert_eq!(ui.get_failure(), "Missing disc key");
        assert!(ui.get_diagnostics().ends_with(&log));
    }

    #[test]
    fn only_a_silent_death_before_the_first_frame_on_vulkan_blames_the_graphics() {
        use super::died_early_on_vulkan as died;
        assert!(died(true, false, false, Some(1)));
        assert!(died(true, false, false, None), "killed by a signal");
        assert!(!died(false, false, false, Some(1)), "on OpenGL");
        assert!(!died(true, true, false, Some(1)), "it said why");
        assert!(!died(true, false, true, Some(1)), "it had drawn");
        assert!(!died(true, false, false, Some(0)), "it closed");
    }

    #[test]
    fn a_vulkan_death_before_the_first_frame_is_not_a_failed_resume() {
        use super::{died_early_on_vulkan as died, failed_resume};
        let ended = |code| SessionEvent::Ended {
            code,
            log_tail: Vec::new(),
        };
        // Vulkan took the runner down before any frame: the graphics are to blame, so the
        // automatic save is not set aside and no resume failure is shown.
        let graphics_blamed = died(true, false, false, Some(-1073741819));
        assert!(graphics_blamed, "the Windows 0xC0000005 exit code");
        assert!(!failed_resume(
            true,
            false,
            graphics_blamed,
            true,
            &ended(Some(-1073741819))
        ));
        // A real failed resume keeps its behaviour: a frame was shown, or it ran on OpenGL.
        assert!(!died(true, false, true, Some(1)), "a frame was shown");
        assert!(failed_resume(true, false, false, true, &ended(Some(1))));
        assert!(!died(false, false, false, Some(1)), "on OpenGL");
        assert!(failed_resume(
            true,
            false,
            died(false, false, false, Some(1)),
            true,
            &ended(Some(1))
        ));
        assert!(
            !failed_resume(true, false, false, false, &ended(Some(1))),
            "after the grace period"
        );
        assert!(
            !failed_resume(true, true, false, true, &ended(Some(1))),
            "the emulator said why"
        );
        assert!(
            !failed_resume(false, false, false, true, &ended(Some(1))),
            "nothing was resumed"
        );
        assert!(
            !failed_resume(true, false, false, true, &ended(Some(0))),
            "it closed cleanly"
        );
    }

    #[test]
    fn a_resumed_game_that_starts_keeps_its_automatic_save() {
        for message in [
            RunnerMsg::Unpacking { percent: 10 },
            RunnerMsg::Started {
                core_name: "mGBA".into(),
                core_version: "0.11".into(),
                fps: 60.0,
                sample_rate: 48000.0,
            },
        ] {
            let event = SessionEvent::Runner(message);
            assert!(!super::failed_resume(true, false, false, true, &event));
        }
    }

    use super::*;

    #[test]
    fn command_or_control_w_closes_the_game() {
        let mods = |ctrl, alt, shift, meta| crate::mapping::Mods {
            ctrl,
            alt,
            shift,
            meta,
        };
        assert!(closes_window("w", mods(true, false, false, false)));
        assert!(closes_window("W", mods(true, false, true, false)));
        assert!(closes_window("\u{17}", mods(true, false, false, false)));
        assert!(
            !closes_window("w", mods(false, false, false, false)),
            "plain W is a game key"
        );
        assert!(
            !closes_window("w", mods(false, false, false, true)),
            "Control-W on a Mac"
        );
        assert!(!closes_window("w", mods(true, true, false, false)));
        assert!(!closes_window("s", mods(true, false, false, false)));
    }

    #[test]
    fn stepping_through_discs_wraps_around() {
        let discs = Discs {
            count: 3,
            current: 0,
        };
        assert_eq!(discs.stepped(1), 1);
        assert_eq!(discs.stepped(-1), 2);
        assert_eq!(
            Discs {
                current: 2,
                ..discs
            }
            .stepped(1),
            0
        );
    }

    #[test]
    fn only_a_game_with_several_discs_gets_a_disc_row() {
        let one = Discs {
            count: 1,
            current: 0,
        };
        assert_eq!(disc_row(None, 2), None);
        assert_eq!(disc_row(Some(one), 2), None);
        assert_eq!(
            disc_row(Some(Discs { count: 2, ..one }), 2),
            Some(MENU_PORTS_START + 2)
        );
    }

    #[test]
    fn menu_focus_moves_across_the_button_row_and_down_the_list() {
        let items = MENU_PORTS_START + 1;
        assert_eq!(menu_move(-1, input::DOWN, items), Some(MENU_RESUME));
        assert_eq!(
            menu_move(MENU_RESUME, input::RIGHT, items),
            Some(MENU_PAUSE)
        );
        assert_eq!(
            menu_move(MENU_PAUSE, input::RIGHT, items),
            Some(MENU_RESTART)
        );
        assert_eq!(
            menu_move(MENU_RESTART, input::RIGHT, items),
            Some(MENU_RESTART)
        );
        assert_eq!(
            menu_move(MENU_RESTART, input::LEFT, items),
            Some(MENU_PAUSE)
        );
        assert_eq!(
            menu_move(MENU_RESUME, input::LEFT, items),
            Some(MENU_RESUME)
        );
        assert_eq!(menu_move(MENU_RESUME, input::UP, items), Some(MENU_RESUME));
        assert_eq!(
            menu_move(MENU_RESTART, input::DOWN, items),
            Some(MENU_SAVE_STATES)
        );
        assert_eq!(
            menu_move(MENU_SAVE_STATES, input::UP, items),
            Some(MENU_RESUME)
        );
        assert_eq!(
            menu_move(MENU_SAVE_STATES, input::DOWN, items),
            Some(MENU_LOOK)
        );
        assert_eq!(menu_move(MENU_VOLUME, input::UP, items), Some(MENU_LOOK));
        assert_eq!(
            menu_move(MENU_LOOK, input::UP, items),
            Some(MENU_SAVE_STATES)
        );
        assert_eq!(menu_move(items - 1, input::DOWN, items), Some(items - 1));
        assert_eq!(menu_move(MENU_VOLUME, input::LEFT, items), None);
        assert_eq!(
            menu_move(MENU_VOLUME, input::DOWN, items),
            Some(MENU_FAST_FORWARD)
        );
        assert_eq!(
            menu_move(MENU_FAST_FORWARD, input::DOWN, items),
            Some(MENU_FULLSCREEN)
        );
        assert_eq!(menu_move(MENU_FAST_FORWARD, input::LEFT, items), None);
    }

    #[test]
    fn slot_focus_moves_between_save_and_load_and_stops_at_the_edges() {
        let all = |_: u8| true;
        assert_eq!(slot_button_move(1, false, input::RIGHT, all), (1, true));
        assert_eq!(slot_button_move(1, true, input::RIGHT, all), (2, false));
        assert_eq!(slot_button_move(2, true, input::RIGHT, all), (2, true));
        assert_eq!(slot_button_move(2, false, input::LEFT, all), (1, true));
        assert_eq!(slot_button_move(1, false, input::LEFT, all), (1, false));
        assert_eq!(slot_button_move(2, true, input::DOWN, all), (4, true));
        assert_eq!(slot_button_move(4, false, input::DOWN, all), (4, false));
        assert_eq!(slot_button_move(3, true, input::UP, all), (1, true));
        assert_eq!(slot_button_move(1, true, input::UP, all), (1, true));
    }

    #[test]
    fn slot_focus_skips_load_where_nothing_can_be_loaded() {
        let only_two = |slot: u8| slot == 2;
        assert_eq!(
            slot_button_move(1, false, input::RIGHT, only_two),
            (2, false)
        );
        assert_eq!(
            slot_button_move(2, false, input::RIGHT, only_two),
            (2, true)
        );
        assert_eq!(
            slot_button_move(2, false, input::LEFT, only_two),
            (1, false)
        );
        assert_eq!(slot_button_move(2, true, input::DOWN, only_two), (4, false));
        let none = |_: u8| false;
        assert_eq!(slot_button_move(2, false, input::RIGHT, none), (2, false));
    }

    #[test]
    fn volume_steps_in_tens_and_stays_in_range() {
        assert_eq!(stepped_volume(70, 1), 80);
        assert_eq!(stepped_volume(70, -1), 60);
        assert_eq!(stepped_volume(95, 1), 100);
        assert_eq!(stepped_volume(100, 1), 100);
        assert_eq!(stepped_volume(5, -1), 0);
        assert_eq!(stepped_volume(73, 1), 80, "lands on the next step");
        assert_eq!(stepped_volume(73, -1), 70);
    }

    #[test]
    fn resolution_steps_between_native_and_five_times_native() {
        let mut factor = 1;
        for expected in [2, 3, 4, 5, 5] {
            factor = stepped_resolution(factor, 1);
            assert_eq!(factor, expected);
        }
        for expected in [4, 3, 2, 1, 1] {
            factor = stepped_resolution(factor, -1);
            assert_eq!(factor, expected);
        }
        assert_eq!(stepped_resolution(3, 99), 5, "a big step clamps at 5x");
        assert_eq!(stepped_resolution(3, -99), 1, "a big step clamps at 1x");
    }

    #[test]
    fn the_launched_resolution_comes_from_the_saved_options() {
        let options = vec![
            ("citra_use_hw_shader".to_string(), "enabled".to_string()),
            ("citra_resolution_factor".to_string(), "4".to_string()),
        ];
        assert_eq!(launched_resolution(&options), 4);
        assert_eq!(
            launched_resolution(&[]),
            1,
            "no saved option means native 1x"
        );
        assert_eq!(
            launched_resolution(&[("citra_resolution_factor".into(), "wide".into())]),
            1,
            "an unparsable saved value falls back to 1x"
        );
        assert_eq!(
            launched_resolution(&[("citra_resolution_factor".into(), "99".into())]),
            5,
            "clamped to the stepper's range"
        );
    }

    #[test]
    fn a_game_starts_at_its_own_resolution_only_when_the_saved_one_is_valid() {
        assert_eq!(
            effective_resolution(2, None),
            2,
            "no choice: the console's setting"
        );
        assert_eq!(effective_resolution(2, Some(3)), 3);
        assert_eq!(
            effective_resolution(2, Some(2)),
            2,
            "an explicit choice equal to the console's still applies"
        );
        assert_eq!(
            effective_resolution(2, Some(0)),
            2,
            "a historical invalid value falls back to the console's"
        );
        assert_eq!(effective_resolution(2, Some(9)), 2);
        assert_eq!(effective_resolution(5, Some(1)), 1);
    }

    #[test]
    fn the_resolution_rows_follow_the_ports_and_disc_and_the_menu_walks_them_in_order() {
        assert_eq!(resolution_rows(false, 2, None), (None, None));
        assert_eq!(resolution_rows(true, 2, None), (Some(14), Some(15)));
        assert_eq!(
            resolution_rows(
                true,
                2,
                Some(Discs {
                    count: 2,
                    current: 0
                })
            ),
            (Some(15), Some(16)),
            "the stepper comes after the disc row"
        );
        assert_eq!(resolution_rows(true, 0, None), (Some(12), Some(13)));
        // ports 2 + disc + the two resolution rows + quit
        let items = MENU_PORTS_START + 2 + 1 + 2 + 1;
        assert_eq!(menu_move(14, input::DOWN, items), Some(15));
        assert_eq!(menu_move(15, input::DOWN, items), Some(16));
        assert_eq!(menu_move(15, input::UP, items), Some(14));
        assert_eq!(
            menu_move(15, input::LEFT, items),
            None,
            "the console-setting row does not step the factor"
        );
    }

    #[test]
    fn the_key_panel_row_sits_between_the_controllers_and_the_ports() {
        assert_eq!(MENU_KEYS, 11);
        assert_eq!(MENU_PORTS_START, MENU_KEYS + 1);
        let items = MENU_PORTS_START + 1;
        assert_eq!(
            menu_move(MENU_CONTROLLERS, input::DOWN, items),
            Some(MENU_KEYS)
        );
        assert_eq!(
            menu_move(MENU_KEYS, input::DOWN, items),
            Some(MENU_PORTS_START)
        );
        assert_eq!(
            menu_move(MENU_KEYS, input::UP, items),
            Some(MENU_CONTROLLERS)
        );
    }

    #[test]
    fn a_captured_key_never_passes_to_the_game_and_esc_cancels() {
        let esc = char::from(slint::platform::Key::Escape).to_string();
        // Panel closed: keys pass to the menu and the game as before.
        assert_eq!(
            key_handling(false, None, "x", true, false),
            KeyHandling::Pass
        );
        // Waiting for a row: the press is captured, its release swallowed, repeats swallowed.
        let waiting = Some(KeyTarget::Button(input::A));
        assert_eq!(
            key_handling(true, waiting, "k", true, false),
            KeyHandling::Capture
        );
        assert_eq!(
            key_handling(true, waiting, "k", false, false),
            KeyHandling::Swallow
        );
        assert_eq!(
            key_handling(true, waiting, "k", true, true),
            KeyHandling::Swallow
        );
        // Esc cancels the capture on press; its release is only swallowed.
        assert_eq!(
            key_handling(true, waiting, &esc, true, false),
            KeyHandling::Cancel
        );
        assert_eq!(
            key_handling(true, waiting, &esc, false, false),
            KeyHandling::Swallow
        );
        assert_eq!(
            key_handling(true, waiting, &esc, true, true),
            KeyHandling::Swallow
        );
        // Panel open but no row waiting: Esc cancels (closes the panel), others pass to the menu.
        assert_eq!(
            key_handling(true, None, &esc, true, false),
            KeyHandling::Cancel
        );
        assert_eq!(
            key_handling(true, None, "x", true, false),
            KeyHandling::Pass
        );
    }

    #[test]
    fn the_key_panel_lists_the_current_console_buttons_and_the_global_shortcuts() {
        let mut mappings = Mappings::default();
        assert_eq!(
            mappings.set_console_key("3ds", input::A, "k"),
            crate::mapping::Assigned::Set
        );
        // The game reads the console's resolved layer, as the panel does.
        let view = mappings.for_console("3ds");
        let game_rows = game_key_rows(&view, "3ds", Some(KeyTarget::Button(input::A)));
        let a_row = game_rows
            .iter()
            .find(|r| r.name == crate::i18n::translate("A"))
            .expect("the A row");
        assert_eq!(a_row.binding.as_str(), "K");
        assert!(a_row.waiting, "the row being captured shows as waiting");
        assert!(
            game_rows.iter().all(|r| !r.waiting || r.name == a_row.name),
            "only one row waits"
        );
        let hotkeys = hotkey_rows(&view, Some(KeyTarget::Hotkey(Hotkey::FastForward)));
        assert_eq!(hotkeys.len(), crate::mapping::HOTKEYS.len());
        let ff = &hotkeys[crate::mapping::HOTKEYS
            .iter()
            .position(|(h, _, _)| *h == Hotkey::FastForward)
            .unwrap()];
        assert!(ff.waiting);
        assert_eq!(ff.binding.as_str(), "Space", "default fast-forward binding");
    }

    #[test]
    fn a_console_key_edit_survives_the_save_and_reload_roundtrip() {
        // The pause panel's edit path: set on the global mappings, save, reload, and the
        // console's resolved layer still reads the new key.
        let mut mappings = Mappings::default();
        assert_eq!(
            mappings.set_console_key("3ds", input::B, "j"),
            crate::mapping::Assigned::Set
        );
        let saved = mappings.to_json();
        let reloaded = Mappings::from_json(Some(&saved));
        assert_eq!(reloaded.for_console("3ds").key_for(input::B), "j");
        // The all-consoles layer is untouched by a console's own edit.
        assert_eq!(
            reloaded.key_for(input::B),
            Mappings::default().key_for(input::B)
        );
    }

    #[test]
    fn a_window_closing_combination_is_refused_during_a_capture_not_captured() {
        let mods = |ctrl| crate::mapping::Mods {
            ctrl,
            ..Default::default()
        };
        // The panel decides before closes_window runs: the press is a capture...
        assert_eq!(
            key_handling(true, Some(KeyTarget::Button(input::A)), "w", true, false),
            KeyHandling::Capture
        );
        // ...and that capture is refused, so the game is not quit and nothing is saved.
        assert!(capture_refuses("w", mods(true)));
        assert!(capture_refuses("\u{17}", mods(true)));
        assert!(!capture_refuses("w", mods(false)), "plain W is a game key");
        // A release of such a combination is only swallowed, never a close.
        assert_eq!(
            key_handling(true, Some(KeyTarget::Button(input::A)), "w", false, false),
            KeyHandling::Swallow
        );
    }

    #[test]
    fn a_console_button_cannot_take_a_shortcut_key_and_esc_stays_reserved() {
        let mut mappings = Mappings::default();
        // F5 is the save-state shortcut: a console button is refused it. The key arrives
        // as the character the window reports, exactly as in a real capture.
        let f5 = char::from(slint::platform::Key::F5).to_string();
        assert!(matches!(
            mappings.set_console_key("3ds", input::A, &f5),
            crate::mapping::Assigned::Taken(_)
        ));
        // Esc stays reserved for the menu.
        assert_eq!(
            mappings.set_console_key("3ds", input::A, "\u{1b}"),
            crate::mapping::Assigned::Reserved
        );
        assert_eq!(
            mappings.set_hotkey(Hotkey::Pause, "\u{1b}"),
            crate::mapping::Assigned::Reserved
        );
    }
}
