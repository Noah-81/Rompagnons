use crate::frontend::Frontend;
use romp_libretro as lr;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tracing::{info, warn};

const SRAM_CHECK: Duration = Duration::from_secs(2);

pub fn slot_file_name(slot: u8) -> String {
    if (1..=5).contains(&slot) {
        format!("slot-{slot}.state")
    } else {
        "auto.state".to_string()
    }
}

/// DOSBox Pure names its save after the file it is given, which for a game unpacked from a 7z
/// or a CD-only zip is the file inside, while Rompagnons brings the save down under the archive's name.
pub fn hand_dos_save_over(save_dir: &Path, rom: &Path, effective: &Path) {
    let save = |path: &Path| {
        path.file_stem()
            .map(|stem| save_dir.join(format!("{}.pure.zip", stem.to_string_lossy())))
    };
    let (Some(from), Some(to)) = (save(rom), save(effective)) else {
        return;
    };
    if from == to || !from.exists() || to.exists() {
        return;
    }
    match std::fs::rename(&from, &to) {
        Ok(()) => info!(from = %from.display(), to = %to.display(), "DOS save moved"),
        Err(e) => warn!("move DOS save: {e}"),
    }
}

pub fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, data)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

pub struct StateManager {
    save_dir: PathBuf,
    states_dir: PathBuf,
    last_saved_sram: Option<Vec<u8>>,
    sram_file: Vec<u8>,
    last_check: Instant,
}

impl StateManager {
    pub fn new(save_dir: &Path, states_dir: &Path) -> Self {
        Self {
            save_dir: save_dir.to_path_buf(),
            states_dir: states_dir.to_path_buf(),
            last_saved_sram: None,
            sram_file: Vec::new(),
            last_check: Instant::now(),
        }
    }

    fn sram_path(&self) -> PathBuf {
        self.save_dir.join("game.srm")
    }

    pub fn load_initial_sram(&mut self, core: &mut lr::Core, frontend: &mut Frontend) {
        let Some(region) = (unsafe { core.memory_region(lr::RETRO_MEMORY_SAVE_RAM, frontend) })
        else {
            return;
        };
        match std::fs::read(self.sram_path()) {
            Ok(bytes) => {
                fill_sram(region, &bytes);
                info!(file = bytes.len(), core = region.len(), "SRAM loaded");
                self.sram_file = bytes;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => warn!("read SRAM: {e}"),
        }
        self.last_saved_sram = Some(region.to_vec());
    }

    pub fn tick_sram(&mut self, core: &mut lr::Core, frontend: &mut Frontend) -> bool {
        if self.last_check.elapsed() < SRAM_CHECK {
            return false;
        }
        self.last_check = Instant::now();
        self.flush_sram(core, frontend)
    }

    pub fn flush_sram(&mut self, core: &mut lr::Core, frontend: &mut Frontend) -> bool {
        let Some(snapshot) = (unsafe { core.memory_region(lr::RETRO_MEMORY_SAVE_RAM, frontend) })
            .map(|r| r.to_vec())
        else {
            return false;
        };
        let last = self.last_saved_sram.as_deref();
        let Some(file) = sram_to_write(&snapshot, last, &self.sram_file) else {
            return false;
        };
        match write_atomic(&self.sram_path(), &file) {
            Ok(()) => {
                self.last_saved_sram = Some(snapshot);
                self.sram_file = file;
                true
            }
            Err(e) => {
                warn!("write SRAM: {e}");
                false
            }
        }
    }

    pub fn save_state(&self, slot: u8, core: &mut lr::Core, frontend: &mut Frontend) -> bool {
        let data = match core.serialize(frontend) {
            Ok(d) => d,
            Err(e) => {
                warn!("serialize: {e}");
                return false;
            }
        };
        match write_atomic(&self.states_dir.join(slot_file_name(slot)), trimmed(&data)) {
            Ok(()) => true,
            Err(e) => {
                warn!("write state: {e}");
                false
            }
        }
    }

    pub fn load_state(&self, slot: u8, core: &mut lr::Core, frontend: &mut Frontend) -> bool {
        match self.try_load_state(slot, core, frontend) {
            Ok(()) => true,
            Err(e) => {
                warn!("{e}");
                false
            }
        }
    }

    pub fn try_load_state(
        &self,
        slot: u8,
        core: &mut lr::Core,
        frontend: &mut Frontend,
    ) -> Result<(), String> {
        let data = std::fs::read(self.states_dir.join(slot_file_name(slot)))
            .map_err(|e| format!("read state: {e}"))?;
        let data = padded(data, core.serialize_size(frontend));
        core.unserialize(&data, frontend)
            .map_err(|e| format!("unserialize: {e}"))
    }

    pub fn save_on_shutdown(
        &mut self,
        core: &mut lr::Core,
        frontend: &mut Frontend,
        auto_state: bool,
    ) {
        self.flush_sram(core, frontend);
        if auto_state {
            self.save_state(0, core, frontend);
        }
    }
}

// A save of another size is still this game's save: mGBA reports 128 KiB until it has seen
// which chip a GBA game uses, and other emulators add the cartridge's clock at the end.
fn fill_sram(region: &mut [u8], file: &[u8]) {
    let len = region.len().min(file.len());
    region[..len].copy_from_slice(&file[..len]);
}

// None while the game has saved nothing: a core settling on a smaller size is no change, and
// writing then would cut the file short. What the core has no room for stays in the file.
fn sram_to_write(now: &[u8], last: Option<&[u8]>, file: &[u8]) -> Option<Vec<u8>> {
    if last.is_some_and(|last| last.starts_with(now)) {
        return None;
    }
    let mut data = now.to_vec();
    data.extend_from_slice(file.get(now.len()..).unwrap_or_default());
    Some(data)
}

// Some cores report a fixed maximum size and leave the rest zeroed; the zeros are
// not stored, and come back as padding when the state is loaded.
fn trimmed(data: &[u8]) -> &[u8] {
    let end = data.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    &data[..end.max(1).min(data.len())]
}

fn padded(mut data: Vec<u8>, size: usize) -> Vec<u8> {
    if data.len() < size {
        data.resize(size, 0);
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailing_zeros_are_not_stored_and_come_back_on_load() {
        let state = [7, 0, 3, 0, 0, 0, 0, 0];
        let stored = trimmed(&state);
        assert_eq!(stored, [7, 0, 3]);
        assert_eq!(padded(stored.to_vec(), state.len()), state);
        assert_eq!(padded(state.to_vec(), 4), state);
        assert_eq!(trimmed(&[0, 0]), [0]);
    }

    #[test]
    fn a_save_of_another_size_is_loaded_as_far_as_it_fits() {
        let mut larger = [0xFF; 6];
        fill_sram(&mut larger, &[1, 2, 3]);
        assert_eq!(larger, [1, 2, 3, 0xFF, 0xFF, 0xFF]);
        let mut smaller = [0xFF; 2];
        fill_sram(&mut smaller, &[1, 2, 3]);
        assert_eq!(smaller, [1, 2]);
    }

    #[test]
    fn a_core_settling_on_a_smaller_size_does_not_rewrite_the_save() {
        let last = [1, 2, 3, 0xFF, 0xFF, 0xFF];
        assert_eq!(sram_to_write(&last[..2], Some(&last), &[1, 2, 3]), None);
        assert_eq!(sram_to_write(&last[..4], Some(&last), &[1, 2, 3]), None);
        let blank = [0xFF; 6];
        assert_eq!(sram_to_write(&blank[..2], Some(&blank), &[]), None);
    }

    #[test]
    fn a_changed_save_keeps_what_the_core_has_no_room_for() {
        let last = [1, 2, 3, 4];
        let clock = [1, 2, 3, 4, 77, 78];
        assert_eq!(
            sram_to_write(&[1, 9, 3, 4], Some(&last), &clock).unwrap(),
            [1, 9, 3, 4, 77, 78]
        );
        assert_eq!(sram_to_write(&[1, 9], Some(&last), &[]).unwrap(), [1, 9]);
        assert_eq!(
            sram_to_write(&[1, 9, 5, 6], Some(&[1, 9]), &[1, 9]).unwrap(),
            [1, 9, 5, 6]
        );
        assert_eq!(sram_to_write(&[1], None, &[]).unwrap(), [1]);
    }

    #[test]
    fn a_dos_save_follows_the_file_unpacked_from_its_archive() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Stonekeep.pure.zip"), b"from romm").unwrap();
        hand_dos_save_over(
            dir.path(),
            Path::new("/roms/Stonekeep.zip"),
            Path::new("/tmp/1/STONEKEEP (CD).cue"),
        );
        assert_eq!(
            std::fs::read(dir.path().join("STONEKEEP (CD).pure.zip")).unwrap(),
            b"from romm"
        );
        assert!(!dir.path().join("Stonekeep.pure.zip").exists());
    }

    #[test]
    fn a_dos_save_already_under_the_unpacked_name_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Stonekeep.pure.zip"), b"old").unwrap();
        std::fs::write(dir.path().join("SK.pure.zip"), b"played").unwrap();
        hand_dos_save_over(
            dir.path(),
            Path::new("/r/Stonekeep.7z"),
            Path::new("/t/SK.zip"),
        );
        assert_eq!(
            std::fs::read(dir.path().join("SK.pure.zip")).unwrap(),
            b"played"
        );
        assert!(dir.path().join("Stonekeep.pure.zip").exists());
    }

    #[test]
    fn a_dos_game_started_from_its_own_file_needs_no_move() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Doom.pure.zip"), b"save").unwrap();
        hand_dos_save_over(
            dir.path(),
            Path::new("/r/Doom.zip"),
            Path::new("/r/Doom.zip"),
        );
        assert_eq!(
            std::fs::read(dir.path().join("Doom.pure.zip")).unwrap(),
            b"save"
        );
    }

    #[test]
    fn slot_names() {
        assert_eq!(slot_file_name(0), "auto.state");
        assert_eq!(slot_file_name(1), "slot-1.state");
        assert_eq!(slot_file_name(5), "slot-5.state");
        assert_eq!(slot_file_name(9), "auto.state");
    }

    #[test]
    fn write_atomic_replaces_and_leaves_no_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("game.srm");
        write_atomic(&path, b"one").unwrap();
        write_atomic(&path, b"two").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"two");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
