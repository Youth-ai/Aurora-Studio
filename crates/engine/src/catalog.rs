//! Images, their metadata, and how a catalog organizes them.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Stable identity of one variant in the catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ImageId(pub u64);

/// Explicit catalog and filesystem operations, matching Levin's
/// `lumen_engine::LibraryAction`.
///
/// `Forget` never deletes originals. `Copy` and `Delete` are additive Windows
/// extensions: the live Levin frontend has no call site for them yet, and its
/// own "Move to Trash" uses `set_trashed` (soft delete) instead.
#[derive(Clone, Debug)]
pub enum LibraryAction {
    Synchronize {
        folder: PathBuf,
        recursive: bool,
    },
    Move {
        images: Vec<ImageId>,
        destination: PathBuf,
    },
    MoveFolder {
        from: PathBuf,
        to: PathBuf,
    },
    Rename {
        image: ImageId,
        name: String,
    },
    RenameMany {
        names: Vec<(ImageId, String)>,
    },
    Locate {
        from: PathBuf,
        to: PathBuf,
    },
    LocateImage {
        image: ImageId,
        to: PathBuf,
    },
    Forget {
        images: Vec<ImageId>,
    },
    CreateFolder {
        path: PathBuf,
    },
    /// Copy originals and their XMP sidecars into `destination`. No-clobber:
    /// the whole batch is rejected if any destination already exists.
    Copy {
        images: Vec<ImageId>,
        destination: PathBuf,
    },
    /// Delete originals and their XMP sidecars. `permanent = false` sends them
    /// to the Windows Recycle Bin; `true` deletes them permanently. The flag is
    /// explicit so no caller can delete by accident.
    Delete {
        images: Vec<ImageId>,
        permanent: bool,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorTag {
    #[default]
    None,
    Red,
    Orange,
    Yellow,
    Green,
    Blue,
    Pink,
    Purple,
}

impl ColorTag {
    pub const ALL: [Self; 8] = [
        Self::None,
        Self::Red,
        Self::Orange,
        Self::Yellow,
        Self::Green,
        Self::Blue,
        Self::Pink,
        Self::Purple,
    ];

    /// sRGB hex the interface paints for this tag.
    pub fn rgb(self) -> u32 {
        match self {
            Self::None => 0x000000,
            Self::Red => 0xE5484D,
            Self::Orange => 0xF2994A,
            Self::Yellow => 0xF2C94C,
            Self::Green => 0x46A758,
            Self::Blue => 0x3E8EF7,
            Self::Pink => 0xE93D82,
            Self::Purple => 0x8E4EC6,
        }
    }

    /// The `xmp:Label` name the tag is written as; empty for no tag.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Red => "Red",
            Self::Orange => "Orange",
            Self::Yellow => "Yellow",
            Self::Green => "Green",
            Self::Blue => "Blue",
            Self::Pink => "Pink",
            Self::Purple => "Purple",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FileKind {
    #[default]
    Raw,
    Jpeg,
    Tiff,
    Png,
    Heif,
    Dng,
}

/// Capture metadata read from the file; everything is optional because many files carry little.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Exif {
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub focal_length_mm: Option<f32>,
    pub aperture: Option<f32>,
    /// Seconds.
    pub shutter: Option<f32>,
    pub iso: Option<u32>,
    pub exposure_bias: Option<f32>,
    pub flash: Option<bool>,
    /// RFC 3339.
    pub captured_at: Option<String>,
    pub gps: Option<(f64, f64)>,
}

/// Editable descriptive metadata (IPTC core).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Iptc {
    pub title: String,
    pub description: String,
    pub creator: String,
    pub copyright: String,
    pub headline: String,
    pub city: String,
    pub country: String,
    pub job_id: String,
    /// IPTC keywords (2:25); shown in the metadata panel's keyword list.
    pub keywords: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageInfo {
    pub id: ImageId,
    pub path: PathBuf,
    pub file_name: String,
    pub kind: FileKind,
    pub width: u32,
    pub height: u32,
    pub file_size: u64,
    pub exif: Exif,
    pub iptc: Iptc,
    pub keywords: Vec<String>,
    /// 0 ..= 5; -1 means rejected.
    pub rating: i8,
    pub color_tag: ColorTag,
    /// Variant number within its file; 1 is the original.
    pub variant: u32,
    pub has_adjustments: bool,
    /// Soft delete: the file stays on disk, the trash collection lists it.
    pub trashed: bool,
    /// HEIF auxiliary images; `None` for every other format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heif: Option<HeifInfo>,
}

impl ImageInfo {
    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }
}

/// What a HEIF file carries besides the primary image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeifInfo {
    pub thumbnails: u32,
    pub depth_images: u32,
}

impl HeifInfo {
    /// The library thumbnail path uses the embedded image when there are no
    /// adjustments, so `thumbnails > 0` means "embedded is preferred".
    pub fn uses_embedded_thumbnail(&self) -> bool {
        self.thumbnails > 0
    }

    /// Compact browser label: thumbnails/depth counts.
    pub fn aux_label(&self) -> String {
        format!("{}t/{}d", self.thumbnails, self.depth_images)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollectionKind {
    AllImages,
    RecentImports,
    RecentCaptures,
    Trash,
    Folder,
    Album,
    SmartAlbum,
    Project,
    Group,
}

/// A node in the library's collection tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Collection {
    pub id: u64,
    pub name: String,
    pub kind: CollectionKind,
    pub count: usize,
    pub children: Vec<Collection>,
}

/// Condition a smart album matches. The interface evaluates these; the engine
/// only stores them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SmartRule {
    RatingAtLeast(i8),
    ColorTag(ColorTag),
    KeywordContains(String),
    NameContains(String),
    CameraContains(String),
    LensContains(String),
    IsoAtLeast(u32),
    Edited(bool),
    Kind(FileKind),
}

/// An album, project or group the user made in the interface.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UserCollection {
    pub id: u64,
    pub parent: Option<u64>,
    pub name: String,
    pub kind: CollectionKind,
    pub images: Vec<ImageId>,
    pub rules: Vec<SmartRule>,
    pub match_all: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_rule_round_trips_json() {
        let rules = vec![
            SmartRule::RatingAtLeast(4),
            SmartRule::ColorTag(ColorTag::Red),
            SmartRule::KeywordContains("bride".into()),
            SmartRule::NameContains("DSC".into()),
            SmartRule::CameraContains("Nikon".into()),
            SmartRule::LensContains("85mm".into()),
            SmartRule::IsoAtLeast(800),
            SmartRule::Edited(true),
            SmartRule::Kind(FileKind::Raw),
        ];
        let json = serde_json::to_string(&rules).unwrap();
        let back: Vec<SmartRule> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, rules);
    }

    #[test]
    fn user_collection_round_trips_json() {
        let album = UserCollection {
            id: 1 << 40 | 7,
            parent: Some(10),
            name: "Picks".into(),
            kind: CollectionKind::SmartAlbum,
            images: vec![ImageId(3), ImageId(9)],
            rules: vec![SmartRule::RatingAtLeast(5), SmartRule::Edited(false)],
            match_all: false,
        };
        let json = serde_json::to_string(&album).unwrap();
        let back: UserCollection = serde_json::from_str(&json).unwrap();
        assert_eq!(back, album);
    }

    #[test]
    fn heif_info_labels_auxiliary_counts() {
        let none = HeifInfo::default();
        assert_eq!(none.aux_label(), "0t/0d");
        assert!(!none.uses_embedded_thumbnail());
        let some = HeifInfo { thumbnails: 1, depth_images: 2 };
        assert_eq!(some.aux_label(), "1t/2d");
        assert!(some.uses_embedded_thumbnail());
        let json = serde_json::to_string(&some).unwrap();
        assert_eq!(serde_json::from_str::<HeifInfo>(&json).unwrap(), some);
    }

    #[test]
    fn import_hash_and_hierarchical_keywords_work() {
        let h = import_hash(1_700_000_000, "DSC_0001.NEF", 24_500_123);
        assert_eq!(h, "1700000000:dsc_0001.nef:24500123");

        let nodes = vec![
            KeywordNode {
                path: vec!["Portrait".into(), "Studio".into()],
                synonyms: vec!["Indoor".into()],
                include_on_export: true,
                include_parents: true,
                include_synonyms: true,
            },
            KeywordNode {
                path: vec!["Internal".into()],
                synonyms: vec![],
                include_on_export: false,
                include_parents: false,
                include_synonyms: false,
            },
        ];
        let flat = expand_hierarchical_keywords(&nodes, KeywordExportMode::Flatten);
        assert_eq!(flat, vec!["Portrait", "Studio", "Indoor"]);
        let hier = expand_hierarchical_keywords(&nodes, KeywordExportMode::LightroomHierarchical);
        assert_eq!(hier, vec!["Portrait|Studio", "Indoor"]);
    }
}

/// Computes Lightroom's composite `importHash` (`<fileTime>:<fileName>:<fileSize>`).
pub fn import_hash(mtime_secs: i64, file_name: &str, size_bytes: u64) -> String {
    format!("{mtime_secs}:{}:{size_bytes}", file_name.trim().to_ascii_lowercase())
}

/// LR-style four-set folder synchronization diff.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynchronizeDiff {
    pub new_on_disk: Vec<PathBuf>,
    pub missing: Vec<ImageId>,
    pub sidecars_changed: Vec<ImageId>,
    pub need_metadata_sync: Vec<ImageId>,
}

/// LR-style keyword export modes (`flat` / `flatten` / `legacyHierarchical` / `lightroomHierarchical`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeywordExportMode {
    Flat,
    #[default]
    Flatten,
    LegacyHierarchical,
    LightroomHierarchical,
}

/// Hierarchical keyword entry with export-control flags and synonyms.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeywordNode {
    pub path: Vec<String>,
    pub synonyms: Vec<String>,
    pub include_on_export: bool,
    pub include_parents: bool,
    pub include_synonyms: bool,
}

/// Expands hierarchical keyword nodes into exported keyword strings according to `mode`.
pub fn expand_hierarchical_keywords(nodes: &[KeywordNode], mode: KeywordExportMode) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |val: String| {
        if !val.is_empty() && !out.contains(&val) {
            out.push(val);
        }
    };
    for node in nodes {
        if !node.include_on_export || node.path.is_empty() {
            continue;
        }
        match mode {
            KeywordExportMode::Flat => {
                if let Some(leaf) = node.path.last() {
                    push_unique(leaf.clone());
                }
            }
            KeywordExportMode::Flatten => {
                if node.include_parents {
                    for seg in &node.path {
                        push_unique(seg.clone());
                    }
                } else if let Some(leaf) = node.path.last() {
                    push_unique(leaf.clone());
                }
            }
            KeywordExportMode::LegacyHierarchical | KeywordExportMode::LightroomHierarchical => {
                push_unique(node.path.join("|"));
            }
        }
        if node.include_synonyms {
            for syn in &node.synonyms {
                push_unique(syn.clone());
            }
        }
    }
    out
}
