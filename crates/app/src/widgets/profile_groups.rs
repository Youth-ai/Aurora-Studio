//! Splits flat profile names such as `CanonEOS1DX-ProStandard` into
//! brand / model / look so long dropdowns can be shown as nested menus.

use std::cmp::Ordering;

/// Known brand prefixes as (prefix in the name, brand shown).
const BRANDS: &[(&str, &str)] = &[
    ("Canon", "Canon"),
    ("Nikon", "Nikon"),
    ("Sony", "Sony"),
    ("Fujifilm", "Fujifilm"),
    ("Fuji", "Fujifilm"),
    ("FUJIFILM", "Fujifilm"),
    ("Panasonic", "Panasonic"),
    ("Olympus", "Olympus"),
    ("OM System", "OM System"),
    ("OMSystem", "OM System"),
    ("Omds", "OM System"),
    ("Leica", "Leica"),
    ("Hasselblad", "Hasselblad"),
    ("Phase One", "Phase One"),
    ("PhaseOne", "Phase One"),
    ("Pentax", "Pentax"),
    ("Ricoh", "Ricoh"),
    ("Sigma", "Sigma"),
    ("Apple", "Apple"),
    ("Google", "Google"),
    ("Samsung", "Samsung"),
    ("DJI", "DJI"),
    ("Mamiya", "Mamiya"),
    ("Leaf", "Leaf"),
    ("Kodak", "Kodak"),
    ("Minolta", "Minolta"),
    ("Konica", "Konica"),
    ("Epson", "Epson"),
    ("Xiaomi", "Xiaomi"),
    ("Huawei", "Huawei"),
    ("GoPro", "GoPro"),
    ("Casio", "Casio"),
    ("Contax", "Contax"),
    ("Zeiss", "Zeiss"),
    ("DxO", "DxO"),
    // Capture One's per-format profiles: FileSystemJpeg, FileSystemPng, …
    ("FileSystem", "File Formats"),
];

/// Splits `name` into (brand, model, look). `None` means the name goes to the
/// "Other" bucket (no brand, no `-`, or an empty model).
pub fn split_name(name: &str) -> Option<(String, String, String)> {
    let (brand, rest) = match_brand(name)?;
    let rest = rest.trim_start();
    let (model, look) = rest.split_once('-')?;
    let (model, look) = (model.trim(), look.trim());
    if model.is_empty() {
        return None;
    }
    Some((brand, model.to_string(), look.to_string()))
}

fn match_brand(name: &str) -> Option<(String, &str)> {
    let known = BRANDS.iter().filter(|(p, _)| name.starts_with(p)).max_by_key(|(p, _)| p.len());
    if let Some((prefix, brand)) = known {
        return Some((brand.to_string(), &name[prefix.len()..]));
    }
    // Unknown brand: a capital followed by lowercase letters, at least 3 chars,
    // then an uppercase letter or digit.
    let mut chars = name.char_indices();
    let (_, first) = chars.next()?;
    if !first.is_ascii_uppercase() {
        return None;
    }
    let mut end = first.len_utf8();
    let mut run = 1;
    for (i, c) in chars {
        if c.is_ascii_lowercase() {
            run += 1;
            end = i + c.len_utf8();
        } else {
            return (run >= 3 && (c.is_ascii_uppercase() || c.is_ascii_digit())).then(|| (name[..end].to_string(), &name[end..]));
        }
    }
    None
}

/// Compares with digit runs as numbers, so `EOS5D` sorts before `EOS10D`.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    fn chunks(s: &str) -> Vec<(bool, String)> {
        let mut out: Vec<(bool, String)> = Vec::new();
        for c in s.chars() {
            let digit = c.is_ascii_digit();
            match out.last_mut() {
                Some((d, run)) if *d == digit => run.push(c),
                _ => out.push((digit, c.to_string())),
            }
        }
        out
    }
    let (ca, cb) = (chunks(a), chunks(b));
    for ((da, x), (db, y)) in ca.iter().zip(&cb) {
        let ord = if *da && *db {
            let (x, y) = (x.trim_start_matches('0'), y.trim_start_matches('0'));
            x.len().cmp(&y.len()).then_with(|| x.cmp(y))
        } else {
            x.to_lowercase().cmp(&y.to_lowercase())
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    ca.len().cmp(&cb.len()).then_with(|| a.cmp(b))
}

/// One leaf: index into the input list and the text shown for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub index: usize,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub name: String,
    pub looks: Vec<Entry>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Brand {
    pub name: String,
    pub models: Vec<Model>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Groups {
    pub brands: Vec<Brand>,
    /// Names with no brand or no look, labelled with their full name.
    pub other: Vec<Entry>,
}

impl Groups {
    /// The brand and model that contain input index `index`, if any.
    pub fn model_of(&self, index: usize) -> Option<(&Brand, &Model)> {
        self.brands.iter().find_map(|b| b.models.iter().find(|m| m.looks.iter().any(|e| e.index == index)).map(|m| (b, m)))
    }

    /// The model whose names start with `prefix-`, such as `NikonZ6III`.
    pub fn model_for_prefix(&self, prefix: &str) -> Option<(&Brand, &Model)> {
        let (brand, model, _) = split_name(&format!("{prefix}-x"))?;
        let b = self.brands.iter().find(|b| b.name == brand)?;
        b.models.iter().find(|m| m.name == model).map(|m| (b, m))
    }
}

/// Brands sorted alphabetically, models in natural order, looks in input order.
pub fn group_names<S: AsRef<str>>(names: &[S]) -> Groups {
    let mut groups = Groups::default();
    for (index, name) in names.iter().enumerate() {
        let name = name.as_ref();
        let Some((brand, model, look)) = split_name(name) else {
            groups.other.push(Entry { index, label: name.to_string() });
            continue;
        };
        let label = if look.is_empty() { model.clone() } else { look };
        let entry = Entry { index, label };
        let bi = match groups.brands.iter().position(|b| b.name == brand) {
            Some(i) => i,
            None => {
                groups.brands.push(Brand { name: brand, models: Vec::new() });
                groups.brands.len() - 1
            }
        };
        let models = &mut groups.brands[bi].models;
        match models.iter_mut().find(|m| m.name == model) {
            Some(m) => m.looks.push(entry),
            None => models.push(Model { name: model, looks: vec![entry] }),
        }
    }
    groups.brands.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    for b in &mut groups.brands {
        b.models.sort_by(|a, b| natural_cmp(&a.name, &b.name));
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(name: &str) -> Option<(String, String, String)> {
        split_name(name)
    }

    fn parts(b: &str, m: &str, l: &str) -> Option<(String, String, String)> {
        Some((b.into(), m.into(), l.into()))
    }

    #[test]
    fn parses_known_brands() {
        assert_eq!(s("CanonEOS1DX-ProStandard"), parts("Canon", "EOS1DX", "ProStandard"));
        assert_eq!(s("CanonEOS10D-Sunset"), parts("Canon", "EOS10D", "Sunset"));
        assert_eq!(s("NikonZ6III-ProStandard"), parts("Nikon", "Z6III", "ProStandard"));
        assert_eq!(s("AppleiPhonePro-Auto"), parts("Apple", "iPhonePro", "Auto"));
        assert_eq!(s("CanonEOS1000D-Film Extra Shadow"), parts("Canon", "EOS1000D", "Film Extra Shadow"));
        assert_eq!(s("FUJIFILMX-T5-Velvia"), parts("Fujifilm", "X", "T5-Velvia"));
        assert_eq!(s("OMSystemOM-1-Natural"), parts("OM System", "OM", "1-Natural"));
    }

    #[test]
    fn longest_prefix_wins() {
        assert_eq!(s("Phase OneIQ4-Neutral"), parts("Phase One", "IQ4", "Neutral"));
    }

    #[test]
    fn unknown_brand_fallback() {
        assert_eq!(s("Foobar5-Flat"), parts("Foobar", "5", "Flat"));
        assert_eq!(s("FoobarX1-Flat"), parts("Foobar", "X1", "Flat"));
        // Too short, or not followed by an uppercase letter / digit.
        assert_eq!(s("Ab1-Flat"), None);
        assert_eq!(s("Foobar-Flat"), None);
    }

    #[test]
    fn other_bucket() {
        assert_eq!(s("sRGB IEC61966-2.1"), None);
        assert_eq!(s("CanonEOS5D"), None);
        let g = group_names(&["sRGB IEC61966-2.1", "Adobe RGB", "CanonEOS5D-Neutral"]);
        assert_eq!(g.other.iter().map(|e| e.label.as_str()).collect::<Vec<_>>(), ["sRGB IEC61966-2.1", "Adobe RGB"]);
        assert_eq!(g.brands.len(), 1);
    }

    #[test]
    fn natural_order() {
        assert_eq!(natural_cmp("EOS5D", "EOS10D"), Ordering::Less);
        assert_eq!(natural_cmp("EOS10D", "EOS5D"), Ordering::Greater);
        assert_eq!(natural_cmp("EOS5D", "EOS5D"), Ordering::Equal);
    }

    #[test]
    fn groups_are_ordered() {
        let names = [
            "NikonZ6III-B",
            "CanonEOS10D-Sunset",
            "CanonEOS5D-Neutral",
            "CanonEOS10D-Alpha",
            "AppleiPhonePro-Auto",
        ];
        let g = group_names(&names);
        let brands: Vec<_> = g.brands.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(brands, ["Apple", "Canon", "Nikon"]);
        let canon = &g.brands[1];
        let models: Vec<_> = canon.models.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(models, ["EOS5D", "EOS10D"]);
        // Looks keep input order.
        let looks: Vec<_> = canon.models[1].looks.iter().map(|e| (e.index, e.label.as_str())).collect();
        assert_eq!(looks, [(1, "Sunset"), (3, "Alpha")]);
        assert_eq!(g.model_of(3).map(|(b, m)| (b.name.as_str(), m.name.as_str())), Some(("Canon", "EOS10D")));
        assert!(g.model_of(99).is_none());
    }

    #[test]
    fn capture_one_short_brand_names_are_recognised() {
        assert_eq!(split_name("FujiX100s-Generic"), Some(("Fujifilm".into(), "X100s".into(), "Generic".into())));
        assert_eq!(split_name("OmdsOM3-Generic"), Some(("OM System".into(), "OM3".into(), "Generic".into())));
        assert_eq!(split_name("FileSystemJpeg-neutral"), Some(("File Formats".into(), "Jpeg".into(), "neutral".into())));
        assert_eq!(split_name("NikonZ5II-Nikon - Neutral"), Some(("Nikon".into(), "Z5II".into(), "Nikon - Neutral".into())));
    }


    #[test]
    fn a_camera_prefix_finds_its_model() {
        let g = group_names(&["NikonZ6III-Generic", "NikonZ6III-ProStandard", "NikonZ8-Generic", "sRGB Color Space Profile"]);
        let (brand, model) = g.model_for_prefix("NikonZ6III").unwrap();
        assert_eq!((brand.name.as_str(), model.name.as_str(), model.looks.len()), ("Nikon", "Z6III", 2));
        assert!(g.model_for_prefix("NikonZ9").is_none());
    }

}
