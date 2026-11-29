//! What a node does, in a few words and symbols: where its mask comes from and
//! which tools it grades. The layer list and the node editor both show it, so
//! a node reads the same in either.

use aurora_engine::{AiMaskKind, Layer, LayerKind, LocalAdjustments, Mask, MaskOp, MaskShape};
use gpui_kit::assets::IconName;

use crate::i18n::t;

pub fn ai_name(k: AiMaskKind) -> &'static str {
    match k {
        AiMaskKind::Subject => t("Subject", "主体"),
        AiMaskKind::Background => t("Background", "背景"),
        AiMaskKind::Sky => t("Sky", "天空"),
        AiMaskKind::Person => t("Person", "人物"),
        AiMaskKind::Skin => t("Skin", "皮肤"),
        AiMaskKind::Hair => t("Hair", "头发"),
        AiMaskKind::Clothing => t("Clothing", "服装"),
        AiMaskKind::Eyes => t("Eyes", "眼睛"),
        AiMaskKind::Lips => t("Lips", "嘴唇"),
    }
}

/// A picture for each AI mask, so a node shows what it selects at a glance.
pub fn ai_icon(k: AiMaskKind) -> IconName {
    match k {
        AiMaskKind::Subject => IconName::Focus,
        AiMaskKind::Background => IconName::Mountain,
        AiMaskKind::Sky => IconName::CloudSun,
        AiMaskKind::Person => IconName::PersonStanding,
        AiMaskKind::Skin => IconName::Hand,
        AiMaskKind::Hair => IconName::Wind,
        AiMaskKind::Clothing => IconName::Shirt,
        AiMaskKind::Eyes => IconName::Eye,
        AiMaskKind::Lips => IconName::Heart,
    }
}

/// One part of a mask: its symbol, its name, and whether it removes area.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskMark {
    pub icon: IconName,
    pub label: String,
    pub subtract: bool,
}

fn mark(icon: IconName, label: impl Into<String>, op: MaskOp) -> MaskMark {
    MaskMark { icon, label: label.into(), subtract: op != MaskOp::Add }
}

/// Where a mask's area comes from, in drawing order, one mark per kind of
/// shape (ten brush strokes are one "Brush"); range limits come last.
pub fn mask_marks(mask: &Mask) -> Vec<MaskMark> {
    let mut out: Vec<MaskMark> = Vec::new();
    if crate::state::is_full(mask) {
        out.push(mark(IconName::Square, t("Whole frame", "全画面"), MaskOp::Add));
    } else {
        for shape in &mask.shapes {
            let m = match shape {
                MaskShape::Brush(b) if b.op == MaskOp::Add => mark(IconName::Brush, t("Brush", "画笔"), b.op),
                MaskShape::Brush(b) => mark(IconName::Eraser, t("Erase", "擦除"), b.op),
                MaskShape::Linear(g) => mark(IconName::Blend, t("Linear", "线性渐变"), g.op),
                MaskShape::Radial(g) => mark(IconName::CircleDot, t("Radial", "径向渐变"), g.op),
                MaskShape::Ai(a) => mark(ai_icon(a.kind), ai_name(a.kind), a.op),
                MaskShape::Raster(r) => mark(IconName::Grid3x3, t("Raster", "栅格"), r.op),
                MaskShape::Copy { op, .. } => mark(IconName::Copy, t("Copied", "复制"), *op),
            };
            if !out.contains(&m) {
                out.push(m);
            }
        }
    }
    if mask.luma_range.is_some() {
        out.push(mark(IconName::SunMedium, t("Luma range", "亮度范围"), MaskOp::Add));
    }
    if mask.color_range.is_some() {
        out.push(mark(IconName::Pipette, t("Color range", "颜色范围"), MaskOp::Add));
    }
    out
}

/// The tools a node's grade changes, in the grading tab's order.
pub fn graded_tools(a: &LocalAdjustments) -> Vec<&'static str> {
    let d = LocalAdjustments::default();
    let checks: [(bool, &'static str); 15] = [
        (a.white_balance.is_some(), t("White Balance", "白平衡")),
        (a.exposure != d.exposure, t("Exposure", "曝光")),
        (a.hdr != d.hdr, t("HDR", "HDR")),
        (a.levels.is_some(), t("Levels", "色阶")),
        (a.curves.is_some(), t("Curve", "曲线")),
        (a.color_editor != d.color_editor, t("Color Editor", "色彩编辑器")),
        (a.color_balance != d.color_balance, t("Color Balance", "色彩平衡")),
        (a.black_white.is_some(), t("B&W", "黑白")),
        (a.clarity != d.clarity, t("Clarity", "清晰度")),
        (a.dehaze != d.dehaze, t("Dehaze", "去雾")),
        (a.sharpening.is_some(), t("Sharpening", "锐化")),
        (a.noise_reduction.is_some(), t("Noise", "降噪")),
        (a.moire != d.moire, t("Moiré", "摩尔纹")),
        (a.fill_color.is_some(), t("Fill", "填色")),
        (a.ai_color_grade, t("Match Look", "匹配外观")),
    ];
    checks.into_iter().filter(|(on, _)| *on).map(|(_, name)| name).collect()
}

/// What the node does to its area, in one line: "Exposure · Curve", or for a
/// retouch node its kind.
pub fn effect_line(layer: &Layer) -> String {
    match layer.kind {
        LayerKind::Heal => t("Heal", "修复").to_string(),
        LayerKind::Clone => t("Clone", "仿制").to_string(),
        LayerKind::Fill => t("Fill", "填色").to_string(),
        LayerKind::Adjustment => {
            let tools = graded_tools(&layer.adjustments);
            if tools.is_empty() { t("No changes yet", "尚未调整").to_string() } else { tools.join(" · ") }
        }
    }
}

/// Where the node works, in one line: "Person · Luma range", or "No mask".
pub fn mask_line(mask: &Mask) -> String {
    let marks = mask_marks(mask);
    if marks.is_empty() {
        return t("No mask", "无蒙版").to_string();
    }
    let mut line = marks.iter().map(|m| if m.subtract { format!("−{}", m.label) } else { m.label.clone() }).collect::<Vec<_>>().join(" · ");
    if mask.invert {
        line = format!("{} ({line})", t("Inverted", "反相"));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use aurora_engine::{AiMask, BrushStroke, Curves, LumaRange};

    #[test]
    fn a_node_reads_as_its_mask_and_the_tools_it_changes() {
        let mut l = Layer::default();
        assert_eq!(mask_line(&l.mask), t("No mask", "无蒙版"));
        assert_eq!(effect_line(&l), t("No changes yet", "尚未调整"));

        let stroke = || {
            MaskShape::Brush(BrushStroke {
                op: MaskOp::Add,
                points: Vec::new(),
                size: 0.05,
                hardness: 50.0,
                opacity: 100.0,
                flow: 100.0,
                auto_mask: false,
                hair_brush: false,
                use_pen_pressure: false,
            })
        };
        l.mask.shapes.push(MaskShape::Ai(AiMask { op: MaskOp::Add, kind: AiMaskKind::Person, cache_key: None }));
        l.mask.shapes.push(stroke());
        l.mask.shapes.push(stroke());
        l.mask.luma_range = Some(LumaRange::default());
        let marks = mask_marks(&l.mask);
        assert_eq!(marks.iter().map(|m| m.icon).collect::<Vec<_>>(), vec![IconName::PersonStanding, IconName::Brush, IconName::SunMedium], "strokes count once");

        l.adjustments.exposure.exposure = 0.5;
        l.adjustments.curves = Some(Curves::default());
        assert_eq!(graded_tools(&l.adjustments), vec![t("Exposure", "曝光"), t("Curve", "曲线")]);
    }
}
