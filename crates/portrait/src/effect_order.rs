//! 权威有效序（R11 生成，R23 接入 `crates/portrait/src/`）。
//!
//! 来源：原厂 `effect-decrypted/config/**/effect.json` 与 `Configure/**/effect.json`
//! 共 739 个文件的 `Effects[]` 数组序 + part 级 `ParamFlag` 的文档序位置
//! （PROVEN 链内局部序）。原始取证路径见 lane 报告，不写入公开源码树。
//!
//! 生成脚本与逐行证据见 R11 产出目录：`emit_effect_order.py`、`EFFECT-ORDER.tsv`、
//! `ORDER-CONFLICTS.tsv`。
//!
//! 重要：`EFFECT_ORDER` 是**相容序（compatible order）**，不是原厂跨 effect 真序 ——
//! 原厂跨 effect 序不在配置语料内（ORDER-COMPOSITE.md §1.1）。它保证与每一条已解出的
//! 链内局部序不矛盾，凡冲突按票数与 `ORDER-CONFLICTS.tsv` 的 resolution 列处理。
//!
//! 接入点（R23）：
//! 1. 本文件在 `crates/portrait/src/effect_order.rs`，由 `lib.rs` 的
//!    `pub mod effect_order;` 导出；
//! 2. `engine/src/portrait_stage.rs` 的调度排序改为
//!    `effects.sort_by_key(|&(pf, _)| aurora_portrait::effect_order::key(pf));`；
//! 3. `GROUP_COLLAPSE` / `debug_assert_collapse_groups()` 固化 R11 §13 的 29 组
//!    塌缩判定；debug 构建下改表切开组会 panic。

/// `(pf, order)`，按 order 升序排列；order 即 `global_index`。
pub const EFFECT_ORDER: &[(u32, u16)] = &[
    (8, 0), // FaceStereo pass#1 BlusherImageMakeup
    (100, 1), // Makeups\Eyebrow\MUEB00000001 pass#1 SymEyeBrowColorSplitDegreeMakeup
    (101, 2), // Makeups\Silkworm\SILK00000001 pass#1 Left total degree
    (103, 3), // Makeups\EyeLiner\MUELR00000001 pass#1 SymEyeColorMakeup
    (105, 4), // Makeups\Eyelash\MUEL00000001 pass#1 SymEyeLashColorMakeup
    (215, 5), // RemoveGingiva pass#1 Mouth Top
    (300, 6), // Filters\FT00000001 pass#1 Filter
    (405, 7), // SubPoseRefine pass#1 BodyRefine
    (406, 8), // PoseRefine pass#1 HeadZoom
    (8031, 9), // FaceSurgery\V1 pass#1 NeckLeft
    (8034, 10), // BrightEye pass#1 BrightEyeWithPupil
    (8042, 11), // Makeups\Catchlights\MUCL00000001 pass#1 Left pupil total degree
    (8070, 12), // SkinTexture pass#1 Skin Sharpness
    (21078, 13), // PetBrightEye pass#1 AnimalBrightEyeNormalWithPupil
    (21082, 14), // Makeups\AnimalCatchlights\MUACL0000001 pass#1 Left pupil total degree
    (30010, 15), // FaceShaping3D pass#1 DL3D_Warp_High
    (90020, 16), // MakeupEnhance pass#1 NormalEyeLutMakeup
    (90033, 17), // Makeups\Suit\MU00000001\Blusher pass#1 BlusherImageMakeup
    (107, 18), // Makeups\Lipstick\MULS00000001\Creamy pass#1 LipColor
    (106, 19), // Makeups\Blusher\MUBL00000001 pass#1 BlusherColorMakeup
    (108, 20), // TeethWhitenV3 pass#1 TeethWhitenV3_PixCook
    (111, 21), // Makeups\Eyepupil\MUEP00000001 pass#1 EyePupilMakeup
    (112, 22), // Makeups\Suit\MU00000020\Eyebrow pass#1 SymEyeBrowImageMakeup
    (115, 23), // Makeups\FacialDecoration\MUFD00000001 pass#1 3DMMFaceSticker
    (116, 24), // Makeups\Contour\MUCT00000001 pass#1 BlusherImageMakeup
    (8033, 25), // SmileMouth3D pass#1 DL3D_Warp
    (21046, 26), // NeutralGrayBodyEvening pass#1 EffectCallback
    (30013, 27), // NeutralGrayDB pass#1 EffectCallback
    (90001, 28), // NeutralGray pass#1 EffectCallback
    (90004, 29), // SkinLighten pass#1 SkinLighten_PixCook
    (90006, 30), // BgEnhance pass#1 BgEnhance_PixCook
    (90032, 31), // Makeups\Eyemakeup\MUEM00000001 pass#1 SymEyeImageMakeup
    (8032, 32), // FaceSurgery\V1 pass#1 NeckRight
    (410, 33), // PoseRefine pass#2 NeckLength
    (90119, 34), // MakeupEnhance pass#3 NormalEyeLutMakeup
    (21083, 35), // Makeups\AnimalCatchlights\MUACL0000001 pass#1 Left pupil angle degree
    (8043, 36), // Makeups\Catchlights\MUCL00000001 pass#1 Left pupil angle degree
    (413, 37), // PoseRefine pass#3 SwanNeck
    (8035, 38), // BrightEye pass#1 BrightEyeWithPupil
    (90021, 39), // MakeupEnhance pass#5 LipStickLutMakeup
    (124, 40), // Makeups\Silkworm\SILK00000001 pass#1 Left size degree
    (21084, 41), // Makeups\AnimalCatchlights\MUACL0000001 pass#1 Left pupil hor move degree
    (414, 42), // PoseRefine pass#3 SwanNeck
    (407, 43), // SubPoseRefine pass#2 LengthenLegRefine
    (8044, 44), // Makeups\Catchlights\MUCL00000001 pass#1 Left pupil hor move degree
    (411, 45), // PoseRefine pass#4 RightShoulder
    (114, 46), // Makeups\Eyelash\MUEL00000001 pass#2 SymEyeLashColorMakeup
    (8036, 47), // BrightEye pass#1 BrightEyeWithPupil
    (21079, 48), // PetBrightEye pass#1 AnimalBrightEyeNormalWithPupil
    (21085, 49), // Makeups\AnimalCatchlights\MUACL0000001 pass#1 Left pupil ver move degree
    (122, 50), // Makeups\Silkworm\SILK00000001 pass#1 Left hor degree
    (412, 51), // PoseRefine pass#4 RightShoulder
    (8045, 52), // Makeups\Catchlights\MUCL00000001 pass#1 Left pupil ver move degree
    (240, 53), // RemoveGingiva pass#2 ReduceGingiva
    (8068, 54), // SkinTexture pass#2 Face HighLight Positive Part1
    (21090, 55), // Makeups\AnimalCatchlights\MUACL0000001 pass#1 Left pupil mirror option
    (30011, 56), // FaceShaping3D pass#3 DL3D_Warp_High
    (417, 57), // PoseRefine pass#5 ShoulderWidth
    (8037, 58), // BrightEye pass#1 BrightEyeWithPupil
    (8052, 59), // Makeups\Catchlights\MUCL00000001 pass#1 Left pupil mirror option
    (30094, 60), // SubPoseRefine pass#2 LengthenLegRefine
    (418, 61), // PoseRefine pass#5 ShoulderWidth
    (21109, 62), // Makeups\AnimalCatchlights\MUACL0000001 pass#1 Left pupil size option
    (120, 63), // Makeups\Silkworm\SILK00000001 pass#1 Left ver degree
    (400, 64), // PoseRefine pass#7 ArmRefine
    (9, 65), // FaceStereo pass#3 BlusherImageMakeup
    (117, 66), // Makeups\Eyebrow\MUEB00000001 pass#1 SymEyeBrowColorSplitDegreeMakeup
    (118, 67), // Makeups\Eyelash\MUEL00000001 pass#3 SymEyeLashColorMakeup
    (8038, 68), // BrightEye pass#1 BrightEyeWithPupil
    (8046, 69), // Makeups\Catchlights\MUCL00000001 pass#2 Right pupil total degree
    (21080, 70), // PetBrightEye pass#1 Left pupil  degree
    (21086, 71), // Makeups\AnimalCatchlights\MUACL0000001 pass#2 Right pupil total degree
    (30007, 72), // Makeups\EyeLiner\MUELR00000001 pass#2 SymEyeColorMakeup
    (401, 73), // PoseRefine pass#8 WaistRefine
    (125, 74), // Makeups\Silkworm\SILK00000001 pass#2 right size degree
    (21087, 75), // Makeups\AnimalCatchlights\MUACL0000001 pass#2 Right pupil angle degree
    (30074, 76), // PoseRefine pass#9 SlimLegRefine
    (8047, 77), // Makeups\Catchlights\MUCL00000001 pass#2 Right pupil angle degree
    (30095, 78), // SubPoseRefine pass#2 LengthenLegRefine
    (8039, 79), // BrightEye pass#1 BrightEyeWithPupil
    (30075, 80), // PoseRefine pass#9 SlimLegRefine
    (241, 81), // RemoveGingiva pass#2 ReduceGingiva
    (8069, 82), // SkinTexture pass#5 Face Texture Positive
    (21088, 83), // Makeups\AnimalCatchlights\MUACL0000001 pass#2 Right pupil hor move degree
    (30012, 84), // FaceShaping3D pass#5 DL3D_Warp_High
    (8048, 85), // Makeups\Catchlights\MUCL00000001 pass#2 Right pupil hor move degree
    (403, 86), // PoseRefine pass#10 BreastRefine
    (123, 87), // Makeups\Silkworm\SILK00000001 pass#2 right hor degree
    (119, 88), // Makeups\Eyelash\MUEL00000001 pass#4 SymEyeLashColorMakeup
    (8040, 89), // BrightEye pass#1 BrightEyeWithPupil
    (21081, 90), // PetBrightEye pass#1 Right pupil  degree
    (21089, 91), // Makeups\AnimalCatchlights\MUACL0000001 pass#2 Right pupil ver move degree
    (404, 92), // PoseRefine pass#11 ButtockRefine
    (408, 93), // SubPoseRefine pass#3 HeightenRefine
    (8049, 94), // Makeups\Catchlights\MUCL00000001 pass#2 Right pupil ver move degree
    (38556, 95), // PoseRefine pass#12 BreastLift
    (21091, 96), // Makeups\AnimalCatchlights\MUACL0000001 pass#2 Right pupil mirror option
    (121, 97), // Makeups\Silkworm\SILK00000001 pass#2 right ver degree
    (8041, 98), // BrightEye pass#1 BrightEyeWithPupil
    (416, 99), // PoseRefine pass#13 WaistLengthen
    (8053, 100), // Makeups\Catchlights\MUCL00000001 pass#2 Right pupil mirror option
    (21110, 101), // Makeups\AnimalCatchlights\MUACL0000001 pass#2 Right pupil size option
    (415, 102), // PoseRefine pass#14 UpBodyRatio
    (8057, 103), // MakeupEnhance pass#7 NormalEyeGroupLutDegreeCombineMakeup
    (8061, 104), // MakeupEnhance pass#7 NormalEyeGroupLutDegreeCombineMakeup
    (8058, 105), // MakeupEnhance pass#9 NormalEyeGroupLutDegreeCombineMakeup
    (8062, 106), // MakeupEnhance pass#9 NormalEyeGroupLutDegreeCombineMakeup
    (8059, 107), // MakeupEnhance pass#11 NormalEyeGroupImageDegreeCombineMakeup
    (8063, 108), // MakeupEnhance pass#11 NormalEyeGroupImageDegreeCombineMakeup
    (8065, 109), // MakeupEnhance pass#12 LipStickLutDegreeCombineMakeup
    (8066, 110), // MakeupEnhance pass#14 LipStickLutDegreeCombineMakeup
    (8067, 111), // MakeupEnhance pass#16 LipStickImageDegreeCombineMakeup
    (90150, 112), // MakeupEnhance pass#17 NormalEyeBrowLutMakeup
    (90151, 113), // MakeupEnhance pass#18 NormalEyeBrowLutMakeup
    (206, 114), // FaceSurgery\V1 pass#3 eye high
    (208, 115), // FaceSurgery\V1 pass#3 eye angle
    (207, 116), // FaceSurgery\V1 pass#3 eye distance
    (225, 117), // FaceSurgery\V1 pass#3 eye width
    (226, 118), // FaceSurgery\V1 pass#3 eye up down
    (200, 119), // FaceSurgery\V1 pass#4 FacialRefine
    (232, 120), // FaceSurgery\V1 pass#2 FacialRefine
    (48605, 121), // FaceSurgery\V2 pass#3 FacialRefine
    (21016, 122), // FaceSurgery\V2 pass#3 FacialRefine
    (21017, 123), // FaceSurgery\V2 pass#3 FacialRefine
    (30073, 124), // FaceSurgery\V2 pass#3 FacialRefine
    (30079, 125), // FaceSurgery\V2 pass#3 FacialRefine
    (30071, 126), // FaceSurgery\V2 pass#3 FacialRefine
    (30077, 127), // FaceSurgery\V2 pass#3 FacialRefine
    (30072, 128), // FaceSurgery\V2 pass#3 FacialRefine
    (30078, 129), // FaceSurgery\V2 pass#3 FacialRefine
    (8050, 130), // FaceSurgery\V2 pass#3 left eye size
    (8051, 131), // FaceSurgery\V2 pass#3 right eye size
    (203, 132), // FaceSurgery\V1 pass#2 Nose Size
    (210, 133), // FaceSurgery\V1 pass#2 Nose Wing
    (211, 134), // FaceSurgery\V1 pass#2 Nose Bridge
    (209, 135), // FaceSurgery\V1 pass#2 Nose Height
    (212, 136), // FaceSurgery\V1 pass#2 Nose Tip
    (245, 137), // FaceSurgery\V1 pass#2 Nose hor
    (213, 138), // FaceSurgery\V1 pass#2 Mouth Size
    (216, 139), // FaceSurgery\V1 pass#2 Mouth Bottom
    (214, 140), // FaceSurgery\V1 pass#2 Mouth Height
    (224, 141), // FaceSurgery\V1 pass#2 Mouth Width
    (238, 142), // FaceSurgery\V1 pass#2 Mouth Angle
    (244, 143), // FaceSurgery\V2 pass#3 Mouth hor
    (8003, 144), // FaceSurgery\V2 pass#3 EyeBrow Height
    (8004, 145), // FaceSurgery\V2 pass#3 EyeBrow Height
    (8005, 146), // FaceSurgery\V2 pass#3 EyeBrow Distance
    (8006, 147), // FaceSurgery\V2 pass#3 EyeBrow Distance
    (8007, 148), // FaceSurgery\V2 pass#3 EyeBrow Tip
    (218, 149), // FaceSurgery\V1 pass#2 EyeBrow Height
    (8008, 150), // FaceSurgery\V2 pass#3 EyeBrow Tip
    (8001, 151), // FaceSurgery\V2 pass#3 EyeBrow Thick
    (219, 152), // FaceSurgery\V1 pass#2 EyeBrow Distance
    (8002, 153), // FaceSurgery\V2 pass#3 EyeBrow Thick
    (8009, 154), // FaceSurgery\V2 pass#3 EyeBrow Shape
    (220, 155), // FaceSurgery\V1 pass#2 EyeBrow Tip
    (8010, 156), // FaceSurgery\V2 pass#3 EyeBrow Shape
    (44124, 157), // FaceSurgery\V2 pass#3 FacialRefine
    (48019, 158), // FaceSurgery\V2 pass#3 FacialRefine
    (217, 159), // FaceSurgery\V1 pass#2 EyeBrow Thick
    (49221, 160), // FaceSurgery\V2 pass#3 FacialRefine
    (41922, 161), // FaceSurgery\V2 pass#3 FacialRefine
    (221, 162), // FaceSurgery\V1 pass#2 EyeBrow Shape
    (242, 163), // FaceSurgery\V2 pass#3 FacialRefine
    (243, 164), // FaceSurgery\V2 pass#3 FacialRefine
    (205, 165), // FaceSurgery\V1 pass#2 Chin Shrink, slider[0, 50)
    (8029, 166), // FaceSurgery\V2 pass#3 Left Temple
    (8030, 167), // FaceSurgery\V2 pass#3 Right Temple
    (227, 168), // FaceSurgery\V1 pass#2 Temple
    (30092, 169), // FaceSurgery\V2 pass#3 FaceWidth Shrink, slider[0, 50)
    (30093, 170), // FaceSurgery\V2 pass#3 FaceWidth Shrink, slider[0, 50)
    (223, 171), // FaceSurgery\V1 pass#2 FaceWidth Shrink, slider[0, 50)
    (8023, 172), // FaceSurgery\V2 pass#3 FacialRefine
    (8024, 173), // FaceSurgery\V2 pass#3 FacialRefine
    (228, 174), // FaceSurgery\V1 pass#2 Lower Jaw Stretch, slider[0, 50)
    (8027, 175), // FaceSurgery\V2 pass#3 FacialRefine
    (8028, 176), // FaceSurgery\V2 pass#3 FacialRefine
    (30080, 177), // FaceSurgery\V2 pass#3 FacialRefine
    (204, 178), // FaceSurgery\V1 pass#2 CheekBone Stretch
    (30081, 179), // FaceSurgery\V2 pass#3 FacialRefine
    (30082, 180), // FaceSurgery\V2 pass#3 FacialRefine
    (30083, 181), // FaceSurgery\V2 pass#3 FacialRefine
    (202, 182), // FaceSurgery\V1 pass#2 HairLine
    (233, 183), // FaceSurgery\V2 pass#3 FacialRefine
    (8011, 184), // FaceSurgery\V2 pass#4 eye size
    (8012, 185), // FaceSurgery\V2 pass#4 eye size
    (201, 186), // FaceSurgery\V1 pass#3 eye size
    (8013, 187), // FaceSurgery\V2 pass#4 eye high
    (8014, 188), // FaceSurgery\V2 pass#4 eye high
    (8017, 189), // FaceSurgery\V2 pass#4 eye angle
    (8018, 190), // FaceSurgery\V2 pass#4 eye angle
    (8015, 191), // FaceSurgery\V2 pass#4 eye distance
    (8016, 192), // FaceSurgery\V2 pass#4 eye distance
    (8019, 193), // FaceSurgery\V2 pass#4 eye width
    (8020, 194), // FaceSurgery\V2 pass#4 eye width
    (8021, 195), // FaceSurgery\V2 pass#4 eye up down
    (8022, 196), // FaceSurgery\V2 pass#4 eye up down
    (247, 197), // FaceSurgery\V2 pass#5 V face positive
    (248, 198), // FaceSurgery\V2 pass#5 V face positive
    (234, 199), // FaceSurgery\V2 pass#5 Philtrum
    (235, 200), // FaceSurgery\V2 pass#5 Atrium
    (236, 201), // FaceSurgery\V2 pass#5 LowerCourt
    (237, 202), // FaceSurgery\V2 pass#5 ChinIn
    (230, 203), // FaceSurgery\V1 pass#5 FacialRefineV2
    (8025, 204), // FaceSurgery\V2 pass#5 FacialRefineV2
    (8026, 205), // FaceSurgery\V2 pass#5 FacialRefineV2
    (222, 206), // FaceSurgery\V1 pass#7 FaceSurgery
];


/// 配置语料里没有任何 `ParamFlag` 绑定、也无链约束的 PF（按 pf 升序排在表尾）。
///
/// bound=207  unbound=64  扫描链=739  跨链冲突=0
/// 破环丢弃边=3

/// `sort_by_key` 用键：已约束 PF 用拓扑 order；未约束 PF 用继承位，位内按 pf 升序。
///
/// 第二分量对已约束项恒为 0、对未约束项为 `pf + 1` —— 因此
/// (a) 未约束项永远排在继承位上那个已约束项之后；
/// (b) 未约束项彼此保持今天的 PF 升序；
/// (c) **不会与已约束项撞键**（否则 `sort_by_key` 的稳定性会让同键的相对序依赖
///     `BTreeMap<String, f32>` 的键遍历序，即 "pc:9" < "pc:80" 的字典序，不可接受）。
///
/// R23: `EFFECT_ORDER` is sorted by **order**, not by PF (e.g. order 177 is
/// PF30080 and order 178 is PF204). `binary_search_by_key(pf)` therefore cannot
/// be used: it silently misses most rows and lets the fallback PF order win.
/// These tables are 207 + 64 rows, so a linear lookup is cheaper than keeping a
/// second PF-sorted copy in sync. The `key_returns_every_bound_order` test pins
/// this contract.
pub fn key(pf: u32) -> (u16, u32) {
    if let Some(&(_, order)) = EFFECT_ORDER.iter().find(|&&(p, _)| p == pf) {
        return (order, 0);
    }
    if let Some(&(_, order)) = EFFECT_ORDER_INHERIT.iter().find(|&&(p, _)| p == pf) {
        return (order, pf.saturating_add(1));
    }
    (u16::MAX, pf.saturating_add(1))
}

/// 显式表（未排序），用于构造 hash 或断言。
pub fn order_of(pf: u32) -> Option<u16> {
    EFFECT_ORDER.iter().find(|&&(p, _)| p == pf).map(|&(_, o)| o)
}
pub const EFFECT_ORDER_UNBOUND: &[u32] = &[
    0,
    5,
    21015,
    21024,
    21025,
    21026,
    21069,
    21070,
    21071,
    21076,
    21104,
    21105,
    30009,
    30014,
    30017,
    30021,
    30022,
    30025,
    30026,
    30030,
    30059,
    30096,
    30187,
    30188,
    30189,
    30190,
    30191,
    30194,
    30197,
    30198,
    30203,
    30204,
    30207,
    30209,
    30210,
    30259,
    44297,
    90002,
    90003,
    90005,
    90007,
    90008,
    90010,
    90015,
    90023,
    90024,
    90034,
    90041,
    90080,
    90085,
    90086,
    90087,
    90088,
    90089,
    90116,
    90118,
    90130,
    90131,
    90139,
    90160,
    100004,
    100005,
    100007,
    100008,
];

/// 未约束 PF 的继承位：`(pf, order)`，order 取数值上最近的更小已约束 PF。
pub const EFFECT_ORDER_INHERIT: &[(u32, u16)] = &[
    (0, 0),
    (5, 0),
    (21015, 12),
    (21024, 123),
    (21025, 123),
    (21026, 123),
    (21069, 26),
    (21070, 26),
    (21071, 26),
    (21076, 26),
    (21104, 96),
    (21105, 96),
    (30009, 72),
    (30014, 27),
    (30017, 27),
    (30021, 27),
    (30022, 27),
    (30025, 27),
    (30026, 27),
    (30030, 27),
    (30059, 27),
    (30096, 78),
    (30187, 78),
    (30188, 78),
    (30189, 78),
    (30190, 78),
    (30191, 78),
    (30194, 78),
    (30197, 78),
    (30198, 78),
    (30203, 78),
    (30204, 78),
    (30207, 78),
    (30209, 78),
    (30210, 78),
    (30259, 78),
    (44297, 157),
    (90002, 28),
    (90003, 28),
    (90005, 29),
    (90007, 30),
    (90008, 30),
    (90010, 30),
    (90015, 30),
    (90023, 39),
    (90024, 39),
    (90034, 17),
    (90041, 17),
    (90080, 17),
    (90085, 17),
    (90086, 17),
    (90087, 17),
    (90088, 17),
    (90089, 17),
    (90116, 17),
    (90118, 17),
    (90130, 34),
    (90131, 34),
    (90139, 34),
    (90160, 113),
    (100004, 113),
    (100005, 113),
    (100007, 113),
    (100008, 113),
];

/// One dispatcher group that runs a single kernel for several PFs.
///
/// R11 §13 / `GROUP-COLLAPSE-CHECK.tsv` lists 29 such groups. `members` are the
/// PFs the dispatcher collapses; `allowed_interleaved` names a PF that the new
/// order places between two members but which cannot become a second execution
/// point for the group:
///
/// - `30209` is in the five-PF refuse route and never executes.
/// - `204`, `219`, `220` are FaceSurgery V1-only rows; V1 and V2 never co-occur.
/// - `44297` has no vendor UI row and no `ParamFlag` in the decoded corpus, so a
///   document cannot produce `pc:44297` (R01/G029).
///
/// `debug_assert_collapse_groups` re-derives the positions from [`key`] rather
/// than trusting the TSV's `orders` column, which is a PF-ascending position,
/// not an `EFFECT_ORDER` order (plump members are all order 78 here).
#[derive(Clone, Copy, Debug)]
pub struct CollapseGroup {
    pub name: &'static str,
    pub members: &'static [u32],
    pub allowed_interleaved: &'static [u32],
}

pub const GROUP_COLLAPSE: &[CollapseGroup] = &[
    CollapseGroup {
        name: "plump",
        members: &[30191, 30194, 30197, 30198, 30203, 30204, 30207, 30210],
        allowed_interleaved: &[30209],
    },
    CollapseGroup {
        name: "slim_8025_8026",
        members: &[8025, 8026],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_mesh/30092",
        members: &[30092, 30093],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_mesh/30080",
        members: &[30080, 30081],
        allowed_interleaved: &[204],
    },
    CollapseGroup {
        name: "face_mesh/30082",
        members: &[30082, 30083],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_mesh/242",
        members: &[242, 243],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_mesh/8023",
        members: &[8023, 8024],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_mesh/8027",
        members: &[8027, 8028],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_mesh/8029",
        members: &[8029, 8030],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_mesh/8050",
        members: &[8050, 8051],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/202",
        members: &[202],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/232",
        members: &[232],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/247",
        members: &[247, 248],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/30073_30079",
        members: &[30073, 30079],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/44124_48019",
        members: &[44124, 48019],
        allowed_interleaved: &[44297],
    },
    CollapseGroup {
        name: "face_pair/49221_41922",
        members: &[49221, 41922],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8033",
        members: &[8033],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8001",
        members: &[8001, 8002],
        allowed_interleaved: &[219],
    },
    CollapseGroup {
        name: "face_pair/8005",
        members: &[8005, 8006],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8009",
        members: &[8009, 8010],
        allowed_interleaved: &[220],
    },
    CollapseGroup {
        name: "face_pair/8011",
        members: &[8011, 8012],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8013",
        members: &[8013, 8014],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8015",
        members: &[8015, 8016],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8017",
        members: &[8017, 8018],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8019",
        members: &[8019, 8020],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8021",
        members: &[8021, 8022],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8023",
        members: &[8023, 8024],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8027",
        members: &[8027, 8028],
        allowed_interleaved: &[],
    },
    CollapseGroup {
        name: "face_pair/8029",
        members: &[8029, 8030],
        allowed_interleaved: &[],
    },
];

/// Panic when the new order inserts a PF between two members of a collapsed
/// group unless that PF is a documented non-execution (see [`CollapseGroup`]).
///
/// Debug-only: release keeps the old permissive behaviour so a stale table cannot
/// abort a render, while every test/debug run turns a split into a hard failure.
pub fn debug_assert_collapse_groups() {
    #[cfg(debug_assertions)]
    {
        let mut all: Vec<u32> = EFFECT_ORDER
            .iter()
            .map(|&(pf, _)| pf)
            .chain(EFFECT_ORDER_INHERIT.iter().map(|&(pf, _)| pf))
            .collect();
        all.sort_by_key(|&pf| key(pf));
        debug_assert_eq!(all.len(), EFFECT_ORDER.len() + EFFECT_ORDER_INHERIT.len());
        for group in GROUP_COLLAPSE {
            let positions: Vec<(usize, u32)> = all
                .iter()
                .enumerate()
                .filter(|(_, pf)| group.members.contains(pf))
                .map(|(index, &pf)| (index, pf))
                .collect();
            debug_assert_eq!(
                positions.len(),
                group.members.len(),
                "collapse group {} has {}/{} members in the order tables",
                group.name,
                positions.len(),
                group.members.len()
            );
            debug_assert_eq!(
                positions.first().map(|&(_, pf)| pf),
                group.members.iter().copied().min_by_key(|&pf| key(pf)),
                "collapse group {} leader is not min(order)",
                group.name
            );
            for window in positions.windows(2) {
                for &between in &all[window[0].0 + 1..window[1].0] {
                    debug_assert!(
                        group.allowed_interleaved.contains(&between),
                        "collapse group {} is split by PF{} between PF{} and PF{}",
                        group.name,
                        between,
                        window[0].1,
                        window[1].1
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_orders_are_dense_and_keys_do_not_collide() {
        let mut orders: Vec<u16> = EFFECT_ORDER.iter().map(|&(_, order)| order).collect();
        orders.sort_unstable();
        assert_eq!(orders, (0..EFFECT_ORDER.len() as u16).collect::<Vec<_>>());
        let mut keys: Vec<(u16, u32)> = EFFECT_ORDER
            .iter()
            .map(|&(pf, _)| pf)
            .chain(EFFECT_ORDER_INHERIT.iter().map(|&(pf, _)| pf))
            .map(key)
            .collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(
            keys.len(),
            EFFECT_ORDER.len() + EFFECT_ORDER_INHERIT.len()
        );
    }

    #[test]
    fn key_returns_every_bound_order() {
        for &(pf, order) in EFFECT_ORDER {
            assert_eq!(key(pf), (order, 0), "PF{pf} lost its bound order");
        }
        for &(pf, order) in EFFECT_ORDER_INHERIT {
            assert_eq!(
                key(pf),
                (order, pf.saturating_add(1)),
                "PF{pf} lost its inherited order"
            );
        }
    }

    #[test]
    fn collapse_groups_are_not_split_by_the_new_order() {
        debug_assert_collapse_groups();
    }
}
