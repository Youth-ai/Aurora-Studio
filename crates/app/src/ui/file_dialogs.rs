//! Dialogs for library file actions: rename, new folder and the trash
//! confirmation. The actions themselves live in `state::files`.

use std::path::PathBuf;

use gpui_kit::component::{
    WindowExt as _,
    button::{Button, ButtonVariants as _},
    h_flex,
    input::{Input, InputState},
    v_flex,
};
use gpui_kit::{App, AppContext as _, Entity, Focusable as _, ParentElement, Styled, Window, div, px};
use aurora_engine::ImageId;

use crate::i18n::t;
use crate::state::AppState;
use crate::theme::pal;

fn cancel_button(id: &'static str) -> Button {
    Button::new(id).outline().label(t("Cancel", "取消")).on_click(|_, window, cx| window.close_dialog(cx))
}

/// Rename the image `id` (one file), or the whole selection with a pattern
/// when more than one image is selected.
pub fn rename(state: &Entity<AppState>, id: ImageId, window: &mut Window, cx: &mut App) {
    let (multi, initial) = {
        let s = state.read(cx);
        let multi = s.library.selection.len() > 1;
        let initial = if multi { "{name}_{n}".to_string() } else { s.library.info(id).map(|i| i.file_name.clone()).unwrap_or_default() };
        (multi, initial)
    };
    let input = cx.new(|cx| InputState::new(window, cx).default_value(initial));
    let st = state.clone();
    window.open_dialog(cx, move |dialog, window, cx| {
        let (input2, st) = (input.clone(), st.clone());
        input.read(cx).focus_handle(cx).focus(window, cx);
        let p = pal(cx).clone();
        dialog
            .title(if multi { t("Rename selected files", "批量重命名所选文件") } else { t("Rename file", "重命名文件") })
            .w(px(400.0))
            .child(
                v_flex()
                    .gap_2()
                    .child(Input::new(&input))
                    .when_multi(multi, move |c| {
                        c.child(div().text_xs().text_color(p.text_subtle).child(t(
                            "{name} = original name, {n} = number (001, 002…). The extension is kept.",
                            "{name} 为原文件名，{n} 为序号（001、002…），扩展名保持不变。",
                        )))
                    }),
            )
            .footer(
                h_flex()
                    .gap_2()
                    .justify_end()
                    .child(cancel_button("file-rename-cancel"))
                    .child(Button::new("file-rename-ok").primary().label(t("Rename", "重命名")).on_click(move |_, window, cx| {
                        let text = input2.read(cx).value().to_string();
                        st.update(cx, |s, cx| if multi { s.rename_selection(text, cx) } else { s.rename_image(id, text, cx) });
                        window.close_dialog(cx);
                    })),
            )
    });
}

/// Ask for a name, then create a subfolder of `parent` on disk.
pub fn new_folder(state: &Entity<AppState>, parent: PathBuf, window: &mut Window, cx: &mut App) {
    let input = cx.new(|cx| InputState::new(window, cx).placeholder(t("Folder name", "文件夹名称")));
    let st = state.clone();
    window.open_dialog(cx, move |dialog, window, cx| {
        let (input2, st, parent) = (input.clone(), st.clone(), parent.clone());
        input.read(cx).focus_handle(cx).focus(window, cx);
        dialog
            .title(t("New subfolder", "新建子文件夹"))
            .w(px(380.0))
            .child(Input::new(&input))
            .footer(
                h_flex()
                    .gap_2()
                    .justify_end()
                    .child(cancel_button("file-newdir-cancel"))
                    .child(Button::new("file-newdir-ok").primary().label(t("Create", "创建")).on_click(move |_, window, cx| {
                        let name = input2.read(cx).value().to_string();
                        st.update(cx, |s, cx| match crate::state::files::validate_file_name(&name) {
                            Ok(()) => s.create_folder(parent.join(&name), cx),
                            Err(reason) => s.notify(format!("{}: {reason}", t("Cannot create folder", "无法创建文件夹")), cx),
                        });
                        window.close_dialog(cx);
                    })),
            )
    });
}

/// Confirm sending the selection to the system trash, stating the count.
pub fn confirm_trash(state: &Entity<AppState>, window: &mut Window, cx: &mut App) {
    let count = state.read(cx).library.selection.len();
    if count == 0 {
        return;
    }
    let st = state.clone();
    window.open_dialog(cx, move |dialog, _, cx| {
        let st = st.clone();
        let p = pal(cx).clone();
        dialog
            .title(t("Move to system trash", "移入系统回收站"))
            .w(px(420.0))
            .child(div().text_sm().text_color(p.text_muted).child(format!(
                "{} {count} {}",
                t("Move", "将"),
                t(
                    "selected image(s) and their sidecar files to the system trash? You can restore them from the trash.",
                    "张所选图像及其附属文件移入系统回收站？之后可从回收站还原。"
                )
            )))
            .footer(
                h_flex()
                    .gap_2()
                    .justify_end()
                    .child(cancel_button("file-trash-cancel"))
                    .child(Button::new("file-trash-ok").danger().label(t("Move to Trash", "移入回收站")).on_click(move |_, window, cx| {
                        st.update(cx, |s, cx| s.delete_selection_to_system_trash(cx));
                        window.close_dialog(cx);
                    })),
            )
    });
}

/// `when`-style helper kept local so the dialog body reads top to bottom.
trait WhenMulti: Sized {
    fn when_multi(self, on: bool, f: impl FnOnce(Self) -> Self) -> Self {
        if on { f(self) } else { self }
    }
}
impl<T> WhenMulti for T {}
