use super::*;
use crate::library::token::{self, Status};

#[derive(Default)]
pub(super) struct Editor {
    status: Option<Status>,
    draft: String,
    error: Option<&'static str>,
}

impl Editor {
    pub(super) fn focused(&self, ctx: &egui::Context) -> bool {
        self.status.is_some() && ctx.memory(|m| m.has_focus(id("tmdb_token")))
    }

    pub(super) fn reset(&mut self, ctx: &egui::Context) {
        if self.status.is_none() {
            return;
        }
        *self = Self::default();
        let field = id("tmdb_token");
        ctx.memory_mut(|m| m.surrender_focus(field));
        // A password edit also has an undo history. Never restore an old draft.
        egui::TextEdit::store_state(ctx, field, Default::default());
    }

    pub(super) fn show(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let status = *self.status.get_or_insert_with(token::status);
        let stored = matches!(status, Status::Saved | Status::Unavailable);
        card(ui, |ui| {
            let (state, color) = match status {
                Status::Empty => ("Local only", dim()),
                Status::Saved => ("Saved on this PC", GOOD),
                Status::Environment => ("From environment", dim()),
                Status::Unavailable => ("Cannot read saved key", WARN),
            };
            ui.horizontal(|ui| {
                ui.label(RichText::new("TMDB").font(semibold(14.0)).color(TEXT));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(RichText::new(state).size(12.5).color(color));
                });
            });
            ui.add_space(4.0);
            let input = ui.add(egui::TextEdit::singleline(&mut self.draft)
                .id(id("tmdb_token"))
                .password(true)
                .hint_text("API key or read access token")
                .desired_width(f32::INFINITY)
                .margin(Margin::symmetric(10, 9))
                .font(regular(13.0)));
            if input.changed() {
                self.error = None;
            }
            if let Some(error) = self.error {
                ui.add(egui::Label::new(RichText::new(error).size(12.5).color(WARN)).wrap());
            }
            ui.add_space(6.0);
            let ready = !self.draft.trim().is_empty();
            let enter = input.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let row = Vec2::new(ui.available_width(), 34.0);
            let result = ui.allocate_ui_with_layout(row, Layout::right_to_left(Align::Center), |ui| {
                let label = if stored { "Replace" } else { "Save" };
                let save = Button::new(RichText::new(label).font(semibold(13.0)).color(ON_ACCENT))
                    .fill(ACCENT).corner_radius(9).min_size(Vec2::new(88.0, 34.0));
                if ui.add_enabled(ready, save).clicked() || (enter && ready) {
                    return Some(token::save(&self.draft));
                }
                if stored && ui.button("Remove").clicked() {
                    return Some(token::remove());
                }
                None
            }).inner;
            match result {
                Some(Ok(())) => {
                    self.reset(ui.ctx());
                    actions.push(Action::MetadataChanged);
                    ui.ctx().request_repaint();
                }
                Some(Err(error)) => {
                    self.error = Some(error);
                    ui.ctx().request_repaint();
                }
                None => {}
            }
        });
    }
}

#[test]
fn token_draft_is_masked_and_discarded_when_leaving_settings() {
    let ctx = egui::Context::default();
    let field = id("tmdb_token");
    let mut editor = Editor { status: Some(Status::Empty), ..Default::default() };
    let draft = "test-only-credential";
    let draw = |editor: &mut Editor, events| {
        let mut actions = Vec::new();
        let mut out = ctx.run_ui(egui::RawInput { events, ..Default::default() }, |ui| {
            egui::CentralPanel::default().show(ui, |ui| editor.show(ui, &mut actions));
        });
        out.textures_delta.clear();
        assert!(actions.is_empty());
        assert!(!out.shapes.iter().any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.job.text.contains(draft))));
    };
    draw(&mut editor, vec![]);
    ctx.memory_mut(|m| m.request_focus(field));
    draw(&mut editor, vec![egui::Event::Paste(draft.to_owned())]);
    assert!(editor.focused(&ctx));
    assert_eq!(editor.draft, draft);
    editor.reset(&ctx);
    assert!(editor.draft.is_empty());
    assert!(!ctx.memory(|m| m.has_focus(field)));
}
