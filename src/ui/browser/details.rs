use super::*;
use crate::library::{Details, Video};

/// Movie versions are alternatives. Only series should advance to another file.
pub(super) fn play(title: &Title, kind: Kind, index: usize, start: Option<f64>) -> Action {
    let (files, index) = match kind {
        Kind::Movies => (vec![title.videos[index].path.clone()], 0),
        Kind::Shows => (title.videos.iter().map(|v| v.path.clone()).collect(), index),
    };
    Action::PlayLibrary { files, index, start }
}

fn season_name(n: u32) -> String {
    if n == 0 { "Specials".into() } else { format!("Season {n}") }
}

fn blurb(p: &Painter, text: &str, font: FontId, color: Color32, width: f32, lines: usize) -> Arc<Galley> {
    let mut job = LayoutJob::simple(text.into(), font, color, width);
    job.wrap.max_rows = lines;
    p.layout_job(job)
}

fn chapters(ui: &mut egui::Ui, entries: &[(f64, String)]) -> Option<f64> {
    for (i, (time, label)) in entries.iter().enumerate() {
        let (rect, r) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 38.0), Sense::click());
        if !ui.is_rect_visible(rect) {
            continue;
        }
        let r = r.on_hover_cursor(CursorIcon::PointingHand);
        let pts = fmt_time(*time, false);
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("{label} · {pts}")));
        let p = ui.painter();
        if r.hovered() {
            p.rect_filled(rect, 8, white(0.07));
        }
        let cy = rect.center().y;
        p.text(Pos2::new(rect.left() + 18.0, cy), Align2::CENTER_CENTER, i + 1, regular(12.0), faint());
        let stamp = p.text(rect.right_center() - Vec2::new(10.0, 0.0), Align2::RIGHT_CENTER, pts, mono(12.0), dim());
        let g = elided(p, label, medium(14.0), TEXT, stamp.left() - rect.left() - 46.0);
        place(p, g, rect.left() + 38.0, cy, TEXT);
        if r.clicked() {
            return Some(*time);
        }
    }
    None
}

impl Browser {
    pub(super) fn show_details(&mut self, ui: &mut egui::Ui, v: &View, title: &Title, kind: Kind, a: &mut Vec<Action>) {
        let back = ui.horizontal(|ui| {
            let back = action_button(ui, "\u{E72B}", "Back", false).clicked();
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| watch_button(ui, title, &v.watchlist, a));
            back
        }).inner;
        if back || title.videos.is_empty() {
            self.selected = None;
            return;
        }
        ui.add_space(10.0);
        self.video = self.video.min(title.videos.len() - 1);
        let file = &title.videos[self.video];
        let resume = |path: &str| v.library.iter().find(|it| it.path == path).map_or(0.0, |it| it.resume);
        let mut seasons: Vec<_> = title.videos.iter().map(|item| item.season).collect();
        seasons.dedup();
        let mut meta = vec![];
        if !title.year.is_empty() {
            meta.push(title.year.clone());
        }
        let mut label = if resume(&file.path) > 5.0 { "Resume".to_string() } else { "Play".into() };
        let details = self.art.details(&file.path);
        if kind == Kind::Shows {
            if seasons.len() > 1 {
                meta.push(format!("{} seasons", seasons.len()));
            }
            let count = title.videos.len();
            meta.push(if count == 1 { "1 episode".into() } else { format!("{count} episodes") });
            label += &format!(" S{:02} E{:02}", file.season, file.episode);
        } else {
            if let Some(d) = details.as_ref().filter(|d| d.duration > 0.0) {
                meta.push(fmt_span(d.duration));
            }
            let stem = std::path::Path::new(&file.path).file_stem().and_then(|s| s.to_str());
            if title.videos.len() == 1 && !file.title.is_empty() && stem != Some(file.title.as_str()) {
                meta.push(file.title.clone());
            }
        }

        let w = ui.available_width();
        let compact = w < 580.0;
        let pad = if compact { 18.0 } else { 34.0 };
        let text_w = (w - 2.0 * pad).min(if compact { w } else { (w * 0.64).min(650.0) });
        let p = ui.painter();
        let name = blurb(p, &title.name, semibold(if compact { 25.0 } else { 36.0 }), TEXT, text_w, 2);
        let info = elided(p, &meta.join("   ·   "), medium(14.0), white(0.8), text_w);
        let plot = blurb(p, &title.plot, regular(14.0), white(0.88), text_w, 3);
        let plot_h = if title.plot.is_empty() { 0.0 } else { plot.size().y + 10.0 };
        let info_h = if meta.is_empty() { 0.0 } else { info.size().y + 6.0 };
        let mut badges = Vec::new();
        let mut offset = Vec2::new(0.0, 0.0);
        if let Some(d) = &details {
            for quality in &d.quality {
                let g = elided(p, quality, medium(12.0), TEXT, text_w - 16.0);
                let width = g.size().x + 16.0;
                if offset.x > 0.0 && offset.x + width > text_w {
                    offset = Vec2::new(0.0, offset.y + 26.0);
                }
                badges.push((offset, width, g));
                offset.x += width + 6.0;
            }
        }
        let badge_h = if badges.is_empty() { 0.0 } else { offset.y + 32.0 };
        let stack = name.size().y + info_h + badge_h + plot_h + 58.0;
        let h = (w * 0.31).clamp(210.0, 380.0).max(stack + 2.0 * pad);
        let (_, hero) = ui.allocate_space(Vec2::new(w, h));
        if ui.is_rect_visible(hero) {
            let p = ui.painter();
            let art = title.backdrop.as_deref().or(title.poster.as_deref());
            if let Some(t) = self.art.texture(art, &file.path, true) {
                cover(p, &t, hero, 16);
            } else {
                poster_placeholder(p, hero);
            }
            p.add(h_gradient(hero, CornerRadius::same(16), black(0.92), black(if compact { 0.55 } else { 0.10 })));
            let mut pos = hero.left_center() + Vec2::new(pad, -stack / 2.0);
            p.galley(pos, name.clone(), TEXT);
            pos.y += name.size().y;
            if !meta.is_empty() {
                p.galley(pos + Vec2::new(0.0, 6.0), info, white(0.8));
                pos.y += info_h;
            }
            for (offset, width, g) in badges {
                let rect = Rect::from_min_size(pos + offset + Vec2::new(0.0, 10.0), Vec2::new(width, 22.0));
                p.rect(rect, 5, black(0.28), Stroke::new(1.0, white(0.4)), StrokeKind::Inside);
                place(p, g, rect.left() + 8.0, rect.center().y, TEXT);
            }
            pos.y += badge_h;
            if !title.plot.is_empty() {
                p.galley(pos + Vec2::new(0.0, 10.0), plot, white(0.88));
                pos.y += plot_h;
            }
            let controls = Rect::from_min_size(pos + Vec2::new(0.0, 20.0), Vec2::new(w - pad * 2.0, 38.0));
            let mut controls = ui.new_child(UiBuilder::new().max_rect(controls).layout(Layout::left_to_right(Align::Center)));
            let button = action_button(&mut controls, ic::PLAY, &label, true);
            button.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &label));
            if button.clicked() {
                a.push(play(title, kind, self.video, None));
            }
            if kind == Kind::Movies && title.videos.len() > 1 {
                egui::ComboBox::from_id_salt("version").width(controls.available_width().min(180.0)).truncate()
                    .selected_text(&file.title).show_ui(&mut controls, |ui| {
                        for (i, version) in title.videos.iter().enumerate() {
                            ui.selectable_value(&mut self.video, i, &version.title).on_hover_text(&version.path);
                        }
                    });
            }
        }
        ui.add_space(20.0);
        if kind == Kind::Movies {
            if let Some(d) = details.filter(|d| !d.chapters.is_empty()) {
                ui.label(RichText::new("Chapters").font(semibold(19.0)).color(TEXT));
                ui.add_space(8.0);
                if let Some(time) = chapters(ui, &d.chapters) {
                    a.push(play(title, kind, self.video, Some(time)));
                }
            }
            return;
        }

        let season = self.season.get_or_insert(file.season);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Episodes").font(semibold(19.0)).color(TEXT));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if seasons.len() == 1 {
                    ui.label(RichText::new(season_name(*season)).color(dim()));
                } else {
                    egui::ComboBox::from_id_salt("season").width(132.0).selected_text(season_name(*season)).show_ui(ui, |ui| {
                        for n in seasons {
                            if ui.selectable_value(season, n, season_name(n)).changed() {
                                self.video = title.videos.iter().position(|item| item.season == n).unwrap_or(0);
                            }
                        }
                    });
                }
            });
        });
        ui.add_space(8.0);
        let row_h = if compact { 84.0 } else { 110.0 };
        for (i, episode) in title.videos.iter().enumerate().filter(|(_, e)| e.season == *season) {
            let (_, row) = ui.allocate_space(Vec2::new(w, row_h));
            if !ui.is_rect_visible(row) {
                continue;
            }
            let tex = self.art.texture(episode.thumb.as_deref(), &episode.path, false);
            let data = self.art.details(&episode.path);
            if let Some(start) = episode_row(ui, row, episode, tex.as_ref(), data.as_deref(), resume(&episode.path)) {
                self.video = i;
                a.push(play(title, kind, i, start));
            }
        }
    }
}

/// A click plays the episode, while a chapter selection sets an explicit start.
fn episode_row(ui: &mut egui::Ui, rect: Rect, video: &Video, tex: Option<&TextureHandle>, data: Option<&Details>, resume: f64) -> Option<Option<f64>> {
    let compact = rect.width() < 580.0;
    let inner = rect.shrink(8.0);
    let height = (inner.width() * 0.2).clamp(46.0, inner.height());
    let img = Rect::from_center_size(Pos2::new(inner.left() + height * 8.0 / 9.0, rect.center().y), Vec2::new(height * 16.0 / 9.0, height));
    let x = img.right() + if compact { 10.0 } else { 18.0 };
    let label = data.map(|d| d.title.as_str()).filter(|s| !s.is_empty()).unwrap_or(&video.title);
    let title = format!("{}. {label}", video.episode);
    let duration = data.map_or(0.0, |d| d.duration);
    let entries = data.map_or(&[][..], |d| &d.chapters[..]);
    let button = Rect::from_min_size(inner.right_bottom() - Vec2::new(88.0, 28.0), Vec2::new(88.0, 28.0));
    let active = if entries.is_empty() { rect } else { rect.with_max_x(button.left()) };
    let r = ui.interact(active, ui.scope_id().with(&video.path), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &title));
    let p = ui.painter();
    if r.hovered() {
        p.rect_filled(rect, 12, white(0.06));
    }
    if let Some(t) = tex {
        cover(p, t, img, 8);
    } else {
        p.rect_filled(img, 8, white(0.06));
    }
    if r.hovered() {
        p.rect_filled(img, 8, black(0.35));
    }
    if r.hovered() || tex.is_none() {
        play_glyph(p, img.center(), 17.0, false, TEXT);
    }
    if resume > 0.0 && duration > 0.0 {
        let bar = Rect::from_min_max(img.left_bottom() + Vec2::new(6.0, -7.0), img.right_bottom() - Vec2::new(6.0, 4.0));
        p.rect_filled(bar, 2, white(0.35));
        p.rect_filled(bar.with_max_x(bar.left() + bar.width() * (resume / duration).clamp(0.0, 1.0) as f32), 2, ACCENT);
    }
    let mut right = inner.right();
    if duration > 0.0 {
        let at = if compact { Pos2::new(x, button.center().y) } else { Pos2::new(right, inner.top() + 16.0) };
        let anchor = if compact { Align2::LEFT_CENTER } else { Align2::RIGHT_CENTER };
        let time = p.text(at, anchor, fmt_time(duration, false), mono(12.0), dim());
        if !compact {
            right = time.left() - 12.0;
        }
    }
    place(p, elided(p, &title, semibold(15.0), TEXT, right - x), x, inner.top() + 16.0, TEXT);
    if !compact {
        if let Some(d) = data.filter(|d| !d.plot.is_empty()) {
            let width = if entries.is_empty() { inner.right() } else { button.left() - 10.0 };
            let plot = blurb(p, &d.plot, regular(13.5), dim(), width - x, 2);
            p.galley(Pos2::new(x, inner.top() + 38.0), plot, dim());
        }
    }
    if !entries.is_empty() {
        let r = ui.place(button, Button::new("Chapters").corner_radius(8));
        let selected = egui::Popup::menu(&r).show(|ui| {
            ui.set_width((ui.ctx().content_rect().width() - 48.0).min(320.0));
            egui::ScrollArea::vertical().max_height((ui.ctx().content_rect().height() - 90.0).min(300.0)).show(ui, |ui| chapters(ui, entries)).inner
        });
        if let Some(time) = selected.and_then(|r| r.inner) {
            return Some(Some(time));
        }
    }
    r.clicked().then_some(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chapter_click_preserves_episode_order_but_plays_only_one_movie_version() {
        let ctx = egui::Context::default();
        install_fonts(&ctx);
        let run = |events| {
            let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(280.0, 160.0));
            let mut start = None;
            let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), events, ..Default::default() }, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    start = chapters(ui, &[(0.0, "Opening".into()), (75.25, "After the storm".into())]);
                });
            });
            out.textures_delta.clear();
            let pos = out.shapes.iter().find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.job.text == "After the storm" => Some(t.pos + t.galley.size() * 0.5),
                _ => None,
            });
            (pos, start)
        };
        let pos = run(vec![]).0.unwrap();
        let click = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        run(vec![egui::Event::PointerMoved(pos), click(true)]);
        let start = run(vec![click(false)]).1;
        assert_eq!(start, Some(75.25));
        let videos = ["one.mkv", "two.mkv"].map(|path| Video { path: path.into(), ..Default::default() }).to_vec();
        let title = Title { videos, ..Default::default() };
        assert!(matches!(play(&title, Kind::Shows, 1, start),
            Action::PlayLibrary { files, index: 1, start: Some(75.25) } if files == ["one.mkv", "two.mkv"]));
        assert!(matches!(play(&title, Kind::Movies, 1, start),
            Action::PlayLibrary { files, index: 0, start: Some(75.25) } if files == ["two.mkv"]));
    }
}
