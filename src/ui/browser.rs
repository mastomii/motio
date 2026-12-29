//! Local collections, separate from Home's playback history.
use super::*;
use crate::library::{Art, Kind, Listing, Source, State, Title};

mod details;

use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct Shelves {
    list: Arc<Listing>,
    saved: Arc<BTreeSet<String>>,
    rows: Vec<(&'static str, Vec<Card>)>,
}

struct Card {
    index: usize,
    /// A nonzero count opens a collection instead of a single title.
    members: usize,
}

fn saved_file<'a>(t: &'a Title, saved: &BTreeSet<String>) -> Option<&'a String> {
    t.videos.iter().map(|v| &v.path).find(|path| saved.contains(*path))
}

impl Shelves {
    fn new(list: &Arc<Listing>, saved: &Arc<BTreeSet<String>>) -> Self {
        let mut groups = BTreeMap::new();
        let mut watchlist = Vec::new();
        let mut newest = Vec::new();
        for (index, t) in list.titles.iter().enumerate() {
            if saved_file(t, saved).is_some() {
                watchlist.push(Card { index, members: 0 });
            }
            if t.added != 0 && list.titles.len() > 1 {
                newest.push(Card { index, members: 0 });
            }
            if !t.collection.is_empty() {
                let group = groups.entry(&t.collection).or_insert(Card { index, members: 0 });
                group.members += 1;
            }
        }
        newest.sort_by_key(|card| std::cmp::Reverse(list.titles[card.index].added));
        newest.truncate(24);
        let rows = vec![("Watchlist", watchlist), ("Recently added", newest), ("Collections", groups.into_values().collect())];
        Self { list: list.clone(), saved: saved.clone(), rows }
    }
}

fn watch_button(ui: &mut egui::Ui, title: &Title, saved: &BTreeSet<String>, a: &mut Vec<Action>) {
    let Some(first) = title.videos.first() else { return };
    let path = saved_file(title, saved);
    let (icon, label, hint) = if path.is_some() {
        (ic::CHECK, "In watchlist", "Remove from watchlist")
    } else {
        (ic::BOOKMARK, "Watchlist", "Add to watchlist")
    };
    let r = action_button(ui, icon, label, false).on_hover_text(hint);
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, hint));
    if r.clicked() {
        a.push(Action::ToggleWatchlist(path.unwrap_or(&first.path).clone()));
    }
}

#[derive(Default)]
pub(super) struct Browser {
    art: Art,
    pub(super) preview: crate::library::Preview,
    shelves: Arc<Shelves>,
    group: Option<String>,
    query: String,
    focused: bool,
    removing: bool,
    selected: Option<usize>,
    season: Option<u32>,
    video: usize,
}

fn cover(p: &Painter, tex: &TextureHandle, rect: Rect, radius: u8) {
    let [w, h] = tex.resolution();
    let ratio = rect.aspect_ratio() * h as f32 / w as f32;
    let size = Vec2::new(ratio.min(1.0), (1.0 / ratio).min(1.0));
    let uv = Rect::from_center_size(Pos2::new(0.5, 0.5), size);
    p.add(egui::epaint::RectShape::filled(rect, radius, Color32::WHITE).with_texture(tex.id(), uv));
}

fn poster_placeholder(p: &Painter, rect: Rect) {
    p.rect_filled(rect, 12, white(0.05));
    draw_icon(p, Ico::Film, rect.center(), 28.0, white(0.24));
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Movies => "Movies",
        Kind::Shows => "Series / TV Shows",
    }
}

fn create(ui: &mut egui::Ui, a: &mut Vec<Action>, primary: bool) {
    let button = action_button(ui, ic::FOLDER, "Create library", primary);
    button.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Create library"));
    egui::Popup::menu(&button).show(|ui| {
        menu_setup(ui);
        for kind in [Kind::Movies, Kind::Shows] {
            if item(ui, ic::FOLDER, kind_name(kind), "", true) {
                a.push(Action::CreateLibrary(kind));
                ui.close();
            }
        }
    });
}

fn notice(ui: &mut egui::Ui, message: &str, action: impl FnOnce(&mut egui::Ui)) {
    ui.vertical_centered(|ui| {
        ui.add_space(38.0);
        ui.label(RichText::new(message).font(medium(17.0)).color(TEXT));
        ui.add_space(10.0);
        action(ui);
    });
}

fn latest(title: &Title, recent: &[LibItem]) -> usize {
    recent.iter().find_map(|r| title.videos.iter().position(|f| f.path == r.path)).unwrap_or(0)
}

impl Browser {
    pub(super) fn release_art(&mut self) {
        // Keep the selected title and scroll positions when playback starts.
        self.art.clear();
    }

    pub(super) fn typing(&self) -> bool {
        self.focused
    }

    pub(super) fn modal(&self) -> bool {
        self.removing
    }

    pub(super) fn reset(&mut self) {
        self.art.clear();
        self.shelves = Arc::default();
        self.group = None;
        self.selected = None;
        self.query.clear();
        self.focused = false;
        self.removing = false;
    }

    pub(super) fn escape(&mut self) -> bool {
        if self.removing {
            self.removing = false;
        } else if self.selected.is_some() {
            self.selected = None;
        } else if self.focused || !self.query.is_empty() {
            self.query.clear();
            self.focused = false;
        } else if self.group.is_some() {
            self.group = None;
        } else {
            return false;
        }
        true
    }

    fn update_shelves(&mut self, list: &Arc<Listing>, saved: &Arc<BTreeSet<String>>) {
        let previous = &self.shelves;
        if !Arc::ptr_eq(list, &previous.list) {
            // The cached listing can be replaced while details are open.
            if let Some(old) = self.selected.and_then(|i| previous.list.titles.get(i)) {
                let path = old.videos.get(self.video).map(|v| &v.path);
                self.selected = list.titles.iter().position(|t| {
                    if let Some(i) = t.videos.iter().position(|v| Some(&v.path) == path) {
                        self.video = i;
                        true
                    } else {
                        false
                    }
                });
            }
            if self.group.as_ref().is_some_and(|name| !list.titles.iter().any(|t| &t.collection == name)) {
                self.group = None;
            }
        } else if Arc::ptr_eq(saved, &previous.saved) {
            return;
        }
        self.shelves = Arc::new(Shelves::new(list, saved));
    }

    pub(super) fn show(&mut self, ui: &mut egui::Ui, v: &View, screen: Rect, a: &mut Vec<Action>) {
        self.art.poll(ui.ctx());
        if let State::Ready(list) = &v.catalog {
            self.update_shelves(list, &v.watchlist);
        }
        self.focused = false;
        let source = v.sources.get(v.source_index);
        let body = screen.with_min_y(screen.top() + TITLE_H);
        let side = (body.width() * 0.036).clamp(14.0, 48.0);
        let detail = match &v.catalog {
            State::Ready(list) => self.selected.and_then(|i| list.titles.get(i)),
            _ => None,
        };
        ui.scope_builder(UiBuilder::new().max_rect(body), |ui| {
            let pin = detail.is_none() && body.height() >= 360.0;
            let mut scroll = egui::ScrollArea::vertical().auto_shrink([false, false]);
            if pin {
                let query = self.query.clone();
                Frame::new().inner_margin(Margin::symmetric(side as i8, 14)).show(ui, |ui| {
                    ui.set_width(body.width() - 2.0 * side);
                    self.header(ui, &v.sources, v.source_index, a);
                });
                if query != self.query {
                    scroll = scroll.vertical_scroll_offset(0.0);
                }
            }
            let scroll_id = ("catalog_page", v.source_index, self.selected, self.group.as_deref().map(id));
            scroll.id_salt(scroll_id).show(ui, |ui| {
                Frame::new().inner_margin(Margin::symmetric(side as i8, if pin { 0 } else { 14 })).show(ui, |ui| {
                    ui.set_width(body.width() - 2.0 * side);
                    if let (Some(title), Some(root)) = (detail, source) {
                        self.show_details(ui, v, title, root.kind, a);
                        return;
                    }
                    if !pin {
                        self.header(ui, &v.sources, v.source_index, a);
                        ui.add_space(14.0);
                    }
                    self.content(ui, &v.catalog, source, &v.library, a);
                    ui.add_space(20.0);
                });
            });
        });
        if let Some(source) = source.filter(|_| self.removing) {
            let dialog = egui::Modal::new(id("library_remove")).show(ui.ctx(), |ui| {
                ui.set_width((screen.width() - 64.0).min(340.0));
                ui.label(RichText::new("Remove library?").font(semibold(18.0)));
                ui.label(RichText::new(&source.path).color(dim()));
                ui.label("Your files will stay on disk.");
                ui.add_space(12.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(RichText::new("Remove").color(ACCENT_TEXT)).clicked() {
                        a.push(Action::RemoveLibrary);
                        self.removing = false;
                    }
                    if ui.button("Cancel").clicked() {
                        self.removing = false;
                    }
                });
            });
            if dialog.should_close() {
                self.removing = false;
            }
        }
    }

    fn header(&mut self, ui: &mut egui::Ui, sources: &[Source], current: usize, a: &mut Vec<Action>) {
        let width = ui.available_width();
        let narrow = width < 640.0;
        ui.horizontal(|ui| {
            if ui.button("Home").clicked() {
                a.push(Action::LibraryHome);
            }
            let Some(source) = sources.get(current) else { return };
            let picker = (width - if narrow { 120.0 } else { 480.0 }).clamp(110.0, 265.0);
            egui::ComboBox::from_id_salt("library_source").width(picker).truncate()
                .selected_text(RichText::new(&source.name).font(semibold(16.0)).color(TEXT))
                .show_ui(ui, |ui| {
                    for (i, entry) in sources.iter().enumerate() {
                        let r = ui.selectable_label(current == i, &entry.name).on_hover_text(&entry.path);
                        if r.clicked() && current != i {
                            a.push(Action::SelectLibrary(i));
                        }
                    }
                }).response.on_hover_text(&source.path);
            ui.menu_button("•••", |ui| {
                menu_setup(ui);
                if item(ui, ic::REFRESH, "Refresh library", "", true) {
                    a.push(Action::RefreshLibrary);
                }
                if item(ui, ic::CANCEL, "Remove library…", "", true) {
                    self.removing = true;
                }
            });
            if !narrow {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    create(ui, a, false);
                    self.search(ui, 205.0);
                });
            }
        });
        if narrow && !sources.is_empty() {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                self.search(ui, (width - 166.0).min(270.0));
                create(ui, a, false);
            });
        }
    }

    fn search(&mut self, ui: &mut egui::Ui, width: f32) {
        let clear = !self.query.is_empty();
        let edit = egui::TextEdit::singleline(&mut self.query)
            .id(id("library_query")).hint_text("Search titles").desired_width(width - if clear { 56.0 } else { 20.0 }).margin(Margin::symmetric(10, 8));
        self.focused = ui.add(edit).has_focus();
        if clear && ui.add_sized([28.0, 32.0], Button::new("×")).on_hover_text("Clear search").clicked() {
            self.query.clear();
        }
    }

    fn content(&mut self, ui: &mut egui::Ui, state: &State, source: Option<&Source>, recent: &[LibItem], a: &mut Vec<Action>) {
        let Some(source) = source else {
            notice(ui, "No libraries yet", |ui| create(ui, a, true));
            return;
        };
        match state {
            State::Idle | State::Scanning => {
                notice(ui, "Scanning library…", |ui| { ui.spinner(); });
            }
            State::Failed(reason) => {
                notice(ui, reason, |ui| {
                    if action_button(ui, ic::REFRESH, "Retry", true).clicked() {
                        a.push(Action::RefreshLibrary);
                    }
                });
            }
            State::Ready(list) => self.collection(ui, list, source.kind, recent, a),
        }
    }

    fn collection(&mut self, ui: &mut egui::Ui, list: &Listing, kind: Kind, recent: &[LibItem], a: &mut Vec<Action>) {
        if list.titles.is_empty() {
            let msg = if list.skipped > 0 { "Some folders could not be read." } else { "No videos in this folder." };
            notice(ui, msg, |ui| {
                if action_button(ui, ic::REFRESH, "Refresh", true).clicked() {
                    a.push(Action::RefreshLibrary);
                }
            });
            return;
        }
        let query = self.query.trim().to_lowercase();
        if let Some(name) = &self.group {
            let back = ui.horizontal(|ui| {
                let back = action_button(ui, "\u{E72B}", "Back", false).clicked();
                ui.add(egui::Label::new(RichText::new(name).font(semibold(20.0)).color(TEXT)).truncate());
                back
            }).inner;
            ui.add_space(10.0);
            if back {
                self.group = None;
                return;
            }
        }
        let matches: Vec<usize> = list.titles.iter().enumerate().filter_map(|(i, title)| {
            if self.group.as_ref().is_some_and(|name| &title.collection != name) {
                return None;
            }
            (query.is_empty() || title.name.to_lowercase().contains(&query) || title.year.contains(&query)
                || title.collection.to_lowercase().contains(&query)).then_some(i)
        }).collect();
        if matches.is_empty() {
            notice(ui, "No matching titles", |ui| {
                if action_button(ui, ic::CANCEL, "Clear search", true).clicked() {
                    self.query.clear();
                }
            });
            return;
        }
        let width = ui.available_width();
        let gap = (width * 0.016).clamp(10.0, 20.0);
        let columns = ((width + gap) / (153.0 + gap)).floor().max(2.0) as usize;
        let card_w = (width + gap) / columns as f32 - gap;
        if query.is_empty() && self.group.is_none() {
            let featured = recent.iter().find_map(|r| {
                list.titles.iter().position(|t| t.videos.iter().any(|f| f.path == r.path))
            }).unwrap_or(0);
            let title = &list.titles[featured];
            if self.hero(ui, title, kind, recent, a) {
                self.select(featured, title, recent);
            }
            ui.add_space(18.0);
            let shelves = self.shelves.clone();
            for (label, cards) in &shelves.rows {
                if cards.is_empty() { continue; }
                let mut page = 0;
                ui.horizontal(|ui| {
                    ui.label(RichText::new(*label).font(semibold(20.0)).color(TEXT));
                    if cards.len() > columns {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            for (glyph, hint, dir) in [("\u{E72A}", "Next page", 1), ("\u{E72B}", "Previous page", -1)] {
                                let r = ui.add_sized([32.0, 26.0], Button::new(RichText::new(glyph).font(icons(13.0))));
                                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, hint));
                                if r.on_hover_text(hint).clicked() { page = dir; }
                            }
                        });
                    }
                });
                ui.add_space(8.0);
                let step = card_w + gap;
                egui::ScrollArea::horizontal().id_salt(label).auto_shrink([false, true])
                    .show_viewport(ui, |ui, viewport| {
                        if page != 0 {
                            ui.scroll_with_delta(Vec2::new(-page as f32 * (width + gap), 0.0));
                        }
                        let (_, row) = ui.allocate_space(Vec2::new(step * cards.len() as f32 - gap, card_w * 1.5 + 54.0));
                        if !ui.is_rect_visible(row) { return; }
                        let first = (viewport.left() / step) as usize;
                        let end = (viewport.right() / step).ceil() as usize;
                        for (col, card) in cards.iter().enumerate().take(end).skip(first) {
                            let title = &list.titles[card.index];
                            let pos = row.min + Vec2::new(col as f32 * step, 0.0);
                            let rect = Rect::from_min_size(pos, Vec2::new(card_w, card_w * 1.5));
                            if self.poster(ui, rect, title, kind, label, card, recent) {
                                if card.members > 0 {
                                    self.group = Some(title.collection.clone());
                                } else {
                                    self.select(card.index, title, recent);
                                }
                            }
                        }
                    });
                ui.add_space(14.0);
            }
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new(kind_name(kind)).font(semibold(20.0)).color(TEXT));
            ui.label(RichText::new(matches.len().to_string()).color(dim()));
            if list.skipped > 0 && ui.available_width() > 130.0 {
                ui.label(RichText::new(format!("{} unreadable", list.skipped)).color(WARN));
            }
        });
        ui.add_space(8.0);
        let row_h = card_w * 1.5 + 64.0;
        let rows = matches.len().div_ceil(columns);
        let (_, grid) = ui.allocate_space(Vec2::new(width, rows as f32 * row_h));
        let first = ((ui.clip_rect().top() - grid.top()) / row_h).max(0.0) as usize;
        let end = ((ui.clip_rect().bottom() - grid.top()) / row_h).ceil().max(0.0) as usize;
        for (row, items) in matches.chunks(columns).enumerate().take(end).skip(first) {
            for (col, &index) in items.iter().enumerate() {
                let pos = grid.min + Vec2::new(col as f32 * (card_w + gap), row as f32 * row_h);
                let rect = Rect::from_min_size(pos, Vec2::new(card_w, card_w * 1.5));
                let title = &list.titles[index];
                if self.poster(ui, rect, title, kind, "grid", &Card { index, members: 0 }, recent) {
                    self.select(index, title, recent);
                }
            }
        }
    }

    fn select(&mut self, index: usize, title: &Title, recent: &[LibItem]) {
        self.selected = Some(index);
        self.video = latest(title, recent);
        self.season = None;
    }

    fn hero(&mut self, ui: &mut egui::Ui, title: &Title, kind: Kind, recent: &[LibItem], a: &mut Vec<Action>) -> bool {
        let index = latest(title, recent);
        let Some(video) = title.videos.get(index) else { return false };
        let resume = recent.iter().any(|r| r.path == video.path && r.resume > 5.0);
        let width = ui.available_width();
        let pad = (width * 0.03).clamp(14.0, 44.0);
        let height = (width * 0.247).clamp(225.0, 390.0);
        let (_, rect) = ui.allocate_space(Vec2::new(width, height));
        if !ui.is_rect_visible(rect) {
            return false;
        }
        let p = ui.painter();
        if let Some(tex) = self.art.texture(title.backdrop.as_deref().or(title.poster.as_deref()), &video.path, true) {
            cover(p, &tex, rect, 16);
        } else {
            poster_placeholder(p, rect);
        }
        let narrow = width < 640.0;
        p.add(h_gradient(rect, CornerRadius::same(16), black(0.92), black(if narrow { 0.46 } else { 0.08 })));
        let x = rect.left() + pad;
        let text_w = if narrow { width - 2.0 * pad } else { width * 0.55 };
        let buttons = Rect::from_min_size(Pos2::new(x, rect.bottom() - pad - 38.0), Vec2::new(width - 2.0 * pad, 38.0));
        let mut bottom = buttons.top() - 18.0;
        let heading = semibold((width * 0.039).clamp(24.0, 46.0));
        let mut job = LayoutJob::simple(title.name.clone(), heading, TEXT, text_w);
        job.wrap.max_rows = 2;
        let name = p.layout_job(job);
        if !title.plot.is_empty() && bottom - rect.top() - name.size().y > 96.0 {
            let mut job = LayoutJob::simple(title.plot.clone(), regular(14.5), white(0.82), text_w);
            job.wrap.max_rows = 2;
            let plot = p.layout_job(job);
            bottom -= plot.size().y;
            p.galley(Pos2::new(x, bottom), plot, white(0.82));
            bottom -= 8.0;
        }
        bottom -= name.size().y;
        p.galley(Pos2::new(x, bottom), name, TEXT);
        let info = match kind {
            Kind::Shows => format!("S{:02}  E{:02}", video.season, video.episode),
            Kind::Movies if title.videos.len() > 1 => video.title.clone(),
            Kind::Movies => "Movie".into(),
        };
        let meta = if title.year.is_empty() { info } else { format!("{}  ·  {info}", title.year) };
        place(p, elided(p, &meta, medium(13.0), ACCENT_TEXT, text_w), x, bottom - 14.0, ACCENT_TEXT);
        let mut controls = ui.new_child(UiBuilder::new().max_rect(buttons).layout(Layout::left_to_right(Align::Center)));
        let label = if resume { "Resume" } else { "Play" };
        if action_button(&mut controls, ic::PLAY, label, true).clicked() {
            a.push(details::play(title, kind, index, None));
        }
        let details = action_button(&mut controls, ic::INFO, "Details", false).clicked();
        if controls.available_width() >= 150.0 {
            watch_button(&mut controls, title, &self.shelves.saved, a);
        }
        details
    }

    fn poster(&mut self, ui: &mut egui::Ui, rect: Rect, title: &Title, kind: Kind, row: &str, card: &Card, recent: &[LibItem]) -> bool {
        let Some(first) = title.videos.first() else { return false };
        let members = card.members;
        let name = if members == 0 { &title.name } else { &title.collection };
        let r = ui.interact(rect.with_max_y(rect.bottom() + 44.0), id("poster").with((row, card.index)), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand).on_hover_text(name);
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, name));
        let p = ui.painter();
        let preview = if r.hovered() && members == 0 {
            self.preview.hover(ui.ctx(), &title.videos[latest(title, recent)].path)
        } else { None };
        if let Some(tex) = preview.or_else(|| self.art.texture(title.poster.as_deref().or(title.backdrop.as_deref()), &first.path, false)) {
            cover(p, &tex, rect, 12);
        } else {
            poster_placeholder(p, rect);
        }
        let hover = ui.ctx().animate_bool_with_time(r.id, r.hovered(), 0.12);
        p.rect_stroke(rect, 12, Stroke::new(1.0 + hover, mix(white(0.1), ACCENT, hover)), StrokeKind::Inside);
        if let Some(file) = recent.iter().find(|r| members == 0 && r.resume > 5.0 && title.videos.iter().any(|f| f.path == r.path)) {
            if let Some(d) = file.duration.filter(|&d| d > 0.0) {
                let bar = Rect::from_min_max(rect.left_bottom() + Vec2::new(10.0, -12.0), rect.right_bottom() - Vec2::new(10.0, 8.0));
                p.rect_filled(bar, 2, black(0.6));
                p.rect_filled(bar.with_max_x(bar.left() + bar.width() * (file.resume / d).min(1.0) as f32), 2, ACCENT);
            }
        }
        let fg = mix(TEXT, ACCENT_TEXT, hover);
        place(p, elided(p, name, semibold(14.5), fg, rect.width()), rect.left(), rect.bottom() + 18.0, fg);
        let n = title.videos.len();
        let caption = match kind {
            _ if members > 0 => format!("{members} title{}", if members == 1 { "" } else { "s" }),
            Kind::Shows => format!("{n} episode{}", if n == 1 { "" } else { "s" }),
            Kind::Movies if n > 1 => format!("{n} versions"),
            Kind::Movies => String::new(),
        };
        let year = if members == 0 { title.year.as_str() } else { "" };
        let line = [year, &caption].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("  ·  ");
        place(p, elided(p, &line, regular(12.5), dim(), rect.width()), rect.left(), rect.bottom() + 38.0, dim());
        r.clicked()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::Video;

    #[test]
    fn shelves_group_collections_and_preserve_selection_across_refresh() {
        let title = |path: &str, added| Title {
            name: path.into(), collection: "Journey".into(), added,
            videos: vec![Video { path: path.into(), ..Default::default() }],
            ..Default::default()
        };
        let first = title("one.mkv", 100);
        let second = title("two.mkv", 300);
        let saved = Arc::new(BTreeSet::from(["two.mkv".to_owned()]));
        let mut browser = Browser::default();
        let before = Arc::new(Listing { titles: vec![first.clone(), second.clone()], skipped: 0 });
        browser.update_shelves(&before, &saved);
        let rows = &browser.shelves.rows;
        assert_eq!(rows[0].1.len(), 1);
        assert_eq!(rows[0].1[0].index, 1);
        assert_eq!(rows[1].1[0].index, 1);
        assert_eq!(rows[2].1.len(), 1);
        assert_eq!(rows[2].1[0].members, 2);
        browser.select(1, &second, &[]);
        let after = Arc::new(Listing { titles: vec![second, first], skipped: 0 });
        browser.update_shelves(&after, &saved);
        assert_eq!(browser.selected, Some(0));
        browser.update_shelves(&after, &Arc::default());
        assert!(browser.shelves.rows[0].1.is_empty());
        browser.update_shelves(&Arc::default(), &saved);
        assert!(browser.selected.is_none());
    }

    #[test]
    fn browser_controls_cover_first_visit_removed_empty_offline_and_no_matches() {
        let source = Source { name: "Cinema".into(), path: "library".into(), kind: Kind::Movies };
        let title = Title { name: "The Journey".into(), year: "2026".into(), videos: vec![Video {
            path: "absent-for-browser-ui-test.mp4".into(), ..Default::default()
        }], ..Default::default() };
        let catalog = State::Ready(Arc::new(Listing { titles: vec![title], skipped: 0 }));
        let mut browser = Browser::default();
        let click = |browser: &mut Browser, state: &State, source: Option<&Source>, labels: &[&str]| {
            let ctx = egui::Context::default();
            install_fonts(&ctx);
            install_style(&ctx);
            let mut run = |events, label: &str| {
                let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(320.0, 680.0));
                let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
                let mut actions = Vec::new();
                let mut out = ctx.run_ui(input, |ui| {
                    egui::CentralPanel::default().show(ui, |ui| browser.content(ui, state, source, &[], &mut actions));
                });
                out.textures_delta.clear();
                let pos = out.shapes.iter().find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.job.text == label => Some(t.pos + t.galley.size() * 0.5),
                    _ => None,
                });
                (actions, pos)
            };
            let mut actions = vec![];
            for &label in labels {
                let pos = run(vec![], label).1.unwrap_or_else(|| panic!("Missing {label}"));
                let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
                run(vec![egui::Event::PointerMoved(pos), button(true)], "");
                actions = run(vec![button(false)], "").0;
            }
            actions
        };
        let create = click(&mut browser, &State::Idle, None, &["Create library", "Movies"]);
        assert!(matches!(create.as_slice(), [Action::CreateLibrary(Kind::Movies)]));
        let empty = State::Ready(Arc::new(Listing::default()));
        let refresh = click(&mut browser, &empty, Some(&source), &["Refresh"]);
        assert!(matches!(refresh.as_slice(), [Action::RefreshLibrary]));
        let retry = click(&mut browser, &State::Failed("Drive unavailable".into()), Some(&source), &["Retry"]);
        assert!(matches!(retry.as_slice(), [Action::RefreshLibrary]));
        browser.query = "missing".into();
        click(&mut browser, &catalog, Some(&source), &["Clear search"]);
        assert!(browser.query.is_empty());
        let play = click(&mut browser, &catalog, Some(&source), &["Play"]);
        assert!(matches!(play.as_slice(), [Action::PlayLibrary { index: 0, .. }]));
        click(&mut browser, &catalog, Some(&source), &["Details"]);
        assert_eq!(browser.selected, Some(0));
        assert!(browser.escape());
        browser.reset();
        let create = click(&mut browser, &State::Idle, None, &["Create library", "Series / TV Shows"]);
        assert!(matches!(create.as_slice(), [Action::CreateLibrary(Kind::Shows)]));
    }
}
