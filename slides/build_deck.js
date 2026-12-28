// Builds slides/spotify-streams.pptx from the saved course results.
// Usage: npm install && npm run build (inside the slides folder)
const fs = require("fs");
const path = require("path");
const JSZip = require("jszip");
const pptxgen = require("pptxgenjs");

const load = (name) =>
  JSON.parse(fs.readFileSync(path.join(__dirname, "..", "results", "course", `${name}.json`), "utf8"));
const cleaning = load("cleaning");
const eda = load("eda");
const features = load("features");
const baselines = load("baselines");
const tuning = load("tuning");
const results = load("results");

const OUTPUT = path.join(__dirname, "spotify-streams.pptx");
const THEME = {
  dk1: "221B2E", lt1: "FFFFFF", dk2: "3B2A57", lt2: "F3F0F7",
  accent1: "5B3F8C", accent2: "E8663C", accent3: "2A8C82", accent4: "B9AACF",
  accent5: "8A7F99", accent6: "D9D2E3", hlink: "5B3F8C", folHlink: "8A7F99",
};
const MILLION = 1e6;
const names = {
  median_predictor: "Median predictor", ridge: "Ridge regression",
  nearest_neighbours: "k-nearest neighbours", support_vector: "Support vector regression",
  decision_tree: "Decision tree", random_forest: "Random forest",
  gradient_boosting: "Gradient boosting", original: "Original model (2024)",
  ridge_tuned: "Ridge, tuned", random_forest_tuned: "Random forest, tuned",
  gradient_boosting_tuned: "Gradient boosting, tuned",
};
const round = (value, digits) => Number(value.toFixed(digits));

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "What explains a song's streams?";
pres.author = "Abde Manaaf Ghadiali";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
const C = pres.SchemeColor;

const TITLE_BOX = { x: 0.6, y: 0.4, w: 12.1, h: 0.95 };
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.5, h: 1.6, fontSize: 48, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 10.5, h: 1.6, fontSize: 20, color: C.accent6, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", ...TITLE_BOX, fontSize: 36, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "What explains a song's streams?", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: C.accent5, margin: 0, isTextBox: true } } },
  ],
  slideNumber: { x: 12.1, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

let section = "";
const startSection = (title) => { section = title; pres.addSection({ title }); };
const content = (title, notes) => {
  const slide = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  slide.addText(title, { placeholder: "title" });
  slide.addNotes(notes);
  return slide;
};
const text = (slide, value, options) =>
  slide.addText(value, { isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", ...options });
const card = (slide, x, y, w, h, name, fill = C.background2) =>
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name });
const stat = (slide, x, y, w, value, caption) => {
  card(slide, x, y, w, 2.35, `Card: ${value}`);
  text(slide, value, { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 1.0, fontSize: 48, bold: true, color: C.accent1, fontFace: "+mj-lt", valign: "middle" });
  text(slide, caption, { x: x + 0.25, y: y + 1.25, w: w - 0.5, h: 0.95, fontSize: 16 });
};
const point = (slide, x, y, w, heading, body, number) => {
  slide.addShape(pres.ShapeType.ellipse, { x, y, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, objectName: `Number ${number}` });
  text(slide, String(number), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
  text(slide, [
    { text: heading, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
    { text: body, options: { fontSize: 16 } },
  ], { x: x + 0.7, y, w: w - 0.7, h: 1.25 });
};
const axis = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, dataLabelFontSize: 14,
  catAxisLabelColor: C.text1, valAxisLabelColor: C.accent5, dataLabelColor: C.text1,
  valGridLine: { style: "none" }, catGridLine: { style: "none" },
  valAxisHidden: true, showValue: true, showTitle: false, showLegend: false,
};
// Rows are listed from top to bottom; `highlight` names the rows in orange.
const bars = (slide, rows, options, highlight = []) => {
  const labels = rows.map((row) => row[0]);
  const plain = rows.map((row) => (highlight.includes(row[0]) ? 0 : row[1]));
  const special = rows.map((row) => (highlight.includes(row[0]) ? row[1] : 0));
  const series = [{ name: "Value", labels, values: plain }];
  if (highlight.length) series.push({ name: "Highlighted", labels, values: special });
  slide.addChart(pres.ChartType.bar, series, {
    barDir: "bar", barGrouping: highlight.length ? "stacked" : "clustered",
    dataLabelPosition: highlight.length ? "inEnd" : "outEnd",
    catAxisOrientation: "maxMin", chartColors: highlight.length ? [C.accent1, C.accent2] : [C.accent1],
    barGapWidthPct: 45, ...axis, ...(highlight.length ? { dataLabelColor: C.background1 } : {}), ...options,
  });
};

// 1. Title
startSection("Question");
let slide = pres.addSlide({ masterName: "DARK", sectionTitle: section });
slide.addText("What explains a song's streams?", { placeholder: "title" });
slide.addText("A data science project from raw data to honest results\nAbde Manaaf Ghadiali", { placeholder: "body" });
slide.addNotes("This began as an assignment for CSCI 6364 Machine Learning at George Washington University in March 2024. It has since been rebuilt as a complete course.");

// 2. Summary
const final = results.scores[results.final];
const original = results.scores.original;
slide = content("Playlists explain most, sound almost nothing",
  `The final model is a tuned gradient boosting model, tested on ${results.songs} songs by lead artists it had not learned from. R-squared of ${final.r2_log.toFixed(2)} is on the log scale. The original model was retrained on the same songs.`);
stat(slide, 0.6, 1.7, 3.85, final.r2_log.toFixed(2), "R² on the log scale for songs by new lead artists");
stat(slide, 4.73, 1.7, 3.85, `${Math.round(results.within_factor_two * 100)}%`, "of predictions are between half and double the true value");
stat(slide, 8.86, 1.7, 3.85, `${Math.round((1 - final.mae_streams / original.mae_streams) * 100)}%`, "lower average error than the original 2024 model");
text(slide, [
  { text: "The question. ", options: { bold: true } },
  { text: "How well do playlists, charts, release details and audio features explain a popular song's total Spotify streams?", options: { breakLine: true } },
  { text: "What it is not. ", options: { bold: true } },
  { text: "The model describes existing popularity. It does not predict future hits or show what causes streams." },
], { x: 0.6, y: 4.6, w: 12.1, h: 1.9, fontSize: 18, paraSpaceAfter: 10 });

// 3. Data
startSection("Data");
slide = content("The data covers 953 hits, but its origin is unclear",
  "The dataset is Most Streamed Spotify Songs 2023 by Nidula Elgiriyewithana on Kaggle. The file is not shared with this project because the licence has no terms.");
card(slide, 0.6, 1.7, 5.85, 4.2, "Card: known");
card(slide, 6.85, 1.7, 5.85, 4.2, "Card: unknown");
text(slide, "What we know", { x: 0.95, y: 1.95, w: 5.2, h: 0.45, fontSize: 22, bold: true, color: C.accent1 });
text(slide, "What we don't know", { x: 7.2, y: 1.95, w: 5.2, h: 0.45, fontSize: 22, bold: true, color: C.accent2 });
const list = (items) => items.map((item, index) => ({ text: item, options: { bullet: true, breakLine: index < items.length - 1 } }));
text(slide, list(["953 songs and 24 columns", "Published on Kaggle in August 2023", "Playlist and chart data from four platforms", "Release date, tempo, key and seven audio scores", "Target: total Spotify streams"]),
  { x: 0.95, y: 2.6, w: 5.2, h: 3.6, fontSize: 18, paraSpaceAfter: 10 });
text(slide, list(["How and exactly when it was collected", "How the songs were chosen", "Whether chart values are ranks or counts", "The licence: none is stated", "Whether Spotify's rules on machine learning apply"]),
  { x: 7.2, y: 2.6, w: 5.2, h: 3.6, fontSize: 18, paraSpaceAfter: 10 });

// 4. Cleaning
const shazam = cleaning.median_spotify_playlists_by_shazam;
slide = content("A blank cell can carry information",
  "The original project read a blank Shazam value as not in the chart. Songs with a blank are on far more playlists than songs with a zero, so that reading is probably wrong. The gaps are filled later, inside the training folds.");
text(slide, "Median Spotify playlists, by Shazam value", { x: 0.6, y: 1.6, w: 7, h: 0.4, bold: true, color: C.text2 });
bars(slide, [["Blank", Math.round(shazam.missing / 100) * 100], ["Recorded 0", Math.round(shazam.zero / 100) * 100], ["Above 0", Math.round(shazam.above_zero / 100) * 100]],
  { x: 0.5, y: 2.0, w: 7.2, h: 4.5, dataLabelFormatCode: "#,##0", altText: "Bar chart: songs with a blank Shazam value are on about 10,200 playlists, those with 0 on about 1,500 and those above 0 on about 2,500." });
point(slide, 8.1, 1.75, 4.6, "Repair", "86 numbers stored as text, such as \"1,281\"", 1);
point(slide, 8.1, 3.05, 4.6, "Remove", "2 rows with implausible streams and 4 repeated songs", 2);
point(slide, 8.1, 4.35, 4.6, "Keep the gaps", "50 Shazam values and 94 keys are filled later", 3);
text(slide, `${cleaning.songs} songs remain`, { x: 8.1, y: 5.75, w: 4.6, h: 0.6, fontSize: 24, bold: true, color: C.accent2 });

// 5. Validation plan
startSection("Method");
slide = content("The test songs stay locked away until the end",
  `Training has ${cleaning.train_songs} songs and the test set ${cleaning.test_songs}. Lead artists never appear on both sides, although ${Math.round(cleaning.test_songs_sharing_an_artist * 100)} percent of test songs share a featured or lead artist name with training. The folds are drawn three times, which gives 15 scores per model.`);
const left = 2.0, unit = 1.55, testX = left + 5 * unit + 0.2;
for (let row = 0; row < 5; row++) {
  const y = 1.75 + row * 0.55;
  text(slide, `Round ${row + 1}`, { x: 0.6, y, w: 1.3, h: 0.42, valign: "middle" });
  for (let fold = 0; fold < 5; fold++) {
    const color = fold === row ? C.accent1 : C.accent6;
    slide.addShape(pres.ShapeType.rect, { x: left + fold * unit, y, w: unit - 0.06, h: 0.42, fill: { color }, line: { color, width: 0 }, objectName: `Round ${row + 1}, fold ${fold + 1}` });
  }
}
slide.addShape(pres.ShapeType.rect, { x: testX, y: 1.75, w: 2.7, h: 2.62, fill: { color: C.accent2 }, line: { color: C.accent2, width: 0 }, objectName: "Test set" });
text(slide, [{ text: "Test set", options: { bold: true, breakLine: true } }, { text: `${cleaning.test_songs} songs, used once` }],
  { x: testX, y: 1.75, w: 2.7, h: 2.62, fontSize: 18, color: C.background1, align: "center", valign: "middle" });
[[C.accent6, "Learn"], [C.accent1, "Validate"]].forEach(([color, label], index) => {
  slide.addShape(pres.ShapeType.rect, { x: left + index * 1.7, y: 4.62, w: 0.25, h: 0.25, fill: { color }, line: { color, width: 0 }, objectName: `Legend: ${label}` });
  text(slide, label, { x: left + 0.35 + index * 1.7, y: 4.55, w: 1.2, h: 0.4, valign: "middle" });
});
text(slide, [
  { text: "Cross-validation: ", options: { bold: true } },
  { text: "every training song is held out once per repeat. Three repeats give 15 scores per model.", options: { breakLine: true } },
  { text: "Grouping: ", options: { bold: true } },
  { text: "all songs by a lead artist stay on the same side, so the model is tested on new lead artists." },
], { x: 0.6, y: 5.25, w: 12.1, h: 1.4, fontSize: 18, paraSpaceAfter: 8 });

// 6. EDA
slide = content("Playlists and age move with streams, audio does not",
  "Spearman correlations on training songs only. A correlation does not show cause: playlists may bring streams, but popular songs are also added to more playlists.");
text(slide, "Rank correlation with streams (training songs)", { x: 0.6, y: 1.6, w: 7, h: 0.4, bold: true, color: C.text2 });
const link = (name) => round(eda.links[name].spearman, 2);
bars(slide, [["Spotify playlists", link("in_spotify_playlists")], ["Deezer playlists", link("in_deezer_playlists")], ["Apple Music playlists", link("in_apple_playlists")], ["Apple Music charts", link("in_apple_charts")], ["Energy", link("energy_%")], ["Danceability", link("danceability_%")], ["Release year", link("released_year")]],
  { x: 0.5, y: 2.0, w: 7.6, h: 4.7, dataLabelFormatCode: "0.00", catAxisLabelPos: "low", valAxisMinVal: -0.9, valAxisMaxVal: 1, altText: "Bar chart of rank correlations. Spotify playlists lead with 0.84; release year is -0.69; audio features are close to zero." });
card(slide, 8.5, 1.75, 4.2, 4.6, "Card: decisions");
text(slide, "What this means", { x: 8.8, y: 2.0, w: 3.6, h: 0.45, fontSize: 22, bold: true, color: C.accent1 });
text(slide, list(["Use the logarithm of streams, because a few hits are huge", "Use the logarithm of playlist counts", "Add the song's age", "Expect little from audio"]),
  { x: 8.8, y: 2.6, w: 3.6, h: 3.6, fontSize: 18, paraSpaceAfter: 10 });

// 7. Features
const scenario = (name) => round(features.scenarios[name].random_forest_r2_log, 2);
slide = content("Sound alone does no better than a constant guess",
  "Mean cross-validated R-squared of a random forest on the log scale. Without playlists and charts, most of the remaining signal comes from song age.");
text(slide, "R² of a random forest, by type of information", { x: 0.6, y: 1.6, w: 7, h: 0.4, bold: true, color: C.text2 });
bars(slide, [["All kept features", scenario("Kept features")], ["Playlists and charts only", scenario("Playlists and charts only")], ["No playlists or charts", scenario("Without playlists and charts")], ["Audio, key and mode only", scenario("Audio, key and mode only")]],
  { x: 0.5, y: 2.0, w: 7.6, h: 4.5, dataLabelFormatCode: "0.00", catAxisLabelPos: "low", valAxisMinVal: -0.3, valAxisMaxVal: 1, altText: "Bar chart of R-squared: all features 0.80, playlists and charts 0.73, neither 0.51, audio only -0.07." });
point(slide, 8.5, 1.9, 4.2, "Helped", "Song age, logs, playlist mix and number of charts", 1);
point(slide, 8.5, 3.4, 4.2, "Did not help", "Collaboration, release timing and mood", 2);
point(slide, 8.5, 4.9, 4.2, "Rule set in advance", "Keep a group only if the validation error falls", 3);

// 8. Baselines
startSection("Models");
slide = content("Tree ensembles lead, but ridge regression is close",
  "All models use the same 15 grouped folds. The error is RMSE on log10 streams; 0.30 means being wrong by a factor of about two. The decision tree has a training error of zero and the worst validation error of the six, which is overfitting.");
text(slide, "Validation error (RMSE on log10 streams, lower is better)", { x: 0.6, y: 1.6, w: 7.6, h: 0.4, bold: true, color: C.text2 });
bars(slide, [...baselines.ranking, "median_predictor"].map((name) => [names[name], round(baselines.summary[name].rmse_log, 3)]),
  { x: 0.5, y: 2.0, w: 7.8, h: 4.7, dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.55, altText: "Bar chart of validation errors: gradient boosting 0.199, random forest 0.199, ridge 0.211, support vector 0.229, nearest neighbours 0.260, decision tree 0.274, median predictor 0.457." });
card(slide, 8.7, 1.75, 4.0, 4.6, "Card: cross-validation");
const study = baselines.cross_validation_study.grouped.random_forest;
text(slide, "Why cross-validate?", { x: 9.0, y: 2.0, w: 3.4, h: 0.45, fontSize: 22, bold: true, color: C.accent1 });
text(slide, `±${study.single_fold_sd.toFixed(3)}`, { x: 9.0, y: 2.65, w: 3.4, h: 0.7, fontSize: 36, bold: true, color: C.accent2 });
text(slide, "typical variation of one validation split", { x: 9.0, y: 3.35, w: 3.4, h: 0.65 });
text(slide, `±${study.five_fold_mean_sd.toFixed(3)}`, { x: 9.0, y: 4.25, w: 3.4, h: 0.7, fontSize: 36, bold: true, color: C.accent1 });
text(slide, "typical variation of a five-fold mean (random forest)", { x: 9.0, y: 4.95, w: 3.4, h: 0.9 });

// 9. Tuning
slide = content("Tuning clearly helps only gradient boosting",
  `Sixty random settings per model on the same folds. Nested cross-validation repeats the whole search on data it did not use: ${tuning.nested.mean.toFixed(3)} against ${tuning.nested.not_nested_same_folds.toFixed(3)}, so the tuned score is only slightly optimistic. The final model was fixed before the test set was opened.`);
const tuned = Object.keys(tuning.tuned);
text(slide, "Validation error before and after tuning", { x: 0.6, y: 1.6, w: 7, h: 0.4, bold: true, color: C.text2 });
slide.addChart(pres.ChartType.bar, [
  { name: "Default", labels: tuned.map((n) => names[n]), values: tuned.map((n) => round(tuning.tuned[n].default_scores.rmse_log, 3)) },
  { name: "Tuned", labels: tuned.map((n) => names[n]), values: tuned.map((n) => round(tuning.tuned[n].scores.rmse_log, 3)) },
], { x: 0.5, y: 2.0, w: 7.6, h: 4.7, barDir: "col", barGrouping: "clustered", dataLabelPosition: "outEnd", chartColors: [C.accent4, C.accent1], barGapWidthPct: 60, ...axis, showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 14, legendColor: C.text1, dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.25, altText: "Column chart of default and tuned errors for three models. Gradient boosting falls from 0.199 to 0.191; the others barely change." });
point(slide, 8.5, 1.9, 4.2, "Search", "60 random settings per model on the same 15 folds", 1);
point(slide, 8.5, 3.4, 4.2, "Check", `Nested cross-validation: ${tuning.nested.mean.toFixed(3)}, close to the usual ${tuning.nested.not_nested_same_folds.toFixed(3)}`, 2);
point(slide, 8.5, 4.9, 4.2, "Decide", "Final model fixed before opening the test set", 3);

// 10. Results
startSection("Results");
const gap = results.difference_from_original.mae_streams;
slide = content("The final model beats the original on new test songs",
  `Mean absolute error on ${results.songs} test songs. The 95 percent interval of the difference comes from resampling artists. The tuned random forest is slightly better on the primary log-scale error (${results.scores.random_forest_tuned.rmse_log.toFixed(3)} against ${final.rmse_log.toFixed(3)}), but changing the choice now would mean selecting with the test set.`);
text(slide, "Average error in millions of streams (lower is better)", { x: 0.6, y: 1.6, w: 7.6, h: 0.4, bold: true, color: C.text2 });
bars(slide, ["gradient_boosting_tuned", "random_forest_tuned", "ridge_tuned", "original", "median_predictor"].map((name) => [names[name], Math.round(results.scores[name].mae_streams / MILLION)]),
  { x: 0.5, y: 2.0, w: 7.8, h: 4.7, dataLabelFormatCode: "0;;", valAxisMinVal: 0, altText: "Bar chart of average errors in millions: gradient boosting 151, random forest 162, ridge 180, original 198, median predictor 431." }, [names.original]);
card(slide, 8.7, 1.75, 4.0, 4.6, "Card: difference");
text(slide, "Final minus original", { x: 9.0, y: 2.0, w: 3.4, h: 0.45, fontSize: 22, bold: true, color: C.accent1 });
text(slide, `${Math.round(gap.difference / MILLION)}M`, { x: 9.0, y: 2.6, w: 3.4, h: 0.9, fontSize: 48, bold: true, color: C.accent2 });
text(slide, `streams on average\n(95% interval: ${Math.round(gap.interval[0] / MILLION)}M to ${Math.round(gap.interval[1] / MILLION)}M)`, { x: 9.0, y: 3.55, w: 3.4, h: 0.75 });
text(slide, `R² in streams rises only from ${original.r2_streams.toFixed(2)} to ${final.r2_streams.toFixed(2)}, and that gain is uncertain.`, { x: 9.0, y: 4.65, w: 3.4, h: 1.3 });

// 11. Errors and importance
slide = content("It leans on playlists and overrates smaller songs",
  "Left: whole families of related features are shuffled, because playlist columns can replace each other. Importance shows what the model uses, not what causes streams. Right: mean error on the log10 scale; plus 0.28 is a factor of about 1.9 too high.");
text(slide, "Increase in error when a feature family is shuffled", { x: 0.6, y: 1.6, w: 5.8, h: 0.4, bold: true, color: C.text2 });
bars(slide, Object.entries(results.importance).sort((a, b) => b[1].increase - a[1].increase).map(([name, row]) => [name, Math.abs(round(row.increase, 2))]),
  { x: 0.5, y: 2.0, w: 6.0, h: 3.6, dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.36, altText: "Bar chart of importance: playlists 0.30, charts 0.09, song age and release 0.09, artists 0.00, audio 0.00." });
text(slide, "Average error by quarter of actual streams (log10)", { x: 7.0, y: 1.6, w: 5.8, h: 0.4, bold: true, color: C.text2 });
const quarters = results.error_groups.streams_quarter;
const order = ["Lowest", "Second", "Third", "Highest"];
slide.addChart(pres.ChartType.bar, [{ name: "Mean error", labels: order, values: order.map((n) => round(quarters[n].mean_error, 2)) }],
  { x: 6.9, y: 2.0, w: 5.9, h: 3.6, barDir: "col", barGapWidthPct: 60, dataLabelPosition: "outEnd", chartColors: [C.accent1], ...axis, catAxisLabelPos: "low", dataLabelFormatCode: "+0.00;-0.00", valAxisMinVal: -0.1, valAxisMaxVal: 0.35, altText: "Column chart of mean error: lowest quarter +0.28, second +0.04, third -0.03, highest -0.04." });
text(slide, "The least-streamed quarter is predicted about 1.9 times too high. The model saw few such songs, and nothing in the data explains why they fall behind.",
  { x: 0.6, y: 5.85, w: 12.1, h: 0.9, fontSize: 18 });

// 12. Limits
startSection("Conclusion");
slide = content("What these results do not show",
  "Spotify's Developer Terms ban machine learning on Spotify content. This project used a public Kaggle file, so it is unclear whether they apply. Earlier versions of this project studied all songs, so the test set is not completely unseen.");
[["No forecast", "Playlist counts and streams appear to come from the same period."],
 ["No cause", "Playlists may bring streams, but hits are also added to more playlists."],
 ["Hits only", "Ordinary songs are not in the data, so nothing here applies to them."],
 ["Open questions", "The dataset's origin and licence are unclear, and the test set is not fully unseen."]].forEach(([heading, body], index) => {
  const x = 0.6 + (index % 2) * 6.25, y = 1.7 + Math.floor(index / 2) * 2.45;
  card(slide, x, y, 5.85, 2.15, `Card: ${heading}`);
  text(slide, heading, { x: x + 0.35, y: y + 0.3, w: 5.15, h: 0.5, fontSize: 24, bold: true, color: C.accent1, fontFace: "+mj-lt" });
  text(slide, body, { x: x + 0.35, y: y + 0.95, w: 5.15, h: 1.0, fontSize: 18 });
});

// 13. Conclusion
slide = pres.addSlide({ masterName: "DARK", sectionTitle: section });
slide.addText("Honest evaluation taught more than the best score", { placeholder: "title", x: 0.8, y: 0.7, w: 11.7, h: 1.6, fontSize: 40 });
slide.addText([
  { text: "Playlists, charts and age explain most differences between hits", options: { bullet: true, breakLine: true } },
  { text: "Audio features add nothing measurable here", options: { bullet: true, breakLine: true } },
  { text: "Song age, a simple idea from the EDA, was one of the most useful features", options: { bullet: true, breakLine: true } },
  { text: "One validation split can mislead, so use cross-validation and keep groups together", options: { bullet: true } },
], { placeholder: "body", x: 0.8, y: 2.7, w: 11.5, h: 2.9, fontSize: 22, color: C.background1, paraSpaceAfter: 12 });
text(slide, "Lessons, notebooks and code: github.com/default741/spotify-data-analysis", { x: 0.8, y: 6.65, w: 11.5, h: 0.4, fontSize: 16, color: C.accent6 });
slide.addNotes("The course has eight lessons, from data gathering to results, and seven notebooks that can be run in order.");

// pptxgenjs cannot set theme colours, so they are written into the finished file.
async function build() {
  await pres.writeFile({ fileName: OUTPUT });
  const zip = await JSZip.loadAsync(fs.readFileSync(OUTPUT));
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/theme\/theme\d+\.xml$/.test(n))) {
    let xml = await zip.file(name).async("string");
    for (const [slot, hex] of Object.entries(THEME)) {
      xml = xml.replace(new RegExp(`<a:${slot}>.*?</a:${slot}>`, "s"), `<a:${slot}><a:srgbClr val="${hex}"/></a:${slot}>`);
    }
    zip.file(name, xml);
  }
  // Folder entries can stop cloud services from opening the file.
  for (const name of Object.keys(zip.files)) if (zip.files[name].dir) delete zip.files[name];
  fs.writeFileSync(OUTPUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log(`Wrote ${OUTPUT}`);
}
build();
