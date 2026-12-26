# Shared input, checks, summaries, and styling for the simulation/plot_*.R figures.
# Each script keeps its own labels, panels, and experiment-specific checks.
# Packages: install.packages(c("ggplot2", "dplyr", "gridExtra", "tikzDevice"))
# Uses pdflatex and the manuscript's lmodern fonts; exports PDF and TeX.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
})

colours <- c(green = "#607466", yellow = "#DDAA00", red = "#E96056",
             blue = "#1c84c6", light_blue = "#93AACA")
score_methods <- c("score_dtm", "score_hete", "score_homo")
score_method_labels <- c("SCoRE: deterministic", "SCoRE: heterogeneous", "SCoRE: homogeneous")
binarized_methods <- c("binarized_half", "binarized_quarter")
binarized_labels <- c("Binarized: $u=\\alpha/2$", "Binarized: $u=\\alpha/4$")
# The six panels of simulation/wsr.py.
panel_labels <- c(
  "Excess loss\nUnit cost", "Squared error\nUnit cost", "Sigmoid loss\nUnit cost",
  "Sigmoid loss\nIndependent cost", "Sigmoid loss\nPos. correlated cost",
  "Sigmoid loss\nNeg. correlated cost"
)
design_columns <- c("source_setting", "case", "dgp", "sigma", "dim", "tau", "clip",
                    "ntrain", "ncalib", "ntest", "trees", "cost_mode", "cost_design",
                    "cost_features", "score")

# Command line: [input_directory] [output_file], with defaults beside the script.
plot_paths <- function(script_path, results, figure) {
  args <- commandArgs(trailingOnly = TRUE)
  if (any(args %in% c("-h", "--help"))) {
    cat("Usage: Rscript simulation/", basename(script_path), " [input_directory] [output_file]\n",
        "Defaults: simulation/", results, " and <input_directory>/", figure, "\n",
        "Output may be PDF or standalone TeX (requires pdflatex).\n", sep = "")
    quit(status = 0)
  }
  if (length(args) > 2) stop("Expected at most an input directory and output file.")
  input <- if (length(args) >= 1) args[1] else file.path(dirname(script_path), results)
  output <- if (length(args) >= 2) args[2] else file.path(input, figure)
  list(input = input, output = output)
}

# Read every <stem>_seeds_<first>_<last>.csv; normalize may adapt older files.
read_raw <- function(input, stem, normalize = identity) {
  paths <- list.files(input, pattern = paste0("^", stem, "_seeds_[0-9]+_[0-9]+[.]csv$"),
                      full.names = TRUE)
  if (!length(paths)) stop("No raw ", stem, "_seeds_* CSV files found in: ", input)
  bind_rows(lapply(paths, function(path) normalize(read.csv(path))))
}

# Fill in metadata missing from older CSVs, without changing the files.
add_legacy_metadata <- function(frame) {
  if (!"cost_design" %in% names(frame)) {
    frame$cost_design <- ifelse(frame$cost_mode == "unit", "unit",
                               ifelse(frame$cost_mode == "unrelated", "x10_linear", "mu_sigmoid"))
  }
  if (!"cost_features" %in% names(frame)) frame$cost_features <- FALSE
  frame$cost_features <- as.logical(frame$cost_features)
  frame
}

# required: columns that must be present without missing values; finite: numeric
# columns; keys: columns that identify one row.
check_raw <- function(raw, required, finite, keys) {
  if (!all(required %in% names(raw))) stop("Raw results are missing required columns.")
  if (anyNA(raw[required])) stop("Raw results contain missing values.")
  if (!all(vapply(raw[finite], function(x) all(is.finite(x)), logical(1)))) stop("Nonfinite values found.")
  if (anyDuplicated(raw[keys])) {
    stop("Overlapping seed ranges found; each replication must appear only once.")
  }
}

# Prevent pooling runs with different values of any of these columns.
check_same <- function(raw, columns, where = "") {
  columns <- intersect(columns, names(raw))
  if (length(columns) && nrow(unique(raw[columns])) != 1) {
    stop("Different experiment configurations must be plotted separately", where, ".")
  }
}

# Within each panel: one configuration, and every seed has all grid/curve rows.
check_panels <- function(raw, panels, configuration, grid, curves) {
  for (panel_data in split(raw, raw[panels], drop = TRUE)) {
    check_same(panel_data, configuration, " (found within one panel)")
    expected <- length(unique(panel_data[[grid]])) * length(curves)
    if (any(table(panel_data$seed) != expected)) stop("A replication is missing a comparison.")
  }
}

# Monte Carlo means (columns named as the metrics) and standard errors (<metric>_se).
summarize_metrics <- function(raw, groups, metrics) {
  summary <- raw %>% group_by(across(all_of(groups))) %>%
    summarise(nrep = n(), across(all_of(metrics), list(se = ~ sd(.x) / sqrt(n()), mean = mean)),
              .groups = "drop") %>%
    rename_with(~ sub("_mean$", "", .x), paste0(metrics, "_mean"))
  if (any(summary$nrep < 2)) stop("At least two replications are needed for error bands.")
  summary
}

# One row of panels: mean curves with shaded +/- 2 Monte Carlo standard errors.
# summary needs a panel factor; curve is a factor column with one label per level.
plot_metric <- function(summary, metric, ylabel, x, curve, palette, labels, linetypes = NULL,
                        point_size = 0.9, legend_text = 13, legend_key_width = 0.85,
                        strip_text = 14, axis_text = 13) {
  line <- if (is.null(linetypes)) aes(colour = .data[[curve]]) else
    aes(colour = .data[[curve]], linetype = .data[[curve]])
  plot <- ggplot(summary, aes(x = .data[[x]], y = .data[[metric]], group = .data[[curve]])) +
    theme_bw(base_size = 14) +
    geom_ribbon(aes(ymin = .data[[metric]] - 2 * .data[[paste0(metric, "_se")]],
                    ymax = .data[[metric]] + 2 * .data[[paste0(metric, "_se")]],
                    fill = .data[[curve]]),
                alpha = 0.17, colour = NA, show.legend = FALSE) +
    geom_line(line, linewidth = 0.6) +
    geom_point(aes(colour = .data[[curve]]), size = point_size) +
    facet_wrap(vars(panel), nrow = 1, scales = "free_y") +
    scale_colour_manual(values = unname(palette), labels = labels, name = NULL, drop = FALSE) +
    scale_fill_manual(values = unname(palette), guide = "none") +
    guides(colour = guide_legend(nrow = 1)) +
    theme(legend.position = "top", legend.text = element_text(size = legend_text),
          legend.key.width = grid::unit(legend_key_width, "lines"),
          strip.text = element_text(size = strip_text), axis.title = element_text(size = 16),
          axis.text = element_text(size = axis_text), panel.spacing = grid::unit(0.6, "lines"),
          plot.margin = margin(5, 6, 5, 6)) +
    labs(y = ylabel, x = NULL)
  if (!is.null(linetypes)) {
    plot <- plot + scale_linetype_manual(values = linetypes, labels = labels, name = NULL, drop = FALSE)
  }
  plot
}

# Draw reference lines behind the ribbons and curves.
draw_behind <- function(plot, ...) {
  plot$layers <- c(list(...), plot$layers)
  plot
}

save_simulation_plot <- function(plots, output, project_root, width, height = 6.2) {
  dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
  source(file.path(project_root, "plotting", "latex.R"), local = TRUE)
  # The bottom row is slightly taller because it carries the x-axis title.
  save_latex_plot(plots, output, project_root, width = width, height = height,
                  row_heights = c(rep(1, length(plots) - 1), 1.08))
  cat("Saved", normalizePath(output, winslash = "/"), "\n")
}
