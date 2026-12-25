# Covariate shift comparison, styled like plot_wsr.R. No summary CSV output.
# Usage: Rscript simulation/plot_wsr_shift.R [input_directory] [output_file]
# Packages: install.packages(c("ggplot2", "dplyr", "gridExtra", "tikzDevice"))
# Uses pdflatex and the manuscript's lmodern fonts; exports PDF and TeX.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
if (any(args %in% c("-h", "--help"))) {
  cat("Usage: Rscript simulation/plot_wsr_shift.R [input_directory] [output_file]\n",
      "Defaults: simulation/results_wsr_shift and <input_directory>/wsr_shift_comparison.pdf\n",
      sep = "")
  quit(status = 0)
}
if (length(args) > 2) stop("Expected at most an input directory and output file.")
script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
input <- if (length(args) >= 1) args[1] else file.path(dirname(script_path), "results_wsr_shift")
output <- if (length(args) >= 2) args[2] else file.path(input, "wsr_shift_comparison.pdf")

methods <- c("oracle", "balanced", "estimated", "unweighted")
labels <- c("True weights", "Balanced weights", "Estimated weights", "No weights")
palette <- c("#607466", "#1c84c6", "#DDAA00", "#E96056")
shifts <- c("exponential", "nonlinear")
shift_labels <- c("Log-linear shift", "Nonlinear shift")

paths <- list.files(input, pattern = "^shift_[a-z]+_setting_[0-9]+_seeds_[0-9]+_[0-9]+[.]csv$",
                    full.names = TRUE)
if (!length(paths)) stop("No raw shift_* CSV files found in: ", input)
raw <- bind_rows(lapply(paths, read.csv))
required <- c("setting", "shift", "seed", "alpha", "gamma", "method", "wsr", "fraction_selected",
              "source_setting", "cost_mode", "cost_design", "ncalib", "ntest", "nshift",
              "ntrain", "trees", "sigma", "dim", "tau", "target", "loss_support",
              "weight_model", "sampling")
if (!all(required %in% names(raw))) stop("Raw results are missing required columns.")
if (anyNA(raw[required])) stop("Raw results contain missing values.")
if (!all(vapply(raw[c("alpha", "wsr", "fraction_selected")],
                function(x) all(is.finite(x)), logical(1)))) stop("Nonfinite values found.")
if (!setequal(raw$method, methods) || !setequal(raw$shift, shifts)) stop("Unknown shift or method.")
if (!all(raw$target == "WSR") || !all(raw$loss_support == "interval") ||
    !all(raw$sampling == "rejection_from_source")) stop("Unexpected experiment configuration.")
if (any(abs(raw$gamma - raw$alpha) > 1e-12)) stop("Expected gamma = alpha.")
if (anyDuplicated(raw[c("setting", "shift", "seed", "alpha", "method")])) {
  stop("Overlapping replications found; use one copy of each seed.")
}
common <- c("ntrain", "ncalib", "ntest", "nshift", "trees", "sigma", "dim", "tau",
            "weight_model", "sampling")
if (nrow(unique(raw[common])) != 1) stop("Different experiment configurations must be plotted separately.")
alphas <- sort(unique(raw$alpha))
for (panel_data in split(raw, interaction(raw$setting, raw$shift, drop = TRUE))) {
  if (any(table(panel_data$seed) != length(alphas) * length(methods))) {
    stop("A replication is missing an alpha/method comparison.")
  }
}

summary <- raw %>% group_by(setting, shift, cost_mode, alpha, method) %>%
  summarise(nrep = n(), wsr_se = sd(wsr) / sqrt(n()),
            fraction_selected_se = sd(fraction_selected) / sqrt(n()),
            wsr = mean(wsr), fraction_selected = mean(fraction_selected), .groups = "drop")
if (any(summary$nrep < 2)) stop("At least two replications are needed for error bands.")
panels <- summary %>% distinct(setting, shift, cost_mode) %>% arrange(shift, setting) %>%
  mutate(panel = paste0(shift_labels[match(shift, shifts)], "\n",
                        ifelse(cost_mode == "unit", "Unit cost", "Independent cost")))
summary <- summary %>% left_join(panels, by = c("setting", "shift", "cost_mode")) %>%
  mutate(panel = factor(panel, levels = panels$panel), method = factor(method, levels = methods))

plot_metric <- function(metric, ylabel) {
  ggplot(summary, aes(x = alpha, y = .data[[metric]], group = method)) +
    theme_bw(base_size = 14) +
    geom_ribbon(aes(ymin = .data[[metric]] - 2 * .data[[paste0(metric, "_se")]],
                    ymax = .data[[metric]] + 2 * .data[[paste0(metric, "_se")]], fill = method),
                alpha = 0.17, colour = NA, show.legend = FALSE) +
    geom_line(aes(colour = method), linewidth = 0.6) +
    geom_point(aes(colour = method), size = 0.7) +
    facet_wrap(vars(panel), nrow = 1, scales = "free_y") +
    scale_colour_manual(values = palette, labels = labels, name = NULL, drop = FALSE) +
    scale_fill_manual(values = palette, guide = "none") +
    guides(colour = guide_legend(nrow = 1)) +
    theme(legend.position = "top", legend.text = element_text(size = 13),
          legend.key.width = grid::unit(1.2, "lines"), strip.text = element_text(size = 13),
          axis.title = element_text(size = 16), axis.text = element_text(size = 12),
          panel.spacing = grid::unit(0.6, "lines"), plot.margin = margin(5, 6, 5, 6)) +
    labs(y = ylabel, x = NULL)
}
wsr_plot <- plot_metric("wsr", "Realized WSR")
wsr_plot$layers <- c(list(geom_abline(slope = 1, intercept = 0, colour = "grey55",
                                      linetype = "dotted", linewidth = 0.5)), wsr_plot$layers)
selection_plot <- plot_metric("fraction_selected", "Fraction selected") +
  labs(x = "Target level $\\alpha$")

dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
project_root <- file.path(dirname(script_path), "..")
source(file.path(project_root, "plotting", "latex.R"), local = TRUE)
save_latex_plot(list(wsr_plot, selection_plot), output, project_root,
                width = max(9, 14.5 * nrow(panels) / 6), height = 6.2, row_heights = c(1, 1.08))
cat("Panels:", nrow(panels), "; levels:", length(alphas),
    "; replications:", min(summary$nrep), "\n")
cat("Saved", normalizePath(output, winslash = "/"), "\n")
