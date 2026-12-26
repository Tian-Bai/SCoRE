# Fixed-alpha temperature comparison, styled like plot_wsr.R.
# Usage: Rscript simulation/plot_wsr_temperature.R [input_directory] [output_file]
# Shared reading, checks, and styling (and package list): plotting/simulation.R.

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
project_root <- file.path(dirname(script_path), "..")
source(file.path(project_root, "plotting", "simulation.R"))
paths <- plot_paths(script_path, "results_wsr_temperature", "wsr_temperature_comparison.pdf")

methods <- c(score_methods, binarized_methods)
labels <- c(score_method_labels, binarized_labels)
palette <- colours[c("green", "yellow", "red", "blue", "light_blue")]

raw <- read_raw(paths$input, "temperature_setting_[34]_n[0-9]+_m[0-9]+")
check_raw(raw, required = c("setting", "seed", "alpha", "tau", "method", "ncalib",
                            "ntest", "pool_ncalib", "wsr", "fraction_selected", "target", "cost_mode",
                            "loss_support", "training", "pairing", "source_setting", "cost_design"),
          finite = c("alpha", "tau", "wsr", "fraction_selected"),
          keys = c("setting", "ncalib", "ntest", "seed", "tau", "method"))
if (!setequal(raw$method, methods) || !all(raw$setting %in% 3:4)) stop("Unknown setting or method.")
if (!all(raw$source_setting == 6) ||
    !all(raw$cost_mode == ifelse(raw$setting == 3, "unit", "unrelated")) ||
    !all(raw$cost_design == ifelse(raw$setting == 3, "unit", "interaction_sigmoid_v1"))) {
  stop("Expected the main-text sigmoid DGP with unit or independent costs.")
}
if (any(raw$tau <= 0) || !all(raw$target == "WSR") ||
    !all(raw$loss_support == "interval") || !all(raw$training == "refit_per_temperature") ||
    !all(raw$pairing == "same_xy_nested_calibration_v1")) stop("Unexpected temperature configuration.")
score_rows <- raw[raw$method %in% score_methods, ]
if (any(abs(score_rows$gamma - score_rows$alpha) > 1e-12)) stop("Expected gamma=alpha for SCoRE.")
common <- c("alpha", "ntrain", "sigma", "dim", "trees", "score", "cost_features",
            "target", "pool_ncalib", "ntest", "loss_support", "training", "pairing")
check_same(raw, common)
check_panels(raw, c("setting", "ncalib", "ntest"),
             c(common, "source_setting", "case", "dgp", "clip", "cost_mode", "cost_design"),
             grid = "tau", curves = methods)
alpha <- unique(raw$alpha)
temperatures <- sort(unique(raw$tau))

summary <- summarize_metrics(raw, c("setting", "ncalib", "ntest", "tau", "method"),
                             c("wsr", "fraction_selected"))
panels <- summary %>% distinct(setting, ncalib, ntest) %>% arrange(setting, ncalib, ntest) %>%
  mutate(panel = paste0(ifelse(setting == 3, "Unit cost", "Independent cost"),
                        "\n$n = ", ncalib, ",\\ m = ", ntest, "$"))
summary <- summary %>% left_join(panels, by = c("setting", "ncalib", "ntest")) %>%
  mutate(panel = factor(panel, levels = panels$panel), method = factor(method, levels = methods))

draw <- function(metric, ylabel) {
  plot_metric(summary, metric, ylabel, x = "tau", curve = "method", palette, labels,
              point_size = 0.7, legend_key_width = 1.2, strip_text = 13, axis_text = 12) +
    scale_x_log10(breaks = temperatures, labels = temperatures)
}
wsr_plot <- draw_behind(draw("wsr", "Realized WSR"),
                        geom_hline(yintercept = alpha, colour = "grey55", linetype = "dotted", linewidth = 0.5))
selection_plot <- draw("fraction_selected", "Fraction selected") + labs(x = "Temperature $\\tau$ (log scale)")
cat("Fixed alpha:", alpha, "; panels:", nrow(panels), "; temperatures:", length(temperatures), "\n")
save_simulation_plot(list(wsr_plot, selection_plot), paths$output, project_root,
                     width = max(9, 14.5 * nrow(panels) / 6))
