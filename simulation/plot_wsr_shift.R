# Covariate shift comparison, styled like plot_wsr.R.
# Usage: Rscript simulation/plot_wsr_shift.R [input_directory] [output_file]
# Shared reading, checks, and styling (and package list): plotting/simulation.R.

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
project_root <- file.path(dirname(script_path), "..")
source(file.path(project_root, "plotting", "simulation.R"))
paths <- plot_paths(script_path, "results_wsr_shift", "wsr_shift_comparison.pdf")

methods <- c("oracle", "balanced", "estimated", "unweighted")
labels <- c("True weights", "Balanced weights", "Estimated weights", "No weights")
palette <- colours[c("green", "blue", "yellow", "red")]
shifts <- c("exponential", "nonlinear")
shift_labels <- c("Log-linear shift", "Nonlinear shift")

raw <- read_raw(paths$input, "shift_[a-z]+_setting_[0-9]+")
common <- c("ntrain", "ncalib", "ntest", "nshift", "trees", "sigma", "dim", "tau",
            "weight_model", "sampling")
check_raw(raw, required = c("setting", "shift", "seed", "alpha", "gamma", "method", "wsr", "fraction_selected",
                            "source_setting", "cost_mode", "cost_design", "target", "loss_support", common),
          finite = c("alpha", "wsr", "fraction_selected"),
          keys = c("setting", "shift", "seed", "alpha", "method"))
if (!setequal(raw$method, methods) || !setequal(raw$shift, shifts)) stop("Unknown shift or method.")
if (!all(raw$target == "WSR") || !all(raw$loss_support == "interval") ||
    !all(raw$sampling == "rejection_from_source")) stop("Unexpected experiment configuration.")
if (any(abs(raw$gamma - raw$alpha) > 1e-12)) stop("Expected gamma = alpha.")
check_same(raw, common)
check_panels(raw, c("setting", "shift"), common, grid = "alpha", curves = methods)

summary <- summarize_metrics(raw, c("setting", "shift", "cost_mode", "alpha", "method"),
                             c("wsr", "fraction_selected"))
panels <- summary %>% distinct(setting, shift, cost_mode) %>% arrange(shift, setting) %>%
  mutate(panel = paste0(shift_labels[match(shift, shifts)], "\n",
                        ifelse(cost_mode == "unit", "Unit cost", "Independent cost")))
summary <- summary %>% left_join(panels, by = c("setting", "shift", "cost_mode")) %>%
  mutate(panel = factor(panel, levels = panels$panel), method = factor(method, levels = methods))

draw <- function(metric, ylabel) {
  plot_metric(summary, metric, ylabel, x = "alpha", curve = "method", palette, labels,
              point_size = 0.7, legend_key_width = 1.2, strip_text = 13, axis_text = 12)
}
wsr_plot <- draw_behind(draw("wsr", "Realized WSR"),
                        geom_abline(slope = 1, intercept = 0, colour = "grey55",
                                    linetype = "dotted", linewidth = 0.5))
selection_plot <- draw("fraction_selected", "Fraction selected") + labs(x = "Target level $\\alpha$")
cat("Panels:", nrow(panels), "; levels:", length(unique(raw$alpha)),
    "; replications:", min(summary$nrep), "\n")
save_simulation_plot(list(wsr_plot, selection_plot), paths$output, project_root,
                     width = max(9, 14.5 * nrow(panels) / 6))
