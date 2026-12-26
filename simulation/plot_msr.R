# Six-setting MSR comparison with shaded +/- 2 Monte Carlo standard errors.
# Usage: Rscript simulation/plot_msr.R [input_directory] [output_file]
# Shared reading, checks, and styling (and package list): plotting/simulation.R.

script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
project_root <- file.path(dirname(script_path), "..")
source(file.path(project_root, "plotting", "simulation.R"))
paths <- plot_paths(script_path, "results_msr", "msr_comparison.pdf")

methods <- c("score_dtm", binarized_methods)
labels <- c("SCoRE", binarized_labels)
palette <- colours[c("green", "blue", "light_blue")]

raw <- read_raw(paths$input, "setting_[1-6]")
check_raw(raw, required = c("setting", "seed", "alpha", "method", "msr", "fraction_selected",
                            "target", "risk_denominator", "binarization"),
          finite = c("msr", "fraction_selected"), keys = c("setting", "seed", "alpha", "method"))
if (!all(raw$target == "MSR") || !all(raw$risk_denominator == "ntest") ||
    !all(raw$binarization == "absolute_loss_residual")) stop("Expected MSR results with full-test denominator.")
if (!setequal(raw$setting, 1:6) || !setequal(raw$method, methods)) {
  stop("Expected all six settings and the three comparison methods.")
}
check_panels(raw, "setting", design_columns, grid = "alpha", curves = methods)

summary <- summarize_metrics(raw, c("setting", "alpha", "method"), c("msr", "fraction_selected")) %>%
  mutate(method = factor(method, levels = methods),
         panel = factor(setting, levels = 1:6, labels = panel_labels))

draw <- function(metric, ylabel) {
  plot_metric(summary, metric, ylabel, x = "alpha", curve = "method", palette, labels) +
    scale_x_continuous(breaks = c(0.1, 0.3, 0.5)) +
    theme(legend.spacing.x = grid::unit(0.15, "lines"))
}
risk_plot <- draw_behind(draw("msr", "Realized MSR"),
                         geom_abline(intercept = 0, slope = 1, colour = "grey", linewidth = 0.5))
selection_plot <- draw("fraction_selected", "Fraction selected") + labs(x = "MSR target level $\\alpha$")
save_simulation_plot(list(risk_plot, selection_plot), paths$output, project_root, width = 14.5)
